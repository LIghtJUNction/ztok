#!/usr/bin/env python3
"""Compress files using Qwen token ranks and zstd."""

import argparse
from bisect import bisect_right
from codecs import getincrementaldecoder
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from datetime import timedelta
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from heapq import heappush, heapreplace
from importlib.metadata import version
import json
from math import isfinite, log, log2
import os
from pathlib import Path, PurePosixPath
from random import Random
import re
from shutil import disk_usage
from shlex import join
import stat
from struct import pack, unpack_from
import sys
import tarfile
from tempfile import TemporaryFile, gettempdir
from time import monotonic, strftime


from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.text import Text



MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
LORA_MAGIC = b"ZTOK-LORA-1\n"
ADAPTIVE_LORA_MAGIC = b"ZTOK-LORA-2\n"
BATCH_LORA_MAGIC = b"ZTOK-LORA-3\n"
PACKED_LORA_MAGIC = b"ZTOK-LORA-4\n"
CACHED_LORA_MAGIC = b"ZTOK-LORA-5\n"
COMPACT_LORA_MAGIC = b"ZTOK-LORA-6\n"
HASH_MAGIC = b"ZTOK-HASH-1\n"
HASH_TAG = b"sha256:"
HASH_MARKER = b"sha256:<>"
HASH_PATTERN = re.compile(rb"sha256:([0-9a-f]{64})(?![0-9A-Fa-f])")
NON_TEXT_CONTROLS = re.compile(rb"[\x00-\x08\x0e-\x1f\x7f]")
RAW_MAGIC = b"ZTOK-RAW-1\n"
FILE_MAGIC = b"ZTOK-FILE-1\n"
TAR_MAGIC = b"ZTOK-TAR-1\n"
ZSTD_SUFFIXES = (".zst", ".zstd")
CPU_THREADS = 4
RESUME_CONTEXT = 64
RANK_TAIL = 32
RANS_SCALE = 12
RANS_TOTAL = 1 << RANS_SCALE
RANS_BASE = 1 << 23
LORA_FEATURES = 32
LORA_RANK = 2
LORA_MAX_ROWS = 48
LORA_CAPACITIES = ((2, 48), (4, 96), (8, 160), (16, 256), (32, 512))
MAX_LORA_BYTES = 32 * 1024
LORA_CONTEXT = 512
MAX_BLOCK_BATCH = 64
LORA_HARD_SAMPLES = 768
LORA_ANCHOR_SAMPLES = 256
DEFAULT_LORA_STEPS = 128
DEFAULT_LORA_ROUNDS = 2
MIN_LORA_SOURCE_BYTES = 1024
FEATURE_RAM_LIMIT = 128 * 1024 * 1024
COMPRESSED_SIGNATURES = (b"\x1f\x8b", b"PK\x03\x04", b"PK\x05\x06", b"\x28\xb5\x2f\xfd",
                         b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"\xfd7zXZ\x00", b"7z\xbc\xaf\x27\x1c", b"BZh")


def runtime_versions():
    return {name: version(name) for name in ("torch", "transformers", "tokenizers")}


def model_directory():
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    local = MODELS_DIR / "Qwen3.5-0.8B"
    files = ("config.json", "tokenizer.json", "tokenizer_config.json",
             "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors")
    if location := os.environ.get("ZTOK_MODEL_DIR"):
        local = Path(location).expanduser()
        if all((local / name).is_file() for name in files):
            return local
        raise FileNotFoundError(f"{local} does not contain the required {MODEL} files")
    if all((local / name).is_file() for name in files):
        return local
    cached_file = try_to_load_from_cache(MODEL, files[0], revision=REVISION)
    if isinstance(cached_file, str):
        cached = Path(cached_file).parent
        if all((cached / name).is_file() for name in files):
            return cached
    print(f"Downloading {MODEL} at {REVISION}…", file=sys.stderr, flush=True)
    try:
        return Path(snapshot_download(MODEL, revision=REVISION,
                                      allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"]))
    except Exception as exc:
        raise RuntimeError(f"could not fetch model {MODEL}: {exc}") from exc


class LogStream:
    def __init__(self, display):
        self.display = display
        self.pending = ""
        self.encoding = "utf-8"

    def write(self, text):
        *lines, self.pending = (self.pending + text).replace("\r", "\n").split("\n")
        for line in lines:
            if line.strip():
                self.display.log(line)
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


class Display:
    def __init__(self, terminal=False):
        self.console = Console(file=sys.stderr)
        self.dashboard = terminal and self.console.is_terminal and not self.console.is_dumb_terminal
        self.logs = deque(maxlen=100)
        self.label = "Starting"
        self.backend = None
        self.total = self.done = 0
        self.started = self.last_token = self.last_refresh = monotonic()
        self.prediction = None
        self.recent_symbols = deque(maxlen=512)
        self.rank_buckets = [0] * 4
        self.encoding = True
        self.rank_count = self.rank_bytes = self.lora_bytes = 0
        self.rank_hits = self.rank_escapes = 0
        self.ratio_target = None
        self.ratio_points = []
        self.training_interrupted = False
        self.archive_summary = None
        self.stack = ExitStack()

    def __enter__(self):
        if self.dashboard:
            self.live = self.stack.enter_context(Live(
                get_renderable=self.render, console=self.console, screen=True, refresh_per_second=2,
                redirect_stdout=False, redirect_stderr=False,
            ))
            stream = LogStream(self)
            self.stack.enter_context(redirect_stdout(stream))
            self.stack.enter_context(redirect_stderr(stream))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def log(self, message):
        if self.dashboard:
            self.logs.append(f"{strftime('%H:%M:%S')}  {message}")
            self.refresh()
        else:
            print(message, file=sys.stderr, flush=True)

    def start(self, label, total=0, backend=None):
        self.label = label
        self.backend = backend
        self.total = total
        self.done = 0
        self.prediction = None
        self.recent_symbols.clear()
        self.rank_buckets = [0] * 4
        self.started = self.last_token = self.last_refresh = monotonic()
        self.log(f"{label}: 0/{total} tokens" if total else label)

    def step(self, codec, logits, token, ranks, *, encoding):
        if self.dashboard:
            for position, rank in enumerate(ranks, self.done + 1):
                self.recent_symbols.append((position, rank_symbol(rank)))
                self.rank_buckets[bisect_right((1, 5, RANK_TAIL), rank)] += 1
        if not self.advance(len(ranks)):
            return
        if self.dashboard:
            self.encoding = encoding
            self.prediction = codec.preview(logits, token, ranks[-1])
            actual, _, actual_rank, _, candidates = self.prediction
            if encoding:
                symbol = str(actual_rank) if actual_rank < RANK_TAIL else f"ESC +{actual_rank - RANK_TAIL}"
                prediction = f"Write {symbol}  ·  Actual {actual}  ·  Top {candidates[0][0]}"
            else:
                prediction = f"Read rank #{actual_rank}  →  {actual}"
            self.logs.append(f"{strftime('%H:%M:%S')}  {self.done:>6}  {prediction}")
            self.refresh()

    def advance(self, count):
        self.done += count
        now = monotonic()
        self.last_token = now
        if now - self.last_refresh < (0.2 if self.dashboard else 1) and self.done < self.total:
            return False
        self.last_refresh = now
        if not self.dashboard:
            self.log(f"{self.activity()}  {self.status()}")
        return True

    def record_encoding(self, count, rank_bytes, lora_bytes, hits, escapes):
        if self.dashboard:
            self.rank_count += count
            self.rank_bytes += rank_bytes
            self.lora_bytes += lora_bytes
            self.rank_hits += hits
            self.rank_escapes += escapes
            self.log(self.encoding_summary())

    def encoding_summary(self):
        return (f"{self.rank_count:,} token ranks → {self.rank_bytes:,} B"
                f"  ·  LoRA: {self.lora_bytes:,} B  ·  before zstd"
                f"  ·  #0: {self.rank_hits:,}  ·  ESC: {self.rank_escapes:,}")

    def ratio_checkpoint(self, label, size, source_size, adapter_size, rank_savings=0, zero_count=None):
        ratio = size / source_size
        best = min(ratio, self.ratio_points[-1][4]) if self.ratio_points else ratio
        self.ratio_points.append((label, size, adapter_size, ratio, best, rank_savings, zero_count))
        zeros = f", rank #0 {zero_count:,}" if zero_count is not None else ""
        self.log(f"{label}: {size:,} B ({ratio:.2%}), rank-only savings {rank_savings:+,} B"
                 f", LoRA {adapter_size:,} B{zeros} · best {best:.2%}")

    def ratio_curve(self, column, width=24):
        values = [row[column] for row in self.ratio_points]
        attempts = [row[3] for row in self.ratio_points]
        low, high = min(attempts), max(attempts)
        width = min(width, len(values))
        samples = [values[i * (len(values) - 1) // max(1, width - 1)] for i in range(width)]
        bars = "▁▂▃▄▅▆▇█"
        if high > low:
            return "".join(bars[round(7 * (value - low) / (high - low))] for value in samples)
        return "▄" * width

    def ratio_summary(self):
        initial, best = self.ratio_points[0][4], self.ratio_points[-1][4]
        status = "reached" if best <= self.ratio_target else "above target"
        return f"{self.ratio_curve(4)}  {initial:.2%} → {best:.2%} · target {self.ratio_target:.2%} ({status})"

    def lower_panel(self, height, width):
        if not self.ratio_points:
            return self.rank_panel(height, width)
        initial, best = self.ratio_points[0][4], self.ratio_points[-1][4]
        columns = min(24, max(3, width - 12))
        rows = [
            Text(f"Best {initial:.2%} → {best:.2%}   Goal {self.ratio_target:.2%}", style="bold cyan"),
            Text(f"Tried {self.ratio_curve(3, columns)}", style="yellow"),
            Text(f"Best  {self.ratio_curve(4, columns)}", style="cyan"),
            Text("Trial         #0     Total      Saved     LoRA", style="dim", no_wrap=True, overflow="ellipsis"),
        ]
        for label, size, adapter_size, _, _, savings, zero_count in self.ratio_points[-max(1, height - 4):]:
            zeros = f"{zero_count:,}" if zero_count is not None else ""
            rows.append(Text(f"{label:<11} {zeros:>6} {size:>7,} B {savings:>+6,} B {adapter_size:>6,} B",
                             no_wrap=True, overflow="ellipsis"))
        return Panel(Group(*rows), title="Compression target", border_style="cyan")

    def activity(self):
        return f"{self.label}  ·  {self.backend}" if self.backend else self.label

    def status(self):
        total, done = self.total, self.done
        if not total:
            return ""
        text = f"{done}/{total} tokens"
        now = monotonic()
        if done:
            rate = done / max(now - self.started, 0.001)
            eta = timedelta(seconds=round(max(0, total - done) / rate))
            text += f"  {rate:.1f} tok/s  ETA {eta}"
        waiting = now - self.last_token
        if done < total and waiting >= 2:
            text += f"  ·  waiting {waiting:.0f}s for next token"
        return text

    def refresh(self):
        self.live.refresh()

    def render(self):
        width, height = self.console.size
        side_by_side = width >= 96 and height >= 15
        body_height = max(1, height - 3)
        preview_height = min(16, body_height - 5) if height >= 15 else 0
        log_height = body_height if side_by_side else body_height - preview_height
        layout = Layout()
        visible = list(self.logs.copy())[-max(1, log_height - 2):]
        log = Panel(Group(*(Text(line, no_wrap=True, overflow="ellipsis") for line in visible)),
                    title="ztok · Live log", border_style="bright_black")
        body = Layout()
        if side_by_side:
            preview_width = min(68, max(46, width * 45 // 100))
            sidebar = Layout(size=preview_width)
            if body_height >= 24:
                preview_height = 16
                sidebar.split_column(
                    Layout(self.prediction_panel(preview_height - 2, preview_width), size=preview_height),
                    Layout(self.lower_panel(body_height - preview_height - 2, preview_width)),
                )
            else:
                sidebar.update(self.prediction_panel(body_height - 2, preview_width))
            body.split_row(Layout(log), sidebar)
        elif preview_height:
            panel = (self.lower_panel(preview_height - 2, width) if self.ratio_points else
                     self.prediction_panel(preview_height - 2, width))
            body.split_column(Layout(log),
                              Layout(panel, size=preview_height))
        else:
            body.update(log)
        footer = Group(Text(self.activity(), style="bold", no_wrap=True, overflow="ellipsis"),
                       Text(self.status(), no_wrap=True, overflow="ellipsis"),
                       ProgressBar(total=self.total or 1, completed=self.done))
        layout.split_column(body, Layout(footer, size=3))
        return layout

    def prediction_panel(self, height, width):
        title = "Encoding a token" if self.encoding else "Decoding a token"
        prediction = self.prediction
        if prediction is None:
            return Panel(Text("Waiting for the first token…", style="dim"), title=title)
        actual, token, rank, probability, candidates = prediction

        def line(label, value, style=""):
            text = Text(no_wrap=True, overflow="ellipsis")
            text.append(f"{label:<13}", style="dim")
            text.append(value, style=style)
            return text

        source = line("Input token" if self.encoding else "Restored", f"{actual}  (ID {token})", "bold cyan")
        ranking = line("Model rank", f"#{rank:,}  ·  {probability:.2%}")
        symbol = line("rANS symbol", str(rank_symbol(rank)), "bold yellow")
        if rank >= RANK_TAIL:
            tail = bytearray()
            append_rank(tail, rank - RANK_TAIL)
            symbol.append("  (ESC: rank ≥ 32)", style="yellow")
            remainder = line("Tail offset", f"+{rank - RANK_TAIL:,}  ·  hex {tail.hex(' ').upper()}")
        else:
            remainder = None
        if self.encoding:
            rows = [source, ranking, symbol]
            if remainder is not None:
                rows.append(remainder)
        else:
            rows = [symbol]
            if remainder is not None:
                rows.append(remainder)
            rows.extend((ranking, source))

        candidate_rows = max(0, min(5, height - len(rows) - 2))
        if candidate_rows:
            rows.extend((Text(), Text("Top candidates  ·  #0 = most likely", style="bold")))
        bar_width = min(16, max(4, (width - 26) // 2))
        for index, (value, candidate, chance) in enumerate(candidates[:candidate_rows]):
            bar = "━" * max(1, round(chance * bar_width)) if chance else ""
            row = Text(f"#{index}  {chance:>7.2%}  ", no_wrap=True, overflow="ellipsis")
            row.append(f"{bar:<{bar_width}}  ", style="green")
            row.append(value, style="bold cyan" if candidate == token else "")
            rows.append(row)
        if len(rows) + 3 <= height:
            rows.extend((Text(), Text("␠ marks a space in token text.", style="dim"),
                         Text("rANS packs all symbols into one stream.", style="dim")))
        return Panel(Group(*rows), title=title, border_style="cyan")

    def rank_panel(self, height, width):
        counts = self.rank_buckets.copy()
        total = sum(counts)
        if not total:
            return Panel(Text("Waiting for token ranks…", style="dim"), title="Rank distribution")

        rows = []
        bar_width = min(24, width - 34)
        labels = ("#0  Top hit", "#1–4", f"#5–{RANK_TAIL - 1}", f"#{RANK_TAIL}+ ESC")
        for label, count in zip(labels, counts):
            ratio = count / total
            row = Text(f"{label:<13} {ratio:>6.1%}  ", no_wrap=True, overflow="ellipsis")
            row.append(f"{'━' * round(ratio * bar_width):<{bar_width}}", style="cyan")
            row.append(f" {count:>8,}", style="dim")
            rows.append(row)
        visible_rows = height - len(rows) - 2
        if visible_rows > 0:
            columns = (width - 14) // 3
            symbols = list(self.recent_symbols.copy())[-visible_rows * columns:]
            rows.extend((Text(), Text("Token #    rANS symbols · 32 = ESC", style="bold")))
            for start in range(0, len(symbols), columns):
                batch = symbols[start:start + columns]
                row = Text(f"{batch[0][0]:>8,}  ", style="dim", no_wrap=True, overflow="ellipsis")
                for _, symbol in batch:
                    row.append(f"{symbol:>2} ", style="bold yellow" if symbol == RANK_TAIL else "default")
                rows.append(row)
        return Panel(Group(*rows), title="Rank distribution", border_style="bright_black")


class UnrankableText(ValueError):
    pass


class ModelRanker:
    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        torch.set_num_threads(CPU_THREADS)
        torch.use_deterministic_algorithms(True)
        self.device = device
        self.profile = None
        if device == "cuda":
            torch.set_float32_matmul_precision("highest")
            self.profile = {"type": "cuda", "cuda": torch.version.cuda,
                            "name": torch.cuda.get_device_name()}
        self.hardware = self.profile["name"] if self.profile else "CPU"
        self.torch = torch
        directory = model_directory()
        opts = {"local_files_only": True}
        print(f"Loading {MODEL} on {self.hardware}…", file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, **opts)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="eager", **opts
        ).to(device).eval()
        self.config = self.model.config.text_config
        self.cache = None
        self.batch_probe_peaks = {}

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def text(self, tokens):
        return self.tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def hidden(self, tokens):
        return self.hidden_batch([tokens])[0]

    def hidden_batch(self, batch):
        with self.torch.inference_mode():
            output = self.model.model(
                input_ids=self.torch.tensor(batch, dtype=self.torch.long, device=self.device),
                past_key_values=self.cache, use_cache=True,
            )
            self.cache = output.past_key_values
            return output.last_hidden_state

    def rank(self, logits, token):
        score = logits[token]
        # Softmax preserves order. Equal scores use ascending token IDs.
        above = (logits > score).count_nonzero()
        tied_before = (logits[:token] == score).count_nonzero()
        return (above + tied_before).item()

    def batch_ranks(self, logits, tokens):
        ids = self.torch.tensor(tokens, dtype=self.torch.long, device=self.device)[:, None]
        targets = logits.gather(1, ids)
        vocab = self.torch.arange(logits.size(1), device=self.device)
        better = (logits > targets) | ((logits == targets) & (vocab < ids))
        return better.sum(dim=1, dtype=self.torch.int32).tolist()

    def token_at_rank(self, logits, rank):
        if rank == 0:
            return logits.argmax().item()
        if rank < 128:
            score = logits.topk(rank + 1, sorted=False).values.min()
        elif logits.is_cuda:
            if rank < logits.numel() // 2:
                score = logits.topk(rank + 1, sorted=False).values.min()
            else:
                score = logits.topk(logits.numel() - rank, largest=False, sorted=False).values.max()
        else:
            score = logits.kthvalue(logits.numel() - rank).values
        above = (logits > score).count_nonzero().item()
        return (logits == score).nonzero()[rank - above, 0].item()

    def batch_tokens_at_rank(self, scores, ranks):
        tokens = scores[:len(ranks)].argmax(dim=1).tolist()
        for lane, rank in enumerate(ranks):
            if rank:
                tokens[lane] = self.token_at_rank(scores[lane], rank)
        return tokens

    def preview(self, logits, token, rank):
        cutoff = logits.topk(5, sorted=False).values.min()
        above = (logits > cutoff).nonzero().flatten()
        ties = (logits == cutoff).nonzero().flatten()[:5 - above.numel()]
        candidates = above.tolist() + ties.tolist()
        scores = logits[candidates + [token]]
        probabilities = (scores - logits.logsumexp(dim=0)).exp().tolist()
        ordered = sorted(zip(scores.tolist(), candidates, probabilities), key=lambda row: (-row[0], row[1]))
        def visible_token(index):
            return repr(self.text([index])).replace(" ", "␠")

        rows = [(visible_token(index), index, chance) for _, index, chance in ordered]
        return visible_token(token), token, rank, probabilities[-1], rows


def append_rank(stream, rank):
    while rank >= 128:
        stream.append((rank & 127) | 128)
        rank >>= 7
    stream.append(rank)


def read_rank(stream, offset, vocab_size):
    rank = 0
    for shift in range(0, (vocab_size - 1).bit_length(), 7):
        if offset == len(stream):
            raise ValueError("truncated rank stream")
        byte = stream[offset]
        offset += 1
        rank |= (byte & 127) << shift
        if byte < 128:
            if rank >= vocab_size or (shift and byte == 0):
                break
            return rank, offset
    raise ValueError("invalid token rank")


def rank_symbol(rank):
    return min(rank, RANK_TAIL)


def entropy_ranks(ranks):
    counts = Counter(map(rank_symbol, ranks)) or Counter({0: 1})
    total = sum(counts.values())
    frequencies = [counts[symbol] * (RANS_TOTAL - len(counts)) // total + 1
                   if symbol in counts else 0 for symbol in range(RANK_TAIL + 1)]
    frequencies[counts.most_common(1)[0][0]] += RANS_TOTAL - sum(frequencies)
    cdf = [0]
    header = bytearray()
    for frequency in frequencies:
        cdf.append(cdf[-1] + frequency)
        append_rank(header, frequency)
    state = RANS_BASE
    emitted = bytearray()
    for rank in reversed(ranks):
        symbol = rank_symbol(rank)
        frequency = frequencies[symbol]
        cutoff = ((RANS_BASE >> RANS_SCALE) << 8) * frequency
        while state >= cutoff:
            emitted.append(state & 255)
            state >>= 8
        state = (state // frequency << RANS_SCALE) + state % frequency + cdf[symbol]
    emitted.reverse()
    coded = state.to_bytes(4, "little") + bytes(emitted)
    append_rank(header, len(coded))
    tail = bytearray()
    for rank in ranks:
        if rank >= RANK_TAIL:
            append_rank(tail, rank - RANK_TAIL)
    return bytes(header) + coded + bytes(tail)


class RankEntropyReader:
    def __init__(self, payload):
        self.cdf = [0]
        offset = 0
        for _ in range(RANK_TAIL + 1):
            frequency, offset = read_rank(payload, offset, RANS_TOTAL + 1)
            self.cdf.append(self.cdf[-1] + frequency)
        if self.cdf[-1] != RANS_TOTAL:
            raise ValueError("invalid entropy rank frequencies")
        size, offset = read_rank(payload, offset, len(payload) + 1)
        if size < 4 or offset + size > len(payload):
            raise ValueError("invalid entropy rank stream length")
        self.coded = payload[offset:offset + size]
        self.tail = payload[offset + size:]
        self.offset, self.tail_offset = 4, 0
        self.state = int.from_bytes(self.coded[:4], "little")
        if not RANS_BASE <= self.state < (RANS_BASE << 8):
            raise ValueError("invalid entropy rank state")

    def read(self, vocab_size):
        slot = self.state & (RANS_TOTAL - 1)
        rank = bisect_right(self.cdf, slot) - 1
        self.state = (self.cdf[rank + 1] - self.cdf[rank]) * (self.state >> RANS_SCALE) + slot - self.cdf[rank]
        while self.state < RANS_BASE:
            if self.offset == len(self.coded):
                raise ValueError("truncated entropy rank stream")
            self.state = (self.state << 8) | self.coded[self.offset]
            self.offset += 1
        if rank == RANK_TAIL:
            tail, self.tail_offset = read_rank(self.tail, self.tail_offset, vocab_size - RANK_TAIL)
            rank += tail
        return rank

    def check_end(self):
        if self.state != RANS_BASE or self.offset != len(self.coded) or self.tail_offset != len(self.tail):
            raise ValueError("trailing entropy rank data")


class VarintRankReader:
    def __init__(self, payload):
        self.payload = payload
        self.offset = 0

    def read(self, vocab_size):
        rank, self.offset = read_rank(self.payload, self.offset, vocab_size)
        return rank

    def check_end(self):
        if self.offset != len(self.payload):
            raise ValueError("trailing varint rank data")


class ZeroRankReader:
    def __init__(self, count):
        self.remaining = count

    def read(self, vocab_size):
        if not self.remaining:
            raise ValueError("too many zero ranks requested")
        self.remaining -= 1
        return 0

    def check_end(self):
        if self.remaining:
            raise ValueError("unread zero ranks")


def lora_features(hidden):
    stride = max(1, hidden.shape[-1] // LORA_FEATURES)
    return hidden[..., ::stride][..., :LORA_FEATURES].contiguous()


class OutputLoRA:
    def __init__(self, codec, ids, a, b):
        self.codec = codec
        self.ids = codec.torch.tensor(ids, dtype=codec.torch.long, device=codec.device)
        self.a, self.b = a, b

    def logits(self, hidden):
        torch = self.codec.torch
        with torch.inference_mode():
            scores = self.codec.model.lm_head(hidden)
            adjustment = (lora_features(hidden) @ self.a.T) @ self.b.T
            scores[self.ids] = scores[self.ids] + adjustment
            return scores

    def batch_logits(self, hidden):
        with self.codec.torch.inference_mode():
            scores = self.codec.model.lm_head(hidden)
            scores[:, self.ids] += (lora_features(hidden) @ self.a.T) @ self.b.T
            return scores


def read_lora(codec, data):
    torch = codec.torch
    rank, maximum, offset = LORA_RANK, LORA_MAX_ROWS, 0
    if data.startswith(b"\0"):
        rank, offset = read_rank(data, 1, LORA_CAPACITIES[-1][0] + 1)
        maximum = LORA_CAPACITIES[-1][1]
        if not rank:
            raise ValueError("invalid LoRA rank")
    rows, offset = read_rank(data, offset, maximum + 1)
    if rows == 0:
        raise ValueError("empty LoRA adapter")
    ids = []
    for _ in range(rows):
        token, offset = read_rank(data, offset, codec.config.vocab_size)
        if ids and token <= ids[-1]:
            raise ValueError("invalid LoRA token order")
        ids.append(token)
    split = offset + 8 + rank * LORA_FEATURES
    if split + rows * rank != len(data):
        raise ValueError("invalid LoRA size")
    a_scale, b_scale = unpack_from("<ff", data, offset)
    if not all(isfinite(scale) and scale > 0 for scale in (a_scale, b_scale)):
        raise ValueError("invalid LoRA scale")
    a = torch.frombuffer(bytearray(data[offset + 8:split]), dtype=torch.int8).reshape(rank, LORA_FEATURES)
    b = torch.frombuffer(bytearray(data[split:]), dtype=torch.int8).reshape(rows, rank)
    return OutputLoRA(codec, ids, a.to(codec.device, torch.float32) * a_scale,
                      b.to(codec.device, torch.float32) * b_scale)


def block_batches(count, lanes):
    for start in range(0, count, LORA_CONTEXT * lanes):
        yield range(start, min(count, start + LORA_CONTEXT * lanes), LORA_CONTEXT)


def cuda_step_time(codec, context, token, lanes, capture):
    codec.cache = None
    inputs = [[token]] * lanes
    targets = [token] * lanes
    cuda = codec.torch.cuda
    try:
        codec.hidden_batch([context] * lanes)
        codec.hidden_batch(inputs)
        cuda.synchronize()
        start = monotonic()
        with codec.torch.inference_mode():
            for _ in range(8):
                hidden = codec.hidden_batch(inputs)[:, -1].contiguous()
                codec.batch_ranks(codec.model.lm_head(hidden), targets)
                if capture:
                    hidden.cpu()
        cuda.synchronize()
        return (monotonic() - start) / 8
    finally:
        codec.cache = None


def choose_batch_size(codec, prompt, tokens, limit, display=None, *, capture=True):
    if limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_BLOCK_BATCH):
        raise ValueError(f"batch size must be between 1 and {MAX_BLOCK_BATCH}")
    blocks = (len(tokens) + LORA_CONTEXT - 1) // LORA_CONTEXT
    lanes = min(blocks, limit or (MAX_BLOCK_BATCH if codec.device == "cuda" else 1))
    if codec.device != "cuda" or lanes == 1 or limit is not None:
        return lanes
    cuda = codec.torch.cuda
    codec.cache = None
    allocated = cuda.memory_allocated()
    free, _ = cuda.mem_get_info()
    reusable = cuda.memory_reserved() - allocated
    window = prompt + tokens[:LORA_CONTEXT - 1]
    peak = codec.batch_probe_peaks.get(len(window))
    if peak is None:
        cuda.reset_peak_memory_stats()
        try:
            # A full window conservatively bounds cache and temporary activations.
            codec.hidden_batch([window])
            peak = cuda.max_memory_allocated() - allocated
            codec.batch_probe_peaks[len(window)] = peak
        except codec.torch.OutOfMemoryError:
            return 1
        finally:
            codec.cache = None
    budget = free + reusable
    reserve = max(512 * 1024 * 1024, budget // 5)
    cap = max(1, min(lanes, (budget - reserve) // max(1, peak)))
    if blocks < 24 or cap < 4:
        return cap
    # Timing a few full prediction steps catches throughput drops below the memory limit.
    context = prompt + tokens[:LORA_CONTEXT // 2]
    token = tokens[LORA_CONTEXT // 2]
    candidates = sorted({cap, *(n for n in (4, 8, 16, 32) if n <= cap)})
    results = []
    for candidate in candidates:
        try:
            per_step = cuda_step_time(codec, context, token, candidate, capture)
        except codec.torch.OutOfMemoryError:
            codec.torch.cuda.empty_cache()
            break
        results.append((((blocks + candidate - 1) // candidate) * per_step, candidate, per_step))
    if not results:
        return 1
    _, chosen, _ = min(results)
    if display is not None:
        summary = ", ".join(f"{n}: {n / step:,.0f} tok/s" for _, n, step in results)
        display.log(f"CUDA batch probe ({summary}); selected {chosen}")
    return chosen


def rank_cost(rank):
    tail = 8 * max(1, ((rank - RANK_TAIL).bit_length() + 6) // 7) if rank >= RANK_TAIL else 0
    return log2(rank + 1) + tail


class EncodingFeatures:
    def __init__(self, torch, count, display):
        self.torch, self.count, self.display = torch, count, display
        self.tokens = []
        self.stack = ExitStack()
        self.tensor = self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()

    def append(self, hidden, tokens):
        rows = hidden.detach().cpu().contiguous()
        if not self.tokens:
            self.width = rows.size(1)
            self.dtype = rows.dtype
            self.row_bytes = self.width * rows.element_size()
            size = self.count * self.row_bytes
            if size <= FEATURE_RAM_LIMIT:
                self.tensor = self.torch.empty((self.count, self.width), dtype=self.dtype)
            else:
                directory = gettempdir()
                if size > disk_usage(directory).free:
                    raise OSError(f"feature cache requires {size:,} bytes in {directory}")
                self.file = self.stack.enter_context(TemporaryFile(dir=directory))
                self.display.log(f"Caching {size:,} B of model features in {directory}")
        if self.tensor is not None:
            self.tensor[len(self.tokens):len(self.tokens) + len(tokens)].copy_(rows)
        else:
            self.file.write(rows.numpy().tobytes())
        self.tokens.extend(tokens)

    def read(self, start, end):
        if self.tensor is not None:
            return self.tensor[start:end]
        self.file.seek(start * self.row_bytes)
        data = bytearray(self.file.read((end - start) * self.row_bytes))
        return self.torch.frombuffer(data, dtype=self.dtype).reshape(end - start, self.width)


def training_rows(features, ranks, allowed):
    rng = Random(0)
    hard, anchors = [], []
    costs = Counter()
    hits = 0
    for position, (rank, token) in enumerate(zip(ranks, features.tokens)):
        if rank and (not allowed or token in allowed):
            cost = rank_cost(rank)
            costs[token] += cost
            row = (cost, position, token)
            if len(hard) < LORA_HARD_SAMPLES:
                heappush(hard, row)
            elif row > hard[0]:
                heapreplace(hard, row)
        elif not rank:
            hits += 1
            slot = rng.randrange(hits)
            row = (0, position, token)
            if len(anchors) < LORA_ANCHOR_SAMPLES:
                anchors.append(row)
            elif slot < LORA_ANCHOR_SAMPLES:
                anchors[slot] = row
    return hard, anchors, costs


def pack_lora(ids, a, b):
    data = bytearray()
    if a.size(0) != LORA_RANK or len(ids) > LORA_MAX_ROWS:
        data.append(0)
        append_rank(data, a.size(0))
    append_rank(data, len(ids))
    for token in ids:
        append_rank(data, token)
    factors = [matrix.detach() for matrix in (a, b)]
    scales = [max(matrix.abs().max().item() / 127, 1e-8) for matrix in factors]
    data.extend(pack("<ff", *scales))
    for matrix, scale in zip(factors, scales):
        data.extend((matrix / scale).round().clamp(-127, 127).char().cpu().numpy().tobytes())
    return bytes(data)


def lora_storage_bytes(ids, rank):
    def width(value):
        return max(1, (value.bit_length() + 6) // 7)

    rows = len(ids)
    if not rows:
        return 0
    extended = 1 + width(rank) if rank != LORA_RANK or rows > LORA_MAX_ROWS else 0
    return extended + width(rows) + sum(map(width, ids)) + 8 + rank * (LORA_FEATURES + rows)


def cuda_workspace(codec):
    cuda = codec.torch.cuda
    free, _ = cuda.mem_get_info()
    return free + cuda.memory_reserved() - cuda.memory_allocated()


def training_tile(codec):
    if codec.device != "cuda":
        return 64
    # Leave room for the logits, comparisons, and reductions over the vocabulary.
    return min(64, max(1, cuda_workspace(codec) // (16 * codec.config.vocab_size)))


def prepare_calibration(codec, ids, calibration):
    torch = codec.torch
    selected = torch.tensor(ids, device=codec.device)
    batches = []
    tile = training_tile(codec)
    on_host = codec.device == "cuda" and cuda_workspace(codec) < len(calibration) * codec.config.vocab_size * 8
    with torch.no_grad():
        for left in range(0, len(calibration), tile):
            batch = calibration[left:left + tile]
            tokens, states = zip(*batch)
            hidden = torch.stack(states).to(codec.device)
            scores = codec.model.lm_head(hidden)
            batches.append((tokens, lora_features(hidden), scores.cpu() if on_host else scores,
                            scores[:, selected]))
    return batches


def checkpoint_score(codec, data, batches, selected):
    adapter = read_lora(codec, data) if data else None
    ranks = []
    with codec.torch.no_grad():
        for tokens, features, scores, base in batches:
            scores = scores.to(codec.device)
            scores[:, selected] = base
            if adapter is not None:
                scores[:, adapter.ids] += (features @ adapter.a.T) @ adapter.b.T
            ranks.extend(codec.batch_ranks(scores, tokens))
    return -ranks.count(0), sum(rank >= RANK_TAIL for rank in ranks), sum(map(rank_cost, ranks))


def gated_checkpoint(ids, a, b, rank_gate, row_gate, strength):
    effective = b.detach() * strength
    if rank_gate is None:
        return pack_lora(ids, a, effective)
    columns = rank_gate.detach() >= 0
    rows = row_gate.detach() >= 0
    if not columns.any() or not rows.any():
        return b""
    kept_ids = [token for token, keep in zip(ids, rows.tolist()) if keep]
    effective = effective * rank_gate.detach().sigmoid() * row_gate.detach().sigmoid()[:, None]
    return pack_lora(kept_ids, a[columns], effective[rows][:, columns])


def train_lora(codec, tape, ranks, display, previous, *, max_steps=DEFAULT_LORA_STEPS, capacity=None,
               byte_budget=None):
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("LoRA training steps must be a positive integer")
    torch = codec.torch
    adapter = read_lora(codec, previous) if previous is not None else None
    previous_ids = adapter.ids.tolist() if adapter is not None else []
    rank, row_limit = capacity or (LORA_RANK, LORA_MAX_ROWS)
    hard, anchors, costs = training_rows(tape, ranks, set(previous_ids) if capacity is None else set())
    if not hard:
        return previous
    present = {row[2] for row in hard}
    priority_ids = [token for token, _ in costs.most_common() if token in present]
    ids = (list(dict.fromkeys(previous_ids + priority_ids))[:row_limit] if capacity else
           previous_ids or priority_ids[:row_limit])
    if byte_budget is not None:
        while ids and lora_storage_bytes(ids, rank) > byte_budget:
            ids.pop()
        if not ids:
            return previous
    ids.sort()
    positions = Random(0).sample(range(len(ranks)), min(256, len(ranks)))
    calibration = [(tape.tokens[i], tape.read(i, i + 1)[0]) for i in sorted(positions)]
    a = 0.05 * torch.eye(LORA_FEATURES, device=codec.device)[:rank].clone()
    b = torch.zeros((len(ids), rank), device=codec.device)
    rank_gate = row_gate = None
    if capacity is not None:
        rank_gate = torch.full((rank,), 1.0, device=codec.device, requires_grad=True)
        row_gate = torch.full((len(ids),), 1.0, device=codec.device, requires_grad=True)
    if adapter is not None:
        old_rank = min(adapter.a.size(0), rank)
        a[:old_rank] = adapter.a[:old_rank]
        for row, token in enumerate(previous_ids):
            if token in ids:
                b[ids.index(token), :old_rank] = adapter.b[row, :old_rank]
        if capacity is not None:
            b /= rank_gate.detach()[0].sigmoid() ** 2
    a.requires_grad_()
    b.requires_grad_()
    best = previous or (b"" if capacity else pack_lora(ids, a, b))
    if hard:
        columns = {token: index for index, token in enumerate(ids)}
        selected = torch.tensor(ids, device=codec.device)
        samples = sorted((row for row in hard if row[2] in columns), key=lambda row: row[1]) + anchors
        display.start(f"Training rank-{rank} LoRA on {len(samples):,} selected tokens")
        features, bases, outside, originals = [], [], [], []
        tile = training_tile(codec)
        with torch.no_grad():
            for left in range(0, len(samples), tile):
                batch = samples[left:left + tile]
                hidden = torch.stack([tape.read(row[1], row[1] + 1)[0] for row in batch]).to(codec.device)
                lookup = torch.tensor([row[2] for row in batch], device=codec.device)[:, None]
                scores = codec.model.lm_head(hidden)
                features.append(lora_features(hidden))
                originals.append(scores.gather(1, lookup).flatten())
                bases.append(scores[:, selected])
                scores[:, selected] = -torch.inf
                scores.scatter_(1, lookup, -torch.inf)
                outside.append(scores.topk(RANK_TAIL, dim=1, sorted=False).values)
        x, base, rivals, targets = map(torch.cat, (features, bases, outside, originals))
        target_cols = torch.tensor([columns.get(row[2], -1) for row in samples], device=codec.device)
        selected_target = target_cols[:, None] == torch.arange(len(ids), device=codec.device)
        weights = torch.tensor([1 + row[0] / 8 if row[0] else 8 for row in samples], device=codec.device)
        batches = prepare_calibration(codec, ids, calibration)
        baseline = best_score = checkpoint_score(codec, best, batches, selected)
        sample_scale = 8 * len(calibration) / len(ranks)
        def objective(data, score):
            return (score[0], score[2] + len(data) * sample_scale, score[1]) if capacity else score

        best_objective = objective(best, best_score)
        best_step = 0
        trial = trial_score = None
        trial_step = 0
        patience = max(48, max_steps * 3 // 8)
        variables = [a, b]
        if capacity is not None:
            variables.extend((rank_gate, row_gate))
            row_cost = torch.tensor([max(1, (token.bit_length() + 6) // 7) for token in ids],
                                    device=codec.device)
        optimizer = torch.optim.AdamW(variables, lr=0.035)
        initial_loss = None
        for step in range(1, max_steps + 1):
            optimizer.zero_grad()
            effective = b
            if capacity is not None:
                keep_rank, keep_rows = rank_gate.sigmoid(), row_gate.sigmoid()
                effective = b * keep_rank * keep_rows[:, None]
            adjusted = base + (x @ a.T) @ effective.T
            target_delta = ((adjusted - base) * selected_target).sum(dim=1)
            competitors = torch.cat((rivals, adjusted.masked_fill(selected_target, -torch.inf)), dim=1)
            strongest = competitors.topk(RANK_TAIL, dim=1).values
            margins = torch.nn.functional.softplus(strongest - (targets + target_delta)[:, None])
            loss = ((2 * margins[:, 0] + margins.mean(dim=1) + margins[:, -1]) * weights).mean()
            if capacity is not None:
                expected_bytes = keep_rank.sum() * (LORA_FEATURES + keep_rows.sum()) + (keep_rows * row_cost).sum()
                loss += expected_bytes * (8 * log(2) / len(ranks))
            if initial_loss is None:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()
            if step % 8 == 0 or step == max_steps:
                for strength in (1, 0.5):
                    candidate = gated_checkpoint(ids, a, b, rank_gate, row_gate, strength)
                    if byte_budget is not None and len(candidate) > byte_budget:
                        continue
                    score = checkpoint_score(codec, candidate, batches, selected)
                    key = objective(candidate, score)
                    if trial_score is None or key < trial_score:
                        trial, trial_score = candidate, key
                        trial_step = step
                    if (capacity or score[1] <= baseline[1]) and key < best_objective:
                        best, best_score, best_step = candidate, score, step
                        best_objective = key
                if best_step == step:
                    display.log(f"LoRA step {step}: {-best_score[0]:,}/{len(calibration):,} rank #0,"
                                f" {best_score[1]:,} ESC")
                if -best_score[0] == len(ranks) or step - best_step >= patience:
                    break
        display.log(f"Rank training loss {initial_loss:.3f} → {loss.item():.3f} after {step} steps")
        display.log(f"Selected step {best_step}: rank #0 {-baseline[0]:,} → {-best_score[0]:,}/{len(calibration):,}"
                    f", ESC {baseline[1]:,} → {best_score[1]:,}")
        if best_step == 0:
            display.log(f"Testing step {trial_step} on the complete rank stream")
            return trial
    return best


def batch_rank_stream(codec, prompt, display, adapter, count, lanes, *, tokens=None, reader=None,
                      tape=None, contiguous=False):
    encoding = reader is None
    result = [] if encoding else [0] * count
    for starts in block_batches(count, lanes):
        codec.cache = None
        pending = [prompt] * len(starts)
        longest = min(LORA_CONTEXT, count - starts[0])
        for offset in range(longest):
            hidden = codec.hidden_batch(pending)[:, -1]
            if contiguous:
                hidden = hidden.contiguous()
            if adapter is None:
                with codec.torch.inference_mode():
                    scores = codec.model.lm_head(hidden)
            else:
                scores = adapter.batch_logits(hidden)
            active = len(starts) - (starts[-1] + offset >= count)
            positions = [start + offset for start in starts[:active]]
            if encoding:
                next_tokens = [tokens[position] for position in positions]
                ranks = codec.batch_ranks(scores[:active], next_tokens)
                if tape is not None:
                    tape.append(hidden[:active], next_tokens)
                result.extend(ranks)
            else:
                ranks = [reader.read(codec.config.vocab_size) for _ in positions]
                next_tokens = codec.batch_tokens_at_rank(scores, ranks)
                for position, token in zip(positions, next_tokens):
                    result[position] = token
            display.step(codec, scores[active - 1], next_tokens[-1], ranks, encoding=encoding)
            pending = [[token] for token in next_tokens]
            if active != len(starts):
                # Preserve the exact batch shape after the final, shorter lane has ended.
                pending.append([prompt[-1]])
    codec.cache = None
    return result


def rerank_cached(codec, tape, adapter, count, lanes, display):
    ranks = []
    position = 0
    for starts in block_batches(count, lanes):
        end = position + min(len(starts) * LORA_CONTEXT, count - starts[0])
        hidden = tape.read(position, end).to(codec.device)
        longest = min(LORA_CONTEXT, count - starts[0])
        left = 0
        for offset in range(longest):
            active = len(starts) - (starts[-1] + offset >= count)
            targets = tape.tokens[position:position + active]
            states = hidden[left:left + active]
            if active != len(starts):
                states = codec.torch.cat((states, states[:1]))
            scores = adapter.batch_logits(states)
            step = codec.batch_ranks(scores[:active], targets)
            ranks.extend(step)
            display.advance(active)
            left += active
            position += active
    return ranks


def rank_summary(ranks):
    return -ranks.count(0), sum(rank >= RANK_TAIL for rank in ranks)


def slim_lora_trial(adapter, tokens, baseline, ranks, byte_budget):
    ids = adapter.ids.tolist()
    rank = adapter.a.size(0)
    columns = min(max(1, rank // 2), max(1, (byte_budget - 12) // (LORA_FEATURES + 3)))
    rows = min(16, (len(ids) + 1) // 2, max(1, (byte_budget - 12 - columns * LORA_FEATURES) // (columns + 3)))
    if rows == len(ids) and columns == rank:
        return None

    gains = dict.fromkeys(ids, 0.)
    for token, before, after in zip(tokens, baseline, ranks):
        if before != after and token in gains:
            gains[token] += rank_cost(before) - rank_cost(after)
    strengths = adapter.b.norm(dim=1).tolist()
    keep_rows = sorted(sorted(range(len(ids)), key=lambda i: (gains[ids[i]], strengths[i]), reverse=True)[:rows])
    importance = adapter.a.norm(dim=1) * adapter.b[keep_rows].norm(dim=0)
    keep_columns = importance.topk(columns).indices.sort().values
    return pack_lora([ids[i] for i in keep_rows], adapter.a[keep_columns], adapter.b[keep_rows][:, keep_columns])


def target_rounds(codec, tape, base_ranks, lanes, display, lora_steps, rounds, target, source_size, measure):
    budget = int(Fraction(str(target)) * source_size)
    count = len(base_ranks)
    best, best_ranks = b"", base_ranks
    baseline_size = best_size = best_rank_size = measure(best_ranks, best)
    qualified = None
    qualified_key = (0, float("inf"))

    def consider(data, ranks, size, label, rank_size):
        nonlocal best, best_ranks, best_size, qualified, qualified_key
        zeros = ranks.count(0)
        display.ratio_checkpoint(label, size, source_size, len(data), baseline_size - rank_size, zeros)
        if size < best_size:
            best, best_ranks, best_size = data, ranks, size
        if size <= budget and (-zeros, size) < qualified_key:
            qualified, qualified_key = (data, ranks), (-zeros, size)

    def finish():
        if qualified is not None:
            display.log(f"Selected {-qualified_key[0]:,}/{count:,} rank #0 within {qualified_key[1]:,} B")
            return qualified
        return best, best_ranks

    display.ratio_target = float(target)
    display.ratio_points.clear()
    display.log(f"LoRA budget: {budget:,} B before zstd")
    consider(best, best_ranks, best_size, "base", best_size)
    if not rounds:
        return finish()
    if not any(base_ranks):
        display.log("Every token already ranks first; an adapter cannot improve the rank stream")
        return finish()
    cheapest_id = min(tape.tokens)
    if budget < lora_storage_bytes([cheapest_id], 1):
        display.log("The LoRA budget cannot fit even one rank component and one output row")
        return finish()
    capacities = LORA_CAPACITIES if budget >= lora_storage_bytes([cheapest_id], LORA_RANK) else ((1, LORA_MAX_ROWS),)
    working, working_ranks = None, base_ranks
    stalled = 0
    closest_trial = float("inf")
    try:
        for capacity in capacities:
            if lora_storage_bytes([cheapest_id], capacity[0]) > budget:
                display.log("The next LoRA rank does not fit the byte budget")
                break
            previous_size, previous_rank_size, previous_trial = best_size, best_rank_size, closest_trial
            previous_zeros = qualified_key[0]
            for attempt in range(1, rounds + 1):
                if qualified_key[0] == -count:
                    return finish()
                steps = (lora_steps * attempt + rounds - 1) // rounds
                label = f"r{capacity[0]}·{steps}"
                trained = train_lora(codec, tape, working_ranks, display, working, max_steps=steps,
                                     capacity=capacity, byte_budget=budget)
                if trained and len(trained) > budget:
                    continue
                fresh = trained and trained != working
                if fresh:
                    display.start(f"Testing compression · {label}", len(base_ranks), codec.hardware)
                    ranks = rerank_cached(codec, tape, read_lora(codec, trained), len(base_ranks), lanes, display)
                    working, working_ranks = trained, ranks
                elif not trained:
                    working, working_ranks = None, base_ranks
                data = working or b""
                size = measure(working_ranks, data)
                rank_size = measure(working_ranks, b"") if data else size
                if data:
                    closest_trial = min(closest_trial, size)
                best_rank_size = min(best_rank_size, rank_size)
                makes_smaller = size < best_size
                consider(data, working_ranks, size, label, rank_size)
                if qualified_key[0] == -count:
                    return finish()
                if fresh and not makes_smaller:
                    savings = max(0, baseline_size - rank_size)
                    adapter_cost = max(1, size - rank_size)
                    byte_budget = min(budget, len(data) * savings // adapter_cost)
                    slim = slim_lora_trial(read_lora(codec, data), tape.tokens, base_ranks, working_ranks, byte_budget)
                    if not slim or slim == data or len(slim) > budget:
                        continue
                    thin_label = f"slim {label}"
                    display.start(f"Testing smaller adapter · {thin_label}", len(base_ranks), codec.hardware)
                    ranks = rerank_cached(codec, tape, read_lora(codec, slim), len(base_ranks), lanes, display)
                    slim_size = measure(ranks, slim)
                    slim_rank_size = measure(ranks, b"")
                    closest_trial = min(closest_trial, slim_size)
                    best_rank_size = min(best_rank_size, slim_rank_size)
                    consider(slim, ranks, slim_size, thin_label, slim_rank_size)
                    if slim_size < size:
                        working, working_ranks = slim, ranks
            if (best_size < previous_size or qualified_key[0] < previous_zeros
                    or (best_rank_size < previous_rank_size and closest_trial < previous_trial)):
                stalled = 0
            else:
                stalled += 1
                working, working_ranks = best or None, best_ranks
                if stalled == 2:
                    display.log("Two capacity levels made no progress toward a smaller archive; stopping")
                    break
    except KeyboardInterrupt:
        display.training_interrupted = True
        display.log("Training interrupted; writing the best complete candidate found")
    return finish()


def encode_rounds(codec, prompt, tokens, lanes, display, label, lora_steps, rounds, target=None):
    count = len(tokens)
    with EncodingFeatures(codec.torch, count, display) as tape:
        display.start(f"{label} · base pass", count, f"{codec.hardware} · batch {lanes}")
        ranks = batch_rank_stream(codec, prompt, display, None, count, lanes, tokens=tokens,
                                  tape=tape if rounds else None, contiguous=True)
        base_ranks = ranks
        if target is not None:
            adapter, ranks = target_rounds(codec, tape, base_ranks, lanes, display, lora_steps, rounds, *target)
            return adapter, ranks, base_ranks
        best_hits, best_escapes = rank_summary(ranks)
        display.log(f"Base pass: {-best_hits:,}/{count:,} rank #0, {best_escapes:,} ESC")
        best, initial_escapes = None, best_escapes
        working, working_ranks = None, ranks
        for round_number in range(1, rounds + 1):
            if -best_hits == count:
                break
            display.log(f"LoRA round {round_number}/{rounds}")
            trained = train_lora(codec, tape, working_ranks, display, working, max_steps=lora_steps)
            if trained is None or trained == working:
                continue
            display.start(f"Reranking cached features · round {round_number}/{rounds}", count, codec.hardware)
            candidate = rerank_cached(codec, tape, read_lora(codec, trained), count, lanes, display)
            hits, escapes = rank_summary(candidate)
            display.log(f"Round {round_number}: {-hits:,}/{count:,} rank #0, {escapes:,} ESC")
            working, working_ranks = trained, candidate
            score = (hits, escapes, len(entropy_ranks(candidate)))
            prior_score = (best_hits, best_escapes, len(entropy_ranks(ranks)))
            if escapes <= initial_escapes and score < prior_score:
                best, ranks, best_hits, best_escapes = trained, candidate, hits, escapes
        return best or b"", ranks, base_ranks


def read_split_table(payload, count):
    splits = []
    position = offset = 0
    while True:
        delta, offset = read_rank(payload, offset, count + 1)
        if delta == 0:
            if not splits:
                raise ValueError("empty adaptive split table")
            return splits, payload[offset:]
        position += delta
        if position >= count:
            raise ValueError("adaptive split is outside the token stream")
        splits.append(position)


def lora_ranks(codec, prompt, display, adapter, reader, count, splits):
    history = deque(prompt, maxlen=RESUME_CONTEXT)
    pending = list(history)
    result = []
    next_split = iter(splits)
    split = next(next_split, None)
    block_start = 0
    for position in range(count):
        if position == 0 or position == split or position - block_start == LORA_CONTEXT:
            codec.cache = None
            pending = list(history)
            block_start = position
            if position == split:
                split = next(next_split, None)
        logits = adapter.logits(codec.hidden(pending)[-1])
        rank = reader.read(codec.config.vocab_size)
        token = codec.token_at_rank(logits, rank)
        result.append(token)
        display.step(codec, logits, token, (rank,), encoding=False)
        history.append(token)
        pending = [token]
    return result


def device_for(request):
    if request == "cpu":
        return "cpu"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if request == "cuda":
        raise ValueError("this operation requires CUDA-enabled PyTorch and an available NVIDIA GPU")
    return "cpu"


@lru_cache(maxsize=1)
def ranker(device):
    return ModelRanker(device)


def encoder_ranker(request, display):
    device = device_for(request)
    if device != "cuda" or request == "cuda":
        return ranker(device)
    from torch import OutOfMemoryError, cuda

    try:
        return ranker(device)
    except OutOfMemoryError:
        display.log("CUDA memory cannot fit the model; using CPU")
    cuda.empty_cache()
    return ranker("cpu")


def compact_profile(profile):
    metadata = json.dumps([runtime_versions(), profile], sort_keys=True, separators=(",", ":"))
    return sha256(metadata.encode("utf-8")).digest()[:16]


def compact_rank_streams(ranks, adapter, prefix, digest, lanes, profile):
    prefix_bytes = prefix.encode("utf-8")
    header = bytearray()
    for field in (len(ranks), lanes, len(adapter), len(prefix_bytes)):
        append_rank(header, field)
    body = bytes(header) + compact_profile(profile) + digest + prefix_bytes + adapter
    flags = int(profile is not None)
    if not any(ranks):
        yield COMPACT_LORA_MAGIC + bytes([flags | 4]) + body, 0, "all-zero"
        return
    coded = entropy_ranks(ranks)
    yield COMPACT_LORA_MAGIC + bytes([flags]) + body + coded, len(coded), "rANS"
    varints = bytearray()
    for rank in ranks:
        append_rank(varints, rank)
    yield COMPACT_LORA_MAGIC + bytes([flags | 2]) + body + varints, len(varints), "varint"


def encode_text(source, prefix, display, label, device, lora_steps, batch_size, lora_rounds, measure,
                target_ratio=None, original_size=None):
    if type(lora_rounds) is not int or lora_rounds < 0:
        raise ValueError("LoRA rounds must be a non-negative integer")
    text = source.decode("utf-8")
    if not text.startswith(prefix):
        raise ValueError("the input must start with the specified prefix")
    digest = sha256(source).hexdigest()
    if text == prefix or (not prefix and looks_random(source)):
        display.log(f"{label}: skipping the model for empty or high-entropy UTF-8")
        return RAW_MAGIC + digest.encode("ascii") + b"\n" + source, 0, len(source)
    source_size = original_size or len(source)
    if lora_rounds and source_size < MIN_LORA_SOURCE_BYTES:
        lora_rounds = 0
        display.log(f"Skipping LoRA training for a {source_size:,} B file; using base-model ranks")
    codec = encoder_ranker(device, display)
    suffix = text[len(prefix):]
    tokens = codec.tokens(suffix)
    if not tokens or codec.text(tokens) != suffix:
        raise UnrankableText("the tokenizer cannot round-trip this input exactly")
    prompt = (codec.tokens(prefix) or [codec.config.eos_token_id])[-RESUME_CONTEXT:]
    lanes = choose_batch_size(codec, prompt, tokens, batch_size, display, capture=bool(lora_rounds))
    display.log(f"Block batch size: {lanes}")
    while True:
        try:
            target = None
            if target_ratio is not None:
                def measure_ranks(order, adapter):
                    return min(measure(stream) for stream, _, _ in compact_rank_streams(
                        order, adapter, prefix, bytes.fromhex(digest), lanes, codec.profile
                    ))
                target = (target_ratio, source_size, measure_ranks)
            trained, ranks, base_ranks = encode_rounds(codec, prompt, tokens, lanes, display, label,
                                                       lora_steps, lora_rounds, target)
        except codec.torch.OutOfMemoryError:
            codec.cache = None
            if codec.device != "cuda" or (lanes == 1 and device != "auto"):
                raise
        else:
            break
        codec.torch.cuda.empty_cache()
        if lanes == 1:
            display.log("CUDA memory cannot fit one block; using CPU")
            codec = ranker("cpu")
        else:
            lanes //= 2
            display.log(f"CUDA out of memory; retrying with {lanes} blocks per batch")
    options = [(ranks, trained)] if target_ratio is not None else [(base_ranks, b"")]
    if trained and target_ratio is None:
        options.append((ranks, trained))
    candidates = (
        (inner, rank_bytes, rank_codec, order, adapter)
        for order, adapter in options
        for inner, rank_bytes, rank_codec in compact_rank_streams(
            order, adapter, prefix, bytes.fromhex(digest), lanes, codec.profile
        )
    )
    inner, rank_bytes, rank_codec, ranks, adapter = min(candidates, key=lambda candidate: measure(candidate[0]))
    if trained and not adapter:
        display.log("Base-model ranks produce a smaller archive than the trained adapter")
    trained = adapter
    display.log(f"Stored output LoRA: {len(trained)} B")
    hits = ranks.count(0)
    escapes = sum(rank >= RANK_TAIL for rank in ranks)
    display.log(f"Encoded ranks ({rank_codec}): {hits:,}/{len(ranks):,} rank #0, {escapes:,} ESC")
    display.record_encoding(len(ranks), rank_bytes, len(trained), hits, escapes)
    return inner, len(tokens), len(trained) + rank_bytes


def encode(source, prefix, display, label="Encoding", device="auto", *, lora_steps=DEFAULT_LORA_STEPS,
           batch_size=None, lora_rounds=DEFAULT_LORA_ROUNDS, measure=len, target_ratio=None):
    if target_ratio is not None and not 0 < target_ratio <= 1:
        raise ValueError("target ratio must be greater than 0 and at most 1")
    original_size = len(source)
    prefix_bytes = prefix.encode("utf-8")
    digests = bytearray()
    side = b""
    if HASH_TAG in source and HASH_MARKER not in source and source.startswith(prefix_bytes):
        def replace_hash(match):
            digests.extend(bytes.fromhex(match[1].decode("ascii")))
            return HASH_MARKER

        text = prefix_bytes + HASH_PATTERN.sub(replace_hash, source[len(prefix_bytes):])
        if digests:
            count = bytearray()
            append_rank(count, len(digests) // 32)
            side = HASH_MAGIC + sha256(source).digest() + count + digests
            source = text
            display.log(f"Packing {len(digests) // 32:,} SHA-256 values into {len(digests):,} B")
    stream, count, size = encode_text(source, prefix, display, label, device, lora_steps, batch_size,
                                      lora_rounds, lambda inner: measure(side + inner), target_ratio, original_size)
    return side + stream, count, len(side) + size


def decode_compact(payload, display, label):
    if not payload or payload[0] & ~7 or (payload[0] & 6) == 6:
        raise ValueError("invalid compact rank flags")
    flags = payload[0]
    count, offset = read_rank(payload, 1, 1 << 63)
    lanes, offset = read_rank(payload, offset, MAX_BLOCK_BATCH + 1)
    size, offset = read_rank(payload, offset, MAX_LORA_BYTES + 1)
    prefix_size, offset = read_rank(payload, offset, len(payload) + 1)
    max_lanes = min(MAX_BLOCK_BATCH, (count + LORA_CONTEXT - 1) // LORA_CONTEXT)
    end = offset + 48 + prefix_size
    rank_start = end + size
    zero_ranks = bool(flags & 4)
    if not 1 <= lanes <= max_lanes or not (
        rank_start == len(payload) if zero_ranks else rank_start < len(payload)
    ):
        raise ValueError("invalid compact rank header")
    fingerprint = payload[offset:offset + 16]
    digest = payload[offset + 16:offset + 48]
    prefix = payload[offset + 48:end].decode("utf-8")
    codec = ranker(device_for("cuda" if flags & 1 else "cpu"))
    if compact_profile(codec.profile) != fingerprint:
        raise ValueError("decoding requires the original runtime versions and device profile")
    adapter = read_lora(codec, payload[end:end + size]) if size else None
    if zero_ranks:
        reader = ZeroRankReader(count)
    else:
        rank_reader = VarintRankReader if flags & 2 else RankEntropyReader
        reader = rank_reader(payload[rank_start:])
    prompt = (codec.tokens(prefix) or [codec.config.eos_token_id])[-RESUME_CONTEXT:]
    display.start(label, count, f"{codec.hardware} · batch {lanes}")
    tokens = batch_rank_stream(codec, prompt, display, adapter, count, lanes, reader=reader, contiguous=True)
    reader.check_end()
    source = (prefix + codec.text(tokens)).encode("utf-8")
    if sha256(source).digest() != digest:
        raise ValueError("decoded text checksum mismatch")
    return source


def decode_text(inner, display, label):
    if inner.startswith(COMPACT_LORA_MAGIC):
        return decode_compact(inner[len(COMPACT_LORA_MAGIC):], display, label)
    if inner.startswith(RAW_MAGIC):
        digest, separator, source = inner[len(RAW_MAGIC):].partition(b"\n")
        if not separator or sha256(source).hexdigest().encode("ascii") != digest:
            raise ValueError("decoded text checksum mismatch")
        return source
    if inner.startswith(CACHED_LORA_MAGIC):
        magic = CACHED_LORA_MAGIC
    elif inner.startswith(PACKED_LORA_MAGIC):
        magic = PACKED_LORA_MAGIC
    elif inner.startswith(BATCH_LORA_MAGIC):
        magic = BATCH_LORA_MAGIC
    elif inner.startswith(ADAPTIVE_LORA_MAGIC):
        magic = ADAPTIVE_LORA_MAGIC
    elif inner.startswith(LORA_MAGIC):
        magic = LORA_MAGIC
    else:
        raise ValueError("expected a Qwen LoRA stream")
    header, separator, payload = inner[len(magic):].partition(b"\n")
    if not separator:
        raise ValueError("missing LoRA header")
    metadata = json.loads(header)
    if not isinstance(metadata, dict):
        raise ValueError("invalid LoRA header")
    prefix, count, digest = (metadata.get(key) for key in ("prefix", "tokens", "sha256"))
    size = metadata.get("adapter_bytes")
    if not isinstance(prefix, str) or type(count) is not int or count < 0:
        raise ValueError("invalid prefix or token count")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("invalid original text checksum")
    if type(size) is not int or not 0 < size <= min(512, len(payload)):
        raise ValueError("invalid LoRA adapter size")
    packed = magic in (PACKED_LORA_MAGIC, CACHED_LORA_MAGIC)
    if not packed and (metadata.get("model"), metadata.get("revision"), metadata.get("level")) != (
        MODEL, REVISION, 3
    ):
        raise ValueError("unsupported model or LoRA level")
    if metadata.get("runtime") != runtime_versions():
        raise ValueError(f"decoding requires the encoder's runtime versions: {metadata.get('runtime')}")
    profile = metadata.get("device")
    if profile is not None and (not isinstance(profile, dict) or profile.get("type") != "cuda"):
        raise ValueError("unsupported inference device in the archive")
    splits = ()
    lanes = metadata.get("lanes")
    batched = packed or magic == BATCH_LORA_MAGIC
    max_lanes = min(MAX_BLOCK_BATCH, (count + LORA_CONTEXT - 1) // LORA_CONTEXT)
    if batched and (type(lanes) is not int or not 1 <= lanes <= max_lanes):
        raise ValueError("invalid block batch size or token count")
    if magic == ADAPTIVE_LORA_MAGIC:
        splits, payload = read_split_table(payload, count)
        if size > len(payload):
            raise ValueError("truncated adaptive rank stream")
    codec = ranker(device_for("cuda" if profile else "cpu"))
    if profile != codec.profile:
        raise ValueError(f"decoding requires the encoder's device profile: {profile}")
    trained = read_lora(codec, payload[:size])
    rank_codec = metadata.get("rank_codec", "rans") if packed else "rans"
    if rank_codec == "varint":
        reader = VarintRankReader(payload[size:])
    elif rank_codec == "rans":
        reader = RankEntropyReader(payload[size:])
    else:
        raise ValueError("unknown rank stream codec")
    prompt = (codec.tokens(prefix) or [codec.config.eos_token_id])[-RESUME_CONTEXT:]
    if batched:
        display.start(label, count, f"{codec.hardware} · batch {lanes}")
        tokens = batch_rank_stream(codec, prompt, display, trained, count, lanes, reader=reader,
                                   contiguous=magic == CACHED_LORA_MAGIC)
    else:
        display.start(label, count, codec.hardware)
        tokens = lora_ranks(codec, prompt, display, trained, reader, count, splits)
    reader.check_end()
    source = (prefix + codec.text(tokens)).encode("utf-8")
    if sha256(source).hexdigest() != digest:
        raise ValueError("decoded text checksum mismatch")
    return source


def decode(inner, display, label="Decoding"):
    if not inner.startswith(HASH_MAGIC):
        return decode_text(inner, display, label)
    payload = inner[len(HASH_MAGIC):]
    if len(payload) <= 32:
        raise ValueError("truncated SHA-256 stream")
    count, start = read_rank(payload, 32, len(payload) // 32 + 1)
    end = start + 32 * count
    if not count or end >= len(payload):
        raise ValueError("invalid SHA-256 stream length")
    text = decode_text(payload[end:], display, label)
    parts = text.split(HASH_MARKER)
    if len(parts) != count + 1:
        raise ValueError("SHA-256 placeholder count mismatch")
    output = bytearray(parts[0])
    for position, part in enumerate(parts[1:]):
        digest_offset = start + position * 32
        output.extend(HASH_TAG)
        output.extend(payload[digest_offset:digest_offset + 32].hex().encode("ascii"))
        output.extend(part)
    if sha256(output).digest() != payload[:32]:
        raise ValueError("decoded text checksum mismatch")
    return bytes(output)


def looks_random(data):
    if len(data) < 1024:
        return False
    size = min(2048, len(data))
    for start in {0, (len(data) - size) // 2, len(data) - size}:
        sample = data[start:start + size]
        counts = Counter(sample)
        if len(counts) < 8:
            return False
        entropy = sum(-amount / size * log2(amount / size) for amount in counts.values())
        if entropy < 0.94 * log2(len(counts)):
            return False
        words = {sample[index:index + 4] for index in range(size - 3)}
        if len(words) < 0.96 * (size - 3):
            return False
    return True


def zstd_compressor():
    import zstandard

    return zstandard.ZstdCompressor(level=3, write_checksum=True)


def regular_file_info(source):
    info = source.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"input must be a regular file: {source}")
    return info


def file_header(name, mode, mtime, ranked):
    metadata = [name, mode & 0o777, mtime, ranked]
    header = json.dumps(metadata, separators=(",", ":")).encode("ascii")
    return FILE_MAGIC + header + b"\n"


def pack_file(source, prefix, display, device, *, lora_steps=DEFAULT_LORA_STEPS,
              lora_rounds=DEFAULT_LORA_ROUNDS, batch_size=None, target_ratio=None):
    info = regular_file_info(source)
    data = source.read_bytes()
    name = source.name
    compressor = zstd_compressor()

    def compress(data, ranked):
        return compressor.compress(file_header(name, info.st_mode, info.st_mtime_ns, ranked) + data)

    archived = data.startswith(COMPRESSED_SIGNATURES) or data[257:262] == b"ustar"
    if not prefix and (not data or archived):
        display.log(f"Storing original bytes for {name!r}")
        return compress(data, False)
    try:
        ranked, _, _ = encode(data, prefix, display, f"Encoding {name!r}", device,
                              lora_steps=lora_steps, lora_rounds=lora_rounds, batch_size=batch_size,
                              target_ratio=target_ratio,
                              measure=lambda stream: len(compress(stream, True)))
    except (UnicodeDecodeError, UnrankableText) as exc:
        if prefix:
            raise
        display.log(f"Skipping the model for {name!r}: {exc}")
        return compress(data, False)
    if ranked.startswith(RAW_MAGIC):
        return compress(data, False)
    return compress(ranked, True)


def check_destination(path):
    if os.path.lexists(path):
        raise FileExistsError(f"output already exists: {path}")


@contextmanager
def new_output(path):
    output = path.open("xb")
    try:
        with output:
            yield output
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_file(path, content, mode=None, mtime=None):
    write_chunks(path, (content,), mode, mtime)


def write_chunks(path, chunks, mode=None, mtime=None):
    with new_output(path) as output:
        for chunk in chunks:
            output.write(chunk)
        output.flush()
        if mode is not None:
            os.fchmod(output.fileno(), mode)
        if mtime is not None:
            os.utime(output.fileno(), ns=(mtime, mtime))


def compress_zstd_file(source, destination):
    import zstandard

    info = regular_file_info(source)
    try:
        with source.open("rb") as raw, new_output(destination) as output:
            _, written = zstd_compressor().copy_stream(raw, output, size=info.st_size)
    except zstandard.ZstdError as exc:
        raise ValueError(f"could not compress zstd frame: {exc}") from exc
    return written


def directory_output_error(args):
    suffix = args.output.suffix
    if suffix:
        name = f"{args.output.stem}.tar{suffix}"
    else:
        name = args.output.name + (".tar.zst" if args.level == 0 else ".tar.ztok")
    corrected = args.output.with_name(name)
    command = ["ztok", "compress"]
    if args.level == 0 and corrected.suffix not in ZSTD_SUFFIXES:
        command.extend(("-l", "0"))
    if args.device != "auto":
        command.extend(("--device", args.device))
    if args.lora_steps != DEFAULT_LORA_STEPS:
        command.extend(("--lora-steps", str(args.lora_steps)))
    if args.lora_rounds != DEFAULT_LORA_ROUNDS:
        command.extend(("--lora-rounds", str(args.lora_rounds)))
    if args.batch_size is not None:
        command.extend(("--batch-size", str(args.batch_size)))
    if args.target_ratio is not None:
        command.extend(("--target-ratio", str(args.target_ratio)))
    if str(args.input).startswith("-") or str(corrected).startswith("-"):
        command.append("--")
    command.extend((str(args.input), str(corrected)))
    return ValueError(f"directory output suffix must include .tar (e.g. .tar.ztok or .tar.zst)\n"
                      f"Run: {join(command)}")


def write_tar_record(stream, raw, start, size):
    if size == 0:
        return
    stream.write(pack("<BQ", 0, size))
    raw.seek(start)
    while size:
        chunk = raw.read(min(size, 64 * 1024))
        if not chunk:
            raise ValueError("tar input ended before its expected size")
        stream.write(chunk)
        size -= len(chunk)


def encode_tar(raw, stream, display, device, *, lora_steps=DEFAULT_LORA_STEPS,
               lora_rounds=DEFAULT_LORA_ROUNDS, batch_size=None, target_ratio=None):
    raw.seek(0)
    size = os.fstat(raw.fileno()).st_size
    position = 0
    estimate = zstd_compressor()
    stream.write(TAR_MAGIC)
    with tarfile.open(fileobj=raw, mode="r:") as archive:
        for member in archive:
            start = member.offset_data
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.sparse is not None:
                continue
            if start < position or member.size < 0 or start + member.size > size:
                raise ValueError("invalid tar member bounds")
            if not member.size:
                continue
            raw.seek(start)
            sample = raw.read(min(member.size, 8192))
            if b"\0" in sample or sample.startswith(COMPRESSED_SIGNATURES):
                continue
            if sample[257:262] == b"ustar":
                continue
            raw.seek(start)
            data = raw.read(member.size)
            try:
                ranked, _, _ = encode(data, "", display, f"Encoding {member.name!r}", device,
                                      lora_steps=lora_steps, lora_rounds=lora_rounds, batch_size=batch_size,
                                      target_ratio=target_ratio,
                                      measure=lambda member_data: len(estimate.compress(member_data)))
            except (UnicodeDecodeError, UnrankableText):
                continue
            if ranked.startswith(RAW_MAGIC):
                continue
            write_tar_record(stream, raw, position, start - position)
            stream.write(pack("<BQ", 1, len(ranked)))
            stream.write(ranked)
            position = start + member.size
            if display.training_interrupted:
                break
    write_tar_record(stream, raw, position, size - position)


def decode_tar(payload, display):
    view = memoryview(payload)
    offset = len(TAR_MAGIC)
    while offset < len(view):
        if len(view) - offset < 9:
            raise ValueError("truncated tar record header")
        kind, size = unpack_from("<BQ", view, offset)
        offset += 9
        end = offset + size
        if end > len(view) or kind not in (0, 1):
            raise ValueError("invalid tar record")
        chunk = view[offset:end]
        yield decode(bytes(chunk), display, "Decoding tar member") if kind == 1 else chunk
        offset = end


def compress_tar_file(raw, destination, header, display, device, *, lora_steps=DEFAULT_LORA_STEPS,
                      lora_rounds=DEFAULT_LORA_ROUNDS, batch_size=None, target_ratio=None):
    with new_output(destination) as output:
        with zstd_compressor().stream_writer(output, closefd=False) as stream:
            stream.write(header)
            encode_tar(raw, stream, display, device, lora_steps=lora_steps, lora_rounds=lora_rounds,
                       batch_size=batch_size, target_ratio=target_ratio)
        written = output.tell()
    if target_ratio is not None and (original := os.fstat(raw.fileno()).st_size):
        ratio = written / original
        status = "reached" if written <= target_ratio * original else "above target"
        display.archive_summary = (
            f"Whole tar: {written:,}/{original:,} B ({ratio:.2%}), target {float(target_ratio):.2%} ({status})"
        )
        display.log(display.archive_summary)
    return written


def is_text_stream(source):
    decoder = getincrementaldecoder("utf-8")()
    try:
        while chunk := source.read(64 * 1024):
            if NON_TEXT_CONTROLS.search(chunk):
                return False
            decoder.decode(chunk)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def is_text_tar(path):
    included = set()
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            if member.isdir() or member.issym():
                continue
            if member.islnk() and member.linkname in included:
                included.add(member.name)
                continue
            if not member.isfile() or member.sparse is not None:
                return False
            with archive.extractfile(member) as source:
                if not is_text_stream(source):
                    return False
            included.add(member.name)
    return True


def compress_directory(source, destination, level, display, device, *, lora_steps=DEFAULT_LORA_STEPS,
                       lora_rounds=DEFAULT_LORA_ROUNDS, batch_size=None, target_ratio=None):
    root = source.resolve()
    name = source.name or root.name or "root"
    if level == 0 and destination.suffix in ZSTD_SUFFIXES:
        output_tar = destination.with_suffix("")
        source_tar = source.parent / f"{name}.tar"
        for existing in dict.fromkeys((output_tar, source_tar)):
            if existing.suffix != ".tar" or not existing.is_file():
                continue
            try:
                if not is_text_tar(existing):
                    display.log(f"Existing tar {str(existing)!r} contains non-text files; building a filtered tar")
                    continue
            except (tarfile.ReadError, EOFError):
                continue
            display.start(f"Reusing existing tar {str(existing)!r} with zstd")
            return compress_zstd_file(existing, destination)
    target = destination.resolve()
    excluded = None
    if target.is_relative_to(root):
        excluded = (Path(name) / target.relative_to(root)).as_posix()

    included = set()

    def text_filter(member):
        if member.name == excluded:
            return None
        if member.isdir() or member.issym():
            return member
        if member.islnk() and member.linkname in included:
            included.add(member.name)
            return member
        if member.isfile() and member.sparse is None:
            with root.joinpath(*PurePosixPath(member.name).parts[1:]).open("rb") as source:
                if is_text_stream(source):
                    included.add(member.name)
                    return member
        display.log(f"Skipping non-text file {member.name!r}")
        return None

    def write_archive(stream):
        with tarfile.open(fileobj=stream, mode="w|") as archive:
            archive.add(root, arcname=name, filter=text_filter)

    display.start(f"Archiving {str(source)!r} as tar")
    if destination.suffix == ".tar":
        with new_output(destination) as output:
            write_archive(output)
            return output.tell()
    if level == 0:
        with new_output(destination) as output:
            with zstd_compressor().stream_writer(output, closefd=False) as stream:
                write_archive(stream)
            return output.tell()
    suffixes = destination.suffixes
    outer_suffixes = "".join(suffixes[suffixes.index(".tar") + 1:])
    tar_name = destination.name.removesuffix(outer_suffixes)
    with TemporaryFile(dir=destination.parent) as raw:
        write_archive(raw)
        header = file_header(tar_name, 0o644, root.stat().st_mtime_ns, True)
        return compress_tar_file(raw, destination, header, display, device, lora_steps=lora_steps,
                                 lora_rounds=lora_rounds, batch_size=batch_size, target_ratio=target_ratio)


def unpack_file(inner, output, directory, display):
    header, separator, payload = inner[len(FILE_MAGIC):].partition(b"\n")
    metadata = json.loads(header)
    if not separator or not isinstance(metadata, list) or len(metadata) != 4:
        raise ValueError("invalid file header")
    name, mode, mtime, ranked = metadata
    if (not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\0" in name
            or type(mode) is not int or not 0 <= mode <= 0o777
            or type(mtime) is not int or type(ranked) is not bool):
        raise ValueError("invalid archived file metadata")
    destination = output or (directory / name)
    check_destination(destination)
    if output is None:
        directory.mkdir(parents=True, exist_ok=True)
    if ranked and payload.startswith(TAR_MAGIC):
        write_chunks(destination, decode_tar(payload, display), mode, mtime)
    else:
        data = decode(payload, display, f"Decoding {name!r}") if ranked else payload
        write_file(destination, data, mode, mtime)
    return destination


def unzip_chunks(chunks):
    import zstandard

    frame = zstandard.ZstdDecompressor().decompressobj()
    try:
        for chunk in chunks:
            if frame.eof:
                raise ValueError("expected one complete zstd frame")
            decoded = frame.decompress(chunk)
            if frame.unused_data:
                raise ValueError("expected one complete zstd frame")
            if decoded:
                yield decoded
    except zstandard.ZstdError as exc:
        raise ValueError(f"invalid zstd frame: {exc}") from exc
    if not frame.eof:
        raise ValueError("expected one complete zstd frame")


def unzip_frame(data):
    return b"".join(unzip_chunks((data,)))


def zstd_output_path(source, output, directory):
    if output is not None:
        return output
    name = source.name
    if source.suffix in (*ZSTD_SUFFIXES, ".ztok"):
        name = source.stem
    else:
        name += ".decompressed"
    destination = directory / name
    check_destination(destination)
    directory.mkdir(parents=True, exist_ok=True)
    return destination


def run(args, display):
    directory_input = args.mode == "compress" and args.input.is_dir()
    if directory_input:
        if ".tar" not in args.output.suffixes:
            raise directory_output_error(args)
        if args.prefix:
            raise ValueError("--prefix is only supported for file inputs")
        if args.target_ratio is not None and args.output.suffix == ".tar":
            raise ValueError("--target-ratio requires Qwen compression")
    if args.output is not None:
        if args.mode == "decompress" and args.dir is not None:
            raise ValueError("choose an output path or --dir")
        check_destination(args.output)
    if args.mode == "compress":
        if directory_input:
            size = compress_directory(args.input, args.output, args.level, display, args.device,
                                      lora_steps=args.lora_steps, lora_rounds=args.lora_rounds,
                                      batch_size=args.batch_size, target_ratio=args.target_ratio)
            return f"{args.output} ({size} B)"
        if args.level == 0:
            size = compress_zstd_file(args.input, args.output)
            return f"{args.output} ({size} B)"
        display.start(f"Reading {str(args.input)!r}")
        if not args.prefix:
            info = regular_file_info(args.input)
            with args.input.open("rb") as raw:
                if args.input.suffix == ".tar" or raw.read(262)[257:262] == b"ustar":
                    header = file_header(args.input.name, info.st_mode, info.st_mtime_ns, True)
                    try:
                        size = compress_tar_file(raw, args.output, header, display, args.device,
                                                 lora_steps=args.lora_steps, lora_rounds=args.lora_rounds,
                                                 batch_size=args.batch_size, target_ratio=args.target_ratio)
                    except tarfile.ReadError:
                        pass
                    else:
                        return f"{args.output} ({size} B)"
        result = pack_file(args.input, args.prefix, display, args.device, lora_steps=args.lora_steps,
                           lora_rounds=args.lora_rounds, batch_size=args.batch_size, target_ratio=args.target_ratio)
        write_file(args.output, result)
        return f"{args.output} ({len(result)} B)"
    if args.mode == "decompress":
        directory = args.dir or Path.cwd()
        if args.level == 0:
            regular_file_info(args.input)
            destination = zstd_output_path(args.input, args.output, directory)
            with args.input.open("rb") as source, new_output(destination) as output:
                for chunk in unzip_chunks(iter(lambda: source.read(8192), b"")):
                    output.write(chunk)
            return destination
        display.start("Removing the zstd layer")
        inner = unzip_frame(args.input.read_bytes())
        if inner.startswith(FILE_MAGIC):
            return unpack_file(inner, args.output, directory, display)
        if args.input.suffix not in ZSTD_SUFFIXES:
            raise ValueError("unrecognized ztok archive. Use -l 0 for a plain zstd frame.")
        destination = zstd_output_path(args.input, args.output, directory)
        write_file(destination, inner)
        return destination
    data = args.input.read_bytes()
    if args.mode == "encode":
        result, count, payload_bytes = encode(data, args.prefix, display, device=args.device,
                                              lora_steps=args.lora_steps, lora_rounds=args.lora_rounds,
                                              batch_size=args.batch_size, target_ratio=args.target_ratio)
        display.log(f"input={len(data)} B, tokens={count}, payload={payload_bytes} B")
    else:
        result = decode(data, display)
    write_file(args.output, result)
    return f"{args.output} ({len(result)} B)"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def compression_target(value):
    ratio = Fraction(value[:-1]) / 100 if value.endswith("%") else Fraction(value)
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError("target ratio must be in (0, 1] or (0%, 100%]")
    return ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, aliases, help_text in (
        ("encode", [], "write a raw model rank stream from UTF-8 text"),
        ("decode", [], "restore UTF-8 text from a raw model rank stream"),
        ("compress", ["c"], "compress a file or tar and compress a directory"),
        ("decompress", ["d"], "restore an archive using its original name"),
    ):
        command = commands.add_parser(mode, aliases=aliases, help=help_text)
        command.set_defaults(mode=mode)
        command.add_argument("input", type=Path)
        if mode == "decompress":
            command.add_argument("output", type=Path, nargs="?", help="override the restored path")
            command.add_argument("-d", "--dir", type=Path, help="restore inside this directory")
            command.add_argument("--level", "-l", type=int, choices=(0,),
                                 help="stream a plain zstd frame without interpreting its contents")
        else:
            command.add_argument("output", type=Path,
                                 help="for directories, .tar writes plain tar; use .tar.ztok for compression"
                                 if mode == "compress" else None)
        if mode in ("encode", "compress"):
            command.add_argument("--prefix", default="", help="exact opening text to seed the model")
            command.add_argument("--lora-steps", type=positive_int, default=DEFAULT_LORA_STEPS, metavar="N",
                                 help=f"maximum steps per LoRA round (default: {DEFAULT_LORA_STEPS})")
            command.add_argument("--lora-rounds", type=nonnegative_int, default=DEFAULT_LORA_ROUNDS, metavar="N",
                                 help=f"LoRA training rounds (default: {DEFAULT_LORA_ROUNDS}; 0: base model only)")
            command.add_argument("--target-ratio", type=compression_target, metavar="RATIO",
                                 help="seek an archive/source size ratio, such as 0.3 or 30%%")
            command.add_argument("--batch-size", type=positive_int, metavar="N",
                                 help=f"block batch size 1–{MAX_BLOCK_BATCH} (default: auto)")
            command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                                 help="inference device (default: CUDA when available)")
            if mode == "compress":
                command.add_argument("--level", "-l", type=int, choices=(0, 3), default=3,
                                     help="0: native zstd; 3: Qwen + LoRA; .zst/.zstd outputs use zstd")

    args = parser.parse_args()
    if getattr(args, "batch_size", None) is not None and args.batch_size > MAX_BLOCK_BATCH:
        parser.error(f"--batch-size must be at most {MAX_BLOCK_BATCH}")
    if args.mode == "compress":
        if args.output.suffix in ZSTD_SUFFIXES:
            args.level = 0
        if args.level == 0 and args.prefix:
            parser.error("--prefix requires the Qwen inner encoder")
        if args.level == 0 and args.target_ratio is not None:
            parser.error("--target-ratio requires the Qwen inner encoder")
    try:
        with Display(terminal=True) as display:
            result = run(args, display)
        if display.rank_count:
            print(display.encoding_summary(), file=sys.stderr)
        if display.ratio_points:
            prefix = "Last text member: " if display.archive_summary else ""
            print(prefix + display.ratio_summary(), file=sys.stderr)
        if display.archive_summary:
            print(display.archive_summary, file=sys.stderr)
        print(result)
    except KeyboardInterrupt:
        parser.exit(130, "ztok: interrupted\n")
    except (ImportError, OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
