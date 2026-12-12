#!/usr/bin/env python3
"""Compress files using SmolLM2 token ranks and zstd."""

import argparse
from bisect import bisect_left, bisect_right
from codecs import getincrementaldecoder
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from datetime import timedelta
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from math import log2
import os
from pathlib import Path, PurePosixPath
import re
from shlex import join
import stat
from struct import pack, unpack_from
import sys
import tarfile
from tempfile import TemporaryFile
from time import monotonic, strftime


from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.text import Text



MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
VOCAB_MAGIC = b"ZTOK-SMOLLM2-1\n"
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
MAX_BLOCK_TOKENS = 2048
MAX_BLOCK_BATCH = 64
RANK_TRANSFER_STEPS = 32
COMPRESSED_SIGNATURES = (b"\x1f\x8b", b"PK\x03\x04", b"PK\x05\x06", b"\x28\xb5\x2f\xfd",
                         b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"\xfd7zXZ\x00", b"7z\xbc\xaf\x27\x1c", b"BZh")


def runtime_versions():
    return {name: version(name) for name in ("torch", "transformers", "tokenizers")}


def model_directory():
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    local = MODELS_DIR / MODEL.rsplit("/", 1)[1]
    files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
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
                                      allow_patterns=[*files, "special_tokens_map.json"]))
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
        self.rank_count = self.rank_bytes = self.vocab_bytes = 0
        self.rank_hits = self.rank_escapes = 0
        self.target_summary = None
        self.vocab_size = None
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
        self.vocab_size = None
        self.recent_symbols.clear()
        self.rank_buckets = [0] * 4
        self.started = self.last_token = self.last_refresh = monotonic()
        self.log(f"{label}: 0/{total} tokens" if total else label)

    def step(self, codec, logits, token, ranks, *, encoding, vocabulary=None):
        if self.dashboard:
            for position, rank in enumerate(ranks, self.done + 1):
                self.recent_symbols.append((position, rank_symbol(rank)))
                self.rank_buckets[bisect_right((1, 5, RANK_TAIL), rank)] += 1
        if not self.advance(len(ranks)):
            return
        if self.dashboard:
            self.encoding = encoding
            self.vocab_size = len(vocabulary) if vocabulary is not None else None
            self.prediction = codec.preview(logits, token, ranks[-1], vocabulary)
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

    def record_encoding(self, count, rank_bytes, vocab_bytes, hits, escapes):
        if self.dashboard:
            self.rank_count += count
            self.rank_bytes += rank_bytes
            self.vocab_bytes += vocab_bytes
            self.rank_hits += hits
            self.rank_escapes += escapes
            self.log(self.encoding_summary())

    def encoding_summary(self):
        return (f"{self.rank_count:,} token ranks → {self.rank_bytes:,} B"
                f"  ·  vocabularies: {self.vocab_bytes:,} B  ·  before zstd"
                f"  ·  #0: {self.rank_hits:,}  ·  ESC: {self.rank_escapes:,}")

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
                    Layout(self.rank_panel(body_height - preview_height - 2, preview_width)),
                )
            else:
                sidebar.update(self.prediction_panel(body_height - 2, preview_width))
            body.split_row(Layout(log), sidebar)
        elif preview_height:
            panel = self.prediction_panel(preview_height - 2, width)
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
            label = (f"Top candidates  ·  {self.vocab_size} allowed" if self.vocab_size is not None
                     else "Top candidates  ·  #0 = most likely")
            rows.extend((Text(), Text(label, style="bold")))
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
        from transformers import AutoTokenizer, LlamaForCausalLM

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
        self.model = LlamaForCausalLM.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="eager", **opts
        ).to(device).eval()
        self.config = self.model.config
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
            if not self.torch.is_tensor(batch):
                batch = self.torch.tensor(batch, dtype=self.torch.long, device=self.device)
            output = self.model.model(
                input_ids=batch,
                past_key_values=self.cache, use_cache=True,
            )
            self.cache = output.past_key_values
            return output.last_hidden_state

    def preview(self, logits, token, rank, vocabulary=None):
        limit = min(5, logits.numel())
        cutoff = logits.topk(limit, sorted=False).values.min()
        above = (logits > cutoff).nonzero().flatten()
        ties = (logits == cutoff).nonzero().flatten()[:limit - above.numel()]
        candidates = above.tolist() + ties.tolist()
        selected = token if vocabulary is None else bisect_left(vocabulary, token)
        scores = logits[candidates + [selected]]
        probabilities = (scores - logits.logsumexp(dim=0)).exp().tolist()
        ordered = sorted(zip(scores.tolist(), candidates, probabilities), key=lambda row: (-row[0], row[1]))
        def visible_token(index):
            return repr(self.text([index])).replace(" ", "␠")

        rows = []
        for _, column, chance in ordered:
            index = column if vocabulary is None else vocabulary[column]
            rows.append((visible_token(index), index, chance))
        return visible_token(token), token, rank, probabilities[-1], rows


def append_rank(stream, rank):
    while rank >= 128:
        stream.append((rank & 127) | 128)
        rank >>= 7
    stream.append(rank)


def read_rank(stream, offset, vocab_size):
    rank = 0
    for shift in range(0, max(1, (vocab_size - 1).bit_length()), 7):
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
    # Fold distinct ranks in first-seen order to preserve most_common() ties.
    rank_counts = Counter(ranks) or Counter({0: 1})
    counts = Counter()
    for rank, count in rank_counts.items():
        counts[rank_symbol(rank)] += count
    total = sum(counts.values())
    frequencies = [counts[symbol] * (RANS_TOTAL - len(counts)) // total + 1
                   if symbol in counts else 0 for symbol in range(RANK_TAIL + 1)]
    frequencies[counts.most_common(1)[0][0]] += RANS_TOTAL - sum(frequencies)
    ranges = []
    start = 0
    header = bytearray()
    for frequency in frequencies:
        cutoff = ((RANS_BASE >> RANS_SCALE) << 8) * frequency
        ranges.append((frequency, cutoff, start))
        start += frequency
        append_rank(header, frequency)
    by_rank = {rank: ranges[rank_symbol(rank)] for rank in rank_counts}
    state = RANS_BASE
    emitted = bytearray()
    for rank in reversed(ranks):
        frequency, cutoff, start = by_rank[rank]
        while state >= cutoff:
            emitted.append(state & 255)
            state >>= 8
        state = (state // frequency << RANS_SCALE) + state % frequency + start
    emitted.reverse()
    coded = state.to_bytes(4, "little") + bytes(emitted)
    append_rank(header, len(coded))
    if RANK_TAIL not in counts:
        return bytes(header) + coded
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


def block_batches(count, lanes, block_size):
    for start in range(0, count, block_size * lanes):
        yield range(start, min(count, start + block_size * lanes), block_size)


def cuda_step_time(codec, context, vocabulary, lanes):
    codec.cache = None
    token = vocabulary[0]
    inputs = [[token]] * lanes
    head = RestrictedHead(codec, [vocabulary] * lanes)
    cuda = codec.torch.cuda
    try:
        codec.hidden_batch([context] * lanes)
        codec.hidden_batch(inputs)
        cuda.synchronize()
        start = monotonic()
        with codec.torch.inference_mode():
            for _ in range(8):
                hidden = codec.hidden_batch(inputs)[:, -1].contiguous()
                scores = head.scores(hidden)
                (scores > scores[:, :1]).sum(dim=1).tolist()
        cuda.synchronize()
        return (monotonic() - start) / 8
    finally:
        codec.cache = None


def choose_batch_size(codec, prompt, tokens, limit, display, *, block_size, vocabulary):
    if limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_BLOCK_BATCH):
        raise ValueError(f"batch size must be between 1 and {MAX_BLOCK_BATCH}")
    blocks = (len(tokens) + block_size - 1) // block_size
    lanes = min(blocks, limit or (MAX_BLOCK_BATCH if codec.device == "cuda" else 1))
    if codec.device != "cuda" or lanes == 1 or limit is not None:
        return lanes
    cuda = codec.torch.cuda
    codec.cache = None
    allocated = cuda.memory_allocated()
    free, _ = cuda.mem_get_info()
    reusable = cuda.memory_reserved() - allocated
    window = prompt + tokens[:block_size - 1]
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
    weights = len(vocabulary) * codec.model.lm_head.weight.size(1) * codec.model.lm_head.weight.element_size()
    cap = max(1, min(lanes, (budget - reserve) // max(1, peak + weights)))
    if blocks < 24 or cap < 4:
        return cap
    # Timing a few full prediction steps catches throughput drops below the memory limit.
    context = prompt + tokens[:block_size // 2]
    candidates = sorted({cap, *(n for n in (4, 8, 16, 32) if n <= cap)})
    results = []
    for candidate in candidates:
        try:
            per_step = cuda_step_time(codec, context, vocabulary, candidate)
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
    metadata = json.dumps([MODEL, REVISION, runtime_versions(), profile], sort_keys=True, separators=(",", ":"))
    return sha256(metadata.encode("utf-8")).digest()[:16]



class RestrictedHead:
    def __init__(self, codec, vocabularies):
        torch = codec.torch
        width = max(map(len, vocabularies))
        self.ids = torch.tensor([list(ids) + [0] * (width - len(ids)) for ids in vocabularies],
                                dtype=torch.long, device=codec.device)
        self.columns = torch.arange(width, device=codec.device)
        sizes = torch.tensor(list(map(len, vocabularies)), device=codec.device)
        self.mask = self.columns >= sizes[:, None]
        head = codec.model.lm_head
        with torch.inference_mode():
            self.weight = head.weight[self.ids]
            self.bias = head.bias[self.ids] if head.bias is not None else None

    def scores(self, hidden):
        scores = self.weight.bmm(hidden.unsqueeze(-1)).squeeze(-1)
        if self.bias is not None:
            scores += self.bias
        return scores.masked_fill_(self.mask, -float("inf"))



def block_vocabulary_stream(codec, prompt, count, lanes, block_size, vocabularies, display,
                            *, tokens=None, reader=None, frequency_prior=False):
    torch = codec.torch
    encoding = reader is None
    result = [] if encoding else [0] * count
    frequency_result = []
    with torch.inference_mode():
        for starts in block_batches(count, lanes, block_size):
            vocabs = vocabularies[starts[0] // block_size:starts[-1] // block_size + 1]
            longest = min(block_size, count - starts[0])
            if all(len(vocab) == 1 for vocab in vocabs):
                run = sum(min(block_size, count - start) for start in starts)
                if encoding:
                    result.extend([0] * run)
                    frequency_result.extend([0] * run)
                else:
                    for start, vocab in zip(starts, vocabs):
                        length = min(block_size, count - start)
                        if any(reader.read(1) for _ in range(length)):
                            raise ValueError("invalid singleton rank")
                        result[start:start + length] = [vocab[0]] * length
                display.advance(run)
                continue
            codec.cache = None
            pending = [prompt] * len(starts)
            head = RestrictedHead(codec, vocabs)
            lane_lengths = [min(block_size, count - start) for start in starts]
            active_lanes = [len(starts) - (offset >= lane_lengths[-1]) for offset in range(longest)]
            if encoding:
                columns = [{token: i for i, token in enumerate(vocab)} for vocab in vocabs]
                blocks = [tokens[start:start + length] for start, length in zip(starts, lane_lengths)]
                ids = torch.tensor([block + [prompt[-1]] * (longest - len(block)) for block in blocks],
                                   device=codec.device).T.contiguous()
                targets = torch.tensor([[columns[lane][token] for token in block] + [0] * (longest - len(block))
                                        for lane, block in enumerate(blocks)], device=codec.device).T.contiguous()
                rank_rows = torch.zeros((2, longest, len(starts)), dtype=torch.long, device=codec.device)
            else:
                ids = torch.full((longest, len(starts)), prompt[-1], dtype=torch.long, device=codec.device)
                encoded_rows = [[reader.read(len(vocabs[i])) for i in range(active)] for active in active_lanes]
                if any(rank >= len(vocab) for row in encoded_rows for rank, vocab in zip(row, vocabs)):
                    raise ValueError("rank outside block vocabulary")
                indexes = torch.tensor([row + [0] * (len(starts) - len(row)) for row in encoded_rows],
                                       device=codec.device)
            seen = torch.zeros_like(head.ids, dtype=torch.int32)
            lengths = torch.tensor(lane_lengths, device=codec.device)
            batch_progress = 0
            for offset, active in enumerate(active_lanes):
                hidden = codec.hidden_batch(pending)[:, -1].contiguous()
                scores = head.scores(hidden)[:active]
                observed = seen[:active]
                unseen = (observed == 0) & ~head.mask[:active]
                must_use_new = unseen.sum(dim=1) == lengths[:active] - offset
                scores.masked_fill_(must_use_new[:, None] & ~unseen, -float("inf"))
                adjusted = scores + observed.log1p() if encoding or frequency_prior else scores
                if encoding:
                    target = targets[offset, :active, None]
                    rank_rows[0, offset, :active] = candidate_ranks(scores, head.columns, target)
                    rank_rows[1, offset, :active] = candidate_ranks(adjusted, head.columns, target)
                else:
                    order = adjusted.argsort(dim=1, descending=True, stable=True)
                    target = order.gather(1, indexes[offset, :active, None])
                    ids[offset, :active] = head.ids[:active].gather(1, target).flatten()
                observed.scatter_add_(1, target, torch.ones_like(target, dtype=observed.dtype))
                pending = ids[offset, :, None]
                end = offset + 1
                if end % RANK_TRANSFER_STEPS and end != longest:
                    continue
                chunk_lanes = active_lanes[batch_progress:end]
                if encoding:
                    plain, frequency = rank_rows[:, batch_progress:end].tolist()
                    ranks = [rank for row, width in zip(plain, chunk_lanes) for rank in row[:width]]
                    result.extend(ranks)
                    frequency_result.extend(rank for row, width in zip(frequency, chunk_lanes)
                                            for rank in row[:width])
                else:
                    ranks = [rank for row in encoded_rows[batch_progress:end] for rank in row]
                if display.dashboard:
                    vocab = vocabs[active - 1]
                    preview = scores if encoding else adjusted
                    token = tokens[starts[active - 1] + offset] if encoding else ids[offset, active - 1].item()
                    display.step(codec, preview[-1, :len(vocab)], token, ranks,
                                 encoding=encoding, vocabulary=vocab)
                else:
                    display.advance(len(ranks))
                batch_progress = end
            if not encoding:
                for start, length, block in zip(starts, lane_lengths, ids.T.tolist()):
                    result[start:start + length] = block[:length]
    codec.cache = None
    return (result, frequency_result) if encoding else result


def candidate_ranks(scores, columns, target):
    actual = scores.gather(1, target)
    return ((scores > actual) | ((scores == actual) & (columns < target))).sum(dim=1)


def write_ids(stream, ordered):
    append_rank(stream, len(ordered))
    previous = -1
    for index in ordered:
        append_rank(stream, index - previous - 1)
        previous = index


def read_ids(stream, offset, value_limit, count_limit):
    count, offset = read_rank(stream, offset, min(value_limit, count_limit) + 1)
    if not count:
        raise ValueError("empty block vocabulary")
    ordered = []
    previous = -1
    for _ in range(count):
        gap, offset = read_rank(stream, offset, value_limit)
        previous += gap + 1
        if previous >= value_limit:
            raise ValueError("token ID outside vocabulary")
        ordered.append(previous)
    return ordered, offset


def vocabulary_layouts(vocabularies):
    local = bytearray()
    for vocab in vocabularies:
        write_ids(local, vocab)
    shared = bytearray()
    union = sorted({token for vocab in vocabularies for token in vocab})
    columns = {token: index for index, token in enumerate(union)}
    write_ids(shared, union)
    union_header = bytes(shared)
    for vocab in vocabularies:
        write_ids(shared, [columns[token] for token in vocab])
    layouts = [(0, bytes(local)), (8, bytes(shared))]
    width = (len(union) + 7) // 8
    if width * len(vocabularies) <= 2 * len(shared):
        bitmaps = bytearray(union_header)
        for vocab in vocabularies:
            bitmap = bytearray(width)
            for token in vocab:
                index = columns[token]
                bitmap[index // 8] |= 1 << (index % 8)
            bitmaps.extend(bitmap)
        layouts.append((24, bytes(bitmaps)))
    return layouts


def entropy_bits(values):
    counts = Counter(values)
    total = len(values)
    return total * log2(total) - sum(count * log2(count) for count in counts.values())


def probe_block_ranks(codec, prompt, tokens, size, vocabs):
    torch = codec.torch
    # Sample up to two full blocks at evenly spaced token positions.
    samples = sorted({0, len(vocabs) // 2})
    blocks = [tokens[index * size:(index + 1) * size] for index in samples]
    width = max(map(len, blocks))
    codec.cache = None
    try:
        sequences = [prompt + (block + [prompt[-1]] * (width - len(block)))[:-1] for block in blocks]
        hidden = codec.hidden_batch(sequences)[:, len(prompt) - 1:]
        ranks = []
        with torch.inference_mode():
            for row, (block, index) in enumerate(zip(blocks, samples)):
                offsets = list(range(0, len(block), max(1, len(block) // 32)))
                vocab = vocabs[index]
                ids = torch.tensor(vocab, device=codec.device)
                logits = hidden[row, offsets] @ codec.model.lm_head.weight[ids].T
                if codec.model.lm_head.bias is not None:
                    logits += codec.model.lm_head.bias[ids]
                targets = torch.tensor([bisect_left(vocab, block[i]) for i in offsets], device=codec.device)[:, None]
                scores = logits.gather(1, targets)
                ranks.extend(((logits > scores) |
                              ((logits == scores) & (torch.arange(len(vocab), device=codec.device) < targets)))
                             .sum(dim=1).tolist())
        return ranks
    finally:
        codec.cache = None


def select_blocks(codec, prompt, tokens, batch_size, display):
    count = len(tokens)
    if count <= 128:
        size = count
        vocabs = [sorted(set(tokens))]
        return size, vocabs, vocabulary_layouts(vocabs)
    compressor = zstd_compressor()
    estimates = []
    for size in sorted({min(count, size) for size in (128, 256, 512, 1024, MAX_BLOCK_TOKENS)}):
        blocks = [tokens[i:i + size] for i in range(0, count, size)]
        vocabs = [sorted(set(block)) for block in blocks]
        layouts = vocabulary_layouts(vocabs)
        dictionary_cost = min(len(compressor.compress(data)) for _, data in layouts)
        if codec.device == "cuda":
            try:
                ranks = probe_block_ranks(codec, prompt, tokens, size, vocabs)
            except codec.torch.OutOfMemoryError:
                codec.torch.cuda.empty_cache()
                continue
            rank_bits = entropy_bits(list(map(rank_symbol, ranks)))
            rank_bits += sum(8 * max(1, ((rank - RANK_TAIL).bit_length() + 6) // 7)
                             for rank in ranks if rank >= RANK_TAIL)
            rank_bytes = rank_bits * count / (8 * len(ranks))
        else:
            rank_bytes = sum(entropy_bits(block) for block in blocks) / 8
        lanes = batch_size or (8 if codec.device == "cuda" else 1)
        steps = sum(len(blocks[start]) for start in range(0, len(blocks), lanes))
        estimates.append((dictionary_cost + rank_bytes, steps, size, vocabs, layouts))
    if not estimates:
        size = min(128, count)
        vocabs = [sorted(set(tokens[i:i + size])) for i in range(0, count, size)]
        return size, vocabs, vocabulary_layouts(vocabs)
    minimum = min(row[0] for row in estimates)
    # Spend fewer sequential steps if the size estimates are effectively tied.
    _, _, size, vocabs, layouts = min(
        (row for row in estimates if row[0] <= minimum * 1.02), key=lambda row: (row[1], row[0])
    )
    display.log("Block estimates: " + ", ".join(f"{row[2]} ≈ {row[0]:,.0f} B" for row in estimates))
    return size, vocabs, layouts


def vocab_streams(ranks, block_size, lanes, layouts, prefix, digest, profile, frequency_prior=False):
    prefix_bytes = prefix.encode("utf-8")
    rank_payloads = []
    if any(ranks):
        rank_payloads.append((0, entropy_ranks(ranks), "rANS"))
        varints = bytearray()
        for rank in ranks:
            append_rank(varints, rank)
        rank_payloads.append((2, bytes(varints), "varint"))
    else:
        rank_payloads.append((4, b"", "all-zero"))
    for layout, dictionary in layouts:
        header = bytearray()
        for value in (len(ranks), block_size, lanes, len(prefix_bytes), len(dictionary)):
            append_rank(header, value)
        body = bytes(header) + compact_profile(profile) + digest + prefix_bytes + dictionary
        for flag, payload, name in rank_payloads:
            magic = VOCAB_MAGIC + bytes([int(profile is not None) | flag | layout | (32 if frequency_prior else 0)])
            yield magic + body + payload, len(payload), len(dictionary), name


def _target_summary(size, original_size, target_ratio):
    target = f"target {float(target_ratio):.2%}"
    if not original_size:
        return f"N/A (empty input) · {target}"
    status = "reached" if size <= target_ratio * original_size else "above target"
    return f"{size / original_size:.2%} · {target} ({status})"


def encode_text(source, prefix, display, label, device, batch_size, measure, target_ratio, original_size):
    text = source.decode("utf-8")
    if not text.startswith(prefix):
        raise ValueError("the input must start with the specified prefix")
    digest = sha256(source)
    if text == prefix or (not prefix and looks_random(source)):
        display.log(f"{label}: skipping the model for empty or high-entropy UTF-8")
        return RAW_MAGIC + digest.hexdigest().encode("ascii") + b"\n" + source, 0, len(source)
    codec = encoder_ranker(device, display)
    suffix = text[len(prefix):]
    tokens = codec.tokens(suffix)
    if not tokens or codec.text(tokens) != suffix:
        raise UnrankableText("the tokenizer cannot round-trip this input exactly")
    prompt = (codec.tokens(prefix) or [codec.config.eos_token_id])[-RESUME_CONTEXT:]
    block_size, vocabs, layouts = select_blocks(codec, prompt, tokens, batch_size, display)
    lanes = choose_batch_size(codec, prompt, tokens, batch_size, display, block_size=block_size,
                              vocabulary=max(vocabs, key=len))
    average = sum(map(len, vocabs)) / len(vocabs)
    display.log(f"{block_size:,} tokens/block · {average:.0f} candidates/block on average · batch {lanes}")
    while True:
        try:
            display.start(label, len(tokens), f"{codec.hardware} · batch {lanes}")
            plain, frequency = block_vocabulary_stream(codec, prompt, len(tokens), lanes, block_size, vocabs,
                                                       display, tokens=tokens)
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
    candidates = (
        (stream, rank_bytes, dict_bytes, name, ranks, prior)
        for ranks, prior in ((plain, False), (frequency, True))
        for stream, rank_bytes, dict_bytes, name in vocab_streams(
            ranks, block_size, lanes, layouts, prefix, digest.digest(), codec.profile, prior
        )
    )
    inner, rank_bytes, dict_bytes, rank_codec, ranks, prior = min(candidates, key=lambda value: measure(value[0]))
    hits = ranks.count(0)
    escapes = sum(rank >= RANK_TAIL for rank in ranks)
    prior_name = " + frequency prior" if prior else ""
    display.log(f"Encoded ranks ({rank_codec}{prior_name}): {hits:,}/{len(ranks):,} rank #0, {escapes:,} ESC")
    display.record_encoding(len(ranks), rank_bytes, dict_bytes, hits, escapes)
    if target_ratio is not None:
        display.target_summary = _target_summary(measure(inner), original_size, target_ratio)
        display.log(display.target_summary)
    return inner, len(tokens), rank_bytes + dict_bytes


def decode_text(inner, display, label):
    if inner.startswith(RAW_MAGIC):
        digest, separator, source = inner[len(RAW_MAGIC):].partition(b"\n")
        if not separator or sha256(source).hexdigest().encode("ascii") != digest:
            raise ValueError("decoded text checksum mismatch")
        return source
    if not inner.startswith(VOCAB_MAGIC):
        raise ValueError("expected a SmolLM2 block-vocabulary rank stream")
    data = inner[len(VOCAB_MAGIC):]
    if not data or data[0] & ~63 or (data[0] & 6) == 6 or ((data[0] & 16) and not (data[0] & 8)):
        raise ValueError("invalid vocabulary rank flags")
    flags = data[0]
    count, offset = read_rank(data, 1, 1 << 63)
    size, offset = read_rank(data, offset, MAX_BLOCK_TOKENS + 1)
    lanes, offset = read_rank(data, offset, MAX_BLOCK_BATCH + 1)
    prefix_size, offset = read_rank(data, offset, len(data) + 1)
    dictionary_size, offset = read_rank(data, offset, len(data) + 1)
    prefix_end = offset + 48 + prefix_size
    ranks_start = prefix_end + dictionary_size
    if not count or not size or not 1 <= lanes <= (count + size - 1) // size or ranks_start > len(data):
        raise ValueError("invalid block vocabulary header")
    prefix = data[offset + 48:prefix_end].decode("utf-8")
    codec = ranker(device_for("cuda" if flags & 1 else "cpu"))
    if compact_profile(codec.profile) != data[offset:offset + 16]:
        raise ValueError("decoding requires the original runtime versions and device profile")
    dictionary = memoryview(data)[prefix_end:ranks_start]
    position = 0
    vocab_limit = codec.config.vocab_size
    union = None
    if flags & 8:
        union, position = read_ids(dictionary, position, vocab_limit, count)
        vocab_limit = len(union)
    vocabularies = []
    for start in range(0, count, size):
        limit = min(size, count - start)
        if flags & 16:
            width = (vocab_limit + 7) // 8
            end = position + width
            if end > len(dictionary):
                raise ValueError("truncated vocabulary bitmap")
            bits = int.from_bytes(dictionary[position:end], "little")
            if bits.bit_length() > vocab_limit or not 1 <= bits.bit_count() <= limit:
                raise ValueError("invalid vocabulary bitmap")
            ids = []
            while bits:
                lowest = bits & -bits
                ids.append(lowest.bit_length() - 1)
                bits ^= lowest
            position = end
        else:
            ids, position = read_ids(dictionary, position, vocab_limit, limit)
        vocabularies.append([union[i] for i in ids] if union is not None else ids)
    if position != len(dictionary):
        raise ValueError("trailing block vocabulary data")
    if flags & 4:
        if ranks_start != len(data):
            raise ValueError("trailing zero-rank data")
        reader = ZeroRankReader(count)
    else:
        kind = VarintRankReader if flags & 2 else RankEntropyReader
        reader = kind(data[ranks_start:])
    prompt = (codec.tokens(prefix) or [codec.config.eos_token_id])[-RESUME_CONTEXT:]
    display.start(label, count, f"{codec.hardware} · batch {lanes}")
    tokens = block_vocabulary_stream(codec, prompt, count, lanes, size, vocabularies, display, reader=reader,
                                     frequency_prior=bool(flags & 32))
    reader.check_end()
    source = (prefix + codec.text(tokens)).encode("utf-8")
    if sha256(source).digest() != data[offset + 16:offset + 48]:
        raise ValueError("decoded text checksum mismatch")
    return source


def encode(source, prefix, display, label="Encoding", device="auto", *, batch_size=None, measure=len, target_ratio=None):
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
    stream, count, size = encode_text(source, prefix, display, label, device, batch_size,
                                      lambda inner: measure(side + inner), target_ratio, original_size)
    return side + stream, count, len(side) + size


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


def pack_file(source, prefix, display, device, *, batch_size=None, target_ratio=None):
    info = regular_file_info(source)
    data = source.read_bytes()
    name = source.name
    compressor = zstd_compressor()

    def compress(data, ranked):
        result = compressor.compress(file_header(name, info.st_mode, info.st_mtime_ns, ranked) + data)
        if not ranked and target_ratio is not None:
            display.target_summary = _target_summary(len(result), len(data), target_ratio)
        return result

    archived = data.startswith(COMPRESSED_SIGNATURES) or data[257:262] == b"ustar"
    if not prefix and (not data or archived):
        display.log(f"Storing original bytes for {name!r}")
        return compress(data, False)
    try:
        ranked, _, _ = encode(data, prefix, display, f"Encoding {name!r}", device,
                              batch_size=batch_size,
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


def encode_tar(raw, stream, display, device, *, batch_size=None, target_ratio=None):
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
                                      batch_size=batch_size,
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


def compress_tar_file(raw, destination, header, display, device, *, batch_size=None, target_ratio=None):
    with new_output(destination) as output:
        with zstd_compressor().stream_writer(output, closefd=False) as stream:
            stream.write(header)
            encode_tar(raw, stream, display, device, batch_size=batch_size, target_ratio=target_ratio)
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


def compress_directory(source, destination, level, display, device, *, batch_size=None, target_ratio=None):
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
        return compress_tar_file(raw, destination, header, display, device, batch_size=batch_size, target_ratio=target_ratio)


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
            raise ValueError("--target-ratio requires model compression")
    if args.output is not None:
        if args.mode == "decompress" and args.dir is not None:
            raise ValueError("choose an output path or --dir")
        check_destination(args.output)
    if args.mode == "compress":
        if directory_input:
            size = compress_directory(args.input, args.output, args.level, display, args.device,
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
                                                 batch_size=args.batch_size, target_ratio=args.target_ratio)
                    except tarfile.ReadError:
                        pass
                    else:
                        return f"{args.output} ({size} B)"
        result = pack_file(args.input, args.prefix, display, args.device, batch_size=args.batch_size, target_ratio=args.target_ratio)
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
                                              batch_size=args.batch_size, target_ratio=args.target_ratio)
        if not count and args.target_ratio is not None:
            display.target_summary = _target_summary(len(result), len(data), args.target_ratio)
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
            command.add_argument("--target-ratio", type=compression_target, metavar="RATIO",
                                 help="report against an archive/source size ratio, such as 0.3 or 30%%")
            command.add_argument("--batch-size", type=positive_int, metavar="N",
                                 help=f"block batch size 1–{MAX_BLOCK_BATCH} (default: auto)")
            command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                                 help="inference device (default: CUDA when available)")
            if mode == "compress":
                command.add_argument("--level", "-l", type=int, choices=(0, 3), default=3,
                                     help="0: native zstd; 3: SmolLM2 block vocabulary; .zst/.zstd outputs use zstd")

    args = parser.parse_args()
    if getattr(args, "batch_size", None) is not None and args.batch_size > MAX_BLOCK_BATCH:
        parser.error(f"--batch-size must be at most {MAX_BLOCK_BATCH}")
    if args.mode == "compress":
        if args.output.suffix in ZSTD_SUFFIXES:
            args.level = 0
        if args.level == 0 and args.prefix:
            parser.error("--prefix requires the model encoder")
        if args.level == 0 and args.target_ratio is not None:
            parser.error("--target-ratio requires the model encoder")
    try:
        with Display(terminal=True) as display:
            result = run(args, display)
        if display.rank_count:
            print(display.encoding_summary(), file=sys.stderr)
        if display.target_summary:
            prefix = "Last text member: " if display.archive_summary else ""
            print(prefix + display.target_summary, file=sys.stderr)
        if display.archive_summary:
            print(display.archive_summary, file=sys.stderr)
        print(result)
    except KeyboardInterrupt:
        parser.exit(130, "ztok: interrupted\n")
    except (ImportError, OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
