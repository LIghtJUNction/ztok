#!/usr/bin/env python3
"""Compress files using Qwen token ranks and zstd."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict, defaultdict, deque
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from math import log2
import os
from pathlib import Path
import stat
import sys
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
MAGIC = b"ZTOK-RANK-1\n"
ADAPTIVE_MAGIC = b"ZTOK-RANK-2\n"
EXTREME_MAGIC = b"ZTOK-EXTREME-1\n"
RAW_MAGIC = b"ZTOK-RAW-1\n"
FILE_MAGIC = b"ZTOK-FILE-1\n"
CPU_THREADS = 4
# These values are part of the adaptive stream format.
COMMON_TOKENS = 8192
RECENT_TOKENS = 1024
CANDIDATE_BLOCK = 16
PREDICTION_BLOCK = 128
PROBE_TOKENS = 24
RESUME_CONTEXT = 64
ADAPTER_BUDGET = 256
RANK_TAIL = 32
RANS_SCALE = 12
RANS_TOTAL = 1 << RANS_SCALE
RANS_BASE = 1 << 23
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
        self.started = self.last_token = self.last_refresh = monotonic()
        self.log(f"{label}: 0/{total} tokens" if total else label)

    def step(self, codec, logits, token, rank, candidate_ids=None):
        self.done += 1
        now = monotonic()
        self.last_token = now
        if now - self.last_refresh < (0.2 if self.dashboard else 1) and self.done < self.total:
            return
        self.last_refresh = now
        if self.dashboard:
            self.prediction = codec.preview(logits, token, rank, candidate_ids)
            actual, _, actual_rank, _, candidates = self.prediction
            if candidates:
                prediction = f"predict {candidates[0][0]} → {actual} (rank {actual_rank})"
            else:
                prediction = f"{actual_rank or 'ESC'} → {actual}"
            self.logs.append(f"{strftime('%H:%M:%S')}  {self.done:>6}  {prediction}")
            self.refresh()
        else:
            self.log(f"{self.activity()}  {self.status()}")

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
        height = self.console.size.height
        preview_height = min(10, height - 7) if height >= 15 else 0
        layout = Layout()
        visible = list(self.logs.copy())[-max(1, height - preview_height - 5):]
        log = Panel(Group(*(Text(line, no_wrap=True, overflow="ellipsis") for line in visible)),
                    title="ztok · Live log")
        sections = [Layout(log)]
        if preview_height:
            panel = Panel(self.render_prediction(preview_height - 3), title="Next-token probabilities")
            sections.append(Layout(panel, size=preview_height))
        footer = Group(Text(self.activity(), style="bold", no_wrap=True, overflow="ellipsis"),
                       Text(self.status(), no_wrap=True, overflow="ellipsis"),
                       ProgressBar(total=self.total or 1, completed=self.done))
        sections.append(Layout(footer, size=3))
        layout.split_column(*sections)
        return layout

    def render_prediction(self, limit):
        if self.prediction is None:
            return Text("Waiting for model predictions…", style="dim")
        actual, token, rank, probability, candidates = self.prediction
        if probability is None:
            mode = "RAW (model skipped)" if rank == "RAW" else "ESC (outside the shortlist)"
            return Text(f"Actual {actual}  ·  token ID {token}  ·  {mode}",
                        style="bold cyan", no_wrap=True, overflow="ellipsis")
        lines = [Text(f"Actual {actual}  ·  token ID {token}  ·  rank {rank} (0-based)  ·  {probability:.2%}",
                      style="bold cyan", no_wrap=True, overflow="ellipsis")]
        for index, (value, candidate, chance) in enumerate(candidates[:limit]):
            bar = "━" * min(18, max(1, round(chance * 18))) if chance else ""
            line = Text(f"{index:>2}  {chance:>7.2%}  ")
            line.append(f"{bar:18}  ", style="green")
            line.append(f"{value}  ·  token ID {candidate}")
            line.no_wrap = True
            line.overflow = "ellipsis"
            lines.append(line)
        return Group(*lines)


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
        print(f"Loading Qwen3.5-0.8B on {self.hardware}…", file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, **opts)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="eager", **opts
        ).to(device).eval()
        self.config = self.model.config.text_config
        self.common_tokens = min(COMMON_TOKENS, self.config.vocab_size // 4)
        self.cache = None

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def text(self, tokens):
        return self.tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def start(self, prefix, count):
        self.cache = None
        prompt = self.tokens(prefix) or [self.config.eos_token_id]
        if len(prompt) + max(0, count - 1) > self.config.max_position_embeddings:
            raise UnrankableText("prefix and suffix exceed the model's context length")
        return prompt

    def logits(self, tokens):
        with self.torch.inference_mode():
            output = self.model(
                input_ids=self.torch.tensor([tokens], dtype=self.torch.long, device=self.device),
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            self.cache = output.past_key_values
            return output.logits[0, -1]

    def candidate_weights(self, ids):
        with self.torch.inference_mode():
            return self.model.lm_head.weight.index_select(
                0, self.torch.tensor(ids, dtype=self.torch.long, device=self.device)
            )

    def shortlist_logits(self, tokens, weights=None):
        with self.torch.inference_mode():
            output = self.model.model(
                input_ids=self.torch.tensor([tokens], dtype=self.torch.long, device=self.device),
                past_key_values=self.cache,
                use_cache=True,
            )
            self.cache = output.past_key_values
            if weights is not None:
                return self.torch.nn.functional.linear(output.last_hidden_state[0, -1], weights)

    def rank(self, logits, token):
        score = logits[token]
        # Softmax preserves order. Equal scores use ascending token IDs.
        above = (logits > score).count_nonzero()
        tied_before = (logits[:token] == score).count_nonzero()
        return (above + tied_before).item()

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

    def preview(self, logits, token, rank, candidate_ids=None):
        if logits is None:
            return repr(self.text([token])), token, rank, None, []
        local_token = token if candidate_ids is None else bisect_left(candidate_ids, token)
        cutoff = logits.topk(5, sorted=False).values.min()
        above = (logits > cutoff).nonzero().flatten()
        ties = (logits == cutoff).nonzero().flatten()[:5 - above.numel()]
        candidates = above.tolist() + ties.tolist()
        scores = logits[candidates + [local_token]]
        probabilities = (scores - logits.logsumexp(dim=0)).exp().tolist()
        ordered = sorted(zip(scores.tolist(), candidates, probabilities), key=lambda row: (-row[0], row[1]))
        if candidate_ids is not None:
            ordered = [(score, candidate_ids[index], chance) for score, index, chance in ordered]
        rows = [(repr(self.text([index])), index, chance) for _, index, chance in ordered]
        return repr(self.text([token])), token, rank, probabilities[-1], rows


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


def propose_adapter(prompt, tokens):
    history = deque(prompt[-2:], maxlen=2)
    followers = defaultdict(Counter)
    for token in tokens:
        if len(history) == 2:
            followers[tuple(history)][token] += 1
        history.append(token)
    hints = {}
    for context, counts in followers.items():
        token, count = counts.most_common(1)[0]
        if count >= 3 and count * 2 >= counts.total():
            hints[context] = token
    return hints


def write_adapter(entries):
    data = bytearray()
    for context, token in sorted(entries.items()):
        for item in (*context, token):
            append_rank(data, item)
    return bytes(data)


def read_adapter(data, vocab_size):
    hints = {}
    offset = 0
    while offset < len(data):
        left, offset = read_rank(data, offset, vocab_size)
        right, offset = read_rank(data, offset, vocab_size)
        token, offset = read_rank(data, offset, vocab_size)
        context = (left, right)
        if context in hints:
            raise ValueError("duplicate trained context")
        hints[context] = token
    return hints


def fit_adapter(hints, observations):
    counts = Counter(rank_symbol(rank) for _, rank, _ in observations)
    gains = Counter()
    for context, original, adjusted in observations:
        if original == adjusted:
            continue
        gain = log2((counts[rank_symbol(adjusted)] + 1) / (counts[rank_symbol(original)] + 1))
        for rank, sign in ((original, 1), (adjusted, -1)):
            if rank >= RANK_TAIL:
                gain += sign * 8 * max(1, ((rank - RANK_TAIL).bit_length() + 6) // 7)
        gains[context] += gain
    selected = {}
    size = 0
    for context, gain in gains.most_common():
        cost = len(write_adapter({context: hints[context]}))
        if gain > cost * 8 and size + cost <= ADAPTER_BUDGET:
            selected[context] = hints[context]
            size += cost
    return selected


class RankBits:
    """Bit codes for ranks 0, 1, escape, and a gamma-coded tail."""

    def __init__(self, data=None):
        self.data = bytearray() if data is None else data
        self.buffer = self.width = self.offset = 0

    def write(self, value, width):
        self.buffer = (self.buffer << width) | value
        self.width += width
        while self.width >= 8:
            self.width -= 8
            self.data.append(self.buffer >> self.width)
            self.buffer &= (1 << self.width) - 1

    def read(self, width):
        while self.width < width:
            if self.offset == len(self.data):
                raise ValueError("truncated rank bits")
            self.buffer = (self.buffer << 8) | self.data[self.offset]
            self.offset += 1
            self.width += 8
        self.width -= width
        value = self.buffer >> self.width
        self.buffer &= (1 << self.width) - 1
        return value

    def write_rank(self, rank):
        if rank == 0:
            self.write(0, 1)
        elif rank == 1:
            self.write(2, 2)
        elif rank is None:
            self.write(6, 3)
        else:
            self.write(7, 3)
            value = rank - 1
            self.write(value, value.bit_length() * 2 - 1)

    def read_rank(self, limit):
        if not self.read(1):
            return 0
        if not self.read(1):
            return 1
        if not self.read(1):
            return None
        zeros = 0
        while not self.read(1):
            zeros += 1
            if zeros >= limit.bit_length():
                raise ValueError("invalid shortlist rank")
        rank = (1 << zeros) + self.read(zeros) + 1
        if rank >= limit:
            raise ValueError("invalid shortlist rank")
        return rank

    def finish(self):
        if self.width:
            self.write(0, 8 - self.width)
        return self.data

    def check_end(self):
        if self.offset != len(self.data) or self.buffer:
            raise ValueError("trailing rank bits")


class Shortlist:
    def __init__(self, codec, prompt):
        self.codec = codec
        self.recent = OrderedDict()
        self.context = deque(maxlen=RESUME_CONTEXT)
        self.pending = list(prompt)
        self.ids = self.weights = None
        for token in prompt:
            self.remember(token)

    def remember(self, token):
        self.context.append(token)
        if token >= self.codec.common_tokens:
            self.recent[token] = None
            self.recent.move_to_end(token)
            if len(self.recent) > RECENT_TOKENS:
                self.recent.popitem(last=False)

    def refresh(self, position):
        if self.pending is None:
            self.codec.cache = None
            self.pending = list(self.context)
        if position % CANDIDATE_BLOCK == 0:
            ids = list(range(self.codec.common_tokens)) + sorted(self.recent)
            if self.ids != ids:
                self.ids = ids
                self.weights = None

    def index(self, token):
        index = bisect_left(self.ids, token)
        return index if index < len(self.ids) and self.ids[index] == token else None

    def logits(self):
        if self.weights is None:
            self.weights = self.codec.candidate_weights(self.ids)
        return self.codec.shortlist_logits(self.pending, self.weights)

    def advance(self, token, escaped):
        if escaped:
            # A run of escapes needs no projection. Both sides batch the same inputs.
            if len(self.pending) >= CANDIDATE_BLOCK:
                self.codec.shortlist_logits(self.pending)
                self.pending = []
            self.pending.append(token)
        else:
            self.pending = [token]
        self.remember(token)

    def skip(self, token):
        self.pending = None
        self.remember(token)


def encode_adaptive(codec, prompt, tokens, display):
    shortlist = Shortlist(codec, prompt)
    ranks = RankBits()
    direct = bytearray()
    active_counts = bytearray()
    escape_count = 0
    for start in range(0, len(tokens), PREDICTION_BLOCK):
        block = tokens[start:start + PREDICTION_BLOCK]
        active = good = 0
        if len(block) < 96 or len(set(block)) * 10 < len(block) * 9:
            for token in block:
                shortlist.refresh(start + active)
                index = shortlist.index(token)
                logits = shortlist.logits() if index is not None else None
                rank = codec.rank(logits, index) if logits is not None else None
                ranks.write_rank(rank)
                if rank is None:
                    append_rank(direct, token)
                    escape_count += 1
                elif rank < 8:
                    good += 1
                shortlist.advance(token, rank is None)
                display.step(codec, logits, token, rank, shortlist.ids)
                active += 1
                if active == PROBE_TOKENS and good * 4 < active:
                    break
        active_counts.append(active)
        for token in block[active:]:
            append_rank(direct, token)
            shortlist.skip(token)
            display.step(codec, None, token, "RAW")
    return active_counts, ranks.finish(), direct, escape_count


def decode_adaptive(codec, prompt, count, active_counts, ranks, direct, display):
    shortlist = Shortlist(codec, prompt)
    bits = RankBits(ranks)
    tokens = []
    offset = 0
    for block, active in enumerate(active_counts):
        start = block * PREDICTION_BLOCK
        for position in range(start, start + active):
            shortlist.refresh(position)
            rank = bits.read_rank(len(shortlist.ids))
            logits = None
            if rank is None:
                token, offset = read_rank(direct, offset, codec.config.vocab_size)
                if shortlist.index(token) is not None:
                    raise ValueError("escaped token is already on the shortlist")
            else:
                logits = shortlist.logits()
                token = shortlist.ids[codec.token_at_rank(logits, rank)]
            shortlist.advance(token, rank is None)
            display.step(codec, logits, token, rank, shortlist.ids)
            tokens.append(token)
        for _ in range(start + active, min(start + PREDICTION_BLOCK, count)):
            token, offset = read_rank(direct, offset, codec.config.vocab_size)
            shortlist.skip(token)
            display.step(codec, None, token, "RAW")
            tokens.append(token)
    bits.check_end()
    if offset != len(direct):
        raise ValueError("trailing unranked token IDs")
    return tokens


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


def encode(source, prefix, display, label="Encoding", device="auto", mode="default", score=None):
    text = source.decode("utf-8")
    if not text.startswith(prefix):
        raise ValueError("the input must start with the specified prefix")
    if not prefix and looks_random(source):
        display.log(f"{label}: skipping the model for high-entropy UTF-8")
        return RAW_MAGIC + sha256(source).hexdigest().encode("ascii") + b"\n" + source, 0, len(source)
    codec = ranker(device_for(device))
    suffix = text[len(prefix):]
    tokens = codec.tokens(suffix)
    if codec.text(tokens) != suffix:
        raise UnrankableText("the tokenizer cannot round-trip this input exactly")

    next_input = codec.start(prefix, len(tokens))
    metadata = {
        "model": MODEL,
        "revision": REVISION,
        "runtime": runtime_versions(),
        "prefix": prefix,
        "tokens": len(tokens),
        "sha256": sha256(source).hexdigest(),
    }
    if codec.profile:
        metadata["device"] = codec.profile
    display.start(label, len(tokens), codec.hardware)

    def frame(magic, payload, **extra):
        header = json.dumps(metadata | extra, separators=(",", ":")).encode("ascii")
        return magic + header + b"\n" + payload, len(tokens), len(payload)

    if mode != "adaptive":
        magic = MAGIC
        payload = bytearray()
        hints = propose_adapter(next_input, tokens) if mode == "extreme" else {}
        history = deque(next_input[-2:], maxlen=2)
        observations = []
        for token in tokens:
            logits = codec.logits(next_input)
            rank = codec.rank(logits, token)
            append_rank(payload, rank)
            if mode == "extreme":
                context = tuple(history)
                hint = hints.get(context)
                adjusted = rank
                if hint == token:
                    adjusted = 0
                elif hint is not None:
                    earlier = (logits[hint] > logits[token]) | ((logits[hint] == logits[token]) & (hint < token))
                    adjusted += not earlier.item()
                observations.append((context, rank, adjusted))
                history.append(token)
            display.step(codec, logits, token, rank)
            next_input = [token]
        ordinary = frame(magic, payload)
        if mode != "extreme":
            return ordinary
        learned = fit_adapter(hints, observations)
        adapter = write_adapter(learned)
        baseline = entropy_ranks([rank for _, rank, _ in observations])
        candidates = [ordinary, frame(EXTREME_MAGIC, baseline, adapter_bytes=0)]
        if adapter:
            adapted = entropy_ranks([adjusted if context in learned else rank
                                     for context, rank, adjusted in observations])
            candidates.append(frame(EXTREME_MAGIC, adapter + adapted, adapter_bytes=len(adapter)))
        if score is None:
            compressor = zstd_compressor()
            score = lambda data: len(compressor.compress(data))
        selected = min(candidates, key=lambda item: score(item[0]))
        adapter_kept = len(adapter) if len(candidates) == 3 and selected is candidates[-1] else 0
        display.log(f"Extreme: tested a {len(adapter)} B trained adapter; kept {adapter_kept} B")
        return selected
    else:
        magic = ADAPTIVE_MAGIC
        active_counts, ranks, direct, escape_count = encode_adaptive(codec, next_input, tokens, display)
        active = sum(active_counts)
        display.log(f"Shortlist: {active - escape_count} hits, {escape_count} escapes, "
                    f"{len(tokens) - active} skipped tokens; {len(ranks)} B ranks, {len(direct)} B raw IDs")
        payload = active_counts + ranks + direct
        return frame(magic, payload, rank_bytes=len(ranks))


def decode(inner, display, label="Decoding"):
    if inner.startswith(RAW_MAGIC):
        digest, separator, source = inner[len(RAW_MAGIC):].partition(b"\n")
        if not separator or sha256(source).hexdigest().encode("ascii") != digest:
            raise ValueError("decoded text checksum mismatch")
        return source
    if inner.startswith(ADAPTIVE_MAGIC):
        magic = ADAPTIVE_MAGIC
    elif inner.startswith(EXTREME_MAGIC):
        magic = EXTREME_MAGIC
    elif inner.startswith(MAGIC):
        magic = MAGIC
    else:
        raise ValueError("unrecognized model rank stream format")
    header, separator, ranks = inner[len(magic):].partition(b"\n")
    if not separator:
        raise ValueError("missing rank stream header")
    metadata = json.loads(header)
    if not isinstance(metadata, dict):
        raise ValueError("invalid rank stream header")
    prefix = metadata.get("prefix")
    count = metadata.get("tokens")
    digest = metadata.get("sha256")
    if not isinstance(prefix, str) or type(count) is not int or count < 0:
        raise ValueError("invalid prefix or token count")
    if magic == ADAPTIVE_MAGIC:
        block_count = (count + PREDICTION_BLOCK - 1) // PREDICTION_BLOCK
        split = metadata.get("rank_bytes")
        if type(split) is not int or split < 0 or block_count + split > len(ranks):
            raise ValueError("invalid shortlist stream length")
        active_counts = ranks[:block_count]
        if sum(active_counts) > split * 8 or any(
            active > min(PREDICTION_BLOCK, count - i * PREDICTION_BLOCK)
            for i, active in enumerate(active_counts)
        ):
            raise ValueError("invalid prediction block lengths")
        ranks = ranks[block_count:]
    elif magic == EXTREME_MAGIC:
        adapter_size = metadata.get("adapter_bytes")
        if type(adapter_size) is not int or not 0 <= adapter_size <= min(ADAPTER_BUDGET, len(ranks)):
            raise ValueError("invalid trained adapter size")
    elif count > len(ranks):
        raise ValueError("invalid token count")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("invalid original text checksum")
    model = metadata.get("model")
    if model != MODEL or metadata.get("revision") != REVISION:
        raise ValueError("unsupported model revision")
    if metadata.get("runtime") != runtime_versions():
        raise ValueError(f"decoding requires the encoder's runtime versions: {metadata.get('runtime')}")

    profile = metadata.get("device")
    if profile is not None and (not isinstance(profile, dict) or profile.get("type") != "cuda"):
        raise ValueError("unsupported inference device in the archive")
    codec = ranker(device_for("cuda" if profile else "cpu"))
    if profile != codec.profile:
        raise ValueError(f"decoding requires the encoder's device profile: {profile}")
    next_input = codec.start(prefix, count)
    display.start(label, count, codec.hardware)
    if magic == ADAPTIVE_MAGIC:
        tokens = decode_adaptive(codec, next_input, count, active_counts, ranks[:split], ranks[split:], display)
    else:
        tokens = []
        offset = 0
        entropy = None
        if magic == EXTREME_MAGIC:
            entropy = RankEntropyReader(ranks[adapter_size:])
            hints = read_adapter(ranks[:adapter_size], codec.config.vocab_size)
            history = deque(next_input[-2:], maxlen=2)
        for _ in range(count):
            if entropy is None:
                rank, offset = read_rank(ranks, offset, codec.config.vocab_size)
            else:
                rank = entropy.read(codec.config.vocab_size)
            logits = codec.logits(next_input)
            hint = hints.get(tuple(history)) if entropy is not None else None
            if hint is None:
                token = codec.token_at_rank(logits, rank)
            elif rank == 0:
                token = hint
            else:
                original = rank - 1 if rank <= codec.rank(logits, hint) else rank
                token = codec.token_at_rank(logits, original)
            if entropy is not None:
                history.append(token)
            display.step(codec, logits, token, rank)
            tokens.append(token)
            next_input = [token]
        if entropy is not None:
            entropy.check_end()
        elif offset != len(ranks):
            raise ValueError("trailing bytes in rank stream")
    source = (prefix + codec.text(tokens)).encode("utf-8")
    if sha256(source).hexdigest() != digest:
        raise ValueError("decoded text checksum mismatch")
    return source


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


def pack_file(source, prefix, display, device, mode):
    if source.is_dir():
        raise ValueError("ztok compresses one file. Use tar to archive a directory first.")
    info = source.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"input must be a regular file: {source}")
    data = source.read_bytes()
    name = source.name
    compressor = zstd_compressor()

    def compress(data, ranked):
        header = json.dumps([name, info.st_mode & 0o777, info.st_mtime_ns, ranked],
                            separators=(",", ":")).encode("ascii")
        return compressor.compress(FILE_MAGIC + header + b"\n" + data)

    archived = data.startswith(COMPRESSED_SIGNATURES) or data[257:262] == b"ustar"
    if not prefix and (not data or archived):
        display.log(f"Storing original bytes for {name!r}")
        return compress(data, False)
    try:
        ranked, _, _ = encode(data, prefix, display, f"Encoding {name!r}", device, mode,
                              score=lambda candidate: len(compress(candidate, True)))
    except (UnicodeDecodeError, UnrankableText) as exc:
        if prefix:
            raise
        display.log(f"Skipping the model for {name!r}: {exc}")
        return compress(data, False)
    plain = compress(data, False)
    if not ranked.startswith(RAW_MAGIC):
        compressed = compress(ranked, True)
        if prefix or len(compressed) < len(plain):
            return compressed
        display.log(f"Storing original bytes for {name!r}: model stream did not reduce archive size")
    return plain


def check_destination(path):
    if os.path.lexists(path):
        raise FileExistsError(f"output already exists: {path}")


def write_file(path, content, mode=None, mtime=None):
    with path.open("xb") as output:
        try:
            output.write(content)
            output.flush()
            if mode is not None:
                os.fchmod(output.fileno(), mode)
            if mtime is not None:
                os.utime(output.fileno(), ns=(mtime, mtime))
        except (OSError, KeyboardInterrupt):
            path.unlink()
            raise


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
    data = decode(payload, display, f"Decoding {name!r}") if ranked else payload
    if output is None:
        directory.mkdir(parents=True, exist_ok=True)
    write_file(destination, data, mode, mtime)
    return destination


def unzip_frame(data):
    import zstandard

    try:
        frame = zstandard.ZstdDecompressor().decompressobj()
        inner = frame.decompress(data)
    except zstandard.ZstdError as exc:
        raise ValueError(f"invalid zstd frame: {exc}") from exc
    if not frame.eof or frame.unused_data:
        raise ValueError("expected one complete zstd frame")
    return inner


def run(args, display):
    if args.output is not None:
        if args.mode == "decompress" and args.dir is not None:
            raise ValueError("choose an output path or --dir")
        check_destination(args.output)
    if args.mode == "compress":
        display.start(f"Reading {str(args.input)!r}")
        result = pack_file(args.input, args.prefix, display, args.device, args.strategy)
        write_file(args.output, result)
        return f"{args.output} ({len(result)} B)"
    if args.mode == "decompress":
        display.start("Removing the zstd layer")
        inner = unzip_frame(args.input.read_bytes())
        directory = args.dir or Path.cwd()
        if not inner.startswith(FILE_MAGIC):
            raise ValueError("unrecognized ztok archive")
        return unpack_file(inner, args.output, directory, display)
    data = args.input.read_bytes()
    if args.mode == "encode":
        result, count, payload_bytes = encode(data, args.prefix, display, device=args.device,
                                              mode=args.strategy)
        display.log(f"input={len(data)} B, tokens={count}, payload={payload_bytes} B")
    else:
        result = decode(data, display)
    write_file(args.output, result)
    return f"{args.output} ({len(result)} B)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, aliases, help_text in (
        ("encode", [], "write a raw model rank stream from UTF-8 text"),
        ("decode", [], "restore UTF-8 text from a raw model rank stream"),
        ("compress", ["c"], "compress a single file to the specified output"),
        ("decompress", ["d"], "restore an archive using its original name"),
    ):
        command = commands.add_parser(mode, aliases=aliases, help=help_text)
        command.set_defaults(mode=mode)
        command.add_argument("input", type=Path)
        if mode == "decompress":
            command.add_argument("output", type=Path, nargs="?", help="override the restored path")
            command.add_argument("-d", "--dir", type=Path, help="restore inside this directory")
        else:
            command.add_argument("output", type=Path)
        if mode in ("encode", "compress"):
            command.add_argument("--prefix", default="", help="exact opening text to seed the model")
            command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                                 help="inference device (default: CUDA when available)")
            strategy = command.add_mutually_exclusive_group()
            command.set_defaults(strategy="default")
            strategy.add_argument("--full-vocab", dest="strategy", action="store_const", const="default",
                                  help="use ordinary full-vocabulary ranking (default)")
            strategy.add_argument("--adaptive", dest="strategy", action="store_const", const="adaptive",
                                  help="use an adaptive shortlist with block-level prediction skips")
            strategy.add_argument("--extreme", dest="strategy", action="store_const", const="extreme",
                                  help="try entropy-coded ranks and a trained per-file adapter")

    args = parser.parse_args()
    try:
        with Display(terminal=True) as display:
            result = run(args, display)
        print(result)
    except KeyboardInterrupt:
        parser.exit(130, "ztok: interrupted\n")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
