"""Measure a PCM16 meeting using the standalone MOSS CPU CLI."""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

SR = 16_000
DEFAULT_CHUNK_SECONDS = 120
SCHEDULES = ("contiguous", "interleave", "activity", "balanced")
RESULT = re.compile(
    r"CPU_RESULT chunk=(\d+) eos=(\d+) generated=(\d+) enc=([\d.]+)ms prefill=([\d.]+)ms"
)


def add_chunk_arg(parser, *, extended=False):
    choices = (30, 60, 90, 120) + ((180, 240) if extended else ())
    parser.add_argument(
        "--chunk-sec", type=int, choices=choices, default=DEFAULT_CHUNK_SECONDS,
        help="Transcription window in seconds (default: %(default)s)",
    )


def resolve_link(parser, args):
    """Enable meeting-wide reassignment by default when CAM++ is present."""
    if args.link == "recurrent" and not args.cam:
        parser.error("Recurrent speaker linking requires --cam")
    if args.link is None and args.cam:
        args.link = "recurrent"


def add_hotwords_arg(parser):
    parser.add_argument(
        "--hotwords-file", type=Path,
        help="UTF-8 vocabulary, one term per line. Sent to each decoder on stdin.",
    )


def read_hotwords(path):
    limit = 25 * 1024
    with path.open("rb") as src:
        raw = src.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Hotword file exceeds 25 KiB")
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise ValueError("Hotwords must be UTF-8") from None
    if any((ord(ch) < 32 and ch != "\n") or 127 <= ord(ch) <= 159 for ch in text):
        raise ValueError("Control character in hotwords")
    terms = "，".join(word.strip() for word in text.split("\n") if word.strip())
    if not terms or "<|" in terms or "|>" in terms:
        raise ValueError("Empty hotwords or reserved token")
    if len(terms.encode("utf-8")) > limit:
        raise ValueError("Joined hotwords exceed 25 KiB")
    return terms


def default_max_new(chunk_seconds):
    return min(5120, max(1024, 24 * chunk_seconds))


def frame_windows(frames, chunk_seconds):
    size = SR * chunk_seconds
    return [(start, min(start + size, frames)) for start in range(0, frames, size)]


def activity_order(wav, windows, size, lanes, *, balance=False):
    """Estimate relative work from 20 ms PCM energies. Never remove any audio."""
    # A short final window must remain last in its CLI input. A middle
    # partial window would shift every subsequent fixed-size boundary.
    full = len(windows) - int(windows[-1][1] - windows[-1][0] < size)
    if full < 2:
        return windows
    if wav is None:
        raise ValueError("Activity scheduling requires the input WAV")
    import numpy as np

    with wave.open(str(wav), "rb") as src:
        energy = np.empty((full, size // (SR // 50)), dtype=np.float32)
        for row in energy:
            data = np.frombuffer(src.readframes(size), dtype="<i2")
            if len(data) != size:
                raise ValueError("Truncated PCM file")
            frames = data.astype(np.float32).reshape(-1, SR // 50)
            row[:] = 10 * np.log10((frames * frames).mean(axis=1) + 1)
    # Allow changes in room noise, with a global floor to keep quiet
    # windows from ranking as heavily as sustained speech.
    low, high = np.percentile(energy, [10, 95], axis=1)
    cutoff = np.maximum(np.percentile(energy, 10) + 3, np.minimum(low + 8, high - 6))
    active = (energy > cutoff[:, None]).sum(axis=1)
    if balance and lanes == 2 and full < len(windows) and len(windows) % lanes == 0:
        # With equally many windows, the worker getting the tail has less
        # audio. Assume the tail has average activity density. Change the
        # order only if that gap exceeds all the full-window deviations
        # combined. Otherwise keep the normal alternating assignment.
        fraction = (windows[-1][1] - windows[-1][0]) / size
        mean = float(active.mean())
        if (1 - fraction) * mean > np.abs(active - mean).sum():
            # Rank sustained speech in 100 ms intervals and place the
            # busiest full windows on the worker with the short tail.
            voiced = (energy > cutoff[:, None]).reshape(full, -1, 5).any(axis=2).sum(axis=1)
            rank = sorted(range(full), key=lambda i: -int(voiced[i]))
            mid = full // 2
            short = [windows[i] for i in rank[:mid]] + windows[full:]
            long = [windows[i] for i in rank[mid:]]
            return [w for pair in zip(long, short, strict=True) for w in pair]
    order = sorted(range(full), key=lambda i: -int(active[i]))
    # Assign high-activity windows first, reversing every other pass to
    # avoid giving one worker the heaviest window in every group.
    for start in range(lanes, full, lanes * 2):
        order[start : start + lanes] = reversed(order[start : start + lanes])
    return [windows[i] for i in order] + windows[full:]


def plan(frames, chunk_seconds, workers, group_chunks, schedule="contiguous", wav=None):
    """Lists by worker and CLI invocation, each holding original frame intervals."""
    windows = frame_windows(frames, chunk_seconds)
    count = len(windows)
    lanes = min(count, workers)
    if not lanes:
        raise ValueError("Empty input")
    if schedule in ("activity", "balanced"):
        windows = activity_order(
            wav, windows, chunk_seconds * SR, lanes, balance=schedule == "balanced"
        )
    groups = []
    for i in range(lanes):
        if schedule in ("interleave", "activity", "balanced"):
            lane = windows[i::lanes]
        elif schedule == "contiguous":
            lane = windows[count * i // lanes : count * (i + 1) // lanes]
        else:
            raise ValueError(f"Unknown schedule {schedule}")
        groups.append(
            [lane[j : j + group_chunks] for j in range(0, len(lane), group_chunks)]
        )
    return groups


def copy_windows(src, dest, intervals):
    with wave.open(str(src), "rb") as reader, wave.open(str(dest), "wb") as writer:
        writer.setparams(reader.getparams())
        for begin, end in intervals:
            if reader.tell() != begin:
                reader.setpos(begin)
            remaining = end - begin
            while remaining:
                buf = reader.readframes(min(remaining, SR * 10))
                if not buf or len(buf) % 2:
                    raise ValueError("Truncated PCM file")
                writer.writeframesraw(buf)
                remaining -= len(buf) // 2


def copy_audio(src, dest, begin, end):
    copy_windows(src, dest, [(begin, end)])


def add_decode_args(parser):
    parser.add_argument(
        "--paired-gqa",
        action="store_true",
        help="Share each decoder K/V head between two queries. Requires --kv f16.",
    )
    parser.add_argument(
        "--vnni-gqa",
        action="store_true",
        help="Pack F16 prompt history into an INT8 decode cache. Requires --paired-gqa and AVX-512 VNNI.",
    )
    parser.add_argument(
        "--vnni-decode",
        action="store_true",
        help="Run Q4_0 decoder projections with AVX-512 VNNI on x86.",
    )


def add_draft_args(parser):
    parser.add_argument(
        "--format-draft", choices=("tags", "time"),
        help="Propose delimiters and label prefixes, optionally timestamp digits. Verify with full logits.",
    )
    parser.add_argument(
        "--separate-draft-kv", action="store_true",
        help="Control experiment for --format-draft. Rescan KV separately for each candidate.",
    )
    parser.add_argument(
        "--huge-kv", action=argparse.BooleanOptionalAction, default=False,
        help="Request Linux transparent huge pages for static F16 KV. May increase resident memory.",
    )
    parser.add_argument(
        "--simd-mel", action="store_true",
        help="Vectorize independent Whisper frames on AVX-512 without changing reduction order.",
    )
    parser.add_argument(
        "--trace-tokens", action="store_true",
        help="Include generated token IDs in private per-window JSON for exact comparisons.",
    )


def check_draft_args(parser, args):
    if args.huge_kv and (
        not (args.paired_gqa and args.static_kv and args.amx_prefill_attn) or args.vnni_gqa
    ):
        parser.error("--huge-kv requires --paired-gqa --static-kv --amx-prefill-attn without --vnni-gqa")
    if args.separate_draft_kv and not args.format_draft:
        parser.error("--separate-draft-kv requires --format-draft")
    if args.format_draft and (
        not (args.paired_gqa and args.vnni_decode and args.static_kv) or args.vnni_gqa
    ):
        parser.error(
            "Verification requires --paired-gqa --vnni-decode --static-kv and excludes --vnni-gqa"
        )


def draft_flags(args):
    flags = []
    if args.format_draft:
        flags.extend(["--format-draft", args.format_draft])
    if args.separate_draft_kv:
        flags.append("--separate-draft-kv")
    if args.simd_mel:
        flags.append("--simd-mel")
    if args.huge_kv:
        flags.append("--huge-kv")
    if args.trace_tokens:
        flags.append("--trace-tokens")
    return flags


def verification(log, args, generated):
    mode = getattr(args, "format_draft", None)
    lines = re.findall(r"^VERIFY .*$", log, re.MULTILINE)
    if not mode:
        if lines:
            raise RuntimeError("Unexpected draft execution")
        return {}
    match = re.fullmatch(
        r"VERIFY groups=(\d+) rows=(\d+) proposed=(\d+) accepted=(\d+) shared=(\d)",
        lines[0] if len(lines) == 1 else "",
    )
    if not match:
        raise RuntimeError("Missing verification counters")
    groups, rows, proposed, accepted, shared = map(int, match.groups())
    if (
        rows != groups + proposed
        or generated != groups + accepted
        or not (accepted <= proposed <= 3 * groups)
        or shared != int(not args.separate_draft_kv)
    ):
        raise RuntimeError("Inconsistent verification counters")
    stride = re.findall(r"^KV_STRIDE initial=(\d+) reserved=(\d+)$", log, re.MULTILINE)
    expansion = re.findall(r"^KV_EXPAND from=(\d+) to=(\d+)$", log, re.MULTILINE)
    if len(stride) != int(getattr(args, "huge_kv", False)) or (expansion and expansion != stride):
        raise RuntimeError("Unexpected verification KV stride")
    if stride:
        initial, reserved = map(int, stride[0])
        if not 0 < initial <= reserved or initial % 256 or reserved % 256 or (expansion and initial == reserved):
            raise RuntimeError("Invalid verification KV stride")
    return {
        "verify_groups": groups,
        "verify_rows": rows,
        "draft_proposed": proposed,
        "draft_accepted": accepted,
        "shared_draft_kv": bool(shared),
        "kv_initial_stride": initial if stride else None,
        "kv_reserved_stride": reserved if stride else None,
        "kv_expanded": bool(expansion),
    }


def vnni_evidence(log, requested, generated):
    # Each decode graph invokes four fused projections per layer plus
    # the vocabulary. Prompt logits use the regular output projection.
    lines = re.findall(r"^VNNI_DECODE.*$", log, re.MULTILINE)
    if not requested and not lines:
        return 0
    steps = re.findall(r"^PROFILE_BATCH_SUMMARY decode_steps=(\d+) ", log, re.MULTILINE)
    if requested and len(lines) == len(steps) == 1:
        count = 28 * 4 + 1
        rows = count * generated
        calls = count * int(steps[0])
        if (generated == 0) == (calls == 0) and calls <= rows and re.fullmatch(
            rf"VNNI_DECODE matrices={count} calls={calls} rows={rows} bytes=[1-9]\d*",
            lines[0],
        ):
            return rows
    raise RuntimeError("Unexpected VNNI decode counts. Verify the CLI and Q4_0 model.")


def gqa_evidence(log, requested, generated):
    # Qwen3 in MOSS has 28 layers and eight KV heads. Count every evaluated
    # row, including rejected proposals and the row that predicts EOS.
    counts = re.findall(r"^PAIRED_GQA pairs=(\d+)$", log, re.MULTILINE)
    expected = generated * 28 * 8
    if counts != ([str(expected)] if requested else []):
        raise RuntimeError("Unexpected paired GQA count. Verify the CLI and KV format.")
    return expected if requested else 0


def prompt_lengths(log, count):
    lengths = [
        int(n) for n in re.findall(r"^CPU_RESULT .* prompt=(\d+)$", log, re.MULTILINE)
    ]
    if len(lengths) != count or min(lengths) <= 0:
        raise RuntimeError("Missing or invalid prompt lengths")
    return lengths


def compact_evidence(log, requested, generated, count):
    lines = re.findall(r"^VNNI_GQA.*$", log, re.MULTILINE)
    prompts = prompt_lengths(log, count) if requested else []
    pairs = generated * 28 * 8 if requested else 0
    prefixes = sum(prompts) * 28 * 8
    if lines != ([f"VNNI_GQA pairs={pairs} prompt_pairs={prefixes}"] if requested else []):
        raise RuntimeError("Unexpected VNNI GQA execution or prompt coverage")
    return {
        "vnni_gqa_pairs": pairs,
        "vnni_gqa_prompt_pairs": prefixes,
        "vnni_gqa_prompt_lengths": prompts,
    }


def add_attention_args(parser):
    parser.add_argument(
        "--amx-prefill-attn",
        action="store_true",
        help="Use BF16 tiles for causal Qwen3 prompt attention. Requires F16 KV.",
    )
    parser.add_argument(
        "--simd-gelu",
        action="store_true",
        help="Fuse Whisper FFN bias and GELU on AVX-512.",
    )


def add_tile_args(parser):
    add_decode_args(parser)
    add_draft_args(parser)
    add_attention_args(parser)
    parser.add_argument(
        "--amx-attn",
        action="store_true",
        help="Use BF16 tiles for Whisper self-attention",
    )
    for stage in ("encoder", "prefill"):
        parser.add_argument(
            "--amx-" + stage,
            choices=["bf16", "int8", "int8g"],
            help="AMX for large matrices only. int8g uses 256-channel groups.",
        )
    parser.add_argument(
        "--simulate-amx",
        action="store_true",
        help="Require a software tile simulation build. For quality checks only.",
    )


def check_tile_args(parser, args):
    check_draft_args(parser, args)
    if args.vnni_gqa and not args.paired_gqa:
        parser.error("--vnni-gqa requires --paired-gqa")
    if args.paired_gqa and args.kv != "f16":
        parser.error("--paired-gqa requires --kv f16")
    if args.amx_prefill_attn and args.kv != "f16":
        parser.error("--amx-prefill-attn requires --kv f16")
    targeted = (
        args.amx_encoder or args.amx_prefill or args.amx_attn or args.amx_prefill_attn
    )
    if args.amx_attn and args.head_attn:
        parser.error("Choose --amx-attn or --head-attn")
    if args.amx and (targeted or args.int8_encoder or args.vnni_decode):
        parser.error("Use the whole-model --amx layout separately from custom kernels")
    if args.amx_encoder and args.int8_encoder:
        parser.error("Choose one encoder projection implementation")
    if args.amx_prefill and args.prefill < 16:
        parser.error("AMX prefill requires at least 16 token rows")
    if args.simulate_amx and not targeted:
        parser.error("--simulate-amx requires a tile kernel")


def tile_evidence(log, args):
    stages = {}
    engine = "simulation" if args.simulate_amx else "hardware"
    spec = {"encoder": (96, args.amx_encoder), "prefill": (112, args.amx_prefill)}
    for match in re.finditer(
        r"AMX_STAGE engine=(\w+) stage=(\w+) type=(\w+) weights=(\d+) "
        r"used=(\d+) calls=(\d+) rows=(\d+) bytes=(\d+)",
        log,
    ):
        backend, stage, mode, *counts = match.groups()
        size, used, calls, rows, packed_bytes = map(int, counts)
        if (
            stage in stages
            or backend != engine
            or spec.get(stage) != (size, mode)
            or used != size
            or calls < size
            or calls % size
            or rows < calls * 16
            or packed_bytes <= 0
        ):
            raise RuntimeError("Unexpected AMX engine, format or matrix usage")
        stages[stage] = {
            "engine": backend,
            "format": mode,
            "weights": size,
            "used": used,
            "calls": calls,
            "rows": rows,
            "packed_bytes": packed_bytes,
        }
    if set(stages) != {k for k, (_, mode) in spec.items() if mode}:
        raise RuntimeError("Missing evidence that the requested AMX projections ran")
    return stages


def attention_evidence(log, args, engine, intervals, whisper_heads):
    mel_clips = whisper_heads // (24 * 16) if getattr(args, "simd_mel", False) else 0
    if re.findall(r"^SIMD_MEL.*$", log, re.MULTILINE) != ["SIMD_MEL frames=3000"] * mel_clips:
        raise RuntimeError("Unexpected number of SIMD Mel frames")
    gelu_rows = whisper_heads // 16 * 1500 if args.simd_gelu else 0
    gelu = re.findall(r"^SIMD_GELU.*$", log, re.MULTILINE)
    if gelu != ([f"SIMD_GELU rows={gelu_rows}"] if args.simd_gelu else []):
        raise RuntimeError("Unexpected number of SIMD GELU rows")
    causal = re.findall(r"^AMX_PREFILL_ATTN.*$", log, re.MULTILINE)
    expected = []
    heads = rows = 0
    prompts = []
    if args.amx_prefill_attn:
        # Derive the causal work from actual unpadded prompt lengths,
        # independently of the hardware counters and the prompt template.
        prompts = prompt_lengths(log, len(intervals))
        heads = 28 * 16 * sum(math.ceil(n / args.prefill) for n in prompts)
        rows = 28 * 16 * sum(prompts)
        expected = [
            f"AMX_PREFILL_ATTN engine={engine} type=bf16 heads={heads} rows={rows}"
        ]
    if causal != expected:
        raise RuntimeError("AMX prefill attention did not cover the requested prompts")
    return {
        "simd_mel_frames": mel_clips * 3000,
        "simd_gelu_rows": gelu_rows,
        "amx_prefill_attention_heads": heads,
        "amx_prefill_attention_rows": rows,
        "amx_prefill_prompt_lengths": prompts,
    }


def repack_counts(log, args):
    layout = "AMX" if args.amx else "CPU_REPACK"
    repack = re.search(layout + r" matrices=(\d+)", log)
    matrices = int(repack[1]) if repack else 0
    late = re.findall(r"^REPACK_FALLBACK .*$", log, re.MULTILINE)
    if not late:
        return matrices, 0
    match = re.fullmatch(r"REPACK_FALLBACK matrices=([1-9]\d*)", late[0])
    if not (
        match and len(late) == 1 and matrices and args.repack and not args.amx
        and args.amx_prefill and args.vnni_decode and args.format_draft
    ):
        raise RuntimeError("Unexpected deferred projection weights")
    # This model has 28 layers, four fused projections per layer.
    count = int(match[1])
    if count > 28 * 4:
        raise RuntimeError("Too many deferred projection weights")
    return matrices + count, count


def parse_run(log, stdout, intervals, args):
    # Fail on accidental batch fallback, missing EOS, or silent failures in the CLI.
    summary = re.search(r"PROFILE_MEETING \[slots=(\d+) kv=(\w+).*?chunks=(\d+)", log)
    if not summary or "[mt E]" in log:
        raise RuntimeError(f"CPU inference failed\n{log[-1800:]}")
    slots, kv, reported = summary.groups()
    actual_threads = re.search(r"CPU threads: (\d+)", log)
    if (
        not actual_threads
        or int(actual_threads[1]) != args.threads
        or not re.search(r"backend: CPU\s*$", log, re.MULTILINE)
    ):
        raise RuntimeError(f"Expected CPU backend with {args.threads} threads")
    if int(slots) != args.slots or kv != {"f16": "F16", "q8": "Q8_0"}[args.kv]:
        raise RuntimeError(f"Unexpected effective slots={slots} kv={kv}")
    matrices, fallback = repack_counts(log, args)
    integer = re.search(r"INT8_ENCODER matrices=(\d+) mode=W7A8\b", log)
    enc_matrices = int(integer[1]) if integer else 0
    heads = bool(re.search(r"CPU_HEAD_ATTN heads=16 frames=\d+", log))
    if args.head_attn != heads:
        raise RuntimeError(
            "Unexpected encoder attention backend. Check the build and CPU mode."
        )
    if enc_matrices != (96 if args.int8_encoder else 0):
        raise RuntimeError(
            "Unexpected number of W7A8 encoder matrices. Check the CPU build and Q8_0 weights."
        )
    if args.amx and not matrices:
        raise RuntimeError(
            "AMX was requested but not activated. Check the binary, model and OS support."
        )
    if args.repack and not matrices:
        raise RuntimeError(
            "No weights were repacked for this CPU and format. Retry without --repack."
        )
    attention = re.findall(r"AMX_ATTN engine=(\w+) type=bf16 heads=(\d+)", log)
    head_count = (
        16 * 24 * sum(math.ceil((end - begin) / (30 * SR)) for begin, end in intervals)
    )
    expected_engine = "simulation" if args.simulate_amx else "hardware"
    if attention != ([(expected_engine, str(head_count))] if args.amx_attn else []):
        raise RuntimeError(
            "AMX attention engine or number of computed heads does not match the audio"
        )
    chunks = json.loads(stdout)
    expected = len(intervals)
    finished = sorted(RESULT.findall(log), key=lambda r: int(r[0]))
    if (
        len(chunks) != expected
        or int(reported) != expected
        or [int(r[0]) for r in finished] != list(range(expected))
    ):
        raise RuntimeError(
            f"Expected {expected} chunks, got {len(chunks)}, {len(finished)} completed"
        )
    for i, (chunk, (_, eos, count, enc, prefill)) in enumerate(zip(chunks, finished)):
        offset = i * args.chunk_sec
        begin, end = intervals[i]
        duration = (end - begin) / SR
        if (
            abs(chunk["offset"] - offset) > 1 / SR
            or abs(chunk["duration"] - duration) > 1 / SR
        ):
            raise ValueError(f"Wrong time base for chunk {i}")
        if getattr(args, "trace_tokens", False):
            ids = chunk.get("token_ids")
            if not isinstance(ids, list) or len(ids) != int(count) or any(
                type(token) is not int or token < 0 for token in ids
            ):
                raise RuntimeError("Invalid or missing generated token trace")
        elif "token_ids" in chunk:
            raise RuntimeError("Unexpected token trace without --trace-tokens")
        if not int(eos):
            raise RuntimeError(
                f"Hit generation limit at {begin / SR}s. Use smaller chunks or raise --max-new."
            )
        chunk.update(
            offset=begin / SR,
            duration=duration,
            generated=int(count),
            enc_s=float(enc) / 1000,
            prefill_s=float(prefill) / 1000,
        )
    summary = re.search(r"avg_active=([\d.]+) decode_time=([\d.]+)ms", log)
    if not summary and any(ch["generated"] for ch in chunks):
        raise RuntimeError("Missing decode timing")
    generated = sum(ch["generated"] for ch in chunks)
    detail = verification(log, args, generated)
    hints = re.findall(r"^KV_HUGEPAGE advised_bytes=(\d+)$", log, re.MULTILINE)
    if len(hints) != int(getattr(args, "huge_kv", False)):
        raise RuntimeError("Unexpected KV huge page hint count")
    evaluated = detail.get("verify_rows", generated)
    steps = re.findall(r"^PROFILE_BATCH_SUMMARY decode_steps=(\d+) ", log, re.MULTILINE)
    stats = {
        **detail,
        "decode_steps": int(steps[0]) if len(steps) == 1 else None,
        "start": intervals[0][0] / SR,
        "duration": sum(end - begin for begin, end in intervals) / SR,
        "input_offsets_s": [begin / SR for begin, _ in intervals],
        "slots": int(slots),
        "kv_advised_bytes": int(hints[0]) if hints else None,
        "kv": kv,
        "packed_matrices": matrices,
        "late_packed_matrices": fallback,
        "int8_encoder_matrices": enc_matrices,
        "amx_stages": tile_evidence(log, args),
        "amx_attention_heads": head_count if args.amx_attn else 0,
        **attention_evidence(log, args, expected_engine, intervals, head_count),
        "head_attn": heads,
        "gqa_pairs": gqa_evidence(log, args.paired_gqa, evaluated),
        **compact_evidence(log, args.vnni_gqa, generated, expected),
        "vnni_rows": vnni_evidence(log, args.vnni_decode, evaluated),
        "mean_active_slots": float(summary[1]) if summary else 0,
        "decode_s": float(summary[2]) / 1000 if summary else 0,
    }
    return chunks, stats


def worker_input(src, dest, intervals, total_frames):
    # A single worker may still receive a permutation of the entire file.
    if (
        intervals[0][0] == 0
        and intervals[-1][1] == total_frames
        and all(a[1] == b[0] for a, b in itertools.pairwise(intervals))
    ):
        return src
    copy_windows(src, dest, intervals)
    return dest


def worker(lane, groups, total_frames, args, tmp, hotwords=None):
    opts = {k: v for k, v in os.environ.items() if not k.startswith("MTD_")}
    opts.update(
        MTD_DEVICE="cpu",
        MTD_THREADS=str(args.threads),
        MTD_CPU_BATCH="1",
        MTD_CPU_AMX=str(int(args.amx)),
        MTD_CPU_REPACK=str(int(args.repack)),
        MTD_CPU_INT8_ENCODER=str(int(args.int8_encoder)),
        MTD_CPU_HEAD_ATTN=str(int(args.head_attn)),
        MTD_AMX_ATTN=str(int(args.amx_attn)),
        MTD_AMX_PREFILL_ATTN=str(int(args.amx_prefill_attn)),
        MTD_SIMD_MEL=str(int(args.simd_mel)),
        MTD_SIMD_GELU=str(int(args.simd_gelu)),
        MTD_CPU_PROFILE="1",
        MTD_CPU_PROMPT_LIMIT=str(128 + 14 * args.chunk_sec),
        MTD_STATIC_KV=str(int(args.static_kv)),
        MTD_HUGE_KV=str(int(args.huge_kv)),
        MTD_PAIRED_GQA=str(int(args.paired_gqa)),
        MTD_VNNI_GQA=str(int(args.vnni_gqa)),
        MTD_VNNI_DECODE=str(int(args.vnni_decode)),
        MTD_FORMAT_DRAFT=str({None: 0, "tags": 1, "time": 2}[args.format_draft]),
        MTD_SEPARATE_DRAFT_KV=str(int(args.separate_draft_kv)),
        MTD_TRACE_TOKENS=str(int(args.trace_tokens)),
        MTD_PREFILL_CHUNK=str(args.prefill),
        MTD_WHISPER_BWIN=str(args.bwin),
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if args.amx_encoder:
        opts["MTD_AMX_ENCODER"] = args.amx_encoder
    if args.amx_prefill:
        opts["MTD_AMX_PREFILL"] = args.amx_prefill
    prefix = ["taskset", "-c", args.cpu_list[lane]] if args.cpu_list else []
    results = []
    for intervals in groups:
        clock = time.perf_counter()
        path = worker_input(args.wav, tmp / f"lane-{lane}.wav", intervals, total_frames)
        cmd = prefix + [
            str(args.cli.resolve()),
            "transcribe",
            str(args.model),
            str(path),
            "--chunk-sec",
            str(args.chunk_sec),
            "--parallel-slots",
            str(args.slots),
            "--kv-" + args.kv,
            "--max-new",
            str(args.max_new),
            "--format",
            "chunks-json",
        ]
        if hotwords is not None:
            cmd.append("--hotwords-stdin")
        run = subprocess.run(
            cmd, env=opts, input=hotwords, capture_output=True, text=True, encoding="utf-8", check=False
        )
        if args.logs:
            (args.logs / f"{intervals[0][0]}.log").write_text(
                run.stderr, encoding="utf-8"
            )
        if run.returncode:
            raise RuntimeError(f"CLI exited {run.returncode}\n{run.stderr[-1500:]}")
        chunks, stats = parse_run(run.stderr, run.stdout, intervals, args)
        stats.update(lane=lane, elapsed_s=round(time.perf_counter() - clock, 4))
        results.append((chunks, stats))
    return results


def merge(chunks, links, anomalies=None):
    """Clip timestamps and retain chunk-local identities for quality comparison."""
    segments = []
    counters = {"empty_chunks": 0, "bad_timestamps": 0, "unmatched_segments": 0}
    for idx, chunk in enumerate(chunks):
        mapping = links[idx] if links is not None else {}
        counters["empty_chunks"] += int(not chunk["segments"])
        for pos, seg in enumerate(chunk["segments"]):
            a, b = seg["start"], seg["end"]
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("Non-finite segment time")
            lost = min(chunk["duration"], b) <= max(0, a)
            if a < 0 or b > chunk["duration"] + 0.01 or lost:
                counters["bad_timestamps"] += 1
                if anomalies is not None:
                    anomalies.append(
                        {
                            "chunk": idx,
                            "segment": pos,
                            "offset": chunk["offset"],
                            "original_start": a,
                            "original_end": b,
                            "action": "dropped" if lost else "clipped",
                            "local_speaker": seg["speaker"],
                            "text": seg["text"],
                        }
                    )
            a = max(0, a)
            b = min(chunk["duration"], b)
            if b <= a:
                continue
            local = seg["speaker"]
            if links is None:
                speaker = f"C{idx:04d}-{local}"
            else:
                counters["unmatched_segments"] += int(local not in mapping)
                # Keep incomplete mappings local. Assigning a missing ID to
                # the first participant silently merges unrelated speakers.
                # A confirmed guest may share one local label with a
                # resident. Only that individual turn has a position key.
                speaker = mapping.get(pos, mapping.get(local, f"C{idx:04d}-{local}"))
            segments.append(
                {
                    "chunk": idx,
                    "local_speaker": local,
                    "speaker": speaker,
                    "start": round(a + chunk["offset"], 6),
                    "end": round(b + chunk["offset"], 6),
                    "text": seg["text"],
                }
            )
    return sorted(segments, key=lambda s: (s["start"], s["end"])), counters


def transcribe(args):
    start = time.perf_counter()
    # Read once so every lane and subsequent group sees the same vocabulary.
    hotwords = read_hotwords(args.hotwords_file) if args.hotwords_file else None
    with wave.open(str(args.wav), "rb") as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (
            1,
            2,
            SR,
        ):
            raise ValueError("Use 16 kHz mono PCM16 WAV")
        frames = reader.getnframes()
    groups = plan(
        frames, args.chunk_sec, args.workers, args.group_chunks, args.schedule, args.wav
    )

    def open_cam():
        from speaker import CamPlus

        return CamPlus(args.cam, args.cam_threads)

    if args.logs:
        args.logs.mkdir(exist_ok=True, parents=True)
    with (
        tempfile.TemporaryDirectory(prefix="moss-cpu-") as tmp,
        concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as pool,
    ):
        def recognize(lane, group):
            result = worker(lane, group, frames, args, Path(tmp), hotwords)
            return result, time.perf_counter()

        jobs = [pool.submit(recognize, i, g) for i, g in enumerate(groups)]
        prepared = {}
        cam = None
        if (
            args.cam
            and args.format_draft
            and len(jobs) == 2
            and args.cam_workers >= 2
            and args.cam_threads == 1
        ):
            cam = open_cam()
            ready, live = concurrent.futures.wait(
                jobs, return_when=concurrent.futures.FIRST_COMPLETED
            )
            if live:
                early, _ = next(iter(ready)).result()
                batch = [chunk for windows, _ in early for chunk in windows]
                # Reuse at most the threads released by the first ASR lane.
                workers = min(args.cam_workers // 2, args.threads)
                vectors = cam.extract_windows(args.wav, batch, workers)
                prepared = {
                    c["offset"]: v for c, v in zip(batch, vectors, strict=True)
                }
        finished = [job.result() for job in jobs]
    results = [item for lane, _ in finished for item in lane]
    chunks = sorted(
        (c for group, _ in results for c in group), key=lambda c: c["offset"]
    )
    # Report only speaker work on the critical path after the last ASR job.
    asr_end = max(t for _, t in finished) if prepared else time.perf_counter()
    links = None
    if args.cam:
        if cam is None:
            cam = open_cam()
        links = cam.link(
            args.wav,
            chunks,
            args.link,
            args.similarity,
            args.min_seconds,
            args.cam_workers,
            prepared=prepared,
        )
    anomalies = []
    segments, warnings = merge(chunks, links, anomalies)
    end = time.perf_counter()
    elapsed = end - start
    duration = frames / SR
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_mib = children.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    simulated = args.simulate_amx or os.environ.get("MOSS_TRANSLATED_TEST") == "1"
    profile = {
        "model": args.model.name,
        "hotwords": hotwords is not None,
        "workers": len(groups),
        "schedule": args.schedule,
        "threads_per_worker": args.threads,
        "chunk_seconds": args.chunk_sec,
        "slots": args.slots,
        "kv": args.kv,
        "static_kv": args.static_kv,
        "huge_kv": args.huge_kv,
        "paired_gqa": args.paired_gqa,
        "vnni_gqa": args.vnni_gqa,
        "vnni_decode": args.vnni_decode,
        "format_draft": args.format_draft,
        "separate_draft_kv": args.separate_draft_kv,
        "trace_tokens": args.trace_tokens,
        "group_chunks": args.group_chunks,
        "max_new": args.max_new,
        "repack": args.repack,
        "amx": args.amx,
        "amx_encoder": args.amx_encoder,
        "amx_prefill": args.amx_prefill,
        "amx_attn": args.amx_attn,
        "amx_prefill_attn": args.amx_prefill_attn,
        "simd_mel": args.simd_mel,
        "simd_gelu": args.simd_gelu,
        "simulate_amx": args.simulate_amx,
        "int8_encoder": args.int8_encoder,
        "head_attn": args.head_attn,
        "prefill": args.prefill,
        "bwin": args.bwin,
        "chunks": len(chunks),
        "complete_eos": len(chunks),
        "guided_padding_stops": sum(c.get("silent_tail_stop", False) for c in chunks),
        "segments": len(segments),
        "dropped_segments": sum(a["action"] == "dropped" for a in anomalies),
        "output_speakers": len({s["speaker"] for s in segments})
        if links is not None
        else None,
        "speaker_link": args.cam.name if args.cam else None,
        "cam_workers": args.cam_workers if args.cam else None,
        "cam_threads": args.cam_threads if args.cam else None,
        "link_mode": args.link if args.cam else None,
        "similarity": args.similarity if args.cam and args.link != "online" else None,
        "min_seconds": args.min_seconds
        if args.cam and args.link != "online"
        else None,
        "audio_s": duration,
        "early_voice_windows": len(prepared),
        "asr_wall_s": round(asr_end - start, 4),
        "link_and_merge_s": round(end - asr_end, 4),
        "elapsed_s": round(elapsed, 4),
        "audio_s_per_s": None if simulated else round(duration / elapsed, 4),
        "min_per_audio_hour": None if simulated else round(60 * elapsed / duration, 4),
        "peak_single_child_mib": round(peak_mib, 1),
        "sum_encode_s": round(sum(c["enc_s"] for c in chunks), 4),
        "sum_prefill_s": round(sum(c["prefill_s"] for c in chunks), 4),
        "sum_decode_s": round(sum(r["decode_s"] for _, r in results), 4),
        "generated": sum(c["generated"] for c in chunks),
        **warnings,
    }
    return {
        "audio_seconds": duration,
        "profile": profile,
        "runs": [r for _, r in results],
        "timestamp_anomalies": anomalies,
        "windows": [{k: v for k, v in c.items() if k != "segments"} for c in chunks],
        "segments": segments,
    }


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--threads", type=positive, default=8)
    parser.add_argument("--slots", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument(
        "--schedule",
        choices=SCHEDULES,
        default="contiguous",
        help="Order complete windows by time or activity. Balanced also handles a short final window.",
    )
    parser.add_argument(
        "--cpu-list", action="append", help="Linux taskset list, once per worker"
    )
    parser.add_argument(
        "--group-chunks",
        type=positive,
        default=30,
        help="Maximum chunks per CLI launch",
    )
    add_chunk_arg(parser, extended=True)
    add_hotwords_arg(parser)
    parser.add_argument("--max-new", type=positive)
    parser.add_argument("--prefill", type=positive, default=512)
    parser.add_argument("--bwin", type=int, choices=(1, 2), default=1)
    parser.add_argument("--kv", choices=("f16", "q8"), default="f16")
    parser.add_argument(
        "--static-kv",
        action="store_true",
        help="Reserve each KV cache up front. Useful if long, dense chunks trigger growth.",
    )
    layout = parser.add_mutually_exclusive_group()
    add_tile_args(parser)
    parser.add_argument(
        "--head-attn",
        action="store_true",
        help="Experimental head-parallel attention in the Whisper encoder",
    )
    parser.add_argument(
        "--int8-encoder",
        action="store_true",
        help="Experimental W7A8 encoder projections. Requires fused Q8_0 encoder weights.",
    )
    layout.add_argument("--repack", action="store_true")
    layout.add_argument(
        "--amx",
        action="store_true",
        help="Experimental AMX INT8 layout on compatible Linux x86 CPUs",
    )
    parser.add_argument(
        "--cam",
        type=Path,
        help="CAM++ ONNX model. Without it speaker labels are local.",
    )
    parser.add_argument("--cam-threads", type=positive, default=2)
    parser.add_argument(
        "--cam-workers",
        type=positive,
        default=1,
        help="Extract speaker features from this many windows at once",
    )
    parser.add_argument(
        "--link", choices=("online", "offline", "recurrent"),
        help="Speaker linking mode (default with --cam: recurrent)",
    )
    parser.add_argument(
        "--similarity", type=float, default=0.55, help="Offline linkage threshold"
    )
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=5.0,
        help="Minimum clean speech for anchors",
    )
    args = parser.parse_args()
    check_tile_args(parser, args)
    resolve_link(parser, args)
    if not 0 < args.similarity < 1 or not 0 < args.min_seconds <= args.chunk_sec:
        parser.error("Invalid offline speaker linking thresholds")
    args.max_new = args.max_new or default_max_new(args.chunk_sec)
    if not 256 <= args.max_new <= (5120 if args.slots == 1 else 3072):
        parser.error("Use --max-new 256..3072 for multiple slots, 256..5120 otherwise")
    if args.cpu_list and (
        len(args.cpu_list) != args.workers or not sys.platform.startswith("linux")
    ):
        parser.error("--cpu-list requires Linux and one list for each worker")
    if args.out.exists():
        parser.error(f"Output exists: {args.out}")
    result = transcribe(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result["profile"], ensure_ascii=False))


if __name__ == "__main__":
    main()
