"""Replay continuous batching for full 60- or 120-second MOSS Q8/Q4 windows.

Only generated lengths and scheduling are replayed. The logical model footprint
and padded KV shapes below are not measurements of traffic or throughput.
The pinned prompt has 859 tokens at 60 seconds and 1638 at 120 seconds.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from run import DEFAULT_CHUNK_SECONDS, SR, plan

PROMPT_TOKENS = {60: 859, 120: 1638}
# 28 layers of fused QKV, output, gate/up, down and a single shared output
# projection. Q4_0 stores 32 coefficients in 18 bytes, including the scale.
LINEAR = 28 * (1024 * (2048 + 1024 + 1024) + 2048 * 1024 + 3 * 1024 * 3072)
Q4_BYTES = (LINEAR + 151936 * 1024) // 32 * 18
KV_WIDTH = 28 * 2 * 8 * 128


def replay(lengths, slots, *, chunk_seconds=DEFAULT_CHUNK_SECONDS):
    """Return graph calls, live rows and summed padded context lengths."""
    if type(slots) is not int or not 1 <= slots <= 16:
        raise ValueError("Choose 1 to 16 decoder slots")
    if any(type(n) is not int or not 0 <= n <= 5120 for n in lengths):
        raise ValueError("Expected per-window generated token counts in 0..5120")
    # Prefill predicts the first token. An immediate EOS never enters decode.
    # Every emitted non-EOS token is fed back once, including the final one.
    if chunk_seconds not in PROMPT_TOKENS:
        raise ValueError("Replay needs full 60- or 120-second windows")
    prompt = PROMPT_TOKENS[chunk_seconds]
    queue = iter(n for n in lengths if n)
    live = []
    steps = rows = padded = 0
    while True:
        while len(live) < slots:
            n = next(queue, None)
            if n is None:
                break
            live.append((n, 0))
        if not live:
            return steps, rows, padded
        past = max(age for _, age in live)
        span = (prompt + past + 1 + 63) // 64 * 64
        steps += 1
        rows += len(live)
        padded += len(live) * span
        live = [(n, age + 1) for n, age in live if age + 1 < n]


def verified_lengths(doc):
    p = doc["profile"]
    if p.get("format_draft"):
        raise ValueError(
            "Single-token replay cannot infer draft acceptance from window lengths. "
            "Use a run without --format-draft."
        )
    windows = doc["windows"]
    seconds = p["chunk_seconds"]
    if not (
        windows
        and p["chunks"] == p["complete_eos"] == len(windows)
        and seconds in PROMPT_TOKENS
        and p["audio_s"] == seconds * len(windows)
        and all(
            w["offset"] == seconds * i and w["duration"] == seconds
            for i, w in enumerate(windows)
        )
    ):
        raise ValueError("Expected complete 60- or 120-second windows with EOS")
    counts = {w["offset"]: w["generated"] for w in windows}
    for run in doc["runs"]:
        try:
            lengths = [counts.pop(at) for at in run["input_offsets_s"]]
        except KeyError as e:
            raise ValueError("Unexpected or duplicate input offset") from e
        prompts = run.get("amx_prefill_prompt_lengths")
        if prompts and prompts != [PROMPT_TOKENS[seconds]] * len(lengths):
            raise ValueError("Unexpected prompt lengths for the recorded window size")
        steps, rows, _ = replay(lengths, run["slots"], chunk_seconds=seconds)
        if not lengths or not math.isclose(
            run["mean_active_slots"], rows / steps if steps else 0, abs_tol=0.000051
        ):
            raise ValueError("Replay differs from the recorded active-slot count")
    values = [w["generated"] for w in windows]
    if counts or sum(values) != p["generated"]:
        raise ValueError("Missing windows or inconsistent token count")
    return values


def scenarios(lengths, group_chunks=30, *, chunk_seconds=DEFAULT_CHUNK_SECONDS):
    """Model one use of the Q4 matrices per batch and one copy of the
    rounded attention view per active row. No caching or kernel model.
    """
    if group_chunks < 1 or not lengths:
        raise ValueError("Need a positive group size and at least one window")
    frames = chunk_seconds * SR
    for workers in (1, 2):
        if workers > len(lengths):
            continue
        for schedule in ("contiguous", "interleave"):
            groups = plan(
                len(lengths) * frames, chunk_seconds, workers, group_chunks, schedule
            )
            for slots in (1, 2, 4, 8):
                costs = []
                padded = total = 0
                for lane in groups:
                    cost = 0
                    for batch in lane:
                        n, active, kv = replay(
                            [lengths[a // frames] for a, _ in batch], slots,
                            chunk_seconds=chunk_seconds,
                        )
                        cost += n
                        padded += kv
                        total += active
                    costs.append(cost)
                steps = sum(costs)
                yield {
                    "workers": workers,
                    "slots": slots,
                    "schedule": schedule,
                    "group_chunks": group_chunks,
                    "tokens": total,
                    "total_steps": steps,
                    "max_worker_steps": max(costs),
                    "mean_active": round(total / steps, 4) if steps else 0,
                    "q4_logical_gb": round(steps * Q4_BYTES / 1e9, 3),
                    "f16_kv_view_gb": round(padded * KV_WIDTH * 2 / 1e9, 3),
                    "q8_kv_view_gb": round(padded * (KV_WIDTH // 32) * 34 / 1e9, 3),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "transcript", type=Path, help="Numerical fields from run.py JSON"
    )
    parser.add_argument("--group-chunks", type=int, default=30)
    args = parser.parse_args()
    doc = json.loads(args.transcript.read_text(encoding="utf-8"))
    lengths = verified_lengths(doc)
    results = list(
        scenarios(lengths, args.group_chunks, chunk_seconds=doc["profile"]["chunk_seconds"])
    )
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
