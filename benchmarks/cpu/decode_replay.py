"""Replay continuous batching for the pinned MOSS 60-second Q8/Q4 recipe.

Only generated lengths and scheduling are replayed. The logical model footprint
and padded KV shapes below are not measurements of traffic or throughput.
The fixed prompt for a full 60-second window contains 859 tokens.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from run import SR, plan

PROMPT = 859
# 28 layers of fused QKV, output, gate/up, down and a single shared output
# projection. Q4_0 stores 32 coefficients in 18 bytes, including the scale.
LINEAR = 28 * (1024 * (2048 + 1024 + 1024) + 2048 * 1024 + 3 * 1024 * 3072)
Q4_BYTES = (LINEAR + 151936 * 1024) // 32 * 18
KV_WIDTH = 28 * 2 * 8 * 128
FRAME_COUNT = 60 * SR


def replay(lengths, slots):
    """Return graph calls, live rows and summed padded context lengths."""
    if type(slots) is not int or not 1 <= slots <= 16:
        raise ValueError("Choose 1 to 16 decoder slots")
    if any(type(n) is not int or not 0 <= n <= 5120 for n in lengths):
        raise ValueError("Expected per-window generated token counts in 0..5120")
    # Prefill predicts the first token. An immediate EOS never enters decode.
    # Every emitted non-EOS token is fed back once, including the final one.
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
        span = (PROMPT + past + 1 + 63) // 64 * 64
        steps += 1
        rows += len(live)
        padded += len(live) * span
        live = [(n, age + 1) for n, age in live if age + 1 < n]


def verified_lengths(doc):
    p = doc["profile"]
    windows = doc["windows"]
    if not (
        windows
        and p["chunks"] == p["complete_eos"] == len(windows)
        and p["chunk_seconds"] == 60
        and p["audio_s"] == 60 * len(windows)
        and all(
            w["offset"] == 60 * i and w["duration"] == 60 for i, w in enumerate(windows)
        )
    ):
        raise ValueError("Expected complete 60-second windows with EOS")
    counts = {w["offset"]: w["generated"] for w in windows}
    for run in doc["runs"]:
        try:
            lengths = [counts.pop(at) for at in run["input_offsets_s"]]
        except KeyError as e:
            raise ValueError("Unexpected or duplicate input offset") from e
        steps, rows, _ = replay(lengths, run["slots"])
        if not lengths or not math.isclose(
            run["mean_active_slots"], rows / steps if steps else 0, abs_tol=0.000051
        ):
            raise ValueError("Replay differs from the recorded active-slot count")
    values = [w["generated"] for w in windows]
    if counts or sum(values) != p["generated"]:
        raise ValueError("Missing windows or inconsistent token count")
    return values


def scenarios(lengths, group_chunks=30):
    """Model one use of the Q4 matrices per batch and one copy of the
    rounded attention view per active row. No caching or kernel model.
    """
    if group_chunks < 1 or not lengths:
        raise ValueError("Need a positive group size and at least one window")
    for workers in (1, 2):
        if workers > len(lengths):
            continue
        for schedule in ("contiguous", "interleave"):
            groups = plan(
                len(lengths) * FRAME_COUNT, 60, workers, group_chunks, schedule
            )
            for slots in (1, 2, 4, 8):
                costs = []
                padded = total = 0
                for lane in groups:
                    cost = 0
                    for batch in lane:
                        n, active, kv = replay(
                            [lengths[a // FRAME_COUNT] for a, _ in batch], slots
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
    lengths = verified_lengths(json.loads(args.transcript.read_text(encoding="utf-8")))
    results = list(scenarios(lengths, args.group_chunks))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
