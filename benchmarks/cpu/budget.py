"""Compare sensitivity to a separate CPU-only LLM benchmark.

No row in this calculation is a measurement of MOSS on a cloud SKU.
Uses the same M3 CPU with 4 or 8 threads as a cross-check, and applies
a deliberately simple *assumption* about P and D scaling to ask how
much speed the encoder would have to sustain on a candidate machine.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "results"


def read_csv(filename):
    with (ROOT / filename).open(encoding="utf-8") as src:
        return list(csv.DictReader(src))


def m3_proxies():
    # Same Qwen1.5 fixture as the cloud data, not the Qwen3 in MOSS.
    rows = json.loads((ROOT / "m3-llama.json").read_text())["measurements"]
    return {
        (row["n_threads"], "P" if row["n_prompt"] else "D"): row["avg_ts"]
        for row in rows
    }


def reference_times():
    stages = read_csv("m3-stages.csv")
    timings = {}
    for threads, case in [(4, "four60"), (8, "eight60-p1")]:
        samples = [s for s in stages if s["case"] == case]
        if sorted(s["meeting"] for s in samples) != ["m0", "m1"]:
            raise ValueError(f"Incomplete reference for {case}")
        timings[threads] = tuple(
            sum(float(row[stage]) for row in samples)
            for stage in ("encode_s", "prefill_s", "decode_s")
        )
    return timings


def scale(stages, base_p, base_d, other_p, other_d):
    """What if encode/prefill scale with PP1024 and decode with TG1024?"""
    if min(base_p, base_d, other_p, other_d) <= 0:
        raise ValueError("Throughput must be positive")
    enc, pp, gen = stages
    return enc * base_p / other_p, pp * base_p / other_p, gen * base_d / other_d


def sensitivity(stages, available):
    """Fraction of the scaled throughput needed within a fixed ASR budget."""
    enc, pp, gen = stages
    if available <= 0:
        raise ValueError("No ASR time left")
    spare = available - pp - gen
    return {
        "required_fraction": sum(stages) / available,
        "encoder_limit_s_per_30s": spare / 120,
        "required_encoder_fraction": enc / spare if spare > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=900, help="Seconds per hour")
    parser.add_argument("--other", type=float, default=50, help="Non-ASR reserve in s")
    args = parser.parse_args()
    if not (0 <= args.other < args.budget and math.isfinite(args.budget)):
        parser.error("Expected 0 <= other < budget, both finite")
    proxy = m3_proxies()
    ref = reference_times()
    for src, dst in [(4, 8), (8, 4)]:
        test = scale(
            ref[src], proxy[src, "P"], proxy[src, "D"], proxy[dst, "P"], proxy[dst, "D"]
        )
        ratios = [
            100 * (a / b - 1)
            for a, b in zip((*test, sum(test)), (*ref[dst], sum(ref[dst])))
        ]
        print(
            f"M3 {src} to {dst}, relative error % (encode, prefill, decode, total):",
            *(f"{v:+.2f}" for v in ratios),
            file=sys.stderr,
        )
    print("Scenario only. Cloud MOSS speeds are unmeasured.", file=sys.stderr)
    out = []
    for row in read_csv("cloud-proxy.csv"):
        t = int(row["llama_threads"])
        trial = scale(
            ref[t],
            proxy[t, "P"],
            proxy[t, "D"],
            float(row["pp1024_mean"]),
            float(row["tg1024_mean"]),
        )
        out.append(
            {
                "vendor": row["vendor"],
                "instance": row["instance"],
                "reference_threads": t,
                **{
                    k: round(v, 4) if v is not None else ""
                    for k, v in sensitivity(trial, args.budget - args.other).items()
                },
            }
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(out, key=lambda r: r["required_fraction"]))


if __name__ == "__main__":
    main()
