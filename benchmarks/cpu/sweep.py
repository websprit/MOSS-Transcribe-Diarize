"""Compare a fixed meeting across worker counts, CPU threads and decode slots."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from pathlib import Path

from host import choose_cores, core_groups, describe, measured
from review import token_digest
from run import (
    SCHEDULES, add_chunk_arg, add_hotwords_arg, add_tile_args, check_tile_args,
    draft_flags, resolve_link,
)


def parse_config(text):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*x(?:[1-9]|1[0-6])", text):
        raise argparse.ArgumentTypeError("expected WORKERSxTHREADSxSLOTS, e.g. 2x8x4")
    return tuple(map(int, text.split("x")))


def stage_times(meeting, wall):
    """Estimate the critical path. Times from concurrent workers cannot be added."""
    lanes = {}
    windows = {w["offset"]: w for w in meeting["windows"]}
    if len(windows) != len(meeting["windows"]):
        raise ValueError("Duplicate window offset")
    for run in meeting["runs"]:
        # Each lane may launch more than one CLI when group-chunks is exceeded.
        lane = lanes.setdefault(
            run["lane"], {"elapsed": 0.0, "encode": 0.0, "prefill": 0.0, "decode": 0.0}
        )
        lane["elapsed"] += run["elapsed_s"]
        lane["decode"] += run["decode_s"]
        offsets = run.get("input_offsets_s")
        if offsets is None:  # Older measurements used only consecutive windows.
            stop = run["start"] + run["duration"]
            offsets = [s for s in windows if run["start"] <= s < stop]
        for offset in offsets:
            window = windows.pop(offset, None)
            if window is None:
                raise ValueError("Missing or repeated window")
            lane["encode"] += window["enc_s"]
            lane["prefill"] += window["prefill_s"]
    if windows or not lanes:
        raise ValueError("Incomplete timing records")
    slowest = max(lanes, key=lambda key: lanes[key]["elapsed"])
    last = lanes[slowest]
    gap = last["elapsed"] - min(lane["elapsed"] for lane in lanes.values())
    stages = {k: last[k] for k in ("encode", "prefill", "decode")}
    stages["speaker_merge"] = meeting["profile"]["link_and_merge_s"]
    # Includes loading, I/O, process start and timing/rounding error.
    stages["other"] = wall - sum(stages.values())
    return {
        "longest_lane": slowest,
        "worker_gap_s": round(gap, 4),
        "largest_stage": max(stages, key=stages.get),
        **{k + "_s": round(v, 4) for k, v in stages.items()},
    }


def commands(args, groups):
    runner = Path(__file__).with_name("run.py")
    runs = []
    for workers, threads, slots in args.config:
        if args.pin:
            cores = choose_cores(groups, workers, threads, args.smt, args.spread_smt)
        name = f"{workers}x{threads}x{slots}"
        argv = [
            sys.executable,
            str(runner),
            str(args.wav),
            "--cli",
            str(args.cli),
            "--model",
            str(args.model),
            "--workers",
            str(workers),
            "--schedule",
            args.schedule,
            "--threads",
            str(threads),
            "--slots",
            str(slots),
            "--kv",
            args.kv,
            "--chunk-sec",
            str(args.chunk_sec),
            "--prefill",
            str(args.prefill),
            "--bwin",
            str(args.bwin),
            "--group-chunks",
            str(args.group_chunks),
        ]
        if args.hotwords_file:
            argv.extend(["--hotwords-file", str(args.hotwords_file)])
        if args.max_new is not None:
            argv += ["--max-new", str(args.max_new)]
        if args.amx:
            argv.append("--amx")
        if args.amx_encoder:
            argv.extend(["--amx-encoder", args.amx_encoder])
        if args.amx_prefill:
            argv.extend(["--amx-prefill", args.amx_prefill])
        if args.simulate_amx:
            argv.append("--simulate-amx")
        if args.amx_attn:
            argv.append("--amx-attn")
        if args.amx_prefill_attn:
            argv.append("--amx-prefill-attn")
        if args.simd_gelu:
            argv.append("--simd-gelu")
        if args.repack:
            argv.append("--repack")
        if args.int8_encoder:
            argv.append("--int8-encoder")
        if args.head_attn:
            argv.append("--head-attn")
        if args.static_kv:
            argv.append("--static-kv")
        if args.paired_gqa:
            argv.append("--paired-gqa")
        if args.vnni_gqa:
            argv.append("--vnni-gqa")
        if args.vnni_decode:
            argv.append("--vnni-decode")
        argv.extend(draft_flags(args))
        if args.cam:
            argv += ["--cam", str(args.cam), "--link", args.link]
            argv += [
                "--cam-threads",
                str(args.cam_threads),
                "--cam-workers",
                str(args.cam_workers),
            ]
        if args.pin:
            for lane in range(workers):
                cpus = cores[threads * lane : threads * (lane + 1)]
                argv += ["--cpu-list", ",".join(map(str, cpus))]
        runs.append((name, argv))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for local transcripts and timings",
    )
    p.add_argument(
        "--config",
        type=parse_config,
        action="append",
        required=True,
        help="WORKERSxTHREADSxSLOTS",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--schedule", choices=SCHEDULES, default="contiguous"
    )
    layout = p.add_mutually_exclusive_group()
    add_tile_args(p)
    p.add_argument(
        "--head-attn", action="store_true", help="Use head-parallel encoder attention"
    )
    p.add_argument(
        "--int8-encoder",
        action="store_true",
        help="Use experimental W7A8 encoder projections",
    )
    layout.add_argument("--repack", action="store_true")
    layout.add_argument(
        "--amx",
        action="store_true",
        help="Experimental AMX INT8 layout on compatible Linux x86 CPUs",
    )
    p.add_argument(
        "--pin", action="store_true", help="Linux. One logical CPU per physical core"
    )
    p.add_argument(
        "--cores", help="Explicit ordered logical CPUs for --pin, e.g. 0,2,4,6"
    )
    p.add_argument("--kv", choices=["f16", "q8"], default="f16")
    p.add_argument("--static-kv", action="store_true")
    add_chunk_arg(p)
    add_hotwords_arg(p)
    p.add_argument("--prefill", type=int, default=512, help="Tokens per prefill step")
    p.add_argument(
        "--bwin",
        type=int,
        choices=(1, 2),
        default=1,
        help="30-second encoder windows per batch",
    )
    p.add_argument(
        "--group-chunks",
        type=int,
        default=30,
        help="Maximum windows per CLI invocation",
    )
    p.add_argument("--max-new", type=int, help="Generated token limit per window")
    p.add_argument("--cam", type=Path)
    p.add_argument(
        "--link", choices=("offline", "recurrent"),
        help="Speaker linking mode (default with --cam: recurrent)",
    )
    p.add_argument("--cam-threads", type=int, default=2)
    p.add_argument("--cam-workers", type=int, default=1)
    p.add_argument(
        "--textgrid", type=Path, help="Score a WAV starting at time 0 of the reference"
    )
    p.add_argument(
        "--smt",
        action="store_true",
        help="With --pin, allow logical siblings when more threads than cores are requested",
    )
    p.add_argument(
        "--spread-smt",
        action="store_true",
        help="Prefer one sibling per worker on each core if the topology fits",
    )
    p.add_argument(
        "--target-min", type=float, default=15, help="Wall minutes per hour of audio"
    )
    p.add_argument("--hourly-usd", type=float)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    check_tile_args(p, args)
    if min(args.group_chunks, args.prefill) < 1:
        p.error("Use a positive --group-chunks and --prefill")
    if args.max_new is not None:
        upper = 3072 if any(c[2] > 1 for c in args.config) else 5120
        if not 256 <= args.max_new <= upper:
            p.error(f"Use --max-new 256..{upper} with these slot counts")
    if args.repeats < 1 or len(set(args.config)) != len(args.config):
        p.error("Provide unique configurations and a positive repeat count")
    if args.textgrid and not args.cam:
        p.error("Use --cam for meeting-level cpCER")
    resolve_link(p, args)
    if min(args.cam_workers, args.cam_threads) < 1:
        p.error("Use positive counts for speaker embedding workers and threads")
    if not math.isfinite(args.target_min) or args.target_min <= 0:
        p.error("Use a positive finite target")
    if args.smt and (not args.pin or args.cores):
        p.error("--smt requires --pin without an explicit --cores list")
    if args.spread_smt and not args.smt:
        p.error("--spread-smt requires --smt")
    if args.hourly_usd is not None and (
        not math.isfinite(args.hourly_usd) or args.hourly_usd < 0
    ):
        p.error("Hourly cost must be non-negative")
    if args.cores and not args.pin:
        p.error("Use --pin with --cores")
    if args.pin and not sys.platform.startswith("linux"):
        p.error("CPU affinity requires Linux")
    try:
        groups = (
            [[int(x)] for x in args.cores.split(",")]
            if args.cores
            else (core_groups() if args.pin else [])
        )
        cores = [cpu for group in groups for cpu in group]
        if args.pin and (
            len(set(cores)) != len(cores)
            or not set(cores).issubset(os.sched_getaffinity(0))
        ):
            p.error("Every pinned CPU must be unique and in the allowed CPU set")
        queue = commands(args, groups)
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))
    meta = {
        "host": describe(),
        "pin_groups": groups,
        "commands": dict(queue),
        "repeats": args.repeats,
        "target_min": args.target_min,
        "hourly_usd": args.hourly_usd,
    }
    if args.dry_run:
        print(json.dumps(meta, indent=2))
        return
    # Keep a local input digest so post-hoc comparisons can distinguish
    # different meetings of the same duration, even across container runs.
    digest = hashlib.sha256()
    with args.wav.open("rb") as audio:
        for block in iter(lambda: audio.read(1024 * 1024), b""):
            digest.update(block)
    meta["audio_sha256"] = digest.hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(json.dumps(meta, indent=2))
    rng = random.Random(42)
    scores = {name: [] for name, _ in queue}
    for i in range(args.repeats):
        rng.shuffle(queue)
        for name, cmd in queue:
            path = args.out / f"{name}-{i}.json"
            output, wall, counters = measured([*cmd, "--out", str(path)])
            row = json.loads(output)
            row.update(outer_wall_s=wall, **counters)
            if not row["segments"]:
                raise RuntimeError(
                    f"No transcript from {name}. Check input and model before measuring speed."
                )
            meeting = json.loads(path.read_text())
            row["stages"] = stage_times(meeting, wall)
            row["segments_sha256"] = hashlib.sha256(
                json.dumps(
                    meeting["segments"], sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
            if args.trace_tokens:
                row["raw_tokens_sha256"] = token_digest(meeting["windows"])
            if args.textgrid:
                from score import rates, read_reference, score

                hyp = meeting["segments"]
                row.update(
                    rates([score(read_reference(args.textgrid, row["audio_s"]), hyp)])
                )
            scores[name].append(row)
            with (args.out / "measurements.jsonl").open("a") as log:
                print(json.dumps({"config": name, "trial": i + 1, **row}), file=log)
            print(
                name,
                i + 1,
                "wall_s",
                wall,
                "tokens",
                row["generated"],
                "empty",
                row["empty_chunks"],
                "largest_stage",
                row["stages"]["largest_stage"],
                flush=True,
            )
    summary = []
    for name, rows in scores.items():

        def median(key, rows=rows):
            return statistics.median(r[key] for r in rows)

        elapsed = median("outer_wall_s")
        simulated = args.simulate_amx or meta["host"]["translated_test"]
        peaks = [r["sampled_tree_rss_mib"] for r in rows if r["sampled_tree_rss_mib"]]
        slowest = max(r["outer_wall_s"] for r in rows)
        rate = elapsed / median("audio_s")
        summary.append(
            {
                "config": name,
                "translated_test": meta["host"]["translated_test"],
                "amx_encoder": args.amx_encoder,
                "amx_prefill": args.amx_prefill,
                "amx_attn": args.amx_attn,
                "amx_prefill_attn": args.amx_prefill_attn,
                "simd_mel": args.simd_mel,
                "huge_kv": args.huge_kv,
                "simd_gelu": args.simd_gelu,
                "paired_gqa": args.paired_gqa,
                "vnni_gqa": args.vnni_gqa,
                "vnni_decode": args.vnni_decode,
                "format_draft": args.format_draft,
                "separate_draft_kv": args.separate_draft_kv,
                "trace_tokens": args.trace_tokens,
                "group_chunks": args.group_chunks,
                "link_mode": args.link if args.cam else None,
                "simulate_amx": args.simulate_amx,
                "median_s": elapsed,
                "min_s": min(r["outer_wall_s"] for r in rows),
                "max_s": slowest,
                "audio_s": median("audio_s"),
                "margin_s": None
                if simulated
                else round(args.target_min * median("audio_s") / 60 - slowest, 4),
                "all_within_time_budget": None
                if simulated
                else 60 * slowest <= args.target_min * median("audio_s"),
                "sampled_tree_rss_mib": max(peaks) if peaks else "",
                "avg_child_cpus_median": median("avg_child_cpus"),
                "max_major_faults": max(r["major_faults"] for r in rows),
                "unique_outputs": len({r["segments_sha256"] for r in rows}),
                "unique_token_traces": len({r["raw_tokens_sha256"] for r in rows})
                if args.trace_tokens else None,
                "max_unmatched_segments": max(r["unmatched_segments"] for r in rows),
                "min_per_audio_hour": None if simulated else round(60 * rate, 4),
                "audio_s_per_s": None if simulated else round(1 / rate, 3),
                "usd_per_audio_hour": round(rate * args.hourly_usd, 6)
                if args.hourly_usd is not None and not simulated
                else "",
                "peak_one_child_mib": max(r["peak_single_child_mib"] for r in rows),
                "max_empty_chunks": max(r["empty_chunks"] for r in rows),
                "max_bad_timestamps": max(r["bad_timestamps"] for r in rows),
                "max_dropped_segments": max(r["dropped_segments"] for r in rows),
                "min_tokens": min(r["generated"] for r in rows),
                "max_tokens": max(r["generated"] for r in rows),
                **(
                    {k: median(k) for k in ("cer", "cpcer", "der")}
                    if args.textgrid
                    else {}
                ),
            }
        )
    summary.sort(key=lambda row: row["median_s"])
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    with (args.out / "stages.csv").open("w", newline="") as f:
        stage_rows = [
            {"config": name, "trial": i, "wall_s": r["outer_wall_s"], **r["stages"]}
            for name, rows in scores.items()
            for i, r in enumerate(rows, 1)
        ]
        writer = csv.DictWriter(f, fieldnames=stage_rows[0].keys())
        writer.writeheader()
        writer.writerows(stage_rows)
    print((args.out / "summary.csv").read_text())
    if meta["host"]["translated_test"]:
        print("Translated test. These times are not native x86 measurements.")
    if args.simulate_amx:
        print("AMX tile simulation only. Ignore elapsed times for hardware selection.")
    if summary[0]["audio_s"] < 3600 or not args.cam:
        print(
            "Screening only. Verify a full 60-minute file with --cam for the end-to-end time target."
        )
    print("Inspect quality, empty windows, speaker counts and timestamps separately.")


if __name__ == "__main__":
    main()
