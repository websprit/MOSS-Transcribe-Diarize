"""Benchmark identical meeting and worker layouts across AMX formats."""

import argparse
import csv
import itertools
import os
import subprocess
import sys
from pathlib import Path

from review import review
from run import (
    SCHEDULES,
    add_attention_args,
    add_chunk_arg,
    add_decode_args,
    add_draft_args,
    add_hotwords_arg,
    check_draft_args,
    draft_flags,
    positive,
)
from sweep import parse_config

HERE = Path(__file__).resolve().parent
# Allow a small correction at a window boundary, but don't credit a fast
# run that turned an impossible timestamp into a long, clipped utterance.
MAX_TIMESTAMP_OVERSHOOT_S = 0.25
FORMATS = ("off", "int8", "int8g", "bf16")
MODES = ["baseline", "attn-only"] + [
    "-".join(pair)
    for pair in itertools.product(FORMATS, repeat=2)
    if pair != ("off", "off")
]


def flags(mode, simulate):
    if mode == "baseline":
        return []
    if mode == "attn-only":
        return ["--amx-attn"] + (["--simulate-amx"] if simulate else [])
    encoder, prefill = mode.split("-")
    opts = []
    if encoder != "off":
        opts += ["--amx-encoder", encoder]
    if prefill != "off":
        opts += ["--amx-prefill", prefill]
    if simulate:
        opts.append("--simulate-amx")
    return opts


def is_hour_trial(result):
    """Eligibility for the *timing* check only. Speech quality needs its own review."""
    overshoot = result.get("max_timestamp_overshoot_s")
    timestamps_ok = (
        0 <= overshoot <= MAX_TIMESTAMP_OVERSHOOT_S
        if overshoot is not None
        else result.get("max_bad_timestamps") == 0
    )
    return (
        result["environment"] == "x86_8_logical"
        and result["target_minutes_per_hour"] in (3.5, 15)
        and result["full_3600s_with_speakers"]
        and result["allowed_cpus"] == 8
        and (result["quota_cpus"] is None or result["quota_cpus"] >= 8)
        and result["min_speakers"] > 0
        and timestamps_ok
        and result["max_dropped_segments"] == 0
        and result["max_unmatched_segments"] == 0
    )


def run(args, binary, model, backend):
    modes = args.mode or (
        ["baseline"]
        if backend == "cpu"
        else ["baseline", "int8-off", "int8-int8", "int8-bf16", "bf16-bf16"]
    )
    configs = args.config or [(2, 4, 4)]
    if (
        len(set(modes)) != len(modes)
        or args.repeats < 1
        or len(set(configs)) != len(configs)
    ):
        raise ValueError("Use unique modes and configs, and positive repeats")
    if any(workers * threads > 8 for workers, threads, _ in configs):
        raise ValueError(
            "This comparison is limited to 8 vCPUs. Use sweep.py for larger machines."
        )
    if args.head_attn and "attn-only" in modes:
        raise ValueError("--head-attn cannot be combined with --mode attn-only")
    if (args.amx_attn or args.amx_prefill_attn) and modes == ["baseline"]:
        raise ValueError(
            "Use --mode attn-only to run AMX attention without projections"
        )
    if backend not in {"cpu", "simulate", "amx"} or (
        backend == "cpu" and modes != ["baseline"]
    ):
        raise ValueError("Use a compatible setup.sh build or an AMX bundle")
    if backend == "amx" and os.environ.get("MOSS_TRANSLATED_TEST") == "1":
        raise ValueError("AMX measurements require a native Linux host")

    def verify(program, flag, name, *markers, extra=()):
        test = subprocess.run(
            [str(binary / program), flag, *extra],
            capture_output=True,
            text=True,
            check=False,
        )
        print(test.stdout, end="", flush=True)
        if test.returncode or not all(m in test.stdout for m in markers):
            raise RuntimeError(f"{name} verification failed. " + test.stderr[-500:])
        return test.stderr

    if args.paired_gqa:
        markers = ["GQA_OK cases=24 values=196608 "]
        if args.format_draft:
            markers.append("VERIFY_GQA_OK exact=1")
        verify("moss-check-gqa", "--full", "Paired GQA", *markers)
    if args.vnni_gqa:
        verify(
            "moss-check-gqa",
            "--check-vnni-gqa",
            "VNNI GQA",
            "VNNI_GQA_OK cases=72 values=589824 ",
        )
    if args.vnni_decode:
        verify(
            "moss-kernel-bench", "--check-vnni", "VNNI", "VNNI_OK cases=96 values=126720 "
        )
    if args.simd_gelu:
        verify("moss-kernel-bench", "--check-gelu", "SIMD GELU", "GELU_OK values=262144 ")
    if args.simd_mel:
        log = verify(
            "moss-transcribe", "--check-mel", "SIMD Mel", "MEL_OK cases=2 values=480000 exact=1",
            extra=[str(model / "mixed.gguf")],
        )
        if log.splitlines().count("SIMD_MEL frames=3000") != 2:
            raise RuntimeError("Missing SIMD Mel execution evidence")
    if any(m != "baseline" for m in modes):
        expected = "simulation" if backend == "simulate" else "hardware"
        markers = [f"AMX_OK engine={expected} "]
        if args.amx_attn or args.amx_prefill_attn or "attn-only" in modes:
            markers.append("AMX_SOFTMAX_OK cases=39 exact=1")
        if args.amx_prefill_attn:
            markers.append(f"AMX_CAUSAL_OK engine={expected} cases=12 ")
        verify("moss-check-amx", "--full", "AMX", *markers)
    wav = args.wav.resolve(strict=True)
    reference = None if args.no_reference else (args.textgrid or wav.with_suffix(".TextGrid"))
    if args.textgrid and not reference.is_file():
        raise FileNotFoundError(reference)
    command = [
        sys.executable,
        str(HERE / "sweep.py"),
        str(wav),
        "--cli",
        str(binary / "moss-transcribe"),
        "--model",
        str(model / "mixed.gguf"),
        "--cam",
        str(model / "campplus.onnx"),
        "--cam-workers",
        "8",
        "--cam-threads",
        "1",
        "--repeats",
        str(args.repeats),
        "--target-min",
        str(args.target_min),
        "--repack",
        "--chunk-sec",
        str(args.chunk_sec),
        "--group-chunks",
        str(args.group_chunks),
        "--prefill",
        str(args.prefill),
        "--bwin",
        str(args.bwin),
        "--kv",
        args.kv,
        "--schedule",
        args.schedule,
        "--link",
        args.link,
    ]
    if args.hotwords_file:
        command.extend(["--hotwords-file", str(args.hotwords_file)])
    if reference is not None and reference.is_file():
        command.extend(["--textgrid", str(reference)])
    if sys.platform.startswith("linux") and not args.no_pin:
        command.extend(["--pin", "--smt"])
        if args.spread_smt:
            command.append("--spread-smt")
    if args.head_attn:
        command.append("--head-attn")
    if args.static_kv:
        command.append("--static-kv")
    if args.paired_gqa:
        command.append("--paired-gqa")
    if args.vnni_gqa:
        command.append("--vnni-gqa")
    if args.vnni_decode:
        command.append("--vnni-decode")
    command.extend(draft_flags(args))
    if args.simd_gelu:
        command.append("--simd-gelu")
    for workers, threads, slots in configs:
        command.extend(["--config", f"{workers}x{threads}x{slots}"])
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "comparison.csv").open("x", newline="") as dest:
        writer = None
        for index, mode in enumerate(modes, 1):
            out = args.out / mode
            print("Measuring", mode, flush=True)
            options = flags(mode, backend == "simulate")
            if args.amx_attn and mode not in ("baseline", "attn-only"):
                options.append("--amx-attn")
            if args.amx_prefill_attn and mode != "baseline":
                options.append("--amx-prefill-attn")
            subprocess.run([*command, "--out", str(out), *options], check=True)
            for report in review(out, index):
                eligible = is_hour_trial(report)
                row = {
                    "mode": mode,
                    "hour_within_900s": report["max_s"] <= 900 if eligible else None,
                    "hour_within_210s": report["max_s"] <= 210 if eligible else None,
                    **report,
                }
                if writer is None:
                    writer = csv.DictWriter(dest, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                dest.flush()
                print(
                    mode,
                    row["config"],
                    "median_s",
                    row["median_s"],
                    "max_s",
                    row["max_s"],
                    "hour_within_210s",
                    row["hour_within_210s"],
                    "hour_within_900s",
                    row["hour_within_900s"],
                    "cpcer",
                    row["max_cpcer"],
                    "der",
                    row["max_der"],
                    flush=True,
                )
    print("Local numerical report", args.out / "comparison.csv")


def main(bundle=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if bundle is None:
        parser.add_argument(
            "work", type=Path, help="Work directory created by setup.sh"
        )
    parser.add_argument(
        "wav",
        type=Path,
        help="16 kHz mono PCM16. Matching .TextGrid is used if present.",
    )
    parser.add_argument(
        "out", type=Path, help="New directory for local transcripts and comparison.csv"
    )
    parser.add_argument(
        "--preset",
        choices=("xeon-8-meeting", "xeon-8-draft", "xeon-8-fast", "xeon-8-f16"),
        help="8-vCPU AMX, 120 s windows. Meeting and draft presets link recurring voices automatically.",
    )
    parser.add_argument(
        "--mode",
        action="append",
        choices=MODES,
        help="Repeat to compare encoder-prefill pairs, baseline or attn-only",
    )
    parser.add_argument(
        "--config",
        action="append",
        type=parse_config,
        help="WORKERSxTHREADSxSLOTS. Default 2x4x4.",
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--textgrid", type=Path)
    reference.add_argument(
        "--no-reference", action="store_true",
        help="Skip automatic .TextGrid discovery and scoring, even for a matching file.",
    )
    parser.add_argument(
        "--link", choices=("offline", "recurrent"), default="recurrent",
        help="Meeting speaker linking mode (default: %(default)s)",
    )
    add_chunk_arg(parser)
    add_hotwords_arg(parser)
    parser.add_argument("--group-chunks", type=positive)
    parser.add_argument("--prefill", type=positive)
    parser.add_argument(
        "--bwin",
        type=int,
        choices=(1, 2),
        default=1,
        help="30-second encoder windows per batch",
    )
    parser.add_argument("--kv", choices=("f16", "q8"), default="f16")
    parser.add_argument("--static-kv", action="store_true")
    add_decode_args(parser)
    add_draft_args(parser)
    parser.set_defaults(huge_kv=None)
    add_attention_args(parser)
    parser.add_argument("--schedule", choices=SCHEDULES)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--target-min", type=float, choices=(3.5, 15), help="Wall minutes per hour of audio")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--head-attn", action="store_true")
    attention.add_argument(
        "--amx-attn",
        action="store_true",
        help="Also run BF16 attention for non-baseline modes",
    )
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument(
        "--spread-smt", action=argparse.BooleanOptionalAction,
        help="With CPU pinning, prefer one logical sibling per worker on each core",
    )
    args = parser.parse_args()
    draft = args.preset == "xeon-8-draft"
    meeting = args.preset == "xeon-8-meeting" or draft
    if args.huge_kv is None:
        args.huge_kv = draft
    if args.spread_smt is None:
        args.spread_smt = draft and not args.no_pin
    if args.no_pin and args.spread_smt:
        parser.error("--spread-smt requires CPU pinning")
    args.target_min = args.target_min or (3.5 if draft else 15)
    args.group_chunks = args.group_chunks or (120 if meeting else 30)
    if args.preset:
        if args.mode or args.config or args.head_attn or args.kv != "f16":
            parser.error(
                "Use explicit flags without --preset for a custom mode, layout or KV format"
            )
        fast = args.preset == "xeon-8-fast"
        if not fast and args.vnni_gqa:
            parser.error(f"The {args.preset} preset requires an F16 decode cache")
        args.mode = ["int8-bf16" if fast else "int8-int8"]
        args.config = [(2, 4, 16 if fast or meeting else 8)]
        args.static_kv = args.static_kv or meeting
        if draft:
            args.format_draft = args.format_draft or "time"
            args.simd_mel = True
        args.amx_attn = args.amx_prefill_attn = args.simd_gelu = True
        args.paired_gqa = args.vnni_decode = True
        args.vnni_gqa = fast
        args.prefill = args.prefill or (1024 if fast or meeting else 512)
        args.schedule = args.schedule or ("balanced" if draft else "activity")
    else:
        args.prefill = args.prefill or 512
        args.schedule = args.schedule or "contiguous"
    check_draft_args(parser, args)
    if args.vnni_gqa and not args.paired_gqa:
        parser.error("--vnni-gqa requires --paired-gqa")
    if args.paired_gqa and args.kv != "f16":
        parser.error("--paired-gqa requires --kv f16")
    if args.amx_prefill_attn and args.kv != "f16":
        parser.error("--amx-prefill-attn requires --kv f16")
    if bundle is None:
        work = args.work.resolve()
        run(args, work / "build", work / "models", (work / "mode").read_text().strip())
    else:
        run(args, bundle / "bin" / "amx", bundle / "models", "amx")


if __name__ == "__main__":
    main()
