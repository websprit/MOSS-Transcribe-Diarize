"""Optional integration test on the first channel of the ten-minute AISHELL-4 sample.

Keep the shorter first window and its slot fixed while changing the adjacent
speech. Both second windows must stay active until the first reaches EOS.
Compare local segments before voice clustering, which depends on the whole file.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from run import (
    RESULT,
    SR,
    add_decode_args,
    attention_evidence,
    compact_evidence,
    copy_windows,
    gqa_evidence,
    verification,
    vnni_evidence,
)


def check(work, sample, threads, amx, paired_gqa=False, vnni_decode=False, vnni_gqa=False,
          check_static_kv=False, check_format_draft=False):
    step = 30 * SR
    environment = {k: v for k, v in os.environ.items() if not k.startswith("MTD_")}
    environment.update(MTD_CPU_REPACK="1", MTD_THREADS=str(threads), MTD_DEVICE="cpu")
    if paired_gqa:
        environment["MTD_PAIRED_GQA"] = "1"
    if vnni_gqa:
        environment["MTD_VNNI_GQA"] = "1"
    if vnni_decode:
        environment["MTD_VNNI_DECODE"] = "1"
    if amx:
        environment.update(
            MTD_AMX_ENCODER="int8", MTD_AMX_PREFILL="int8", MTD_AMX_ATTN="1"
        )
    if check_static_kv:
        environment.update(MTD_AMX_PREFILL_ATTN="1", MTD_PREFILL_CHUNK="256")
    if check_format_draft:
        environment["MTD_TRACE_TOKENS"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        first = []
        others = []
        for neighbor in (2, 4):
            wav = Path(tmp) / "pair.wav"
            intervals = [(3 * step, 4 * step), (neighbor * step, (neighbor + 1) * step)]
            if check_static_kv:
                # Force a slot refill, including when the first speaker is
                # much shorter than the adjacent window.
                intervals.append((step, 2 * step))
            copy_windows(sample, wav, intervals)
            cmd = [
                work / "build" / "moss-transcribe",
                "transcribe",
                work / "models" / "mixed.gguf",
                wav,
                "--chunk-sec",
                "30",
                "--parallel-slots",
                "2",
                "--kv-f16",
                "--max-new",
                "1024",
                "--format",
                "chunks-json",
            ]
            run = subprocess.run(
                cmd, check=True, env=environment, capture_output=True, text=True
            )
            records = sorted(RESULT.findall(run.stderr))
            if (
                len(records) != len(intervals)
                or any(int(r[1]) != 1 for r in records)
                or int(records[0][2]) > int(records[1][2])
            ):
                raise RuntimeError(
                    "Need two EOS results with the first slot shorter than its neighbor"
                )
            generated = sum(int(r[2]) for r in records)
            gqa_evidence(run.stderr, paired_gqa, generated)
            compact_evidence(run.stderr, vnni_gqa, generated, len(intervals))
            vnni_evidence(run.stderr, vnni_decode, generated)
            if check_static_kv:
                fixed = subprocess.run(
                    cmd, check=True, env=dict(environment, MTD_STATIC_KV="1"),
                    capture_output=True, text=True,
                )
                fixed_records = sorted(RESULT.findall(fixed.stderr))
                if fixed.stdout != run.stdout or [r[:3] for r in fixed_records] != [r[:3] for r in records]:
                    raise RuntimeError("Static and dynamic KV outputs differ")
                options = SimpleNamespace(simd_gelu=False, amx_prefill_attn=True, prefill=256)
                for result in (run, fixed):
                    attention_evidence(result.stderr, options, "hardware", intervals, 0)
                gqa_evidence(fixed.stderr, paired_gqa, generated)
                vnni_evidence(fixed.stderr, vnni_decode, generated)
                if check_format_draft:
                    draft = subprocess.run(
                        cmd, check=True, capture_output=True, text=True,
                        env=dict(environment, MTD_STATIC_KV="1", MTD_HUGE_KV="1", MTD_FORMAT_DRAFT="2"),
                    )
                    counters = sorted(RESULT.findall(draft.stderr))
                    if draft.stdout != fixed.stdout or [r[:3] for r in counters] != [r[:3] for r in records]:
                        raise RuntimeError("Verification changed the greedy output")
                    for chunk, record in zip(json.loads(draft.stdout), counters, strict=True):
                        if len(chunk["token_ids"]) != int(record[2]):
                            raise RuntimeError("Incomplete verification token trace")
                    settings = SimpleNamespace(format_draft="time", separate_draft_kv=False, huge_kv=True)
                    stats = verification(draft.stderr, settings, generated)
                    if not stats["draft_accepted"]:
                        raise RuntimeError("No accepted proposals during the slot check")
                    gqa_evidence(draft.stderr, True, stats["verify_rows"])
                    vnni_evidence(draft.stderr, True, stats["verify_rows"])
            chunks = json.loads(run.stdout)
            if len(chunks) != len(intervals):
                raise RuntimeError("Unexpected number of output chunks")
            a, b = chunks[:2]
            first.append((records[0][2], a["segments"]))
            others.append(b["segments"])
            print("neighbor", neighbor, "tokens", records[0][2], records[1][2])
        if (
            not first[0][1]
            or first[0] != first[1]
            or not all(others)
            or others[0] == others[1]
        ):
            raise RuntimeError(
                "Unexpected change to the fixed slot or no variation in the control slot"
            )
        print("Slot isolation passed for", len(first[0][1]), "local segments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "sample", type=Path, help="meeting.wav generated by prepare_audio.py --sample"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--amx", action="store_true", help="Use INT8 stage kernels and BF16 attention"
    )
    add_decode_args(parser)
    parser.add_argument(
        "--check-format-draft", action="store_true",
        help="Also verify greedy token IDs with shared F16 history and slot reuse",
    )
    parser.add_argument(
        "--check-static-kv", action="store_true",
        help="Compare static and dynamic F16 KV on AMX with a refill in each run",
    )
    args = parser.parse_args()
    if args.vnni_gqa and not args.paired_gqa:
        parser.error("--vnni-gqa requires --paired-gqa")
    if args.check_format_draft and not (args.check_static_kv and args.vnni_decode):
        parser.error("--check-format-draft needs --check-static-kv and --vnni-decode")
    if args.check_static_kv and not (args.amx and args.paired_gqa and not args.vnni_gqa):
        parser.error("--check-static-kv needs --amx --paired-gqa and F16 history")
    check(args.work, args.sample, args.threads, args.amx, args.paired_gqa, args.vnni_decode,
          args.vnni_gqa, args.check_static_kv, args.check_format_draft)


if __name__ == "__main__":
    main()
