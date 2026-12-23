"""A short-clip or segmented meeting CPU baseline with trusted local HF weights."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
import torch
from run import SR, add_chunk_arg, copy_audio, default_max_new, frame_windows, merge
from transformers import AutoModelForCausalLM, AutoProcessor

from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import (
    build_transcription_messages,
    generate_transcription,
)


def meeting(args, model, processor, start, loaded):
    """Same fixed windows, timestamps and offline speaker algorithm as run.py."""
    info = sf.info(args.wav)
    if (info.samplerate, info.channels, info.subtype) != (
        SR,
        1,
        "PCM_16",
    ) or info.format != "WAV":
        raise ValueError("Use mono PCM16 WAV at 16 kHz")
    chunks = []
    with tempfile.TemporaryDirectory(prefix="moss-hf-") as d:
        path = Path(d) / "window.wav"
        for begin, end in frame_windows(info.frames, args.chunk_sec):
            t = time.perf_counter()
            copy_audio(args.wav, path, begin, end)
            out = generate_transcription(
                model,
                processor,
                build_transcription_messages(path),
                max_new_tokens=args.max_new,
                do_sample=False,
            )
            if out["generated_tokens"] >= args.max_new:
                raise RuntimeError(f"Hit generation budget at {begin / SR}s")
            row = {
                "offset": begin / SR,
                "duration": (end - begin) / SR,
                "generated": out["generated_tokens"],
                "prompt_len": out["prompt_len"],
                "elapsed_s": round(time.perf_counter() - t, 5),
            }
            chunks.append(
                {**row, "segments": [asdict(s) for s in parse_transcript(out["text"])]}
            )
            print(json.dumps(row), flush=True)
    asr_end = time.perf_counter()
    from speaker import CamPlus

    mapping = CamPlus(args.cam).link(args.wav, chunks, mode="offline")
    anomalies = []
    segments, warnings = merge(chunks, mapping, anomalies)
    stop = time.perf_counter()
    profile = {
        "audio_s": info.duration,
        "dtype": args.dtype,
        "threads": args.threads,
        "chunk_seconds": args.chunk_sec,
        "chunks": len(chunks),
        "generated_including_eos": sum(ch["generated"] for ch in chunks),
        "segments": len(segments),
        "load_s": round(loaded, 4),
        "asr_including_load_s": round(asr_end - start, 4),
        "link_and_merge_s": round(stop - asr_end, 4),
        "elapsed_s": round(stop - start, 4),
        "dropped_segments": sum(a["action"] == "dropped" for a in anomalies),
        **warnings,
    }
    result = {
        "audio_seconds": info.duration,
        "profile": profile,
        "segments": segments,
        "timestamp_anomalies": anomalies,
        "windows": [{k: v for k, v in c.items() if k != "segments"} for c in chunks],
    }
    args.meeting_out.parent.mkdir(parents=True, exist_ok=True)
    with args.meeting_out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(profile), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Trusted, local, pinned HF checkpoint directory",
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--max-new", type=int, help="Token limit (default: 2880 for 120 s meetings, 2048 for clips)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--meeting-out",
        type=Path,
        help="Run one full meeting in fixed windows and save JSON",
    )
    p.add_argument("--cam", type=Path)
    add_chunk_arg(p)
    args = p.parse_args()
    if args.max_new is None:
        args.max_new = max(2048, default_max_new(args.chunk_sec)) if args.meeting_out else 2048
    if not args.model.is_dir() or min(args.threads, args.max_new, args.repeats) < 1:
        p.error("Use a local model directory and positive counts")
    if bool(args.cam) != bool(args.meeting_out):
        p.error("For meeting mode supply --cam and --meeting-out together")
    if args.meeting_out and args.meeting_out.exists():
        p.error("Use a new --meeting-out file")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    options = {"trust_remote_code": True, "local_files_only": True}
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, **options)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype="auto", attn_implementation="sdpa", **options
        )
        .to(dtype=dtype, device="cpu")
        .eval()
    )
    loaded = time.perf_counter() - start
    if next(model.parameters()).dtype != dtype:
        raise RuntimeError("Unexpected model dtype")
    print(
        json.dumps(
            {
                "cpu_threads": torch.get_num_threads(),
                "dtype": str(dtype),
                "load_s": round(loaded, 4),
                "clip_s": sf.info(str(args.wav)).duration,
                "torch": torch.__version__,
            }
        )
    )
    if args.meeting_out:
        return meeting(args, model, processor, start, loaded)
    history = []
    for i in range(args.repeats):
        clock = time.perf_counter()
        output = generate_transcription(
            model,
            processor,
            build_transcription_messages(str(args.wav)),
            max_new_tokens=args.max_new,
            do_sample=False,
        )
        elapsed = time.perf_counter() - clock
        segments = parse_transcript(output["text"])
        if output["generated_tokens"] >= args.max_new:
            raise RuntimeError(
                "Reached token budget, shorten the clip or increase --max-new"
            )
        history.append(elapsed)
        print(
            json.dumps(
                {
                    "iteration": i,
                    "wall_s": round(elapsed, 4),
                    "input_tokens": output["prompt_len"],
                    "generated": output["generated_tokens"],
                    "segments": len(segments),
                    "last_end_s": segments[-1].end if segments else None,
                    "output_sha256": hashlib.sha256(
                        output["text"].encode()
                    ).hexdigest(),
                }
            ),
            flush=True,
        )
    if len(history) > 1:
        print(
            json.dumps(
                {"median_after_first_s": round(statistics.median(history[1:]), 4)}
            )
        )


if __name__ == "__main__":
    main()
