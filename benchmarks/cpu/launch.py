"""Launch the optional self-contained 8-vCPU Linux bundle or container."""

import argparse
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
AVX2 = {"sse4_2", "avx", "avx2", "fma", "f16c"}
AVX512 = AVX2 | {
    "avx512f",
    "avx512cd",
    "avx512dq",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
}
AMX = AVX512 | {"amx_int8", "amx_bf16", "amx_tile"}
FEATURES = {"avx2": AVX2, "avx512": AVX512, "amx": AMX}


def choose_isa(flags, select="auto", amx=False):
    if select == "auto":
        select = "amx" if amx else ("avx512" if AVX512 <= flags else "avx2")
    if select not in FEATURES or (amx and select != "amx"):
        raise ValueError(
            "Use MOSS_ISA=auto, avx2, avx512 or amx. --amx needs the amx binary."
        )
    missing = FEATURES[select] - flags
    if missing:
        raise ValueError(
            f"CPU flags missing for {select}: {', '.join(sorted(missing))}"
        )
    return select


def options(args, key):
    return any(v == key or v.startswith(key + "=") for v in args)


def requires_amx(action, args):
    return action in ("check-amx", "compare") or any(
        options(args, key)
        for key in (
            "--amx", "--amx-encoder", "--amx-prefill", "--amx-attn", "--amx-prefill-attn"
        )
    )


def kernel_args(args):
    parser = argparse.ArgumentParser(prog="kernel", allow_abbrev=False)
    parser.add_argument("threads", type=int, nargs="?", default=1)
    parser.add_argument("repeats", type=int, nargs="?", default=5)
    parser.add_argument("--encoder", action="store_true")
    parser.add_argument("--vocab", action="store_true")
    attention = parser.add_mutually_exclusive_group()
    attention.add_argument("--head-attn", action="store_true")
    attention.add_argument("--amx-attn", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--amx", action="store_true")
    modes.add_argument("--int8-encoder", action="store_true")
    for stage in ("encoder", "prefill"):
        modes.add_argument("--amx-" + stage, choices=("int8", "int8g", "bf16"))
    opt = parser.parse_args(args)
    if not 1 <= opt.threads <= 512 or opt.repeats <= 0:
        parser.error("Use 1..512 threads and at least one repeat")
    encoder = opt.encoder or opt.amx_encoder or opt.amx_attn
    if (opt.head_attn or opt.int8_encoder or opt.amx_attn) and (not encoder or opt.amx):
        parser.error(
            "Use --encoder with --head-attn or --int8-encoder and without --amx"
        )
    if opt.amx_prefill and encoder:
        parser.error("Measure either encoder or prefill")
    params = [str(opt.threads), str(opt.repeats)]
    if opt.vocab:
        if encoder or opt.amx_prefill:
            parser.error("--vocab is separate from encoder and prefill")
        params.append("vocab")
    if encoder:
        params.append("encoder")
    if opt.int8_encoder:
        params.append("w7a8")
    if opt.head_attn:
        params.append("head")
    if opt.amx_attn:
        params.append("tile-attn")
    if opt.amx:
        params.append("amx")
    if opt.amx_encoder or opt.amx_prefill:
        params.append(opt.amx_encoder or opt.amx_prefill)
    return params


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        from run import DEFAULT_CHUNK_SECONDS

        print(f"""Offline MOSS inference. Input must be 16 kHz mono PCM16 WAV.
  run input.wav --out /work/transcript.json [--hotwords-file /work/terms.txt]
  sweep input.wav --out /work/bench [--pin --smt] [--config 2x4x4] [--repeats 3]
  kernel [threads] [repeats] [--encoder] [--amx | --int8-encoder] [--head-attn]
  kernel [threads] [repeats] --amx-encoder int8 [--head-attn | --amx-attn]
  kernel [threads] [repeats] --vocab
  kernel [threads] [repeats] --amx-prefill bf16
  check-int8
  check-amx [--full]
  check-gqa [--full | --check-vnni-gqa | --bench THREADS REPEATS]
  check-vnni
  check-gelu
  check-mel
  compare input.wav /work/test [--mode baseline --mode int8-bf16]
  compare input.wav /work/hour --preset xeon-8-meeting --no-reference
  compare input.wav /work/verified --preset xeon-8-draft --no-reference --repeats 3
  compare input.wav /work/fast --preset xeon-8-fast --link recurrent [--repeats 3]
  compare input.wav /work/control --preset xeon-8-f16
  score transcript.json reference.TextGrid
  speaker-errors transcript.json reference.TextGrid
  meeting-report transcript.json reference.TextGrid
  choose-meeting reference.TextGrid sweep-directory [sweep-directory ...] [--require-identical]

Defaults: 2 workers x 4 threads x 4 slots, {DEFAULT_CHUNK_SECONDS}s windows, Q8/Q4 + CPU_REPACK,
F16 KV and recurrent CAM++ linking (8 workers x 1 thread). Use --plain to disable packing or --amx to try AMX.
Use --amx-encoder int8 --amx-prefill bf16 to target only the two large matrix stages.
Use --int8-encoder to test W7A8 projections with the supplied mixed model.
Use --head-attn to test attention with one packed buffer per active head.
Use --paired-gqa to share F16 K/V reads between decoder query pairs.
Add --vnni-gqa to pack the F16 prompt for INT8 decode attention.
Use --vnni-decode to accelerate Q4_0 decode on AVX-512 VNNI CPUs.
Use --simd-gelu for AVX-512 Whisper bias and activation.
Use --simd-mel for AVX-512 audio features. --no-huge-kv skips the draft preset's huge-page hint.
On a four-core SMT2 guest, --preset xeon-8-draft spreads workers across cores. Use --no-spread-smt to compare.
Add --trace-tokens to every sweep for exact checks with choose-meeting --require-identical.
Use --format-draft time with --paired-gqa --vnni-decode --static-kv to verify format tokens in parallel.
Use --amx-prefill-attn for causal prompt attention with F16 K/V.
Use --schedule activity to assign busier windows first without skipping audio.
Use --schedule balanced to account for short final windows with two workers (default for xeon-8-draft).
The default --link recurrent checks isolated clusters against recurring voices. Use --link offline to skip that step.
MOSS_ISA=auto|avx2|avx512|amx chooses the executable. No external requests.""")
        return
    action, *args = argv
    if action not in (
        "run",
        "sweep",
        "compare",
        "kernel",
        "score",
        "speaker-errors",
        "check-int8",
        "check-amx",
        "check-gqa",
        "check-vnni",
        "check-gelu",
        "check-mel",
        "meeting-report",
        "choose-meeting",
    ):
        raise SystemExit("Unknown command. Use --help.")
    if action == "speaker-errors":
        return execute_script("speaker_errors", args)
    if action == "meeting-report":
        return execute_script("meeting_report", args)
    if action == "choose-meeting":
        return execute_script("choose_meeting", args)
    if action == "score":
        return execute_script(action, args)
    if sys.platform != "linux" or platform.machine() not in ("amd64", "x86_64"):
        raise SystemExit("The packaged binaries require Linux amd64.")
    flags = [
        set(line.split(":", 1)[1].split())
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("flags") and ":" in line
    ]
    amx = "--amx" in args
    if options(args, "--simulate-amx"):
        raise SystemExit("The Linux bundle only contains native CPU kernels")
    need_amx = requires_amx(action, args)
    integer = "--int8-encoder" in args
    if integer and amx:
        raise SystemExit("Use --amx or --int8-encoder separately")
    plain = "--plain" in args
    if plain and (amx or "--repack" in args):
        raise SystemExit("--plain cannot be combined with --amx or --repack")
    if plain:
        args.remove("--plain")
    selected = os.getenv("MOSS_ISA", "auto")
    if os.getenv("MOSS_TRANSLATED_TEST") == "1":
        if need_amx or selected not in {"auto", "avx2"}:
            raise SystemExit("Translation tests use AVX2 only")
        print(
            "Emulated AVX2 compatibility test only. Do not report as native throughput.",
            file=sys.stderr,
        )
        isa = "avx2"
    else:
        try:
            isa = choose_isa(
                set.intersection(*flags) if flags else set(), selected, need_amx
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if (action == "check-vnni" or options(args, "--vnni-decode")) and isa == "avx2":
        raise SystemExit("VNNI decode requires the AVX-512 or AMX binary")
    if (options(args, "--vnni-gqa") or "--check-vnni-gqa" in args) and isa == "avx2":
        raise SystemExit("VNNI GQA requires the AVX-512 or AMX binary")
    if (action == "check-gelu" or options(args, "--simd-gelu")) and isa == "avx2":
        raise SystemExit("SIMD GELU requires the AVX-512 or AMX binary")
    if (action == "check-mel" or options(args, "--simd-mel")) and isa == "avx2":
        raise SystemExit("SIMD Mel requires the AVX-512 or AMX binary")
    print(f"Linux amd64 executable: {isa}", file=sys.stderr)
    base = HERE / "bin" / isa
    if action == "check-mel":
        if args or plain:
            raise SystemExit("check-mel does not accept arguments")
        program = str(base / "moss-transcribe")
        os.execv(program, [program, "--check-mel", str(MODELS / "mixed.gguf")])
    if action in ("check-vnni", "check-gelu"):
        if args or plain:
            raise SystemExit(f"{action} does not accept arguments")
        program = str(base / "moss-kernel-bench")
        os.execv(program, [program, "--" + action])
    if action == "compare":
        if plain:
            raise SystemExit("Use --mode baseline as the control for AMX comparison")
        from benchmark import main as compare

        sys.argv = [sys.argv[0], *args]
        return compare(bundle=HERE)
    if action == "check-gqa":
        if plain:
            raise SystemExit("Expected check-gqa [--full | --bench THREADS REPEATS]")
        program = str(base / "moss-check-gqa")
        os.execv(program, [program, *args])
    if action == "check-amx":
        if args not in ([], ["--full"]) or plain:
            raise SystemExit("Expected check-amx [--full]")
        program = str(base / "moss-check-amx")
        os.execv(program, [program, *args])
    if action == "check-int8":
        if args or plain:
            raise SystemExit("check-int8 does not accept arguments")
        program = str(base / "moss-check-int8")
        os.execv(program, [program])
    if action == "kernel":
        params = kernel_args(args)
        program = str(base / "moss-kernel-bench")
        os.execv(program, [program, *params])
    if not options(args, "--cli"):
        args += ["--cli", str(base / "moss-transcribe")]
    if not options(args, "--model"):
        args += ["--model", str(MODELS / "mixed.gguf")]
    if not options(args, "--cam"):
        args += ["--cam", str(MODELS / "campplus.onnx")]
    if not options(args, "--cam-threads"):
        args += ["--cam-threads", "1"]
        if not options(args, "--cam-workers"):
            args += ["--cam-workers", "8"]
    if not plain and not amx and "--repack" not in args:
        args += ["--repack"]
    if action == "sweep":
        if not options(args, "--config"):
            for config in ("1x4x4", "1x8x4", "2x4x4", "1x8x8"):
                args += ["--config", config]
    else:
        for key, value in (("--threads", "4"), ("--workers", "2"), ("--slots", "4")):
            if not options(args, key):
                args += [key, value]
    return execute_script(action, args)


def execute_script(action, args):
    os.execv(sys.executable, [sys.executable, str(HERE / (action + ".py")), *args])


if __name__ == "__main__":
    main(sys.argv[1:])
