"""Tiny tests for splitting, runtime guardrails, speaker mapping and metrics."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import is_hour_trial
from budget import scale, sensitivity
from host import choose_cores, core_groups, counter_delta, measured, steal_ticks
from launch import AMX, AVX2, AVX512, choose_isa, kernel_args, requires_amx
from review import audit, machine, review
from run import (
    SR,
    copy_audio,
    copy_windows,
    frame_windows,
    merge,
    parse_run,
    plan,
    repack_counts,
    tile_evidence,
    verification,
    vnni_evidence,
    worker_input,
)
from speaker import WIN, CamPlus, clean_audio, cluster, fbank, windows
from sweep import stage_times


class CpuTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("soundfile"), "requires soundfile")
    def test_screening_meetings(self):
        import prepare_audio

        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            for index, args in [(0, []), (2, ["m2"]), (3, ["m3"])]:
                out = raw / f"sample-{index}"
                name = prepare_audio.FILES[index][0]
                grid = raw / f"{name}.TextGrid"
                grid.write_text(name)
                command = [
                    "prepare_audio.py",
                    "--sample",
                    *args,
                    "--raw",
                    str(raw),
                    "--out",
                    str(out),
                ]
                with (
                    patch.object(sys, "argv", command),
                    patch("prepare_audio.get"),
                    patch("prepare_audio.digest", return_value="digest"),
                    patch("prepare_audio.channel_zero") as convert,
                ):
                    prepare_audio.main()
                    convert.assert_called_once_with(
                        raw / f"{name}.flac", out / "meeting.wav", 8, 600
                    )
                    self.assertEqual((out / "meeting.TextGrid").read_text(), name)
                    with self.assertRaises(FileExistsError):
                        prepare_audio.main()

    def test_amx_probe(self):
        from probe_amx import preflight, xstate

        def guest(op, argument):
            if op == 0x1023:
                self.assertEqual(argument, 18)
            else:
                self.assertIn(op, (0x1021, 0x1022))
                argument.value = 3 << 17

        self.assertTrue(xstate(guest))
        self.assertFalse(xstate(lambda op, arg: None))

        def denied(op, argument):
            if op == 0x1022:
                argument.value = 1 << 17
            else:
                guest(op, argument)

        self.assertFalse(xstate(denied))

        host = {
            "platform": "Linux-test",
            "architecture": "x86_64",
            "logical_cpus": 8,
            "allowed_cpus": list(range(8)),
            "translated_test": False,
            "isa": sorted(AMX),
        }
        flags = "flags : " + " ".join(sorted(AMX))
        with patch("probe_amx.xstate", return_value=True) as call:
            result = preflight(host, flags)
            self.assertTrue(result["candidate"])
            self.assertTrue(result["eight_vcpu_visible"])
            call.assert_called_once()
            call.reset_mock()
            missing = preflight(host, flags + "\nflags : avx2 fma")
            self.assertIn("amx_tile", missing["missing_flags"])
            self.assertFalse(missing["candidate"])
            self.assertFalse(
                preflight(dict(host, translated_test=True), flags)["candidate"]
            )
            self.assertFalse(
                preflight(dict(host, architecture="arm64"), flags)["candidate"]
            )
            call.assert_not_called()
        with patch("probe_amx.xstate", side_effect=PermissionError(1, "denied")):
            result = preflight(host, flags)
            self.assertFalse(result["candidate"])
            self.assertEqual(result["xstate_errno"], 1)

    def test_decode_replay(self):
        from decode_replay import replay, scenarios

        # Slots start with 3 and 1 tokens. Refill the second with a zero
        # token window, then a 2-token window. Both finish at step three.
        self.assertEqual(replay([3, 1, 0, 2], 2), (3, 6, 6 * 1664))
        self.assertEqual(replay([3, 1, 0, 2], 2, chunk_seconds=60), (3, 6, 6 * 896))
        self.assertEqual(replay([0, 0], 1), (0, 0, 0))
        self.assertEqual(replay([38], 1, chunk_seconds=60), (38, 38, 37 * 896 + 960))
        self.assertEqual(replay([27], 1), (27, 27, 26 * 1664 + 1728))
        rows = list(scenarios([3, 1, 0, 2], group_chunks=2))
        self.assertEqual(len(rows), 16)
        by_config = {(r["workers"], r["slots"], r["schedule"]): r for r in rows}
        self.assertEqual(by_config[1, 2, "contiguous"]["total_steps"], 5)
        self.assertEqual(by_config[2, 2, "contiguous"]["max_worker_steps"], 3)
        self.assertEqual(by_config[2, 1, "interleave"]["max_worker_steps"], 3)
        self.assertTrue(all(r["tokens"] == 6 for r in rows))

    def test_replay_requires_a_complete_trace(self):
        from decode_replay import verified_lengths

        sample = {
            "profile": {
                "chunks": 2,
                "complete_eos": 2,
                "chunk_seconds": 60,
                "audio_s": 120.0,
                "generated": 5,
            },
            "runs": [
                {
                    "input_offsets_s": [0.0, 60.0],
                    "slots": 2,
                    "mean_active_slots": 1.6667,
                }
            ],
            "windows": [
                {"offset": 0, "duration": 60, "generated": 2},
                {"offset": 60, "duration": 60, "generated": 3},
            ],
        }
        self.assertEqual(verified_lengths(sample), [2, 3])
        for mode in ("tags", "time"):
            with self.assertRaisesRegex(ValueError, "draft acceptance"):
                verified_lengths({**sample, "profile": dict(sample["profile"], format_draft=mode)})
        longer = {
            "profile": dict(sample["profile"], chunk_seconds=120, audio_s=240),
            "windows": [
                {"offset": 0, "duration": 120, "generated": 2},
                {"offset": 120, "duration": 120, "generated": 3},
            ],
            "runs": [dict(sample["runs"][0], input_offsets_s=[0, 120],
                          amx_prefill_prompt_lengths=[1638, 1638])],
        }
        self.assertEqual(verified_lengths(longer), [2, 3])
        longer["runs"][0]["amx_prefill_prompt_lengths"] = [859, 859]
        with self.assertRaisesRegex(ValueError, "prompt lengths"):
            verified_lengths(longer)
        for change in (
            {"mean_active_slots": 1.4},
            {"input_offsets_s": [0, 0]},
            {"input_offsets_s": [0]},
            {"slots": 0},
        ):
            invalid = {**sample, "runs": [{**sample["runs"][0], **change}]}
            with self.assertRaises(ValueError):
                verified_lengths(invalid)
        sample["profile"]["complete_eos"] -= 1
        with self.assertRaises(ValueError):
            verified_lengths(sample)

    def test_image_ids_survive_platform_export(self):
        from image_ids import image_ids

        def put(tar, obj, name=None):
            data = json.dumps(obj).encode()
            sha = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(name or f"blobs/sha256/{sha}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            return "sha256:" + sha

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "image.tar"
            for platform in ("amd64", "arm64"):
                with tarfile.open(path, "w") as tar:
                    config = put(tar, {"os": "linux", "architecture": platform})
                    manifest = put(tar, {"config": {"digest": config}})
                    index = put(tar, {"manifests": [{"digest": manifest}]})
                    put(tar, {"manifests": [{"digest": index}]}, "index.json")
                    put(
                        tar, [{"Config": "blobs/sha256/" + config[7:]}], "manifest.json"
                    )
                if platform == "amd64":
                    self.assertEqual(set(image_ids(path)), {config, manifest, index})
                else:
                    with self.assertRaises(ValueError):
                        image_ids(path)

    def test_image_load_requires_matching_id(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            verify = folder / "verify.sh"
            verify.write_bytes(Path(__file__).with_name("verify-8vcpu.sh").read_bytes())
            docker = folder / "docker"
            docker.write_text("""#!/usr/bin/env bash
case "$1" in
    image) [[ -f loaded && "$3" == "$RESTORED" ]] ;;
    load) touch loaded ;;
    run) echo "$@" ;;
    *) exit 99 ;;
esac
""")
            docker.chmod(0o700)
            config, manifest, index = ("sha256:" + s * 64 for s in "abc")
            ids = folder / "moss-cpu-8vcpu.id"
            ids.write_text(f"{manifest}\n{config}\n")

            def check(restored, *options):
                return subprocess.run(
                    ["bash", str(verify), *(options or ["--check-amx"])],
                    cwd=folder,
                    check=False,
                    env={
                        **os.environ,
                        "PATH": f"{temp}:" + os.environ["PATH"],
                        "RESTORED": restored,
                    },
                    capture_output=True,
                    text=True,
                )

            for expected in [config, manifest]:
                result = check(expected)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout)
                (folder / "loaded").unlink()
            self.assertNotEqual(check(index).returncode, 0)
            (folder / "test.wav").touch()
            (folder / "test.TextGrid").touch()
            result = check(config, "--no-reference", "--compare", "test.wav", "out", "--link", "recurrent")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("TextGrid", result.stdout)
            self.assertIn("--link recurrent", result.stdout)
            (folder / "word list.txt").write_text("语音识别", encoding="utf-8")
            paths = (["--hotwords-file", "word list.txt"], ["--hotwords-file=word list.txt"])
            for index, argv in enumerate(paths):
                result = check(config, "test.wav", f"hinted-{index}", *argv)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("word list.txt:/hotwords.txt:ro", result.stdout)
                self.assertIn("--hotwords-file /hotwords.txt", result.stdout)
                self.assertNotIn("语音识别", result.stdout)
            missing = check(config, "test.wav", "missing", "--hotwords-file", "absent")
            self.assertNotEqual(missing.returncode, 0)
            duplicate = check(config, "test.wav", "duplicate", *paths[0], *paths[1])
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertEqual(check(config, "test.wav", "plain").returncode, 0)
            result = check(config, "--choose-meeting", "test.TextGrid", "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("choose-meeting /reference.TextGrid /sweep-0", result.stdout)
            self.assertIn(":/sweep-0:ro", result.stdout)
            self.assertNotIn(".wav", result.stdout)
            result = check(config, "--choose-meeting", "test.TextGrid", "out", "--require-identical")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("/sweep-0 --require-identical", result.stdout)
            result = check(config, "--check-mel")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.rstrip().endswith(" check-mel"))
            ids.write_text("moss-cpu:8vcpu\n")
            self.assertNotEqual(check(config).returncode, 0)

    def test_cam_defaults_to_recurrent_linking_without_a_speaker_count(self):
        import run

        with tempfile.TemporaryDirectory() as tmp:
            base = ["run.py", "input.wav", "--cli", "cli", "--model", "model", "--out"]
            for i, (flags, expected) in enumerate([
                ([], None),
                (["--cam", "cam.onnx"], "recurrent"),
                (["--cam", "cam.onnx", "--link", "offline"], "offline"),
                (["--cam", "cam.onnx", "--link", "online"], "online"),
            ]):
                argv = [*base, str(Path(tmp) / f"result-{i}.json"), *flags]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(sys, "stdout", io.StringIO()),
                    patch.object(run, "transcribe", return_value={"profile": {}}) as transcribe,
                ):
                    run.main()
                self.assertEqual(transcribe.call_args.args[0].link, expected)
            with (
                patch.object(sys, "argv", [*base, "out.json", "--link", "recurrent"]),
                patch.object(sys, "stderr", io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                run.main()
            self.assertIn("requires --cam", errors.getvalue())

    def test_window_default_budget_and_partial_tail(self):
        import run

        with tempfile.TemporaryDirectory() as tmp:
            for i, (flags, seconds, limit) in enumerate([
                ([], 120, 2880),
                (["--chunk-sec", "60"], 60, 1440),
                (["--chunk-sec", "90", "--max-new", "1800"], 90, 1800),
                (["--chunk-sec", "240"], 240, 5120),
            ]):
                argv = [
                    "run.py", "input.wav", "--cli", "cli", "--model", "model",
                    "--out", str(Path(tmp) / f"result-{i}.json"), *flags,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(sys, "stdout", io.StringIO()),
                    patch.object(run, "transcribe", return_value={"profile": {}}) as transcribe,
                ):
                    run.main()
                opts = transcribe.call_args.args[0]
                self.assertEqual((opts.chunk_sec, opts.max_new), (seconds, limit))
                if not flags:
                    self.assertEqual(
                        frame_windows(125 * SR, opts.chunk_sec),
                        [(0, 120 * SR), (120 * SR, 125 * SR)],
                    )
                    self.assertEqual(len(frame_windows(3600 * SR, opts.chunk_sec)), 30)

    def test_hotword_file_and_input_limits(self):
        from run import read_hotwords

        with tempfile.TemporaryDirectory() as folder:
            terms = Path(folder) / "terms.txt"
            terms.write_bytes("\ufeff 语音识别\r\n\n MOSS AMX \n".encode())
            self.assertEqual(read_hotwords(terms), "语音识别，MOSS AMX")
            terms.write_text("语音识别, 测试", encoding="utf-8")
            self.assertEqual(read_hotwords(terms), "语音识别, 测试")
            for bad in (
                b"", b" \r\n", b"a\tb", b"a\0b", b"\xff", b"<|im_end|>", b"test|>",
                b"x" * (25 * 1024 + 1), b"x\n" * 9000,
            ):
                terms.write_bytes(bad)
                with self.assertRaises(ValueError):
                    read_hotwords(terms)

    def test_hotwords_private_and_reused_by_each_group(self):
        import run

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root / "input.wav"
            with wave.open(str(wav), "wb") as writer:
                writer.setparams((1, 2, SR, 0, "NONE", ""))
                writer.writeframes(bytes(2 * (60 * SR + 100)))
            path = root / "words.txt"
            path.write_text("语音识别\nMOSS AMX", encoding="utf-8")
            for hinted in (True, False):
                out = root / f"{hinted}.json"
                argv = [
                    "run.py", str(wav), "--cli", "cli", "--model", "model",
                    "--out", str(out), "--chunk-sec", "30", "--workers", "2", "--group-chunks", "1",
                ]
                if hinted:
                    argv.extend(["--hotwords-file", str(path)])
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(sys, "stdout", io.StringIO()),
                    patch.object(run, "read_hotwords", wraps=run.read_hotwords) as read,
                    patch(
                        "run.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")
                    ) as call,
                    patch.object(run, "parse_run", side_effect=lambda *_: ([], {"decode_s": 0})),
                ):
                    run.main()
                self.assertEqual(read.call_count, int(hinted))
                self.assertEqual(call.call_count, 3)
                for invocation in call.call_args_list:
                    command = invocation.args[0]
                    self.assertEqual("--hotwords-stdin" in command, hinted)
                    self.assertEqual(invocation.kwargs["input"], "语音识别，MOSS AMX" if hinted else None)
                    self.assertNotIn("语音识别", str(command))
                self.assertNotIn("语音识别", out.read_text())
                self.assertEqual(json.loads(out.read_text())["profile"]["hotwords"], hinted)

    def test_sweep_forwards_default_and_explicit_window(self):
        import sweep

        cases = (
            ([], "120", None),
            (["--chunk-sec", "60", "--hotwords-file", "terms.txt"], "60", None),
            (["--cam", "cam.onnx"], "120", "recurrent"),
            (["--cam", "cam.onnx", "--link", "offline"], "120", "offline"),
        )
        for flags, seconds, mode in cases:
            argv = [
                "sweep.py", "input.wav", "--cli", "cli", "--model", "model",
                "--out", "output", "--config", "2x4x4", "--dry-run", *flags,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdout", io.StringIO()) as out,
                patch.object(sweep, "describe", return_value={}),
            ):
                sweep.main()
            cmd = json.loads(out.getvalue())["commands"]["2x4x4"]
            self.assertEqual(cmd[cmd.index("--chunk-sec") + 1], seconds)
            self.assertEqual("--link" in cmd, mode is not None)
            if mode:
                self.assertEqual(cmd[cmd.index("--link") + 1], mode)
            self.assertEqual("--hotwords-file" in cmd, "--hotwords-file" in flags)
            if "--hotwords-file" in flags:
                self.assertEqual(cmd[cmd.index("--hotwords-file") + 1], "terms.txt")

    def test_xeon_presets_match_explicit_commands(self):
        import benchmark

        def parse(*args):
            argv = ["benchmark.py", "input.wav", "output", *args]
            with patch.object(sys, "argv", argv), patch.object(benchmark, "run") as run:
                benchmark.main(bundle=Path("."))
                options = vars(run.call_args.args[0])
                options.pop("preset")
                return options

        common = (
            "--chunk-sec 120 --amx-attn --amx-prefill-attn "
            "--paired-gqa --vnni-decode --simd-gelu"
        )
        for name, flags in (
            (
                "xeon-8-meeting",
                (
                    "--mode int8-int8 --config 2x4x16 --link recurrent "
                    "--static-kv --group-chunks 120 --prefill 1024"
                ),
            ),
            (
                "xeon-8-draft",
                (
                    "--mode int8-int8 --config 2x4x16 --link recurrent "
                    "--static-kv --group-chunks 120 --prefill 1024 --simd-mel "
                    "--format-draft time --huge-kv --spread-smt --target-min 3.5"
                ),
            ),
            ("xeon-8-fast", "--mode int8-bf16 --config 2x4x16 --vnni-gqa --prefill 1024"),
            ("xeon-8-f16", "--mode int8-int8 --config 2x4x8 --prefill 512"),
        ):
            schedule = "balanced" if name == "xeon-8-draft" else "activity"
            self.assertEqual(
                parse("--preset", name, "--repeats", "3"),
                parse(*(common + " " + flags + f" --schedule {schedule} --repeats 3").split()),
            )
        brief = parse("--preset", "xeon-8-fast", "--chunk-sec", "60", "--prefill", "512")
        self.assertEqual((brief["chunk_sec"], brief["prefill"]), (60, 512))
        optimized = parse("--preset", "xeon-8-draft")
        self.assertTrue(optimized["huge_kv"])
        self.assertTrue(optimized["spread_smt"])
        self.assertFalse(parse("--preset", "xeon-8-draft", "--no-pin")["spread_smt"])
        self.assertEqual(
            parse("--preset", "xeon-8-draft", "--schedule", "activity"),
            dict(optimized, schedule="activity"),
        )
        self.assertEqual(
            parse("--preset", "xeon-8-draft", "--no-spread-smt"),
            dict(optimized, spread_smt=False),
        )
        self.assertEqual(
            parse("--preset", "xeon-8-draft", "--no-huge-kv"),
            dict(optimized, huge_kv=False),
        )
        for bad in ("--spread-smt --no-pin", "--separate-draft-kv", "--huge-kv", "--format-draft time",
                    "--format-draft tags --vnni-gqa --vnni-decode --paired-gqa --static-kv"):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                parse(*bad.split())
        override = parse("--preset", "xeon-8-meeting", "--link", "offline", "--group-chunks", "15")
        self.assertEqual((override["link"], override["group_chunks"]), ("offline", 15))
        normal = parse()
        self.assertEqual((normal["link"], normal["group_chunks"]), ("recurrent", 30))
        self.assertEqual(
            (normal["chunk_sec"], normal["prefill"], normal["schedule"], normal["vnni_gqa"]),
            (120, 512, "contiguous", False),
        )
        for bad in (
            "--config 1x8x4",
            "--mode baseline",
            "--head-attn",
            "--kv q8",
            "--vnni-gqa",
        ):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                parse("--preset", "xeon-8-f16", *bad.split())

    def test_unscored_benchmark_ignores_adjacent_reference(self):
        import benchmark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "mode").write_text("cpu")
            wav = root / "input.wav"
            wav.touch()
            grid = wav.with_suffix(".TextGrid")
            grid.touch()
            cases = ([], ["--no-reference", "--hotwords-file", "terms.txt"], ["--textgrid", str(grid)])
            for index, flags in enumerate(cases):
                argv = ["benchmark.py", str(root), str(wav), str(root / str(index)), *flags]
                with (
                    patch.object(sys, "argv", argv),
                    patch("benchmark.subprocess.run") as launch,
                    patch("benchmark.review", return_value=[]),
                ):
                    benchmark.main()
                command = launch.call_args.args[0]
                expected = "--no-reference" not in flags
                self.assertEqual("--textgrid" in command, expected)
                self.assertEqual(str(grid) in command, expected)
                self.assertEqual("--hotwords-file" in command, "--hotwords-file" in flags)
                if "--hotwords-file" in flags:
                    self.assertEqual(command[command.index("--hotwords-file") + 1], "terms.txt")
            with (
                patch.object(sys, "argv", argv + ["--no-reference"]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                benchmark.main()

    def test_deferred_prefill_projections(self):
        args = SimpleNamespace(
            amx=False, repack=True, vnni_decode=True, amx_prefill="int8", format_draft="time"
        )
        start = "CPU_REPACK matrices=1\n"
        late = "REPACK_FALLBACK matrices=112\n"
        self.assertEqual(repack_counts(start, args), (1, 0))
        self.assertEqual(repack_counts(start + late, args), (113, 112))
        for bad in (late, start + late * 2, start + late.replace("112", "113")):
            with self.assertRaisesRegex(RuntimeError, "deferred"):
                repack_counts(bad, args)
        args.format_draft = None
        with self.assertRaisesRegex(RuntimeError, "deferred"):
            repack_counts(start + late, args)

    def test_simd_mel_needs_evidence_and_avx512(self):
        import benchmark
        import launch

        for argv in (["run", "sample.wav", "--simd-mel"], ["check-mel"]):
            with (
                patch("launch.sys.platform", "linux"),
                patch("launch.platform.machine", return_value="x86_64"),
                patch("launch.choose_isa", return_value="avx2"),
                patch.object(Path, "read_text", return_value="flags : avx2"),
                self.assertRaisesRegex(SystemExit, "SIMD Mel"),
            ):
                launch.main(argv)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mode").write_text("cpu")
            wav = root / "input.wav"
            wav.touch()
            argv = ["benchmark.py", str(root), str(wav), str(root / "out"), "--simd-mel"]
            with (
                patch.object(sys, "argv", argv),
                patch("benchmark.subprocess.run") as invoke,
                self.assertRaisesRegex(RuntimeError, "Mel execution evidence"),
            ):
                invoke.return_value = SimpleNamespace(
                    stdout="MEL_OK cases=2 values=480000 exact=1\n",
                    stderr="",
                    returncode=0,
                )
                benchmark.main()
            invoke.assert_called_once()

    def test_amx_frontend(self):
        from benchmark import flags

        self.assertTrue(requires_amx("compare", []))
        self.assertTrue(requires_amx("run", ["--amx-attn"]))
        self.assertTrue(requires_amx("run", ["--amx-prefill-attn"]))
        self.assertFalse(requires_amx("run", ["--simd-gelu"]))
        self.assertEqual(flags("baseline", True), [])
        self.assertEqual(flags("attn-only", False), ["--amx-attn"])
        self.assertEqual(flags("attn-only", True), ["--amx-attn", "--simulate-amx"])
        self.assertEqual(
            flags("off-bf16", True), ["--amx-prefill", "bf16", "--simulate-amx"]
        )
        self.assertEqual(flags("int8g-off", False), ["--amx-encoder", "int8g"])
        self.assertEqual(
            kernel_args(["4", "2", "--amx-encoder=int8", "--amx-attn"]),
            ["4", "2", "encoder", "tile-attn", "int8"],
        )
        self.assertEqual(
            kernel_args(["2", "--amx-prefill", "int8g"]), ["2", "5", "int8g"]
        )
        self.assertEqual(kernel_args(["--vocab"]), ["1", "5", "vocab"])

    def test_verified_decode_counts(self):
        args = SimpleNamespace(format_draft="time", separate_draft_kv=False)
        # Four groups, three proposals, one rejection. Seven rows are
        # evaluated to produce six non-EOS tokens.
        line = "VERIFY groups=4 rows=7 proposed=3 accepted=2 shared=1"
        result = verification(line, args, 6)
        self.assertEqual((result["verify_rows"], result["draft_accepted"]), (7, 2))
        for bad in (
            "", line + "\n" + line, line.replace("rows=7", "rows=6"),
            line.replace("shared=1", "shared=0"), line.replace("accepted=2", "accepted=3"),
            line.replace("proposed=3", "proposed=0"),
        ):
            with self.assertRaises(RuntimeError):
                verification(bad, args, 6)
        args.format_draft = None
        with self.assertRaises(RuntimeError):
            verification(line, args, 6)
        self.assertFalse(verification("", args, 6))

    def test_verification_kv_expansion(self):
        args = SimpleNamespace(format_draft="time", separate_draft_kv=False, huge_kv=True)
        line = "VERIFY groups=4 rows=7 proposed=3 accepted=2 shared=1\n"
        stride = "KV_STRIDE initial=3584 reserved=4864\n"
        growth = "KV_EXPAND from=3584 to=4864\n"
        self.assertFalse(verification(line + stride, args, 6)["kv_expanded"])
        stats = verification(line + stride + growth, args, 6)
        self.assertTrue(stats["kv_expanded"])
        self.assertEqual((stats["kv_initial_stride"], stats["kv_reserved_stride"]), (3584, 4864))
        for bad in ("", stride + growth * 2, stride + growth.replace("3584", "2560"),
                    stride.replace("3584", "5120"), stride.replace("3584", "3585")):
            with self.assertRaisesRegex(RuntimeError, "KV stride"):
                verification(line + bad, args, 6)

    def test_decode_batches_and_evidence(self):
        from argparse import ArgumentTypeError

        from decode_replay import replay
        from sweep import parse_config

        self.assertEqual(parse_config("1x8x16"), (1, 8, 16))
        self.assertEqual(replay([2] * 16, 16), (2, 32, 32 * 1664))
        for slots in ("00", "0", "01", "17", "100"):
            with self.assertRaises(ArgumentTypeError):
                parse_config(f"1x8x{slots}")
        with self.assertRaises(ValueError):
            replay([1] * 20, 17)
        summary = "PROFILE_BATCH_SUMMARY decode_steps=3 avg_active=1.6667 decode_time=34.5ms\n"
        evidence = "VNNI_DECODE matrices=113 calls=339 rows=565 bytes=32\n"
        self.assertEqual(vnni_evidence(summary + evidence, True, 5), 565)
        self.assertEqual(vnni_evidence(summary, False, 5), 0)
        with self.assertRaises(RuntimeError):
            vnni_evidence(summary + evidence, False, 5)
        for e in (
            "",
            evidence * 2,
            evidence.replace("113", "112"),
            evidence.replace("339", "338"),
            evidence.replace("565", "564"),
            evidence.replace("32", "0"),
        ):
            with self.assertRaisesRegex(RuntimeError, "VNNI"):
                vnni_evidence(summary + e, True, 5)

    def test_attention_isolation(self):
        from benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mode").write_text("simulate")
            wav = root / "meeting.wav"
            wav.touch()
            argv = [
                "benchmark.py",
                str(root),
                str(wav),
                str(root / "out"),
                "--mode",
                "baseline",
                "--mode",
                "attn-only",
                "--mode",
                "int8-bf16",
                "--amx-attn",
                "--bwin",
                "2",
                "--static-kv",
                "--paired-gqa",
                "--vnni-gqa",
                "--vnni-decode",
                "--simd-gelu",
                "--simd-mel",
                "--amx-prefill-attn",
                "--link",
                "recurrent",
                "--group-chunks",
                "60",
                "--config",
                "1x8x16",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("benchmark.subprocess.run") as launch,
                patch("benchmark.review", return_value=[]),
            ):
                launch.return_value = SimpleNamespace(
                    stdout=(
                        "GQA_OK cases=24 values=196608 \n"
                        "VNNI_GQA_OK cases=72 values=589824 \n"
                        "VNNI_OK cases=96 values=126720 \nGELU_OK values=262144 \n"
                        "MEL_OK cases=2 values=480000 exact=1\n"
                        "AMX_SOFTMAX_OK cases=39 exact=1\n"
                        "AMX_CAUSAL_OK engine=simulation cases=12 \nAMX_OK engine=simulation "
                    ),
                    stderr="SIMD_MEL frames=3000\n" * 2,
                    returncode=0,
                )
                main()
            gqa, compact, vnni, gelu, mel, amx, control, attention, both = [
                c.args[0] for c in launch.call_args_list
            ]
            self.assertEqual(Path(gqa[0]).name, "moss-check-gqa")
            self.assertEqual(compact[1], "--check-vnni-gqa")
            self.assertEqual(Path(vnni[0]).name, "moss-kernel-bench")
            self.assertEqual(vnni[1], "--check-vnni")
            self.assertEqual(gelu[1], "--check-gelu")
            self.assertEqual(mel[1], "--check-mel")
            self.assertEqual(Path(mel[2]), root.resolve() / "models" / "mixed.gguf")
            self.assertEqual(Path(amx[0]).name, "moss-check-amx")
            for command in (control, attention, both):
                self.assertIn("--static-kv", command)
                self.assertIn("--paired-gqa", command)
                self.assertIn("--vnni-gqa", command)
                self.assertIn("--vnni-decode", command)
                self.assertIn("--simd-gelu", command)
                self.assertIn("--simd-mel", command)
                self.assertIn("1x8x16", command)
                self.assertEqual(command[command.index("--group-chunks") + 1], "60")
                self.assertEqual(command[command.index("--bwin") + 1], "2")
                self.assertEqual(command[command.index("--link") + 1], "recurrent")
            self.assertNotIn("--simulate-amx", control)
            self.assertNotIn("--amx-attn", control)
            self.assertNotIn("--amx-prefill-attn", control)
            for command in (attention, both):
                self.assertEqual(command.count("--amx-attn"), 1)
                self.assertEqual(command.count("--amx-prefill-attn"), 1)
                self.assertIn("--simulate-amx", command)
            for flag in ("--amx-encoder", "--amx-prefill"):
                self.assertNotIn(flag, attention)
                self.assertIn(flag, both)

    def test_hour_trial_screening(self):
        report = {
            "environment": "x86_8_logical",
            "target_minutes_per_hour": 15,
            "full_3600s_with_speakers": True,
            "allowed_cpus": 8,
            "quota_cpus": 8,
            "min_speakers": 2,
            "max_bad_timestamps": 2,
            "max_timestamp_overshoot_s": 0.04,
            "max_dropped_segments": 0,
            "max_unmatched_segments": 0,
        }
        self.assertTrue(is_hour_trial(report))
        self.assertTrue(is_hour_trial(dict(report, target_minutes_per_hour=3.5)))
        self.assertTrue(is_hour_trial(dict(report, max_timestamp_overshoot_s=0.25)))
        legacy = dict(report, max_bad_timestamps=0)
        del legacy["max_timestamp_overshoot_s"]
        self.assertTrue(is_hour_trial(legacy))
        self.assertFalse(is_hour_trial(dict(legacy, max_bad_timestamps=1)))
        for key, value in (
            ("environment", "translation"),
            ("environment", "tile_simulation"),
            ("environment", "x86_other_size"),
            ("allowed_cpus", 4),
            ("quota_cpus", 6),
            ("full_3600s_with_speakers", False),
            ("target_minutes_per_hour", 16),
            ("max_dropped_segments", 1),
            ("max_timestamp_overshoot_s", 0.26),
            ("max_timestamp_overshoot_s", 214.02),
            ("max_timestamp_overshoot_s", float("nan")),
            ("max_timestamp_overshoot_s", None),
            ("max_unmatched_segments", 3),
            ("min_speakers", 0),
        ):
            self.assertFalse(is_hour_trial({**report, key: value}))

    def test_guest_is_not_a_cpu_quota(self):
        host = {
            "platform": "Linux-test",
            "architecture": "x86_64",
            "logical_cpus": 16,
            "translated_test": False,
            "cgroup_v2_limits": [
                {"cpu.max": "800000 100000", "memory.max": "max"},
                {"cpu.max": "max 100000", "memory.max": str(32 * 2**30)},
            ],
        }
        self.assertEqual(machine(host)["environment"], "x86_other_size")
        self.assertEqual(machine(host)["quota_cpus"], 8)
        self.assertEqual(machine(host)["cgroup_limit_gib"], 32)
        host["logical_cpus"] = 8
        self.assertEqual(machine(host)["environment"], "x86_8_logical")
        host["translated_test"] = True
        self.assertEqual(machine(host)["environment"], "translation")

    def test_review_integrity_and_redaction(self):
        segments = [
            {"start": a, "end": b, "text": "private_text"}
            for a, b in ((1, 4), (3, 6), (9, 10))
        ]
        doc = {
            "segments": segments,
            "windows": [
                {"offset": 0, "duration": 10, "generated": 1},
                {"offset": 10, "duration": 2, "generated": 4},
            ],
        }
        row = {
            "config": "2x4x4",
            "trial": 1,
            "speaker_link": "private_voice.onnx",
            "audio_s": 12,
            "chunk_seconds": 10,
            "outer_wall_s": 2,
            "chunks": 2,
            "complete_eos": 2,
            "segments": 3,
            "generated": 5,
            "output_speakers": 2,
            "segments_sha256": hashlib.sha256(
                json.dumps(segments, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "stages": dict.fromkeys(
                (
                    "encode_s",
                    "prefill_s",
                    "decode_s",
                    "speaker_merge_s",
                    "other_s",
                    "worker_gap_s",
                ),
                0.1,
            ),
        }
        stats = audit(doc, row)
        self.assertEqual(stats["union_s"], 6)
        self.assertEqual(stats["longest_exact_repeat"], 3)
        self.assertEqual(stats["largest_gap_s"], 3)
        self.assertIsNone(stats["timestamp_overshoot_s"])
        paired = dict(doc, profile={"paired_gqa": True}, runs=[{"gqa_pairs": 224 * 5}])
        paired_row = dict(row, paired_gqa=True, kv="f16")
        self.assertEqual(audit(paired, paired_row), stats)
        compressed = {
            "input_offsets_s": [0, 10],
            "gqa_pairs": 1120,
            "vnni_gqa_pairs": 1120,
            "vnni_gqa_prompt_lengths": [120, 20],
            "vnni_gqa_prompt_pairs": 31360,
        }
        cached = dict(doc, profile={"vnni_gqa": True, "paired_gqa": True}, runs=[compressed])
        cached_row = dict(paired_row, vnni_gqa=True)
        self.assertEqual(audit(cached, cached_row), stats)
        for key in ("vnni_gqa_pairs", "vnni_gqa_prompt_pairs", "vnni_gqa_prompt_lengths"):
            run = compressed.copy()
            del run[key]
            with self.assertRaisesRegex(ValueError, "VNNI GQA"):
                audit(dict(cached, runs=[run]), cached_row)
        vnni = dict(doc, profile={"vnni_decode": True}, runs=[{"vnni_rows": 565}])
        vnni_row = dict(row, vnni_decode=True)
        self.assertEqual(audit(vnni, vnni_row), stats)
        flags = {
            "paired_gqa": True,
            "static_kv": True,
            "vnni_decode": True,
            "format_draft": "time",
            "separate_draft_kv": False,
            "trace_tokens": True,
            "simd_mel": True,
            "kv": "f16",
        }
        counts = {
            "input_offsets_s": [10, 0],
            "shared_draft_kv": True,
            "draft_proposed": 3,
            "draft_accepted": 2,
            "verify_groups": 3,
            "verify_rows": 6,
            "gqa_pairs": 1344,
            "vnni_rows": 678,
            "simd_mel_frames": 6000,
            "decode_steps": 2,
            "slots": 2,
            "mean_active_slots": 1.5,
        }
        verified = dict(
            doc,
            profile=flags,
            runs=[counts],
            windows=[dict(w, token_ids=[111] * w["generated"]) for w in doc["windows"]],
        )
        metrics = dict(row, **flags)
        self.assertEqual(audit(verified, metrics), stats)
        trace = [w["token_ids"] for w in verified["windows"]]
        metrics["raw_tokens_sha256"] = hashlib.sha256(
            json.dumps(trace, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(audit(verified, metrics), stats)
        trace[0][0] += 1
        with self.assertRaisesRegex(ValueError, "trace"):
            audit(verified, metrics)
        trace[0][0] -= 1
        with self.assertRaisesRegex(ValueError, "trace"):
            audit(dict(doc, windows=verified["windows"]), row)
        compact_flags = dict(
            flags, amx_prefill_attn=True, prefill=512, huge_kv=True, max_new=1024
        )
        compact_counts = dict(
            counts,
            amx_prefill_prompt_lengths=[136, 136],
            amx_prefill_attention_heads=896,
            amx_prefill_attention_rows=272 * 448,
            kv_advised_bytes=2 << 20,
            kv_initial_stride=1024,
            kv_reserved_stride=1536,
            kv_expanded=False,
        )
        compact_doc = dict(verified, profile=compact_flags, runs=[compact_counts])
        compact_metrics = dict(metrics, **compact_flags)
        self.assertEqual(audit(compact_doc, compact_metrics), stats)
        for invalid in (
            {"kv_initial_stride": 256},
            {"kv_reserved_stride": 1280},
            {"kv_expanded": 1},
            {"kv_initial_stride": 1536, "kv_expanded": True},
        ):
            with self.assertRaisesRegex(ValueError, "KV stride"):
                audit(
                    dict(compact_doc, runs=[dict(compact_counts, **invalid)]), compact_metrics
                )
        for bad in (
            {"verify_groups": 2},
            {"draft_accepted": 3},
            {"vnni_rows": 565},
            {"decode_steps": 1},
            {"mean_active_slots": 1.5001},
            {"slots": 0},
            {"gqa_pairs": 1120},
            {"shared_draft_kv": False},
            {"simd_mel_frames": 5999},
            {"kv_initial_stride": 1024},
            {"kv_expanded": True},
            {"input_offsets_s": [0, 0]},
            {"input_offsets_s": [10, 13]},
        ):
            with self.assertRaises(ValueError):
                audit(dict(verified, runs=[dict(counts, **bad)]), metrics)
        for invalid in ([], [False], [1, 2], [-1], None):
            verified["windows"][0]["token_ids"] = invalid
            with self.assertRaisesRegex(ValueError, "trace"):
                audit(verified, metrics)
        flags = {"simd_gelu": True, "amx_prefill_attn": True, "kv": "f16", "prefill": 512}
        counters = {
            "simd_gelu_rows": 72000,
            "input_offsets_s": [0, 10],
            "amx_prefill_prompt_lengths": [136, 859],
            "amx_prefill_attention_heads": 1344,
            "amx_prefill_attention_rows": 445760,
        }
        traced = dict(doc, profile=flags, runs=[counters])
        enabled = dict(row, **flags)
        self.assertEqual(audit(traced, enabled), stats)
        for changes in (
            {"simd_gelu_rows": 71999},
            {"amx_prefill_prompt_lengths": [136]},
            {"amx_prefill_prompt_lengths": [-1, 996]},
            {"amx_prefill_attention_heads": 896},
            {"amx_prefill_attention_rows": 445759},
        ):
            with self.assertRaises(ValueError):
                audit(dict(traced, runs=[dict(counters, **changes)]), enabled)
        with self.assertRaisesRegex(ValueError, "prefill attention"):
            audit(traced, dict(enabled, kv="q8"))
        for output, measurement in (
            (doc, vnni_row),
            (vnni, row),
            (dict(vnni, runs=[{"vnni_rows": 564}]), vnni_row),
        ):
            with self.assertRaisesRegex(ValueError, "VNNI"):
                audit(output, measurement)
        for output, measurement in (
            (paired, row),
            (doc, paired_row),
            (paired, dict(paired_row, kv="q8")),
            (dict(paired, runs=[{"gqa_pairs": 224 * 4}]), paired_row),
        ):
            with self.assertRaisesRegex(ValueError, "paired GQA"):
                audit(output, measurement)
        warning = {
            "chunk": 1,
            "original_start": 1.98,
            "original_end": 11.92,
            "action": "clipped",
        }
        diagnostic = dict(doc, timestamp_anomalies=[warning])
        counted = dict(row, bad_timestamps=1, dropped_segments=0)
        self.assertEqual(audit(diagnostic, counted)["timestamp_overshoot_s"], 9.92)
        with self.assertRaises(ValueError):
            audit(diagnostic, dict(counted, dropped_segments=1))
        with self.assertRaises(ValueError):
            audit(diagnostic, dict(counted, bad_timestamps=0))
        warning["chunk"] = -1
        with self.assertRaises(ValueError):
            audit(diagnostic, counted)
        with self.assertRaises(ValueError):
            audit(doc, dict(row, segments_sha256="corrupt"))
        with self.assertRaises(ValueError):
            audit(doc, dict(row, complete_eos=1))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "bench"
            base.mkdir()
            plan = {
                "host": {"architecture": "arm64"},
                "commands": {"2x4x4": []},
                "pin_groups": [],
                "target_min": 15,
                "repeats": 1,
            }
            (base / "plan.json").write_text(json.dumps(plan))
            (base / "measurements.jsonl").write_text(json.dumps(row))
            (base / "2x4x4-0.json").write_text(json.dumps(doc))
            (result,) = review(Path(tmp), 1)
            self.assertEqual(result["time_margin_s"], 1)
            self.assertNotIn("private", str(result))
            self.assertNotIn("sha256", str(result))
            (base / "measurements.jsonl").write_text(
                json.dumps(dict(row, simulate_amx=True))
            )
            (sim,) = review(Path(tmp), 1)
            self.assertIsNone(sim["time_margin_s"])
            self.assertIsNone(sim["rtf"])
            self.assertEqual(sim["environment"], "tile_simulation")
            (base / "measurements.jsonl").write_text(
                json.dumps(row) + "\n" + json.dumps(row)
            )
            with self.assertRaises(ValueError):
                list(review(base, 2))
        doc["windows"][1]["offset"] = 0
        with self.assertRaises(ValueError):
            audit(doc, row)

    @unittest.skipUnless(
        all(find_spec(m) for m in ("gguf", "safetensors")), "weight tools"
    )
    def test_w7_rounding(self):
        from weights import w7_values

        source = np.zeros((2, 256), dtype=np.float32)
        source[1, :6] = [63, -63, 0.6, -0.6, 0.5, -0.5]
        source[1, 128:130] = [126, -1.6]
        result = w7_values(source)
        self.assertEqual(result.shape, source.shape)
        self.assertFalse(np.any(result[0]))
        np.testing.assert_array_equal(result[1, :6], [63, -63, 1, -1, 0, 0])
        np.testing.assert_array_equal(result[1, 128:130], [126, -2])

    def test_proxy_sensitivity(self):
        # PP doubles but TG halves. They apply to different stages.
        stages = scale((200, 100, 100), 300, 80, 600, 40)
        self.assertEqual(stages, (100, 50, 200))
        result = sensitivity(stages, 850)
        self.assertAlmostEqual(result["required_fraction"], 350 / 850)
        self.assertAlmostEqual(result["encoder_limit_s_per_30s"], 5)
        self.assertAlmostEqual(result["required_encoder_fraction"], 100 / 600)
        for t in (250, 200):
            self.assertIsNone(sensitivity(stages, t)["required_encoder_fraction"])
        with self.assertRaises(ValueError):
            scale(stages, 10, 15, 0, 15)
        with self.assertRaises(ValueError):
            sensitivity(stages, 0)

    def test_host_counters(self):
        with patch(
            "host.read_field",
            return_value="cpu 10 20 30 40 50 60 70 80 90 100\ncpu0 1 2 3",
        ):
            self.assertEqual(steal_ticks(), (360, 80))
        before = {"cpu": (200, 15), "throttle": 2300000}
        after = {"cpu": (400, 21), "throttle": 2700000, "peak": 2**21}
        self.assertEqual(
            counter_delta(before, after),
            {
                "guest_steal_pct": 3.0,
                "cgroup_throttled_s": 0.4,
                "cgroup_lifetime_peak_mib": 2.0,
            },
        )
        self.assertEqual(counter_delta(after, before), {})
        self.assertEqual(counter_delta({}, {}), {})
        output, wall, metrics = measured([sys.executable, "-c", "print(9)"])
        self.assertEqual(output.strip(), "9")
        self.assertGreater(wall, 0)
        self.assertGreaterEqual(metrics["child_cpu_s"], 0)

    def test_parallel_stage_times(self):
        example = {
            "profile": {"link_and_merge_s": 0.8},
            "windows": [
                {"offset": i * 60, "enc_s": 0.6, "prefill_s": 0.4} for i in range(4)
            ],
            "runs": [
                {
                    "start": 120,
                    "duration": 120,
                    "lane": 1,
                    "elapsed_s": 4,
                    "decode_s": 1.8,
                },
                {
                    "start": 0,
                    "duration": 60,
                    "lane": 0,
                    "elapsed_s": 2,
                    "decode_s": 0.8,
                },
                {
                    "start": 60,
                    "duration": 60,
                    "lane": 0,
                    "elapsed_s": 3,
                    "decode_s": 1.7,
                },
            ],
        }
        row = stage_times(example, 6.0)
        self.assertEqual(row["longest_lane"], 0)
        self.assertEqual(row["worker_gap_s"], 1.0)
        self.assertEqual(row["largest_stage"], "decode")
        self.assertEqual(row["decode_s"], 2.5)
        self.assertEqual(row["encode_s"], 1.2)
        self.assertEqual(row["prefill_s"], 0.8)
        self.assertEqual(row["other_s"], 0.7)
        example["runs"].pop(0)
        with self.assertRaises(ValueError):
            stage_times(example, 6.0)

    def test_isa_guard(self):
        self.assertTrue(requires_amx("check-amx", []))
        self.assertTrue(requires_amx("sweep", ["--amx-prefill=bf16"]))
        self.assertTrue(requires_amx("run", ["--amx-encoder", "int8"]))
        self.assertFalse(requires_amx("sweep", ["--int8-encoder"]))
        self.assertEqual(choose_isa(AVX2), "avx2")
        self.assertEqual(choose_isa(AVX512), "avx512")
        self.assertEqual(choose_isa(AMX), "avx512")
        self.assertEqual(choose_isa(AMX, amx=True), "amx")
        for features, requested in [(set(), "auto"), (AVX2, "avx512"), (AVX512, "amx")]:
            with self.assertRaises(ValueError):
                choose_isa(features, requested)

    def test_tile_execution_evidence(self):
        args = SimpleNamespace(
            amx_encoder="int8", amx_prefill="bf16", simulate_amx=False
        )
        enc = "AMX_STAGE engine=hardware stage=encoder type=int8 weights=96 used=96 calls=192 rows=288000 bytes=302874624"
        pre = "AMX_STAGE engine=hardware stage=prefill type=bf16 weights=112 used=112 calls=224 rows=95200 bytes=880803840"
        log = enc + "\n" + pre
        evidence = tile_evidence(log, args)
        self.assertEqual(evidence["encoder"]["calls"], 192)
        self.assertEqual(evidence["prefill"]["used"], 112)
        for bad in (
            "",
            enc,
            pre,
            log + "\n" + pre,
            log.replace("used=112", "used=111"),
            log.replace("hardware", "simulation"),
            log.replace("type=int8", "type=int8g"),
            log.replace("calls=192", "calls=191"),
            log.replace("rows=95200", "rows=500"),
        ):
            with self.assertRaises(RuntimeError):
                tile_evidence(bad, args)
        args.simulate_amx = True
        with self.assertRaises(RuntimeError):
            tile_evidence(log, args)
        self.assertEqual(
            tile_evidence(log.replace("hardware", "simulation"), args)["prefill"][
                "engine"
            ],
            "simulation",
        )

    def test_allowed_core_groups(self):
        records = (
            "# CPU,Node,Socket,Core\n0,0,0,0\n1,0,0,1\n2,1,1,0\n3,0,0,0\n4,0,0,1\n"
        )
        with (
            patch("host.sys.platform", "linux"),
            patch("host.os.sched_getaffinity", return_value={1, 2, 3, 4}, create=True),
            patch("host.subprocess.check_output", return_value=records),
        ):
            self.assertEqual(core_groups(), [[3], [1, 4], [2]])

    def test_smt_placement(self):
        groups = [[0, 4], [1, 5], [2, 6], [3, 7]]
        self.assertEqual(choose_cores(groups, 1, 4), [0, 1, 2, 3])
        self.assertEqual(choose_cores(groups, 2, 4, True), [0, 1, 4, 5, 2, 3, 6, 7])
        self.assertEqual(choose_cores(groups, 2, 4, True, True), list(range(8)))
        gapped = [[2, 6], [10, 11], [12, 18], [41, 42]]
        self.assertEqual(choose_cores(gapped, 2, 4, True, True), [2, 10, 12, 41, 6, 11, 18, 42])
        uneven = [[0, 4], [1], [2, 6], [3]]
        self.assertEqual(choose_cores(uneven, 2, 3, True, True), [0, 1, 4, 2, 3, 6])
        with self.assertRaises(ValueError):
            choose_cores(uneven, 2, 4, True, True)
        self.assertEqual(
            choose_cores([[k] for k in range(8)], 2, 4, True), list(range(8))
        )
        with self.assertRaises(ValueError):
            choose_cores(groups, 1, 8)
        with self.assertRaises(ValueError):
            choose_cores(groups, 2, 5, True)

    def test_split_covers_each_frame_once(self):
        for frames in (1, 60 * SR, 60 * SR + 1, 1801 * SR, 7200 * SR + 45):
            for workers in (1, 2, 3, 32):
                for schedule in ("contiguous", "interleave"):
                    tasks = plan(frames, 60, workers, 4, schedule)
                    intervals = []
                    for lane in tasks:
                        self.assertTrue(lane)
                        for group in lane:
                            self.assertTrue(1 <= len(group) <= 4)
                            self.assertTrue(
                                all(b - a == 60 * SR for a, b in group[:-1])
                            )
                            intervals.extend(group)
                    self.assertEqual(sorted(intervals), frame_windows(frames, 60))
                    self.assertEqual(sum(b - a for a, b in intervals), frames)
        lanes = plan(241 * SR, 60, 2, 2, "interleave")
        self.assertEqual(
            [[a // SR for g in lane for a, b in g] for lane in lanes],
            [[0, 120, 240], [60, 180]],
        )
        with self.assertRaises(ValueError):
            plan(0, 60, 1, 1)

    def test_activity_schedule_preserves_pcm_order_and_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / n for n in ("in.wav", "scratch.wav"))
            # One-second windows with different amounts of activity, then
            # a tail of only three samples, too short for an energy frame.
            pcm = np.zeros(5 * SR + 3, dtype="<i2")
            for i, samples in enumerate((0, 8000, 12000, 4000, 2000)):
                pcm[i * SR : i * SR + samples] = i * 500
            pcm[-3:] = [-1, 3000, -123]
            with wave.open(str(src), "wb") as f:
                f.setparams((1, 2, SR, 0, "NONE", ""))
                f.writeframes(pcm.tobytes())
            tasks = plan(len(pcm), 1, 2, 2, "activity", src)
            self.assertEqual(
                [[a // SR for group in lane for a, _ in group] for lane in tasks],
                [[2, 4, 0], [1, 3, 5]],
            )
            for workers in (1, 2, 3, 8):
                for limit in (1, 2, 10):
                    groups = plan(len(pcm), 1, workers, limit, "activity", src)
                    # A short tail alone is insufficient to reorder windows
                    # when the full windows already vary widely in activity.
                    self.assertEqual(
                        plan(len(pcm), 1, workers, limit, "balanced", src), groups
                    )
                    recovered = []
                    for lane in groups:
                        for group in lane:
                            self.assertTrue(all(b - a == SR for a, b in group[:-1]))
                            path = worker_input(src, dst, group, len(pcm))
                            with wave.open(str(path), "rb") as f:
                                for a, b in group:
                                    recovered.append((a, f.readframes(b - a)))
                                self.assertEqual(f.readframes(1), b"")
                    self.assertEqual(
                        b"".join(v for _, v in sorted(recovered)), pcm.tobytes()
                    )
            ordered = frame_windows(len(pcm), 1)
            self.assertEqual(worker_input(src, dst, ordered, len(pcm)), src)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                plan(6 * SR, 1, 2, 3, "activity", src)
            self.assertEqual(plan(3, 1, 3, 3, "activity", src), [[[(0, 3)]]])

    def test_balanced_short_tail_is_last_and_preserves_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / n for n in ("input.wav", "lane.wav"))
            # Similar duty cycles, with the first and third windows busiest.
            pcm = np.zeros(5 * SR + 3, dtype="<i2")
            for i, frames in enumerate((40, 35, 38, 34, 33)):
                pcm[i * SR : i * SR + frames * (SR // 50)] = 3000 + i
            pcm[-3:] = [-1, 3000, -123]
            with wave.open(str(src), "wb") as f:
                f.setparams((1, 2, SR, 0, "NONE", ""))
                f.writeframes(pcm.tobytes())
            lanes = plan(len(pcm), 1, 2, 2, "balanced", src)
            order = [[a // SR for group in lane for a, _ in group] for lane in lanes]
            self.assertEqual(order, [[1, 3, 4], [0, 2, 5]])
            for lane in lanes:
                for group in lane:
                    path = worker_input(src, dst, group, len(pcm))
                    with wave.open(str(path), "rb") as f:
                        for a, b in group:
                            self.assertEqual(f.readframes(b - a), pcm[a:b].tobytes())
                        self.assertFalse(f.readframes(1))
            for n, workers in ((5 * SR, 2), (4 * SR + 20, 2), (len(pcm), 3), (len(pcm), 1)):
                self.assertEqual(
                    plan(n, 1, workers, 3, "balanced", src),
                    plan(n, 1, workers, 3, "activity", src),
                )

    def test_partial_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / n for n in ("i.wav", "o.wav"))
            pcm = np.arange(321, dtype="<i2").tobytes()
            with wave.open(str(src), "wb") as w:
                w.setparams((1, 2, SR, 0, "NONE", ""))
                w.writeframes(pcm)
            copy_audio(src, dst, 123, 319)
            with wave.open(str(dst), "rb") as w:
                self.assertEqual(w.getnframes(), 196)
                self.assertEqual(w.readframes(500), pcm[246:638])
            copy_windows(src, dst, [(0, 100), (220, 321)])
            with wave.open(str(dst), "rb") as w:
                self.assertEqual(w.getnframes(), 201)
                self.assertEqual(w.readframes(500), pcm[:200] + pcm[440:])

    def test_order_eos_and_fallback(self):
        chunks = json.dumps(
            [
                {"offset": 0, "duration": 60, "segments": []},
                {"offset": 60, "duration": 2.125, "segments": []},
            ]
        )
        log = """
[mt I] CPU threads: 4
[mt I] backend: CPU
CPU_RESULT chunk=1 eos=1 generated=0 enc=110ms prefill=200ms
CPU_RESULT chunk=0 eos=1 generated=23 enc=210ms prefill=300ms
PROFILE_BATCH_SUMMARY avg_active=1.00 decode_time=123.4ms
PROFILE_MEETING [slots=2 kv=F16 dual=0] chunks=2
"""
        args = SimpleNamespace(
            slots=2,
            kv="f16",
            amx=False,
            repack=False,
            int8_encoder=False,
            amx_encoder=None,
            amx_prefill=None,
            simulate_amx=False,
            amx_attn=False,
            amx_prefill_attn=False,
            simd_gelu=False,
            head_attn=False,
            paired_gqa=False,
            vnni_gqa=False,
            vnni_decode=False,
            chunk_sec=60,
            threads=4,
        )

        def parse(text):
            return parse_run(
                text,
                chunks,
                [(120 * SR, 180 * SR), (240 * SR, int(242.125 * SR))],
                args,
            )

        args.simd_mel = True
        with self.assertRaisesRegex(RuntimeError, "Mel"):
            parse(log)
        self.assertEqual(parse(log + "SIMD_MEL frames=3000\n" * 3)[1]["simd_mel_frames"], 9000)
        args.simd_mel = False
        args.trace_tokens = True
        with self.assertRaisesRegex(RuntimeError, "trace"):
            parse(log)
        original = chunks
        chunks = json.dumps([
            dict(chunk, token_ids=[7] * count)
            for chunk, count in zip(json.loads(chunks), (23, 0))
        ])
        self.assertEqual([len(chunk["token_ids"]) for chunk in parse(log)[0]], [23, 0])
        args.trace_tokens = False
        with self.assertRaisesRegex(RuntimeError, "Unexpected token trace"):
            parse(log)
        chunks = original

        parsed, stats = parse(log)
        self.assertEqual([c["offset"] for c in parsed], [120, 240])
        self.assertEqual(stats["input_offsets_s"], [120, 240])
        self.assertAlmostEqual(stats["duration"], 62.125)
        self.assertEqual([c["generated"] for c in parsed], [23, 0])
        self.assertAlmostEqual(stats["decode_s"], 0.1234)
        self.assertEqual(stats["gqa_pairs"], 0)
        pairs = 23 * 28 * 8
        evidence = f"PAIRED_GQA pairs={pairs}\n"
        with self.assertRaisesRegex(RuntimeError, "paired GQA"):
            parse(log + evidence)
        args.paired_gqa = True
        self.assertEqual(parse(log + evidence)[1]["gqa_pairs"], pairs)
        trace = log.replace("200ms", "200ms prompt=136").replace("300ms", "300ms prompt=859")
        trace += evidence + f"VNNI_GQA pairs={pairs} prompt_pairs={995 * 224}\n"
        with self.assertRaisesRegex(RuntimeError, "VNNI GQA"):
            parse(trace)
        args.vnni_gqa = True
        self.assertEqual(parse(trace)[1]["vnni_gqa_pairs"], pairs)
        for corrupted in (trace.replace("136", "137"), trace.replace("prompt=136", "")):
            with self.assertRaises(RuntimeError):
                parse(corrupted)
        args.vnni_gqa = False
        for extra in ("", evidence * 2, f"PAIRED_GQA pairs={pairs - 1}\n"):
            with self.assertRaisesRegex(RuntimeError, "paired GQA"):
                parse(log + extra)
        args.paired_gqa = False
        for src, dst in (
            ("threads: 4", "threads: 8"),
            ("backend: CPU", "backend: CUDA"),
        ):
            with self.assertRaises(RuntimeError):
                parse(log.replace(src, dst))
        for bad in ("eos=0", "slots=1", "chunk=0"):
            key = {"eos=0": "eos=1", "slots=1": "slots=2", "chunk=0": "chunk=1"}[bad]
            with self.assertRaises(RuntimeError):
                parse(log.replace(key, bad))
        args.repack = True
        with self.assertRaises(RuntimeError):
            parse(log)

        args.repack = False
        args.int8_encoder = True
        integer_log = log + "INT8_ENCODER matrices=96 mode=W7A8"
        self.assertEqual(parse(integer_log)[1]["int8_encoder_matrices"], 96)
        for incomplete in (
            log,
            integer_log.replace("96", "95"),
            integer_log.replace("W7A8", "Q8"),
        ):
            with self.assertRaises(RuntimeError):
                parse(incomplete)
        args.int8_encoder = False
        with self.assertRaises(RuntimeError):
            parse(integer_log)
        args.head_attn = True
        with self.assertRaises(RuntimeError):
            parse(log)
        self.assertTrue(
            parse(log + "CPU_HEAD_ATTN heads=16 frames=1500")[1]["head_attn"]
        )
        args.head_attn = False
        args.amx_attn = True
        attn = "AMX_ATTN engine=hardware type=bf16 heads=1152"
        self.assertEqual(parse(log + attn)[1]["amx_attention_heads"], 1152)
        for bad in (
            log,
            log + attn.replace("1152", "768"),
            log + attn.replace("hardware", "simulation"),
        ):
            with self.assertRaises(RuntimeError):
                parse(bad)
        args.amx_attn = False
        args.amx_prefill_attn = True
        args.simd_gelu = True
        args.prefill = 512
        test = log.replace("200ms", "200ms prompt=136").replace(
            "300ms", "300ms prompt=859"
        )
        test += (
            "AMX_PREFILL_ATTN engine=hardware type=bf16 heads=1344 rows=445760\n"
            "SIMD_GELU rows=108000\n"
        )
        self.assertEqual(parse(test)[1]["amx_prefill_attention_rows"], 445760)
        self.assertEqual(parse(test)[1]["simd_gelu_rows"], 108000)
        for key in ("hardware", "1344", "445760", "108000", "prompt=136"):
            with self.assertRaises(RuntimeError):
                parse(test.replace(key, "0"))
        args.amx_prefill_attn = args.simd_gelu = False
        with self.assertRaises(RuntimeError):
            parse(test)
        args.amx = True
        with self.assertRaises(RuntimeError):
            parse(log + "CPU_REPACK matrices=113")
        self.assertEqual(parse(log + "AMX matrices=209")[1]["packed_matrices"], 209)

    def test_linking_and_absolute_time(self):
        seg = {"start": 0.25, "end": 1.4, "speaker": "S01", "text": "甲"}
        chunks = [{"offset": i, "duration": 1.0, "segments": [seg]} for i in (0, 1)]
        raw, flags = merge(chunks, None)
        self.assertEqual(flags["bad_timestamps"], 2)
        self.assertNotEqual(raw[0]["speaker"], raw[1]["speaker"])
        linked, flags = merge(chunks, [{"S01": "S02"}] * 2)
        self.assertEqual(linked[0]["speaker"], linked[1]["speaker"])
        self.assertEqual((linked[1]["start"], linked[1]["end"]), (1.25, 2.0))
        self.assertEqual(linked[1]["local_speaker"], "S01")

    def test_deletions_by_reference_turn(self):
        from meeting_report import deletion_groups

        ref = [
            {"start": 2, "end": 3, "speaker": "A", "text": "four"},
            {"start": 1, "end": 2, "speaker": "B", "text": "three"},
            {"start": 0, "end": 2, "speaker": "A", "text": "one two"},
        ]
        groups = deletion_groups(ref, [ref[-1]])
        self.assertEqual(groups["overlap"], {"units": 3, "deletions": 1, "percent": 33.333})
        self.assertEqual(groups["solo"]["deletions"], 1)
        self.assertEqual(groups["short"]["deletions"], 2)
        self.assertEqual(groups["long"]["deletions"], 0)

    def test_meeting_diagnostics(self):
        from meeting_report import lexical_segments, report

        clean, counts = lexical_segments([{"text": "a[inaudible 15:46.24]b"}])
        self.assertEqual((clean[0]["text"], counts), ("a b", {"inaudible": 1}))

        with tempfile.TemporaryDirectory() as tmp:
            grid = Path(tmp) / "reference.TextGrid"
            grid.write_text(
                'xmin = 0\nxmax = 1.5\nitem []:\n  item [1]:\n'
                '  name = "reference"\n  intervals [1]:\n'
                '    xmin = 0\n    xmax = 1.5\n'
                '    text = "hello [noise] [inaudible 0:00:01.22] [world]"\n'
            )
            seg = {
                "start": 0, "end": 2, "speaker": "one", "local_speaker": "private",
                "chunk": 0, "text": "hello world",
            }
            doc = {
                "audio_seconds": 3,
                "segments": [seg, dict(seg, start=2, end=3, text="tail")],
            }
            row = report(doc, grid)
            self.assertEqual(row["lexical"]["units"], 2)
            self.assertEqual(row["lexical"]["edits"], 1)
            self.assertEqual(row["lexical"]["ref_events"], {"noise": 1, "inaudible": 1})
            self.assertEqual(row["full"]["units"], 8)
            self.assertEqual(row["full"]["der"], 100)
            self.assertEqual(row["annotated"]["der"], 0)
            self.assertEqual(row["tail_segments"], 1)
            self.assertEqual(row["crossing_segments"], 1)
            self.assertEqual(seg["end"], 2)
            self.assertNotIn("private", json.dumps(row))
            self.assertNotIn("world", json.dumps(row))

    def test_timestamp_audit(self):
        seg = {"speaker": "S01", "start": 0.2, "end": 3, "text": "跨界"}
        warnings = []
        chunks = [
            {
                "offset": 60,
                "duration": 2,
                "segments": [seg, dict(seg, start=2.1, text="越界")],
            }
        ]
        linked, counts = merge(chunks, None, warnings)
        self.assertEqual((len(linked), counts["bad_timestamps"]), (1, 2))
        self.assertEqual([w["action"] for w in warnings], ["clipped", "dropped"])
        self.assertEqual(warnings[1]["text"], "越界")
        # An interval entirely beyond the cut may be shorter than the
        # timestamp rounding tolerance. It still counts as a dropped segment.
        chunks[0]["segments"] = [dict(seg, start=2, end=2.009)]
        warnings = []
        linked, counts = merge(chunks, None, warnings)
        self.assertEqual((linked, counts["bad_timestamps"]), ([], 1))
        self.assertEqual(warnings[0]["action"], "dropped")

    def test_clean_windows_and_mel(self):
        signal = np.arange(4 * SR, dtype=np.int16)
        cleaned = clean_audio(signal, {"a": [(0, 4)], "b": [(1, 2)]}, "a")
        self.assertEqual(len(cleaned), round(2.8 * SR))
        w = next(windows(cleaned))
        self.assertEqual(w.shape, (WIN,))
        x = fbank(w)
        self.assertEqual(x.shape, (1, 1, 300, 80))
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(np.max(np.abs(x.mean(axis=2))), 1e-4)

    def test_cluster_ignores_local_id_changes(self):
        a, b = np.eye(2)
        links = cluster([{"1": (a, 7), "2": (b, 6)}, {}, {"1": (b, 2), "2": (a, 9)}])
        self.assertEqual(links[0]["1"], links[2]["2"])
        self.assertNotEqual(links[0]["1"], links[2]["1"])
        self.assertEqual(links[1], {})
        self.assertEqual(cluster([{}]), [{}])

    def test_repeated_local_separation_survives_average_linkage(self):
        # Two similar voices exceed the normal 0.55 similarity threshold.
        # Labels change between windows. Callers provide no speaker count.
        a, b = np.array([[1.0, 0.0], [0.6, 0.8]])
        for count in (2, 3, 30):
            features = [
                {"A": (b if k % 2 else a, 6), "B": (a if k % 2 else b, 7)}
                for k in range(count)
            ]
            for recurrent in (True, False):
                link = cluster(features, recurrent=recurrent)
                self.assertNotEqual(link[0]["A"], link[0]["B"])
                for k, row in enumerate(link):
                    self.assertEqual(row["A"], link[0]["AB"[k % 2]])
                    self.assertEqual(row["B"], link[0]["BA"[k % 2]])

    def test_single_local_split_can_rejoin_the_same_voice(self):
        a = np.array([1.0, 0.0])
        features = [
            {"a": (a, 6), "b": (a, 7), "c": (a, 5)},
            {"d": (a, 6)}, {"e": (a, 7)},
        ]
        link = cluster(features, recurrent=True)
        self.assertEqual(len({sid for row in link for sid in row.values()}), 1)

    def test_recheck_duplicate_anchors_against_other_windows(self):
        # Two speakers co-occur twice. A borderline clip in the third
        # window pulls A's own centroid closer to it, hiding B.
        a, b = np.eye(2)
        mixed = np.array([0.74, np.sqrt(1 - 0.74**2)])
        pair = {"one": (a, 7), "two": (b, 7)}
        other = {"one": (b, 7), "two": (a, 7)}
        for rows in [[pair, other, {}], [{}, other, pair]]:
            for order in [("x", "y"), ("y", "x")]:
                current = {order[0]: (a, 6), order[1]: (mixed, 6)}
                linked = cluster(rows + [current], recurrent=True)
                self.assertEqual(linked[-1][order[0]], linked[1]["two"])
                self.assertEqual(linked[-1][order[1]], linked[1]["one"])
                self.assertNotEqual(linked[-1]["x"], linked[-1]["y"])

    def test_duplicate_review_requires_independent_and_unambiguous_evidence(self):
        a, b = np.eye(2)
        mixed = np.array([0.74, np.sqrt(1 - 0.74**2)])
        pair = {"a": (a, 7), "b": (b, 7)}
        once = [pair, {"a": (a, 7)}, {"b": (b, 7)}]
        for history, x, y, seconds in [
            (once, a, mixed, 6),             # only one shared window
            ([pair, pair], mixed, mixed, 6),  # tied local clips
            ([pair, pair], a, a, 6),         # spurious local split
            ([pair, pair], a, np.array([0.8, 0.6]), 6),  # clear acoustic lead
            ([pair, pair], a, mixed, 1),      # short fragment
        ]:
            links = cluster(history + [{"x": (x, 6), "y": (y, seconds)}], recurrent=True)
            self.assertEqual(links[-1]["x"], links[-1]["y"])

    def test_two_groups_cannot_both_claim_the_same_missing_voice(self):
        a, b, c = np.eye(3)
        shared = {k: (v, 7) for k, v in zip("abc", (a, b, c))}
        mix = np.sqrt(1 - 0.74**2)
        split = {
            "a": (a, 7), "x": (0.74 * a + mix * c, 6),
            "b": (b, 7), "y": (0.74 * b + mix * c, 6),
        }
        for current in [split, dict(reversed(list(split.items())))]:
            links = cluster([shared, shared, current], recurrent=True)
            self.assertEqual(links[-1]["x"], links[0]["a"])
            self.assertEqual(links[-1]["y"], links[0]["b"])
            self.assertNotIn(links[0]["c"], links[-1].values())

    def test_rebuild_ambiguous_tree_without_stranding_early_turns(self):
        # In the last two windows A and B are unusually similar. Merely
        # vetoing the final merge strands both first-window observations.
        def view(degrees):
            angle = np.deg2rad(degrees)
            return np.array([np.cos(angle), np.sin(angle)]), 7

        features = [
            {"a": view(a), "b": view(b)}
            for a, b in [(-15, 85), (20, 50), (10, 35)]
        ]
        for recurrent in (False, True):
            link = cluster(features, recurrent=recurrent)
            self.assertNotEqual(link[0]["a"], link[0]["b"])
            self.assertEqual(link, [link[0]] * 3)

    def test_retry_does_not_split_a_supported_pair_into_three_voices(self):
        # The middle timbre bridges two otherwise stable pairs. Suppressing
        # all within-window similarity splits the pair halfway through.
        samples = np.array([
            [[0.94, 0.04, 0.33], [0.89, 0.44, -0.11]],
            [[0.94, 0.16, -0.29], [0.92, 0.38, 0.05]],
            [[0.96, 0.27, -0.04], [0.64, 0.77, 0.08]],
            [[0.96, 0.25, -0.09], [0.66, 0.75, 0.06]],
        ])
        samples /= np.linalg.norm(samples, axis=2, keepdims=True)
        for order in (samples, samples[::-1]):
            rows = [
                {"a": (pair[i % 2], 8), "b": (pair[1 - i % 2], 8)}
                for i, pair in enumerate(order)
            ]
            links = cluster(rows, recurrent=True)
            self.assertNotEqual(links[0]["a"], links[0]["b"])
            for i, row in enumerate(links):
                self.assertEqual(row["ab"[i % 2]], links[0]["a"])
                self.assertEqual(row["ba"[i % 2]], links[0]["b"])

        # Alternating attendance can produce more speakers than any window.
        a, b, c = np.eye(3)
        rows = [{"x": (x, 8), "y": (y, 8)} for x, y in ((a, b), (a, c), (b, c))]
        linked = cluster(rows, recurrent=True)
        self.assertEqual(len({v for r in linked for v in r.values()}), 3)

    def test_two_occasional_splits_do_not_fragment_a_long_track(self):
        # The same voice changes microphone. Two windows alone have
        # labels for both timbres, with strong agreement elsewhere.
        a = (np.array([1.0, 0.0]), 8)
        b = (np.array([0.8, 0.6]), 9)
        features = [{"a": a}] * 5 + [{"a": a, "b": b}] * 2 + [{"b": b}] * 5
        linked = cluster(features, recurrent=True)
        self.assertEqual(len({x for row in linked for x in row.values()}), 1)

    def test_uncertain_short_overlap_does_not_duplicate_the_active_speaker(self):
        a, b, noise = np.eye(3)
        reply = 0.12 * a + 0.10 * b + np.sqrt(1 - 0.12**2 - 0.10**2) * noise
        features = [{"a": (a, 7), "b": (b, 8), "short": (reply, 0.4)}]
        turns = [
            {"speaker": "a", "start": 0.0, "end": 8.0},
            {"speaker": "short", "start": 7.7, "end": 8.1},
            {"speaker": "b", "start": 9.0, "end": 17.0},
        ]

        def match():
            return cluster(features, recurrent=True, chunks=[{"segments": turns}])[0]

        ids = match()
        self.assertEqual(ids["short"], ids["b"])
        turns[2]["start"] = 7.65
        ids = match()
        self.assertEqual(ids["short"], ids["a"])
        turns[2]["start"] = 9.0
        features[0]["short"] = (a, 0.4)
        ids = match()
        self.assertEqual(ids["short"], ids["a"])

    def test_refinement_preserves_prototypes_and_does_not_recruit_a_guest(self):
        from speaker import refine_recurring

        a, b = np.eye(2)
        shifted = np.array([0.28, 0.96])
        samples = np.stack([a, b, a, b, shifted, shifted])
        labels = np.array([0, 1, 0, 1, 0, 2])
        centers = np.stack([a, b, shifted])
        refine_recurring(
            samples, np.full(6, 7.0), [0, 0, 1, 1, 2, 3], labels, centers
        )
        self.assertEqual(labels.tolist(), [0, 1, 0, 1, 1, 2])
        np.testing.assert_allclose(centers[2], shifted)
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1)

    def test_select_speech_across_the_window_without_duplicating_overlap(self):
        pcm = np.arange(23 * SR)
        spans = {"a": [(19, 23), (0, 13), (0, 13), (12, 15)]}
        clean = clean_audio(pcm, spans, "a")
        np.testing.assert_array_equal(clean, np.r_[pcm[:15 * SR], pcm[19 * SR:]])
        self.assertEqual(len(list(windows(clean))), 3)

    def test_recurrent_linking_needs_independent_windows_and_preserves_guests(self):
        from speaker import recurrent_assignment

        # Two local IDs in one window do not establish a recurring voice.
        x = np.array([[1.0, 0], [0.5, np.sqrt(0.75)]])
        same = recurrent_assignment([0, 0, 1], [0, 0, 1], x)
        self.assertEqual(list(same), [0, 1])
        separate = recurrent_assignment([0, 1, 2], [0, 0, 1], x)
        self.assertEqual(list(separate), [0, 0])
        for n in (1, 2, 3, 5, 6, 8):
            voices = np.eye(n + 2)
            recurring = {str(i): (voices[i], 6.0) for i in range(n)}
            noisy = 0.5 * voices[0] + np.sqrt(0.75) * voices[n]
            features = [
                recurring, {}, recurring,
                {"noisy": (noisy, 5.5), "guest": (voices[n + 1], 7.0)},
            ]
            baseline = cluster(features)
            self.assertNotEqual(baseline[0]["0"], baseline[3]["noisy"])
            linked = cluster(features, recurrent=True)
            self.assertEqual(linked[0]["0"], linked[3]["noisy"])
            self.assertNotIn(linked[3]["guest"], linked[0].values())
            self.assertEqual(len({s for row in linked for s in row.values()}), n + 1)
            self.assertEqual(linked[1], {})

    def test_single_window_guest_does_not_replace_a_present_speaker(self):
        a, b = np.eye(2)
        # Above the return threshold but too weak for average linkage.
        visitor = np.array([0.45, -np.sqrt(1 - 0.45**2)])
        for window in range(3):
            for first in (True, False):
                features = [{"a": (a, 9), "b": (b, 8)} for _ in range(3)]
                guest = {"temporary": (visitor, 7)}
                current = features[window]
                features[window] = guest | current if first else current | guest
                features.append({"reply": (visitor, 0.5)})
                links = cluster(features, recurrent=True)
                known = {track["a"] for track in links[:3]}
                self.assertEqual(len(known), 1)
                other = {track["b"] for track in links[:3]}
                self.assertEqual(len(other), 1)
                self.assertTrue(known.isdisjoint(other))
                self.assertNotIn(links[window]["temporary"], known | other)
                self.assertEqual(links[-1]["reply"], links[window]["temporary"])

        # The same evidence is sufficient when the regular is absent.
        pair = {"a": (a, 9), "b": (b, 8)}
        links = cluster([pair, pair, {"x": (visitor, 7), "b": (b, 8)}], recurrent=True)
        self.assertEqual(links[-1]["x"], links[0]["a"])

    def test_confirmed_similar_residents_protect_a_less_similar_guest(self):
        a = (np.array([1.0, 0.0]), 9)
        b = (np.array([0.8, 0.6]), 8)
        guest = np.array([0.6, -0.8])
        # A and B repeatedly speak separately at cosine 0.8. C is only
        # 0.6 from A, still above the usual threshold for merging a split.
        for window_count in (2, 3, 6):
            for index in range(window_count):
                for first in (False, True):
                    rows = [{"a": a, "b": b} for _ in range(window_count)]
                    extra = {"x": (guest, 6)}
                    row = rows[index]
                    rows[index] = extra | row if first else row | extra
                    rows.append({"a": (guest, 0.5)})
                    links = cluster(rows, recurrent=True)
                    self.assertEqual(links[index]["x"], links[-1]["a"])
                    for t in ("a", "b"):
                        self.assertEqual(len({u[t] for u in links[:-1]}), 1)
                    self.assertEqual(len(set(links[index].values())), 3)

        # A return in the absence of the usual speaker must still match.
        pair = {"a": a, "b": b}
        links = cluster([pair, pair, {"x": (guest, 6), "b": b}], recurrent=True)
        self.assertEqual(links[2]["x"], links[0]["a"])

    def test_short_return_confirms_one_long_guest_turn(self):
        # The two resident samples score 0.54 against the guest, yet
        # their normalized mean scores 0.60. The second guest turn is
        # independently distinctive but too short to be an anchor.
        a, b, c, d = np.eye(4)
        first, second = (0.9 * a + sign * np.sqrt(0.19) * b for sign in (1, -1))
        guest = 0.6 * a + 0.8 * d
        for seconds in (2.0, 3.5, 4.9):
            x = {"a": (first, 7), "b": (c, 8), "g": (guest, 5)}
            y = {"b": (guest, seconds), "a": (c, 8), "g": (second, 7)}
            for reverse in (False, True):
                left, right = cluster([y, x] if reverse else [x, y], recurrent=True)
                if reverse:
                    left, right = right, left
                self.assertEqual(len(set(left.values())), 3)
                self.assertEqual(left["g"], right["b"])
                self.assertEqual(left["b"], right["a"])
                self.assertEqual(left["a"], right["g"])
        # A single recurring resident can also have a short-lived guest.
        left, right = cluster(
            [
                {"a": (first, 7), "g": (guest, 6)},
                {"b": (guest, 3), "a": (second, 7)},
            ],
            recurrent=True,
        )
        self.assertNotEqual(left["a"], left["g"])
        self.assertEqual(left["g"], right["b"])
        self.assertEqual(left["a"], right["a"])

    def test_guest_confirmation_needs_a_distinct_independent_reply(self):
        a, b, c, d = np.eye(4)
        first, second = (0.9 * a + sign * np.sqrt(0.19) * b for sign in (1, -1))
        guest = 0.6 * a + 0.8 * d
        x = {"a": (first, 7), "b": (c, 8), "g": (guest, 6)}
        y = {"a": (second, 7), "b": (c, 8)}
        for where, reply, seconds in [
            (0, guest, 3),  # two local labels in a single window
            (1, guest, 1.9),
            (1, a, 3),  # a returning resident
            (1, (guest + c) / np.sqrt(2), 3),  # tied with another resident
            (1, b, 3),  # no match
        ]:
            rows = [x.copy(), y.copy()]
            rows[where]["short"] = reply, seconds
            links = cluster(rows, recurrent=True)
            self.assertEqual(links[0]["g"], links[0]["a"])
            self.assertEqual(len({v for row in links for v in row.values()}), 2)

    def test_no_extra_identity_for_a_tied_or_strong_split(self):
        pair = {"a": (np.array([1.0, 0.0]), 9), "b": (np.array([0.8, 0.6]), 8)}
        for similarity in (0.8, 0.99, 1.0):
            extra = np.array([similarity, -np.sqrt(1 - similarity**2)])
            split = pair | {"x": (extra, 6)}
            links = cluster([pair, split, pair], recurrent=True)
            self.assertEqual(links[1]["x"], links[0]["a"])
            self.assertNotEqual(links[0]["a"], links[0]["b"])

    def test_multiple_guest_claims_do_not_pick_the_first_window(self):
        a, b, c = np.eye(3)
        pair = {"a": (a, 9), "b": (0.8 * a + 0.6 * b, 8)}
        first = pair | {"p": (0.6 * a - 0.8 * b, 6)}
        other = pair | {"q": (0.6 * a + 0.8 * c, 6)}
        for rows in ([first, other, pair], [other, pair, first]):
            links = cluster(rows, recurrent=True)
            for row in links:
                self.assertEqual(len(set(row.values())), 2)
                self.assertEqual(row.get("p", row["a"]), row["a"])
                self.assertEqual(row.get("q", row["a"]), row["a"])
        # Repeated evidence for the same guest is independent of that rule.
        links = cluster([first, pair, first], recurrent=True)
        self.assertEqual(links[0]["p"], links[2]["p"])
        self.assertNotIn(links[0]["p"], links[1].values())

    def test_strong_local_match_can_reunite_an_isolated_split(self):
        a = (np.array([1.0, 0.0]), 8)
        # A local split after a microphone change. The two local clips
        # agree at 0.78 even though the final one scores 0.52 globally.
        local = (np.array([np.sqrt(0.75), -0.5]), 8)
        extra = (np.array([0.37, -np.sqrt(1 - 0.37**2)]), 8)
        windows = [{"a": a}, {"a": a}, {"first": local, "second": extra}]
        separate = cluster(windows)
        self.assertNotEqual(separate[-1]["first"], separate[-1]["second"])
        links = cluster(windows, recurrent=True)
        self.assertEqual(set(links[-1].values()), {links[0]["a"]})

    def test_brief_response_can_precede_the_first_reliable_window(self):
        # A 1.5 s answer cannot seed the greedy matcher, even when the
        # independent follow-up would have been an unambiguous match.
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.25, np.sqrt(1 - 0.25**2), 0.0])
        c = np.array([0.0, 0.0, 1.0])
        first = {"a": (a, 1.5), "b": (b, 3.2)}
        second = {"a": (b, 3.0), "b": (a, 3.5)}
        original = cluster([first, second])
        self.assertEqual(original[0]["a"], original[0]["b"])
        for extra in (False, True):
            if extra:
                first["c"] = (c, 3.0)
                second["d"] = (c, 3.0)
            for reverse in (False, True):
                rows = [first, {}, second]
                if reverse:
                    rows.reverse()
                links = cluster(rows, recurrent=True)
                x, gap, y = links[::-1] if reverse else links
                self.assertFalse(gap)
                self.assertNotEqual(x["a"], x["b"])
                self.assertEqual(x["a"], y["b"])
                self.assertEqual(x["b"], y["a"])
                if extra:
                    self.assertEqual(x["c"], y["d"])
                    self.assertNotIn(x["c"], (x["a"], x["b"]))

    def test_speakers_can_take_turns_giving_the_short_reply(self):
        x = np.array([1.0, 0.0])
        y = np.array([0.25, np.sqrt(1 - 0.25**2)])
        first = {"reply": (x, 1.5), "main": (y, 3.5)}
        second = {"reply": (y, 1.5), "main": (x, 3.5)}
        for rows in ([first, second], [second, first]):
            a, b = cluster(rows, recurrent=True)
            self.assertNotEqual(a["reply"], a["main"])
            self.assertEqual(a["reply"], b["main"])
            self.assertEqual(a["main"], b["reply"])

    def test_long_resident_cannot_erase_a_returning_brief_reply(self):
        guest, host, other = np.eye(3)
        for seconds in (4.9, 5.0, 30.0):
            first = {"a": (guest, 1.5), "b": (host, seconds)}
            second = {"a": (host, seconds), "b": (guest, 3.5)}
            for extra in (False, True):
                if extra:
                    first["c"] = (other, 12.0)
                    second["d"] = (other, 9.0)
                for rows in ([first, {}, second], [second, {}, first]):
                    left, gap, right = cluster(rows, recurrent=True)
                    self.assertFalse(gap)
                    self.assertEqual(len(set(left.values())), len(left))
                    self.assertEqual(left["a"], right["b"])
                    self.assertEqual(left["b"], right["a"])
                    if extra:
                        self.assertEqual(set(left.values()), set(right.values()))

    def test_weak_or_incomplete_pairs_stay_with_the_resident(self):
        guest, host, other = np.eye(3)
        first = {"a": (guest, 1.5), "b": (host, 10)}
        second = {"a": (host, 10), "b": (guest, 3.5)}
        for row in (
            {"a": (host, 10)},
            {**second, "b": (guest, 3.49)},
            {**second, "b": (other, 4)},
            {**second, "b": (guest * 0.7 + other * np.sqrt(0.51), 4)},
            {**second, "b": (guest * 0.9 + host * np.sqrt(0.19), 4)},
            {**second, "c": (guest, 1.5)},
        ):
            rows = [first, row]
            self.assertEqual(cluster(rows, recurrent=True), cluster(rows))

    def test_padded_exchange_can_use_a_complete_window_as_the_online_seed(self):
        x = np.array([1.0, 0.0, 0.0])
        y = np.array([0.25, np.sqrt(1 - 0.25**2), 0.0])
        z = np.array([0.65, 0.0, np.sqrt(1 - 0.65**2)])
        first = {"short": (x, 1.2), "main": (y, 4.5)}
        second = {"resident": (y, 4.0), "return": (z, 3.75)}
        prepared = {0: first, 40: second}
        chunks = [
            {
                "offset": 0,
                "duration": 40,
                "segments": [
                    {"speaker": "short", "start": 0.5, "end": 1.7},
                    {"speaker": "main", "start": 3, "end": 8.5},
                ],
            },
            {
                "offset": 40,
                "duration": 10,
                "segments": [
                    {"speaker": "resident", "start": 0.5, "end": 4.5},
                    {"speaker": "return", "start": 5, "end": 8.75},
                ],
            },
        ]
        pcm = np.zeros(50 * SR, dtype="<i2")
        for a, b, identity in [
            (0.5, 2, 1),
            (3, 5.5, 2),
            (6, 8.5, 2),
            (40.5, 44.5, 2),
            (45, 48.75, 1),
        ]:
            pcm[round(a * SR) : round(b * SR)] = identity
        cam = CamPlus.__new__(CamPlus)
        cam.encode_speech = lambda p: x if p[0] == 1 else y
        original = cluster([first, second], recurrent=True)
        self.assertEqual(len({v for w in original for v in w.values()}), 1)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "dialog.wav"

            def run(data):
                with wave.open(str(wav), "wb") as stream:
                    stream.setparams((1, 2, SR, 0, "NONE", "NONE"))
                    stream.writeframes(data.tobytes())
                return cam.link(wav, chunks, prepared=prepared)

            a, b = run(pcm)
            self.assertNotEqual(a["short"], a["main"])
            self.assertEqual(a["short"], b["return"])
            self.assertEqual(a["main"], b["resident"])
            # A nonzero sample, two uninterrupted turns, an orphan region,
            # or disagreement at one end must each veto the entire change.
            for start, end, value in [
                (39, 39.01, 1),
                (5.5, 6, 2),
                (9, 9.5, 1),
                (48, 48.75, 0),
                (48.75 - WIN / SR, 46, 2),
                (2, 3, 1),
            ]:
                data = pcm.copy()
                data[round(start * SR) : round(end * SR)] = value
                self.assertEqual(run(data), original, start)
            self.assertEqual(cam.link(wav, chunks, "online", prepared=prepared), original)

    def test_sparse_pairs_keep_valid_numbering_and_use_configured_thresholds(self):
        a, b, c = np.eye(3)
        # Two clear voices already have independent IDs. Keep the order
        # seeded by the first primary speaker, including with silent windows.
        first = {"reply": (a, 1.5), "main": (b, 3.2)}
        last = {"other": (b, 3.0), "return": (a, 3.5)}
        rows = [{}, first, {}, last, {}]
        self.assertEqual(cluster(rows, recurrent=True), cluster(rows))
        b = b * np.sqrt(1 - 0.25**2) + a * 0.25
        first["main"] = b, 3.2
        last["other"] = b, 3.0
        last["return"] = a * 0.8 + c * 0.6, 3.5
        self.assertNotEqual(cluster(rows, recurrent=True), cluster(rows))
        for config in ({"similarity": 0.7}, {"min_seconds": 5.5}):
            self.assertEqual(cluster(rows, recurrent=True, **config), cluster(rows))

    def test_brief_window_proof_requires_complete_independent_pairs(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.25, np.sqrt(1 - 0.25**2), 0.0])
        c = np.array([0.0, 0.0, 1.0])
        first = {"a": (a, 1.5), "b": (b, 3.2)}
        second = {"a": (b, 3.0), "b": (a, 3.5)}
        for rows in (
            [first, {**second, "b": (a, 3.49)}],
            [first, {**second, "a": (b, 1.79)}],
            [first, {"a": (b, 3.0)}, {"b": (a, 3.5)}],
            [{"a": (a, 1.5)}, {"b": (b, 3.2)}, second],
            [first, {**second, "b": (a * 0.7 + c * np.sqrt(0.51), 3.5)}],
            [first, {**second, "b": (b, 3.5)}],
            [first, {**second, "b": (c, 3.5)}],
            [first, {**second, "extra": (c, 5.0)}],
            [first, second, {"late": (a, 1.5)}],
            [{**first, "a": (b, 1.5)}, second],
            [first, {"r": (a, 3.4), "s": (a, 3.4)}],
        ):
            self.assertEqual(cluster(rows, recurrent=True), cluster(rows))

    def test_mutual_matches_preserve_a_short_reply_next_to_a_similar_voice(self):
        # The long voices clear the normal merge threshold. The first
        # reply is too short to participate in the original clustering.
        a, b = np.array([1.0, 0.0]), np.array([0.6, 0.8])
        reply = np.array([0.44, np.sqrt(1 - 0.44**2)])
        first = {"a": (a, 10), "b": (reply, 4.7), "brief": (b, 0.25)}
        second = {"a": (b, 8), "b": (a, 16)}
        overlap = [
            {"speaker": "a", "start": 0.0, "end": 9.0},
            {"speaker": "b", "start": 8.5, "end": 26.0},
        ]
        timing = [{"segments": []}, {"segments": []}, {"segments": overlap}]
        for reverse in (False, True):
            rows = [second, {}, first] if reverse else [first, {}, second]
            result = cluster(
                rows, recurrent=True, chunks=timing[::-1] if reverse else timing
            )
            x, _, y = result[::-1] if reverse else result
            self.assertNotEqual(x["a"], x["b"])
            self.assertEqual(x["a"], y["b"])
            self.assertEqual(x["b"], y["a"])
            self.assertEqual(x["brief"], x["b"])
        # Exactly tied fragments cannot be resolved using label order.
        bisector = a + (b + reply) / np.linalg.norm(b + reply)
        tied = dict(first, brief=(bisector / np.linalg.norm(bisector), 0.25))
        x, _, _ = cluster([tied, {}, second], recurrent=True, chunks=timing)
        self.assertEqual(x["a"], x["b"])
        # A single person taking turns with two erroneous local labels
        # can yield the same vectors. Only substantial overlap corroborates
        # two voices. A timestamp discrepancy of 40 ms is insufficient.
        for start in (8.96, 9.0, 9.5):
            overlap[1]["start"] = start
            x, _, _ = cluster([first, {}, second], recurrent=True, chunks=timing)
            self.assertEqual(x["a"], x["b"])

    def test_pair_review_preserves_uncertain_and_incomplete_groups(self):
        a, b = np.array([1.0, 0.0]), np.array([0.6, 0.8])
        near = np.array([np.sqrt(0.9975), 0.05])
        timing = [
            {"segments": []},
            {
                "segments": [
                    {"speaker": "a", "start": 0.0, "end": 9.0},
                    {"speaker": "b", "start": 8.5, "end": 26.0},
                ]
            },
        ]
        for voice, seconds, rest in [
            (near, 4, {}),  # too similar to separate
            (np.array([0.8, 0.6]), 4, {}),  # one consistent voice split twice
            (b, 1.99, {}),  # a fragment cannot confirm a new voice
            (b, 4, {"other": (a, 3)}),  # competing local split
            (b, 4, {"brief": ((a + b) / np.linalg.norm(a + b), 0.25)}),
        ]:
            rows = [
                {"a": (a, 10), "b": (voice, seconds), **rest},
                {"a": (voice, 8), "b": (a, 16)},
            ]
            linked = cluster(rows, recurrent=True, chunks=timing)
            self.assertEqual(len({v for row in linked for v in row.values()}), 1)
        # Although the pairs are mutual, their variation (.22 + .24)
        # exceeds the closest distance between them (.40).
        x, y, u, v = np.linalg.cholesky(
            [
                [1.0, 0.5, 0.78, 0.6],
                [0.5, 1.0, 0.5, 0.76],
                [0.78, 0.5, 1.0, 0.6],
                [0.6, 0.76, 0.6, 1.0],
            ]
        )
        rows = [{"a": (x, 10), "b": (y, 4)}, {"a": (u, 8), "b": (v, 16)}]
        linked = cluster(rows, recurrent=True, chunks=timing)
        self.assertEqual(len({v for row in linked for v in row.values()}), 1)

    def test_recurring_short_participant_retains_a_distinct_voice(self):
        a, b = np.eye(2)
        guest = 0.45 * a + np.sqrt(1 - 0.45**2) * b
        for seconds in ([4.6, 3.81], [2.5, 2.5], [2.0, 2.0, 2.0]):
            for reverse in (True, False):
                rows = []
                for i, t in enumerate(seconds):
                    x, y = ("y", "x") if (i % 2) ^ reverse else ("x", "y")
                    rows.append(dict(sorted({x: (a, 8), y: (guest, t)}.items())))
                # A later reply may be too short to establish a new voice.
                rows.extend([{}, {"x": (guest, 0.25)}])
                links = cluster(rows, recurrent=True)
                for i, row in enumerate(rows[:-2]):
                    regular, visitor = sorted(row, key=lambda k: -row[k][1])
                    self.assertNotEqual(links[i][regular], links[-1]["x"])
                    self.assertEqual(links[i][visitor], links[-1]["x"])
                self.assertEqual(len({v for r in links for v in r.values()}), 2)

    def test_short_tracks_need_consistent_independent_evidence(self):
        a, b = np.eye(2)
        long = (a, 8)
        short = (b, 4)
        for rows in [
            [{"a": long, "x": short, "y": short}, {"a": long}],  # one window
            [{"a": long, "x": short}, {"a": long}, {"x": short}],  # return
            [{"a": long, "x": (b, 2)}] * 2,  # insufficient total duration
            [{"a": long, "x": (a, 4)}] * 2,  # same voice split twice
            [{"a": long, "x": short}, {"a": long, "y": (-b, 3)}],  # disagree
        ]:
            links = cluster(rows, recurrent=True)
            self.assertEqual(len({v for r in links for v in r.values()}), 1)

    def test_concurrent_short_participants_do_not_chain_through_an_intermediate(self):
        a, b, c = np.eye(3)
        pairs = [{"a": (a, 8), "b": (b, 3), "c": (c, 3)},
                 {"b": (c, 3), "a": (a, 8), "c": (b, 3)}]
        links = cluster(pairs, recurrent=True)
        self.assertEqual(len(set(links[0].values())), 3)
        self.assertEqual(links[0]["b"], links[1]["c"])
        self.assertEqual(links[0]["c"], links[1]["b"])
        # The middle track matches both others, but the two ends disagree.
        chain = [
            {"a": (a, 8), "x": (b * np.cos(t) + c * np.sin(t), 3)}
            for t in np.deg2rad([0, 32, 64])
        ]
        links = cluster(chain, recurrent=True)
        self.assertEqual(len({v for r in links for v in r.values()}), 1)

    def test_quarter_second_reply_keeps_its_voice_across_windows(self):
        class Fake(CamPlus):
            def __init__(self):
                pass

            def encode(self, pcm):
                return np.eye(2)[pcm[0]]

        cam = Fake()
        long = cam.extract(
            np.repeat(np.array([0, 1], dtype="<i2"), 6 * SR),
            [{"speaker": "a", "start": 0, "end": 6},
             {"speaker": "b", "start": 6, "end": 12}],
        )
        reply = {"speaker": "a", "start": 0, "end": 0.25, "text": "好"}
        short = cam.extract(np.ones(SR // 4, dtype="<i2"), [reply])
        self.assertIn("a", short)
        self.assertEqual(short["a"][1], 0.25)
        linked = cluster([long, long, short], recurrent=True)
        self.assertEqual(linked[2]["a"], linked[0]["b"])
        self.assertNotEqual(linked[2]["a"], linked[0]["a"])
        # An incomplete external mapping must never silently credit S01.
        turns, flags = merge([{"offset": 0, "duration": 1, "segments": [reply]}], [{}])
        self.assertEqual(flags["unmatched_segments"], 1)
        self.assertEqual(turns[0]["speaker"], "C0000-a")

    def test_recheck_single_crop_after_an_unambiguous_return(self):
        # Two voices return with the opposite local labels. For one of
        # them the middle three seconds alone are below the cluster cut.
        a, b, resident = np.eye(3)
        other = 0.48 * a + np.sqrt(1 - 0.48**2) * b
        first = {"a": (a, 5.5), "b": (resident, 7)}
        second = {"a": (resident, 7), "b": (other, 5.5)}
        prepared = {0: first, 15: second}
        chunks = []
        for off, guest, host in [(0, "a", "b"), (15, "b", "a")]:
            chunks.append(
                {
                    "offset": off,
                    "duration": 15,
                    "segments": [
                        {"speaker": guest, "start": 0.0, "end": 5.5},
                        {"speaker": host, "start": 7.0, "end": 14.0},
                    ],
                }
            )
        calls = []

        class Fake(CamPlus):
            def __init__(self):
                pass

            def encode(self, pcm):
                calls.append((len(pcm), int(pcm[0])))
                return other

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crops.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, SR, 0, "NONE", ""))
                samples = (np.arange(30 * SR) // 1600).astype("<i2")
                audio.writeframes(samples.tobytes())
            for rows in (chunks, chunks[::-1]):
                calls.clear()
                x, y = Fake().link(path, rows, prepared=prepared)
                self.assertEqual(x["a"], y["b"])
                self.assertEqual(x["b"], y["a"])
                self.assertNotEqual(x["a"], x["b"])
                self.assertCountEqual(calls, [(WIN, v) for v in (0, 24, 150, 174)])
                x, y = Fake().link(path, rows, mode="offline", prepared=prepared)
                self.assertEqual(len(set(x.values()) | set(y.values())), 3)
                self.assertEqual(len(calls), 4)

    def test_single_crop_review_requires_strong_unambiguous_evidence(self):
        from speaker import reconcile_crops

        a, b, host, extra = np.eye(4)
        other = 0.48 * a + np.sqrt(1 - 0.48**2) * b
        guest = 0.48 * a + np.sqrt(1 - 0.48**2) * extra
        left = {"h": (host, 10), "x": (a, 5.5)}
        right = {"h": (host, 10), "y": (other, 5.5)}

        def forbidden(*args):
            self.fail("Ineligible pair triggered extra CAM++ work")

        for rows in (
            [left, dict(right, y=(other, 7))],
            [left, {"y": (other, 5.5)}],
            [dict(left, y=(other, 5.5)), {"h": (host, 10)}],
            [left, right, {"h": (host, 10), "z": (guest, 5.5)}],
            [left, *[right] * 32],
        ):
            cluster(rows, recurrent=True, edges=forbidden)
        # A high peak alone cannot override a weak aggregate.
        x, y = cluster([left, right], recurrent=True, edges=lambda w, k: (a, -a))
        self.assertNotEqual(x["x"], y["y"])
        # The pooled score improves, but no edge pair is strong enough.
        weak = 0.7 * a + np.sqrt(1 - 0.7**2) * b
        x, y = cluster(
            [left, right],
            recurrent=True,
            edges=lambda w, k: (a, a) if not w else (weak, weak),
        )
        self.assertNotEqual(x["x"], y["y"])
        # Check an already split partition. The second member of the
        # returning track must also agree before the IDs can be reunited.
        for contradictory in (False, True):
            items = [
                (w, k, v, duration)
                for w, row in enumerate([left, right, right])
                for k, (v, duration) in row.items()
            ]
            ids = np.array([0, 1, 0, 2, 0, 2])

            def edges(w, k, conflict=contradictory):
                return (other, other) if conflict and w == 2 else (a, a)

            reconcile_crops(items, ids, edges, 0.55, 5.0)
            self.assertEqual(ids[3], ids[5])
            self.assertEqual(ids[1] != ids[3], contradictory)

    def test_isolated_turn_returns_to_a_known_short_speaker(self):
        a, b = np.eye(2)

        class Fake(CamPlus):
            def __init__(self):
                pass

            def encode(self, pcm):
                return b if pcm[0] else a

        def turn(who, start, end):
            return {"speaker": who, "start": start, "end": end, "text": str(start)}

        # Both speakers have long independent samples outside the mixed
        # window. In the middle, B's second turn has been attached to A.
        chunks = [
            [turn("a", 0, 8), turn("b", 9, 17)],
            [turn("x", 0, 8), turn("y", 9, 12), turn("x", 13, 17)],
            [turn("c", 0, 8), turn("d", 9, 17)],
        ]
        chunks = [
            {"offset": i * 18, "duration": 18, "segments": segs}
            for i, segs in enumerate(chunks)
        ]
        prepared = {
            0: {"a": (a, 8), "b": (b, 8)},
            18: {"x": (a, 12), "y": (b, 3)},
            36: {"c": (b, 8), "d": (a, 8)},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "meeting.wav"
            pcm = np.zeros(54 * SR, dtype="<i2")
            pcm[31 * SR : 35 * SR] = 1
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, SR, 0, "NONE", ""))
                out.writeframes(pcm.tobytes())
            links = Fake().link(path, chunks, prepared=prepared)
            turns, flags = merge(chunks, links)
            self.assertEqual(flags["unmatched_segments"], 0)
            self.assertEqual([s["local_speaker"] for s in turns], list("abxyxcd"))
            self.assertEqual([s["start"] for s in turns], [0, 9, 18, 27, 31, 36, 45])
            self.assertEqual(
                [s["speaker"] for s in turns],
                [links[0][s] for s in "ababbba"],
            )
            for seq in (chunks[:2], chunks[::-1], chunks[1:] + chunks[:1]):
                result = Fake().link(path, seq, prepared=prepared)
                local = result[seq.index(chunks[1])]
                self.assertEqual(local.get(2), local["y"] if len(seq) == 3 else None)

    def test_known_turn_requires_unambiguous_independent_support(self):
        from speaker import MAX_TURN_CHECKS, recover_known_turns

        a, b, c = np.eye(3)
        full = {"a": (a, 8), "b": (b, 8)}
        short = {"a": (a, 16), "b": (b, 3)}
        one = {"speaker": "a", "start": 1, "end": 5}
        two = {"speaker": "a", "start": 6, "end": 10}

        def review(rows, segments, phrase=b, budget=1):
            links = [{k: k for k in row} for row in rows]
            chunks = [{"duration": 12, "segments": segments}] * len(rows)
            calls = []

            def encode(w, start, end):
                calls.append((w, start, end))
                return phrase

            recover_known_turns(rows, chunks, links, encode, 0.55, 5)
            self.assertLessEqual(len(calls), budget)
            return [row[i] for row in links for i in row if isinstance(i, int)]

        rows = [short, full, full]
        self.assertEqual(review(rows, [one]), ["b"])
        self.assertFalse(review(rows, [one, two], budget=2))
        interjection = {"speaker": "b", "start": 5.05, "end": 6}
        self.assertFalse(review(rows, [one, interjection], budget=0))
        self.assertFalse(review(rows, [one], 0.4 * a + np.sqrt(0.84) * b))
        self.assertFalse(review([short, full, {"a": (a, 8)}], [one], budget=0))
        self.assertFalse(review([short, full, {"a": (a, 8), "b": (c, 8)}], [one], budget=0))
        self.assertFalse(review([short, full, {**full, "c": (b, 8)}], [one]))
        self.assertFalse(review([{**short, "c": (b, 3)}, full, full], [one]))
        self.assertFalse(review([full] * 2 + [short] * (MAX_TURN_CHECKS + 1),
                                [one], budget=MAX_TURN_CHECKS))

    def test_isolated_reply_recovers_one_turn_inside_a_mixed_label(self):
        a, b = np.eye(2)
        guest = 0.45 * a + np.sqrt(1 - 0.45**2) * b

        class Fake(CamPlus):
            def __init__(self):
                pass

            def encode(self, pcm):
                return guest if pcm[0] else a

        def segment(label, start, end):
            return {"speaker": label, "start": start, "end": end, "text": str(start)}

        # The decoder put the first guest turn on a resident's track.
        # The next window gives the same guest a separate but short label.
        long = segment("a", 0, 7)
        mixed = segment("a", 8, 11)
        reply = segment("b", 8, 11)
        chunks = [
            {"offset": 0, "duration": 12, "segments": [long, mixed]},
            {"offset": 12, "duration": 12, "segments": [long, reply]},
        ]
        prepared = {0: {"a": (a, 10)}, 12: {"a": (a, 7), "b": (guest, 3)}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turns.wav"
            for distinct in (True, False):
                pcm = np.zeros(24 * SR, dtype="<i2")
                if distinct:
                    pcm[8 * SR : 11 * SR] = 1
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, SR, 0, "NONE", ""))
                    audio.writeframes(pcm.tobytes())
                links = Fake().link(path, chunks, prepared=prepared)
                turns, flags = merge(chunks, links)
                self.assertEqual(flags["unmatched_segments"], 0)
                self.assertEqual([s["local_speaker"] for s in turns], list("aaab"))
                self.assertEqual([s["start"] for s in turns], [0, 8, 12, 20])
                self.assertEqual([s["text"] for s in turns], ["0", "8", "0", "8"])
                self.assertEqual(turns[0]["speaker"], turns[2]["speaker"])
                self.assertEqual(turns[1]["speaker"], turns[3]["speaker"])
                self.assertEqual(turns[0]["speaker"] != turns[1]["speaker"], distinct)

    def test_mixed_track_review_rejects_overlap_ambiguity_and_partial_scans(self):
        from speaker import recover_mixed_turn

        a, b = np.eye(2)
        guest = 0.45 * a + np.sqrt(1 - 0.45**2) * b
        first = {"speaker": "a", "start": 0, "end": 7}
        hidden = {"speaker": "a", "start": 8, "end": 11}
        reply = {"speaker": "x", "start": 8, "end": 11}
        other = {"speaker": "a", "start": 12, "end": 15}

        def probe(left, right, duration):
            f = [{"a": (a, duration)}, {"a": (a, 7), "x": (guest, 3)}]
            chunks = [{"segments": z, "duration": 16} for z in [left, right]]
            links = [{"a": "S01"}, {"a": "S01", "x": "S01"}]
            calls = []

            def encode(w, start, stop):
                calls.append((w, start, stop))
                return guest if start > 0 else a

            recover_mixed_turn(f, chunks, links, encode, 0.55, 5)
            self.assertEqual(links, [{"a": "S01"}, {"a": "S01", "x": "S01"}])
            return len(calls)

        pair = [first, hidden]
        voice = [first, reply]
        self.assertEqual(probe(pair, [first, dict(reply, start=6.9)], 10), 0)
        self.assertEqual(probe(pair, voice + [dict(other, speaker="x")], 10), 0)
        self.assertEqual(probe([first, dict(hidden, start=7.02)], voice, 10), 0)
        self.assertEqual(probe(pair + [other], voice, 13), 3)
        with patch("speaker.MAX_TURN_CHECKS", 1):
            self.assertEqual(probe([hidden, other, first], voice, 13), 1)

    def test_parallel_speaker_windows_keep_order(self):
        class Fake(CamPlus):
            def __init__(self):
                pass

            def extract(self, pcm, segments):
                # The first sample encodes which synthetic speaker is active.
                return {segments[0]["speaker"]: (np.eye(2)[pcm[0]], 6)}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "speakers.wav"
            with wave.open(str(src), "wb") as w:
                w.setparams((1, 2, SR, 0, "NONE", ""))
                w.writeframes(
                    np.repeat(np.array([0, 1, 1, 0, 0], dtype="<i2"), SR).tobytes()
                )
            chunks = [
                {"offset": i, "duration": 1, "segments": [{"speaker": "A"}]}
                for i in range(5)
            ]
            baseline = Fake().link(src, chunks, mode="offline")
            self.assertEqual(
                baseline, Fake().link(src, chunks, mode="offline", workers=3)
            )
            self.assertEqual(baseline[0], baseline[4])
            self.assertNotEqual(baseline[0], baseline[1])

            # A worker finishes non-adjacent windows in scheduling order.
            # Reassemble features before any chronological matching.
            cam = Fake()
            early = [chunks[i] for i in (4, 2, 0)]
            ready = dict(zip((4, 2, 0), cam.extract_windows(src, early, 2), strict=True))
            for mode in ("online", "offline", "recurrent"):
                with self.subTest(mode=mode):
                    full = cam.link(src, chunks, mode=mode)
                    with patch.object(cam, "extract", wraps=cam.extract) as extract:
                        self.assertEqual(
                            full,
                            cam.link(src, chunks, mode=mode, workers=3, prepared=ready),
                        )
                        self.assertEqual(extract.call_count, 2)
                    self.assertEqual(set(ready), {4, 2, 0})

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_meeting_comparison_rejects_different_recordings(self):
        from choose_meeting import compare

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "one"), Path(tmp, "two")
            for path, digit in [(a, "a"), (b, "b")]:
                path.mkdir()
                (path / "plan.json").write_text(json.dumps({"audio_sha256": digit * 64}))
                (path / "measurements.jsonl").write_text("")
            with (
                patch("choose_meeting.review", return_value=[]),
                self.assertRaisesRegex(ValueError, "different audio"),
            ):
                compare([a, b], None)

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_strict_meeting_comparison(self):
        from choose_meeting import compare

        score = {
            "integrity": True,
            "count_matches": True,
            "mutual_best_speakers": 2,
            "time_matched_speakers": 2,
            "ref_speakers": 2,
        }
        doc = {
            "profile": {"trace_tokens": True},
            "segments": [{"speaker": "S01"}],
            "windows": [{"offset": 0, "duration": 10, "token_ids": [23, 9]}],
            "timestamp_anomalies": [],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("choose_meeting.review", return_value=[]),
            patch("choose_meeting.evaluate", return_value=score),
            patch("choose_meeting.choose", return_value=None),
        ):
            d = Path(tmp)
            (d / "plan.json").write_text(json.dumps({"audio_sha256": "b" * 64}))
            (d / "measurements.jsonl").write_text(
                "\n".join(json.dumps({"config": "1x8x16", "trial": i}) for i in (1, 2))
            )
            (d / "1x8x16-0.json").write_text(json.dumps(doc))
            trial = d / "1x8x16-1.json"
            trial.write_text(json.dumps(doc))
            self.assertTrue(compare([d], None, require_identical=True)["identical_outputs"])
            score["count_matches"] = False
            with self.assertRaisesRegex(ValueError, "speaker"):
                compare([d], None, require_identical=True)
            score["count_matches"] = True
            for change in (
                {"profile": {"trace_tokens": False}},
                {"windows": [dict(doc["windows"][0], token_ids=[23, 10])]},
                {"segments": [{"speaker": "S02"}]},
                {"timestamp_anomalies": [{"end": 10.2}]},
            ):
                trial.write_text(json.dumps(dict(doc, **change)))
                with self.assertRaises(ValueError):
                    compare([d], None, require_identical=True)

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_meeting_selection_checks_all_repeats_and_speaker_counts(self):
        from choose_meeting import choose

        base = {
            "audio_s": 720, "annotated_s": 710, "units": 1200, "input_group": 1,
            "config": "2x4x8", "chunk_seconds": 30, "edits": 20, "speaker_edits": 24,
            "der_error_s": 12, "outer_wall_s": 100, "count_matches": True, "integrity": True,
            "time_matched_speakers": 3, "ref_speakers": 3,
        }
        better = dict(base, input_group=2, chunk_seconds=60, edits=16, outer_wall_s=120)
        self.assertEqual(choose([base, better])["chunk_seconds"], 60)
        equal = dict(base, input_group=3, outer_wall_s=99)
        self.assertEqual(choose([base, equal])["input_group"], 3)
        for key in ("speaker_edits", "der_error_s"):
            slower = dict(base, input_group=4, **{key: base[key] - 1})
            self.assertEqual(choose([slower, equal])["input_group"], 4)
        self.assertEqual(choose([base, better, dict(better, edits=21)])["input_group"], 1)
        for key in ("count_matches", "integrity"):
            failed = dict(better, **{key: False})
            self.assertIsNone(choose([better, failed]))
            self.assertEqual(choose([base, better, failed])["input_group"], 1)
        split = dict(better, time_matched_speakers=2)
        self.assertIsNone(choose([split]))
        self.assertEqual(choose([base, split])["input_group"], 1)
        with self.assertRaises(ValueError):
            choose([base, dict(better, audio_s=820)])

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_meeting_selection_checks_unannotated_tail_and_raw_counts(self):
        from choose_meeting import evaluate

        profile = {
            "audio_s": 3, "chunk_seconds": 3, "chunks": 1, "complete_eos": 1, "segments": 2,
            "generated": 10, "output_speakers": 2, "speaker_link": "test.onnx", "bad_timestamps": 0,
            "dropped_segments": 0, "unmatched_segments": 0, "empty_chunks": 0,
        }
        seg = {"start": 0, "end": 1, "speaker": "A", "text": "word", "local_speaker": "A", "chunk": 0}
        segments = [seg, dict(seg, start=2, end=3, speaker="B", local_speaker="B")]
        doc = {
            "audio_seconds": 3, "segments": segments, "timestamp_anomalies": [], "profile": profile,
            "windows": [{"offset": 0, "duration": 3, "generated": 10}],
        }
        row = dict(profile, outer_wall_s=0.8, segments_sha256=hashlib.sha256(
            json.dumps(segments, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            grid = Path(tmp, "sample.TextGrid")
            grid.write_text(
                'xmax = 2\nitem []:\n    item [1]:\n        name = "a"\n'
                '        xmin = 0\n        xmax = 1\n        text = "word"\n'
            )
            actual = evaluate(doc, row, grid)
            self.assertEqual(actual["output_speakers"], 2)
            self.assertEqual(actual["cer"], 0)
            self.assertFalse(actual["count_matches"])
            self.assertTrue(actual["integrity"])
            with self.assertRaises(ValueError):
                evaluate(doc, dict(row, output_speakers=1), grid)
            with self.assertRaises(ValueError):
                evaluate(doc, dict(row, speaker_link=""), grid)
            second = dict(segments[1], chunk=1)
            changed = [seg, second]
            changed_row = dict(row, segments_sha256=hashlib.sha256(
                json.dumps(changed, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest())
            self.assertFalse(evaluate(dict(doc, segments=changed), changed_row, grid)["integrity"])

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_textgrid_quotes_and_clipping(self):
        from score import read_reference

        with tempfile.TemporaryDirectory() as work:
            path = Path(work, "example.TextGrid")
            path.write_text(
                'item []:\n    item [1]:\n        name = "S""1"\n'
                '        xmin = 0\n        xmax = 1\n        text = ""\n'
                '        xmin = 1\n        xmax = 2\n        text = """Start"" middle ""end"""\n'
                '        xmin = 2\n        xmax = 3\n        text = "next"\n'
            )
            self.assertEqual(
                read_reference(path, 1.5),
                [
                    {
                        "speaker": 'S"1',
                        "start": 1.0,
                        "end": 1.5,
                        "text": '"Start" middle "end"',
                    }
                ],
            )
            self.assertEqual(len(read_reference(path, 3)), 2)

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_scores_overlap_and_missing_speaker(self):
        from score import rates, score

        ref = [
            {"start": 0, "end": 2, "speaker": "A", "text": "甲A"},
            {"start": 1, "end": 3, "speaker": "B", "text": "乙"},
        ]
        renamed = [dict(ref[0], speaker="Y"), dict(ref[1], speaker="X")]
        ok = score(ref, renamed)
        self.assertEqual(ok["time_matched_speakers"], 2)
        self.assertEqual(ok["mutual_best_speakers"], 2)
        self.assertEqual(ok["min_speaker_recall_pct"], 100)
        split = [dict(renamed[0], end=0.5), dict(renamed[1], start=0.5, end=1)]
        wrong = score(ref, split)
        self.assertEqual(wrong["ref_speakers"], wrong["hyp_speakers"])
        self.assertEqual(wrong["time_matched_speakers"], 1)
        self.assertEqual(wrong["min_speaker_recall_pct"], 0)
        self.assertEqual(wrong["mutual_best_speakers"], 0)
        self.assertEqual(score(ref, [])["time_matched_speakers"], 0)
        # Simultaneous annotations for a single voice count only once.
        partial = score(ref + [ref[1]], [renamed[0], dict(renamed[1], start=2)])
        self.assertEqual(partial["time_matched_speakers"], 2)
        self.assertEqual(partial["min_speaker_recall_pct"], 50)
        self.assertEqual(partial["mutual_best_speakers"], 1)
        self.assertEqual(rates([score(ref, renamed)]), {"cer": 0, "cpcer": 0, "der": 0})
        self.assertEqual(
            rates([score(ref, renamed[:1])]),
            {"cer": 33.333, "cpcer": 33.333, "der": 50},
        )
        self.assertEqual(
            rates([score(ref, [])]), {"cer": 100, "cpcer": 100, "der": 100}
        )
        merged = [dict(s, speaker="A") for s in ref]
        self.assertGreater(rates([score(ref, merged)])["cpcer"], 0)
        self.assertEqual(rates([score(ref, merged)])["cer"], 0)

    @unittest.skipUnless(
        find_spec("rapidfuzz") and find_spec("scipy"), "Scoring extras required"
    )
    def test_speaker_error_components(self):
        from speaker_errors import breakdown

        ref = [
            {"start": 0, "end": 2, "speaker": "A"},
            {"start": 1, "end": 3, "speaker": "B"},
        ]
        a = dict(ref[0], chunk=0, local_speaker=1, speaker="S1")
        b = dict(ref[1], chunk=0, local_speaker=2, speaker="S2")
        # Overlapping segments of the same person count only once.
        correct = breakdown(ref, [a, b, dict(a, start=1)])
        self.assertEqual(correct["speech_s"], 4)
        self.assertEqual(correct["overlap_s"], 1)
        self.assertEqual(correct["overlap_speaker_s"], 2)
        self.assertEqual(correct["hyp_overlap_s"], 1)
        self.assertEqual(correct["shared_overlap_s"], 1)
        self.assertEqual(correct["der_error_s"], 0)

        missing = breakdown(ref, [a])
        self.assertEqual(missing["local_missed_s"], 2)
        self.assertEqual(missing["local_missed_during_overlap_s"], 1)
        self.assertEqual(missing["missed_s"], 2)
        self.assertEqual(missing["der_error_s"], 2)
        self.assertEqual(breakdown(ref, [])["missed_s"], 4)

        merged = breakdown(ref, [a, dict(b, speaker="S1", end=4)])
        self.assertEqual(merged["local_missed_s"], 0)
        self.assertEqual(merged["hyp_overlap_s"], 0)
        self.assertEqual(merged["shared_overlap_s"], 0)
        shifted = breakdown(ref, [a, dict(b, start=0, end=1.5)])
        self.assertEqual(shifted["hyp_overlap_s"], 1.5)
        self.assertEqual(shifted["shared_overlap_s"], 0.5)
        self.assertEqual(merged["missed_s"], 1)
        self.assertEqual(merged["false_alarm_s"], 1)
        self.assertEqual(merged["confusion_s"], 1)
        self.assertEqual(merged["der_error_s"], 3)

        with self.assertRaisesRegex(ValueError, "multiple output speakers"):
            breakdown(ref, [a, dict(b, local_speaker=1)])
        with self.assertRaisesRegex(ValueError, "speech interval"):
            breakdown(ref, [dict(a, end=float("inf"))])
        with self.assertRaisesRegex(ValueError, "nonempty reference"):
            breakdown([], [a])
        other_chunk = dict(b, chunk=1, local_speaker=1, start=2)
        self.assertEqual(breakdown(ref, [a, other_chunk])["missed_s"], 1)


if __name__ == "__main__":
    unittest.main()
