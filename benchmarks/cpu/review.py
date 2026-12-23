"""Audit a sweep locally. Export timing and integrity counts without speech data."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path


def token_digest(windows):
    """Digest raw IDs in window order before parsing or speaker linking."""
    ids = [w["token_ids"] for w in windows]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def audit(meeting, measurement):
    """Check the output against its measurement, then summarize timeline gaps."""
    segments = meeting["segments"]
    windows = meeting["windows"]
    duration = measurement["audio_s"]
    size = measurement["chunk_seconds"]
    if not (math.isfinite(duration) and duration > 0 and size > 0):
        raise ValueError("Invalid audio duration or window size")
    if not (
        len(windows)
        == measurement["chunks"]
        == measurement["complete_eos"]
        == math.ceil(duration / size)
    ):
        raise ValueError("Incomplete set of windows")
    for index, window in enumerate(windows):
        start = size * index
        if not (
            math.isclose(window["offset"], start, abs_tol=1e-5)
            and math.isclose(
                window["duration"], min(size, duration - start), abs_tol=1e-4
            )
        ):
            raise ValueError("Duplicate, missing or misplaced window")
    digest = hashlib.sha256(
        json.dumps(segments, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        not segments
        or len(segments) != measurement["segments"]
        or digest != measurement["segments_sha256"]
        or sum(w["generated"] for w in windows) != measurement["generated"]
    ):
        raise ValueError("Output does not match measurement")
    profile, runs = meeting.get("profile", {}), meeting.get("runs", [])
    for key in ("format_draft", "separate_draft_kv", "trace_tokens", "huge_kv", "max_new"):
        if measurement.get(key) != profile.get(key):
            raise ValueError("Inconsistent draft configuration")
    huge = bool(profile.get("huge_kv"))
    if huge and (
        not all(profile.get(k) for k in ("paired_gqa", "static_kv", "amx_prefill_attn"))
        or profile.get("vnni_gqa")
    ):
        raise ValueError("Incompatible huge KV configuration")
    for run in runs:
        advised = run.get("kv_advised_bytes")
        if (not huge and advised is not None) or (
            huge and (type(advised) is not int or advised < 0 or advised % (2 << 20))
        ):
            raise ValueError("Invalid KV huge page hint")
        if any(k in run for k in ("kv_initial_stride", "kv_reserved_stride", "kv_expanded")):
            initial, reserved = run.get("kv_initial_stride"), run.get("kv_reserved_stride")
            expanded = run.get("kv_expanded")
            if huge and profile.get("format_draft"):
                prompt = 128 + 14 * size
                budget = profile.get("max_new")
                if not (
                    type(budget) is int and budget > 0
                    and type(initial) is type(reserved) is int
                    and prompt <= initial <= reserved and initial % 256 == 0
                    and reserved == (prompt + budget + 255) // 256 * 256
                    and type(expanded) is bool and (not expanded or initial < reserved)
                ):
                    raise ValueError("Invalid verification KV stride")
            elif initial is not None or reserved is not None or expanded is not False:
                raise ValueError("Unexpected verification KV stride")
    if profile.get("trace_tokens"):
        for window in windows:
            ids = window.get("token_ids")
            if not isinstance(ids, list) or len(ids) != window["generated"] or any(
                type(token) is not int or token < 0 for token in ids
            ):
                raise ValueError("Incomplete token trace")
        if "raw_tokens_sha256" in measurement and token_digest(windows) != measurement["raw_tokens_sha256"]:
            raise ValueError("Token trace differs from measurement")
    elif "raw_tokens_sha256" in measurement or any("token_ids" in window for window in windows):
        raise ValueError("Unexpected token trace")
    evaluated = measurement["generated"]
    draft = profile.get("format_draft")
    if not draft and profile.get("separate_draft_kv"):
        raise ValueError("Separate KV scans need format verification")
    if draft:
        if (
            not all(profile.get(k) for k in ("paired_gqa", "vnni_decode", "static_kv"))
            or profile.get("vnni_gqa")
            or draft not in ("tags", "time")
        ):
            raise ValueError("Incompatible verification layout")
        generated = {w["offset"]: w["generated"] for w in windows}
        for run in runs:
            outputs = 0
            for offset in run["input_offsets_s"]:
                if offset not in generated:
                    raise ValueError("Unknown or repeated verification window")
                outputs += generated.pop(offset)
            proposed = run["draft_proposed"]
            accepted = run["draft_accepted"]
            groups = run["verify_groups"]
            rows = run["verify_rows"]
            steps = run.get("decode_steps")
            slots = run.get("slots")
            if (
                any(type(v) is not int for v in (accepted, proposed, groups, rows, steps, slots))
                or slots < 1
                or not (0 <= steps <= groups <= steps * slots)
                or rows > steps * 32
                or not math.isclose(
                    run.get("mean_active_slots", -1), groups / steps if steps else 0, abs_tol=0.000051
                )
                or not (0 <= accepted <= proposed <= 3 * groups)
                or groups + proposed != rows
                or outputs != groups + accepted
                or run["shared_draft_kv"] != (not profile["separate_draft_kv"])
                or run["gqa_pairs"] != rows * 224 or run["vnni_rows"] != rows * 113
            ):
                raise ValueError("Inconsistent verification counters")
            evaluated += proposed - accepted
        if generated:
            raise ValueError("Missing verification windows")
    elif any("verify_rows" in run for run in runs):
        raise ValueError("Unexpected verification counters")
    paired = bool(measurement.get("paired_gqa"))
    if (
        paired != bool(meeting.get("profile", {}).get("paired_gqa"))
        or (paired and measurement.get("kv") != "f16")
        or sum(r.get("gqa_pairs", 0) for r in meeting.get("runs", []))
        != (evaluated * 28 * 8 if paired else 0)
    ):
        raise ValueError("Inconsistent paired GQA execution")
    vnni = bool(measurement.get("vnni_decode"))
    if (
        vnni != bool(meeting.get("profile", {}).get("vnni_decode"))
        or sum(r.get("vnni_rows", 0) for r in meeting.get("runs", []))
        != (evaluated * 113 if vnni else 0)
    ):
        raise ValueError("Inconsistent VNNI decode execution")
    compact = bool(measurement.get("vnni_gqa"))
    if (
        compact != bool(profile.get("vnni_gqa"))
        or (compact and not paired)
        or sum(len(r.get("vnni_gqa_prompt_lengths", [])) for r in runs)
        != (len(windows) if compact else 0)
    ):
        raise ValueError("Inconsistent VNNI GQA configuration")
    for run in runs:
        prompts = run.get("vnni_gqa_prompt_lengths", [])
        if (
            any(type(n) is not int or n <= 0 for n in prompts)
            or (compact and len(prompts) != len(run["input_offsets_s"]))
            or run.get("vnni_gqa_pairs", 0) != (run["gqa_pairs"] if compact else 0)
            or run.get("vnni_gqa_prompt_pairs", 0) != sum(prompts) * 28 * 8
            or (compact and measurement.get("amx_prefill_attn")
                and prompts != run.get("amx_prefill_prompt_lengths"))
        ):
            raise ValueError("Inconsistent VNNI GQA execution")
    gelu = bool(measurement.get("simd_gelu"))
    frames = sum(math.ceil(w["duration"] / 30) for w in windows) * 1500
    mel = bool(measurement.get("simd_mel"))
    if (
        mel != bool(profile.get("simd_mel"))
        or sum(r.get("simd_mel_frames", 0) for r in runs) != (frames * 2 if mel else 0)
    ):
        raise ValueError("Inconsistent SIMD Mel execution")
    if (
        gelu != bool(profile.get("simd_gelu"))
        or sum(r.get("simd_gelu_rows", 0) for r in runs) != (frames * 24 if gelu else 0)
    ):
        raise ValueError("Inconsistent SIMD GELU execution")
    causal = bool(measurement.get("amx_prefill_attn"))
    block = measurement.get("prefill", 0)
    if (
        causal != bool(profile.get("amx_prefill_attn"))
        or (causal and (measurement.get("kv") != "f16" or block <= 0))
        or sum(len(r.get("amx_prefill_prompt_lengths", [])) for r in runs)
        != (len(windows) if causal else 0)
    ):
        raise ValueError("Inconsistent AMX prefill attention configuration")
    for run in runs:
        lengths = run.get("amx_prefill_prompt_lengths", [])
        if (
            any(type(n) is not int or n <= 0 for n in lengths)
            or (causal and len(lengths) != len(run["input_offsets_s"]))
            or run.get("amx_prefill_attention_heads", 0)
            != 28 * 16 * sum(math.ceil(n / block) for n in lengths)
            or run.get("amx_prefill_attention_rows", 0) != 28 * 16 * sum(lengths)
        ):
            raise ValueError("Inconsistent AMX prefill attention execution")
    # A single large error at a cut is more concerning than a few frame
    # rounding errors. Use original times here, before the merge clipped them.
    overshoot = None
    if "timestamp_anomalies" in meeting:
        anomalies = meeting["timestamp_anomalies"]
        if (
            len(anomalies) != measurement["bad_timestamps"]
            or sum(w["action"] == "dropped" for w in anomalies)
            != measurement["dropped_segments"]
        ):
            raise ValueError("Inconsistent anomaly counts")
        overshoot = 0.0
        for warning in anomalies:
            i = warning["chunk"]
            if not 0 <= i < len(windows):
                raise ValueError("Unknown window in timestamp anomaly")
            a, b = warning["original_start"], warning["original_end"]
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("Invalid original timestamp")
            overshoot = max(overshoot, -min(a, b), max(a, b) - windows[i]["duration"])
    covered = end = gap = 0.0
    for seg in sorted(segments, key=lambda s: s["start"]):
        a, b = seg["start"], seg["end"]
        if not 0 <= a < b <= duration + 1e-5:
            raise ValueError("Segment outside the audio timeline")
        gap = max(gap, a - end)
        covered += max(0.0, b - max(a, end))
        end = max(end, b)
    lengths = (
        sum(1 for _ in group)
        for key, group in itertools.groupby(s["text"].strip() for s in segments)
        if key
    )
    return {
        "last_end_s": end,
        "union_s": round(covered, 4),
        "largest_gap_s": round(max(gap, duration - end), 4),
        "timestamp_overshoot_s": round(overshoot, 4) if overshoot is not None else None,
        "longest_exact_repeat": max(lengths, default=0),
        "max_window_tokens": max(w["generated"] for w in windows),
    }


def machine(host):
    """Separate the guest topology from a quota on a larger machine."""
    cpus, memory = [], []
    for limit in host.get("cgroup_v2_limits", []):
        cpu = (limit.get("cpu.max") or "").split()
        if len(cpu) == 2 and cpu[0].isdecimal() and int(cpu[1]) > 0:
            cpus.append(int(cpu[0]) / int(cpu[1]))
        mem = limit.get("memory.max") or ""
        if mem.isdecimal():
            memory.append(round(int(mem) / 2**30, 3))
    total = re.search(r"MemTotal:\s+(\d+)\s+kB", host.get("memtotal") or "")
    x86 = host["architecture"].lower() in ("x86_64", "amd64")
    if host.get("translated_test"):
        source = "translation"
    elif not x86 or not host["platform"].startswith("Linux"):
        source = "other_platform"
    elif host.get("translated_test") is None:
        source = "unverified"
    elif host["logical_cpus"] != 8:
        source = "x86_other_size"
    else:
        source = "x86_8_logical"
    return {
        "environment": source,
        "guest_cpus": host.get("logical_cpus"),
        "allowed_cpus": len(host.get("allowed_cpus", [])) or None,
        "quota_cpus": min(cpus, default=None),
        "guest_gib": round(int(total[1]) / 2**20, 2) if total else None,
        "cgroup_limit_gib": min(memory, default=None),
        **{
            flag: flag in host["isa"] if "isa" in host else None
            for flag in ("avx2", "avx512_vnni", "avx512_bf16", "amx_int8")
        },
    }


def review(folder, number):
    base = folder / "bench" if (folder / "bench").is_dir() else folder
    plan = json.loads((base / "plan.json").read_text())
    samples = {}
    for line in (base / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        name, trial = row["config"], row["trial"]
        if (
            not re.fullmatch(r"[1-9]\d*x[1-9]\d*x(?:[1-9]|1[0-6])", name)
            or type(trial) is not int
        ):
            raise ValueError("Invalid run identifier")
        if trial not in range(1, plan["repeats"] + 1) or (name, trial) in samples:
            raise ValueError("Unexpected or duplicate measurement")
        doc = json.loads((base / f"{name}-{trial - 1}.json").read_text())
        row.update(audit(doc, row))
        if not 0 < row["outer_wall_s"] < math.inf:
            raise ValueError("Invalid measurement time")
        samples[name, trial] = row
    names = set(plan["commands"])
    if not names or set(samples) != set(
        itertools.product(names, range(1, plan["repeats"] + 1))
    ):
        raise ValueError("Incomplete or extra measurements")
    for name in sorted(names):
        rows = [samples[name, i] for i in range(1, plan["repeats"] + 1)]
        first = rows[0]
        duration = first["audio_s"]
        keys = (
            "audio_s",
            "speaker_link",
            "schedule",
            "chunk_seconds",
            "max_new",
            "kv",
            "static_kv",
            "huge_kv",
            "paired_gqa",
            "vnni_gqa",
            "vnni_decode",
            "format_draft",
            "separate_draft_kv",
            "trace_tokens",
            "group_chunks",
            "int8_encoder",
            "head_attn",
            "amx",
            "amx_encoder",
            "amx_prefill",
            "amx_attn",
            "amx_prefill_attn",
            "simd_mel",
            "simd_gelu",
            "simulate_amx",
            "repack",
            "prefill",
            "bwin",
            "link_mode",
            "cam_workers",
            "cam_threads",
        )
        if any(r.get(k) != first.get(k) for r in rows for k in keys):
            raise ValueError("Mixed durations or configurations")
        times = [r["outer_wall_s"] for r in rows]
        limit = plan["target_min"] * duration / 60
        median = statistics.median(times)
        env = machine(plan["host"])
        if first.get("simulate_amx"):
            env["environment"] = "tile_simulation"
        simulated = env["environment"] in ("translation", "tile_simulation")
        result = {
            "input_group": number,
            "config": name,
            **env,
            "pin_groups": len(plan["pin_groups"]) or None,
            "target_minutes_per_hour": plan["target_min"],
            "audio_s": duration,
            "full_3600s_with_speakers": bool(first["speaker_link"])
            and abs(duration - 3600) < 1e-5,
            "trials": len(times),
            "median_s": median,
            "max_s": max(times),
            "time_margin_s": None if simulated else round(limit - max(times), 4),
            "rtf": None if simulated else round(median / duration, 6),
            "unique_outputs": len({r["segments_sha256"] for r in rows}),
            "unique_token_traces": len({r["raw_tokens_sha256"] for r in rows})
            if all("raw_tokens_sha256" in r for r in rows) else None,
            "min_last_end_s": min(r["last_end_s"] for r in rows),
            "min_union_s": min(r["union_s"] for r in rows),
            "min_speakers": min(r["output_speakers"] or 0 for r in rows),
            **{k: first.get(k) for k in keys if k not in ("audio_s", "speaker_link")},
        }
        for key in (
            "generated",
            "max_window_tokens",
            "empty_chunks",
            "bad_timestamps",
            "timestamp_overshoot_s",
            "dropped_segments",
            "unmatched_segments",
            "largest_gap_s",
            "longest_exact_repeat",
            "output_speakers",
            "sampled_tree_rss_mib",
            "cgroup_lifetime_peak_mib",
            "guest_steal_pct",
            "cgroup_throttled_s",
            "cer",
            "cpcer",
            "der",
        ):
            result["max_" + key.removeprefix("max_")] = max(
                (r[key] for r in rows if r.get(key) is not None), default=None
            )
        # A recent trial with diagnostics cannot vouch for an older repeat
        # that clipped segments without preserving their original timestamps.
        if any(
            r.get("bad_timestamps") != 0 and r["timestamp_overshoot_s"] is None
            for r in rows
        ):
            result["max_timestamp_overshoot_s"] = None
        for key in (
            "encode_s",
            "prefill_s",
            "decode_s",
            "speaker_merge_s",
            "other_s",
            "worker_gap_s",
        ):
            result["median_" + key] = statistics.median(r["stages"][key] for r in rows)
        if any(
            isinstance(value, str) and not re.fullmatch(r"[a-zA-Z0-9_]+", value)
            for value in result.values()
        ):
            raise ValueError("Unexpected text in numerical report")
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", nargs="+", type=Path, help="Sweep outputs in comparison order"
    )
    args = parser.parse_args()
    rows = [r for i, path in enumerate(args.folders, 1) for r in review(path, i)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
