"""Compare completed CPU sweeps for one recording. Never rerun inference.

The TextGrid is only opened after the transcripts and timings have been read.
Output contains experiment indices and aggregate numbers, no speech data.
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from benchmark import MAX_TIMESTAMP_OVERSHOOT_S
from meeting_report import report
from review import audit, review


def evaluate(meeting, measurement, grid):
    """Check what was actually written, including speakers in an unlabeled tail."""
    evidence = audit(meeting, measurement)
    speakers = {s["speaker"] for s in meeting["segments"]}
    profile = meeting["profile"]
    if (
        any(not isinstance(s, str) or not s.strip() for s in speakers)
        or len(speakers) != profile["output_speakers"]
        or profile["output_speakers"] != measurement["output_speakers"]
        or not measurement["speaker_link"]
        or any(
            profile[k] != measurement[k]
            for k in (
                "audio_s", "generated", "complete_eos", "chunks", "chunk_seconds",
                "segments", "speaker_link",
                "unmatched_segments", "dropped_segments", "empty_chunks", "bad_timestamps",
            )
        )
        or profile["audio_s"] != meeting["audio_seconds"]
    ):
        raise ValueError("Inconsistent transcript counters or missing speaker linking")
    result = report(meeting, grid)
    score = result.get("annotated", result["full"])
    correct = len(speakers) == score["ref_speakers"] == score["hyp_speakers"]
    overshoot = evidence["timestamp_overshoot_s"]
    integrity = (
        overshoot is not None
        and overshoot <= MAX_TIMESTAMP_OVERSHOOT_S
        and all(measurement[k] == 0 for k in ("unmatched_segments", "dropped_segments", "empty_chunks"))
        and {s["chunk"] for s in meeting["segments"]} == set(range(profile["chunks"]))
    )
    wall = measurement["outer_wall_s"]
    if not 0 < wall < math.inf:
        raise ValueError("Expected positive measured wall time")
    return {
        "chunk_seconds": measurement["chunk_seconds"],
        "audio_s": result["audio_s"],
        "annotated_s": result["annotated_until_s"],
        "ref_speakers": score["ref_speakers"],
        "output_speakers": len(speakers),
        "count_matches": correct,
        "time_matched_speakers": score["time_matched_speakers"],
        "mutual_best_speakers": score["mutual_best_speakers"],
        "min_speaker_recall_pct": score["min_speaker_recall_pct"],
        "integrity": integrity,
        "units": score["units"],
        "edits": score["edits"],
        "speaker_edits": score["speaker_edits"],
        "cer": score["cer"],
        "cpcer": score["cpcer"],
        "der": score["der"],
        "der_error_s": score["der_error_s"],
        "outer_wall_s": wall,
    }


def choose(rows):
    """Require every repeat to pass. Rank by worst error, then median time."""
    if not rows:
        raise ValueError("No trials to compare")
    if len({(r["audio_s"], r["annotated_s"], r["units"]) for r in rows}) != 1:
        raise ValueError("Compare sweeps of one recording and one reference only")
    groups = {}
    for row in rows:
        groups.setdefault((row["input_group"], row["config"]), []).append(row)
    candidates = []
    for (index, config), group in groups.items():
        if not all(
            t["count_matches"] and t["integrity"] and t["time_matched_speakers"] == t["ref_speakers"]
            for t in group
        ):
            continue
        errors = tuple(max(t[k] for t in group) for k in ("edits", "speaker_edits", "der_error_s"))
        wall = statistics.median(t["outer_wall_s"] for t in group)
        candidates.append((errors, wall, index, config, group[0]["chunk_seconds"]))
    if not candidates:
        return None
    _, wall, index, config, seconds = min(candidates)
    return {"input_group": index, "config": config, "chunk_seconds": seconds, "median_s": wall}


def compare(folders, grid, *, require_identical=False):
    rows = []
    digests = set()
    reference = None
    for index, folder in enumerate(folders, 1):
        # Validate the plan, repeated trials and output digests before ranking.
        if (folder / "bench").is_dir():
            folder = folder / "bench"
        digest = json.loads((folder / "plan.json").read_text()).get("audio_sha256")
        if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid audio digest in sweep plan")
        digests.add(digest)
        if len(digests - {None}) > 1:
            raise ValueError("Cannot compare different audio inputs")
        list(review(folder, index))
        for line in (folder / "measurements.jsonl").read_text().splitlines():
            m = json.loads(line)
            cfg, trial = m["config"], m["trial"]
            doc = json.loads((folder / f"{cfg}-{trial - 1}.json").read_bytes())
            score = evaluate(doc, m, grid)
            if require_identical:
                if digest is None or not doc["profile"].get("trace_tokens"):
                    raise ValueError("Exact comparison needs audio hashes and --trace-tokens on every run")
                if not (
                    score["integrity"] and score["count_matches"]
                    and score["mutual_best_speakers"] == score["time_matched_speakers"]
                    == score["ref_speakers"]
                ):
                    raise ValueError(f"Invalid timeline or speaker count in group {index}, {cfg}, trial {trial}")
                # Check raw greedy outputs as well as the final diarized
                # segments. Different token sequences can parse identically.
                observed = (
                    [(w["offset"], w["duration"], w["token_ids"]) for w in doc["windows"]],
                    doc["segments"],
                    doc["timestamp_anomalies"],
                )
                if reference is None:
                    reference = observed
                elif reference != observed:
                    raise ValueError(f"Output changed in group {index}, {cfg}, trial {trial}")
            rows.append(dict(input_group=index, config=cfg, trial=trial, **score))
    result = {"selected": choose(rows), "audio_digest_verified": None not in digests, "trials": rows}
    if require_identical:
        if len(rows) < 2:
            raise ValueError("Exact comparison needs at least two runs")
        result["identical_outputs"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("textgrid", type=Path)
    parser.add_argument("sweeps", type=Path, nargs="+", help="Directories containing measurements.jsonl")
    parser.add_argument(
        "--require-identical", action="store_true",
        help="Require identical raw token IDs, segments and anomalies, and verify the speaker count against labels.",
    )
    args = parser.parse_args()
    result = compare(args.sweeps, args.textgrid, require_identical=args.require_identical)
    print(json.dumps(result, indent=2, allow_nan=False))
