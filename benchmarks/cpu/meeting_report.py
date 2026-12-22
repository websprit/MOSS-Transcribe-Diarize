"""Numerical diagnostics for one run.py transcript and its TextGrid.

Keep the repository score intact. Separately report any unannotated tail
and the impact of MS-Bench event strings on the word counts.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from score import rates, read_reference, score, tokens
from speaker_errors import breakdown


EVENT = re.compile(
    r"\[(laughs|noise|inaudible(?:\s+(?:\d+:)?\d{1,2}:\d{2}(?:\.\d+)?)?)\]",
    re.IGNORECASE,
)


def lexical_segments(segments):
    """Only remove known event strings, never arbitrary bracketed speech."""
    counts = Counter()

    def replace(match):
        counts[match[1].split()[0].lower()] += 1
        return " "

    return [dict(s, text=EVENT.sub(replace, s["text"])) for s in segments], dict(counts)


def deletion_groups(ref, hyp):
    """Attribute deletions from one minimum-edit alignment to reference turns.

    Reference tokens have no individual timestamps. Mark a whole turn when
    it intersects another speaker. The duration and overlap splits are
    complementary within each pair, but must not be added across pairs.
    """
    turns = sorted(ref, key=lambda s: (s["start"], s["end"]))
    active, overlap = [], set()
    for i, turn in enumerate(turns):
        active = [j for j in active if turns[j]["end"] > turn["start"]]
        for j in active:
            if turn["speaker"] != turns[j]["speaker"]:
                overlap.update((i, j))
        active.append(i)
    words, groups = [], []
    totals, deleted = Counter(), Counter()
    for i, turn in enumerate(turns):
        seq = tokens([turn])[0]
        keys = (
            "short" if turn["end"] - turn["start"] <= 1 else "long",
            "overlap" if i in overlap else "solo",
        )
        words.extend(seq)
        groups.extend([keys] * len(seq))
        for k in keys:
            totals[k] += len(seq)
    for op in Levenshtein.editops(words, tokens(hyp)[0]):
        if op.tag == "delete":
            deleted.update(groups[op.src_pos])
    return {
        k: {"units": n, "deletions": deleted[k], "percent": round(100 * deleted[k] / n, 3)}
        for k, n in totals.items()
        if n
    }


def metrics(ref, hyp):
    row = score(ref, hyp)
    errors = breakdown(ref, hyp)
    if not math.isclose(
        sum(errors[k] for k in ("missed_s", "false_alarm_s", "confusion_s")),
        row["der_error_s"],
        abs_tol=2e-6,
    ):
        raise ValueError("Inconsistent diarization error components")
    edits = Counter(op.tag for op in Levenshtein.editops(tokens(ref)[0], tokens(hyp)[0]))
    if sum(edits.values()) != row["edits"]:
        raise ValueError("Inconsistent transcript edit counts")
    return {
        **row,
        **rates([row]),
        **errors,
        **{op: edits[op] for op in ("insert", "delete", "replace")},
    }


def report(meeting, grid):
    seconds = meeting["audio_seconds"]
    header = grid.read_text(encoding="utf-8").split("item [", 1)[0]
    match = re.search(r"(?m)^\s*xmax\s*=\s*([\d.]+)\s*$", header)
    if not match or not 0 < seconds < math.inf or not 0 < float(match[1]) < math.inf:
        raise ValueError("Expected positive audio and TextGrid durations")
    limit = min(seconds, float(match[1]))
    ref = read_reference(grid, limit)
    hyp = meeting["segments"]
    if any(not 0 <= s["start"] < s["end"] <= seconds + 1e-5 for s in hyp):
        raise ValueError("Invalid segment time")
    result = {
        "audio_s": seconds,
        "annotated_until_s": limit,
        "ref_segments": len(ref),
        "hyp_segments": len(hyp),
        "full": metrics(ref, hyp),
    }
    if limit < seconds:
        # Retain the entire text of a straddling segment. Its words have
        # no independent timestamps. Never change the recorded transcript.
        covered = [dict(s, end=min(limit, s["end"])) for s in hyp if s["start"] < limit]
        result.update(
            unannotated_tail_s=round(seconds - limit, 6),
            tail_segments=len(hyp) - len(covered),
            crossing_segments=sum(s["start"] < limit < s["end"] for s in hyp),
            annotated=metrics(ref, covered),
        )
    reference, events = lexical_segments(ref)
    output, predicted_events = lexical_segments(hyp)
    result["lexical_deletions"] = deletion_groups(reference, output)
    if events and tokens(reference)[0]:
        lexical = score(reference, output)
        result["lexical"] = {
            "ref_events": events,
            "hyp_events": predicted_events,
            "units": lexical["units"],
            "hyp_units": lexical["hyp_units"],
            "edits": lexical["edits"],
            "speaker_edits": lexical["speaker_edits"],
            **{k: v for k, v in rates([lexical]).items() if k != "der"},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meeting", type=Path)
    parser.add_argument("textgrid", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.meeting.read_bytes()), args.textgrid), indent=2))
