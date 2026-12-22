"""Score a meeting transcript against the AISHELL-4 TextGrid, once per meeting."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment


def read_reference(path, limit):
    tiers = re.split(r"\n\s*item \[\d+\]:", Path(path).read_text(encoding="utf-8"))[1:]
    result = []
    for tier in tiers:
        # TextGrid encodes a literal double quote as two double quotes.
        speaker = re.search(r'name\s*=\s*"((?:[^"]|"")*)"', tier)[1].replace('""', '"')
        for a, b, text in re.findall(
            r'xmin\s*=\s*([\d.]+)\s+xmax\s*=\s*([\d.]+)\s+text\s*=\s*"((?:[^"]|"")*)"',
            tier,
        ):
            begin, end = float(a), min(limit, float(b))
            if text.strip() and end > begin:
                result.append(
                    {
                        "start": begin,
                        "end": end,
                        "speaker": speaker,
                        "text": text.replace('""', '"').strip(),
                    }
                )
    if not result:
        raise ValueError("No reference intervals found")
    return result


def tokens(segments):
    flat, grouped = [], defaultdict(list)
    for seg in sorted(segments, key=lambda s: (s["start"], s["end"])):
        seq = re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", seg["text"].lower())
        flat.extend(seq)
        grouped[seg["speaker"]].extend(seq)
    return flat, list(grouped.values())


def speaker_edits(a, b):
    # A missing or extra speaker is paired with an empty sequence.
    n = max(len(a), len(b))
    a = a + [[]] * (n - len(a))
    b = b + [[]] * (n - len(b))
    costs = np.array([[Levenshtein.distance(x, y) for y in b] for x in a])
    return int(costs[linear_sum_assignment(costs)].sum()) if n else 0


def speaker_alignment(ref, hyp):
    """Match speakers by overlap, with no collar or oracle speaker count."""
    events = defaultdict(list)
    ids = [{}, {}]
    for side, segments in enumerate((ref, hyp)):
        for seg in segments:
            key = ids[side].setdefault(seg["speaker"], len(ids[side]))
            events[seg["start"]].append((side, key, 1))
            events[seg["end"]].append((side, key, -1))
    cooccurs = np.zeros((len(ids[0]), len(ids[1])))
    reference_s = np.zeros(len(ids[0]))
    active = [Counter(), Counter()]
    prev = duration = combined = 0
    for time in sorted(events):
        dt = time - prev
        a, b = active
        duration += len(a) * dt
        combined += max(len(a), len(b)) * dt
        for x in a:
            reference_s[x] += dt
            for y in b:
                cooccurs[x, y] += dt
        for side, key, change in events[time]:
            active[side][key] += change
            if active[side][key] == 0:
                del active[side][key]
        prev = time
    rows, columns = linear_sum_assignment(-cooccurs)
    shared = cooccurs[rows, columns]
    # An unmatched reference contributes zero recall. Splitting one voice
    # into multiple labels can otherwise look like a correct speaker count.
    recall = np.zeros_like(reference_s)
    mutual = 0
    for i, j, seconds in zip(rows, columns, shared):
        if seconds <= 0:
            continue
        recall[i] = seconds / reference_s[i]
        # Ties (e.g. two people speaking together for their entire turns)
        # are ambiguous. Do not treat them as independent voice evidence.
        if (
            np.count_nonzero(cooccurs[i, :] >= seconds - 1e-9) == 1
            and np.count_nonzero(cooccurs[:, j] >= seconds - 1e-9) == 1
        ):
            mutual += 1
    return duration, max(0.0, combined - float(shared.sum())), {
        "time_matched_speakers": int(np.count_nonzero(shared > 0)),
        "mutual_best_speakers": mutual,
        "min_speaker_recall_pct": round(100 * float(recall.min()), 3) if recall.size else 0.0,
    }


def diarization(ref, hyp):
    seconds, error, _ = speaker_alignment(ref, hyp)
    return seconds, error


def score(ref, hyp):
    target, speakers = tokens(ref)
    observed, labels = tokens(hyp)
    secs, error, coverage = speaker_alignment(ref, hyp)
    if not target or not secs:
        raise ValueError("A nonempty reference is required")
    return {
        "units": len(target),
        "hyp_units": len(observed),
        "ref_speakers": len(speakers),
        "hyp_speakers": len(labels),
        **coverage,
        "edits": Levenshtein.distance(target, observed),
        "speaker_edits": speaker_edits(speakers, labels),
        "speech_s": round(secs, 6),
        "der_error_s": round(error, 6),
    }


def rates(rows):
    def total(key):
        return sum(r[key] for r in rows)

    return {
        "cer": round(100 * total("edits") / total("units"), 3),
        "cpcer": round(100 * total("speaker_edits") / total("units"), 3),
        "der": round(100 * total("der_error_s") / total("speech_s"), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meeting", type=Path)
    parser.add_argument("textgrid", type=Path)
    args = parser.parse_args()
    result = json.loads(args.meeting.read_text())
    reference = read_reference(args.textgrid, result["audio_seconds"])
    hyp = result["segments"]
    raw = [dict(seg, speaker=seg["local_speaker"]) for seg in hyp]
    for name, segments in (("raw", raw), ("output", hyp)):
        row = score(reference, segments)
        print(json.dumps({"track": name, **row, **rates([row])}))
