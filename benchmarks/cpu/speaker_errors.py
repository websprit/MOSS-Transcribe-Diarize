"""Split diarization error into missed speech, false alarms and confusion.

Use a run.py meeting and the matching reference. This offline diagnostic never
runs inference or writes utterances, speaker labels or embeddings.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from score import diarization, read_reference


def breakdown(ref, hyp):
    """Count distinct active speakers, including overlapping speech, no collar.

    A link assigns one global label to each (window, local label). With fixed
    segments and no label splitting, that mapping cannot increase the number
    of simultaneously active speakers. Any local deficit must remain a miss.
    """
    events = defaultdict(list)
    mapping = {}

    def interval(segment, track, label):
        a, b = segment["start"], segment["end"]
        if not (0 <= a < b and math.isfinite(b)):
            raise ValueError("Expected a finite, positive speech interval")
        events[a].append((track, label, 1))
        events[b].append((track, label, -1))

    target, local, linked = Counter(), Counter(), Counter()
    for s in ref:
        interval(s, target, s["speaker"])
    for s in hyp:
        key = s["chunk"], s["local_speaker"]
        if mapping.setdefault(key, s["speaker"]) != s["speaker"]:
            raise ValueError("A local speaker maps to multiple output speakers")
        interval(s, local, key)
        interval(s, linked, s["speaker"])

    prev = missed = false_alarm = local_missed = overlap = overlap_missed = 0.0
    hyp_overlap = shared_overlap = overlap_speech = 0.0
    for time, changes in sorted(events.items()):
        dt = time - prev
        deficit = dt * max(0, len(target) - len(local))
        local_missed += deficit
        if len(target) > 1:
            overlap += dt
            overlap_speech += len(target) * dt
            overlap_missed += deficit
        if len(linked) > 1:
            hyp_overlap += dt
            if len(target) > 1:
                shared_overlap += dt
        missed += dt * max(0, len(target) - len(linked))
        false_alarm += dt * max(0, len(linked) - len(target))
        for speakers, key, change in changes:
            speakers[key] += change
            if not speakers[key]:
                del speakers[key]
        prev = time

    # Reuse the same optimal whole-meeting assignment as score.py.
    seconds, error = diarization(ref, hyp)
    if seconds <= 0:
        raise ValueError("A nonempty reference is required")
    result = {
        "speech_s": seconds,
        "overlap_s": overlap,
        "overlap_speaker_s": overlap_speech,
        "hyp_overlap_s": hyp_overlap,
        "shared_overlap_s": shared_overlap,
        "local_missed_s": local_missed,
        "local_missed_during_overlap_s": overlap_missed,
        "missed_s": missed,
        "false_alarm_s": false_alarm,
        "confusion_s": max(0.0, error - missed - false_alarm),
        "der_error_s": error,
    }
    return {k: round(v, 6) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meeting", type=Path)
    parser.add_argument("textgrid", type=Path)
    args = parser.parse_args()
    meeting = json.loads(args.meeting.read_text())
    ref = read_reference(args.textgrid, meeting["audio_seconds"])
    print(json.dumps(breakdown(ref, meeting["segments"]), indent=2))


if __name__ == "__main__":
    main()
