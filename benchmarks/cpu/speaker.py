"""CPU speaker linking for MOSS chunks with CAM++.

Each input window has local speaker IDs and relative times. Only use embeddings
from the current recording. Reference transcripts are never used for linking.
"""

from __future__ import annotations

import wave
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.fft import rfft

SR = 16_000
WIN = 299 * 160 + 400
LONG_MATCH = 0.36
SHORT_MATCH = 0.15
PRIMARY_SECONDS = 2.0
MAX_SHORT_CANDIDATES = 3072  # Match the service's quadratic workspace limit.
MAX_TURN_CHECKS = 64  # Only re-encode a bounded set of isolated phrases.
MAX_CROP_ANCHORS = 32  # Two additional CAM++ calls per reviewed anchor.
TURN_LEAD = 0.10
# Maximum cosine loss to reconsider a duplicate, and the minimum lead
# over the next correction. Never force a one-to-one match within a window.
MAX_REASSIGN_LOSS = 0.10
MIN_REASSIGN_LEAD = 0.01


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def mel_bank():
    # Kaldi-style triangles on the mel scale. The scale factor cancels.
    hz = np.arange(257) * SR / 512
    mel = np.log1p(hz / 700)
    centers = np.linspace(np.log1p(20 / 700), np.log1p(7600 / 700), 82)
    distance = (mel[:, None] - centers[None, 1:-1]) / (centers[1] - centers[0])
    return np.maximum(0, 1 - np.abs(distance)).astype(np.float32)


BANK = mel_bank()
POVEY = (np.hanning(400) ** 0.85).astype(np.float32)


def fbank(samples):
    """Input is signed PCM16 in native amplitude units."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160].astype(
        np.float32
    )
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    power = np.abs(rfft(frames * POVEY, n=512, axis=1)) ** 2
    features = np.log(np.maximum(power @ BANK, np.finfo(np.float32).eps))
    features -= features.mean(axis=0, keepdims=True)
    return features[None, None]


def windows(pcm):
    if len(pcm) < WIN:
        yield np.resize(pcm, WIN)
    elif len(pcm) < 2 * WIN:
        begin = (len(pcm) - WIN) // 2
        yield pcm[begin : begin + WIN]
    else:
        step = max(SR, (len(pcm) - WIN) // 6)
        offsets = range(0, len(pcm) - WIN + 1, step)
        chosen = []
        for i in sorted(
            offsets,
            key=lambda o: -np.linalg.norm(pcm[o : o + WIN : 4].astype(np.float32)),
        ):
            if all(abs(i - j) >= WIN // 2 for j in chosen):
                chosen.append(i)
                if len(chosen) == 3:
                    break
        for i in sorted(chosen):
            yield pcm[i : i + WIN]


def clean_audio(pcm, by_speaker, label):
    """Drop overlapping speech, with a small guard on other speakers."""
    # Use sample indices for the guard and the minimum clip length. A
    # repeated timestamp must not add the same speech twice or make a short
    # voice qualify as a long anchor.
    own = []
    for a, b in sorted(by_speaker[label]):
        start, end = round(a * SR), round(b * SR)
        if own and start < own[-1][1]:
            own[-1] = own[-1][0], max(own[-1][1], end)
        else:
            own.append((start, end))
    others = sorted(
        (round(a * SR) - SR // 10, round(b * SR) + SR // 10)
        for k, spans in by_speaker.items()
        if k != label
        for a, b in spans
    )
    pieces = []
    # Sample across the entire window. windows() still selects at most
    # three clips per voice, independent of the duration of the recording.
    for start, end in own:
        for left, right in others:
            if left >= end:
                break
            if left >= start + SR // 4:
                pieces.append(pcm[start:left])
            start = max(start, right)
            if start >= end:
                break
        if end >= start + SR // 4:
            pieces.append(pcm[start:end])
    if sum(map(len, pieces)) < SR // 2:
        a, b = max(reversed(own), key=lambda s: s[1] - s[0])
        return pcm[a:b]
    return np.concatenate(pieces)


def read_chunk(audio, chunk):
    audio.setpos(round(chunk["offset"] * SR))
    return np.frombuffer(audio.readframes(round(chunk["duration"] * SR)), dtype="<i2")


def speaker_spans(pcm, segments):
    spans = defaultdict(list)
    for s in segments:
        a, b = max(s["start"], 0), min(s["end"], len(pcm) / SR)
        if a < b:
            spans[s["speaker"]].append((a, b))
    return spans


class CamPlus:
    def __init__(self, onnx_path: Path, threads: int = 2):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        x = self.session.get_inputs()[0]
        self.name = x.name
        fixed = x.name == "fbank" and list(x.shape) == [1, 1, 300, 80]
        dynamic = x.name == "x" and len(x.shape) == 3 and x.shape[-1] == 80
        if (
            not (fixed or dynamic)
            or x.type != "tensor(float)"
            or self.session.get_outputs()[0].shape[-1] != 192
        ):
            raise ValueError(
                "Expected 192-D CAM++ with x [N,T,80] or fbank [1,1,300,80]"
            )

    def encode(self, pcm):
        features = fbank(pcm)
        if self.name == "x":
            features = features[:, 0]
        return unit(self.session.run(None, {self.name: features})[0][0])

    def encode_speech(self, speech):
        return unit(np.sum([self.encode(w) for w in windows(speech)], axis=0))

    def extract(self, pcm, segments):
        spans = speaker_spans(pcm, segments)
        features = {}
        for label in sorted(spans):
            speech = clean_audio(pcm, spans, label)
            # Even a single quarter-second response can be the only turn
            # of this local speaker. Repeat the PCM only for the encoder.
            # The actual duration below keeps the reply out of the anchors.
            if not len(speech):
                continue
            features[label] = (self.encode_speech(speech), len(speech) / SR)
        return features

    def edge_features(self, wav_path, chunk, label):
        """Read the two ends of a borderline anchor only on a review."""
        with wave.open(str(wav_path), "rb") as audio:
            pcm = read_chunk(audio, chunk)
        speech = clean_audio(pcm, speaker_spans(pcm, chunk["segments"]), label)
        if not WIN < len(speech) < 2 * WIN:
            raise ValueError("CAM++ crop does not match prepared features")
        return self.encode(speech[:WIN]), self.encode(speech[-WIN:])

    def extract_windows(self, wav_path, chunks, workers):
        """Extract independent voice features in the order supplied."""
        result = []
        if workers < 1:
            raise ValueError("At least one feature worker is required")
        # Keep at most one PCM window per worker and restore input order before
        # clustering. All workers use the same CPU-only inference session.
        with wave.open(str(wav_path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                SR,
            ):
                raise ValueError("Expected PCM16 mono at 16 kHz")

            if workers == 1:
                result = [
                    self.extract(read_chunk(audio, c), c["segments"]) for c in chunks
                ]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = deque()
                    for chunk in chunks:
                        if len(pending) >= workers:
                            result.append(pending.popleft().result())
                        pcm = read_chunk(audio, chunk)
                        pending.append(pool.submit(self.extract, pcm, chunk["segments"]))
                    result.extend(job.result() for job in pending)
        return result

    def link(
        self,
        wav_path,
        chunks,
        mode="recurrent",
        similarity=0.55,
        min_seconds=5.0,
        workers=1,
        *,
        prepared=None,
    ):
        """Return one map per window, keyed by the decoder's local labels.

        In recurrent mode, an integer key overrides a single segment by
        its zero-based position. The decoder's original labels stay intact.
        """
        if prepared:
            # Speaker assignment still sees the full recording in original
            # chronological order. Only stateless voice features are reused.
            missing = [c for c in chunks if c["offset"] not in prepared]
            fresh = self.extract_windows(wav_path, missing, workers)
            features = dict(prepared)
            features.update(
                (c["offset"], f) for c, f in zip(missing, fresh, strict=True)
            )
            result = [features[c["offset"]] for c in chunks]
        else:
            result = self.extract_windows(wav_path, chunks, workers)
        if mode == "offline":
            return cluster(result, similarity, min_seconds, chunks=chunks)
        if mode == "recurrent":
            links = cluster(
                result, similarity, min_seconds, recurrent=True, chunks=chunks,
                edges=lambda w, k: self.edge_features(wav_path, chunks[w], k),
            )

            replay_padded(
                wav_path, chunks, result, links, self.encode_speech, similarity, min_seconds,
            )

            def encode_turn(w, a, b):
                with wave.open(str(wav_path), "rb") as audio:
                    audio.setpos(round(chunks[w]["offset"] * SR) + a)
                    pcm = np.frombuffer(audio.readframes(b - a), dtype="<i2")
                if len(pcm) != b - a:
                    raise ValueError("Incomplete CAM++ turn")
                return self.encode_speech(pcm)

            recover_mixed_turn(result, chunks, links, encode_turn, similarity, min_seconds)
            recover_known_turns(result, chunks, links, encode_turn, similarity, min_seconds)
            return links
        if mode != "online":
            raise ValueError("Unknown speaker linking mode")
        tracker = Tracker()
        return [tracker.match(chunk) for chunk in result]


class Tracker:
    """Greedy one-to-one matching followed by a short-speech fallback."""

    def __init__(self):
        self.centers = []
        self.durations = []

    def add(self, embedding, duration):
        self.centers.append(embedding)
        self.durations.append(max(0.5, duration))
        return len(self.centers) - 1

    def match(self, features):
        if not features:
            return {}
        matched = {}
        initial = not self.centers
        if initial:
            primary = [k for k, (_, t) in features.items() if t >= PRIMARY_SECONDS]
            for k in primary or features:
                matched[k] = self.add(*features[k])
        else:
            pairs = [
                (float(v @ c), k, i)
                for k, (v, _) in features.items()
                for i, c in enumerate(self.centers)
            ]
            used = set()
            for score, k, i in sorted(pairs, key=lambda p: -p[0]):
                v, seconds = features[k]
                if (
                    k in matched
                    or i in used
                    or score < (LONG_MATCH if seconds >= 3 else 0.26)
                ):
                    continue
                matched[k] = i
                used.add(i)
                if seconds >= 2.5:
                    self.centers[i] = unit(
                        self.centers[i] * min(self.durations[i], 60)
                        + v * min(seconds, 15)
                    )
                    self.durations[i] += seconds
        for k, (v, seconds) in features.items():
            if k in matched:
                continue
            scores = [float(v @ center) for center in self.centers]
            best = int(np.argmax(scores))
            threshold = 0.2 if initial else (SHORT_MATCH if seconds < 4 else LONG_MATCH)
            matched[k] = best if scores[best] >= threshold else self.add(v, seconds)
        return {k: f"S{i + 1:02d}" for k, i in matched.items()}


def recurrent_assignment(windows, labels, centers):
    """Match one-window clusters to independently recurring voices.

    Only long turns count towards support. Multiple local IDs in the same
    window are one observation. Never let a reassigned cluster vote for a
    later merge, or force isolated guests into the recurring set.
    """
    support = [set() for _ in centers]
    for window, label in zip(windows, labels):
        support[label].add(window)
    stable = [i for i, seen in enumerate(support) if len(seen) > 1]
    mapping = np.arange(len(centers))
    if stable:
        targets = centers[stable]
        for i, seen in enumerate(support):
            if len(seen) == 1:
                cosines = targets @ centers[i]
                best = int(cosines.argmax())
                if cosines[best] >= LONG_MATCH:
                    mapping[i] = stable[best]
    return mapping


def separate_recurring(tree, windows, cutoff):
    """Discount a merge in proportion to repeated local separation.

    A single local split can be a model error. Exempt that observation,
    then weight similarity by the fraction of remaining windows that
    support just one track. A few noisy splits in a long track should
    not outweigh consistent acoustic agreement. Each window votes once.
    """
    conflict = False
    seen = {i: {window} for i, window in enumerate(windows)}
    for i, row in enumerate(tree):
        if row[2] > cutoff:
            break  # average linkage emits merges in distance order
        left, right = seen.pop(int(row[0])), seen.pop(int(row[1]))
        shared = len(left & right)
        union = left | right
        if shared > 1 and (
            (1 - row[2]) * (len(union) - shared) < (1 - cutoff) * (len(union) - 1)
        ):
            row[2] = 2.0  # maximum cosine distance
            conflict = True
        seen[len(windows) + i] = union
    return conflict


def fragments_recurring(samples, windows, first, retry, similarity):
    """Reject a retry that fragments an independently observed cohort.

    This is only a tie-break between two acoustic partitions. Rotating
    attendance can still produce more voices than any individual window.
    """
    if retry.max() <= first.max():
        return False

    def recurring(labels):
        groups = defaultdict(set)
        for label, window in zip(labels, windows):
            groups[label].add(window)
        return {i: seen for i, seen in groups.items() if len(seen) > 1}

    peak = max(Counter(windows).values())
    original = recurring(first)
    if peak < 2 or len(original) != peak or len(set.intersection(*original.values())) < 2:
        return False
    expanded = recurring(retry)
    if len(expanded) <= peak:
        return False
    # A pair of similar voices with little evidence of separate attendance
    # is insufficient to overturn two complete, distinct observations.
    centers = {}
    for label, seen in expanded.items():
        center = unit(samples[retry == label].sum(axis=0))
        for other, prior in centers.items():
            if len(seen & expanded[other]) < 2 and center @ prior >= similarity:
                return True
        centers[label] = center
    return False


def link_anchors(samples, windows, similarity):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    cutoff = 1.0 - similarity
    distances = pdist(samples, metric="cosine")
    tree = linkage(distances, method="average")
    conflict = separate_recurring(tree, windows, cutoff)
    first = fcluster(tree, cutoff, criterion="distance") - 1
    if conflict:
        # Simply cutting an ambiguous tree can strand fragments from its
        # earlier merges. Rebuild once without positive similarity between
        # local labels in a single window. Windows are in time order.
        offset = 0
        for i, window in enumerate(windows):
            for j in range(i + 1, len(windows)):
                if windows[j] != window:
                    break
                pos = offset + j - i - 1
                distances[pos] = max(1.0, distances[pos])
            offset += len(windows) - i - 1
        tree = linkage(distances, method="average")
        separate_recurring(tree, windows, cutoff)
        retry = fcluster(tree, cutoff, criterion="distance") - 1
        if not fragments_recurring(samples, windows, first, retry, similarity):
            return retry
    return first


def refine_recurring(samples, durations, windows, labels, centers):
    """Revisit borderline assignments using only independently recurring voices.

    Reserve the closest anchor of each track. Guest speakers and fragments
    from a single window neither move nor vote in this step. Short turns
    are assigned only after the centers are final.
    """
    seen = [set() for _ in centers]
    for window, label in zip(windows, labels):
        seen[label].add(window)
    stable = np.array([i for i, group in enumerate(seen) if len(group) > 1])
    if len(stable) < 2:
        return
    eligible = np.isin(labels, stable)
    movable = eligible.copy()
    for i in stable:
        members = np.flatnonzero(labels == i)
        closest = (samples[members] @ centers[i]).argmax()
        movable[members[closest]] = False
    if not movable.any():
        return
    weighted = samples[eligible] * np.minimum(10.0, durations[eligible, None])
    for _ in range(8):
        scores = samples[movable] @ centers[stable].T
        new = stable[scores.argmax(axis=1)]
        if np.array_equal(labels[movable], new):
            break
        labels[movable] = new
        centers[stable] = 0
        np.add.at(centers, labels[eligible], weighted)
        centers[stable] /= np.maximum(
            np.linalg.norm(centers[stable], axis=1, keepdims=True), 1e-9
        )


def resolve_duplicate_anchors(
    samples, durations, windows, labels, centers, mapping, similarity
):
    """Check uncertain duplicate IDs against evidence outside their window.

    A local split is often real noise. Only consider an absent voice if
    both tracks were heard separately in at least two *other* windows.
    Frozen centers and support sets keep one repair from enabling another.
    Recheck weak one-window matches only after these moves are final.
    """
    assigned = mapping[labels]
    groups = defaultdict(lambda: defaultdict(list))
    seen = [set() for _ in centers]
    totals = np.zeros_like(centers)
    weighted = samples * np.minimum(10.0, durations[:, None])
    for i, (window, track) in enumerate(zip(windows, assigned)):
        groups[window][track].append(i)
        if labels[i] == track:  # a folded-in singleton cannot vote
            seen[track].add(window)
            totals[track] += weighted[i]

    for present in groups.values():
        requests = defaultdict(list)
        for track, members in present.items():
            if len(members) < 2:
                continue
            own = [i for i in members if labels[i] == track]
            outside = totals[track] - weighted[own].sum(axis=0)
            norm = np.linalg.norm(outside)
            if norm <= 1e-9:
                continue
            local = samples[members]
            current = local @ (outside / norm)
            costs = []
            for other, support in enumerate(seen):
                if other in present or len(seen[track] & support) < 2:
                    continue
                scores = local @ centers[other]
                costs.extend(
                    (current[j] - score, members[j], other)
                    for j, score in enumerate(scores)
                    if score >= LONG_MATCH
                )
            if not costs:
                continue
            costs.sort()
            loss, index, other = costs[0]
            if loss > MAX_REASSIGN_LOSS or (
                len(costs) > 1 and costs[1][0] - loss < MIN_REASSIGN_LEAD
            ):
                continue
            requests[other].append(index)
        # Move at most one anchor per duplicated track. If two tracks
        # claim the same missing voice, keep both original assignments.
        for other, requests_for_voice in requests.items():
            if len(requests_for_voice) == 1:
                assigned[requests_for_voice[0]] = other

        # The relaxed return threshold is for a missing voice. If the
        # resident is already represented here after the review, require
        # ordinary similarity to its center or a local anchor before
        # folding in a one-window guest. Only core anchors can veto a fold.
        for track, members in present.items():
            if len(members) < 2:
                continue
            core = [i for i in members if labels[i] == assigned[i] == track]
            if not core:
                continue
            for i in members:
                source = labels[i]
                if source == track or assigned[i] != track:
                    continue
                if (
                    centers[source] @ centers[track] < similarity
                    and np.max(samples[core] @ centers[source]) < similarity
                ):
                    assigned[i] = source
    return assigned


def protect_similar_guest(
    samples, windows, labels, centers, mapping, assigned, similarity, replies
):
    """Check a singleton against independent evidence from another window.

    In a room with similar voices even different people can easily clear
    the usual cosine cutoff. Require one reliable local anchor for every
    recurring person and just one extra. A short return can identify that
    extra without being long enough to vote in the initial clustering.
    """
    if np.array_equal(labels, assigned):
        return
    seen = defaultdict(set)
    groups = defaultdict(list)
    for i, (window, track) in enumerate(zip(windows, assigned)):
        groups[window].append(i)
        if labels[i] == track:
            seen[track].add(window)
    tracks = set(assigned)
    if any(len(seen[t]) < 2 for t in tracks):
        return
    # Compare each reply with the original residents and all anchors in
    # its own window. A split of a known voice cannot confirm a new one.
    evidence = []
    if 0 < len(replies) <= MAX_SHORT_CANDIDATES:
        active = centers[sorted(tracks)]
        for window, x in replies:
            best = max(similarity, np.max(active @ x))
            for j in groups.get(window, ()):
                best = max(best, samples[j] @ x)
            evidence.append((window, x, best))
    pick = None
    confirmed = []
    for members in groups.values():
        if len(members) != len(tracks) + 1:
            continue
        core = {assigned[i]: i for i in members if labels[i] == assigned[i]}
        extra = [i for i in members if labels[i] != assigned[i]]
        if len(core) != len(tracks) or len(extra) != 1:
            continue
        i = extra[0]
        target = assigned[i]
        if mapping[labels[i]] != target:
            continue  # Moved in the previous review, not a folded singleton.
        guest = centers[labels[i]]
        local = samples[core[target]]
        direct, overall = local @ guest, centers[target] @ guest
        others = tracks - {target}
        gap = MIN_REASSIGN_LEAD
        if any(
            window != windows[i] and x @ guest >= max(best, direct) + gap
            for window, x, best in evidence
        ):
            confirmed.append(i)
        if any(
            samples[core[t]] @ guest > direct - gap or centers[t] @ guest > overall - gap
            for t in others
        ):
            continue
        # If even an independently distinct speaker matches the target
        # better in both comparisons, the singleton merge is unsupported.
        if any(
            len(seen[t] & seen[target]) >= 2
            and local @ samples[core[t]] >= max(direct, similarity) + gap
            and centers[target] @ centers[t] >= max(overall, similarity) + gap
            for t in others
        ):
            if pick is not None:
                return  # Never choose between candidates by input order.
            pick = i
    # An independent pair of long voices has priority over a short reply.
    if pick is None and len(confirmed) == 1:
        pick = confirmed[0]
    if pick is not None:
        assigned[pick] = labels[pick]


def recover_short_speakers(items, anchors, centers, assigned, similarity, min_seconds):
    """Pool repeated short voices without moving established long tracks.

    A weak match to a speaker already present is a possible missing voice.
    Require a full anchor's worth of mutually matching speech from different
    windows. An isolated reply may use that new center but cannot create it.
    """
    local = defaultdict(list)
    for i in anchors:
        local[items[i][0]].append(i)
    candidates = []
    weak = []
    for i, (window, _, x, seconds) in enumerate(items):
        if seconds >= min_seconds or x @ centers[assigned[i]] >= similarity:
            continue
        here = local.get(window, ())
        if any(x @ items[j][2] >= similarity for j in here):
            continue
        weak.append(i)
        if seconds >= PRIMARY_SECONDS and any(assigned[i] == assigned[j] for j in here):
            candidates.append(i)
    if not 2 <= len(candidates) <= MAX_SHORT_CANDIDATES:
        return

    samples = np.stack([items[i][2] for i in candidates])
    windows = [items[i][0] for i in candidates]
    groups = link_anchors(samples, windows, similarity)
    extra = []
    for label in np.unique(groups):
        members = np.flatnonzero(groups == label)
        if len({windows[j] for j in members}) != len(members):
            continue
        seconds = np.array([items[candidates[j]][3] for j in members])
        if seconds.sum() < min_seconds:
            continue
        # Average linkage alone could join a chain of dissimilar voices.
        vectors = samples[members]
        if np.min(vectors @ vectors.T) >= similarity:
            extra.append(unit(seconds @ vectors))
    if extra:
        scores = np.stack([items[i][2] for i in weak]) @ np.stack(extra).T
        for i, row in zip(weak, scores):
            if row.max() >= similarity:
                assigned[i] = len(centers) + row.argmax()


def distinct_pairs(pairs, best, top, scores, spans, similarity):
    """Require independent separation and substantial overlapping speech."""
    # Pair members are in window order. The first members of two
    # different pairs always belong to the same window.
    for pos, i in enumerate(pairs):
        for j in pairs[:pos]:
            k, other = best[i], best[j]
            if min(scores[i, j], scores[k, other]) >= similarity:
                return False
            # The two within-pair distances together must cost less
            # than even the closest cross-pair match.
            closest = max(scores[i, j], scores[k, other], scores[i, other], scores[k, j])
            if (1 - top[i]) + (1 - top[j]) >= 1 - closest:
                return False
            if not any(
                min(b, d) - max(a, c) >= SR // 4
                for u, v in ((i, j), (best[i], best[j]))
                for a, b in spans[u]
                for c, d in spans[v]
            ):
                return False
    return True


def separate_reciprocal_pairs(items, chunks, assigned, similarity, min_seconds):
    """Recover a repeated local distinction lost at the long-turn cutoff.

    A short reply cannot vote in the first pass. Check a collapsed track
    observed in two windows only if every primary voice has an independent
    mutual best match, including a long anchor on at least one side. Require
    independent evidence of simultaneous speech after accounting for timing
    jitter. Brief fragments never vote for a pair.
    """
    groups = defaultdict(list)
    for i, track in enumerate(assigned):
        groups[track].append(i)
    next_id = int(assigned.max()) + 1
    for members in groups.values():
        if not 4 <= len(members) <= MAX_SHORT_CANDIDATES:
            continue
        if len({items[i][0] for i in members}) != 2:
            continue
        primary = [i for i in members if items[i][3] >= PRIMARY_SECONDS]
        long = np.array([items[i][3] >= min_seconds for i in primary])
        n = len(primary)
        if n < 4 or n % 2 or not (n // 2 < long.sum() < n):
            continue  # At least one long pair and one shorter reply.
        x = np.stack([items[i][2] for i in primary])
        scores = x @ x.T
        np.fill_diagonal(scores, -np.inf)
        best = scores.argmax(axis=1)
        top = scores[np.arange(n), best]
        scores[np.arange(n), best] = -np.inf
        if (
            np.any(top < similarity)
            or np.any(top - scores.max(axis=1) < TURN_LEAD)
            or not np.array_equal(best[best], np.arange(n))
            or not np.all(long | long[best])
            or any(items[i][0] == items[primary[j]][0] for i, j in zip(primary, best))
        ):
            continue
        pairs = np.flatnonzero(np.arange(n) < best)
        spans = []
        for i in primary:
            w, local = items[i][:2]
            spans.append(
                [
                    (round(s["start"] * SR), round(s["end"] * SR))
                    for s in chunks[w]["segments"]
                    if s["speaker"] == local
                ]
            )
        if not distinct_pairs(pairs, best, top, scores, spans, similarity):
            continue
        brief = [i for i in members if items[i][3] < PRIMARY_SECONDS]
        if brief:
            centers = np.stack([unit(x[i] + x[best[i]]) for i in pairs])
            scores = np.stack([items[i][2] for i in brief]) @ centers.T
            if np.any(np.diff(np.sort(scores, axis=1)[:, -2:]) < MIN_REASSIGN_LEAD):
                continue
            assigned[brief] = next_id + scores.argmax(axis=1)
        for i in pairs:
            assigned[primary[i]] = assigned[primary[best[i]]] = next_id
            next_id += 1


def reconcile_crops(items, assigned, edges, similarity, min_seconds):
    """Revisit a possible split based on just one center crop per anchor.

    Require disjoint observations alongside a shared recurring speaker.
    Both tracks must be too short for the ordinary multi-crop sampler.
    Do not let one new match become evidence for another.
    """
    windows = defaultdict(set)
    anchors = defaultdict(list)
    present = defaultdict(set)
    for i, (window, _, _, seconds) in enumerate(items):
        track = assigned[i]
        windows[track].add(window)
        if seconds >= min_seconds:
            anchors[track].append(i)
            present[window].add(track)
    single_crop = [
        t
        for t, members in anchors.items()
        if all(WIN < round(items[i][3] * SR) < 2 * WIN for i in members)
        and len({items[i][0] for i in members}) == len(members)
    ]
    if not 2 <= len(single_crop) <= MAX_CROP_ANCHORS:
        return
    candidate = None
    for a, b in combinations(single_crop, 2):
        if len(anchors[a]) > 1:
            a, b = b, a
        if len(anchors[a]) != 1 or windows[a] & windows[b]:
            continue
        i = anchors[a][0]
        others = anchors[b]
        if len(others) + 1 > MAX_CROP_ANCHORS:
            continue
        # One other participant must be independently present throughout.
        if not set.intersection(*(present[items[j][0]] for j in [i, *others])):
            continue
        if not all(
            LONG_MATCH <= items[i][2] @ items[j][2] < similarity for j in others
        ):
            continue
        if candidate is not None:
            return
        candidate = i, others
    if candidate is None:
        return

    def expanded(i):
        w, label, middle, _ = items[i]
        crops = np.stack(edges(w, label))
        return unit(middle + crops.sum(axis=0)), crops

    i, others = candidate
    x, clips = expanded(i)
    peak = -1
    for j in others:
        y, other = expanded(j)
        if x @ y < max(similarity, items[i][2] @ items[j][2] + TURN_LEAD):
            return
        peak = max(peak, np.max(clips @ other.T))
    # At least one edge pair must halve the usual cosine distance.
    if peak >= (1 + similarity) / 2:
        assigned[assigned == assigned[i]] = assigned[others[0]]


def isolated_turns(chunk):
    """Return clean, non-overlapping turns with a 100 ms guard on both sides."""
    spans = [
        (round(max(0, s["start"]) * SR), round(min(chunk["duration"], s["end"]) * SR))
        for s in chunk["segments"]
    ]
    return [
        (chunk["segments"][i]["speaker"], i, a, b)
        for i, (a, b) in enumerate(spans)
        if b - a >= PRIMARY_SECONDS * SR
        and all(
            j == i or a >= end + SR // 10 or b + SR // 10 <= start
            for j, (start, end) in enumerate(spans)
        )
    ]


def recover_mixed_turn(features, chunks, links, encode, similarity, min_seconds):
    """Look for a second appearance hidden inside a resident's local ID.

    Require a single isolated reply that has no good acoustic match, yet
    was folded into an already present resident. Check only isolated turns
    of that same resident elsewhere. One unambiguous pair must beat every
    anchor and supply enough actual speech for an independent identity.
    """
    if len(chunks) < 2:
        return
    groups = defaultdict(list)
    anchors, replies = [], []
    for w, row in enumerate(features):
        for k, (x, seconds) in row.items():
            track = links[w][k]
            if seconds >= min_seconds:
                groups[w, track].append(x)
                anchors.append((w, k, x, seconds, track))
            elif seconds >= PRIMARY_SECONDS:
                replies.append((w, k, x, seconds, track))
    if len(anchors) < 2 or not 0 < len(replies) <= MAX_SHORT_CANDIDATES:
        return
    vectors = np.stack([a[2] for a in anchors])
    clean = {}

    def turns(w):
        if w not in clean:
            clean[w] = isolated_turns(chunks[w])
        return clean[w]

    match = None
    checks = 0
    for w, local, reply, seconds, track in replies:
        own = groups[w, track]
        if len(own) != 1 or np.max(vectors @ reply) >= similarity:
            continue
        if sum(s["speaker"] == local for s in chunks[w]["segments"]) != 1:
            continue
        if not any(label == local for label, *_ in turns(w)):
            continue
        for v, label, parent, duration, other in anchors:
            if w == v or track != other or len(groups[v, other]) != 1:
                continue
            if parent @ own[0] < similarity:
                continue
            for k, pos, a, b in turns(v):
                length = b - a
                if (
                    k != label
                    or round(duration * SR) - length < min_seconds * SR
                    or round(seconds * SR) + length < min_seconds * SR
                ):
                    continue  # Both identities must retain enough speech.
                checks += 1
                if checks > MAX_TURN_CHECKS:
                    return  # Never pick a winner based on enumeration order.
                phrase = encode(v, a, b)
                best = max(similarity, np.max(vectors @ phrase))
                if phrase @ reply >= best + TURN_LEAD:
                    if match is not None:
                        return
                    match = w, local, v, pos
    if match is not None:
        w, local, v, pos = match
        count = len({name for row in links for name in row.values()})
        links[w][local] = links[v][pos] = f"S{count + 1:02d}"


def recover_known_turns(features, chunks, links, encode, similarity, min_seconds):
    """Check if a known speaker's short reply and a mislabeled sentence match.

    Two other windows must independently confirm both voices. Keep the
    original identities, never let a corrected turn vote for another, and
    discard partial results if we cannot check every candidate.
    """
    if len(chunks) < 3 or sum(map(len, features)) > MAX_SHORT_CANDIDATES:
        return
    groups = defaultdict(dict)
    anchors = []
    for w, row in enumerate(features):
        if len(links[w]) != len(row):
            return  # A newly recovered guest already has a turn override.
        for k, (x, seconds) in row.items():
            if seconds >= min_seconds:
                track = links[w][k]
                anchors.append((track, x))
                group = groups[track]
                # Several labels of the same person cannot corroborate a pair.
                group[w] = None if w in group else x
    if len(groups) < 2:
        return

    pending = {}
    checks = 0
    for w, row in enumerate(features):
        ids = links[w]
        if len(set(ids.values())) != len(row):
            continue
        replies = [
            (ids[k], x)
            for k, (x, d) in row.items()
            if PRIMARY_SECONDS <= d < min_seconds
        ]
        if not replies:
            continue
        found = []
        for k, pos, a, b in isolated_turns(chunks[w]):
            if b - a < WIN or k not in row:
                continue
            parent, seconds = row[k]
            if round(seconds * SR) - (b - a) < min_seconds * SR:
                continue
            support = []
            for track, reply in replies:
                pairs = []
                for v, other in groups.get(track, {}).items():
                    own = groups[ids[k]].get(v)
                    if v == w or own is None or other is None:
                        continue
                    if parent @ own >= similarity and reply @ other >= similarity:
                        pairs.append((own, other))
                if len(pairs) >= 2:
                    support.append((track, reply, pairs))
            if not support:
                continue
            checks += 1
            if checks > MAX_TURN_CHECKS:
                return
            phrase = encode(w, a, b)
            if phrase @ parent >= LONG_MATCH:
                continue
            for track, reply, pairs in support:
                if phrase @ reply < similarity:
                    continue
                if any(
                    ids[label] != track and phrase @ x >= similarity
                    for label, (x, _) in row.items()
                ):
                    continue
                if any(t != track and phrase @ x >= similarity for t, x in anchors):
                    continue
                if sum(
                    phrase @ y >= max(similarity, phrase @ x + TURN_LEAD)
                    for x, y in pairs
                ) >= 2:
                    found.append((pos, track))
        if len(found) == 1:
            pending[w] = found[0]
    for w, (pos, track) in pending.items():
        links[w][pos] = track


def overlapping_anchors(segments, local, anchors):
    """Tracks already speaking for most of an isolated short response."""
    own = [s for s in segments if s["speaker"] == local]
    if len(own) != 1:
        return set()
    a, b = own[0]["start"], own[0]["end"]
    return {
        anchors[s["speaker"]]
        for s in segments
        if s["speaker"] in anchors
        and 2 * (min(b, s["end"]) - max(a, s["start"])) > b - a
    }


def padded_regions(pcm, chunk):
    """Map each whole sound between 320 ms digital gaps to a single local ID."""
    active = np.flatnonzero(pcm)
    if not active.size:
        return []
    cuts = np.flatnonzero(np.diff(active) > 320 * SR // 1000) + 1
    if cuts.size >= MAX_CROP_ANCHORS:
        return []
    spans = speaker_spans(pcm, chunk["segments"])
    result = []
    for region in np.split(active, cuts):
        a, b = int(region[0]), int(region[-1]) + 1
        owners = [
            label
            for label, times in spans.items()
            if any(round(left * SR) < b and round(right * SR) > a for left, right in times)
        ]
        if b - a < SR // 4 or len(owners) != 1:
            return []
        result.append((owners[0], pcm[a:b]))
    return result


def consistent_regions(groups, encode, similarity, min_seconds):
    """Veto the online fallback on any contradictory speaker evidence."""
    # With only two observations of each voice, four clips of the same
    # person can still look like two complete pairs.
    if sum(len(g) < 3 for g in groups) > 1 or any(
        len(g) < 2 or sum(map(len, g)) < min_seconds * SR for g in groups
    ):
        return False
    vectors = []
    for i, clips in enumerate(groups):
        for clip in clips:
            center = encode(clip)
            heads = (
                (encode(clip[:WIN]), encode(clip[-WIN:]))
                if len(clip) > WIN
                else (center, center)
            )
            vectors.append((i, (center, *heads)))
    within = np.ones(len(groups))
    nearest = 0.0
    for pos, (i, left) in enumerate(vectors):
        for j, right in vectors[:pos]:
            scores = [float(x @ y) for x, y in zip(left, right)]
            if not np.all(np.isfinite(scores)):
                return False
            if i == j:
                within[i] = min(within[i], min(scores))
            else:
                nearest = max(nearest, max(scores))
    # Charge both within-speaker distances against the nearest other voice.
    return (
        within.min() >= similarity
        and nearest < LONG_MATCH
        and sum(sorted(within)[:2]) > 1 + nearest + TURN_LEAD
    )


def replay_padded(wav_path, chunks, features, links, encode, similarity, min_seconds):
    """Retry the online tracker from a complete window only on isolated speech."""
    if len(features) != 2:
        return
    n = len(features[0])
    if (
        n != len(features[1])
        or n < 2
        or 2 * n >= MAX_CROP_ANCHORS
        or all(len(set(row.values())) == n for row in links)
        or len(set(links[0].values()) | set(links[1].values())) > n
    ):
        return
    # The seed needs every voice. Each must have just one plausible partner
    # across both windows, and one pair must satisfy the strict sparse check.
    seed = next(
        (
            w
            for w, row in enumerate(features)
            if all(t >= PRIMARY_SECONDS for _, t in row.values())
        ),
        None,
    )
    if seed is None:
        return
    samples = [item for row in features for item in row.values()]
    x = np.stack([v for v, _ in samples])
    scores = x @ x.T
    np.fill_diagonal(scores, 0)
    mask = scores >= LONG_MATCH
    if not np.all(mask.sum(axis=1) == 1) or np.any(mask[:n, :n]) or np.any(mask[n:, n:]):
        return
    if not any(
        scores[i, j] >= (1 + similarity) / 2 and samples[i][1] + samples[j][1] >= min_seconds
        for i, j in enumerate(mask[:n].argmax(axis=1))
    ):
        return
    with wave.open(str(wav_path), "rb") as audio:
        pcm = [read_chunk(audio, c) for c in chunks]
    if not any(len(p) >= 30 * SR and not p[-30 * SR :].any() for p in pcm):
        return

    tracker = Tracker()
    retry = [{}, {}]
    for w in (seed, 1 - seed):
        retry[w] = tracker.match(features[w])
    # Matrix and single-vector products can round differently at 0.36.
    # Verify the actual online decisions before indexing a speaker.
    groups = {key: [] for key in retry[0].values()}
    if len(groups) != n or set(retry[1].values()) != set(groups):
        return
    actual = [retry[w][local] for w, row in enumerate(features) for local in row]
    if any(actual[i] != actual[j] for i, j in enumerate(mask[:n].argmax(axis=1))):
        return
    for w, chunk in enumerate(chunks):
        regions = padded_regions(pcm[w], chunk)
        if {local for local, _ in regions} != set(retry[w]):
            return
        for local, clip in regions:
            groups[retry[w][local]].append(clip)
    if sum(map(len, groups.values())) > MAX_CROP_ANCHORS:
        return
    if consistent_regions(list(groups.values()), encode, similarity, min_seconds):
        labels = {retry[0][local]: f"S{i:02d}" for i, local in enumerate(features[0], 1)}
        links[:] = [{local: labels[gid] for local, gid in row.items()} for row in retry]


def confirm_sparse_pairs(items, links, similarity, min_seconds):
    """Recover a repeated reply lost by either initial grouping method.

    Only two equally populated windows can supply this evidence. Every
    local voice needs a unique strong match in the other window and no
    competing match, even among labels from its own window.
    """
    count = len(items)
    if count % 2 or not 4 <= count <= MAX_SHORT_CANDIDATES:
        return
    n = count // 2
    first, second = items[:n], items[n:]
    if not first[0][0] == first[-1][0] < second[0][0] == second[-1][0]:
        return
    if all(len(set(links[w].values())) == n for w in (first[0][0], second[0][0])):
        return

    vectors = np.stack([v for _, _, v, _ in items])
    scores = vectors @ vectors.T
    np.fill_diagonal(scores, 0)
    matches = scores >= LONG_MATCH
    if not np.all(matches.sum(axis=1) == 1):
        return
    partners = matches[n:].argmax(axis=1).tolist()
    for j, i in enumerate(partners):
        if i >= n or scores[n + j, i] < (1 + similarity) / 2:
            return
        if first[i][3] + second[j][3] < min_seconds:
            return
    # Commit only after every pair has passed. Keep valid IDs unchanged.
    for (window, local, _, _), track in zip(items, list(range(n)) + partners):
        links[window][local] = f"S{track + 1:02d}"


def cluster(
    features, similarity=0.55, min_seconds=5.0, *, recurrent=False, chunks=None,
    edges=None,
):
    """Link stable local speakers first, then assign short turns to a centroid.

    Average linkage operates on local speakers, not frames or all segments.
    With too few anchors, use greedy linking. Recurrent mode also checks
    whether a later window independently confirms a merged reply.
    Optional edges(window, label) returns two endpoint embeddings
    for a speaker whose original feature used only the center of the audio.
    """
    items = [
        (idx, label, x, seconds)
        for idx, chunk in enumerate(features)
        for label, (x, seconds) in chunk.items()
    ]
    anchors = [i for i, (_, _, _, t) in enumerate(items) if t >= min_seconds]
    if len(anchors) < 2:
        tracker = Tracker()
        links = [tracker.match(chunk) for chunk in features]
        if recurrent:
            confirm_sparse_pairs(items, links, similarity, min_seconds)
        return links
    x = np.stack([item[2] for item in items])
    samples = x[anchors]
    windows = [items[i][0] for i in anchors]
    labels = link_anchors(samples, windows, similarity)
    centers = np.zeros((int(labels.max()) + 1, x.shape[1]))
    for i, label in zip(anchors, labels):
        centers[label] += x[i] * min(10.0, items[i][3])
    centers /= np.maximum(np.linalg.norm(centers, axis=1)[:, None], 1e-9)
    if recurrent:
        mapping = recurrent_assignment(windows, labels, centers)
        durations = np.array([items[i][3] for i in anchors])
        refine_recurring(samples, durations, windows, labels, centers)
        assigned = resolve_duplicate_anchors(
            samples, durations, windows, labels, centers, mapping, similarity
        )
        replies = [(w, v) for w, _, v, t in items if PRIMARY_SECONDS <= t < min_seconds]
        protect_similar_guest(
            samples, windows, labels, centers, mapping, assigned, similarity, replies
        )
        labels = assigned
    # A singleton already matched to a recurring speaker must not compete
    # as a separate prototype for short turns.
    targets = np.unique(labels)
    scores = x @ centers[targets].T
    assigned = targets[scores.argmax(axis=1)]
    assigned[anchors] = labels
    if chunks is not None:
        by_window = defaultdict(dict)
        for i in anchors:
            window, local = items[i][:2]
            by_window[window][local] = assigned[i]
        for i, (window, local, _, duration) in enumerate(items):
            if duration >= min_seconds or scores[i].max() >= SHORT_MATCH:
                continue
            # Weak short clips can be dominated by another simultaneous
            # speaker. Keep the acoustic match if there is no alternative.
            busy = overlapping_anchors(
                chunks[window]["segments"], local, by_window[window]
            )
            if assigned[i] in busy:
                choices = [j for j, k in enumerate(targets) if k not in busy and scores[i, j] > 0]
                if choices:
                    assigned[i] = targets[max(choices, key=lambda j: scores[i, j])]
    if recurrent:
        recover_short_speakers(items, anchors, centers, assigned, similarity, min_seconds)
        if chunks is not None:
            separate_reciprocal_pairs(items, chunks, assigned, similarity, min_seconds)
        if edges is not None:
            reconcile_crops(items, assigned, edges, similarity, min_seconds)
    ids = {}
    result = [{} for _ in features]
    for (idx, local, _, _), gid in zip(items, assigned):
        result[idx][local] = ids.setdefault(int(gid), f"S{len(ids) + 1:02d}")
    if recurrent:
        confirm_sparse_pairs(items, result, similarity, min_seconds)
    return result
