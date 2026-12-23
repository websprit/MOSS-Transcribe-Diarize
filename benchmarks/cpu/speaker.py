"""CPU speaker linking for MOSS chunks with CAM++.

Each input window has local speaker IDs and relative times. Only use embeddings
from the current recording. Reference transcripts are never used for linking.
"""

from __future__ import annotations

import wave
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.fft import rfft

SR = 16_000
WIN = 299 * 160 + 400
LONG_MATCH = 0.36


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
    own = by_speaker[label]
    others = [
        (a - 0.1, b + 0.1)
        for k, spans in by_speaker.items()
        if k != label
        for a, b in spans
    ]
    pieces = []
    for start, end in sorted(own):
        spans = [(start, end)]
        for left, right in others:
            trimmed = []
            for a, b in spans:
                if a < left:
                    trimmed.append((a, min(left, b)))
                if right < b:
                    trimmed.append((max(a, right), b))
            spans = trimmed
        pieces.extend(
            pcm[round(a * SR) : round(b * SR)] for a, b in spans if b - a >= 0.25
        )
        if sum(map(len, pieces)) >= 4 * WIN:
            break
    if sum(map(len, pieces)) < SR // 2:
        a, b = max(own, key=lambda s: s[1] - s[0])
        return pcm[round(a * SR) : round(b * SR)]
    return np.concatenate(pieces)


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

    def extract(self, pcm, segments):
        spans = defaultdict(list)
        for s in segments:
            a, b = max(s["start"], 0), min(s["end"], len(pcm) / SR)
            if a < b:
                spans[s["speaker"]].append((a, b))
        features = {}
        for label in sorted(spans):
            speech = clean_audio(pcm, spans, label)
            if len(speech) < SR // 3:
                continue
            vectors = [self.encode(w) for w in windows(speech)]
            features[label] = (unit(np.sum(vectors, axis=0)), len(speech) / SR)
        return features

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

            def read(chunk):
                audio.setpos(round(chunk["offset"] * SR))
                return np.frombuffer(
                    audio.readframes(round(chunk["duration"] * SR)), dtype="<i2"
                )

            if workers == 1:
                result = [self.extract(read(c), c["segments"]) for c in chunks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = deque()
                    for chunk in chunks:
                        if len(pending) >= workers:
                            result.append(pending.popleft().result())
                        pending.append(
                            pool.submit(self.extract, read(chunk), chunk["segments"])
                        )
                    result.extend(job.result() for job in pending)
        return result

    def link(
        self,
        wav_path,
        chunks,
        mode="online",
        similarity=0.55,
        min_seconds=5.0,
        workers=1,
        *,
        prepared=None,
    ):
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
        if mode in ("offline", "recurrent"):
            return cluster(result, similarity, min_seconds, recurrent=mode == "recurrent")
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
            primary = [k for k, (_, t) in features.items() if t >= 2]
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
            threshold = 0.2 if initial else (0.15 if seconds < 4 else LONG_MATCH)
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


def cluster(features, similarity=0.55, min_seconds=5.0, *, recurrent=False):
    """Link stable local speakers first, then assign short turns to a centroid.

    Average linkage operates on local speakers, not frames or all segments.
    For too few stable local speakers, keep greedy linking as a fallback.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    items = [
        (idx, label, x, seconds)
        for idx, chunk in enumerate(features)
        for label, (x, seconds) in chunk.items()
    ]
    anchors = [i for i, (_, _, _, t) in enumerate(items) if t >= min_seconds]
    if len(anchors) < 2:
        tracker = Tracker()
        return [tracker.match(chunk) for chunk in features]
    x = np.stack([item[2] for item in items])
    samples = x[anchors]
    tree = linkage(samples, method="average", metric="cosine")
    labels = fcluster(tree, 1.0 - similarity, criterion="distance") - 1
    centers = np.zeros((int(labels.max()) + 1, x.shape[1]))
    for i, label in zip(anchors, labels):
        centers[label] += x[i] * min(10.0, items[i][3])
    centers /= np.maximum(np.linalg.norm(centers, axis=1)[:, None], 1e-9)
    assigned = (x @ centers.T).argmax(axis=1)
    assigned[anchors] = labels
    if recurrent:
        mapping = recurrent_assignment([items[i][0] for i in anchors], labels, centers)
        assigned = mapping[assigned]
    ids = {}
    result = [{} for _ in features]
    for (idx, local, _, _), gid in zip(items, assigned):
        result[idx][local] = ids.setdefault(int(gid), f"S{len(ids) + 1:02d}")
    return result
