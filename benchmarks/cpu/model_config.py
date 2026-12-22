"""Read only data files from the pinned MOSS checkpoint."""

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes  # Registers bfloat16 for safetensors.numpy
import numpy as np


def whisper_filters():
    """80 unit-area Slaney triangles on the 201 one-sided FFT bins."""
    step = np.log(6.4) / 27.0
    mels = np.linspace(0, 15.0 + np.log(8.0) / step, 82)
    centers = np.where(
        mels < 15, mels * (200.0 / 3.0), 1000.0 * np.exp(step * (mels - 15))
    )
    hz = np.linspace(0, 8000, 201)[:, None]
    left = (hz - centers[:-2]) / (centers[1:-1] - centers[:-2])
    right = (centers[2:] - hz) / (centers[2:] - centers[1:-1])
    return np.maximum(0, np.minimum(left, right)) * (2.0 / (centers[2:] - centers[:-2]))


def read_config(model_dir):
    base = Path(model_dir)
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if cfg["model_type"] != "moss_transcribe_diarize":
        raise ValueError("Expected a MOSS-Transcribe-Diarize checkpoint")
    for key in ("text_config", "audio_config"):
        cfg[key] = SimpleNamespace(**cfg[key])
    features = json.loads(
        (base / "preprocessor_config.json").read_text(encoding="utf-8")
    )
    if (features["sampling_rate"], features["n_fft"], features["feature_size"]) != (
        16000,
        400,
        80,
    ):
        raise ValueError("Expected a 16 kHz Whisper front end with 80 mel filters")
    return SimpleNamespace(**cfg), SimpleNamespace(
        **features, mel_filters=whisper_filters()
    )


def as_float(t):
    if t.dtype not in (ml_dtypes.bfloat16, np.float16, np.float32):
        raise TypeError(f"Unexpected source dtype {t.dtype}")
    return np.ascontiguousarray(t, dtype=np.float32)
