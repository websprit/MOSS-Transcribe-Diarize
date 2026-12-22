"""Fetch and verify only the public model data needed by the CPU runner."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

REV = "10304d926740cf5a5cee05a268086e3265197910"
ROOT = f"https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/resolve/{REV}"
INPUTS = {
    "config.json": "2b2b7a6e61334152bdd7ecf8a4da3073b4940a097e193d1d2b22093e77535234",
    "preprocessor_config.json": "ba2e601484abc80f4cded977f9a4fd4a53175b7d35c2f2511f0cfc3a32ad2499",
    "processor_config.json": "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7",
    "tokenizer.json": "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb",
    "model-00000-of-00001.safetensors": "9a0ceb4ab7330357db3ff583dba8d83625d5b733b00e1d55d6970e11b07026c4",
}
CAM = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
CAM_SHA = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
MIXED_SHA = "65f434a69a21ae36e000f1d408588ef0dba129417fe6d54090b50cc429cd59ca"


def verify(path, expected):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}. Expected {expected}, got {digest}"
        )
    print("OK", path.name, digest, flush=True)


def fetch(path, url, digest, offline):
    if path.exists() or offline:
        verify(path, digest)
        return
    print("Downloading", path.name, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / path.name
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "3600",
                "--connect-timeout",
                "30",
                url,
                "-o",
                str(f),
            ],
            check=True,
        )
        verify(f, digest)
        f.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="Directory prepared by build.sh")
    p.add_argument(
        "--checkpoint", type=Path, help="Existing local copy of the pinned snapshot"
    )
    p.add_argument("--offline", action="store_true", help="Never download missing data")
    args = p.parse_args()
    models = args.work / "models"
    models.mkdir(exist_ok=True, parents=True)
    fetch(models / "campplus.onnx", CAM, CAM_SHA, args.offline)
    model = models / "mixed.gguf"
    if model.exists():
        verify(model, MIXED_SHA)
        return
    data = args.checkpoint or args.work / "checkpoint"
    for name, expected in INPUTS.items():
        fetch(
            data / name,
            f"{ROOT}/{name}",
            expected,
            args.offline or args.checkpoint is not None,
        )
    # Limit the converter's glob to the five verified files even when the
    # local snapshot also holds unrelated weights or untrusted Python files.
    convert = args.work / "source" / "scripts" / "convert_moss_transcribe_to_gguf.py"
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        base = Path(tmp)
        for name in INPUTS:
            (base / name).symlink_to((data / name).resolve())
        target = base / model.name
        subprocess.run(
            [
                sys.executable,
                str(convert),
                str(base),
                "--dtype",
                "q8q4",
                "-o",
                str(target),
            ],
            check=True,
        )
        verify(target, MIXED_SHA)
        target.replace(model)


if __name__ == "__main__":
    main()
