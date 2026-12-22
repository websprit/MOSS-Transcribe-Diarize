"""Recreate AISHELL-4 screening samples, two pairs or an hour from MS-Bench."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

REV = "aada72727856313b19d4a030383c426364931dbf"
ROOT = f"https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/{REV}/test"
MS_ROOT = (
    "https://huggingface.co/datasets/ASLP-lab/MS-Bench/resolve/"
    "cfdd0f6fca0dd8d4391788a8dd2bd39b08c15ef6"
)
S01_WAV = "f87b299ac6d19b2d868660bea77e4365c29e6054c23cd6514f69f007797e50de"
S01_GRID = "0d0f4c5cf08ebef8eb48c0a41f6010dcc30db6aae4d3933fcd7c845c6b2eae91"
# Meeting ID, SHA-256 of 8-channel FLAC and TextGrid, respectively.
FILES = [
    (
        "L_R003S01C02",
        "93125b2c8f9f73c042ccd63178d1fec6db2d3047af4078834da7c6c1aa118e72",
        "a7e060c87f76f6ad51ca1bcd6ae7243942757f25bdcbfc9a628c552d03dcbc4c",
    ),
    (
        "L_R004S01C01",
        "3c41b70079fb3220e3e8de4bb5dd1c1c54c33978a7d40d58a00332285dbef613",
        "af20b27dedd78eeb1bd8c0f5ca9219216d6a2a1655a6b3ad5f0ad6a283ae380d",
    ),
    (
        "M_R003S05C01",
        "b908ce1df99adf32753a4b544b346aebf37c4ce9efddccf99d19afd16a8dc90f",
        "74014255974c52e49871bbff922ae354b7f7c354931d8b1eb843e296732708ab",
    ),
    (
        "S_R004S02C01",
        "0222db219625c7834a63f9f8d3a556a04d2ebe3a0c3eb4cadecd0bd41cc7aaba",
        "a73c7cf0f6a42548431bd184de50c7f9a16a7c9029d1bdeee0750718770eaee4",
    ),
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(path, folder, expected, download, root=ROOT):
    if not path.exists() and download:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / path.name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "600",
                    f"{root}/{folder}/{path.name}",
                    "-o",
                    str(f),
                ],
                check=True,
            )
            if digest(f) != expected:
                raise ValueError(f"Unexpected SHA-256: {path.name}")
            f.rename(path)
    elif not path.exists():
        raise FileNotFoundError(f"{path} missing. Use --download to fetch it.")
    elif digest(path) != expected:
        raise ValueError(f"Unexpected SHA-256: {path}")


def channel_zero(path, dest, channels, seconds):
    with sf.SoundFile(path) as src:
        if (
            src.samplerate != 16000
            or src.channels != channels
            or len(src) < seconds * 16000
        ):
            raise ValueError(f"Unexpected input: {path}")
        with sf.SoundFile(
            dest, mode="x", samplerate=16000, channels=1, subtype="PCM_16"
        ) as out:
            for _ in range(seconds // 30):
                out.write(src.read(30 * 16000, dtype="int16", always_2d=True)[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--sample",
        nargs="?",
        const="m0",
        choices=("m0", "m1", "m2", "m3"),
        help="First ten minutes and the full reference of one meeting (default m0)",
    )
    which.add_argument(
        "--holdout", action="store_true", help="Second pair of recordings"
    )
    which.add_argument(
        "--continuous",
        action="store_true",
        help="First hour of S01, English, four speakers",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files (about 520 MiB per pair, 293 MiB for S01)",
    )
    args = parser.parse_args()
    for path in (args.raw, args.out):
        path.mkdir(parents=True, exist_ok=True)
    if args.continuous:
        wav = args.raw / "S01.wav"
        ref = args.raw / "S01.TextGrid"
        dest = args.out / "s01-1h.wav"
        get(wav, "wav", S01_WAV, args.download, MS_ROOT)
        get(ref, "textGrid", S01_GRID, args.download, MS_ROOT)
        channel_zero(wav, dest, 1, 3600)
        print(f"{digest(dest)}  {dest}  {ref}")
        return
    selected = range(2, 4) if args.holdout else range(2)
    if args.sample:
        selected = [int(args.sample[1])]
    for i in selected:
        name, sha, grid_sha = FILES[i]
        flac = args.raw / f"{name}.flac"
        ref = args.raw / f"{name}.TextGrid"
        get(flac, "wav", sha, args.download)
        get(ref, "TextGrid", grid_sha, args.download)
        dest = args.out / ("meeting.wav" if args.sample else f"m{i}.wav")
        sample_ref = dest.with_suffix(".TextGrid")
        if args.sample and sample_ref.exists():
            raise FileExistsError(sample_ref)
        channel_zero(flac, dest, 8, 600 if args.sample else 1800)
        if args.sample:
            shutil.copyfile(ref, sample_ref)
            ref = sample_ref
        print(f"{digest(dest)}  {dest}  {ref}")


if __name__ == "__main__":
    main()
