#!/usr/bin/env bash
# Prepare a local Linux distribution from the outputs of compile-x86.sh.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Usage: bundle.sh SOURCE BIN_DIR MIXED_GGUF CAM_ONNX NEW_DIR' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
dest=$5
for isa in avx2 avx512 amx; do
  for program in moss-transcribe moss-kernel-bench moss-check-int8 moss-check-amx moss-check-gqa; do
    test -x "$2/$isa/$program" || { echo "Missing $isa/$program" >&2; exit 1; }
  done
done
mkdir "$dest"
mkdir "$dest"/{bin,models,licenses}
cp -L "$3" "$dest/models/mixed.gguf"
cp -L "$4" "$dest/models/campplus.onnx"
for isa in avx2 avx512 amx; do
  mkdir "$dest/bin/$isa"
  cp "$2/$isa"/{moss-transcribe,moss-kernel-bench,moss-check-int8,moss-check-amx,moss-check-gqa} "$dest/bin/$isa/"
done
cp "$1/LICENSE" "$dest/licenses/moss-transcribe.cpp.txt"
cp "$1/third_party/ggml/LICENSE" "$dest/licenses/ggml.txt"
cp "$here/../../LICENSE" "$dest/licenses/MOSS-Transcribe-Diarize.txt"
cp "$here"/{run,sweep,launch,speaker,speaker_errors,meeting_report,choose_meeting,host,score,benchmark,review}.py "$dest/"
cp "$here"/{Dockerfile,requirements-linux.txt} "$dest/"
cp "$here/linux.md" "$dest/README.md"
python3 - "$dest" <<'PY'
import hashlib
import sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / "SHA256SUMS").open("x") as out:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            h = hashlib.sha256()
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    h.update(block)
            print(h.hexdigest(), " " + path.relative_to(root).as_posix(), file=out)
PY
