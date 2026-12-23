#!/usr/bin/env bash
# Build against immutable, public revisions. No changes to the upstream checkout.
set -euo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo 'Usage: build.sh NEW_WORK_DIR [LOCAL_MOSS_CPP_WITH_SUBMODULE]' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
work=$(cd "$1" && pwd)
if [ -e "$work/source" ] || [ -e "$work/build" ]; then
  echo "Use a fresh directory for the source and build: $work" >&2
  exit 2
fi
rev=190a569c13b4b247450f2fb3b2a431244e84833e
ggml=eced84c86f8b012c752c016f7fe789adea168e1e
fetch_archive() {
  local repo=$1 ref=$2 dest=$3 url=$4
  shift 4
  if [ "$src" = "" ]; then
    git init -q --bare "$repo"
    git -C "$repo" fetch --depth=1 --no-tags "$url" "$ref"
  fi
  mkdir -p "$dest"
  git -C "$repo" archive "$ref" "$@" | tar -xf - -C "$dest"
}
src=${2:-}
fetch_archive "${src:-$work/moss.git}" "$rev" "$work/source" \
  https://github.com/localai-org/moss-transcribe.cpp.git \
  CMakeLists.txt LICENSE include scripts src third_party/dr_wav.h
ggrepo=$work/ggml.git
if [ -n "$src" ]; then ggrepo="$src/third_party/ggml"; fi
fetch_archive "$ggrepo" "$ggml" "$work/source/third_party/ggml" \
  https://github.com/ggml-org/ggml.git
(
  cd "$work/source"
  patch -p1 -f < "$here/converter.patch"
  patch -p1 -f < "$here/mel.patch"
  patch -p1 -f < "$here/hotwords.patch"
  cp "$here/model_config.py" scripts/
  cp "$here/kernel.cpp" cpu_kernel.cpp
  cp "$here"/{encoder_*,amx_*,cpu_*}.hpp src/
  cp "$here/cpu_main.cpp" src/cli.cpp
  cp "$here"/test_{int8,amx,gqa,hotwords}.cpp .
  # Respect -DGGML_NATIVE=OFF when building a portable deployment binary.
  sed 's/^set(GGML_NATIVE ON CACHE BOOL "" FORCE)/option(GGML_NATIVE "CPU-specific compiler flags" ON)/' \
    CMakeLists.txt > CMakeLists.new
  mv CMakeLists.new CMakeLists.txt
  printf '\n' >> CMakeLists.txt
  cat "$here/cpu.cmake" >> CMakeLists.txt
)
if [[ ${SOURCE_ONLY:-0} == 1 ]]; then
  printf 'Prepared CPU source in %s/source\n' "$work"
  exit 0
fi
cmake -S "$work/source" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DMTD_AMX_SIMULATE="${MTD_AMX_SIMULATE:-OFF}" -DMTD_NATIVE_AMX="${MTD_NATIVE_AMX:-OFF}" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_REPACK=ON -DGGML_OPENMP=OFF \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF
cmake --build "$work/build" --parallel "${BUILD_JOBS:-4}" \
  --target moss-transcribe-cli moss-kernel-bench moss-check-amx moss-check-int8 moss-check-gqa moss-check-hotwords
"$work/build/moss-check-hotwords"
printf 'Built CPU binaries in %s/build\n' "$work"
