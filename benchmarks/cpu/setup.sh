#!/usr/bin/env bash
# Native runner. No global installs, writes go to a new work directory.
set -euo pipefail
umask 077
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: setup.sh NEW_WORK_DIR [amx|simulate|cpu]' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mode=${2:-amx}
export MTD_AMX_SIMULATE=OFF MTD_NATIVE_AMX=OFF SOURCE_ONLY=0
case "$mode" in
  amx)
    if [[ $(uname -sm) != 'Linux x86_64' ]]; then
      echo 'Native AMX requires Linux x86_64. For software testing choose simulate.' >&2
      exit 2
    fi
    for flag in avx512_bf16 avx512_vnni amx_tile amx_int8 amx_bf16; do
      if ! grep -qw "$flag" /proc/cpuinfo; then
        echo "Guest missing $flag. Inspect VM CPU flags before benchmarking." >&2
        exit 2
      fi
    done
    export MTD_NATIVE_AMX=ON ;;
  simulate) export MTD_AMX_SIMULATE=ON ;;
  cpu) ;;
  *) echo 'Expected amx, simulate or cpu' >&2; exit 2 ;;
esac
for program in cmake git patch curl tar;do
  command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done
mkdir -p "$1"
work=$(cd "$1" && pwd)
if [[ -e "$work/venv" || -e "$work/build" || -e "$work/source" ]]; then
  echo "Use a fresh work directory. To resume a model download, run prepare_models.py on $work." >&2
  exit 2
fi
if command -v uv >/dev/null; then
  uv venv -p 3.12 "$work/venv"
  uv pip install --python "$work/venv/bin/python" --only-binary=:all: -r "$here/requirements-cpu.txt"
else
  python3.12 -m venv "$work/venv"
  "$work/venv/bin/python" -m pip install --only-binary=:all: -r "$here/requirements-cpu.txt"
fi
if [[ -n ${MOSS_CPP_SOURCE:-} ]]; then
  bash "$here/build.sh" "$work" "$MOSS_CPP_SOURCE"
else
  bash "$here/build.sh" "$work"
fi
if [[ "$mode" != cpu ]]; then "$work/build/moss-check-amx" --full; fi
printf '%s\n' "$mode" >"$work/mode"
params=("$work")
if [[ -n ${MOSS_CHECKPOINT:-} ]]; then params+=(--checkpoint "$MOSS_CHECKPOINT"); fi
if [[ ${MOSS_OFFLINE_MODELS:-0} == 1 ]]; then params+=(--offline); fi
"$work/venv/bin/python" "$here/prepare_models.py" "${params[@]}"
printf 'Ready (%s) in %s\n' "$mode" "$work"
