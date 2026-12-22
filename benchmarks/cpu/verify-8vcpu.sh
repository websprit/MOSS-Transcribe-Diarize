#!/usr/bin/env bash
# Use the local offline image. Pass a WAV, an unused output directory, and
# optional sweep.py arguments. No SSH, API calls or instance management.
set -euo pipefail
umask 077
compare=no
if [[ ${1:-} == --compare ]]; then compare=yes; shift; fi
if [[ ${1:-} != --check-amx && $# -lt 2 ]]; then
  echo "Usage: $0 --check-amx | [--compare] meeting.wav new-output-directory [options]" >&2
  exit 2
fi
base=$(cd "$(dirname "$0")" && pwd)
image=moss-cpu:8vcpu
if [ -s "$base/moss-cpu-8vcpu.id" ]; then
  image=$(cat "$base/moss-cpu-8vcpu.id")
  if ! [[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "Unexpected image ID in moss-cpu-8vcpu.id" >&2
    exit 2
  fi
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker load -i "$base/moss-cpu-8vcpu.tar"
  docker image inspect "$image" >/dev/null
fi
if [[ ${1:-} == --check-amx ]]; then
  exec docker run --rm --pull never --platform linux/amd64 --network none \
    --env MOSS_ISA --env MOSS_TRANSLATED_TEST --read-only --cap-drop ALL \
    --security-opt no-new-privileges "$image" check-amx --full
fi
input=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
if [ ! -f "$input" ]; then echo "Missing PCM16 WAV: $input" >&2; exit 2; fi
mkdir -p "$(dirname "$2")"
output=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
if [ -e "$output" ]; then echo "Output already exists: $output" >&2; exit 2; fi
shift 2
mounts=( -v "$input:/input.wav:ro" )
if [[ $compare == yes ]]; then
  extra=( compare /input.wav /work/compare )
else
  extra=( sweep /input.wav --out /work/bench )
fi
if [ -f "${input%.*}.TextGrid" ]; then
  mounts+=(-v "${input%.*}.TextGrid:/reference.TextGrid:ro")
  extra+=(--textgrid /reference.TextGrid)
fi
# Expose only the WAV, optional reference and this empty directory to the container.
mkdir "$output"
if [[ $compare == yes ]]; then
  extra+=("$@")
else
  pin=auto
  config=default
  repeat=default
  for option in "$@"; do
    case "$option" in
      --config|--config=*) config=given ;;
      --repeats|--repeats=*) repeat=given ;;
      --cores|--cores=*) pin=explicit ;;
      --no-pin) pin=off ;;
    esac
  done
  if [ "$config" = default ]; then extra+=(--config 2x4x4); fi
  if [ "$repeat" = default ]; then extra+=(--repeats 1); fi
  case "$pin" in
    auto) extra+=(--pin --smt) ;;
    explicit) extra+=(--pin) ;;
  esac
  for option in "$@"; do
    if [ "$option" != --no-pin ]; then extra+=("$option"); fi
  done
fi
docker run --rm --pull never --platform linux/amd64 --network none \
  --env MOSS_ISA --env MOSS_TRANSLATED_TEST \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --cpus 8 --tmpfs /tmp:rw,nosuid,size=1g \
  -v "$output:/work" "${mounts[@]}" "$image" "${extra[@]}"
