#!/usr/bin/env bash
# Use the local offline image. Pass a WAV, an unused output directory, and
# optional sweep.py arguments. No SSH, API calls or instance management.
set -euo pipefail
umask 077
compare=no
reference=yes
if [[ ${1:-} == --no-reference ]]; then reference=no; shift; fi
if [[ ${1:-} == --compare ]]; then compare=yes; shift; fi
if [[ ${1:-} != --check-amx && ${1:-} != --check-gqa && ${1:-} != --check-mel && $# -lt 2 ]] ||
   [[ ${1:-} == --choose-meeting && $# -lt 3 ]]; then
  echo "Usage: $0 --check-amx | --check-gqa | --check-mel | [--no-reference] [--compare] meeting.wav new-output-directory [options]" >&2
  echo "       $0 --choose-meeting reference.TextGrid sweep-directory [sweep-directory ...] [--require-identical]" >&2
  exit 2
fi
base=$(cd "$(dirname "$0")" && pwd)
# The classic image store and containerd may address the same exported
# platform by different digests. Only use IDs derived from the saved archive.
ids="$base/moss-cpu-8vcpu.id"
candidates=(moss-cpu:8vcpu)
if [[ -e "$ids" ]]; then
  candidates=()
  while IFS= read -r id || [[ -n "$id" ]]; do
    if ! [[ "$id" =~ ^sha256:[0-9a-f]{64}$ ]]; then
      echo "Unexpected image ID in moss-cpu-8vcpu.id" >&2
      exit 2
    fi
    candidates+=("$id")
  done < "$ids"
  if [[ ${#candidates[@]} -eq 0 ]]; then
    echo "Empty image ID file" >&2
    exit 2
  fi
fi
find_loaded_image() {
  local candidate
  for candidate in "${candidates[@]}"; do
    if docker image inspect "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}
if ! image=$(find_loaded_image); then
  docker load -i "$base/moss-cpu-8vcpu.tar" >&2
  if ! image=$(find_loaded_image); then
    echo "Loaded image does not match the exported IDs. Check the archive and ID file." >&2
    exit 1
  fi
fi
if [[ ${1:-} == --check-amx || ${1:-} == --check-gqa || ${1:-} == --check-mel ]]; then
  action=${1#--}
  set -- "$action"
  if [[ $action != check-mel ]]; then set -- "$@" --full; fi
  exec docker run --rm --pull never --platform linux/amd64 --network none \
    --env MOSS_ISA --env MOSS_TRANSLATED_TEST --read-only --cap-drop ALL \
    --security-opt no-new-privileges "$image" "$@"
fi
if [[ ${1:-} == --choose-meeting ]]; then
  grid=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
  if [ ! -f "$grid" ]; then echo "Missing TextGrid: $grid" >&2; exit 2; fi
  shift 2
  mounts=( -v "$grid:/reference.TextGrid:ro" )
  paths=()
  identical=no
  for folder in "$@"; do
    if [[ $folder == --require-identical ]]; then identical=yes; continue; fi
    source_dir=$(cd "$folder" && pwd)
    path="/sweep-${#paths[@]}"
    mounts+=(-v "$source_dir:$path:ro")
    paths+=("$path")
  done
  if [[ ${#paths[@]} == 0 ]]; then echo "Missing sweep directory" >&2; exit 2; fi
  if [[ $identical == yes ]]; then paths+=(--require-identical); fi
  exec docker run --rm --pull never --platform linux/amd64 --network none \
    --read-only --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" "${mounts[@]}" "$image" \
    choose-meeting /reference.TextGrid "${paths[@]}"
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
if [[ $reference == yes && -f "${input%.*}.TextGrid" ]]; then
  mounts+=(-v "${input%.*}.TextGrid:/reference.TextGrid:ro")
  extra+=(--textgrid /reference.TextGrid)
fi
# Only bind the requested vocabulary file. Keep its contents out of Docker arguments.
options=()
terms=
while (( $# )); do
  case "$1" in
    --hotwords-file|--hotwords-file=*)
      if [[ -n "$terms" ]]; then echo "Specify one hotword file" >&2; exit 2; fi
      if [[ "$1" == --hotwords-file ]]; then
        if (( $# < 2 )); then echo "Missing hotword file" >&2; exit 2; fi
        shift
        terms=$1
      else
        terms=${1#*=}
      fi
      if [[ ! -f "$terms" || ! -r "$terms" ]]; then echo "Cannot read hotword file" >&2; exit 2; fi
      terms=$(cd "$(dirname "$terms")" && pwd)/$(basename "$terms")
      mounts+=(-v "$terms:/hotwords.txt:ro")
      options+=(--hotwords-file /hotwords.txt) ;;
    *) options+=("$1") ;;
  esac
  shift
done
if (( ${#options[@]} )); then set -- "${options[@]}"; fi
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
