#!/bin/sh
# Build the same three ISA targets using Debian GCC on amd64 or arm64.
# Usage inside the compiler image: compile-x86.sh /src /out
set -eu
source_dir=$(cd "$1" && pwd)
mkdir -p "$2"
dest=$(cd "$2" && pwd)
for variant in avx2 avx512 amx; do
  wide=OFF
  tile=OFF
  if [ "$variant" != avx2 ]; then wide=ON; fi
  if [ "$variant" = amx ]; then tile=ON; fi
  # A cross target disables the upstream -march=native even on amd64.
  build=$(mktemp -d)
  cmake -G Ninja -S "$source_dir" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
    -DCMAKE_C_COMPILER=x86_64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=x86_64-linux-gnu-g++ \
    -DCMAKE_ASM_COMPILER=x86_64-linux-gnu-gcc -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
    -DGGML_CPU_REPACK=ON -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DGGML_BMI2=OFF \
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_SSE42=ON -DGGML_AVX=ON \
    -DGGML_AVX512="$wide" -DGGML_AVX512_VNNI="$wide" -DGGML_AVX512_BF16="$wide" \
    -DGGML_AMX_TILE="$tile" -DGGML_AMX_INT8="$tile" -DGGML_AMX_BF16="$tile"
  cmake --build "$build" --target moss-transcribe-cli moss-kernel-bench moss-check-int8 moss-check-amx moss-check-gqa --parallel "${BUILD_JOBS:-4}"
  mkdir -p "$dest/$variant"
  for file in moss-transcribe moss-kernel-bench moss-check-int8 moss-check-amx moss-check-gqa; do
    x86_64-linux-gnu-strip "$build/$file" -o "$dest/$variant/$file"
  done
  rm -rf "$build"
done
