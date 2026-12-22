#!/usr/bin/env bash
# Optional instruction-level test. AMX silicon is not required on the host.
set -euo pipefail
if [[ $# != 2 || ! -x "$1" ]]; then
  echo 'Usage: run.sh LINUX_X86_64_MOSS_CHECK_AMX WORK_DIR' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
binary=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
gqa=
if [[ -n ${MOSS_GQA_CHECK:-} ]]; then
  test -x "$MOSS_GQA_CHECK"
  gqa=$(cd "$(dirname "$MOSS_GQA_CHECK")" && pwd)/$(basename "$MOSS_GQA_CHECK")
fi
mkdir -p "$2"
work=$(cd "$2" && pwd)
cd "$work"
src=$work/bochs-src
obj=$src/bochs
rev=cd8828ff9a2d9c0cc35075aba8ac53a9029cce72
if [[ ! -d "$src" ]]; then
  git init -q "$src"
  git -C "$src" fetch --depth=1 --no-tags "${BOCHS_REPO:-https://github.com/bochs-emu/Bochs.git}" "$rev"
  git -C "$src" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
if git -C "$src" apply --check --unidiff-zero "$here/bochs-amx.patch" 2>/dev/null; then
  git -C "$src" apply --unidiff-zero "$here/bochs-amx.patch"
else
  git -C "$src" apply -R --check --unidiff-zero "$here/bochs-amx.patch"
fi
if [[ ! -x "$obj/bochs" ]]; then
  (
    cd "$obj"
    CXXFLAGS="-O2 -std=c++17" CFLAGS="-O2" ./configure \
      --enable-x86-64 --enable-cpu-level=6 --enable-avx --enable-evex --enable-amx \
      --enable-long-phy-address --enable-protection-keys --enable-memtype \
      --with-nogui --disable-docbook --enable-smp --enable-logging --disable-plugins
    make -j "${BUILD_JOBS:-4}" bochs
  ) >build-bochs.log 2>&1 || { tail -20 build-bochs.log; exit 1; }
fi
tools=${BOCHS_TOOLS:-moss-bochs-tools:cd8828f}
if ! docker image inspect "$tools" >/dev/null 2>&1; then
  docker build -t "$tools" "$here"
fi
dest=$(mktemp -d "$work/run-XXXXXX")
echo "Logs in $dest"
cp "$here/init" "$dest/init"
mkdir "$dest/test"
cp "$binary" "$dest/test/check-amx"
if [[ -n "$gqa" ]]; then cp "$gqa" "$dest/test/check-gqa"; fi
if [[ ${MOSS_TEST_PROBE:-0} == 1 ]]; then
  # Run the unmodified dependency-free guest preflight before the C++ test.
  mkdir -p "$dest/probe/check"
  cp "$here"/../{probe_amx,host,launch,review}.py "$dest/probe/check/"
  docker run --rm --platform linux/amd64 --network none -v "$dest/probe:/out" \
    -w /out python:3.12-slim-bookworm sh -ec '
    mkdir -p usr/local/bin usr/local/lib usr/bin lib
    cp /usr/local/bin/python3.12 usr/local/bin/
    cp -a /usr/local/lib/libpython3.12.so.1.0 /usr/local/lib/python3.12 usr/local/lib/
    cp /usr/bin/lscpu usr/bin/
    for f in libffi.so.8 libcrypto.so.3 libz.so.1 libsmartcols.so.1; do
      cp -L "/lib/x86_64-linux-gnu/$f" lib/
    done
  '
fi
docker run --rm --network none -v "$dest:/out" -w /out "$tools" sh -ec '
mkdir -p iso root/bin root/test root/dev root/sys root/proc root/tmp root/lib64 root/lib
cp /kernel/bin/busybox root/bin/
cp init root/init;chmod +x root/init
ln -s busybox root/bin/sh
lib=/usr/x86_64-linux-gnu/lib
test -d "$lib" || lib=/lib/x86_64-linux-gnu
cp -L "$lib/ld-linux-x86-64.so.2" root/lib64/
for f in libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6; do cp -L "$lib/$f" root/lib/;done
cp -a test/. root/test/
if [ -d probe ]; then cp -a probe/. root/; fi
(cd root; find . | cpio --quiet -o -H newc) >iso/root.cpio
cp /kernel/boot/vmlinuz-* iso/linux
cp /usr/lib/ISOLINUX/isolinux.bin /usr/lib/syslinux/modules/bios/ldlinux.c32 iso/
cat >iso/isolinux.cfg <<EOF
serial 0 115200
console 0
prompt 0
timeout 1
default linux
label linux
  kernel linux
  initrd root.cpio
  append console=ttyS0,115200 earlyprintk=ttyS0,115200 loglevel=7 clearcpuid=580 nokaslr maxcpus=1 lpj=200000 tsc_early_khz=50000 tsc=reliable rdinit=/init panic=0 random.trust_cpu=on
EOF
xorriso -as mkisofs -quiet -o moss.iso -b isolinux.bin -c boot.cat -no-emul-boot -boot-load-size 4 -boot-info-table iso
'
cd "$dest"
cat >run.bxrc <<EOF
display_library: nogui
cpu: model=sapphire_rapids, count=1, ips=50000000, reset_on_triple_fault=0, ignore_bad_msrs=1
memory: guest=1024, host=1024
clock: sync=none
romimage: file="$obj/bios/BIOS-bochs-latest",options=fastboot
vgaromimage: file="$obj/bios/VGABIOS-lgpl/VGABIOS-lgpl-latest.bin"
boot: cdrom
ata0-master: type=cdrom, path="$dest/moss.iso", status=inserted
com1: enabled=1, mode=file, dev="$dest/serial.log"
log: vm.log
panic: action=fatal
info: action=report
debug: action=ignore
EOF
"$obj/bochs" -q -f run.bxrc </dev/null >bochs.log 2>&1 || true
tail -6 bochs.log|cut -c1-115
tail -12 serial.log |cut -c1-125
grep -q 'END MOSS AMX rc=0' serial.log
grep -q 'AMX first-use XFD #NM' vm.log
grep -q 'AMX_OK engine=hardware cases=135 values=204480' serial.log
grep -q 'AMX_ATTN_OK engine=hardware cases=6 values=25856' serial.log
if [[ -n "$gqa" ]]; then
  grep -q 'GQA_OK cases=24 values=196608 .*width=16' serial.log
fi
if [[ ${MOSS_TEST_PROBE:-0} == 1 ]]; then
  grep -q '"candidate": true' serial.log
  grep -q '"guest_cpus": 1,' serial.log
  grep -q '"eight_vcpu_visible": false' serial.log
fi
echo 'Emulated Linux AMX passed. No native throughput was measured.'
