FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++-x86-64-linux-gnu ninja-build cmake ca-certificates && rm -rf /var/lib/apt/lists/*
RUN dpkg --add-architecture amd64 && apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends cpio xorriso isolinux syslinux-common vgabios && mkdir -p /tmp/kernel /kernel && cd /tmp/kernel && \
    image=$(apt-cache depends linux-image-cloud-amd64:amd64 | awk '/Depends: linux-image-[0-9]/ {print $2;exit}') && \
    test -n "$image" && echo "image $image" && \
    apt-get download "busybox-static:amd64" "${image%:amd64}:amd64" && \
    for deb in *.deb; do dpkg-deb -x "$deb" /kernel;done && \
    ls /kernel/boot/vmlinuz* /kernel/bin/busybox && sha256sum *.deb > /kernel/downloads.txt && \
    rm -rf /tmp/kernel /kernel/lib/modules /var/lib/apt/lists/*
