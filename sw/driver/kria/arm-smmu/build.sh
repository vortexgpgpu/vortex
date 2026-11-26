#!/bin/bash
# Builds arm_smmu.ko, the Linux driver of the Zynq UltraScale+ SMMU (Arm
# MMU-500), for a kernel that does not ship it: the Kria Ubuntu kernel builds
# only the SMMUv3 driver. The sources are those of the running kernel's own
# package (orig tarball plus the Ubuntu diff), fetched and checked here, never
# kept in this repository.
#
# Usage: build.sh <work dir> [make args...]
#   KDIR   kernel headers tree (default /lib/modules/$(uname -r)/build)
#   KVER   Ubuntu source version (default 6.8.0-1036.37, linux-xilinx)
#   Cross build: build.sh <work> ARCH=arm64 CROSS_COMPILE=<prefix> CC=<prefix>gcc
#   (a headers tree from the distribution package needs host_tools.sh first).

set -euo pipefail

WORK=${1:?usage: build.sh <work dir> [make args...]}
shift
KDIR=${KDIR:-/lib/modules/$(uname -r)/build}
KVER=${KVER:-6.8.0-1036.37}
POOL=${POOL:-http://ports.ubuntu.com/ubuntu-ports/pool/universe/l/linux-xilinx}
SRC_DIR=$(cd "$(dirname "$0")" && pwd)

UPSTREAM=${KVER%%-*}
ORIG=linux-xilinx_${UPSTREAM}.orig.tar.gz
DIFF=linux-xilinx_${KVER}.diff.gz

# Checksums from the noble-updates Sources index of the pinned version.
declare -A SHA256=(
    [linux-xilinx_6.8.0.orig.tar.gz]=26512115972bdf017a4ac826cc7d3e9b0ba397d4f85cd330e4e4ff54c78061c8
    [linux-xilinx_6.8.0-1036.37.diff.gz]=c4153e2477adcabcef15fdd2b0f8ae4107f778297d614ab83fe180e4b8fecf7f
)

mkdir -p "$WORK/dl"
for f in "$ORIG" "$DIFF"; do
    if [ ! -f "$WORK/dl/$f" ]; then
        curl -sSfL -o "$WORK/dl/$f.part" "$POOL/$f"
        mv "$WORK/dl/$f.part" "$WORK/dl/$f"
    fi
    want=${SHA256[$f]:-}
    if [ -z "$want" ]; then
        echo "no pinned checksum for $f; add it from the Sources index" >&2
        exit 1
    fi
    echo "$want  $WORK/dl/$f" | sha256sum -c --quiet -
done

# drivers/iommu of the kernel the package builds: upstream plus the Ubuntu
# changes to that directory.
TREE="$WORK/linux"
rm -rf "${TREE:?}"
mkdir -p "$TREE"
tar xzf "$WORK/dl/$ORIG" -C "$TREE" --strip-components=1 "linux-${UPSTREAM%.0}/drivers/iommu"
zcat "$WORK/dl/$DIFF" | python3 -I "$SRC_DIR/filter_diff.py" drivers/iommu/ > "$WORK/iommu.diff"
patch -s -p1 -d "$TREE" < "$WORK/iommu.diff"

# The module builds in a copy of the directory layout, so the sources' own
# relative includes (../../dma-iommu.h) resolve as in the kernel tree.
BUILD="$WORK/module"
rm -rf "${BUILD:?}"
mkdir -p "$BUILD/drivers/iommu/arm/arm-smmu"
cp "$TREE"/drivers/iommu/*.h "$BUILD/drivers/iommu/"
cp "$TREE"/drivers/iommu/arm/arm-smmu/arm-smmu.{c,h} \
   "$TREE"/drivers/iommu/arm/arm-smmu/arm-smmu-impl.c \
   "$TREE"/drivers/iommu/arm/arm-smmu/arm-smmu-nvidia.c \
   "$BUILD/drivers/iommu/arm/arm-smmu/"
cp "$SRC_DIR/Kbuild" "$BUILD/Kbuild"

make -C "$KDIR" M="$BUILD" "$@" modules
echo "built $BUILD/arm_smmu.ko"
