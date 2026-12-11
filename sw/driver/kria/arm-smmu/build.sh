#!/bin/bash
# Builds arm_smmu.ko, the Linux driver of the Zynq UltraScale+ SMMU (Arm
# MMU-500), for a kernel that does not ship it: the Kria Ubuntu kernel builds
# only the SMMUv3 driver. The sources are those of the running kernel's own
# package (orig tarball plus the Ubuntu diff), fetched and checked here, never
# kept in this repository.
#
# Usage: build.sh <work dir> [make args...]
#   KDIR   kernel headers tree (default /lib/modules/$(uname -r)/build)
#   KVER   Ubuntu source version (see ../kernel_src.sh)
#   Cross build: build.sh <work> ARCH=arm64 CROSS_COMPILE=<prefix> CC=<prefix>gcc
#   (a headers tree from the distribution package needs host_tools.sh first).

set -euo pipefail

WORK=${1:?usage: build.sh <work dir> [make args...]}
shift
KDIR=${KDIR:-/lib/modules/$(uname -r)/build}
SRC_DIR=$(cd "$(dirname "$0")" && pwd)

# drivers/iommu of the kernel the package builds.
TREE=$("$SRC_DIR/../kernel_src.sh" "$WORK" drivers/iommu | tail -1)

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
