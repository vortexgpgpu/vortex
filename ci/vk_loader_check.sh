#!/bin/bash
# Print the Vulkan loader a Vulkan test or CTS run will load, and fail with a
# clear message when it is older than 1.4.333 while the ICD is not robust to it.
#
# Vulkan-Loader before v1.4.333 (EL9 ships 1.4.328.1) closes the ICD twice when
# an allocation fails inside vkCreateInstance (upstream fix dc509c2de). The
# extra dlclose unmaps lavapipe/vortexpipe under a live instance unless the ICD
# is linked with -z nodelete, and the run then crashes (CTS
# api.device_init.create_instance_device_intentional_alloc_fail). The toolchain
# ships a fixed loader: ci/toolchain_install.sh --vulkan-loader.
#
# Usage: vk_loader_check.sh [icd.json]   (default: $VK_ICD_FILENAMES)
# Resolves libvulkan.so.1 the way the dynamic linker does for the caller's
# LD_LIBRARY_PATH (then the ld.so cache). Exit 0: usable; 1: old loader and a
# non-robust ICD; 2: no loader found.

ICD=${1:-${VK_ICD_FILENAMES%%:*}}

LIB=
IFS=: read -ra dirs <<< "${LD_LIBRARY_PATH:-}"
for d in "${dirs[@]}"; do
    [ -n "$d" ] && [ -e "$d/libvulkan.so.1" ] && { LIB=$d/libvulkan.so.1; break; }
done
[ -n "$LIB" ] || LIB=$(ldconfig -p 2>/dev/null | sed -n 's/.*libvulkan\.so\.1 (libc6,x86-64) => //p' | head -1)
if [ -z "$LIB" ]; then
    echo "vk_loader_check: FAIL: no libvulkan.so.1 on LD_LIBRARY_PATH or in the ld.so cache"
    exit 2
fi
REAL=$(readlink -f "$LIB")
VER=$(basename "$REAL" | sed -n 's/^libvulkan\.so\.\([0-9][0-9.]*\)$/\1/p')
[ -n "$VER" ] || VER=$(strings -a "$REAL" 2>/dev/null | sed -n 's/^.*Vulkan Loader Version \([0-9][0-9.]*\).*$/\1/p' | head -1)

ROBUST=no
if [ -n "$ICD" ] && [ -f "$ICD" ]; then
    so=$(sed -n 's/.*"library_path"[^"]*"\([^"]*\)".*/\1/p' "$ICD" | head -1)
    case $so in /*) ;; *) so=$(dirname "$ICD")/$so ;; esac
    readelf -d "$so" 2>/dev/null | grep -q 'FLAGS_1.*NODELETE' && ROBUST=yes
fi

echo "vk_loader_check: loader $REAL (version ${VER:-unknown}); ICD ${ICD:-none} nodelete=$ROBUST"
older=1
if [ -n "$VER" ]; then
    [ "$(printf '%s\n1.4.333\n' "$VER" | sort -V | head -1)" = 1.4.333 ] && older=0
fi
if [ $older = 1 ] && [ $ROBUST = no ]; then
    echo "vk_loader_check: FAIL: Vulkan loader ${VER:-of unknown version} is older than 1.4.333 and the ICD is not linked"
    echo "  with -z nodelete: an allocation failure in vkCreateInstance unmaps the ICD under a live instance."
    echo "  Install the toolchain loader (ci/toolchain_install.sh --vulkan-loader) and put"
    echo "  \$TOOLDIR/vulkan-loader/lib first on LD_LIBRARY_PATH (tests/vulkan/common.mk does), or use a"
    echo "  Mesa whose libvulkan_lvp.so is linked with -z nodelete."
    exit 1
fi
exit 0
