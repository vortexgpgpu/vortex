#!/bin/bash
# Copyright © 2026  Vortex GPGPU
# SPDX-License-Identifier: MIT
#
# usage: ci/pvr_app.sh <Example> <size> <frame>
#
# Runs one PowerVR SDK Vulkan example (the SDK's X11 build, binary
# Vulkan<Example> plus Assets_Vulkan<Example>) on vortexpipe + SimX under a
# private Xvfb, at <size>x<size>, rendering frames 0..<frame> and capturing
# <frame>. Run from a configured build dir: the SimX runtime is rebuilt there
# with $CONFIGS, as a make-run vulkan test does.
#
# Passes when the app exits 0, writes the frame's screenshot, retires
# instructions on the device, and vortexpipe reports no error.
#
# Needs (opt-in tier `apps`):
#   PVR_SDK_BIN    directory holding Vulkan<Example> and Assets_Vulkan<Example>
#   PVR_MESA_PATH  a Mesa install with vortexpipe and the X11 WSI (default MESA_PATH)
#   Xvfb on PATH
set -u
EX=$1; SZ=$2; F=$3
B=$PWD
: "${PVR_SDK_BIN:?set PVR_SDK_BIN to the PowerVR SDK Vulkan examples (X11 build)}"
MP=${PVR_MESA_PATH:-${MESA_PATH:?set PVR_MESA_PATH to an X11 Mesa install with vortexpipe}}
cfg() { sed -n "s/^$1 *?= *//p" $B/config.mk | head -1; }
TOOLDIR=${TOOLDIR:-$(cfg TOOLDIR)}
VORTEX_HOME=${VORTEX_HOME:-$(cfg VORTEX_HOME)}
XLEN=${XLEN:-$(cfg XLEN)}
BIN=$PVR_SDK_BIN/Vulkan$EX
[ -x "$BIN" ] || { echo "FAIL: no PowerVR example $BIN"; exit 2; }
command -v Xvfb > /dev/null || { echo "FAIL: Xvfb not found"; exit 2; }

make -C $B/sw/runtime/stub DESTDIR=$B/sw/runtime > /dev/null || exit 2
make -C $B/sw/runtime/simx DESTDIR=$B/sw/runtime > /dev/null || exit 2

O=$B/ci_out/pvr_$EX; rm -rf $O; mkdir -p $O/lib
cp $BIN $O/
[ -e $PVR_SDK_BIN/Assets_Vulkan$EX ] && ln -s $PVR_SDK_BIN/Assets_Vulkan$EX $O/
# The examples dlopen the unversioned loader name: the toolchain's loader
# (ci/toolchain_install.sh --vulkan-loader), else the host's.
LV=$TOOLDIR/vulkan-loader/lib/libvulkan.so.1
[ -e $LV ] || LV=$(ldconfig -p | sed -n 's/.*libvulkan\.so\.1 (libc6,x86-64) => //p' | head -1)
[ -n "$LV" ] && ln -s $LV $O/lib/libvulkan.so

exec 9> >(cat > $O/xvfb.dpy)
Xvfb -displayfd 9 -screen 0 ${SZ}x${SZ}x24 -nolisten tcp > $O/xvfb.log 2>&1 &
XP=$!
exec 9>&-
n=
for _ in $(seq 300); do n=$(head -1 $O/xvfb.dpy 2>/dev/null); [ -n "$n" ] && break; sleep 0.1; done
[ -z "$n" ] && { echo "FAIL: Xvfb did not start"; kill $XP; exit 2; }

cd $O
env DISPLAY=:$n VK_ICD_FILENAMES=$MP/share/vulkan/icd.d/lvp_icd.x86_64.json GALLIUM_DRIVER=vortexpipe \
  MESA_VORTEX_XLEN=$XLEN MESA_VORTEX_STRICT=1 VORTEX_HOME=$VORTEX_HOME VORTEX_TOOLDIR=$TOOLDIR \
  VORTEX_BUILD=$B VORTEX_DRIVER=simx \
  LD_LIBRARY_PATH=$O/lib:$MP/lib:$TOOLDIR/llvm-vortex/lib:$B/sw/runtime \
  ./Vulkan$EX -width=$SZ -height=$SZ -fft=16 -c=$F -qaf=$F -vsync=off > run.log 2>&1
rc=$?
kill $XP 2> /dev/null; wait $XP 2> /dev/null
grep -E '^PERF: |Assertion failed|MESA: error' run.log
[ $rc -eq 0 ] || { echo "FAIL: Vulkan$EX exited $rc (log $O/run.log)"; exit 1; }
grep -q 'MESA: error' run.log && { echo "FAIL: vortexpipe reported MESA: error"; exit 1; }
grep -qE '^PERF: instrs=[1-9]' run.log || { echo "FAIL: no instructions retired on the device"; exit 1; }
[ -s Vulkan${EX}_f$F.tga ] || { echo "FAIL: frame $F not captured"; exit 1; }
echo "PASSED: Vulkan$EX ${SZ}x$SZ frame $F"
