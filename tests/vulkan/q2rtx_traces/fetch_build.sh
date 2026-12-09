#!/bin/bash
# fetch_build.sh <workdir>: fetch and build everything needed to record and replay the Q2RTX traces, from public sources.
# Nothing is redistributed: the game data stays under its own licence in <workdir>/game and never enters this repo.
# Pinned inputs:
#   Quake II RTX source  https://github.com/NVIDIA/Q2RTX tag v1.8.1 (commit 2ab526ae), GPL v2, with its submodules
#   Quake II RTX release https://github.com/NVIDIA/Q2RTX/releases/download/v1.8.1/q2rtx-1.8.1-linux.tar.gz
#                        sha256 31dfd0a924366272161d3e1ff728e8f1ae8304142e3ce954d0fa73d9ff5b7562 (= GitHub asset digest);
#                        its baseq2/pak0.pak holds the free Quake II demo levels: maps demo1, demo2, demo3 (= base1..3)
#   GFXReconstruct       https://github.com/LunarG/gfxreconstruct tag vulkan-sdk-1.4.328.1 (614fbd3)
#   xcb-util-keysyms     0.4.0, header only (GFXR needs xcb_keysyms.h; the .so.1 is the system one)
#                        sha256 0ef8490ff1dede52b7de533158547f8b454b241aa3e4dcca369507f66f216dd9
# Patches (this directory): q2rtx_local.patch, gfxr_local.patch (see README.md).
# Optional: Q2_X11=<prefix> with X11/xcb development headers and libraries when the host has none installed.
# Builds use nice -j4; on a shared host run this script inside your memory-capped cgroup.
set -e
W=$(readlink -m "${1:?usage: fetch_build.sh <workdir>}"); R=$(dirname "$(readlink -f "$0")"); X=${Q2_X11:-}
mkdir -p $W/src $W/dl $W/game $W/local/include/xcb $W/local/lib $W/tmpdir; export TMPDIR=$W/tmpdir
cd $W/src
[ -d q2rtx ] || { git clone -q --branch v1.8.1 https://github.com/NVIDIA/Q2RTX.git q2rtx
  [ "$(git -C q2rtx rev-parse --short=8 HEAD)" = 2ab526ae ] || { echo "Q2RTX v1.8.1 is not 2ab526ae" >&2; exit 1; }
  git -C q2rtx submodule update --init --recursive --depth 50; git -C q2rtx apply $R/q2rtx_local.patch; }
[ -d gfxr ] || { git clone -q --branch vulkan-sdk-1.4.328.1 https://github.com/LunarG/gfxreconstruct.git gfxr
  [ "$(git -C gfxr rev-parse --short=7 HEAD)" = 614fbd3 ] || { echo "GFXR vulkan-sdk-1.4.328.1 is not 614fbd3" >&2; exit 1; }
  git -C gfxr submodule update --init --recursive; git -C gfxr apply $R/gfxr_local.patch; }
cd $W/dl
[ -f q2rtx-1.8.1-linux.tar.gz ] || curl -sSLO https://github.com/NVIDIA/Q2RTX/releases/download/v1.8.1/q2rtx-1.8.1-linux.tar.gz
echo "31dfd0a924366272161d3e1ff728e8f1ae8304142e3ce954d0fa73d9ff5b7562  q2rtx-1.8.1-linux.tar.gz" | sha256sum -c -
[ -f xcb-util-keysyms-0.4.0.tar.bz2 ] || curl -sSLO https://xorg.freedesktop.org/releases/individual/xcb/xcb-util-keysyms-0.4.0.tar.bz2
echo "0ef8490ff1dede52b7de533158547f8b454b241aa3e4dcca369507f66f216dd9  xcb-util-keysyms-0.4.0.tar.bz2" | sha256sum -c -
tar xjf xcb-util-keysyms-0.4.0.tar.bz2 -O xcb-util-keysyms-0.4.0/keysyms/xcb_keysyms.h > $W/local/include/xcb/xcb_keysyms.h
ln -sf /usr/lib64/libxcb-keysyms.so.1 $W/local/lib/libxcb-keysyms.so; ln -sf /usr/lib64/libvulkan.so.1 $W/local/lib/libvulkan.so
[ -d $W/game/q2rtx ] || tar xzf q2rtx-1.8.1-linux.tar.gz -C $W/game
XI=; XL=; XP="$W/local"
[ -n "$X" ] && { XI="-I$X/include"; XL="-L$X/lib -Wl,-rpath,$X/lib"; XP="$W/local;$X"; }
# GFXReconstruct: zstd on, lz4 off, xcb/xlib WSI, no Wayland/OpenXR/tocpp.
cmake -S $W/src/gfxr -B $W/build/gfxr -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$W/inst/gfxr \
  -DLZ4_OPTIONAL=ON -DCMAKE_DISABLE_FIND_PACKAGE_LZ4=ON -DBUILD_WSI_WAYLAND_SUPPORT=OFF -DGFXRECON_ENABLE_OPENXR=OFF \
  -DGFXRECON_TOCPP_SUPPORT=OFF -DBUILD_WERROR=OFF -DCMAKE_PREFIX_PATH="$XP" \
  -DCMAKE_CXX_FLAGS="-I$W/local/include $XI" -DCMAKE_C_FLAGS="-I$W/local/include $XI" \
  -DCMAKE_EXE_LINKER_FLAGS="$XL" -DCMAKE_SHARED_LINKER_FLAGS="$XL"
nice ninja -j4 -C $W/build/gfxr; ninja -C $W/build/gfxr install
# Q2RTX: bundled SDL2/zlib/curl/glslang (openal-soft is always linked; sound is off at run time), GL renderer off.
cmake -S $W/src/q2rtx -B $W/build/q2rtx -G Ninja -DCMAKE_BUILD_TYPE=Release -DCONFIG_GL_RENDERER=OFF \
  -DCMAKE_PREFIX_PATH="$XP" ${X:+-DX11_INCLUDE_DIR=$X/include} -DCMAKE_C_FLAGS="$XI" -DCMAKE_CXX_FLAGS="$XI" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$W/local/lib $XL" -DCMAKE_SHARED_LINKER_FLAGS="-L$W/local/lib $XL"
nice ninja -j4 -C $W/build/q2rtx; nice ninja -j4 -C $W/build/q2rtx shaders
# Run directory: release data + this build's binaries and SPIR-V (the release shaders.pkz is left out on purpose:
# the patched build's own shaders are the ones recorded).
G=$W/game/q2rtx/baseq2; S=$W/src/q2rtx; mkdir -p $W/run/baseq2; ln -sfn $S/q2rtx $W/run/q2rtx
for f in pak0.pak blue_noise.pkz q2rtx_media.pkz players; do ln -sfn $G/$f $W/run/baseq2/$f; done
for f in maps materials pics prefetch.txt pt_toggles.cfg q2rtx.cfg q2rtx.menu gamex86_64.so shader_vkpt; do ln -sfn $S/baseq2/$f $W/run/baseq2/$f; done
echo FETCH_BUILD_DONE
