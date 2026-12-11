#!/bin/bash
# mesa_gen_x11.sh <mesa-tree> <vx-tree> <build-dir> <install-prefix> <tooldir>: Mesa (lavapipe + vortexpipe) with X11 WSI,
# needed because Q2RTX records through an X11 window (the vortexpipe default build is headless). The result is the
# MESA_PREFIX of env.sh. <vx-tree> must hold build_vkf (a Vulkan-feature build, installed) and build64, as the vx
# snapshot scripts make them. Use the Mesa branch with the three Q2RTX fixes (README.md).
# Optional: BT=<meson buildtype> (default release), LLVM_CONFIG (default <tooldir>/llvm-vortex/bin/llvm-config),
# Q2_PKG_CONFIG_PATH (extra comma-separated pkg-config dirs, e.g. a local X11 prefix).
set -e
MT=$(readlink -m "${1:?usage: mesa_gen_x11.sh <mesa-tree> <vx-tree> <build-dir> <install-prefix> <tooldir>}")
V=$(readlink -m "${2:?vx tree}"); BX=$(readlink -m "${3:?build dir}"); P=$(readlink -m "${4:?install prefix}"); TD=$(readlink -m "${5:?tooldir}")
export LLVM_CONFIG=${LLVM_CONFIG:-$TD/llvm-vortex/bin/llvm-config}
PKG=$V/build_vkf/install/lib/pkgconfig${Q2_PKG_CONFIG_PATH:+,$Q2_PKG_CONFIG_PATH}
OPTS="-Dvortex-path=$V/build_vkf/install -Dvortex-home=$V -Dvortex-build=$V/build_vkf -Dvortex-build64=$V/build64 -Dvortex-tooldir=$TD -Dpkg_config_path=$PKG"
if [ -d $BX ]; then meson configure $BX $OPTS
else
  meson setup $BX $MT -Dbuildtype=${BT:-release} -Dprefix=$P -Dlibdir=lib -Dcpp_rtti=false \
    -Dgallium-drivers=llvmpipe,vortexpipe -Dvulkan-drivers=swrast -Dplatforms=x11 -Dglx=disabled -Degl=disabled -Dgbm=disabled \
    -Dllvm=enabled -Dgallium-extra-hud=false -Dvideo-codecs= $OPTS
fi
nice ninja -j4 -C $BX
nice ninja -C $BX install
echo "installed $P (MESA_PREFIX)"
