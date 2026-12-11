# env.sh: environment shared by cap.sh and rep.sh (sourced; set DRV=lvp|vp first).
# Required:
#   Q2W            work directory made by fetch_build.sh (src/, build/, inst/gfxr, run/, local/, tmpdir/)
#   MESA_PREFIX    a Mesa install with lavapipe + vortexpipe and X11 WSI (mesa_gen_x11.sh); holds
#                  share/vulkan/icd.d/lvp_icd.x86_64.json and lib/
#   VORTEX_HOME    the vx tree the Mesa was built against
#   VORTEX_BUILD   a SimX runtime build dir of that tree (e.g. build_vkrhf4); libvulkan_lvp.so links its
#                  sw/runtime/libvortex.so, so lavapipe needs it too
#   VORTEX_TOOLDIR the Vortex toolchain dir (llvm-vortex/lib is on the library path)
# Optional: VORTEXPIPE_CACHE_DIR (default $Q2W/vpcache).
: "${Q2W:?set Q2W to the fetch_build.sh work directory}"
: "${MESA_PREFIX:?set MESA_PREFIX to the Mesa install (mesa_gen_x11.sh)}"
: "${VORTEX_HOME:?set VORTEX_HOME}" "${VORTEX_BUILD:?set VORTEX_BUILD}" "${VORTEX_TOOLDIR:?set VORTEX_TOOLDIR}"
GFXR=$Q2W/inst/gfxr
export TMPDIR=$Q2W/tmpdir
GD=vortexpipe; [ "$DRV" = lvp ] && GD=llvmpipe
# MESA_VORTEX_STRICT=1: vortexpipe refuses to hand work back to llvmpipe, so every Vortex frame is SimX's.
VKENV="VK_ICD_FILENAMES=$MESA_PREFIX/share/vulkan/icd.d/lvp_icd.x86_64.json GALLIUM_DRIVER=$GD MESA_VORTEX_XLEN=32 \
MESA_VORTEX_STRICT=1 VORTEX_HOME=$VORTEX_HOME VORTEX_TOOLDIR=$VORTEX_TOOLDIR VORTEX_BUILD=$VORTEX_BUILD VORTEX_DRIVER=simx \
VORTEXPIPE_CACHE_DIR=${VORTEXPIPE_CACHE_DIR:-$Q2W/vpcache} \
LD_LIBRARY_PATH=$Q2W/local/lib:$MESA_PREFIX/lib:$VORTEX_TOOLDIR/llvm-vortex/lib:$VORTEX_BUILD/sw/runtime"
