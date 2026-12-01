#!/bin/bash
# cap.sh <outdir> <map> <frames> <timeout-s> [extra q2rtx args...]: run the patched Q2RTX on lavapipe under a private Xvfb
# at 320x240, ray-query API, sound off, fresh homedir, with a GFXReconstruct capture of <frames> (GFXRECON_CAPTURE_FRAMES
# syntax, e.g. 60-62; empty = no capture layer). Extra args go after the defaults (e.g. +set flt_enable 0). See env.sh.
O=$(readlink -m $1); MAP=$2; FR=$3; TO=$4; shift 4
D=$(dirname "$(readlink -f "$0")"); DRV=lvp; . $D/env.sh
mkdir -p $O; rm -rf $O/home; mkdir -p $O/home
LAY=
if [ -n "$FR" ]; then
  LAY="VK_LAYER_PATH=$GFXR/share/vulkan/explicit_layer.d VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct GFXRECON_CAPTURE_FILE=$O/trace.gfxr GFXRECON_CAPTURE_FILE_TIMESTAMP=false GFXRECON_CAPTURE_FRAMES=$FR GFXRECON_CAPTURE_COMPRESSION_TYPE=ZSTD GFXRECON_LOG_LEVEL=info GFXRECON_LOG_FILE=$O/gfxr_capture.log"
  # the GFXR layer manifest names a bare library: put the layer's lib dir on the library path
  VKENV="${VKENV/LD_LIBRARY_PATH=/LD_LIBRARY_PATH=$GFXR/lib64:}"
fi
# in_enable 0 crashes Q2RTX (IN_Activate NULL), so input stays on; cap_one.sh neutralises it instead.
ARGS="+set basedir $Q2W/run +set homedir $O/home +set s_enable 0 +set ray_tracing_api query +set vid_fullscreen 0 +set vid_geometry 320x240+0+0 +set logfile 1 $* +map $MAP"
echo "DRV=lvp MESA_PREFIX=$MESA_PREFIX MAP=$MAP FR=$FR ARGS=$ARGS" > $O/settings.txt
cd $Q2W/run; t0=$(date +%s)
env $VKENV $LAY timeout -s KILL $TO nice -n 15 $D/xrun.sh $O 320x240 ./q2rtx $ARGS > $O/run.log 2>&1
rc=$?; echo "rc=$rc secs=$(( $(date +%s) - t0 ))" | tee $O/rc.txt
