#!/bin/bash
# rep.sh <lvp|vp> <trace.gfxr> <outdir> <timeout-s> [extra gfxrecon-replay args...]: replay a trace with an offscreen
# swapchain (no X server) and a PNG screenshot of every frame (shot_frame_1..3.png = trace frames 60..62), on lavapipe
# (lvp) or on vortexpipe + SimX (vp, MESA_VORTEX_STRICT=1), from the same Mesa install (env.sh). Always pass -m rebind:
# the default allocator claims the opaque capture addresses and skips buffer-device-address / acceleration-structure
# address replacement, which crashes any cross-process replay of these traces. Writes settings.txt, replay.log, rc.txt,
# and stamps.txt (wall clock at start, state loaded, each screenshot, exit).
DRV=$1; TR=$(readlink -m $2); O=$(readlink -m $3); TO=$4; shift 4
D=$(dirname "$(readlink -f "$0")"); . $D/env.sh
mkdir -p $O; rm -f $O/*.png; S=$O/stamps.txt
echo "DRV=$DRV MESA_PREFIX=$MESA_PREFIX VORTEX_BUILD=$VORTEX_BUILD TRACE=$TR ARGS=$*" > $O/settings.txt
echo "start $(date +%s) $(date +%H:%M:%S)" > $S
cd $O; t0=$(date +%s)
env $VKENV timeout -s KILL $TO nice -n 15 $GFXR/bin/gfxrecon-replay --swapchain offscreen --screenshot-all \
  --screenshot-format png --screenshot-dir $O --screenshot-prefix shot --log-level info "$@" $TR > $O/replay.log 2>&1 &
R=$!; loaded=0; n=0
while kill -0 $R 2>/dev/null; do
  if [ $loaded = 0 ] && grep -q "Finished loading state" $O/replay.log 2>/dev/null; then echo "loaded $(date +%s) $(date +%H:%M:%S)" >> $S; loaded=1; fi
  c=$(ls $O/shot_frame_*.png 2>/dev/null | wc -l); [ $c -gt $n ] && { echo "frame$c $(date +%s) $(date +%H:%M:%S)" >> $S; n=$c; }
  sleep 5
done
wait $R; rc=$?; echo "exit $(date +%s) $(date +%H:%M:%S)" >> $S
echo "rc=$rc secs=$(( $(date +%s) - t0 ))" | tee $O/rc.txt
