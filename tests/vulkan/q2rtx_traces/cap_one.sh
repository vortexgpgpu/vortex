#!/bin/bash
# cap_one.sh <outdir> <map> <frames> <off|on>: one trace (cap.sh) with the fixed recipe settings; stops the game (its own
# q2rtx PID, numerically validated and matched by this outdir's homedir) once GFXR reports the capture finished.
# fixedtime 100 = deterministic game time (needs cheats 1); in_grab 0 = no pointer warps from Xvfb; sensitivity 0 = the
# view never follows the Xvfb pointer, so every run shows the same view; off = flt_enable 0 + flt_taa 0 (no denoiser, no TAA).
O=$(readlink -m $1); MAP=$2; FR=$3; V=$4
D=$(dirname "$(readlink -f "$0")")
F="+set cheats 1 +set fixedtime 100 +set in_grab 0 +set sensitivity 0"
[ "$V" = off ] && F="$F +set flt_enable 0 +set flt_taa 0"
$D/cap.sh $O $MAP "$FR" 1800 $F &
CP=$!
for i in $(seq 1800); do
  grep -q "Finished recording" $O/gfxr_capture.log 2>/dev/null && break
  kill -0 $CP 2>/dev/null || break
  sleep 1
done
P=$(ps -o pid=,args= -C q2rtx | grep -F "homedir $O/home " | awk '{print $1}')
if [[ "$P" =~ ^[0-9]+$ ]]; then kill $P; echo "stopped q2rtx $P"; fi
wait $CP
ls -la $O/*.gfxr 2>/dev/null; sha256sum $O/*.gfxr 2>/dev/null > $O/trace.sha256
