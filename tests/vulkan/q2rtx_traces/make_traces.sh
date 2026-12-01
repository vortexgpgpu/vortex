#!/bin/bash
# make_traces.sh <tracedir>: the 6 traces (maps demo1..3 x denoiser off/on), frames 60-62 of each, recorded on lavapipe
# with the settings in cap_one.sh. Each lands in <tracedir>/<map>_<off|on>/trace_frames_60_through_62.gfxr (~285-305 MB).
# GFXR frame numbers are 1-based presents from process start; with fixedtime 100 the level is loaded and auto-exposure
# and temporal history have settled well before frame 60. Keep the traces outside this repository (game content).
T=$(readlink -m "${1:?usage: make_traces.sh <tracedir>}"); D=$(dirname "$(readlink -f "$0")")
for v in off on; do for m in demo1 demo2 demo3; do $D/cap_one.sh $T/${m}_$v $m 60-62 $v & done; wait; done
