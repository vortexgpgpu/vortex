#!/bin/bash
# xrun.sh <outdir> <WxH> <cmd...>: run cmd on a private Xvfb. The server picks a free display (-displayfd), so parallel
# runs never collide; only the Xvfb this script started is stopped.
O=$1; G=$2; shift 2
exec 9> >(cat > $O/xvfb.dpy)
Xvfb -displayfd 9 -screen 0 ${G}x24 -nolisten tcp > $O/xvfb.log 2>&1 &
XP=$!
exec 9>&-
for i in $(seq 300); do n=$(head -1 $O/xvfb.dpy 2>/dev/null); [ -n "$n" ] && break; sleep 0.1; done
[ -z "$n" ] && { echo "xrun: Xvfb did not start" >&2; kill $XP 2>/dev/null; exit 125; }
DISPLAY=:$n "$@"; rc=$?
kill $XP 2>/dev/null; wait $XP 2>/dev/null
exit $rc
