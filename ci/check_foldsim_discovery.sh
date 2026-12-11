#!/bin/bash
# CI guard: Vortex hands Foldsim no list of its own modules.
#
# Foldsim finds the classes to fold and the units to lift in the RTL itself
# (foldsim --discover, foldsim-lift --discover). Vortex adds, renames and
# removes modules all the time, so a hand-kept list (a Foldsim manifest, a
# class list, a lift list) falls behind the RTL: a class it misses is
# flattened (an h100 build once took 7,187 s instead of 234 s for one missing
# cache-bank class), and a module it names that the RTL no longer builds
# stops the flow. This check fails on any such list coming back:
#
#   - a Foldsim manifest file (*.toml under hw/syn/foldsim, sim/),
#   - a build or flow variable that carries one (FOLDSIM_MANIFEST,
#     SIM_MANIFEST, FOLDSIM_CLASSES, FOLDSIM_LIFT),
#   - a --manifest, --unit or --class-at given to a Foldsim tool, or a
#     <module>__lift name (a lifted unit named by hand) outside the RTL,
#   - a Foldsim generation without --discover.
#
# A manifest stays a Foldsim feature (an optional override for other
# designs); Vortex does not use one.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
fail=0

report() {
    echo "ERROR: $1" >&2
    echo "$2" | sed 's/^/  /' >&2
    echo >&2
    fail=1
}

# The flows and the scripts and docs that drive them; the RTL and the
# third-party trees are not flow inputs.
SCOPE=(hw/syn sim ci docs Makefile.in config.mk.in configure)
EXCL=(--exclude-dir=third_party --exclude-dir=.git --exclude=check_foldsim_discovery.sh
      --exclude-dir=asap7)

hits=$(find hw/syn/foldsim sim -name '*.toml' 2>/dev/null || true)
[ -n "$hits" ] && report "a Foldsim manifest file in the tree (Foldsim discovers the classes)" "$hits"

hits=$(grep -rnIE '\b(FOLDSIM_MANIFEST|SIM_MANIFEST|FOLDSIM_CLASSES|FOLDSIM_LIFT)\b' "${EXCL[@]}" "${SCOPE[@]}" 2>/dev/null || true)
[ -n "$hits" ] && report "a variable that hands Foldsim a manifest, class list or lift list" "$hits"

hits=$(grep -rnIE '(foldsim|fsim|FOLDSIM|FSIM|foldsim_flow\.py)[^#]*--(manifest|unit|class-at)\b' "${EXCL[@]}" "${SCOPE[@]}" 2>/dev/null || true)
[ -n "$hits" ] && report "a Foldsim tool given --manifest, --unit or --class-at" "$hits"

hits=$(grep -rnIE '\b[A-Za-z_][A-Za-z0-9_]*__lift[A-Za-z0-9_]*\b' "${EXCL[@]}" "${SCOPE[@]}" 2>/dev/null || true)
[ -n "$hits" ] && report "a lifted unit named by hand (<module>__lift): discovery names them" "$hits"

# Every generation the flow runs discovers its classes.
gen=$(grep -nE '^\s+\$\(FOLDSIM\) ' hw/syn/foldsim/Makefile || true)
nodisc=$(echo "$gen" | grep -v -- '--discover' || true)
[ -z "$gen" ] && report "hw/syn/foldsim/Makefile runs no \$(FOLDSIM) generation (the check is stale)" "-"
[ -n "$nodisc" ] && report "a Foldsim generation without --discover in hw/syn/foldsim/Makefile" "$nodisc"

if [ $fail = 0 ]; then
    echo "foldsim discovery guard: OK (no manifest, class list or lift list)"
fi
exit $fail
