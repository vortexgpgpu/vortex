#!/bin/bash
# Dispatcher for the FPGA gate (.github/workflows/fpga_gate.yml), run by
# ci/schedule_dispatch.sh every 15 minutes on the host of the self-hosted
# Vivado runner. It goes on only within the gate's slot (ci/schedules.py
# FPGA_GATE, read in UTC, whatever the host's time zone): its 12 h run then
# meets neither sim_parts nor the long tier, which share the runner.
#
# GitHub cannot condition a schedule on the repository, so the workflow has no
# schedule of its own. This dispatches it when no gate run is queued or
# running and either master received an RTL update since the last gated
# commit (the state file the workflow records), or an image is still owed: an
# interrupted build (the run's 12 h cap stopped it; the next run resumes it) or
# a built image whose workloads never ran (ci/fpga_image_gate.py --pending).
# So a 20 h image takes two nights. A quiet night creates no run. `gh` must
# be authenticated with a token that can dispatch workflows on the repository.
#
# See docs/designs/continuous_integration.md §4.4.

set -euo pipefail

REPO="${REPO:-vortexgpgpu/vortex}"
CLONE="$(cd "$(dirname "$0")/.." && pwd)"
STATE="$HOME/.cache/vortex/fpga_gate.${REPO//\//_}.sha"
# RTL updates only: the RTL and its flows (hw/), the configuration TOMLs, and
# what the two images resolve their configuration from -- the flat image's
# profile and the profile it extends, the fold image's base profile, the
# fold image's configs in fpga_gate.yaml -- and the interface check's script.
INPUTS='^(hw/|VX_config\.toml$|VX_types\.toml$|profiles/(u55c_gate|fullgpu32|fullgpu64)\.json$|ci/testcases/fpga_gate\.yaml$|ci/interface_gate\.sh$)'
# hw/ that reaches neither image: the ASIC flows and the unit testbenches
# (RTL_EXCLUDED in ci/fpga_image_gate.py, which leaves them out of a build's
# RTL identity too).
NOT_INPUTS='^hw/(syn/(yosys|synopsys)|unittest)/'

log() {
    echo "$(date -u +%FT%TZ) fpga_gate_dispatch: $*"
}

python3 "$CLONE/ci/schedules.py" --slot-due fpga-gate > /dev/null || exit 0

# A run nobody can pick up waits in the queue until GitHub cancels it.
if ! pgrep -x Runner.Listener > /dev/null; then
    log "the Actions runner is not running on $(hostname); nothing dispatched"
    exit 1
fi

# The concurrency group would serialize a second run, but it would still sit
# in the history as a duplicate.
for status in queued in_progress; do
    n=$(gh api "repos/$REPO/actions/workflows/fpga_gate.yml/runs?branch=master&status=$status" --jq '.total_count')
    if [ "$n" != "0" ]; then
        log "a gate run is already $status; nothing dispatched"
        exit 0
    fi
done

git -C "$CLONE" fetch --quiet origin master
TIP=$(git -C "$CLONE" rev-parse FETCH_HEAD)
LAST=$(cat "$STATE" 2>/dev/null || true)

# A missing or unknown last commit has no diff to read, so it gates.
if [ -n "$LAST" ] && git -C "$CLONE" cat-file -e "${LAST}^{commit}" 2>/dev/null; then
    # The diff is read whole before matching: grep -q would exit at the first
    # match, and under pipefail git's broken pipe would read as no match.
    changed=$(git -C "$CLONE" diff --name-only "$LAST" "$TIP" | grep -vE "$NOT_INPUTS" || true)
    if ! grep -qE "$INPUTS" <<< "$changed"; then
        # No new RTL, but an image the last run left unfinished is resumed.
        # Master's gate reads the build trees: the clone's checkout is not
        # moved (this script runs from it).
        GATE=$(mktemp -d)
        trap 'rm -rf "$GATE"' EXIT
        git -C "$CLONE" archive "$TIP" ci/fpga_image_gate.py ci/testcases/fpga_gate.yaml profiles |
            tar -x -C "$GATE"
        owed=$(python3 "$GATE/ci/fpga_image_gate.py" --pending)
        if [ -z "$owed" ]; then
            log "no RTL update since $LAST and no image owed; nothing dispatched"
            exit 0
        fi
        log "no RTL update since $LAST; owed: $(tr '\n' ';' <<< "$owed")"
    fi
fi

gh api -X POST "repos/$REPO/actions/workflows/fpga_gate.yml/dispatches" -f ref=master
log "dispatched the gate for $TIP (last gated: ${LAST:-none})"
