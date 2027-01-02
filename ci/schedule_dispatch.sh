#!/bin/bash
# Dispatcher for the scheduled CI legs (ci/schedules.py LEGS), the ASIC
# gate's nightly, sim_parts, the long tier and, within its slot, the FPGA
# gate (ci/fpga_gate_dispatch.sh), run from cron on orcas1 every 15 minutes:
#
#   */15 * * * *  cd <clone> && git pull -q --ff-only && ci/schedule_dispatch.sh >> ~/.cache/vortex/schedule_dispatch.log 2>&1
#
# GitHub delivers this repository's scheduled runs hours late, past each leg's
# starting deadline. This dispatches each leg whose slot (UTC) is due and that
# neither path dispatched yet, and the ASIC gate's nightly while it is armed;
# ci_schedule.yml's crons stay as the fallback. The host's time zone does not
# matter: the slots are read in UTC. `gh` must be authenticated with a token
# that can dispatch workflows on the repository.
#
# See docs/designs/continuous_integration.md §4.1.

set -euo pipefail

CLONE="$(cd "$(dirname "$0")/.." && pwd)"
out=$(python3 "$CLONE/ci/schedules.py" --dispatch "$@")
[ -z "$out" ] || sed "s/^/$(date -u +%FT%TZ) schedule_dispatch: /" <<< "$out"
# With --cron, that leg alone. The FPGA gate's own failure (no runner) is
# logged and stops nothing else.
[ $# -gt 0 ] || "$CLONE/ci/fpga_gate_dispatch.sh" || true
