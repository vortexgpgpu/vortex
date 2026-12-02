#!/bin/bash
# CI lint for pipeline isolation: V-ISO-2 (docs/guidelines/verilog/pipeline_isolation.md)
# and C-SIM-2 (docs/guidelines/cpp/simx_modelling.md).
#
# Every configuration builds the shared pipeline stages, so an extension
# attaches at an extension point and its knob does not appear inside a shared
# stage. This lint lists every extension knob token in the shared-pipeline RTL stage
# files and the SimX pipeline models:
#   - a feature knob, VX_CFG_EXT_<NAME>_ENABLE[D];
#   - a flag derived from feature knobs, EXT_<NAME>_ENABLE[D].
# The single-letter RISC-V ISA knobs (EXT_C, EXT_F, ...) select the base ISA the
# stages implement and are not extension hooks; comments are not scanned.
# SimX core.* holds the fetch, ibuffer and commit paths beside the unit wiring,
# and VX_gpu_pkg holds the shared packets beside the extensions' own types, so
# neither is scanned file-wide.
#
# Report only: it lists the hits and always succeeds.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

RTL_STAGES=(
    VX_scheduler VX_warp_sched VX_warp_sched_ctx VX_split_join VX_ipdom_stack
    VX_cta_dispatch
    VX_fetch VX_decompressor
    VX_ibuffer
    VX_issue VX_issue_slice VX_scoreboard VX_scoreboard_table
    VX_operands VX_opc_unit VX_opc_gpr_bank
    VX_dispatcher VX_lane_dispatch VX_lane_gather
    VX_commit VX_commit_slice
    VX_frontend_slice VX_frontend_xbar VX_compute_slice VX_backend_slice
)

SIMX_MODELS=(
    scheduler cta_dispatcher decompressor scoreboard operands opc_unit dispatcher
)

KNOB_RE='\b(VX_CFG_)?EXT_[A-Z0-9][A-Z0-9_]+_ENABLED?\b'

files=()
for m in "${RTL_STAGES[@]}"; do
    files+=("hw/rtl/core/$m.sv")
done
for m in "${SIMX_MODELS[@]}"; do
    for ext in h cpp; do
        if [ -f "$ROOT/sim/simx/$m.$ext" ]; then
            files+=("sim/simx/$m.$ext")
        fi
    done
done

total=0
for f in "${files[@]}"; do
    [ -f "$ROOT/$f" ] || { echo "ERROR: missing shared-stage file $f" >&2; exit 1; }
    hits=$(sed -e 's://.*$::' "$ROOT/$f" | grep -noE "$KNOB_RE" || true)
    if [ -n "$hits" ]; then
        n=$(echo "$hits" | cut -d: -f1 | uniq | wc -l)
        total=$((total + n))
        tokens=$(echo "$hits" | cut -d: -f2 | sort -u | tr '\n' ' ')
        lines=$(echo "$hits" | cut -d: -f1 | uniq | tr '\n' ',' | sed 's/,$//')
        printf '  %-36s %s(lines %s)\n' "$f" "$tokens" "$lines"
    fi
done

if [ "$total" -ne 0 ]; then
    echo "check_pipeline_isolation: $total extension knob reference(s) in shared stages (report only)"
else
    echo "check_pipeline_isolation: OK, no extension knob in a shared stage"
fi
