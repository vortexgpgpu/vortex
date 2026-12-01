#!/bin/bash
# CI lint for pipeline isolation: V-ISO-2 (docs/guidelines/verilog/pipeline_isolation.md)
# and C-SIM-2 (docs/guidelines/cpp/simx_modelling.md).
#
# Every configuration builds the shared pipeline stages, so an extension
# attaches at an extension point and its knob does not appear inside a shared
# stage. This lint lists every extension knob token in the shared-pipeline RTL stage
# files and the SimX pipeline models:
#   - a feature knob, VX_CFG_EXT_<NAME>_ENABLE[D] or VX_CFG_TCU_<MODE>_ENABLE[D];
#   - a flag derived from feature knobs: EXT_<NAME>_ENABLE[D], and every
#     <NAME>_ENABLE[D] that VX_define.vh defines under a guard naming a feature
#     knob or another derived flag, whatever its name.
# The single-letter RISC-V ISA knobs (EXT_C, EXT_F, ...) select the base ISA the
# stages implement and are not extension hooks; comments are not scanned.
# SimX core.* holds the fetch, ibuffer and commit paths beside the unit wiring,
# and VX_gpu_pkg holds the shared packets beside the extensions' own types, so
# neither is scanned file-wide.
#
# HOOKS lists the derived flags that are sanctioned extension points (V-ISO-6),
# each with the stages that host it: the warp-release port runs from the
# backend to the warp scheduler, the lane payload enters at the CTA dispatcher
# and the issue yield at the scoreboard; a wide FP load reserves its register
# group at the scoreboard and writes it at the operand collector, from the
# group field the commit slice passes on; SimX's scheduler sends warp starts on
# an event link (the RTL taps them outside the scheduler). There they are
# reported; anywhere else they fail like any other knob.
#
# A file without a knob must stay without one: a hit there fails the check. The
# files in PENDING still name knobs; their hits are reported, not failed, and a
# file leaves the list once it is clean.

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

PENDING=(
    hw/rtl/core/VX_scheduler.sv
    hw/rtl/core/VX_compute_slice.sv
    hw/rtl/core/VX_backend_slice.sv
)

HOOKS=(
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_warp_sched.sv"
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_warp_sched_ctx.sv"
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_frontend_slice.sv"
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_frontend_xbar.sv"
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_compute_slice.sv"
    "VX_SCHED_UNLOCK_ENABLE hw/rtl/core/VX_backend_slice.sv"
    "KMU_LANE_PAYLOAD_ENABLE hw/rtl/core/VX_cta_dispatch.sv"
    "UOP_ISSUE_YIELD_ENABLE hw/rtl/core/VX_scoreboard.sv"
    "LSU_WIDE_ENABLE hw/rtl/core/VX_scoreboard.sv"
    "LSU_WIDE_ENABLE hw/rtl/core/VX_scoreboard_table.sv"
    "LSU_WIDE_ENABLE hw/rtl/core/VX_opc_unit.sv"
    "LSU_WIDE_ENABLE hw/rtl/core/VX_commit_slice.sv"
    "LSU_WIDE_ENABLE sim/simx/scoreboard.cpp"
    "LSU_WIDE_ENABLE sim/simx/opc_unit.cpp"
    "WARP_START_ENABLE sim/simx/scheduler.h"
    "WARP_START_ENABLE sim/simx/scheduler.cpp"
)

is_pending() {
    local f
    for f in "${PENDING[@]}"; do
        [ "$f" = "$1" ] && return 0
    done
    return 1
}

# Flags VX_define.vh derives from the feature knobs: a `define inside an
# `ifdef/`ifndef/`elsif whose condition is a knob or an earlier derived flag.
derived=$(awk '
function knob(t) {
    return t ~ /^VX_CFG_(EXT_[A-Z0-9][A-Z0-9_]+|TCU_[A-Z0-9_]+)_ENABLED?$/ ||
           t ~ /^EXT_[A-Z0-9][A-Z0-9_]+_ENABLED?$/ || (t in d)
}
/^[ \t]*`(ifdef|ifndef)[ \t]/ { g[++sp] = knob($2); next }
/^[ \t]*`elsif[ \t]/          { g[sp] = knob($2); next }
/^[ \t]*`endif/               { sp--; next }
/^[ \t]*`define[ \t]+[A-Z0-9_]+_ENABLED?([ \t]|$)/ {
    for (i = 1; i <= sp; i++) if (g[i]) { d[$2] = 1; print $2; break }
}' "$ROOT/hw/rtl/VX_define.vh" | sort -u)
[ -n "$derived" ] || { echo "ERROR: no derived flags found in hw/rtl/VX_define.vh" >&2; exit 1; }

KNOB_RE='\b(VX_CFG_EXT_[A-Z0-9][A-Z0-9_]+|VX_CFG_TCU_[A-Z0-9_]+|EXT_[A-Z0-9][A-Z0-9_]+)_ENABLED?\b'
KNOB_RE="$KNOB_RE|\\b($(echo $derived | tr ' ' '|'))\\b"

is_hook() {  # flag, file
    local h
    for h in "${HOOKS[@]}"; do
        [ "$h" = "$1 $2" ] && return 0
    done
    return 1
}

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

pending=0
failed=0
for f in "${files[@]}"; do
    [ -f "$ROOT/$f" ] || { echo "ERROR: missing shared-stage file $f" >&2; exit 1; }
    hits=$(sed -e 's://.*$::' "$ROOT/$f" | grep -noE "$KNOB_RE" || true)
    hooked=""
    if [ -n "$hits" ]; then
        kept=""
        while IFS= read -r h; do
            if is_hook "${h#*:}" "$f"; then
                hooked="$hooked ${h%%:*}"
            else
                kept="$kept$h"$'\n'
            fi
        done <<< "$hits"
        hits=${kept%$'\n'}
    fi
    if [ -n "$hooked" ]; then
        printf '  hook    %-36s (lines%s)\n' "$f" "$(echo $hooked | tr ' ' '\n' | uniq | tr '\n' ',' | sed 's/,$//; s/^/ /')"
    fi
    if [ -n "$hits" ]; then
        n=$(echo "$hits" | cut -d: -f1 | uniq | wc -l)
        tokens=$(echo "$hits" | cut -d: -f2 | sort -u | tr '\n' ' ')
        lines=$(echo "$hits" | cut -d: -f1 | uniq | tr '\n' ',' | sed 's/,$//')
        if is_pending "$f"; then
            pending=$((pending + n))
            printf '  pending %-36s %s(lines %s)\n' "$f" "$tokens" "$lines"
        else
            failed=$((failed + n))
            rule="V-ISO-2"
            case "$f" in sim/*) rule="C-SIM-2" ;; esac
            printf 'ERROR: %s %-36s %s(lines %s)\n' "$rule" "$f" "$tokens" "$lines" >&2
        fi
    elif is_pending "$f"; then
        echo "  $f is clean: remove it from PENDING"
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "check_pipeline_isolation: FAILED, $failed extension knob reference(s) in shared stages that had none" >&2
    echo "An extension attaches at an extension point, not inside a shared stage: V-ISO-2" >&2
    echo "(docs/guidelines/verilog/pipeline_isolation.md) and C-SIM-2 (docs/guidelines/cpp/simx_modelling.md)." >&2
    exit 1
fi
echo "check_pipeline_isolation: OK ($pending reference(s) pending in ${#PENDING[@]} file(s))"
