#!/bin/bash
# interface_gate -- the module-interface registration check (V-IF-2,
# hw/scripts/xilinx_interface_check.tcl) on the full-system top (Vortex_gpu,
# so Vortex is an instance and its own children are checked): a Vivado -rtl
# elaboration, no synthesis, that fails on any request a full-system module
# sends that is not driven by a register. The XRT image runs the same check
# beside its v++ build (hw/scripts/run_gated.sh), on its own profile; this runs
# it in minutes ahead of the images, and on the fullgpu64 machine (every unit,
# graphics included, the L1 sector narrower than the L2 word) at one cluster,
# socket and core, with its L2 and without (the paths that bypass an absent L2).
# The core and the cache arrays take u55c_gate's sizes: the check reads the
# containers' boundaries, and at fullgpu64's own the -rtl netlist passes 20 GB.
#
#   ci/interface_gate.sh          (from a source checkout, Xilinx env sourced)
#
# Exit: 0 pass, 1 a violation, 2 a configuration that reached no verdict.
# Minutes per configuration; the first step of the nightly FPGA gate run
# (.github/workflows/fpga_gate.yml). See docs/designs/continuous_integration.md §4.4.

set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$ROOT/build64_interface_gate
SHAPE="-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_CORES=1"
SHAPE="$SHAPE -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_THREADS=8 -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_NUM_SFU_BLOCKS=1"
SHAPE="$SHAPE -DVX_CFG_NUM_TCU_BLOCKS=1 -DVX_CFG_NUM_TFU_LANES=8 -DVX_CFG_LMEM_NUM_BANKS=8"
SHAPE="$SHAPE -DVX_CFG_LMEM_SIZE=32768 -DVX_CFG_LMEM_LOG_SIZE=15 -DVX_CFG_ICACHE_SIZE=8192 -DVX_CFG_DCACHE_SIZE=16384"
SHAPE="$SHAPE -DVX_CFG_DCACHE_MSHR_SIZE=16 -DVX_CFG_L2_SIZE=1048576 -DVX_CFG_L2_MSHR_SIZE=32"

mkdir -p "$BUILD"
(cd "$BUILD" && "$ROOT/configure" --xlen=64 ${TOOLDIR:+--tooldir=$TOOLDIR} > /dev/null) || exit 2

rc=0
for v in l2 nol2; do
    cfg=$SHAPE
    [ $v = nol2 ] && cfg="$cfg -DVX_CFG_L2_DISABLE"
    log=$BUILD/interface_gate_$v.log
    MODULE_INTERFACE_CHECK=error make -C "$BUILD/hw/syn/xilinx/dut" PREFIX=interface_gate_$v \
        PROFILE=fullgpu64 CONFIGS="$cfg" top-ifcheck > "$log" 2>&1
    if grep -q "^MODULE-IFCHECK: FAIL" "$log"; then
        echo "interface_gate $v: FAIL ($log)"
        sed -n '/^MODULE-IFCHECK: broken interface details/,/^MODULE-IFCHECK: FAIL/p' "$log" | head -n 200
        rc=1
    elif grep -q "^MODULE-IFCHECK: PASS" "$log"; then
        echo "interface_gate $v: PASS"
    else
        echo "interface_gate $v: no verdict ($log)"
        tail -n 50 "$log"
        [ $rc = 0 ] && rc=2
    fi
done
exit $rc
