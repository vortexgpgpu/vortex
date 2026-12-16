#!/bin/bash
# Builds SimX for each configuration and runs the four baseline GEMM kernels
# (sgemmx_nosmem, sgemm_tcu_x, sgemm_tcu_x_sp, sgemm_tcu_wg_pp), printing the
# commit, cycles, FLOP/cycle and host check of each. See README.md.
#
# Usage: run.sh [r64|small|all] [kernel...]
#   BUILD_DIR  build root (default: <repo>/build-gemm-baselines); one
#              configured 32-bit build directory per configuration
#   TOOLDIR    toolchain directory passed to configure (default: $HOME/tools)
#   LOG_DIR    run logs (default: $BUILD_DIR/logs)

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../../.." && pwd)
BUILD_DIR=${BUILD_DIR:-$REPO/build-gemm-baselines}
TOOLDIR=${TOOLDIR:-$HOME/tools}
LOG_DIR=${LOG_DIR:-$BUILD_DIR/logs}

WHICH=${1:-all}
shift || true
KERNELS="${*:-sgemmx_nosmem sgemm_tcu_x sgemm_tcu_x_sp sgemm_tcu_wg_pp}"

# Hardware: the TCU (TFR datapath, sparse, TF32, INT8, WGMMA) and the DXA, plus
# the TCU features sgemm_tcu_wg_pp uses (async WGMMA, 128-byte swizzle,
# streaming tile buffers, 2 DXA contexts). One core, 64 KB local memory.
TCU_HW="-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE -DVX_CFG_TCU_STREAM_ENABLE -DVX_CFG_DXA_CONTEXTS=2 -DVX_CFG_LMEM_LOG_SIZE=16"
# r64: 32 threads, 64 warps, issue width 4, 4 DXA cores
HW_r64="-DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=64 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_DXA_CORES=4 $TCU_HW"
SHAPE_r64="512 512 512"
# small: 16 threads, 4 warps, issue width 1, wide loads, FP8
HW_small="-DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_NUM_CORES=1 -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_EXT_LDST_WIDE_ENABLE $TCU_HW"
SHAPE_small="128 128 256"

# Kernel options (sgemmx_nosmem and the WMMA kernels take their defaults)
WGPP_SW="-DWGMMA_NRC=32 -DWGMMA_SS -DB_KMAJOR=1 -DSTAGES=4 -DKSUB=4 -DPERSIST=1 -DSWZ=1 -DS2G=0"
TYPE_DEFS="-DITYPE=fp16 -DOTYPE=fp32"

case $WHICH in
  r64|small) CONFIGS_TO_RUN=$WHICH ;;
  all) CONFIGS_TO_RUN="r64 small" ;;
  *) echo "usage: $0 [r64|small|all] [kernel...]"; exit 1 ;;
esac

COMMIT=$(git -C "$REPO" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$REPO" status --porcelain -- tests/regression 2>/dev/null)" ]; then
  COMMIT="$COMMIT (modified)"
fi
mkdir -p "$LOG_DIR"
SUMMARY=()
STATUS=0

for cfg in $CONFIGS_TO_RUN; do
  hw_var=HW_$cfg; shape_var=SHAPE_$cfg
  HW=${!hw_var}
  read -r M N K <<< "${!shape_var}"
  BDIR=$BUILD_DIR/$cfg
  if [ ! -f "$BDIR/config.mk" ]; then
    mkdir -p "$BDIR"
    (cd "$BDIR" && "$REPO/configure" --xlen=32 --tooldir="$TOOLDIR") || exit 1
  fi
  for app in $KERNELS; do
    case $app in
      sgemmx_nosmem)   cfgs="$HW";                   args="-M$M -N$N -K$K"; dtype=fp32 ;;
      sgemm_tcu_x)     cfgs="$HW $TYPE_DEFS";        args="-m$M -n$N -k$K"; dtype=fp16 ;;
      sgemm_tcu_x_sp)  cfgs="$HW $TYPE_DEFS";        args="-m$M -n$N -k$K"; dtype=fp16 ;;
      sgemm_tcu_wg_pp) cfgs="$HW $TYPE_DEFS $WGPP_SW"; args="-m$M -n$N -k$K"; dtype=fp16 ;;
      *) echo "unknown kernel: $app"; exit 1 ;;
    esac
    log=$LOG_DIR/$cfg-$app.log
    echo "== $cfg $app $args"
    (cd "$BDIR" && CONFIGS="$cfgs" ./ci/blackbox.sh --driver=simx --app="$app" --args="$args" --perf=7) > "$log" 2>&1
    rc=$?
    cycles=$(grep -o 'PERF: instrs=[0-9]*, cycles=[0-9]*' "$log" | tail -1 | sed 's/.*cycles=//')
    if [ $rc -eq 0 ] && grep -q '^PASSED!' "$log"; then
      check=PASSED
    else
      check="FAILED (rc=$rc, see $log)"
      STATUS=1
    fi
    if [ -n "$cycles" ]; then
      fpc=$(awk -v m="$M" -v n="$N" -v k="$K" -v c="$cycles" 'BEGIN { printf "%.1f", 2 * m * n * k / c }')
    else
      cycles=-; fpc=-
    fi
    banner=$(grep -m1 "^$app (" "$log" || true)
    [ -n "$banner" ] && echo "   $banner"
    SUMMARY+=("$(printf '%-6s %-16s %-5s %-12s %10s %9s  %s' "$cfg" "$app" "$dtype" "${M}x${N}x${K}" "$cycles" "$fpc" "$check")")
  done
done

echo
echo "commit $COMMIT"
printf '%-6s %-16s %-5s %-12s %10s %9s  %s\n' config kernel type MxNxK cycles FLOP/cyc "host check"
for line in "${SUMMARY[@]}"; do
  echo "$line"
done
exit $STATUS
