#!/bin/bash
# Builds SimX for each configuration and runs the four baseline GEMM kernels
# (sgemmx_nosmem, sgemm_tcu_x, sgemm_tcu_x_sp, sgemm_tcu_wg_pp), printing the
# commit, cycles, FLOP/cycle and host check of each. See README.md.
#
# Usage: run.sh [r64|small|all] [kernel...]
#        run.sh --sweep <threads-per-warp|issue-width|wgmma-mode|sparse-2to4|roofline>
#   BUILD_DIR  build root (default: <repo>/build-gemm-baselines); one
#              configured 32-bit build directory per configuration
#   TOOLDIR    toolchain directory passed to configure (default: $HOME/tools)
#   LOG_DIR    run logs (default: $BUILD_DIR/logs)
#   JOBS       --sweep: build directories run in parallel (default 1)
#   DRY_RUN    --sweep: 1 = print each case's command instead of running it
#   MEM        memory configuration (CONFIGS.md): default (the platform's
#              reference), l2share or h1sm; appended to every CONFIGS
#
# --sweep runs the cells of expected_cycles.csv (MEM=l2share:
# expected_cycles_l2share.csv, MEM=h1sm: expected_cycles_h1sm.csv) that belong
# to the sweep, one build directory per (configuration, kernel, type, options),
# and compares each cycle count with the CSV (exit status 1 on any difference
# or failure). sgemmx_nosmem runs without wide loads in every configuration.

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../../.." && pwd)
BUILD_DIR=${BUILD_DIR:-$REPO/build-gemm-baselines}
TOOLDIR=${TOOLDIR:-$HOME/tools}
LOG_DIR=${LOG_DIR:-$BUILD_DIR/logs}

WHICH=${1:-all}
shift || true
SWEEP=
if [ "$WHICH" = "--sweep" ]; then
  SWEEP=${1:-}
  WHICH=sweep
fi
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

# Memory configurations (CONFIGS.md), appended to every CONFIGS. Both give one
# core one H100 SM's L1 (256 KB, 4 banks, 2-cycle link) and 128 DXA requests
# in flight, and feed it at one SM's share of a 132-SM H100 clocked at 1980 MHz:
#   l2share  of the L2 (4,096 B/cycle / 132 = 31 B/cycle, 273-cycle hit),
#            32 MSHRs per L1 bank
#   h1sm     of the DRAM (3.35 TB/s / 132 = 12.8 B/cycle, 658-cycle latency)
MEM=${MEM:-default}
MEM_L1="-DVX_CFG_DCACHE_SIZE=262144 -DVX_CFG_DCACHE_NUM_BANKS=4 -DVX_CFG_L1_LINK_LATENCY=2"
MEM_DRAM="-DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=2 -DVX_CFG_PLATFORM_MEMORY_TYPE=HBM3 -DVX_CFG_PLATFORM_CLOCK_RATE=1980"
case $MEM in
  default) MEM_HW= ; MEM_SFX= ;;
  l2share) MEM_HW="$MEM_L1 $MEM_DRAM -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=1920 -DVX_CFG_PLATFORM_MEMORY_PEAK_BW=61440 -DVX_CFG_PLATFORM_MEMORY_LATENCY=126 -DVX_CFG_DXA_MAX_INFLIGHT=128 -DVX_CFG_DCACHE_MSHR_SIZE=32"; MEM_SFX=-l2share ;;
  h1sm)    MEM_HW="$MEM_L1 $MEM_DRAM -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=793 -DVX_CFG_PLATFORM_MEMORY_PEAK_BW=25379 -DVX_CFG_PLATFORM_MEMORY_LATENCY=490 -DVX_CFG_DXA_MAX_INFLIGHT=128"; MEM_SFX=-h1sm ;;
  *) echo "MEM must be default, l2share or h1sm"; exit 1 ;;
esac

# The SIMT kernel runs without wide loads (vx_flw.q): scalar fragment loads
# are its faster form at r64.
simt_hw() {
  echo "${1/ -DVX_CFG_EXT_LDST_WIDE_ENABLE/}"
}

# CONFIGS of a launch: hardware, kernel definitions, memory configuration
with_mem() {
  echo "$1${MEM_HW:+ $MEM_HW}"
}

# Evaluation sweeps (README.md): hardware strings by name.
#   e<NT>                 NT threads, 4 warps, issue width 1, FP8, wide loads
#   p<NT>i<IW>w<NW>[l17]  NT threads, NW warps, issue width IW, FP8, wide loads,
#                         the sgemm_tcu_wg_pp features, 64 KB (l17: 128 KB) LMEM
#   r64, r64f             r64 above; r64f adds the 2K-wide dot product (FEDP2K)
TCU_BASE="-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_SPARSE_ENABLE -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_TF32_ENABLE -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_EXT_DXA_ENABLE"
PP_HW="-DVX_CFG_TCU_ASYNC_ENABLE -DVX_CFG_TCU_SWIZZLE_ENABLE -DVX_CFG_TCU_STREAM_ENABLE -DVX_CFG_DXA_CONTEXTS=2"

sweep_hw() {
  if [[ $1 =~ ^e([0-9]+)$ ]]; then
    echo "-DVX_CFG_NUM_THREADS=${BASH_REMATCH[1]} -DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_ISSUE_WIDTH=1 $TCU_BASE -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_EXT_LDST_WIDE_ENABLE -DPERF_ENABLE"
  elif [[ $1 =~ ^p([0-9]+)i([0-9]+)w([0-9]+)(l17)?$ ]]; then
    local lmem=16
    [ -n "${BASH_REMATCH[4]}" ] && lmem=17
    echo "-DVX_CFG_NUM_THREADS=${BASH_REMATCH[1]} -DVX_CFG_NUM_WARPS=${BASH_REMATCH[3]} -DVX_CFG_ISSUE_WIDTH=${BASH_REMATCH[2]} -DVX_CFG_NUM_CORES=1 -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_EXT_LDST_WIDE_ENABLE $TCU_BASE $PP_HW -DVX_CFG_LMEM_LOG_SIZE=$lmem"
  elif [ "$1" = r64 ]; then
    echo "$HW_r64"
  elif [ "$1" = r64f ]; then
    echo "$HW_r64 -DVX_CFG_TCU_FEDP2K"
  else
    return 1
  fi
}

# Hardware a whole sweep adds to its cells: sparse-2to4 runs the dense and the
# sparse kernel with a 6-entry TCU dispatch queue.
sweep_extra() {
  case $1 in
    sparse-2to4) echo " -DVX_CFG_DISPATCH_TCU_QUEUE_SIZE=6" ;;
  esac
}

# One build directory: configure it, then run its cases (CSV lines) in order.
run_group() {
  local group=$1 cases=$2 bdir=$3 out=$4
  local sweep cfg app type opts M N K exp hw cfgs args log rc cycles check match
  if [ -z "${DRY_RUN:-}" ] && [ ! -f "$bdir/config.mk" ]; then
    mkdir -p "$bdir"
    (cd "$bdir" && "$REPO/configure" --xlen=32 --tooldir="$TOOLDIR") > "$SWEEP_LOG/$group.configure.log" 2>&1
  fi
  while IFS=, read -r sweep cfg app type opts M N K exp; do
    hw=$(sweep_hw "$cfg") || { echo "unknown configuration: $cfg"; return 1; }
    hw="$hw$(sweep_extra "$sweep")"
    if [ "$app" = sgemmx_nosmem ]; then
      cfgs=$(simt_hw "$hw"); args="-M$M -N$N -K$K"
    else
      cfgs="$hw -DITYPE=$type -DOTYPE=fp32${opts:+ $opts}"; args="-m$M -n$N -k$K"
    fi
    cfgs=$(with_mem "$cfgs")
    if [ -n "${DRY_RUN:-}" ]; then
      echo "CASE $cfg|$app|$type|$opts|${M}x${N}x${K}|$app|$args|$cfgs"
      echo "  (cd $bdir && CONFIGS=\"$cfgs\" ./ci/blackbox.sh --driver=simx --app=$app --args=\"$args\" --perf=7)"
      continue
    fi
    log=$SWEEP_LOG/$group-${M}x${N}x${K}.log
    (cd "$bdir" && CONFIGS="$cfgs" ./ci/blackbox.sh --driver=simx --app="$app" --args="$args" --perf=7) > "$log" 2>&1
    rc=$?
    cycles=$(grep -o 'PERF: instrs=[0-9]*, cycles=[0-9]*' "$log" | tail -1 | sed 's/.*cycles=//')
    [ -z "$cycles" ] && cycles=-
    if [ $rc -eq 0 ] && grep -q '^PASSED!' "$log"; then check=PASSED; else check="FAILED(rc=$rc)"; fi
    if [ "$cycles" = "$exp" ] && [ $check = PASSED ]; then match=yes; else match=NO; fi
    echo "$cfg,$app,$type,$opts,$M,$N,$K,$exp,$cycles,$check,$match,$log" >> "$out"
    printf '%-4s %-22s %-16s %-5s %-12s %10s %10s  %s\n' "$match" "$cfg" "$app" "$type" "${M}x${N}x${K}" "$exp" "$cycles" "$opts"
  done < "$cases"
}

run_sweep() {
  local csv=$SCRIPT_DIR/expected_cycles${MEM_SFX/-/_}.csv jobs=${JOBS:-1}
  if [ -z "$SWEEP" ] || ! grep -q "^$SWEEP," "$csv"; then
    echo "usage: $0 --sweep <$(tail -n +2 "$csv" | cut -d, -f1 | uniq | paste -sd'|')>"
    return 1
  fi
  SWEEP_LOG=$LOG_DIR/$SWEEP$MEM_SFX
  local sbuild=$BUILD_DIR/sweeps$MEM_SFX/$SWEEP results=$SWEEP_LOG/results.csv
  mkdir -p "$SWEEP_LOG/cases"
  rm -f "$SWEEP_LOG"/cases/*.csv "$SWEEP_LOG"/*.part
  # group the sweep's cells by build: configuration, kernel, type, options
  awk -F, -v s="$SWEEP" -v d="$SWEEP_LOG/cases" '
    $1 == s { k = $2 FS $3 FS $4 FS $5
              if (!(k in g)) { g[k] = sprintf("%03d-%s-%s-%s", ++n, $2, $3, $4) }
              print > (d "/" g[k] ".csv") }' "$csv"
  echo "commit $COMMIT, sweep $SWEEP: $(grep -c "^$SWEEP," "$csv") cells in $(ls "$SWEEP_LOG/cases" | wc -l) build directories, JOBS=$jobs${MEM_SFX:+, MEM=$MEM}"
  echo "match config                 kernel           type  MxNxK          expected     cycles  options"
  local f g
  for f in "$SWEEP_LOG"/cases/*.csv; do
    g=$(basename "$f" .csv)
    if [ -n "${DRY_RUN:-}" ]; then
      run_group "$g" "$f" "$sbuild/$g" /dev/null
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n; done
    run_group "$g" "$f" "$sbuild/$g" "$SWEEP_LOG/$g.part" &
  done
  wait
  [ -n "${DRY_RUN:-}" ] && return 0
  echo "config,kernel,type,options,M,N,K,expected,cycles,check,match,log" > "$results"
  cat "$SWEEP_LOG"/*.part >> "$results" 2>/dev/null
  local total ran ok
  total=$(grep -c "^$SWEEP," "$csv")
  ran=$(($(wc -l < "$results") - 1))
  ok=$(grep -c ',yes,' "$results")
  echo
  echo "commit $COMMIT, sweep $SWEEP: $ok of $total cells match $(basename "$csv") ($ran run); results $results"
  [ "$ok" -eq "$total" ]
}

case $WHICH in
  r64|small) CONFIGS_TO_RUN=$WHICH ;;
  all) CONFIGS_TO_RUN="r64 small" ;;
  sweep) ;;
  *) echo "usage: $0 [r64|small|all] [kernel...] | --sweep <name>"; exit 1 ;;
esac

COMMIT=$(git -C "$REPO" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$REPO" status --porcelain -- tests/regression 2>/dev/null)" ]; then
  COMMIT="$COMMIT (modified)"
fi
mkdir -p "$LOG_DIR"
if [ "$WHICH" = sweep ]; then
  run_sweep
  exit $?
fi
SUMMARY=()
STATUS=0

for cfg in $CONFIGS_TO_RUN; do
  hw_var=HW_$cfg; shape_var=SHAPE_$cfg
  HW=${!hw_var}
  read -r M N K <<< "${!shape_var}"
  BDIR=$BUILD_DIR/$cfg$MEM_SFX
  if [ ! -f "$BDIR/config.mk" ]; then
    mkdir -p "$BDIR"
    (cd "$BDIR" && "$REPO/configure" --xlen=32 --tooldir="$TOOLDIR") || exit 1
  fi
  for app in $KERNELS; do
    case $app in
      sgemmx_nosmem)   cfgs=$(simt_hw "$HW");        args="-M$M -N$N -K$K"; dtype=fp32 ;;
      sgemm_tcu_x)     cfgs="$HW $TYPE_DEFS";        args="-m$M -n$N -k$K"; dtype=fp16 ;;
      sgemm_tcu_x_sp)  cfgs="$HW $TYPE_DEFS";        args="-m$M -n$N -k$K"; dtype=fp16 ;;
      sgemm_tcu_wg_pp) cfgs="$HW $TYPE_DEFS $WGPP_SW"; args="-m$M -n$N -k$K"; dtype=fp16 ;;
      *) echo "unknown kernel: $app"; exit 1 ;;
    esac
    cfgs=$(with_mem "$cfgs")
    log=$LOG_DIR/$cfg$MEM_SFX-$app.log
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
echo "commit $COMMIT${MEM_SFX:+, MEM=$MEM}"
printf '%-6s %-16s %-5s %-12s %10s %9s  %s\n' config kernel type MxNxK cycles FLOP/cyc "host check"
for line in "${SUMMARY[@]}"; do
  echo "$line"
done
exit $STATUS
