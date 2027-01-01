#!/bin/bash

# Copyright © 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Yosys wrapper: generates synth.ys and runs it
#
# Usage (env):
#   TOP=<top> SRC_FILE=<filelist.f>
#   [LIB_TGT=<tech.lib>]
#   [LIB_ROOT=<dir_with_libs>]
#   [SDC_FILE=<constraints.sdc>]
#   [EXTRA_CLOCKS="<port>=<MHz> ..."]   # clocks besides clk, for the SDC
#   [OUT_DIR=out]
#   [RPT_DIR=reports]
#   [RUN_SYNTH=1]
#   [RUN_MAP=1]
#   [RUN_STA=0]
#   [RUN_ESTIMATE=0]                     # 1: only elaborate, then write the flat size and flow (keep_plan.py --size)
#   [CLOCK_FREQ=800]
#   [DELAY_UNC=0.02]
#   [DELAY_IO=0.05]
#   [DFF_DONT_USE="<cell_glob> ..."]
#   [ABC_DRIVER_CELL=<lib_cell>] [ABC_LOAD=<ff>]
#   [YOSYS_FLATTEN=1]
#   [YOSYS_SHARE=1]
#   [YOSYS_HIER=0]                       # 1: elaborate and synthesize each unique module once
#   [YOSYS_KEEP_MIN=20000]               # keep a repeated module of at least this many gates
#   [YOSYS_KEEP_COST=3000000]            # keep a unit's boundary over this many gates
#   [STA_SPLIT=1]                        # time a hierarchical netlist per unique unit
#   [SAIF_FILE=<activity.saif>]
#   [SAIF_INST=<tb.dut>]
#   [BB_MODULES="modA,modB"]
#   [ICG_MAP=<techmap: VX_clockgate_asic -> PDK ICG cell>]
#   [CLOCK_GATING=0]                     # 1: also infer ICGs from flip-flop enables
#   [PDK=asap7]
#   [SRAM_BIT_AREA=0.1]
#   [SRAM_OVERHEAD=100.0]
#   [SRAM_PORT_AREA=0.9]     (area each port past the first adds)
#   [SRAM_W_PORTS="wdata,rdata"]
#   [SRAM_A_PORTS="addr,waddr,raddr"]
#   [YOSYS=<absolute path to yosys>]    # default: PATH lookup
#   [STA=<absolute path to sta>]        # default: PATH lookup
#   ./run_synth.sh
#
set -euo pipefail

# Tool binaries: prefer caller-supplied env vars (set by hw/syn/common.mk
# to absolute $(TOOLDIR)/{yosys,sta}/bin/...) so the build is self-
# contained. Fall back to PATH lookup for callers that don't set them.
YOSYS="${YOSYS:-yosys}"
STA="${STA:-sta}"

die() { echo "FATAL: $*" >&2; exit 1; }
log() { echo "[run_synth] $*"; }

now_ms() { date +%s%3N; }
hhmmss() { local ms=$1; local s=$((ms/1000)); printf "%02d:%02d:%02d" $((s/3600)) $(((s/60)%60)) $((s%60)); }
stamp() { local label="$1"; local now=$(now_ms); printf "TIME %-16s  stage=%s  total=%s\n" "$label" "$(hhmmss $((now-LAP_START)))" "$(hhmmss $((now-START_MS)))"; LAP_START=$now; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# -------- config --------
TOP="${TOP:-}"; [[ -n "${TOP}" ]] || die "TOP required"
SRC_FILE="${SRC_FILE:-}"; [[ -n "${SRC_FILE}" ]] || die "SRC_FILE required"

LIB_ROOT="${LIB_ROOT:-}"
LIB_TGT="${LIB_TGT:-}"
PDK="${PDK:-custom}"
SDC_FILE="${SDC_FILE:-}"
OUT_DIR="${OUT_DIR:-out}"
RPT_DIR="${RPT_DIR:-reports}"
RUN_SYNTH="${RUN_SYNTH:-1}"
RUN_MAP="${RUN_MAP:-1}"
RUN_STA="${RUN_STA:-0}"
RUN_ESTIMATE="${RUN_ESTIMATE:-0}"
CLOCK_FREQ="${CLOCK_FREQ:-800}"
DELAY_UNC="${DELAY_UNC:-0.02}"
DELAY_IO="${DELAY_IO:-0.05}"
DFF_DONT_USE="${DFF_DONT_USE:-}"
ABC_DRIVER_CELL="${ABC_DRIVER_CELL:-}"
ABC_LOAD="${ABC_LOAD:-}"
YOSYS_FLATTEN="${YOSYS_FLATTEN:-1}"
YOSYS_SHARE="${YOSYS_SHARE:-1}"
YOSYS_HIER="${YOSYS_HIER:-0}"
YOSYS_KEEP_MIN="${YOSYS_KEEP_MIN:-20000}"
YOSYS_KEEP_COST="${YOSYS_KEEP_COST:-3000000}"
STA_SPLIT="${STA_SPLIT:-1}"
SAIF_FILE="${SAIF_FILE:-}"
SAIF_INST="${SAIF_INST:-}"
BB_MODULES="${BB_MODULES:-}"
ICG_MAP="${ICG_MAP:-}"
CLOCK_GATING="${CLOCK_GATING:-0}"
# The unique-module elaboration: the YOSYS_HIER flow's, and the estimate's.
UNIQUE_ELAB=0
if [[ "$YOSYS_HIER" == "1" || "$RUN_ESTIMATE" == "1" ]]; then UNIQUE_ELAB=1; fi
# It runs opt_hier, after which Yosys 0.69's multithreaded opt_clean races on
# its memory index and crashes about one run in five; later Yosys releases
# fix it (docs/synthesis_analysis.md). Single-threaded, the netlist is the
# same and Yosys takes ~1.6x the time (fpu_block, 2026-12).
if [[ "$UNIQUE_ELAB" == "1" ]]; then export YOSYS_MAX_THREADS=1; fi

# Area Estimation Defaults
SRAM_BIT_AREA="${SRAM_BIT_AREA:-0.1}"
SRAM_OVERHEAD="${SRAM_OVERHEAD:-100.0}"
SRAM_PORT_AREA="${SRAM_PORT_AREA:-0.9}"
SRAM_W_PORTS="wdata,rdata"
SRAM_A_PORTS="addr,waddr,raddr"

mkdir -p "$OUT_DIR" "$RPT_DIR"

# Clock-gate inference uses the ICG cell the RTL's VX_clockgate maps to: its
# name and its enable, clock, gated-clock and tied-low pins, read from ICG_MAP.
ICG_INFER=""
if [[ "$CLOCK_GATING" == "1" ]]; then
  [[ -f "$ICG_MAP" ]] || die "CLOCK_GATING=1 needs ICG_MAP (the PDK's VX_clockgate_asic techmap)"
  icg_cell=$(sed -n -E 's/^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]+_TECHMAP_REPLACE_.*/\1/p' "$ICG_MAP")
  icg_pin() { sed -n -E "s/^[[:space:]]*\.([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*\($1\).*/\1/p" "$ICG_MAP"; }
  icg_ce=$(icg_pin en); icg_clk=$(icg_pin clk_in); icg_gclk=$(icg_pin clk_out); icg_lo=$(icg_pin "1'b0")
  [[ -n "$icg_cell" && -n "$icg_ce" && -n "$icg_clk" && -n "$icg_gclk" ]] || die "cannot read the ICG cell and pins from $ICG_MAP"
  ICG_INFER="clockgate -pos $icg_cell $icg_ce:$icg_clk:$icg_gclk"
  if [[ -n "$icg_lo" ]]; then ICG_INFER+=" -tie_lo $icg_lo"; fi
fi

YS="$OUT_DIR/synth.ys"
YLOG="$RPT_DIR/yosys.log"
# GNU time, where installed, records each tool's peak memory for the summary
# (`-f %M`: the largest resident set among the tool and its children, ABC
# included). Another time(1) lacks -f/-o, so it is not used.
PEAK_TIME=()
if /usr/bin/time --version 2>&1 | grep -q GNU; then
  PEAK_TIME=(/usr/bin/time -f %M -o)
fi
NET_PRE="$OUT_DIR/${TOP}_syn.v"
NET_POST="$OUT_DIR/${TOP}_mapped.v"
JOUT="$OUT_DIR/${TOP}.json"

START_MS=$(now_ms); LAP_START=$START_MS

# -------- parse VCS-style filelist --------
declare -a SRC_FILES=()
declare -a INC_DIRS=()
declare -a DEFINES=()

expand_filelist() {
  local f="$1"
  [[ -f "$f" ]] || die "filelist not found: $f"
  local base
  base="$(cd "$(dirname "$f")" && pwd)"
  local next_is_file=0
  while IFS= read -r raw || [[ -n "$raw" ]]; do
    local line="${raw#"${raw%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" =~ ^# ]] && continue
    for tok in $line; do
      if [[ "$tok" == "-f" ]]; then next_is_file=1; continue; fi
      if [[ $next_is_file -eq 1 ]]; then
        [[ "$tok" == /* ]] || tok="$base/$tok"
        expand_filelist "$tok"; next_is_file=0; continue
      fi
      if [[ "$tok" == +incdir+* ]]; then
        IFS='+' read -r -a dirs <<< "${tok#+incdir+}"
        for d in "${dirs[@]}"; do
          [[ "$d" == /* ]] || d="$base/$d"
          INC_DIRS+=("$d")
        done
        continue
      fi
      if [[ "$tok" == +define+* ]]; then d="${tok#+define+}"; [[ "$d" == *=* ]] && DEFINES+=("$d") || DEFINES+=("$d=1"); continue; fi
      [[ "$tok" == +* ]] && continue
      [[ "$tok" == /* ]] || tok="$base/$tok"
      SRC_FILES+=("$tok")
    done
  done < "$f"
}
expand_filelist "$SRC_FILE"

# -------- liberty discovery --------
mapfile -t LIB_LIST < <( ( [[ -n "$LIB_ROOT" ]] && find "$LIB_ROOT" -type f -name '*.lib' -print ) | sort -u )
[[ -n "$LIB_TGT" ]] && LIB_LIST+=("$LIB_TGT")
mapfile -t LIB_LIST < <(printf '%s\n' "${LIB_LIST[@]}" | awk 'NF && !seen[$0]++')
[[ ${#LIB_LIST[@]} -gt 0 ]] || die "no Liberty libraries selected"
for lib in "${LIB_LIST[@]}"; do
  [[ -f "$lib" ]] || die "Liberty file not found: $lib"
done
if [[ "$RUN_MAP" == "1" ]]; then
  [[ -n "$LIB_TGT" ]] || die "LIB_TGT is required for technology mapping"
  [[ -f "$LIB_TGT" ]] || die "LIB_TGT not found: $LIB_TGT"
fi

# -------- compute PERIOD_NS, TARGET_UNC, and TARGET_IO --------
PERIOD_NS="$(python3 - <<PY
mhz=float("$CLOCK_FREQ")
print(1000.0/mhz)
PY
)"

TARGET_UNC="$(python3 - <<PY
p=float("$PERIOD_NS")
print(p*float("$DELAY_UNC"))
PY
)"

TARGET_IO="$(python3 - <<PY
p=float("$PERIOD_NS")
print(p*float("$DELAY_IO"))
PY
)"

ABC_PERIOD="$(python3 - <<PY
print(float("$PERIOD_NS") * 1000.0)
PY
)"

RESOLVED_SDC=""
ABC_CONSTR=""
if [[ -n "$SDC_FILE" && -f "$SDC_FILE" ]]; then
  RESOLVED_SDC="$OUT_DIR/${TOP}.resolved.sdc"
  {
    echo "# Auto-generated by run_synth.sh"
    echo "set target_period      $PERIOD_NS"
    echo "set target_uncertainty $TARGET_UNC"
    echo "set target_io_delay    $TARGET_IO"
    # The design's other clocks as {port period_ns ...}: project.sdc makes
    # each one asynchronous to the target clock.
    printf "set extra_clocks       {"
    for c in ${EXTRA_CLOCKS:-}; do
      port="${c%%=*}"; mhz="${c#*=}"
      [[ -n "$port" && "$port" != "$c" ]] || die "EXTRA_CLOCKS: '$c' is not <port>=<MHz>"
      python3 -c "import sys; sys.exit(not float('$mhz') > 0)" 2>/dev/null \
        || die "EXTRA_CLOCKS: '$c' is not <port>=<MHz>"
      printf " %s %s" "$port" "$(python3 -c "print(1000.0/float('$mhz'))")"
    done
    echo " }"
    echo ""
    cat "$SDC_FILE"
  } > "$RESOLVED_SDC"
fi

if [[ "$RUN_MAP" == "1" && -n "$ABC_DRIVER_CELL" ]]; then
  ABC_CONSTR="$OUT_DIR/${TOP}.abc.constr"
  {
    printf "set_driving_cell %s\n" "$ABC_DRIVER_CELL"
    printf "set_load %s\n" "${ABC_LOAD:-0.0}"
  } > "$ABC_CONSTR"
fi

if [[ "$RUN_MAP" == "1" ]]; then
  # Bounded ABC mapping script -- see the comment at the `abc` command below
  # for why the default script's sequential passes are excluded.
  cat > "$OUT_DIR/abc_map.script" <<'ABCEOF'
strash
&get -n
&nf {D}
&put
buffer
upsize {D}
dnsize {D}
stime -p
ABCEOF
  # A kept unit's input port is an ABC primary input, which `buffer` leaves
  # unbuffered, so its whole fanout inside the unit would hang on the
  # parent's driver, which sees the port as one load. The units buffer their
  # inputs; a flat design's inputs stay as they were.
  sed 's/^buffer$/buffer -p/' "$OUT_DIR/abc_map.script" > "$OUT_DIR/abc_map_unit.script"
  grep -qx 'buffer -p' "$OUT_DIR/abc_map_unit.script" || die "abc_map.script has no 'buffer' line"
fi

log "TOP=$TOP  RUN_SYNTH=$RUN_SYNTH RUN_MAP=$RUN_MAP RUN_STA=$RUN_STA"
log "PDK=$PDK  Liberty=${#LIB_LIST[@]}"
log "Sources=${#SRC_FILES[@]}  Incdirs=${#INC_DIRS[@]}  Defines=${#DEFINES[@]}"
[[ -n "$ABC_PERIOD" ]] && log "ABC_PERIOD=$ABC_PERIOD ps" || log "ABC_PERIOD not set"
[[ -n "$RESOLVED_SDC" ]] && log "Resolved SDC: $RESOLVED_SDC"
[[ -n "$ABC_CONSTR" ]] && log "ABC constraints: $ABC_CONSTR"
[[ -n "$SAIF_FILE" ]] && log "SAIF_FILE=$SAIF_FILE  SAIF_INST=${SAIF_INST:-<none>}"

# -------- synth.ys --------
log "Writing $YS"
emit_elab() {
  echo "# Auto-generated by run_synth.sh"
  for l in "${LIB_LIST[@]}"; do printf "read_liberty -lib %q\n" "$l"; done
  # The sources as written, elaborated by Yosys's slang frontend; the SRAM
  # macros stay black-box instances with their parameters.
  echo "# read sources"
  printf "read_slang --top %q --ignore-assertions" "$TOP"
  # The unique-module elaboration: one module per unique body. Instance
  # caching elaborates each (module, parameters, interfaces) once however many
  # instances share it -- yosys-slang turns it off by default -- and the
  # hierarchy is kept wherever slang can keep it (the preprocessed sources
  # keep their modports, -K).
  if [[ "$UNIQUE_ELAB" == "1" ]]; then
    printf " --best-effort-hierarchy --disable-instance-caching=false"
  fi
  for d in "${INC_DIRS[@]}"; do printf " -I %q" "$d"; done
  for d in "${DEFINES[@]}"; do printf " -D %q" "$d"; done
  if [[ -n "$BB_MODULES" ]]; then
    IFS=',' read -r -a bbmods <<< "$BB_MODULES"
    for m in "${bbmods[@]}"; do printf " --blackboxed-module %q" "$m"; done
  fi
  if [[ -n "$ICG_MAP" ]]; then printf " --blackboxed-module VX_clockgate_asic"; fi
  for s in "${SRC_FILES[@]}"; do printf " %q" "$s"; done
  echo
  # read_slang gives every instance of a black box the ports of the first one
  # it meets, and hierarchy then resizes the others' connections to those
  # widths, cutting a 512-bit read to 41 bits and the logic it feeds. Declaring
  # the black box from its parameterized stub keeps each instance's own widths;
  # the stub's localparams, which read_slang passes as parameters, are dropped.
  if [[ -n "$BB_MODULES" ]]; then
    for m in "${bbmods[@]}"; do
      for s in "${SRC_FILES[@]}"; do
        [[ "$(basename "$s")" == "$m.v" || "$(basename "$s")" == "$m.sv" ]] || continue
        for lp in $(sed -n -E 's/^[[:space:]]*localparam[[:space:]]+([A-Za-z_][A-Za-z0-9_]*).*/\1/p' "$s"); do
          printf "setparam -unset %q t:%q\n" "$lp" "$m"
        done
        printf "read_verilog -sv -lib %q\n" "$s"
      done
    done
  fi

  printf "hierarchy -check -top %q\n" "$TOP"
  if [[ -n "$ICG_MAP" ]]; then printf "techmap -map %q\n" "$ICG_MAP"; fi
}
# YOSYS_HIER: elaborate (elab.ys), merge the modules whose bodies came out
# identical (rtlil_dedup.py), then synthesize each unique module once.
if [[ "$UNIQUE_ELAB" == "1" ]]; then
  {
    emit_elab
    # A full opt first, as the flat flow runs it: an opt_clean right after
    # proc cost kmu 4 % area (2026-12).
    echo "proc; opt; opt_hier; opt"
    printf "write_rtlil %q\n" "$OUT_DIR/${TOP}.hier.il"
  } > "$OUT_DIR/elab.ys"
fi
# RUN_ESTIMATE: the elaborated design's size decides whether the build fits
# flat (flow.rpt: `flow flat` or `flow hier`); nothing is synthesized.
if [[ "$RUN_ESTIMATE" == "1" ]]; then
  log "$YOSYS -q -s $OUT_DIR/elab.ys -l $RPT_DIR/yosys_elab.log"
  "$YOSYS" -q -s "$OUT_DIR/elab.ys" -l "$RPT_DIR/yosys_elab.log"
  python3 "$SCRIPT_DIR/keep_plan.py" --size "$OUT_DIR/${TOP}.hier.il" "$TOP" > "$RPT_DIR/flow.rpt"
  rm -f "$OUT_DIR/${TOP}.hier.il"
  cat "$RPT_DIR/flow.rpt"
  stamp "estimate"
  exit 0
fi
{
  if [[ "$YOSYS_HIER" == "1" ]]; then
    for l in "${LIB_LIST[@]}"; do printf "read_liberty -lib %q\n" "$l"; done
    printf "read_rtlil %q\n" "$OUT_DIR/${TOP}.dedup.il"
    printf "hierarchy -top %q\n" "$TOP"
  else
    emit_elab
  fi
  if [[ "$RUN_SYNTH" == "1" ]]; then
    echo "proc; opt"
    # YOSYS_HIER: the boundaries are chosen before the coarse passes, so that
    # a design that keeps none runs them flat as it always did.
    #  - keep_plan.py keeps modules that repeat (two or more instances in the
    #    unit around them), are at least YOSYS_KEEP_MIN gates, and whose
    #    instances share at most a quarter of their input bits, the largest
    #    saving first, until the design fits; each is mapped once (sizes:
    #    keep_hierarchy's estimates after simple techmapping, read from its
    #    log at -min_cost 1, then cleared);
    #  - keep_hierarchy -min_cost then keeps a module whose design below it,
    #    without the boundaries already kept, still estimates over
    #    YOSYS_KEEP_COST gates, which bounds memory. The black boxes (SRAM
    #    macros, clock gates) count 1.
    # opt_hier then carries constants into each kept unit and its constant
    # outputs back out. It only sees a unit's parent, so it runs after
    # flatten, when the constants the unit's siblings drive (core_simt's tex
    # and RTU response buses, 2,100 bits of zeros) sit in that parent, and
    # once more for what those free up.
    if [[ "$YOSYS_HIER" == "1" && "$YOSYS_FLATTEN" == "1" ]]; then
      echo "setattr -mod -set gate_cost_equivalent 1 =A:blackbox"
      printf "tee -q -o %q keep_hierarchy -min_cost 1\n" "$RPT_DIR/keep_cost.log"
      echo "setattr -mod -unset keep_hierarchy"
      printf "exec -- python3 %q %q %q %q %q %q --report %q\n" "$SCRIPT_DIR/keep_plan.py" \
        "$OUT_DIR/${TOP}.dedup.il" "$RPT_DIR/keep_cost.log" "$TOP" "$YOSYS_KEEP_MIN" \
        "$OUT_DIR/keep.ys" "$RPT_DIR/keep_plan.rpt"
      printf "script %q\n" "$OUT_DIR/keep.ys"
      echo "keep_hierarchy -min_cost $YOSYS_KEEP_COST"
      echo "flatten; opt"
      echo "opt_hier; opt"
      echo "opt_hier; opt"
    fi
    echo "fsm; opt"
    echo "memory; opt"
    echo "memory_map; opt"
    echo "alumacc; wreduce; opt"
    if [[ "$YOSYS_SHARE" == "1" ]]; then
      echo "share; opt"
    fi
    if [[ "$YOSYS_FLATTEN" == "1" && "$YOSYS_HIER" != "1" ]]; then
      echo "flatten; opt"
    fi
    echo "techmap; opt"
  fi

  printf "write_verilog -noattr -noexpr -renameprefix syn_ %q\n" "$NET_PRE"
  printf "write_json %q\n" "$JOUT"

  if [[ "$RUN_MAP" == "1" ]]; then
    # Flop cell selection is the single largest area term (flops are ~32% of
    # this design), and dfflibmap picks one cell per FF type by its own cost
    # model. DFF_DONT_USE withholds cells whose selection costs area for no
    # timing: ASAP7 carries a non-inverting flop only at x4 drive, so yosys
    # 0.69 -- which prefers non-inverting cells where 0.57 took the cheapest --
    # mapped all 129564 flops to DFFHQx4 (0.3645) instead of DFFHQNx1 (0.2916),
    # +25% sequential area with Fmax slightly WORSE.
    #
    # %s, not %q: these are globs, and %q escapes the asterisks
    # (\*DFFHQx4\*), which yosys then matches literally and never applies.
    # Values are whitespace-split above, so no token can carry a space.
    dff_dont_use=""
    for c in $DFF_DONT_USE; do
      dff_dont_use+=" -dont_use $c"
    done
    # Every remaining flip-flop enable becomes a clock-gating cell before the
    # flops map to the library, which has no enable flops.
    if [[ -n "$ICG_INFER" ]]; then echo "$ICG_INFER"; fi
    printf "dfflibmap%s -liberty %q\n" "$dff_dont_use" "$LIB_TGT"
    # Bounded ABC script: yosys's default -liberty script minus its sequential
    # passes (&fraig; scorr; dc2; dretime; retime; &dch). Two reasons, both
    # load-bearing:
    #
    #   - scorr/&dch have no runtime bound and blow up on flop count: gfx
    #     (517914 DFFs) sat in them for 16+ hours without terminating, while
    #     this script maps the identical netlist in under 4 minutes and meets
    #     the same 2500ps target (1469ps critical path). core and rtu owed
    #     their 4-5 hour builds to the same passes.
    #   - retime/dretime move flops, so the gate would be measuring a design
    #     ABC re-architected rather than the RTL as written. A synthesis
    #     regression gate must not do sequential re-timing.
    #
    # The mapper (&nf) is unchanged from the default script, so results stay
    # comparable in kind; baselines were re-recorded when this landed.
    #
    # The script goes through a FILE, not the +cmd;cmd inline form: the inline
    # form's ;&{} characters have to survive printf %q, this .ys file AND
    # yosys's tokenizer, and in practice they did not (%q's backslashes reached
    # ABC verbatim, and yosys's brace handling relocated the first {D}'s
    # closing brace). A file path has no metacharacters to lose. Yosys applies
    # the {D} -> "-D <period>" substitution to script files all the same.
    abc_constr=""
    if [[ -n "$ABC_CONSTR" ]]; then printf -v abc_constr -- "-constr %q" "$ABC_CONSTR"; fi
    if [[ "$YOSYS_HIER" == "1" && "$YOSYS_FLATTEN" == "1" ]]; then
      # A kept unit's input ports are buffered inside it (buffer -p), and a
      # buffer in front of each of its instances' input pins lets ABC see the
      # fanout of the net that drives them (boundary_bufs.py).
      printf "tee -q -o %q portlist -m A:keep_hierarchy\n" "$OUT_DIR/kept_ports.v"
      printf "exec -- python3 %q %q %q %q\n" "$SCRIPT_DIR/boundary_bufs.py" \
        "$OUT_DIR/kept_ports.v" "$OUT_DIR/boundary_map.v" "$OUT_DIR/boundary.ys"
      printf "techmap -map %q\n" "$OUT_DIR/boundary_map.v"
      printf "script %q\n" "$OUT_DIR/boundary.ys"
      printf "abc -markgroups -D %q -liberty %q %s -script %q A:keep_hierarchy\n" "$ABC_PERIOD" "$LIB_TGT" "$abc_constr" "$OUT_DIR/abc_map_unit.script"
      printf "abc -markgroups -D %q -liberty %q %s -script %q A:keep_hierarchy %%n\n" "$ABC_PERIOD" "$LIB_TGT" "$abc_constr" "$OUT_DIR/abc_map.script"
    else
      printf "abc -markgroups -D %q -liberty %q %s -script %q\n" "$ABC_PERIOD" "$LIB_TGT" "$abc_constr" "$OUT_DIR/abc_map.script"
    fi
    # Drop what mapping left behind before anything measures or reads the
    # netlist. Without it the gate reports dead cells as area, and the written
    # netlist carries undriven `assign w = 'hx` wires -- frontend function
    # scopes that survive as debris. OpenSTA's Verilog reader rejects those
    # outright once Yosys marks them `signed` (0.69 does, 0.57 did not), which
    # is how a missing clean read as a Yosys incompatibility.
    printf "opt_clean -purge\n"
    printf "tee -o %q stat -liberty %q -top %q -width -tech cmos\n" "$RPT_DIR/stat_lib.rpt" "$LIB_TGT" "$TOP"
    # Named alike in both netlists: sta_split.py cuts each unit's ILM from
    # the RTLIL one, and names its pins in the Verilog one.
    if [[ "$YOSYS_HIER" == "1" ]]; then printf "rename -enumerate\n"; fi
    printf "write_verilog -noattr -noexpr %q\n" "$NET_POST"
    if [[ "$YOSYS_HIER" == "1" ]]; then printf "write_rtlil %q\n" "${NET_POST%.v}.il"; fi
  fi
} > "$YS"
stamp "gen-ys"

# -------- run yosys --------
rm -f "$RPT_DIR/yosys_elab_peak_kb.rpt"
if [[ "$YOSYS_HIER" == "1" ]]; then
  log "$YOSYS -q -s $OUT_DIR/elab.ys -l $RPT_DIR/yosys_elab.log"
  ELAB_RUN=("$YOSYS" -q -s "$OUT_DIR/elab.ys" -l "$RPT_DIR/yosys_elab.log")
  if [[ ${#PEAK_TIME[@]} -gt 0 ]]; then
    ELAB_RUN=("${PEAK_TIME[@]}" "$RPT_DIR/yosys_elab_peak_kb.rpt" "${ELAB_RUN[@]}")
  fi
  "${ELAB_RUN[@]}"
  stamp "yosys-elab"
  python3 "$SCRIPT_DIR/rtlil_dedup.py" "$OUT_DIR/${TOP}.hier.il" "$OUT_DIR/${TOP}.dedup.il" \
    --report "$RPT_DIR/dedup.rpt"
  rm -f "$OUT_DIR/${TOP}.hier.il"
  stamp "dedup"
fi
# The RTLIL netlist is written only by a unique-module run; a flat one must
# not leave sta_split.py an older one.
rm -f "${NET_POST%.v}.il"
log "$YOSYS -q -s $YS -l $YLOG"
YOSYS_RUN=("$YOSYS" -q -s "$YS" -l "$YLOG")
if [[ ${#PEAK_TIME[@]} -gt 0 ]]; then
  YOSYS_RUN=("${PEAK_TIME[@]}" "$RPT_DIR/yosys_peak_kb.rpt" "${YOSYS_RUN[@]}")
fi
"${YOSYS_RUN[@]}"
# The summary's Yosys peak is the larger of the two runs.
if [[ -s "$RPT_DIR/yosys_elab_peak_kb.rpt" && -s "$RPT_DIR/yosys_peak_kb.rpt" ]]; then
  e=$(tail -1 "$RPT_DIR/yosys_elab_peak_kb.rpt"); y=$(tail -1 "$RPT_DIR/yosys_peak_kb.rpt")
  if [[ "$e" =~ ^[0-9]+$ && "$y" =~ ^[0-9]+$ && "$e" -gt "$y" ]]; then
    echo "$e" > "$RPT_DIR/yosys_peak_kb.rpt"
  fi
fi
stamp "yosys"

# -------- strip net signedness for OpenSTA --------
# OpenSTA's Verilog grammar has no `signed` keyword, so ONE signed net
# declaration makes it reject the whole netlist:
#   Error: 171 <netlist> line N, syntax error
# and the DUT reports no timing or power at all. Yosys preserves signedness on
# every wire it writes as of 0.69; 0.57 dropped it, which is why this surfaced
# with the toolchain bump rather than with the RTL.
#
# Signedness is information-free in a MAPPED netlist -- these are bit vectors
# between library cells, and nothing in timing or power interprets them -- so
# removing the qualifier cannot change what STA computes.
#
# This is a WORKAROUND, not a fix (AGENTS.md S3): the defect is OpenSTA's
# reader, which should accept and ignore `signed`. Follow-up is an upstream
# patch there, after which this block goes away.
if [[ "$RUN_MAP" == "1" && -f "$NET_POST" ]]; then
  n=$(grep -cE '^[[:space:]]*(wire|reg|input|output|inout)[[:space:]]+signed[[:space:]]' "$NET_POST" || true)
  if [[ "$n" != "0" ]]; then
    sed -i -E 's/^([[:space:]]*(wire|reg|input|output|inout))[[:space:]]+signed[[:space:]]+/\1 /' "$NET_POST"
    log "stripped 'signed' from $n net declarations (OpenSTA reader limitation)"
  fi
  stamp "strip-signed"
fi

# The SRAM black boxes keep their parameters on each instance (read_slang
# --blackboxed-module), which OpenSTA's Verilog reader rejects. STA times them
# by their ports alone, and the SRAM estimate reads the port widths from the
# JSON netlist, written before this, so the mapped netlist drops them.
if [[ "$RUN_MAP" == "1" && -f "$NET_POST" && -n "$BB_MODULES" ]]; then
  python3 - "$NET_POST" "$BB_MODULES" <<'PYEOF'
import re, sys
path, mods = sys.argv[1], sys.argv[2].split(",")
text = open(path).read()
out, pos, n = [], 0, 0
pat = re.compile(r"\b(%s)\s*#\s*\(" % "|".join(map(re.escape, filter(None, mods))))
for m in pat.finditer(text):
    if m.start() < pos:
        continue
    depth, i = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    out.append(text[pos:m.start()] + m.group(1))
    pos, n = i, n + 1
out.append(text[pos:])
open(path, "w").write("".join(out))
print("stripped parameters from %d black-box instances" % n)
PYEOF
  stamp "strip-bb-params"
fi

# -------- run sram area estimation --------
if [[ -n "$BB_MODULES" ]]; then
  if [[ -f "$JOUT" && -f "$SCRIPT_DIR/sram_cost.py" ]]; then
      log "Running SRAM Area Estimator..."
      BB_ARGS=$(echo "$BB_MODULES" | tr ',' ' ')

      python3 "$SCRIPT_DIR/sram_cost.py" "$JOUT" \
          --top "$TOP" \
          --modules $BB_ARGS \
          --width-ports $SRAM_W_PORTS \
          --addr-ports $SRAM_A_PORTS \
          --bit-area "$SRAM_BIT_AREA" \
          --overhead "$SRAM_OVERHEAD" \
          --port-area "$SRAM_PORT_AREA" \
          | tee "$RPT_DIR/sram_area.rpt"
  else
      log "Warning: Skipping SRAM estimation. (Missing JSON or script)"
  fi
else
  log "Skipping SRAM Area Estimation (BB_MODULES is empty)"
fi

# -------- optional OpenSTA (run_sta.tcl colocated) --------
if [[ "$RUN_STA" == "1" ]]; then
  # Resolve $STA: prefer the absolute path the caller gave us; otherwise
  # accept any sta on PATH; otherwise error out.
  if [[ ! -x "$STA" ]] && ! command -v "$STA" >/dev/null 2>&1; then
    echo "ERROR: OpenSTA ('$STA') not found; required when RUN_STA=1" >&2
    exit 1
  fi
  STA_SCRIPT="$SCRIPT_DIR/run_sta.tcl"
  NETLIST="$NET_POST"; [[ -f "$NETLIST" ]] || NETLIST="$NET_PRE"
  STA_SDC="${RESOLVED_SDC:-$SDC_FILE}"
  log "TOP=$TOP NETLIST=$NETLIST LIB_TGT=$LIB_TGT LIB_ROOT=$LIB_ROOT SDC_FILE=$STA_SDC RPT_DIR=$RPT_DIR SAIF_FILE=$SAIF_FILE SAIF_INST=$SAIF_INST $STA $STA_SCRIPT"
  # `set -e` would abort before the log is echoed, so a failing sta -- a
  # dynamic-loader error above all, which prints nothing on the terminal and
  # only sets exit 127 -- would leave the build with no diagnosis at all.
  sta_rc=0
  STA_RUN=("$STA" "$STA_SCRIPT")
  if [[ ${#PEAK_TIME[@]} -gt 0 ]]; then
    STA_RUN=("${PEAK_TIME[@]}" "$RPT_DIR/sta_peak_kb.rpt" "${STA_RUN[@]}")
  fi
  # A netlist that kept units (more than one module) is timed one unique
  # unit at a time (sta_split.py), which bounds STA's memory by the largest
  # unit; a SAIF annotates the whole design's hierarchy, so it is read by the
  # whole-design STA.
  n_mod=$(grep -c '^module ' "$NETLIST" || true)
  if [[ "$STA_SPLIT" == "1" && "$n_mod" -gt 1 && -z "$SAIF_FILE" ]]; then
    STA_RUN=(python3 "$SCRIPT_DIR/sta_split.py" --netlist "$NETLIST" --top "$TOP"
             --sta "$STA" --yosys "$YOSYS" --tcl "$STA_SCRIPT" --rpt-dir "$RPT_DIR")
    if [[ ${#PEAK_TIME[@]} -gt 0 ]]; then STA_RUN+=(--peak-time /usr/bin/time); fi
    if [[ -s "${NETLIST%.v}.il" ]]; then STA_RUN+=(--rtlil "${NETLIST%.v}.il"); fi
  fi
  TOP=$TOP NETLIST="$NETLIST" LIB_TGT="$LIB_TGT" LIB_ROOT="$LIB_ROOT" SDC_FILE="$STA_SDC" RPT_DIR="$RPT_DIR" SAIF_FILE="$SAIF_FILE" SAIF_INST="$SAIF_INST" "${STA_RUN[@]}" > "$RPT_DIR/sta.log" 2>&1 || sta_rc=$?
  cat "$RPT_DIR/sta.log"
  if [[ $sta_rc -ne 0 ]]; then
    die "OpenSTA ('$STA') exited $sta_rc; see $RPT_DIR/sta.log"
  fi
  if [[ -n "$SAIF_FILE" ]]; then
    [[ -s "$RPT_DIR/saif_annotated.rpt" ]] || die "SAIF annotation report was not produced"
    grep -Eq '^saif[[:space:]]+[1-9][0-9]*$' "$RPT_DIR/saif_annotated.rpt" \
      || die "SAIF annotated zero pins; check SAIF_INST and the SAIF hierarchy"
  fi
  stamp "sta"
fi

echo
echo "DONE. Top: $TOP  |  RUN_SYNTH=$RUN_SYNTH  RUN_MAP=$RUN_MAP  RUN_STA=$RUN_STA"
TOTAL=$(( $(now_ms) - START_MS ))
echo "TOTAL ELAPSED: $(hhmmss $TOTAL)"
