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

# Checks the Verilator UNISIM models against Vivado's UNISIM library in xsim.
# Each equiv/<name>.sv instantiates the real primitive and our model (renamed
# VXM_<PRIM>) side by side and prints "EQUIV <name> cycles=<n> mismatches=<m>".

set -u

EQUIV_DIR=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$(dirname "$EQUIV_DIR")
WORK_DIR=$PWD/equiv_work
CYCLES=200000

show_usage()
{
  echo "Usage: $0 [-o <workdir>] [-c <cycles>] [test ...]"
  echo "  -o <workdir>  scratch directory (default: ./equiv_work)"
  echo "  -c <cycles>   random cycles per test (default: 200000)"
  echo "  test          names of equiv/<test>.sv to run (default: all)"
  echo "Requires Vivado on PATH, e.g. source /tools/Xilinx/Vivado/2024.2/settings64.sh"
}

while getopts "o:c:h" opt; do
  case $opt in
    o) WORK_DIR=$OPTARG ;;
    c) CYCLES=$OPTARG ;;
    h) show_usage; exit 0 ;;
    *) show_usage; exit 2 ;;
  esac
done
shift $((OPTIND - 1))

for tool in xvlog xelab xsim; do
  if ! command -v $tool > /dev/null; then
    echo "error: $tool not found; source /tools/Xilinx/Vivado/<version>/settings64.sh first" >&2
    exit 2
  fi
done
XILINX_VIVADO=${XILINX_VIVADO:-$(dirname "$(dirname "$(command -v xvlog)")")}
GLBL=$XILINX_VIVADO/data/verilog/src/glbl.v
if [ ! -f "$GLBL" ]; then
  echo "error: $GLBL not found" >&2
  exit 2
fi

if [ $# -eq 0 ]; then
  set -- $(cd "$EQUIV_DIR" && ls *.sv | sed 's/\.sv$//')
fi

mkdir -p "$WORK_DIR"
WORK_DIR=$(cd "$WORK_DIR" && pwd)

# Rename every model module (and any reference to it) to VXM_<PRIM> so it can
# coexist with the real primitive from unisims_ver.
MODELS_DIR=$WORK_DIR/models
rm -rf "$MODELS_DIR"
mkdir -p "$MODELS_DIR"
PRIMS=$(cd "$MODEL_DIR" && ls *.v | sed 's/\.v$//')
SED_ARGS=()
for p in $PRIMS; do
  SED_ARGS+=(-e "s/\\b$p\\b/VXM_$p/g")
done
for p in $PRIMS; do
  sed -E "${SED_ARGS[@]}" "$MODEL_DIR/$p.v" > "$MODELS_DIR/VXM_$p.v"
done

failed=()
for t in "$@"; do
  src=$EQUIV_DIR/$t.sv
  dir=$WORK_DIR/$t
  rm -rf "$dir"
  mkdir -p "$dir"
  if [ ! -f "$src" ]; then
    echo "$t: FAILED (missing $src)"
    failed+=("$t")
    continue
  fi
  # Compile only the models the test uses (and the models they instantiate).
  used=$(grep -ohE '\bVXM_[A-Za-z0-9_]+' "$src" | sort -u)
  while :; do
    more=$(for m in $used; do [ -f "$MODELS_DIR/$m.v" ] && grep -ohE '\bVXM_[A-Za-z0-9_]+' "$MODELS_DIR/$m.v"; done | sort -u)
    all=$(echo $used $more | tr ' ' '\n' | sort -u)
    [ "$all" = "$used" ] && break
    used=$all
  done
  files=()
  for m in $used; do
    [ -f "$MODELS_DIR/$m.v" ] && files+=("$MODELS_DIR/$m.v")
  done
  (
    cd "$dir" &&
    xvlog -sv "$GLBL" "${files[@]}" "$src" > xvlog.log 2>&1 &&
    xelab -L unisims_ver -timescale 1ns/1ps -debug off -s tb_snap tb glbl > xelab.log 2>&1 &&
    xsim tb_snap -R -testplusarg CYCLES=$CYCLES > xsim.log 2>&1
  )
  line=$(grep -h "^EQUIV $t " "$dir"/xsim.log 2>/dev/null | tail -1)
  if [ -z "$line" ]; then
    echo "$t: FAILED (no EQUIV line, see $dir/*.log)"
    failed+=("$t")
  else
    echo "$line"
    m=$(echo "$line" | sed -n 's/.*mismatches=\([0-9]*\).*/\1/p')
    [ "$m" = "0" ] || failed+=("$t")
  fi
done

echo "---- summary: $(( $# - ${#failed[@]} ))/$# passed"
if [ ${#failed[@]} -ne 0 ]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
