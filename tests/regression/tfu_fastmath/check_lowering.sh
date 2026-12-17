#!/bin/bash
# Checks how tfu_fastmath's kernel object lowered each operation (op_* in
# kernel.cpp). Every failed check is reported; the exit status is 1 if any.
#
#   check_lowering.sh tfu  <llvm-bin> <obj>  fast math with -mrecip: each op_*
#       has its own TFU instruction, no fdiv.s, no libm call; sqrtf is the one
#       operation on the FPU (fsqrt.s)
#   check_lowering.sh fpu  <llvm-bin> <obj>  fast math without -mrecip: the
#       transcendentals and sqrtf as above; divide and reciprocal square root
#       stay fdiv.s/fsqrt.s
#   check_lowering.sh none <llvm-bin> <obj>  no TFU instruction at all

mode=$1
bin=$2
obj=$3
dump=$("$bin/llvm-objdump" -d "$obj") || exit 1
undef=$("$bin/llvm-nm" -u "$obj") || exit 1
fail=0

error() {
  echo "FAILED ($mode, $obj): $*"
  fail=1
}

# A function's code: its own section, as the kernel builds with
# -ffunction-sections (local labels split the symbol's listing).
body() {
  awk -v s="Disassembly of section .text.$1:" \
    '$0 == s { p = 1; next } p && /^Disassembly of section/ { exit } p' <<< "$dump"
}

# The code of every other function.
others() {
  awk -v s="Disassembly of section .text.$1:" \
    '/^Disassembly of section/ { skip = ($0 == s) } !skip' <<< "$dump"
}

expect() { # <function> <mnemonic>
  local b
  b=$(body "$1")
  if [ -z "$b" ]; then
    error "no function $1"
  elif ! grep -qE "\\b${2//./\\.}\\b" <<< "$b"; then
    error "$1 has no $2"
  fi
}

TRANSCENDENTAL="op_exp2:vx_ex2.s op_exp:vx_ex2.s op_exp10:vx_ex2.s
  op_log2:vx_lg2.s op_log:vx_lg2.s op_log10:vx_lg2.s op_sin:vx_sinpi.s
  op_cos:vx_cospi.s op_tanh:vx_tanh.s"
RECIPROCAL="op_div:vx_rcp.s op_div_shared:vx_rcp.s op_recip:vx_rcp.s
  op_rsqrt:vx_rsqrt.s"
FPU="op_div:fdiv.s op_div_shared:fdiv.s op_recip:fdiv.s op_rsqrt:fsqrt.s"
SQRT="op_sqrt:fsqrt.s"
LIBM='\b(exp2f|expf|exp10f|log2f|logf|log10f|sinf|cosf|tanhf|sqrtf)\b'
TFU='\bvx_(rcp|rsqrt|ex2|lg2|sinpi|cospi|tanh)\.s\b'

case $mode in
tfu | fpu)
  pairs="$TRANSCENDENTAL $SQRT"
  if grep -qE "$TFU" <<< "$(body op_sqrt)"; then
    error "op_sqrt uses the TFU"
  fi
  if [ "$mode" = tfu ]; then
    pairs="$pairs $RECIPROCAL"
    if grep -qE '\bfdiv\.s\b' <<< "$dump" ||
      grep -qE '\bfsqrt\.s\b' <<< "$(others op_sqrt)"; then
      error "divide or reciprocal square root stayed on the FPU"
    fi
  else
    pairs="$pairs $FPU"
    if grep -qE '\bvx_(rcp|rsqrt)\.s\b' <<< "$dump"; then
      error "divide or reciprocal square root uses the TFU without -mrecip"
    fi
  fi
  for p in $pairs; do
    expect "${p%%:*}" "${p#*:}"
  done
  if grep -qE "$LIBM" <<< "$undef"; then
    error "calls libm: $(grep -oE "$LIBM" <<< "$undef" | tr '\n' ' ')"
  fi
  ;;
none)
  if grep -qE "$TFU" <<< "$dump"; then
    error "uses the TFU without fast math"
  fi
  ;;
*)
  echo "usage: $0 tfu|fpu|none <llvm-bin> <obj>"
  exit 2
  ;;
esac
exit $fail
