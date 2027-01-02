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

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Fail loudly: abort on the first failing command and propagate failures from
# every stage of a pipeline.
set -eo pipefail

# The preprocessor is CIRCT's SystemVerilog frontend; hw/syn/common.mk exports
# its absolute path.
CIRCT_VERILOG="${CIRCT_VERILOG:-circt-verilog}"

defines=()
includes=()
externs=()
source_files=()

output_file=""
define_header=""
top_module=""
copy_folder=""
preprocessor=0
fold=0
keep_modports=0
modport_modules=""

defines_str=""
params_str=""
includes_str=""

# Helper function to append options
add_option() {
    if [ -n "$1" ]; then
        echo "$1 $2"
    else
        echo "$2"
    fi
}

# Parse command arguments
while getopts D:G:T:I:J:O:H:C:B:PFKh flag
do
  case "${flag}" in
    D)  defines+=( ${OPTARG} )
        defines_str=$(add_option "$defines_str" "-D${OPTARG}")
        ;;
    G)  params_str=$(add_option "$params_str" "-G${OPTARG}")
        ;;
    T)  top_module="${OPTARG}"
        ;;
    I)  includes+=( ${OPTARG} )
        includes_str=$(add_option "$includes_str" "-I${OPTARG}")
        ;;
    J)  externs+=( ${OPTARG} )
        includes_str=$(add_option "$includes_str" "-I${OPTARG}")
        ;;
    O)  output_file="${OPTARG}"
        ;;
    H)  define_header="${OPTARG}"
        ;;
    C)  copy_folder="${OPTARG}"
        ;;
    P)  preprocessor=1
        ;;
    F)  fold=1
        ;;
    K)  keep_modports=1
        ;;
    B)  modport_modules="${OPTARG}"
        ;;
    h)  echo "Usage: [-D<macro>] [-G<param>=<value>] [-T<top-module>] [-I<include-path>] [-J<external-path>] [-O<output-file>] [-C<dest-folder>: copy to] [-H<define_header>] [-P: macro preprocessing] [-F: fold asynchronous RAM reads into block RAM] [-K: keep modport qualifiers in preprocessed copies] [-B<module,...>: keep them only in the copies that declare these modules] [-h help] [files...]"
        exit 0
        ;;
    \?) echo "Invalid option: -$OPTARG" 1>&2
        exit 1
        ;;
  esac
done

# Remaining args are explicit source files
shift $((OPTIND - 1))
for arg in "$@"; do
  source_files+=( "$arg" )
done

# Optional header with `define`s
if [ "$define_header" != "" ]; then
    directory=$(dirname "$define_header")
    mkdir -p "$directory"
    {
        # dump defines into a header file
        for value in ${defines[@]}; do
            arrNV=(${value//=/ })
            if (( ${#arrNV[@]} > 1 )); then
                echo "\`define ${arrNV[0]} ${arrNV[1]}"
            else
                echo "\`define $value"
            fi
        done
    } > "$define_header"
fi

# Helper to copy/preprocess a single file
copy_one_file() {
  local file="$1"
  [ -f "$file" ] || return 0

  local file_ext="${file##*.}"
  local file_name
  file_name=$(basename -- "$file")

  if [ "$preprocessor" != 0 ] && { [ "$file_ext" = "v" ] || [ "$file_ext" = "sv" ]; }; then
    local dest="$copy_folder/$file_name"
    local input="$file"
    local temp_file=""
    if [[ -n "$params_str" && "$file_name" == "$top_module."* ]]; then
      temp_file=$(mktemp)
      "$SCRIPT_DIR"/repl_params.py $params_str -T"$top_module" "$file" > "$temp_file"
      input="$temp_file"
    fi
    # Trust the preprocessor's exit status, not the output size: a missing
    # tool, unresolved include, or preprocessor error returns non-zero and is
    # caught here rather than far downstream. An *empty but successful* output
    # is legitimate — config-gated modules (e.g. VX_decompressor.sv when RVC is
    # disabled) preprocess to nothing — so emptiness alone must not fail.
    if ! "$CIRCT_VERILOG" -E $defines_str $includes_str "$input" -o "$dest"; then
      if [ -n "$temp_file" ]; then rm -f "$temp_file"; fi
      echo "gen_sources.sh: error: circt-verilog failed to preprocess '$file'" >&2
      echo "  using CIRCT_VERILOG='$CIRCT_VERILOG' — ensure it is reachable" \
           "(set CIRCT_VERILOG / CIRCT_PATH, see hw/syn/common.mk) and that" \
           "the include paths and defines resolve." >&2
      exit 1
    fi
    if [ -n "$temp_file" ]; then rm -f "$temp_file"; fi
  else
    cp -f "$file" "$copy_folder"
  fi
  # Return success explicitly: under `set -e` a non-zero status from the last
  # command above (e.g. a skipped conditional) would otherwise abort the run.
  return 0
}

# Optional copy phase
if [ -n "$copy_folder" ]; then
  mkdir -p "$copy_folder"

  # Files from include dirs. Use process substitution (not `find | while`)
  # so copy_one_file runs in this shell — a failure there must abort the whole
  # script, but an `exit` inside a piped `while` would only kill the subshell.
  for dir in "${includes[@]}"; do
    while IFS= read -r file; do
      copy_one_file "$file"
    done < <(find "$dir" -maxdepth 1 -type f)
  done

  # Files passed explicitly on the command line
  for file in "${source_files[@]}"; do
    copy_one_file "$file"
  done

  # Files from extern dirs (-J). When preprocessing, run them through the
  # same path as everything else so their `include directives get inlined.
  # This makes the packaged output self-contained — downstream synthesis
  # does not need the third-party source tree on disk (e.g.
  # cvfpu's common_cells/*.svh headers, which IP packaging does not carry
  # along since they are reachable only via +incdir+).
  if [ "$preprocessor" != 0 ]; then
    for dir in "${externs[@]}"; do
      while IFS= read -r file; do
        copy_one_file "$file"
      done < <(find "$dir" -maxdepth 1 -type f \( -name "*.v" -o -name "*.sv" \))
    done
  fi

  # Strip modport qualifiers from preprocessed copies
  # (Vivado doesn't support modport qualifiers in interface port declarations).
  # -K keeps them: Design Compiler elaborates an interface port without a
  # modport as inout, which leaves multiply-driven nets it cannot buffer.
  # -B keeps them only in the copies that declare the named modules, the
  # black boxes of a CIRCT elaboration: CIRCT has no body to infer a black
  # box's port directions from, so it takes them from the modports. Elsewhere
  # they are stripped, because CIRCT makes every modport output a driving
  # output port, even one the module leaves to its parent to drive.
  if [ "$preprocessor" != 0 ] && [ "$keep_modports" = 0 ]; then
    keep_re=""
    if [ -n "$modport_modules" ]; then
      keep_re="^[[:space:]]*module[[:space:]]+(${modport_modules//,/|})([[:space:]]|#|\(|$)"
    fi
    for f in "$copy_folder"/*.sv; do
      [ -f "$f" ] || continue
      if [ -n "$keep_re" ] && grep -qE "$keep_re" "$f"; then
        continue
      fi
      sed -i 's/\b\(VX_[A-Za-z0-9_]*_if\)\.\(master\|slave\|tap\|monitor\)\b/\1/g' "$f"
    done
  fi
fi

# Optional RAM fold (-F): patch the preprocessed copies so that every
# block-RAM-sized VX_dp_ram that reads combinationally reads a registered next
# address instead, which every synthesis tool maps to block RAM. The report
# and the patch land in the copy folder. RAM_FOLD_PYTHON is a python3 with
# pyslang 11 or 12.
if [ "$fold" != 0 ]; then
    if [ -z "$copy_folder" ] || [ "$preprocessor" = 0 ] || [ -z "$top_module" ]; then
        echo "gen_sources.sh: error: -F needs preprocessed copies (-P -C) and a top module (-T)" >&2
        exit 1
    fi
    fold_files=()
    while IFS= read -r f; do
        fold_files+=( "$f" )
    done < <(find "$(realpath "$copy_folder")" -maxdepth 1 -type f \( -name "*.v" -o -name "*.sv" \) | sort)
    if ! "${RAM_FOLD_PYTHON:-python3}" "$SCRIPT_DIR"/ram_fold.py --top "$top_module" $defines_str \
            --report "$copy_folder/ram_fold.rpt" --diff "$copy_folder/ram_fold.diff" "${fold_files[@]}"; then
        echo "gen_sources.sh: error: ram_fold.py failed (RAM_FOLD_PYTHON='${RAM_FOLD_PYTHON:-python3}'," \
             "which needs pyslang 11 or 12)" >&2
        exit 1
    fi
fi

# Optional filelist generation
# Order-sensitive consumers (Vivado's manual compile order, Questa, VCS, xsim)
# need every package compiled before its importers. Detect packages by content, not filename: vendored IP ships
# packages whose names lack the _pkg suffix (e.g. cvfpu's defs_div_sqrt_mvp.sv).
is_package_file() {
    grep -qE '^[[:space:]]*package[[:space:]]+[A-Za-z_]' "$1" 2>/dev/null
}

list_sources() {
    find "$(realpath "$1")" -maxdepth 1 -type f \( -name "*.v" -o -name "*.sv" \) -print
}

# The packages of every directory given, each after the packages it imports
# (package_order.py): directory order alone misplaces an importer.
list_packages() {
    local dir f pkgs=()
    for dir in "$@"; do
        while IFS= read -r f; do
            if is_package_file "$f"; then pkgs+=( "$f" ); fi
        done < <(list_sources "$dir")
    done
    if [ ${#pkgs[@]} -gt 0 ]; then
        python3 "$SCRIPT_DIR"/package_order.py "${pkgs[@]}"
    fi
}

list_non_packages() {
    list_sources "$1" | while IFS= read -r f; do
        if ! is_package_file "$f"; then echo "$f"; fi
    done
}

if [ "$output_file" != "" ]; then
    # Ordered before the list is written, so a cycle leaves no partial list.
    copy_mode=0
    if [ -n "$copy_folder" ] && [ "$preprocessor" != 0 ]; then copy_mode=1; fi
    extern_packages=""
    if [ "$copy_mode" = 0 ] && [ ${#externs[@]} -gt 0 ]; then
        extern_packages=$(list_packages "${externs[@]}")
    fi
    if [ "$copy_folder" != "" ]; then
        packages=$(list_packages "$copy_folder")
    else
        packages=$(list_packages "${includes[@]}")
    fi
    {
        # If we didn't generate a header, push +define+ into the filelist
        if [ -z "$define_header" ]; then
            for value in ${defines[@]}; do
                echo "+define+$value"
            done
        fi

        # Extern (-J) files. When preprocessing into a copy folder they
        # have already been inlined+copied there by the copy phase above,
        # and get emitted below alongside the rest of the copy-folder
        # sources — so the packaged output stays self-contained. Otherwise
        # list them in place via +incdir+ search paths.
        if [ "$copy_mode" = 0 ]; then
            # extern search paths
            for dir in ${externs[@]}; do
                echo "+incdir+$(realpath "$dir")"
            done

            # extern packages first, then the remaining .v/.sv files
            if [ -n "$extern_packages" ]; then echo "$extern_packages"; fi
            for dir in ${externs[@]}; do
                list_non_packages "$dir"
            done
        fi

        if [ "$copy_folder" != "" ]; then
            # All files have been copied; just point to the copy folder
            echo "+incdir+$(realpath "$copy_folder")"
            if [ -n "$packages" ]; then echo "$packages"; fi
            list_non_packages "$copy_folder" | { grep -e '_if\.sv$' || true; }
            list_non_packages "$copy_folder" | { grep -v -e '_if\.sv$' || true; }
        else
            # Use original include dirs
            for dir in ${includes[@]}; do
                echo "+incdir+$(realpath "$dir")"
            done

            # packages, then *_if.sv (interfaces), then remaining .v/.sv from include dirs
            if [ -n "$packages" ]; then echo "$packages"; fi
            for dir in ${includes[@]}; do
                list_non_packages "$dir" | { grep -e '_if\.sv$' || true; }
            done
            for dir in ${includes[@]}; do
                list_non_packages "$dir" | { grep -v -e '_if\.sv$' || true; }
            done

            # add source files
            for file in "${source_files[@]}"; do
                echo "$(realpath "$file")"
            done
        fi
    } > "$output_file"
fi
