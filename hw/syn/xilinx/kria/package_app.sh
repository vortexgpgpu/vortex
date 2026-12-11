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

# Package a Kria app from a fixed XSA: <app>.bit.bin (bitstream in the FPGA
# manager's format), <app>.dtbo (the PL device-tree overlay) and shell.json.
#
# The overlay's PS-side part (fpga-full firmware, PL clocks, AFI port widths)
# comes from the XSA through sdtgen and lopper; the AFU node comes from the
# driver's fragment (--afu-dtsi), which replaces the generic node lopper
# derives from the block design.
#
# usage: package_app.sh --xsa <xsa> --app <name> --out <dir> --afu-dtsi <dtsi>
#                       [--shell-type XRT_FLAT|PL_FLAT] [--work <dir>]
#                       [--afu-module <module>] [--afu-irqs <irq,...>]
#                       [--define <NAME>[=<VALUE>]]...
# --afu-module/--afu-irqs: the AFU's module and interrupt outputs, if not the
# Vortex AFU's (vortex_afu; interrupt,disp_interrupt). An empty --afu-irqs: none.
# --define: a macro for the C preprocessor, which the AFU fragment goes through
# first (e.g. VORTEX_KRIA_DISPLAY for the Vortex AFU with its display engine,
# VORTEX_KRIA_CLOCK_HZ=<Hz> for its kernel clock).

set -eo pipefail

SHELL_TYPE=XRT_FLAT
DEFINES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --xsa)        XSA=$2; shift 2 ;;
        --app)        APP=$2; shift 2 ;;
        --out)        OUT=$2; shift 2 ;;
        --afu-dtsi)   AFU_DTSI=$2; shift 2 ;;
        --shell-type) SHELL_TYPE=$2; shift 2 ;;
        --work)       WORK=$2; shift 2 ;;
        --afu-module) AFU_MODULE=$2; shift 2 ;;
        --afu-irqs)   AFU_IRQS=$2; AFU_IRQS_SET=1; shift 2 ;;
        --define)     DEFINES+=("-D$2"); shift 2 ;;
        *) echo "package_app.sh: unknown argument '$1'" >&2; exit 1 ;;
    esac
done
: "${XSA:?--xsa is required}" "${APP:?--app is required}" "${OUT:?--out is required}" "${AFU_DTSI:?--afu-dtsi is required}"
XSA=$(realpath "$XSA")
OUT=$(realpath -m "$OUT")
WORK=$(realpath -m "${WORK:-$OUT/../package}")
SCRIPT_DIR=$(dirname "$(realpath "$0")")

for tool in bootgen sdtgen lopper dtc cpp; do
    command -v $tool > /dev/null || { echo "package_app.sh: $tool not found (source the Vivado settings)" >&2; exit 1; }
done
LOPS=$(dirname "$(realpath "$(command -v vivado)")")/unwrapped/lnx64.o/lopper/depends/lopper/lops
[ -d "$LOPS" ] || { echo "package_app.sh: lopper assists not found at $LOPS" >&2; exit 1; }

rm -rf "${WORK:?}"
mkdir -p "$WORK" "$OUT"
cd "$WORK"

# 1. bitstream -> .bit.bin
unzip -o -q "$XSA" '*.bit' -d xsa
BIT=$(ls xsa/*.bit)
echo "all: { $(realpath "$BIT") }" > bit.bif
bootgen -arch zynqmp -image bit.bif -process_bitstream bin -w on > bootgen.log
cp "$BIT.bin" "$OUT/$APP.bit.bin"

# 2. the PL overlay lopper derives from the XSA, on the K26 SOM board tree
sdtgen -eval "set_dt_param -xsa $XSA -dir sdt -board_dts zynqmp-smk-k26-reva; generate_sdt" > sdtgen.log 2>&1
mkdir -p lop
lopper -f --enhanced -O lop -i "$LOPS/lop-a53-imux.dts" sdt/system-top.dts linux.dts -- \
    xlnx_overlay_dt cortexa53-zynqmp full > lopper.log 2>&1
[ -f lop/pl.dtsi ] || { echo "package_app.sh: lopper wrote no pl.dtsi (see $WORK/lopper.log)" >&2; exit 1; }

# 3. the overlay: lopper's, with this app's firmware and the driver's AFU node,
# preprocessed as the kernel's device trees are (assembler-with-cpp: a property
# such as #address-cells is not taken for a directive)
mkdir -p afu
AFU_FRAG="afu/$(basename "$AFU_DTSI")"
cpp -nostdinc -undef -P -x assembler-with-cpp "${DEFINES[@]}" "$AFU_DTSI" -o "$AFU_FRAG"
python3 "$SCRIPT_DIR/merge_overlay.py" --pl lop/pl.dtsi --afu-dtsi "$AFU_FRAG" \
    --firmware "$APP.bit.bin" ${AFU_MODULE:+--afu "$AFU_MODULE"} ${AFU_IRQS_SET:+--irqs "$AFU_IRQS"} \
    -o "$OUT/$APP.dtsi"
dtc -@ -I dts -O dtb -o "$OUT/$APP.dtbo" "$OUT/$APP.dtsi" 2> dtc.log

# 4. the app descriptor
cat > "$OUT/shell.json" <<EOF
{
    "shell_type" : "$SHELL_TYPE",
    "num_slots": "1"
}
EOF
echo "package_app.sh: $OUT/{$APP.bit.bin,$APP.dtbo,shell.json}"
