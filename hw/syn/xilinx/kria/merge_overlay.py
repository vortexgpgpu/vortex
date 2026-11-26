#!/usr/bin/env python3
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

"""Compose the Kria app's device-tree overlay.

lopper's xlnx_overlay_dt derives the PL overlay from the XSA: the fpga-full
firmware, the PL clocks, the AFI port widths and a generic node for the AFU.
The AFU node Linux binds the Vortex driver to is the driver's own fragment
(--afu-dtsi): this replaces lopper's node with it, after checking that the
fragment's registers and interrupt are the ones the block design assigned.
"""

import argparse
import os
import re
import sys

AFU_NODE = re.compile(r"(?:[\w-]+\s*:\s*)?vortex_afu@[0-9a-fA-F]+\s*\{")


def matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced braces")


def cells(prop: str, body: str):
    m = re.search(rf"(?<![\w-]){prop}\s*=\s*<([^>]*)>\s*;", body)
    if not m:
        return None
    return [int(v, 0) for v in m.group(1).split() if not v.startswith("&")]


def take_afu_node(pl: str):
    """Remove lopper's AFU node; return (overlay without it, node body)."""
    m = AFU_NODE.search(pl)
    if not m:
        raise ValueError("lopper's overlay has no vortex_afu node")
    close = matching_brace(pl, m.end() - 1)
    end = close + 1
    if pl[end:end + 1] == ";":
        end += 1
    body = pl[m.end():close]
    rest = pl[:m.start()] + pl[end:]
    # drop a fragment the node leaves empty
    rest = re.sub(r"&amba\s*\{\s*\}\s*;\s*", "", rest)
    return rest, body


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pl", required=True, help="lopper's pl.dtsi")
    ap.add_argument("--afu-dtsi", required=True, help="the driver's AFU fragment")
    ap.add_argument("--firmware", required=True, help="the .bit.bin the overlay loads")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()

    with open(a.pl) as f:
        pl = f.read()
    pl = re.sub(r'firmware-name\s*=\s*"[^"]*"', f'firmware-name = "{a.firmware}"', pl)
    pl, lop_body = take_afu_node(pl)
    reg, irq = cells("reg", lop_body), cells("interrupts", lop_body)

    if os.path.exists(a.afu_dtsi):
        with open(a.afu_dtsi) as f:
            frag = f.read()
        # the interrupt's trigger cell is the driver's to choose
        for prop, want, n in (("reg", reg, None), ("interrupts", irq, 2)):
            got = cells(prop, frag)
            if got is None or got[:n] != want[:n]:
                print(f"merge_overlay: {a.afu_dtsi}: {prop} = {got}, the block design assigns {want}",
                      file=sys.stderr)
                return 1
        afu = f"/* {os.path.basename(a.afu_dtsi)} */\n" + frag.split("/plugin/;", 1)[-1].strip() + "\n"
    else:
        # MERGE: the driver's fragment (sw/driver/kria/vortex-kria-overlay.dtsi)
        # supplies the node, with its iommus; until it lands, the node is
        # generated from the block design without IOMMU stream IDs.
        print(f"merge_overlay: WARNING: {a.afu_dtsi} not found; generating the AFU node without iommus",
              file=sys.stderr)
        clocks = re.search(r"clocks\s*=\s*<[^>]*>\s*;", lop_body)
        afu = ("&amba {\n"
               "\tvortex_afu: vortex_afu@%x {\n"
               "\t\tcompatible = \"vortex,kria-afu\";\n"
               "\t\treg = <%s>;\n"
               "\t\tinterrupt-parent = <&gic>;\n"
               "\t\tinterrupts = <%s>;\n"
               "%s"
               "\t\t/* MERGE: iommus from sw/driver/kria/vortex-kria-overlay.dtsi */\n"
               "\t};\n"
               "};\n") % ((reg[0] << 32) | reg[1],
                          " ".join(f"0x{v:x}" for v in reg),
                          " ".join(f"0x{v:x}" for v in irq),
                          f"\t\t{clocks.group(0)}\n" if clocks else "")

    with open(a.output, "w") as f:
        f.write(pl.rstrip() + "\n" + afu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
