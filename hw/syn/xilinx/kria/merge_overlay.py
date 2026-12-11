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
fragment's registers and interrupt lines are the ones the block design assigned.
The AFU is the Vortex AFU unless --afu names another module (a Foldsim kernel),
with --irqs its interrupt outputs (none: the fragment has no interrupts either).
"""

import argparse
import os
import re
import sys

# The AFU's interrupt outputs in the order the driver indexes them, which is
# the order the fragment lists them in (lopper lists them by pin name).
# The Vortex AFU's interrupt outputs, in pl_ps_irq0 order.
VORTEX_IRQS = "interrupt,disp_interrupt"


def afu_node(module: str):
    """lopper's node of the AFU: named after its module."""
    return re.compile(r"(?:[\w-]+\s*:\s*)?" + re.escape(module) + r"@[0-9a-fA-F]+\s*\{")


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
    """The cells of a property, across all its <...> groups; phandles dropped."""
    m = re.search(rf"(?<![\w-]){prop}\s*=\s*((?:<[^>]*>\s*,?\s*)+);", body)
    if not m:
        return None
    return [int(v, 0) for grp in re.findall(r"<([^>]*)>", m.group(1))
            for v in grp.split() if not v.startswith("&")]


def irq_lines(spec):
    """(type, number) of each 3-cell GIC specifier; the trigger cell is the driver's."""
    if spec is None or len(spec) % 3:
        return None
    return [tuple(spec[i:i + 2]) for i in range(0, len(spec), 3)]


def take_afu_node(pl: str, module: str):
    """Remove lopper's AFU node; return (overlay without it, node body)."""
    m = afu_node(module).search(pl)
    if not m:
        raise ValueError(f"lopper's overlay has no {module} node")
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
    ap.add_argument("--afu", default="vortex_afu", help="the AFU's module")
    ap.add_argument("--irqs", default=VORTEX_IRQS,
                    help="the AFU's interrupt outputs, comma-separated, in pl_ps_irq0 order")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    afu_irqs = [n for n in a.irqs.split(",") if n]

    with open(a.pl) as f:
        pl = f.read()
    pl = re.sub(r'firmware-name\s*=\s*"[^"]*"', f'firmware-name = "{a.firmware}"', pl)
    pl, lop_body = take_afu_node(pl, a.afu)
    reg, irq = cells("reg", lop_body), cells("interrupts", lop_body)
    names = re.search(r"interrupt-names\s*=\s*([^;]*);", lop_body)
    if names and irq is not None:
        by_name = dict(zip(re.findall(r'"([^"]*)"', names.group(1)),
                           [irq[i:i + 3] for i in range(0, len(irq), 3)]))
        if set(by_name) != set(afu_irqs):
            print(f"merge_overlay: the AFU's interrupts are {sorted(by_name)}, expected {afu_irqs}",
                  file=sys.stderr)
            return 1
        irq = [c for n in afu_irqs for c in by_name[n]]
    elif afu_irqs:
        print(f"merge_overlay: lopper's AFU node has no interrupts, expected {afu_irqs}", file=sys.stderr)
        return 1

    with open(a.afu_dtsi) as f:
        frag = f.read()
    checks = (("reg", reg, cells("reg", frag)),
              ("interrupts", irq_lines(irq), irq_lines(cells("interrupts", frag))))
    for prop, want, got in checks:
        if prop == "interrupts" and not afu_irqs and want is None and got is None:
            continue
        if got is None or got != want:
            print(f"merge_overlay: {a.afu_dtsi}: {prop} = {got}, the block design assigns {want}",
                  file=sys.stderr)
            return 1
    afu = f"/* {os.path.basename(a.afu_dtsi)} */\n" + frag.split("/plugin/;", 1)[-1].strip() + "\n"

    with open(a.output, "w") as f:
        f.write(pl.rstrip() + "\n" + afu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
