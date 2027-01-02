#!/usr/bin/env python3
# Copyright © 2019-2026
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

"""Mark modules of a generated source tree as Vivado black boxes.

  black_box_modules.py <source dir> <module> [<module> ...]

Each named module's declaration in the .sv/.v files under the directory gets
the `(* black_box = "yes" *)` attribute: Vivado synthesis then keeps every
instance as a cell with the instance's own ports and builds nothing inside it.
The module stays in the sources, so each instance's ports still elaborate from
its parameters. A module that no file declares is an error: a renamed unit
would otherwise be synthesized whole without a word.
"""

import os
import re
import sys

ATTRIBUTE = '(* black_box = "yes" *) '


def mark(text, module):
    """text with `module`'s declaration marked, and whether it had one."""
    pattern = re.compile(r"^(\s*)((?:\(\*[^*]*\*\)\s*)*)(module\s+%s\b)" % re.escape(module),
                         re.MULTILINE)
    found = False

    def repl(m):
        nonlocal found
        found = True
        if "black_box" in m.group(2):
            return m.group(0)
        return m.group(1) + m.group(2) + ATTRIBUTE + m.group(3)

    return pattern.sub(repl, text), found


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__.strip().splitlines()[2].strip())
    src_dir, modules = argv[0], argv[1:]
    files = sorted(os.path.join(d, f) for d, _, names in os.walk(src_dir)
                   for f in names if f.endswith((".sv", ".v")))
    missing = set(modules)
    for path in files:
        with open(path) as fh:
            text = fh.read()
        changed = False
        for module in modules:
            text, found = mark(text, module)
            if found:
                missing.discard(module)
                changed = True
        if changed:
            with open(path, "w") as fh:
                fh.write(text)
    if missing:
        sys.exit("black_box_modules.py: no declaration of %s under %s"
                 % (", ".join(sorted(missing)), src_dir))
    print("black boxes: %s" % " ".join(modules))


if __name__ == "__main__":
    main(sys.argv[1:])
