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

"""Mechanical Verilog style checks (docs/guidelines/verilog/style.md).

By default only the lines a change adds are checked (--base <rev>, default
origin/master), so existing code is reported only where it is touched.
--all checks every line. The exit status is 0 unless --strict is given and a
rule is broken.
"""

import argparse
import os
import re
import subprocess
import sys

PATHS = ["hw/rtl/*.sv", "hw/rtl/*.vh", "hw/rtl/**/*.sv", "hw/rtl/**/*.vh", "hw/syn/libs/no_mem/*.v"]

# Where V-STY-5 sanctions a lint pragma: the macro headers whose macros implement
# the per-signal waivers, and the latch in the ICG cell model.
LINT_PRAGMA_ALLOWED = {"hw/rtl/VX_platform.vh", "hw/rtl/VX_define.vh", "hw/syn/libs/no_mem/VX_clockgate_asic.v"}

CHECKS = [
    ("V-STY-1", "tab character",
     re.compile(r"\t")),
    ("V-STY-1", "generate loop without a g_* label",
     re.compile(r"\bfor\s*\(\s*genvar\b.*\bbegin\b(?!\s*:\s*g_)")),
    ("V-STY-2", "branch or loop body without begin/end",
     re.compile(r"^\s*(?:end\s+)?(?:else\s+if|if|for|while|repeat)\s*\(.*\)\s*(?!begin\b)[A-Za-z_`$][^;]*;\s*(?://.*)?$"
                r"|^\s*(?:end\s+)?else\s+(?!begin\b|if\b)[A-Za-z_`$][^;]*;\s*(?://.*)?$")),
    ("V-STY-3", "several named connections on one line",
     re.compile(r"\.\w+\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*,\s*\.\w+\s*\(")),
    ("V-STY-5", "blanket verilator lint pragma",
     re.compile(r"(?://|/\*)\s*verilator\s+lint_(?:off|on)\b")),
]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, encoding="utf-8", errors="replace",
                          check=True).stdout


def added_lines(base):
    """{path: [(lineno, text)]} for the lines the working tree adds over base."""
    out, path, lineno = {}, None, 0
    for line in git("diff", "-U0", "--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/",
                    base, "--", *PATHS).splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            lineno = int(re.search(r"\+(\d+)", line).group(1))
        elif path and line.startswith("+"):
            out.setdefault(path, []).append((lineno, line[1:]))
            lineno += 1
    return out


def all_lines():
    out = {}
    for path in git("ls-files", "--", *PATHS).split():
        with open(path, errors="replace") as f:
            out[path] = list(enumerate(f.read().splitlines(), 1))
    return out


def strip_comment(text):
    return text.split("//", 1)[0] if "verilator" not in text else text


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="origin/master", help="revision to diff against")
    ap.add_argument("--all", action="store_true", help="check every line, not only added ones")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a rule is broken")
    args = ap.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel").strip())

    lines = all_lines() if args.all else added_lines(args.base)
    findings = []
    for path, entries in sorted(lines.items()):
        for lineno, text in entries:
            code = strip_comment(text)
            for rule, what, rx in CHECKS:
                if rule == "V-STY-5":
                    if path in LINT_PRAGMA_ALLOWED or not rx.search(text):
                        continue
                elif not rx.search(code if rule != "V-STY-1" else text):
                    continue
                findings.append("{}:{}: {} {}".format(path, lineno, rule, what))
    for f in findings:
        print(f)
    print("check_rtl_style: {} finding(s) in {} file(s) checked".format(len(findings), len(lines)))
    return 1 if (findings and args.strict) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a check that could not run is not a pass (X-EV-6)
        print("{}: NOT RUN ({}: {})".format(sys.argv[0].rsplit("/", 1)[-1].rsplit(".", 1)[0], type(e).__name__, e))
        sys.exit(2)
