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

"""History and process references in comments (docs/guidelines/shared/comments_naming.md, X-CMT-1).

By default only the comments a change adds are checked (--base <rev>, default
origin/master). A line the same diff removes elsewhere is a move and is not
checked. --all checks every line. The exit status is 0 unless --strict is given
and a comment is flagged. The patterns are the mechanical part of X-CMT-1;
cross-layer names and narrated history in other words remain a review matter.
"""

import argparse
import os
import re
import subprocess
import sys

SLASH = ("sv", "vh", "v", "cpp", "cc", "c", "h", "hpp", "cl")
HASH = ("py", "sh", "mk", "yaml", "yml")
PATHS = ["hw", "sim", "sw", "tests", "kernel", "runtime", "ci", "Makefile", "*.mk"]
EXCLUDE = ("third_party/",)
VENDORED = ("nlohmann_json.hpp", "stb_image.h")

CHECKS = [
    ("a PR, issue or bug number",
     re.compile(r"\b(?:PR|pull request|issue|bug|ticket)\s*#?\s*\d+|(?<![\w&])#\d{3,}\b"
                r"|\b[\w.-]+/[\w.-]+#\d+\b", re.I)),
    ("the fix it was",
     re.compile(r"\b(?:before|after|since|with) (?:the|this) fix\b|\bfix(?:es|ed)? for (?:PR|issue|bug)\b", re.I)),
    ("change history",
     re.compile(r"\bwas (?:broken|buggy)\b|\b(?:removed|old) code\b", re.I)),
    ("a proposal or design document",
     re.compile(r"\bproposals?\b|\bdesign doc(?:ument)?s?\b", re.I)),
]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, encoding="utf-8", errors="replace",
                          check=True).stdout


def kind(path):
    if path.startswith(EXCLUDE) or path.endswith(VENDORED):
        return None
    ext = path.rsplit(".", 1)[-1] if "." in path.rsplit("/", 1)[-1] else ""
    if ext in SLASH:
        return "//"
    if ext in HASH or path.rsplit("/", 1)[-1] == "Makefile":
        return "#"
    return None


def comment(text, style):
    if style == "//":
        for mark in ("//", "/*"):
            if mark in text:
                return text.split(mark, 1)[1]
        stripped = text.lstrip()
        return stripped[1:] if stripped.startswith("*") else ""
    if text.startswith("#!"):
        return ""
    m = re.search(r"(?:^|\s)#\s?(.*)$", text)
    return m.group(1) if m else ""


def added_lines(base):
    """{path: [(lineno, text)]} for the lines the working tree adds over base, moves excluded."""
    added, removed, path, lineno, nold, nnew = {}, set(), None, 0, 0, 0
    diff = git("diff", "-U0", "--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/",
               base, "--", *PATHS)
    for line in diff.splitlines():
        if nold == 0 and nnew == 0:
            if line.startswith("+++ "):
                path = line[6:] if line.startswith("+++ b/") else None
            elif line.startswith("@@"):
                m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
                nold = int(m.group(1) or 1)
                lineno, nnew = int(m.group(2)), int(m.group(3) or 1)
        elif line.startswith("-"):
            removed.add(line[1:].strip())
            nold -= 1
        elif line.startswith("+"):
            if path:
                added.setdefault(path, []).append((lineno, line[1:]))
            lineno += 1
            nnew -= 1
    return {p: [(n, t) for n, t in e if t.strip() not in removed] for p, e in added.items()}


def all_lines():
    out = {}
    for path in git("ls-files", "--", *PATHS).split():
        if kind(path):
            with open(path, errors="replace") as f:
                out[path] = list(enumerate(f.read().splitlines(), 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="origin/master", help="revision to diff against")
    ap.add_argument("--all", action="store_true", help="check every line, not only added ones")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a comment is flagged")
    args = ap.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel").strip())

    lines = all_lines() if args.all else added_lines(args.base)
    findings, checked = [], 0
    for path, entries in sorted(lines.items()):
        style = kind(path)
        if not style:
            continue
        checked += 1
        for lineno, text in entries:
            note = comment(text, style)
            for what, rx in CHECKS:
                if note and rx.search(note):
                    findings.append("{}:{}: X-CMT-1 {}: {}".format(path, lineno, what, text.strip()))
                    break
    for f in findings:
        print(f)
    print("check_comment_history: {} finding(s) in {} file(s) checked".format(len(findings), checked))
    return 1 if (findings and args.strict) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a check that could not run is not a pass (X-EV-6)
        print("{}: NOT RUN ({}: {})".format(sys.argv[0].rsplit("/", 1)[-1].rsplit(".", 1)[0], type(e).__name__, e))
        sys.exit(2)
