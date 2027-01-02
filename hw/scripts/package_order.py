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

"""Print package files in import order, one per line.

  package_order.py <file> [...]

A file comes after every file that declares a package it references
(`import P::*;`, `P::name`); files with no order between them come by package
name, then path, so the order does not depend on the order given. A reference
in a comment or a string does not count. A cycle fails with its packages named.
"""

import heapq
import os
import re
import sys

_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)
_PACKAGE = re.compile(r"^\s*package\s+(?:(?:static|automatic)\s+)?([A-Za-z_]\w*)", re.M)
_REFERENCE = re.compile(r"\b([A-Za-z_]\w*)\s*::")


def main(files):
    text = {}
    declares = {}
    for f in files:
        with open(f, errors="replace") as fh:
            text[f] = _COMMENT_OR_STRING.sub(" ", fh.read())
        # A declaration only in a comment keeps the file, under its own name.
        declares[f] = _PACKAGE.findall(text[f]) or [os.path.splitext(os.path.basename(f))[0]]
    by_name = {}
    for f, names in declares.items():
        for n in names:
            by_name.setdefault(n, []).append(f)

    needs = {f: set() for f in files}
    for f in files:
        for n in set(_REFERENCE.findall(text[f])):
            for g in by_name.get(n, []):
                if g != f:
                    needs[f].add(g)
    users = {f: [] for f in files}
    for f, deps in needs.items():
        for g in deps:
            users[g].append(f)

    def key(f):
        return (declares[f][0], f)

    left = {f: len(deps) for f, deps in needs.items()}
    ready = [key(f) for f in files if left[f] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        _, f = heapq.heappop(ready)
        order.append(f)
        for u in users[f]:
            left[u] -= 1
            if left[u] == 0:
                heapq.heappush(ready, key(u))
    if len(order) != len(files):
        # Every file left waits on another file left: walk that until a file
        # repeats, and the walk from its first visit is a cycle.
        path, f = [], min((f for f in files if left[f] > 0), key=key)
        while f not in path:
            path.append(f)
            f = min((g for g in needs[f] if left[g] > 0), key=key)
        cycle = [declares[g][0] for g in path[path.index(f):]] + [declares[f][0]]
        sys.exit("package_order.py: packages import each other in a cycle: %s" % " -> ".join(cycle))
    for f in order:
        print(f)


if __name__ == "__main__":
    main(list(dict.fromkeys(sys.argv[1:])))
