# Writes to stdout the file sections of a unified diff (stdin) whose target
# path, less its first component, starts with the prefix given as argument.
# Hunks are consumed by their line counts, so hunk content that looks like a
# file header is never taken for one.
import re
import sys

HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")

prefix = sys.argv[1]
lines = sys.stdin.readlines()
out = []
i = 0
keep = False
while i < len(lines):
    line = lines[i]
    if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
        target = lines[i + 1][4:].split("\t")[0].strip()
        path = target.split("/", 1)[1] if "/" in target else target
        keep = path.startswith(prefix)
        if keep:
            out += lines[i:i + 2]
        i += 2
        continue
    m = HUNK.match(line)
    if m:
        old = int(m.group(1)) if m.group(1) is not None else 1
        new = int(m.group(2)) if m.group(2) is not None else 1
        body = [line]
        i += 1
        while (old > 0 or new > 0) and i < len(lines):
            b = lines[i]
            if b.startswith("\\"):
                body.append(b)
            elif b.startswith("-"):
                old -= 1
                body.append(b)
            elif b.startswith("+"):
                new -= 1
                body.append(b)
            else:
                old -= 1
                new -= 1
                body.append(b)
            i += 1
        while i < len(lines) and lines[i].startswith("\\"):
            body.append(lines[i])
            i += 1
        if keep:
            out += body
        continue
    i += 1
sys.stdout.write("".join(out))
