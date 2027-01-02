"""The RTLIL text that keep_plan.py, rtlil_dedup.py and sta_split.py read.

Yosys (0.72 and later) writes names as interned ids unless
`write_rtlil -readable` is used: `module $pub@1269`, with the names in a
`metadata` / `twines` table at the top of the file. A pass that read those
ids would find no module or wire by its name.
"""

import sys


def require_readable(path):
    """Exit unless the RTLIL at `path` writes its names in the text."""
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("metadata"):
                sys.exit("%s: RTLIL with interned names (a `metadata` table); "
                         "write it with `write_rtlil -readable`" % path)
            if ln.startswith(("module ", "attribute ")):
                return
