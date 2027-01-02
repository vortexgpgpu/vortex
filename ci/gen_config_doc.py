#!/usr/bin/env python3
"""Write docs/configuration_reference.md from VX_config.toml.

The reference lists every VX_CFG_* and VX_DBG_* key a user can set, with its
section, default and the comment above it in the TOML. A key whose comment
starts with "Derived:" is computed from other knobs and must not be overridden,
so it is left out, as are the [[param]] names a consumer defines. VX_config.toml stays the single source of
truth (X-CFG-1); this page is generated from it and checked by
ci/check_config_doc.sh, so a new or changed knob regenerates the page in the
same commit:

  python3 ci/gen_config_doc.py            # rewrite docs/configuration_reference.md
  python3 ci/gen_config_doc.py --check    # exit 1 if the page is stale

Every knob needs a description: a comment line directly above its key (or a
trailing comment on the same line). Both modes fail when one has none.

It reads the TOML line by line rather than through gen_config.py's parser,
because that parser drops the comments this page is made of.
"""

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOML = os.path.join(ROOT, "VX_config.toml")
DOC = os.path.join(ROOT, "docs", "configuration_reference.md")

KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
MACRO = re.compile(r"^VX_(CFG|DBG)_")
DERIVED = "Derived:"
# Tables that declare names or dependencies rather than set knobs.
DECL_TABLES = ("enum", "param", "builtin", "extern", "require", "check", "part_of")


def split_value(rest):
    """Return (value, inline comment) of a key's right-hand side."""
    in_str = False
    for i, ch in enumerate(rest):
        if ch == '"':
            in_str = not in_str
        elif ch == "#" and not in_str:
            return rest[:i].strip(), rest[i + 1:].strip()
    return rest.strip(), ""


def parse(path):
    """Sections in file order: name, intro notes, keys; plus enums and params."""
    sections, enums, params = [], {}, set()
    cur, decl = None, None
    pending = []          # comment lines not yet attached
    for raw in open(path, encoding="utf-8").read().splitlines():
        line = raw.strip()
        if line.startswith("#"):
            pending.append(line.lstrip("#").strip())
            continue
        if not line:
            # A comment block followed by a blank line describes the section.
            if pending and cur is not None and not decl:
                cur["notes"].append(" ".join(p for p in pending if p))
            pending = []
            continue
        m = re.match(r"^\[\[(\w+)\]\]$", line)
        if m:
            decl, pending = m.group(1), []
            continue
        m = re.match(r"^\[(\w+)\]$", line)
        if m:
            decl = None
            cur = {"name": m.group(1), "notes": [], "keys": []}
            sections.append(cur)
            pending = []
            continue
        m = KEY.match(line)
        if not m:
            raise SystemExit("gen_config_doc: cannot read line: " + raw)
        name, (value, inline) = m.group(1), split_value(m.group(2))
        if decl in DECL_TABLES:
            if decl == "enum":
                enums[name] = value
            elif decl == "param":
                params.add(name)
        elif cur is not None:
            comment = " ".join(p for p in pending + [inline] if p)
            cur["keys"].append({"name": name, "value": value, "comment": comment})
        pending = []
    return sections, enums, params


def settable(key):
    return bool(MACRO.match(key["name"])) and not key["comment"].startswith(DERIVED)


def cell(text):
    return text.replace("|", "\\|").replace("\n", " ")


def default_of(value):
    if value.startswith('"expr:') and value.endswith('"'):
        return "`" + cell(value[len('"expr:'):-1].strip()) + "`"
    return "`" + cell(value) + "`"


def render(sections, enums, params):
    out = []
    w = out.append
    w("<!-- Generated from VX_config.toml by ci/gen_config_doc.py. Do not edit by hand: -->")
    w("<!-- change VX_config.toml, then run `python3 ci/gen_config_doc.py`. -->")
    w("")
    w("# Configuration reference")
    w("")
    w("Every hardware build knob (`VX_CFG_*`) and debug knob (`VX_DBG_*`) a user can set in")
    w("[`VX_config.toml`](../VX_config.toml), with its default and description. The TOML")
    w("is the single source of truth ([X-CFG-1](guidelines/shared/configuration.md));")
    w("this page is generated from it, and CI fails when the two differ. How the")
    w("generator resolves defaults and overrides is described in")
    w("[Build configuration system](designs/build_configuration_system.md).")
    w("")
    w("**Adding or changing a knob:** edit `VX_config.toml`, with a comment line directly")
    w("above the key describing it, then regenerate this page with")
    w("`python3 ci/gen_config_doc.py` and commit both together.")
    w("")
    w("Conventions:")
    w("- A default written as an expression (`$NAME` refers to another key) is computed")
    w("  when the configuration is generated; override any knob with `-D<NAME>=<value>`")
    w("  through `CONFIGS`.")
    w("- Every `VX_CFG_X_ENABLE` boolean also generates the 0/1 integer `VX_CFG_X_ENABLED`;")
    w("  a default-true knob is turned off with `-DVX_CFG_X_DISABLE`. The RTL tests a boolean")
    w("  with `` `ifdef ``, so a raw `-DX=0` reads as on: the flows that merge `CONFIGS`")
    w("  (`--merge-configs`) rewrite it to `X_DISABLE`, or drop it for a knob that is off by")
    w("  default, and refuse it for a knob that is on (by default or in the profile) and has no")
    w("  `_DISABLE` form; the flows that take `CONFIGS` raw (`sim/rtlsim`, a direct SimX build)")
    w("  refuse it and name the form to use; most `hw/unittest` benches do not run the")
    w("  generator and still read it as on ([build_configuration_system.md](designs/build_configuration_system.md) §4.1).")
    w("- An enum knob also generates one companion per value (`VX_CFG_FPU_TYPE_DSP`).")
    w("- A knob named after a feature (`VX_CFG_X_*` for `VX_CFG_X_ENABLE`, and `VX_CFG_Y_*` for")
    w("  `VX_CFG_EXT_Y_ENABLE`) has no effect while the feature is off; one whose name does not")
    w("  say so is listed in `VX_config.toml` as `[[part_of]] KNOB = \"FEATURE_ENABLE\"`. The perf")
    w("  baselines' fingerprint leaves such knobs out")
    w("  ([continuous_integration.md](designs/continuous_integration.md) §3.4).")
    w("- Lowercase keys are private helpers and are not listed.")
    w("- A key whose TOML comment starts with `Derived:` is computed from other knobs and")
    w("  must not be overridden; it is not listed. Change the knobs it is derived from.")
    w("")
    for s in sections:
        if s["name"] == "toolchain":
            continue
        keys = [k for k in s["keys"] if settable(k)]
        if not keys:
            continue
        w("## `[{}]`".format(s["name"]))
        w("")
        for note in s["notes"]:
            w(note)
            w("")
        w("| knob | default | description |")
        w("|---|---|---|")
        for k in keys:
            desc = k["comment"]
            if k["name"] in enums:
                desc = (desc + " " if desc else "") + "Values: `{}`.".format(
                    cell(enums[k["name"]].strip("[]")))
            w("| `{}` | {} | {} |".format(k["name"], default_of(k["value"]), cell(desc)))
        w("")
    assigned = {k["name"] for s in sections for k in s["keys"]}
    declared = [(n, "enum, values `{}`; set by `configure --xlen`".format(cell(v.strip("[]")))
                 if n == "VX_CFG_XLEN" else "enum, values `{}`".format(cell(v.strip("[]"))))
                for n, v in enums.items() if n not in assigned]
    if declared:
        w("## Declared without a default")
        w("")
        w("| knob | kind |")
        w("|---|---|")
        for n, kind in declared:
            w("| `{}` | {} |".format(n, kind))
        w("")
    return "\n".join(out)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the committed page differs from the TOML")
    ap.add_argument("--config", default=TOML)
    ap.add_argument("--output", default=DOC)
    args = ap.parse_args(argv)
    sections, enums, params = parse(args.config)
    bare = [k["name"] for s in sections if s["name"] != "toolchain"
            for k in s["keys"] if MACRO.match(k["name"]) and not k["comment"]]
    if bare:
        print("gen_config_doc: {} knob(s) in {} have no description; add a "
              "comment line directly above each:\n  {}".format(
                  len(bare), os.path.relpath(args.config, ROOT), "\n  ".join(bare)),
              file=sys.stderr)
        return 1
    text = render(sections, enums, params)
    if args.check:
        try:
            current = open(args.output, encoding="utf-8").read()
        except OSError:
            current = ""
        if current != text:
            print("gen_config_doc: {} is stale; run `python3 ci/gen_config_doc.py` "
                  "and commit it with VX_config.toml".format(
                      os.path.relpath(args.output, ROOT)), file=sys.stderr)
            return 1
        print("gen_config_doc: OK")
        return 0
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
