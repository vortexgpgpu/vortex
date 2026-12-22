"""sim_gate baselines: golden rtlsim cycle counts per case.

Baselines live in the SOURCE tree at ci/baselines/sim_gate/<category>.json
(canonical sorted JSON, one file per suite). They are read by ci/test_runner.py's
sim_gate check and (re)written only by `pytest --update-baselines`; CI never
writes them. See docs/designs/continuous_integration.md §3.4.

The harness runs from a build tree, so the source root is resolved from the
build tree's config.mk (VORTEX_HOME) — baselines are source data, not copied
into build/, so an update lands directly on the golden a human then reviews.

Every sim_gate run also writes what it measured, in the same format, to
<build>/gate_results/sim_gate/<category>.json (CANDIDATE_DIR). CI publishes that
directory, and `sim_baseline.py merge <dir>` folds such a directory into the
baselines, so recording a number never needs a second run.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys

# Perf-regression tolerance: cycles must stay within +/-2% of baseline. The
# upper bound is the regression gate; the lower bound is the ratchet — an
# improvement beyond it must update the baseline so the gain is locked in and a
# later silent regression back toward the old number is still caught.
TOLERANCE = 0.02


def _source_root():
    """Source repo root, from the build tree's config.mk VORTEX_HOME."""
    try:
        with open("config.mk") as fh:
            for line in fh:
                m = re.match(r"\s*VORTEX_HOME\s*[?:]?=\s*(\S+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    # Fallback: two levels up from this file (ci/ -> repo root).
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASELINE_DIR = os.path.join(_source_root(), "ci", "baselines", "sim_gate")
# Relative to the build tree the harness runs in.
CANDIDATE_DIR = os.path.join("gate_results", "sim_gate")


def _path(category, directory=None):
    return os.path.join(directory or BASELINE_DIR, category + ".json")


# The configuration fingerprint: what a case's build is configured with, by
# meaning rather than by the text of the generated headers. Cycles are only
# comparable between runs built from the same configuration, so a change marks
# the baseline stale; a change with no effect must not. The fingerprint keeps the
# resolved value of every knob in effect, and leaves out:
#   - a feature that is off (`X_ENABLE = false`), so adding one changes nothing;
#   - the knobs of a feature that is off: those named after it (`X_*`, and
#     `VX_CFG_Y_*` for `VX_CFG_EXT_Y_ENABLE`) and those VX_config.toml lists
#     under [[part_of]];
#   - VX_types' CSR and DCR register numbers: an address map, not a machine
#     parameter, so adding a counter does not move it.
# Values come from gen_config.py's resolver, so comments, layout, the derived
# X_ENABLED mirrors and default expressions that give the same value never move
# it. The cycle check stays the gate: a knob this misses still shows in cycles.
_CONFIG_TOMLS = ("VX_config.toml", "VX_types.toml")
_ADDRESS_MAP_KEY = re.compile(r"^VX_(?:CSR|DCR)_")
_DEFINE_TOKEN = re.compile(r"^-D(\w+)(?:=.*)?$")
_ENABLE = "_ENABLE"


def _build_setting(name):
    """A setting of the build tree's config.mk (XLEN, PROFILE), or ''."""
    try:
        with open("config.mk") as fh:
            for line in fh:
                m = re.match(r"\s*{}\s*[?:]?=\s*(\S*)".format(name), line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return ""


def _gen_config():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen_config  # noqa: E402
    return gen_config


def _owners(key, features, part_of):
    """The features `key` is a knob of, by its name and by [[part_of]]."""
    owners = []
    for f in features:
        stems = [f]
        if f.startswith("VX_CFG_EXT_"):
            stems.append("VX_CFG_" + f[len("VX_CFG_EXT_"):])
        if key != f + _ENABLE and any(key.startswith(st + "_") for st in stems):
            owners.append(f)
    if key in part_of:
        owners.append(part_of[key][:-len(_ENABLE)])
    return owners


def effective_config(values, part_of):
    """The sorted (knob, value) pairs in effect: a feature's switch only while
    the feature is on, and a feature's knobs only while it, and every feature it
    is part of, is on."""
    features = {k[:-len(_ENABLE)] for k, v in values.items()
                if k.endswith(_ENABLE) and isinstance(v, bool)}
    owners = {k: _owners(k, features, part_of) for k in values}
    active = {}

    def is_active(f, seen):
        if f not in active:
            active[f] = values[f + _ENABLE] is True and all(
                is_active(o, seen | {f}) for o in owners[f + _ENABLE] if o not in seen)
        return active[f]

    items = []
    for k, v in values.items():
        if k.endswith(_ENABLE) and k[:-len(_ENABLE)] in features:
            if is_active(k[:-len(_ENABLE)], frozenset()):
                items.append((k, v))
        elif all(is_active(o, frozenset()) for o in owners[k]):
            items.append((k, v))
    return sorted(items)


def config_fingerprint(configs, xlen=None, profile=None, root=None):
    """The configuration a build with these CONFIGS gets, as fingerprint text:
    the knobs in effect, then every -D flag no toml defines (an app's own macro)."""
    gc = _gen_config()
    root = root or _source_root()
    xlen = int(xlen or _build_setting("XLEN") or 32)
    profile = _build_setting("PROFILE") if profile is None else profile
    lines, known, enums = [], set(), []
    for name in _CONFIG_TOMLS:
        # VX_types reads VX_config's knobs as parameters, as configure resolves
        # it: without the CONFIGS, whose effect is in VX_config's values.
        own = name == "VX_config.toml"
        rc = gc.resolve_config(os.path.join(root, name), configs if own else "",
                               xlen=xlen, profile=profile if own else "")
        values = {k: v for k, v in rc.values.items() if not _ADDRESS_MAP_KEY.match(k)}
        lines += ["{}={!r}".format(k, v) for k, v in effective_config(values, rc.part_of)]
        known |= set(rc.values)
        enums += rc.enums
    for tok in sorted(configs.split()):
        m = _DEFINE_TOKEN.match(tok)
        name = m.group(1) if m else None
        # A toml knob's flag is in the values already: X=v, X_DISABLE for
        # X_ENABLE, an enum's X_<value>, and the XLEN the build passes.
        if name and (name in known or name.startswith("VX_CFG_XLEN")
                     or (name.endswith("_DISABLE") and name[:-len("_DISABLE")] + _ENABLE in known)
                     or any(name.startswith(e + "_") for e in enums)):
            continue
        lines.append(tok)
    return "\n".join(lines)


def toolchain_rev(root=None):
    """The toolchain release the build tree compiles with (VERSION's
    TOOLCHAIN_REV): another compiler is another program, so its cycles are
    not the same measurement."""
    try:
        with open(os.path.join(root or _source_root(), "VERSION")) as fh:
            for line in fh:
                m = re.match(r"\s*TOOLCHAIN_REV\s*=\s*(\S+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return ""


def config_hash(case, xlen=None):
    """Fingerprint the run inputs; a change invalidates the stored cycles: the
    workload, the configuration at this XLEN (a case that names its profile,
    env PROFILE, is resolved over it, else over the build tree's), and the
    toolchain."""
    key = "|".join([case.app, case.args, repr(sorted(case.shape.items())),
                    config_fingerprint(resolved_configs(case), xlen=xlen,
                                       profile=case.env.get("PROFILE")),
                    toolchain_rev()])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# Shape knobs blackbox.sh turns into -D macros (same order it appends them), so a
# baseline records the fully-resolved CONFIGS the run actually used and stays
# reproducible without the testcase. Mirrors ci/blackbox.sh's flag handling.
_SHAPE_MACROS = (
    ("clusters", "-DVX_CFG_NUM_CLUSTERS={}"),
    ("cores",    "-DVX_CFG_NUM_CORES={}"),
    ("warps",    "-DVX_CFG_NUM_WARPS={}"),
    ("threads",  "-DVX_CFG_NUM_THREADS={}"),
    ("l2cache",  "-DVX_CFG_L2_ENABLE"),
    ("l3cache",  "-DVX_CFG_L3_ENABLE"),
)


def resolved_configs(case):
    """The CONFIGS blackbox builds: the case's configs plus its shape macros."""
    parts = [case.configs] if case.configs else []
    for knob, macro in _SHAPE_MACROS:
        val = case.shape.get(knob)
        if val:
            parts.append(macro.format(val) if "{}" in macro else macro)
    return " ".join(parts)


def load(category, directory=None):
    try:
        with open(_path(category, directory)) as fh:
            return json.load(fh)
    except OSError:
        return {}


# Every run's measurements accumulate here across the session; conftest writes
# them to CANDIDATE_DIR once, and also to the baselines under --update-baselines.
_measured = collections.defaultdict(dict)


def record(case, xlen, cycles, instrs):
    entry = _measured[case.category].setdefault(case.id, {})
    entry["app"], entry["args"] = case.app, case.args
    entry["driver"] = case.driver
    entry["configs"] = resolved_configs(case)
    # one identity per XLEN: a case that runs at both keeps both
    entry[str(xlen)] = {"cycles": int(cycles), "instrs": int(instrs),
                        "config_hash": config_hash(case, xlen)}


def _merge_into(directory, tables):
    """Merge {category: {case id: entry}} into the per-category files of
    `directory`, keeping the xlens an entry does not carry."""
    for category, entries in tables.items():
        merged = load(category, directory)
        for cid, entry in entries.items():
            merged.setdefault(cid, {}).update(entry)
        os.makedirs(directory, exist_ok=True)
        with open(_path(category, directory), "w") as fh:
            json.dump(merged, fh, indent=2, sort_keys=True)
            fh.write("\n")


def flush(update_baselines=False):
    """Write this session's measurements as candidates, and into the baselines
    when they are being updated."""
    _merge_into(CANDIDATE_DIR, _measured)
    if update_baselines:
        _merge_into(BASELINE_DIR, _measured)
    _measured.clear()


def merge(candidate_dir, case_ids=None):
    """Fold a candidate directory (a run's gate_results/sim_gate) into the
    baselines; with case_ids, only those cases. Returns the ids merged."""
    tables, done = {}, []
    for name in sorted(os.listdir(candidate_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(candidate_dir, name)) as fh:
            entries = json.load(fh)
        keep = {cid: e for cid, e in entries.items()
                if case_ids is None or cid in case_ids}
        if keep:
            tables[name[:-len(".json")]] = keep
            done += sorted(keep)
    _merge_into(BASELINE_DIR, tables)
    return done


def main(argv=None):
    p = argparse.ArgumentParser(description="sim_gate baselines")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="fold a run's measured values (its "
                       "gate_results/sim_gate directory) into ci/baselines/sim_gate")
    m.add_argument("candidates", help="directory of <category>.json files")
    m.add_argument("cases", nargs="*", help="only these case ids (default: all)")
    args = p.parse_args(argv)
    done = merge(args.candidates, set(args.cases) if args.cases else None)
    missing = sorted(set(args.cases) - set(done))
    for cid in done:
        print("merged", cid)
    for cid in missing:
        print("not in the candidates:", cid, file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
