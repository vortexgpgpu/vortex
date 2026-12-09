"""Perf-regression baselines: golden rtlsim cycle counts per benchmark.

Baselines live in the SOURCE tree at ci/baselines/perf/<category>.json (canonical
sorted JSON, one file per category). They are read by ci/test_runner.py's
perf_gate check and (re)written only by `pytest --update-baselines`; CI
never writes them. See docs/designs/continuous_integration.md §3.4.

The harness runs from a build tree, so the source root is resolved from the
build tree's config.mk (VORTEX_HOME) — baselines are source data, not copied
into build/, so an update lands directly on the golden a human then reviews.

Every perf_gate run also writes what it measured, in the same format, to
<build>/gate_results/perf/<category>.json (CANDIDATE_DIR). CI publishes that
directory, and `perf_baseline.py merge <dir>` folds such a directory into the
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


BASELINE_DIR = os.path.join(_source_root(), "ci", "baselines", "perf")
# Relative to the build tree the harness runs in.
CANDIDATE_DIR = os.path.join("gate_results", "perf")


def _path(category, directory=None):
    return os.path.join(directory or BASELINE_DIR, category + ".json")


# The generated headers the drivers and the RTL compile against. They are a
# deterministic function of the source tomls, so hashing them tracks the
# resolved configuration and ignores comment-only edits to the toml.
#
# VX_config is taken whole: every key in it is a microarchitecture knob. From
# VX_types only the CSR and DCR register numbers are dropped — those are an
# address map, not a machine parameter, and adding a counter must not invalidate
# every stored cycle count. Everything else in VX_types is kept, so the memory
# map and the paging constants (which do move cycles) are covered, and any key
# added under a new prefix is included by default rather than silently ignored.
_WHOLE_CONFIG_FILES = (
    os.path.join("hw", "VX_config.vh"),
    os.path.join("sw", "VX_config.h"),
)
_FILTERED_CONFIG_FILES = (
    os.path.join("hw", "VX_types.vh"),
    os.path.join("sw", "VX_types.h"),
)
_ADDRESS_MAP_DEFINE = re.compile(
    rb"^\s*(?:`define|#define)\s+VX_(?:CSR|DCR)_", re.M)
# gen_config.py writes a comment per toml section, so adding a section with
# nothing but filtered keys must not move the fingerprint either.
_NOT_CONFIG = re.compile(rb"^\s*(?://.*)?$")

_resolved_cache = []


def _read_config(rel):
    try:
        with open(rel, "rb") as fh:
            return fh.read()
    except OSError:
        raise RuntimeError(
            "{}: resolved config header missing — perf baselines cannot be "
            "fingerprinted. Run the harness from a configured build tree "
            "(re-run configure from build/).".format(rel))


def resolved_config_hash():
    """Fingerprint the build tree's resolved configuration.

    Cycles are only comparable between runs built from the same configuration,
    so a toml edit has to invalidate the stored baselines instead of surfacing
    as a cycle regression.
    """
    if _resolved_cache:
        return _resolved_cache[0]
    h = hashlib.sha256()
    for rel in _WHOLE_CONFIG_FILES + _FILTERED_CONFIG_FILES:
        filtered = rel in _FILTERED_CONFIG_FILES
        kept = [ln for ln in _read_config(rel).splitlines()
                if not _NOT_CONFIG.match(ln)
                and not (filtered and _ADDRESS_MAP_DEFINE.match(ln))]
        h.update(b"\n".join(kept))
    _resolved_cache.append(h.hexdigest())
    return _resolved_cache[0]


def config_hash(case):
    """Fingerprint the run inputs; a change invalidates the stored cycles."""
    key = "|".join([case.app, case.args, case.configs,
                    repr(sorted(case.shape.items())), resolved_config_hash()])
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
    entry["config_hash"] = config_hash(case)
    entry[str(xlen)] = {"cycles": int(cycles), "instrs": int(instrs)}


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
    """Fold a candidate directory (a run's gate_results/perf) into the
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
    p = argparse.ArgumentParser(description="perf_gate baselines")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="fold a run's measured values (its "
                       "gate_results/perf directory) into ci/baselines/perf")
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
