#!/usr/bin/env python3
"""Vortex test cases — the model and the CLI.

Loads ci/testcases/ into concrete test cases, and exposes the planner CLI
(`lint` / `matrix` / `select`) the CI workflow uses. Pure logic with no pytest
dependency (only PyYAML), so the lightweight ci.yml plan job and the pytest
harness (ci/test_runner.py) both build on it. See docs/designs/continuous_integration.md.

A *case* (class Spec) is one declarative test. A category is one file,
ci/testcases/<category>.yaml, or a directory of files,
ci/testcases/<category>/*.yaml, each with its own defaults; a directory runs as
one cell. An entry with `drivers: [...]` expands to one case per driver. `xlen` is
an outer dimension — cases are filtered against the ambient build tree's XLEN,
never expanded here (build32/ and build64/ are separate trees).

  testcase.py lint
      validate every case; exit non-zero on any error
  testcase.py matrix [--drivers=simx,rtlsim] [--tier=smoke,full] [--xlen=32] [--changed-from=REF]
      JSON (category x driver x xlen) cells for the GitHub matrix
  testcase.py select --changed-from=REF
      categories whose touches[] intersect the diff (path-scaling)
  testcase.py expr --cell=CATEGORY --driver=DRIVER
      the pytest -m expression a matrix cell runs
"""

import argparse
import copy
import glob
import json
import math
import os
import subprocess
import sys

import yaml

TESTCASES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testcases")

# Execution driver name (matches blackbox.sh --driver= and `make run-<d>`) ->
# user-facing marker / slice name (what --drivers="...,xrtsim,opaesim" selects).
_DRIVER_TO_MARKER = {"xrt": "xrtsim", "opae": "opaesim"}
# Execution driver name -> its sim source directory under sim/.
_DRIVER_TO_SIMDIR = {"simx": "simx", "rtlsim": "rtlsim", "xrt": "xrtsim", "opae": "opaesim"}
VALID_DRIVERS = set(_DRIVER_TO_SIMDIR)
DRIVER_MARKERS = sorted({_DRIVER_TO_MARKER.get(d, d) for d in VALID_DRIVERS})
VALID_VIA = {"blackbox", "make-run", "script"}
VALID_CHECK = {"model_parity", "perf_gate"}

# Tiers that must be asked for BY NAME. An empty --tier means "everything" (the
# nightly), and everything is what ci.yml's matrix can run as a CELL -- these
# cannot be. `fpga` needs a licensed Vivado and hours of a whole machine;
# `asic` needs 1-2 hours PER DUT, which is a fan-out of standalone jobs, not one
# cell; `timing_gpu` (Beacon on the whole GPU) needs ~95 GB per build. Each has
# its own workflow (.github/workflows/{fpga,asic,logic}_gate.yml). Opting in is
# explicit, never implied.
OPT_IN_TIERS = {"fpga", "asic", "timing_gpu"}

# simx<->rtlsim cycle-parity default: both timing models must agree within 5%.
DEFAULT_PARITY_TOLERANCE = 0.05
DEFAULT_PARITY_LEGS = ["simx", "rtlsim"]
# A parity leg runs through blackbox. foldsim is a leg but not a cell driver: it
# generates and builds its simulator inside the run, so there is no sim build.
PARITY_DRIVERS = VALID_DRIVERS | {"foldsim"}

# Per-case wall times (seconds, per xlen) measured by a CI run, recorded by
# ci/record_runtimes.py from the run's junit reports. A cell whose recorded total
# exceeds SHARD_BUDGET_S is split into shards balanced on them, so no cell runs
# into the tests job's timeout.
RUNTIMES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes.json")
SHARD_BUDGET_S = 150 * 60
# Cells of long rtlsim runs split finer: each shard of these stays near an hour.
CELL_SHARD_BUDGET_S = {"model_parity": 60 * 60, "perf_gate": 60 * 60}
# Weight of a case with no recorded time (new, or not yet run on that xlen).
DEFAULT_CASE_S = 120


def driver_marker(driver):
    """User-facing marker name for an execution driver (xrt->xrtsim, ...)."""
    return _DRIVER_TO_MARKER.get(driver, driver)


class Spec:
    """One concrete test case: a single (category, driver, configs, shape) point."""

    def __init__(self, category, entry, driver, defaults, suite=None):
        self.category = category
        # the file a case comes from, when its category is a directory of files
        self.suite = suite if suite != category else None
        self.driver = driver
        self.via = entry.get("via", defaults.get("via", "blackbox"))
        self.app = entry.get("app", "")
        self.args = entry.get("args", "")
        # Verbatim extra blackbox flags the structured fields don't model
        # (e.g. --debug=3 --perf=6 --scope --nohup --log=...).
        self.flags = entry.get("flags", "")
        self.shape = dict(entry.get("shape", {}))
        self.tier = entry.get("tier", defaults.get("tier", "smoke"))
        self.needs = list(entry.get("needs", defaults.get("needs", [])))
        self.touches = list(entry.get("touches", defaults.get("touches", [])))
        self.xlens = [int(x) for x in entry.get("xlen", defaults.get("xlen", [32, 64]))]
        self.configs = _merge_configs(defaults.get("configs", ""), entry)
        # Known-issue marker: a non-empty reason flags this case as a tracked
        # expected-failure (pytest xfail). The case still runs and reports, but
        # its failure does not fail CI. Falls back to the file-level default so a
        # wholly-broken category can mark every case in one place.
        self.known_issue = entry.get("known_issue", defaults.get("known_issue", ""))
        # check: model_parity — one case that runs the SAME app/args/configs on
        # both simx and rtlsim and asserts the reported cycle counts agree within
        # `tolerance`. Not driver-expanded: the case is pinned to the rtlsim
        # driver (it elaborates the RTL, so build/matrix placement is right) and
        # the runner drives simx as the second leg itself.
        self.check = entry.get("check", "")
        # model_parity / perf_gate are 32-bit gates: the SimX timing model and
        # the perf baselines are validated against RV32 rtlsim. Pin the check
        # gates to xlen 32 regardless of the category file's default (which
        # still governs that file's functional cases), so 64-bit coverage can't
        # creep back in per-file. A parity case may name its own xlen, for
        # hardware only a 64-bit core builds; perf_gate never does.
        if self.check == "perf_gate":
            self.xlens = [32]
        elif self.check == "model_parity":
            self.xlens = [int(x) for x in entry.get("xlen", [32])]
        # release_parity: a debug run (its flags carry --debug) must report
        # exactly the cycles of the same run built release. A debug build widens
        # the RTL UUID to 44 bits and enables assertions and traces; none of that
        # may move timing. The runner adds the release leg itself, at xlen 32
        # only like the cycle gates; other xlens run the debug leg alone.
        self.release_parity = bool(entry.get("release_parity", False))
        self.tolerance = float(entry.get("tolerance",
                                         defaults.get("tolerance", DEFAULT_PARITY_TOLERANCE)))
        # model_parity can also compare an MPM class's counters, read from the
        # runtime's `PERF: <prefix>: name=value, ...` device-total line (the run
        # must pass the class with --perf=N): `exact` counters must match, and
        # `tolerance` counters must agree within the case tolerance.
        self.parity_counters = dict(entry.get("parity_counters", {}))
        # The two drivers a model_parity case runs: the model, then the RTL it
        # is checked against.
        self.legs = list(entry.get("legs", defaults.get("legs", DEFAULT_PARITY_LEGS)))
        # A perf_gate case is also a parity case: its rtlsim run is checked
        # against SimX too. A measured, triaged parity failure is named here:
        # the parity checks still run and are reported, but do not fail CI.
        self.parity_known_issue = entry.get("parity_known_issue", "")
        self.authored_drivers = ("driver" in entry) or ("drivers" in entry)
        # make-run / script fields
        self.dir = entry.get("dir", "")
        self.target = entry.get("target", "")
        self.run = entry.get("run", "")
        self.vars = dict(entry.get("vars", {}))
        # Extra environment for the run step (e.g. runtime test knobs like
        # VORTEX_RANDOMIZE_VA). Merged over the CONFIGS env; values are
        # strings passed through verbatim.
        self.env = {k: str(v) for k, v in dict(entry.get("env", {})).items()}
        # A script case whose output is its report (a gate's verdict table)
        # streams it into the CI log; pytest otherwise shows a passing case's
        # output nowhere.
        self.stream = bool(entry.get("stream", defaults.get("stream", False)))
        # Stable, unique id: <category>:<authored-id>:<marker-driver>
        self.id = "{}:{}:{}".format(category, entry["id"], self.marker_driver)

    @property
    def marker_driver(self):
        return driver_marker(self.driver) if self.driver else None

    @property
    def needs_sim(self):
        """Whether a sim build is required (driverless via:script cases self-build)."""
        return self.via != "script" and self.driver is not None

    @property
    def sim_dir(self):
        return "sim/" + _DRIVER_TO_SIMDIR[self.driver]

    def build_key(self):
        """What determines a *sim build*. `via` is deliberately excluded so a
        make-run case and a blackbox case with the same (driver, configs) share
        one sim build. xlen is implicit in the ambient tree.
        """
        return (self.driver, self.configs)

    def sim_signature(self, xlen):
        """What a run of this case compiles its sim with, or None if it builds
        none. Wider than build_key(): a blackbox run rebuilds the sim from its
        full flag set (configs plus the shape and extra flags), so two cases with
        equal configs but different shapes still rebuild between them.
        """
        if not self.needs_sim:
            return None
        configs = _subst(self.configs, xlen)
        if self.via == "blackbox":
            return (self.driver, configs, tuple(_shape_flags(self.shape)), self.flags)
        return (self.driver, configs)

    def markers(self):
        """pytest marker names for `-m` selection (one per value)."""
        m = [self.category, self.tier]
        if self.suite:
            m.append(self.suite)
        if self.marker_driver:
            m.append(self.marker_driver)
        if self.check:
            m.append(self.check)
        m += ["needs_{}".format(n) for n in self.needs]
        return m

    def applies_to_xlen(self, xlen):
        return int(xlen) in self.xlens

    def build_command(self, xlen):
        """argv + env to build this case's sim once (shared across build_key)."""
        env = {"CONFIGS": _subst(self.configs, xlen)} if self.configs else {}
        return ["make", "-C", self.sim_dir], env

    def run_command(self, xlen, driver=None):
        """argv + env to execute this case at the given ambient xlen. `driver`
        overrides the case's own driver (the cycle-parity runner uses it to
        drive both legs of one case)."""
        env = {"CONFIGS": _subst(self.configs, xlen)} if self.configs else {}
        env.update(self.env)
        if self.via == "blackbox":
            argv = ["./ci/blackbox.sh", "--driver=" + (driver or self.driver),
                    "--app=" + self.app]
            argv += _shape_flags(self.shape)
            if self.args:
                argv.append("--args=" + self.args)
            if self.flags:
                argv += self.flags.split()
            return argv, env
        if self.via == "make-run":
            target = self.target.format(driver=self.driver, xlen=xlen)
            argv = ["make", "-C", self.dir, target]
            argv += ["{}={}".format(k, v) for k, v in self.vars.items()]
            return argv, env
        if self.via == "script":
            # run through a shell so multi-step `cmd1 && cmd2` scripts work.
            return ["bash", "-c", _subst(self.run, xlen)], env
        raise ValueError("unknown via: {!r}".format(self.via))


def _subst(text, xlen):
    """Resolve the ambient-xlen placeholders in a config/run string:
    {xlen} -> 32/64, {xsize} -> XLEN/8 (the legacy $XLEN / $XSIZE)."""
    return text.replace("{xlen}", str(xlen)).replace("{xsize}", str(int(xlen) // 8))


def _merge_configs(default, entry):
    """`configs` overrides the default; `configs+` appends to it."""
    if "configs" in entry:
        return entry["configs"]
    if "configs+" in entry:
        return (default + " " + entry["configs+"]).strip()
    return default


def _shape_flags(shape):
    flags = []
    for knob in ("clusters", "cores", "warps", "threads"):
        if shape.get(knob):
            flags.append("--{}={}".format(knob, shape[knob]))
    for boolean in ("l2cache", "l3cache", "scope"):
        if shape.get(boolean):
            flags.append("--" + boolean)
    return flags


def _expand_threads(entry):
    """Expand `shape.threads: [a, b]` into one entry per warp width.

    Cycle counts are strongly warp-width dependent — a benchmark can be healthy
    at one width and regress (or not even render) at another — so a perf case
    sweeps widths rather than pinning the default. Each width is its own case,
    with its own baseline, so a regression at one width cannot hide behind
    another. A scalar (or absent) `threads` is left alone.
    """
    threads = entry.get("shape", {}).get("threads")
    if not isinstance(threads, list):
        return [entry]
    expanded = []
    for nt in threads:
        variant = copy.deepcopy(entry)
        variant["shape"]["threads"] = nt
        variant["id"] = "{}-nt{}".format(entry["id"], nt)
        expanded.append(variant)
    return expanded


def load_category(path):
    """Expand one testcases YAML file into concrete cases."""
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    category = doc["category"]
    defaults = doc.get("defaults", {})
    suite = os.path.basename(path)[:-len(".yaml")]
    cases = []
    for raw in doc.get("tests", []):
        for entry in _expand_threads(raw):
            # via:script cases may be driverless (host/synthesis); everything else
            # has a driver or a drivers list. A check: case is never driver-expanded
            # — it is one case pinned to rtlsim that runs both drivers itself.
            if entry.get("check"):
                drivers = ["rtlsim"]
            else:
                drivers = entry.get("drivers") or ([entry["driver"]] if "driver" in entry else [None])
            for driver in drivers:
                cases.append(Spec(category, entry, driver, defaults, suite))
    return cases


def _reject_rtl_xrt_duplicates(cases):
    """One RTL-executing driver per functional point. xrtsim wraps the same
    verilated core in the AFU shell and the host driver stack, so its coverage
    strictly contains rtlsim's: authoring the same (app, configs, shape, args)
    point on both buys runtime, not coverage. Suites that need the integration
    layer author the xrt leg; the cheap breadth sweep authors rtlsim. Checks
    are exempt -- model_parity and perf_gate pin rtlsim as the cycle-truth
    substrate, which is a role, not a coverage claim."""
    seen = {}
    for c in cases:
        if c.check or c.driver not in ("rtlsim", "xrt"):
            continue
        key = (c.via, c.app, c.dir, c.target, c.args, c.configs,
               tuple(sorted(c.shape.items())), tuple(c.xlens))
        other = seen.setdefault(key, c)
        if other is not c and other.driver != c.driver:
            raise ValueError(
                "rtlsim/xrtsim duplicate: {} and {} author the same functional "
                "point; keep only the xrt leg".format(other.id, c.id))


def testcase_files(testcases_dir=TESTCASES_DIR):
    """(path, category its location names) of every testcases file: a file at the
    top names its own category, a file in a subdirectory names the directory's."""
    files = [(p, os.path.basename(p)[:-len(".yaml")])
             for p in glob.glob(os.path.join(testcases_dir, "*.yaml"))]
    files += [(p, os.path.basename(os.path.dirname(p)))
              for p in glob.glob(os.path.join(testcases_dir, "*", "*.yaml"))]
    return sorted(files)


def load_all(testcases_dir=TESTCASES_DIR):
    """Load every testcases file into a flat list of concrete cases."""
    cases = []
    for path, _ in testcase_files(testcases_dir):
        cases.extend(load_category(path))
    _reject_rtl_xrt_duplicates(cases)
    return cases


def execute(argv, env_extra=None, cwd=None):
    """Run argv with CONFIGS et al. merged into the environment; return exit code."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(argv, env=env, cwd=cwd).returncode


def execute_capture(argv, env_extra=None, cwd=None):
    """Like execute(), but also return the combined stdout/stderr text. Output
    is still echoed line-by-line so CI logs keep the full run."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
    proc.stdout.close()
    return proc.wait(), "".join(lines)


# --------------------------------------------------------------------------- #
# Planner CLI — lint / matrix / select. Reads the same data the harness runs,
# but needs no pytest or build env, so the ci.yml plan job can call it.
# --------------------------------------------------------------------------- #

# A changed file under one of these prefixes FORCES the listed sim driver(s)
# into the run regardless of the event tier — the RTL is shared by every sim
# backend and simx (a separate C++ model) cannot exercise it, so an RTL change
# with simx-only coverage is effectively untested. rtlsim is the cheapest driver
# that elaborates the RTL; AFU/host-surface paths additionally need xrt/opae.
_DRIVER_PATHS = [
    ("hw/rtl/afu/", ("rtlsim", "xrt", "opae")),
    ("hw/rtl/", ("rtlsim",)),
    ("hw/dpi/", ("rtlsim",)),
    ("sim/rtlsim/", ("rtlsim",)),
    ("sim/xrtsim/", ("xrt",)),
    ("sim/opaesim/", ("opae",)),
    ("third_party/cvfpu/", ("rtlsim",)),
    ("third_party/hardfloat/", ("rtlsim",)),
    # Config inputs regenerate the RTL parameters, so exercise the RTL too.
    ("VX_config.toml", ("rtlsim",)),
    ("VX_types.toml", ("rtlsim",)),
    ("vortex_opae.toml", ("opae",)),
]


def drivers_for_changes(changed):
    """Driver markers a diff forces in (path->driver escalation): the names
    `matrix --drivers` selects cells by."""
    out = set()
    for f in changed:
        for prefix, drvs in _DRIVER_PATHS:
            if f.startswith(prefix):
                out.update(driver_marker(d) for d in drvs)
    return out


def _changed_files(ref):
    """Files changed vs `ref`, or None if the diff is indeterminate (bad/zero
    base, missing history) — callers treat None as 'fall back to full coverage'."""
    out = subprocess.run(["git", "diff", "--name-only", ref + "...HEAD"],
                         capture_output=True, text=True)
    if out.returncode != 0:  # fall back to a two-dot diff if no merge base
        out = subprocess.run(["git", "diff", "--name-only", ref],
                             capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return [line for line in out.stdout.splitlines() if line]


def _touched(case, changed):
    return any(f.startswith(prefix) for prefix in case.touches for f in changed)


def _filter(cases, args):
    drivers = set(args.drivers.split(",")) if getattr(args, "drivers", None) else None
    tiers = set(args.tier.split(",")) if getattr(args, "tier", None) else None
    changed = _changed_files(args.changed_from) if getattr(args, "changed_from", None) else None
    out = []
    for c in cases:
        if drivers and c.marker_driver not in drivers:
            continue
        # An opt-in tier is never swept in by the "everything" default (an empty
        # --tier): it needs hardware or a licensed tool a hosted runner lacks.
        if c.tier in OPT_IN_TIERS and not (tiers and c.tier in tiers):
            continue
        if tiers and c.tier not in tiers:
            continue
        # Path-scaling: only a case that DECLARES touches is subject to the diff
        # filter. A case with no touches has no path opinion and always runs, so
        # enabling --changed-from never silently drops an un-annotated category.
        if changed is not None and c.touches and not _touched(c, changed):
            continue
        out.append(c)
    return out


def load_runtimes(xlen):
    try:
        with open(RUNTIMES_FILE) as fh:
            return json.load(fh).get(str(xlen), {})
    except OSError:
        return {}


def cell_name(case):
    """The matrix cell a case runs in: its check's cell for a check case (see
    cmd_matrix), its category's otherwise."""
    return case.check or case.category


def shard_plan(case_ids, xlen, shards=None, budget=SHARD_BUDGET_S):
    """Split a cell's cases into shards balanced on their recorded runtimes.

    Longest case first onto the least-loaded shard, with ties broken on case id
    and shard index, so the planner and every shard derive the same split from
    the same ids. Unless `shards` is given, the count is the fewest that keep
    the cell's recorded total within `budget` per shard.
    Returns (shards, {case id: 0-based shard}).
    """
    runtimes = load_runtimes(xlen)
    weight = {i: runtimes.get(i, DEFAULT_CASE_S) for i in case_ids}
    if shards is None:
        shards = max(1, math.ceil(sum(weight.values()) / budget))
    load = [0.0] * shards
    plan = {}
    for i in sorted(weight, key=lambda i: (-weight[i], i)):
        k = min(range(shards), key=lambda s: (load[s], s))
        plan[i] = k
        load[k] += weight[i]
    return shards, plan


def cell_expr(name, driver):
    """The pytest -m expression a matrix cell runs.

    A host cell holds a category's driverless cases only: its driver cases run in
    their own driver's cell, and without the exclusion a host cell re-ran all of
    them. A check's cases run once, in the check's cell, so every other cell
    excludes them.
    """
    expr = name
    if driver == "host":
        expr += " and not ({})".format(" or ".join(DRIVER_MARKERS))
    else:
        expr += " and " + driver
    for check in sorted(VALID_CHECK):
        if check != name:
            expr += " and not " + check
    return expr


def cmd_matrix(args):
    # One GitHub matrix cell per (category, driver, xlen): the build tree is
    # per-xlen, so xlen is flattened out (not a per-cell list).
    #
    # A `check:` case is centralized: it runs in ONE cell named after the check
    # (whose `-m <check>` sweeps every such case catalog-wide), and is excluded
    # from its own category's cell so it does not run twice. That cell is keyed on
    # the CHECK, not on a category that happens to share its name -- a check is a
    # marker across suites, and no category name may control whether it runs.
    #
    # A cell whose recorded runtime exceeds its budget is emitted as `shards`
    # cells, each running shard `shard` of the split (shard_plan). The split is
    # over every case the cell's -m expression selects, not only those this
    # event's filters planned the cell for, because that is what the cell runs.
    xfilter = {int(x) for x in args.xlen.split(",")} if getattr(args, "xlen", None) else None
    cases = load_all()
    cells = {}
    for c in _filter(cases, args):
        drv = c.marker_driver or "host"
        for xlen in c.xlens:
            if xfilter and xlen not in xfilter:
                continue
            name = cell_name(c)
            cells.setdefault((name, drv, xlen), {
                "category": name, "driver": drv, "xlen": xlen,
            })
    # A cell's needs are those of every case its -m expression runs, not only of
    # the cases this event's filters planned it for.
    members, needs = {}, {}
    for c in cases:
        if c.tier in OPT_IN_TIERS:
            continue
        for xlen in c.xlens:
            key = (cell_name(c), c.marker_driver or "host", xlen)
            members.setdefault(key, []).append(c.id)
            needs.setdefault(key, set()).update(c.needs)
    out = []
    for key, cell in cells.items():
        cell["needs"] = sorted(needs.get(key, ()))
        shards, _ = shard_plan(members.get(key, []), key[2],
                               budget=CELL_SHARD_BUDGET_S.get(key[0], SHARD_BUDGET_S))
        if shards == 1:
            out.append(cell)
            continue
        for k in range(shards):
            out.append(dict(cell, shard=k + 1, shards=shards))
    out.sort(key=lambda c: (c["category"], c["driver"], c["xlen"], c.get("shard", 0)))
    print(json.dumps(out))
    return 0


def cmd_expr(args):
    print(cell_expr(args.cell, args.driver))
    return 0


def cmd_select(args):
    print(" ".join(sorted({c.category for c in _filter(load_all(), args)})))
    return 0


def cmd_drivers(args):
    """Execution drivers a diff forces in (path->driver escalation). Prints 'ALL'
    when the diff is indeterminate (zero/empty/missing base) so the caller falls
    back to full driver coverage rather than under-testing."""
    ref = getattr(args, "changed_from", None)
    if not ref or set(ref) <= set("0"):
        print("ALL")
        return 0
    changed = _changed_files(ref)
    if changed is None:
        print("ALL")
        return 0
    print(",".join(sorted(drivers_for_changes(changed))))
    return 0


def cmd_checks(args):
    """The check names. The workflow reads these to exclude a check's cases from
    every other category's cell, so a centralized check runs once, not twice.
    """
    print(" ".join(sorted(VALID_CHECK)))
    return 0


def effective_run(case):
    """What a check case simulates: its app, args and run flags, plus its
    configuration resolved the way the build resolves it, so a knob spelled at
    its default value (`threads: 4`) is the same run as leaving it out."""
    import contextlib
    import io
    import gen_config
    import perf_baseline
    flags = perf_baseline.resolved_configs(case)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gen_config.main(["-c", os.path.join(perf_baseline._source_root(), "VX_config.toml"),
                         "--cflags=" + flags + " -DVX_CFG_XLEN=32"])
    app_defines = sorted(t for t in flags.split() if not t.startswith("-DVX_CFG_"))
    return (case.app, case.args, case.flags, tuple(sorted(out.getvalue().split())),
            tuple(app_defines), tuple(case.xlens), tuple(case.legs),
            tuple(sorted(case.env.items())))


def cmd_lint(args):
    cases = load_all()
    errors, seen = [], {}

    # A file, or a directory of files, is named after the SUITE it holds. A
    # check (`perf_gate`, `model_parity`) is a marker carried by cases across
    # many suites, never a file or a category: a name collision would let a
    # category rename decide whether a gate runs at all. A driver or tier name
    # is a marker too, so `-m "<category> and <driver>"` must not repeat one.
    reserved = VALID_CHECK | set(DRIVER_MARKERS) | {"host"} | {c.tier for c in cases}
    files = testcase_files()
    tops = {name for path, name in files if os.path.dirname(path) == TESTCASES_DIR}
    for path, name in files:
        rel = os.path.relpath(path, TESTCASES_DIR)
        with open(path) as fh:
            category = (yaml.safe_load(fh) or {}).get("category")
        if category != name:
            errors.append("{}: category {!r} must match its file or directory "
                          "name {!r}".format(rel, category, name))
        if name in reserved:
            errors.append("{}: named after the marker {!r} -- a check, driver "
                          "or tier, not a suite".format(rel, name))
        if os.path.dirname(path) != TESTCASES_DIR and name in tops:
            errors.append("{}: category {!r} is both a file and a directory"
                          .format(rel, name))
        # a file in a directory is also selectable by its own name (a suite)
        suite = os.path.basename(path)[:-len(".yaml")]
        if os.path.dirname(path) != TESTCASES_DIR and suite != name and (
                suite in reserved or suite in {n for _, n in files}):
            errors.append("{}: suite {!r} collides with a category or a marker"
                          .format(rel, suite))

    # Every check must own at least one case, or `-m <check>` selects nothing and
    # the gate is silently a no-op.
    for check in sorted(VALID_CHECK):
        if not any(c.check == check for c in cases):
            errors.append("check {!r} has no cases -- its cell would run nothing"
                          .format(check))
    # A perf_gate case already runs its parity check, so a model_parity case of
    # the same run would simulate the RTL twice for the same verdicts.
    perf_runs = {effective_run(c): c.id for c in cases if c.check == "perf_gate"}
    for c in cases:
        twin = perf_runs.get(effective_run(c)) if c.check == "model_parity" else None
        if twin:
            errors.append("{}: the same run as {}, whose parity check already covers "
                          "it -- remove this case (move any parity_counters or "
                          "tolerance onto {})".format(c.id, twin, twin))
    for c in cases:
        if c.id in seen:
            errors.append("duplicate id: {}".format(c.id))
        seen[c.id] = c
        if c.via not in VALID_VIA:
            errors.append("{}: invalid via {!r}".format(c.id, c.via))
        if c.driver is not None and c.driver not in VALID_DRIVERS:
            errors.append("{}: invalid driver {!r}".format(c.id, c.driver))
        if c.via == "blackbox" and not c.app:
            errors.append("{}: blackbox case missing 'app'".format(c.id))
        if c.via == "make-run" and not (c.dir and c.target):
            errors.append("{}: make-run case needs 'dir' and 'target'".format(c.id))
        if c.via == "script" and not c.run:
            errors.append("{}: script case missing 'run'".format(c.id))
        if c.stream and c.via != "script":
            errors.append("{}: stream applies to script cases only".format(c.id))
        if any(int(x) not in (32, 64) for x in c.xlens):
            errors.append("{}: xlen must be 32 and/or 64".format(c.id))
        if c.release_parity:
            if c.via != "blackbox" or "--debug" not in c.flags:
                errors.append("{}: release_parity needs a blackbox case run "
                              "with --debug".format(c.id))
            if c.check:
                errors.append("{}: release_parity cannot combine with a "
                              "check".format(c.id))
        if c.check:
            if c.check not in VALID_CHECK:
                errors.append("{}: invalid check {!r}".format(c.id, c.check))
            if c.via != "blackbox":
                errors.append("{}: check cases must be via blackbox".format(c.id))
            if c.authored_drivers:
                errors.append("{}: check cases must not set driver/drivers "
                              "(the runner drives the legs itself)".format(c.id))
            if len(c.legs) != 2 or len(set(c.legs)) != 2 or \
                    not set(c.legs) <= PARITY_DRIVERS:
                errors.append("{}: legs must be two distinct drivers of {}".format(
                    c.id, sorted(PARITY_DRIVERS)))
            # 0 asks for exact cycles, from a model that is cycle-exact by
            # construction.
            if not (0.0 <= c.tolerance < 1.0):
                errors.append("{}: tolerance must be in [0, 1)".format(c.id))
            # The perf baseline is an rtlsim number, so a perf case's parity
            # reference leg is its rtlsim run.
            if c.check == "perf_gate" and c.legs[-1] != "rtlsim":
                errors.append("{}: a perf_gate case's parity legs must end with "
                              "rtlsim, the run its baseline measures".format(c.id))
        if c.parity_known_issue and (not c.check
                                     or not isinstance(c.parity_known_issue, str)):
            errors.append("{}: parity_known_issue is a reason string, on a "
                          "perf_gate or model_parity case".format(c.id))
        if c.parity_counters:
            pc = c.parity_counters
            if not c.check:
                errors.append("{}: parity_counters needs a check (perf_gate or "
                              "model_parity)".format(c.id))
            if not isinstance(pc.get("prefix"), str) or not pc.get("prefix"):
                errors.append("{}: parity_counters needs a 'prefix'".format(c.id))
            if set(pc) - {"prefix", "exact", "tolerance"}:
                errors.append("{}: parity_counters keys are prefix/exact/tolerance".format(c.id))
            if not (pc.get("exact") or pc.get("tolerance")):
                errors.append("{}: parity_counters compares nothing".format(c.id))
            if "--perf=" not in c.flags:
                errors.append("{}: parity_counters needs --perf=<class> in flags".format(c.id))
    if errors:
        for e in errors:
            sys.stderr.write("LINT ERROR: " + e + "\n")
        return 1
    print("OK: {} test cases across {} categories".format(
        len(cases), len({c.category for c in cases})))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Vortex test-case planner")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("matrix", help="emit JSON (category x driver x xlen) cells")
    m.add_argument("--drivers")
    m.add_argument("--tier")
    m.add_argument("--xlen")
    m.add_argument("--changed-from", dest="changed_from")
    m.set_defaults(func=cmd_matrix)

    s = sub.add_parser("select", help="categories whose touches[] hit a diff")
    s.add_argument("--drivers")
    s.add_argument("--tier")
    s.add_argument("--changed-from", dest="changed_from")
    s.set_defaults(func=cmd_select)

    d = sub.add_parser("drivers", help="drivers a diff forces in (path->driver)")
    d.add_argument("--changed-from", dest="changed_from")
    d.set_defaults(func=cmd_drivers)

    sub.add_parser("checks", help="cross-cutting check names (one cell each)"
                   ).set_defaults(func=cmd_checks)

    e = sub.add_parser("expr", help="the pytest -m expression a matrix cell runs")
    e.add_argument("--cell", required=True, help="category or check name")
    e.add_argument("--driver", required=True, help="driver marker, or host")
    e.set_defaults(func=cmd_expr)

    sub.add_parser("lint", help="validate the test cases").set_defaults(func=cmd_lint)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
