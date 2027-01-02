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
                    [--gate-changed-from=REF] [--cell-bases=FILE]
      JSON (category x driver x xlen) cells for the GitHub matrix
  testcase.py lint-plan [--full | --changed-from=REF | --cell-bases=FILE]
      JSON rtl-lint jobs
  testcase.py cell-keys
      JSON keys of every cell and rtl-lint job a plan reads a base for
  testcase.py select --changed-from=REF
      categories whose touches[] intersect the diff (path-scaling)
  testcase.py expr --cell=CATEGORY[+CATEGORY...] --driver=DRIVER [--tier=smoke,full]
      the pytest -m expression a matrix cell runs
"""

import argparse
import copy
import functools
import glob
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading

import yaml

TESTCASES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testcases")

# Execution driver name (matches blackbox.sh --driver= and `make run-<d>`) ->
# user-facing marker / slice name (what --drivers="...,xrtsim,opaesim" selects).
_DRIVER_TO_MARKER = {"xrt": "xrtsim", "opae": "opaesim", "kria": "kriasim"}
# Execution driver name -> its sim source directory under sim/.
_DRIVER_TO_SIMDIR = {"simx": "simx", "rtlsim": "rtlsim", "xrt": "xrtsim", "opae": "opaesim",
                     "kria": "kriasim"}
VALID_DRIVERS = set(_DRIVER_TO_SIMDIR)
DRIVER_MARKERS = sorted({_DRIVER_TO_MARKER.get(d, d) for d in VALID_DRIVERS})
VALID_VIA = {"blackbox", "make-run", "script"}
VALID_CHECK = {"sim_gate"}
# The sim_gate suites, one category file each. The pull-request suites run one
# image: the same profile, XLEN and shape for every case of every suite, set in
# each file's defaults, so a case adds no hardware flag of its own. The parts
# suite runs one image per reference part, nightly, on the self-hosted runner.
SIM_GATE_SUITES = ("sim_simt", "sim_tensor", "sim_graphics")
# The image of the pull-request suites with one side of an exclusive hardware
# choice taken instead (a TCU architecture the image's excludes): one image per
# variant, selected by the diff like the suites.
SIM_GATE_VARIANTS = "sim_variants"
SIM_GATE_PARTS = "sim_parts"
# Images too large for hosted runners lint on the self-hosted job: Verilator's
# lint of a sim_gate image (fullgpu64, a reference part) takes 25-81 GB, a
# hosted runner has 16 GB. ci.yml's rtl-lint lints every other build;
# sim_parts.yml lints these (`rtl-lint --runner self-hosted`). A case of any
# other category whose build lints over a hosted runner's memory says so with
# `lint_self_hosted: <reason>`, and its build lints there too.
SELF_HOSTED_LINT = SIM_GATE_SUITES + (SIM_GATE_VARIANTS, SIM_GATE_PARTS)
LINT_RUNNERS = ("hosted", "self-hosted")
# Categories whose sim_gate cases check one simulator against another, not the
# GPU (engine parity, Foldsim against xrtsim): Foldsim's CI owns them, and they
# run here until it does.
SIM_TOOL_PARITY = ("engine", "foldsim")

# Tiers that must be asked for BY NAME. An empty --tier means "everything" (the
# nightly), and everything is what ci.yml's matrix can run as a CELL -- these
# cannot be. `fpga` needs a licensed Vivado and hours of a whole machine;
# `asic` needs 1-2 hours PER DUT, which is a fan-out of standalone jobs, not one
# cell; `timing_gpu` (Beacon on the whole GPU) needs 36-43 GB per build. Each has
# its own workflow (.github/workflows/{fpga,asic,logic}_gate.yml). `apps` runs
# third-party application binaries (the PowerVR SDK examples) that a hosted
# runner does not have. `long` holds cases that each outlive a hosted runner's
# 3 h job budget (the Vulkan scenarios on software raster, 3-10 h each); they
# run weekly in .github/workflows/long_tier.yml (long_plan).
# Opting in is explicit, never implied.
OPT_IN_TIERS = {"fpga", "asic", "timing_gpu", "apps", "long", "parts"}

# A driverless case's `trigger`: the planner selector it is planned with, and
# the driver whose cells it follows (None: none). `rtl` runs whenever the RTL is
# exercised (the rtlsim cells a run plans), and _PATH_ROWS also plans it by
# itself for the gate's own inputs. `profile` (the SimX build of every hardware
# profile) follows no driver: it runs only when _PATH_ROWS plans it, or in a run
# that selects every driver.
TRIGGERS = {"rtl": "rtlsim", "profile": None}

# The RTL engine (SIM_TOOL, sim/common.mk) of the drivers that simulate the RTL
# behind their own harness. A run gives its cases the engine VX_SIM_TOOL names
# (CI: fsim); unset, the harness default (verilator). Every engine runs the
# same harness and RTL, so instructions and cycles are identical. A case that
# needs what only Verilator has (debug traces, the scope analyzer, waveforms)
# says why with `verilator_only: <reason>` and runs on Verilator whatever the
# run's engine; `testcase.py engines` lists them. A parity leg may name its
# engine (`rtlsim:verilator`), so one case compares the engines.
ENGINE_DRIVERS = {"rtlsim", "xrt", "opae"}
SIM_TOOLS = ("verilator", "fsim")
# Flags and make variables a case can only run with on Verilator.
_VERILATOR_FLAGS = re.compile(r"--(debug|scope|vcd|saif)\b")
_VERILATOR_VARS = {"DEBUG", "SCOPE", "VCD", "SAIF"}


def split_leg(leg):
    """(driver, engine or None) of a parity leg: `rtlsim:fsim` names both."""
    drv, _, engine = leg.partition(":")
    return drv, (engine or None)


# simx<->rtlsim cycle-parity default: both timing models must agree within 5%.
DEFAULT_PARITY_TOLERANCE = 0.05
DEFAULT_PARITY_LEGS = ["simx", "rtlsim"]
# A parity leg runs through blackbox. foldsim is a leg but not a cell driver: it
# generates and builds its simulator inside the run, so there is no sim build.
PARITY_DRIVERS = VALID_DRIVERS | {"foldsim"}

# Per-case wall times (seconds, per xlen) measured by a CI run, recorded by
# ci/record_runtimes.py from the run's junit reports. A cell whose recorded total
# is split into shards balanced on them, under two budgets. SHARD_BUDGET_S
# holds a shard's cases with each sim build at what the run will pay for it
# (PLAN_BUILDS), so no shard runs into the CELL_INTERRUPT_S interrupt of its
# pytest (ci.yml's Run cell): the same cases run up to 1.8x slower on one runner
# than on another, so a shard is planned 1.8x under it. SHARD_RUN_BUDGET_S holds the cases' own
# time, the job's length once the class store is warm, as it is on every run
# after the first: the longest job bounds a run's wall time.
RUNTIMES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes.json")
# The sim builds a plan weighs: "warm", a run whose cells restore a class store
# saved on its fsim tools at its RTL (the table's `build`), or "cold", one whose
# cells find none, or one saved before an RTL change, and compile their classes
# anew (`build_cold`, else `build`). ci.yml plans both
# and runs the one its stores call for; a shard reads it from VX_PLAN_BUILDS,
# so it splits its cell as the plan did.
PLAN_BUILDS = os.environ.get("VX_PLAN_BUILDS") or "warm"
PLAN_BUILD_KINDS = ("warm", "cold")
CELL_INTERRUPT_S = 130 * 60
SHARD_BUDGET_S = int(CELL_INTERRUPT_S / 1.8)
SHARD_RUN_BUDGET_S = 60 * 60
# Weight of a case with no recorded time (new, or not yet run on that xlen).
DEFAULT_CASE_S = 120
# A cell planned under PACK_BELOW_S shares one job with the other small cells
# of its driver and xlen, up to SHARD_RUN_BUDGET_S a job: each job pays its setup
# (checkout, toolchain, stores, the build tree), and the cells of one driver
# often build the same sim. Not packed: a sim_gate suite (its own job, budget
# and gate summary), and the categories ci.yml gives steps of their own
# (PACK_EXEMPT).
PACK_BELOW_S = 30 * 60
PACK_EXEMPT = SIM_GATE_SUITES + (SIM_GATE_VARIANTS, "vulkan", "logic_gate")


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
        # Why the case runs on Verilator whatever the run's engine (ENGINE_DRIVERS).
        self.verilator_only = entry.get("verilator_only", defaults.get("verilator_only", ""))
        # Why the case's RTL build lints on the self-hosted runner (SELF_HOSTED_LINT).
        self.lint_self_hosted = entry.get("lint_self_hosted", defaults.get("lint_self_hosted", ""))
        self.shape = dict(defaults.get("shape", {}), **dict(entry.get("shape", {})))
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
        # check: sim_gate — one case that runs the SAME app/args/configs on its
        # two legs (simx, then rtlsim) once, and takes every verdict from those
        # runs: the rtlsim run against its recorded baseline (perf), and SimX
        # against that same run (parity). Not driver-expanded: the case is pinned
        # to the rtlsim driver (it elaborates the RTL, so build/matrix placement
        # is right) and the runner drives simx as the other leg itself.
        self.check = entry.get("check", defaults.get("check", ""))
        # expect_fail: a negative control. The case passes only if its run
        # fails, or outlives `timeout` seconds (the control for a hang), so a
        # check that stops catching what it guards turns CI red.
        self.expect_fail = bool(entry.get("expect_fail", False))
        # fail_match: a regex the failing run's output must contain, for a
        # control whose expected failure is a build or setup error (which
        # otherwise counts as a run that never reached the check).
        self.fail_match = entry.get("fail_match", "")
        # A case without its own `timeout` takes VX_CI_CASE_TIMEOUT (seconds) when
        # set, so one hang cannot hold a whole run (a gate's per-case cap).
        self.timeout = int(entry.get("timeout", defaults.get("timeout", 0))) or \
            int(os.environ.get("VX_CI_CASE_TIMEOUT", "0") or 0)
        # est_s: the wall time (seconds; one figure or {xlen: seconds}) the planner
        # weighs the case with until ci/runtimes.json records it from a CI run, so
        # a long case added under a new id still gets a cell of its own.
        est = entry.get("est_s", defaults.get("est_s", 0))
        if isinstance(est, dict):
            self.est_s = {int(k): int(v) for k, v in est.items()}
        else:
            self.est_s = {x: int(est) for x in self.xlens} if est else {}
        # release_parity: a debug run (its flags carry --debug) must report
        # exactly the cycles of the same run built release. A debug build widens
        # the RTL UUID to 44 bits and enables assertions and traces; none of that
        # may move timing. The runner adds the release leg itself, at xlen 32
        # only like the cycle gates; other xlens run the debug leg alone.
        self.release_parity = bool(entry.get("release_parity", False))
        self.tolerance = float(entry.get("tolerance",
                                         defaults.get("tolerance", DEFAULT_PARITY_TOLERANCE)))
        # sim_gate can also compare an MPM class's counters, read from the
        # runtime's `PERF: <prefix>: name=value, ...` device-total line (the run
        # must pass the class with --perf=N): `exact` counters must match, and
        # `tolerance` counters must agree within the case tolerance.
        self.parity_counters = dict(entry.get("parity_counters", {}))
        # Parity of the geometry front end: its passes' records and
        # small-primitive culls must match and its busy cycles agree within the
        # case tolerance (SimX's [VXLAUNCH] launch log, VX_SIMX_LAUNCH_LOG=1,
        # against the RTL's [VXGEOM] pass lines). The unit works while the cores
        # wait for its records, which the cores' cycle counters do not charge, so
        # the PERF summary alone cannot see its timing.
        self.parity_geom = bool(entry.get("parity_geom", defaults.get("parity_geom", False)))
        # The two drivers a sim_gate case runs: the model, then the RTL it is
        # checked against.
        self.legs = list(entry.get("legs", defaults.get("legs", DEFAULT_PARITY_LEGS)))
        # A measured, triaged parity failure is named here: the parity checks
        # still run and are reported, but do not fail CI.
        self.parity_known_issue = entry.get("parity_known_issue", "")
        # `report`: the SimX/RTL cycle gap of a parity case is printed, not
        # checked -- legs whose host paces the device by wall-clock time
        # (xrtsim's free-running ticker) differ in cycles from run to run on any
        # engine. Instructions and the result stay exact, and an rtlsim
        # reference leg is still checked against its baseline (gates_perf).
        self.parity_cycles = entry.get("parity_cycles", defaults.get("parity_cycles", "gate"))
        # `perf_varies: <reason>`: the run's PERF totals (instructions, cycles)
        # differ from run to run on any engine, so they cannot be gated or
        # compared between engines -- only the result is. No check may use them.
        self.perf_varies = entry.get("perf_varies", defaults.get("perf_varies", ""))
        self.authored_drivers = ("driver" in entry) or ("drivers" in entry)
        self.trigger = entry.get("trigger", defaults.get("trigger", ""))
        # make-run / script fields
        self.dir = entry.get("dir", "")
        self.target = entry.get("target", "")
        self.run = entry.get("run", defaults.get("run", ""))
        self.vars = dict(entry.get("vars", {}))
        # Extra environment for the run step (e.g. runtime test knobs like
        # VORTEX_RANDOMIZE_VA). Merged over the CONFIGS env; values are
        # strings passed through verbatim.
        self.env = {k: str(v) for k, v in
                    dict(defaults.get("env", {}), **dict(entry.get("env", {}))).items()}
        # A script case whose output is its report (a gate's verdict table)
        # streams it into the CI log; pytest otherwise shows a passing case's
        # output nowhere.
        self.stream = bool(entry.get("stream", defaults.get("stream", False)))
        # Stable, unique id: <category>:<authored-id>:<marker-driver>
        self.id = "{}:{}:{}".format(category, entry["id"], self.marker_driver)

    @property
    def gates_perf(self):
        """Whether a sim_gate run is also checked against its baseline: when its
        reference leg is the rtlsim run, the cycle truth the baseline records,
        its cycles are gated, and it is not a negative control (whose legs must
        disagree, so its numbers are no reference) or a check of one simulator
        against another (SIM_TOOL_PARITY), which measures the tool.
        `parity_cycles: report` relaxes only the SimX/RTL cycle gap, never this."""
        return (self.check == "sim_gate" and not self.expect_fail
                and self.category not in SIM_TOOL_PARITY
                and split_leg(self.legs[-1])[0] == "rtlsim")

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

    def sim_tool(self, driver=None):
        """The engine (SIM_TOOL) a run of this case under `driver` (default its
        own) gives the driver, or None to leave it to the harness's default.
        A parity leg that names its engine (`rtlsim:fsim`) gets that one."""
        drv, engine = split_leg(driver or self.driver or "")
        if drv not in ENGINE_DRIVERS:
            return None
        if engine:
            return engine
        if self.verilator_only:
            return "verilator"
        return os.environ.get("VX_SIM_TOOL") or None

    def build_key(self):
        """What determines a *sim build*. `via` is deliberately excluded so a
        make-run case and a blackbox case with the same (driver, configs) share
        one sim build. xlen is implicit in the ambient tree.
        """
        return (self.driver, build_configs(self.configs), self.sim_tool())

    def sim_signature(self, xlen):
        """What a run of this case compiles its sim with, or None if it builds
        none. Wider than build_key(): a blackbox run rebuilds the sim from its
        full flag set (configs plus the shape and extra flags), so two cases with
        equal configs but different shapes still rebuild between them. Configs
        that differ only in what the build does not read (build_configs) share
        one build, as the builds' stamps and directories do.
        """
        if not self.needs_sim:
            return None
        configs = build_configs(_subst(self.configs, xlen))
        if self.via == "blackbox":
            return (self.driver, configs, tuple(_shape_flags(self.shape)), self.flags,
                    self.sim_tool())
        return (self.driver, configs, self.sim_tool())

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
        if self.sim_tool():
            env["SIM_TOOL"] = self.sim_tool()
        return ["make", "-C", self.sim_dir], env

    def run_command(self, xlen, driver=None):
        """argv + env to execute this case at the given ambient xlen. `driver`
        overrides the case's own driver (the cycle-parity runner uses it to
        drive both legs of one case; a leg may name its engine, `rtlsim:fsim`)."""
        env = {"CONFIGS": _subst(self.configs, xlen)} if self.configs else {}
        # Under a case time limit, a command the device's CP leaves unretired
        # for half of it aborts the run with the driver's diagnostic (queue,
        # ring and CP state) instead of spinning until the kill.
        limit = case_timeout(self, xlen)
        if limit and "VORTEX_CP_POLL_TIMEOUT_S" not in os.environ:
            env["VORTEX_CP_POLL_TIMEOUT_S"] = str(limit // 2)
        env.update(self.env)
        engine = self.sim_tool(driver)
        if engine:
            env["SIM_TOOL"] = engine
        if driver:
            driver = split_leg(driver)[0]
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
            target = self.target.format(driver=driver or self.driver, xlen=xlen)
            argv = ["make", "-C", self.dir, target]
            argv += ["{}={}".format(k, v) for k, v in self.vars.items()]
            return argv, env
        if self.via == "script":
            # run through a shell so multi-step `cmd1 && cmd2` scripts work.
            return ["bash", "-c", _subst(self.run, xlen)], env
        raise ValueError("unknown via: {!r}".format(self.via))


_BUILD_CONFIGS = {}
_VX_CONFIG = []


def _source_root():
    """The Vortex source tree. configure copies ci/ into a build tree, which
    holds no sources; its config.mk records the source tree as VORTEX_HOME."""
    if os.path.isfile(os.path.join(_ROOT, "VX_config.toml")):
        return _ROOT
    try:
        with open(os.path.join(_ROOT, "config.mk")) as fh:
            for line in fh:
                m = re.match(r"\s*VORTEX_HOME\s*[?:]?=\s*(\S+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    raise FileNotFoundError("no VX_config.toml in {} and no VORTEX_HOME in its config.mk"
                            .format(_ROOT))


def build_configs(configs):
    """The CONFIGS a simulator or runtime build compiles with, and keys its
    stamp and its directory on, for a case's `configs`: merged as the test
    Makefiles merge them (gen_config.merge_configs), then the flags the build
    reads in one order (sim_defines.build_configs, the function the builds'
    vx_sim_configs runs). Memoized per configs string."""
    if configs not in _BUILD_CONFIGS:
        import gen_config
        import sim_defines
        home = _source_root()
        if not _VX_CONFIG:
            _VX_CONFIG.append(gen_config._load_config(os.path.join(home, "VX_config.toml")))
        cfg = _VX_CONFIG[0]
        merged = gen_config.merge_configs(None, configs, cfg.enums, gen_config.bool_knobs(cfg))
        _BUILD_CONFIGS[configs] = sim_defines.build_configs(merged, home)
    return _BUILD_CONFIGS[configs]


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


# A swept knob that is also a shape dimension: its case carries the value in
# its shape too, so blackbox.sh's flag and the configs agree.
_SWEEP_SHAPE = {"VX_CFG_NUM_CLUSTERS": "clusters", "VX_CFG_NUM_CORES": "cores",
                "VX_CFG_NUM_WARPS": "warps", "VX_CFG_NUM_THREADS": "threads"}


def _sweep_tag(knob):
    """The id suffix letter of a swept knob: the first letter of its last
    word (VX_CFG_NUM_RV_REGS -> r, VX_CFG_NUM_WARPS -> w)."""
    return knob.rsplit("_", 1)[-1][0].lower()


def _expand_sweep(entry):
    """Expand `sweep: {KNOB: [v, ...], ...}` into one entry per point of the
    knobs' cartesian product, in the order the map lists them.

    Each point adds -DKNOB=v for every knob to the entry's configs (`configs`
    or, without one, `configs+`), sets the shape of a knob that is a shape
    dimension (_SWEEP_SHAPE), and appends -<tag><v> per knob to the id
    (`kernel-regs` -> `kernel-regs-r64-w16`). An entry without `sweep` is
    left alone.
    """
    sweep = entry.get("sweep")
    if sweep is None:
        return [entry]
    if not isinstance(sweep, dict) or not sweep:
        raise ValueError("{}: sweep must be a map of VX_CFG_ knob -> list of values".format(entry.get("id")))
    for knob, values in sweep.items():
        if not knob.startswith("VX_CFG_") or not isinstance(values, list) or not values:
            raise ValueError("{}: sweep {!r} must be a VX_CFG_ knob with a non-empty "
                             "list of values".format(entry.get("id"), knob))
        for v in values:
            # a YAML bool would become -DKNOB=True; a knob value is an integer
            # or a plain token
            if isinstance(v, bool) or not isinstance(v, (int, str)):
                raise ValueError("{}: sweep {!r} value {!r} must be an integer or a "
                                 "string".format(entry.get("id"), knob, v))
    tags = [_sweep_tag(k) for k in sweep]
    if len(set(tags)) != len(tags):
        raise ValueError("{}: swept knobs {} share an id letter".format(entry.get("id"), sorted(sweep)))
    points = [[]]
    for knob, values in sweep.items():
        points = [p + [(knob, v)] for p in points for v in values]
    expanded = []
    for point in points:
        variant = copy.deepcopy(entry)
        del variant["sweep"]
        defs = " ".join("-D{}={}".format(k, v) for k, v in point)
        key = "configs" if "configs" in variant else "configs+"
        variant[key] = (variant.get(key, "") + " " + defs).strip()
        for knob, v in point:
            if knob in _SWEEP_SHAPE:
                variant.setdefault("shape", {})[_SWEEP_SHAPE[knob]] = v
        variant["id"] = entry["id"] + "".join("-{}{}".format(_sweep_tag(k), v) for k, v in point)
        expanded.append(variant)
    return expanded


def lint_config_knobs(cases, root):
    """Every -DVX_CFG_* a case sets names a knob of VX_config.toml, no -D names a
    knob without its VX_CFG_ prefix, and none turns a boolean off with a value.

    gen_config.py rejects such a build; the lint names the case before any
    build, by the same rules (gen_config.unknown_knobs, unprefixed_knobs,
    valued_bool_flags). The synthesis builds' flags are ci/config_lint.py's.
    """
    import gen_config
    cfg = gen_config._load_config(os.path.join(root, "VX_config.toml"))
    errors = []
    for c in cases:
        configs = _subst(c.configs, c.xlens[0])
        defs = gen_config._parse_defines(configs.split())
        for knob in gen_config.unknown_knobs(cfg, defs):
            errors.append("{}: configs set {}, which VX_config.toml does not define "
                          "(renamed or removed?)".format(c.id, knob))
        for name in gen_config.unprefixed_knobs(cfg, defs):
            errors.append("{}: configs set {}, a knob without its VX_CFG_ prefix "
                          "(use -DVX_CFG_{})".format(c.id, name, name))
        for flag in gen_config.valued_bool_flags(cfg, defs):
            errors.append("{}: configs set {}".format(c.id, flag))
    return errors


_PROFILES_CATEGORY = "profiles"


def lint_profiles(cases, root):
    """The profiles category holds one case per profiles/<name>.json, named
    after it, at the XLEN the profile models (32 when it names none), so a
    profile added without a case cannot go unbuilt."""
    import gen_config
    names = sorted(os.path.basename(p)[:-len(".json")]
                   for p in glob.glob(os.path.join(root, "profiles", "*.json")))
    errors, seen = [], set()
    for c in cases:
        if c.category != _PROFILES_CATEGORY:
            continue
        name = c.id.split(":")[1]
        seen.add(name)
        if c.env.get("PROFILE") != name:
            errors.append("{}: env PROFILE must name its profile, {!r}".format(c.id, name))
        if name not in names:
            errors.append("{}: no profiles/{}.json".format(c.id, name))
            continue
        want = gen_config.load_profile(name, os.path.join(root, "profiles")).xlen or 32
        if c.xlens != [want]:
            errors.append("{}: xlen {} but the profile models {}".format(c.id, c.xlens, want))
    for name in names:
        if name not in seen:
            errors.append("profiles/{}.json has no case in ci/testcases/{}.yaml".format(
                name, _PROFILES_CATEGORY))
    return errors


def load_category(path):
    """Expand one testcases YAML file into concrete cases."""
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    category = doc["category"]
    defaults = doc.get("defaults", {})
    suite = os.path.basename(path)[:-len(".yaml")]
    cases = []
    raws = []
    for raw in doc.get("tests", []):
        for entry in (e for swept in _expand_sweep(raw) for e in _expand_threads(swept)):
            # via:script cases may be driverless (host/synthesis); everything else
            # has a driver or a drivers list. A check: case is never driver-expanded
            # — it is one case pinned to rtlsim that runs both drivers itself.
            if entry.get("check", defaults.get("check")):
                drivers = ["rtlsim"]
            else:
                drivers = entry.get("drivers") or ([entry["driver"]] if "driver" in entry else [None])
            for driver in drivers:
                cases.append(Spec(category, entry, driver, defaults, suite))
    source = os.path.relpath(path, os.path.dirname(os.path.dirname(TESTCASES_DIR)))
    for c in cases:
        c.source = source
    return cases


def _reject_rtl_xrt_duplicates(cases):
    """One RTL-executing driver per functional point. xrtsim wraps the same
    verilated core in the AFU shell and the host driver stack, so its coverage
    strictly contains rtlsim's: authoring the same (app, configs, shape, args)
    point on both buys runtime, not coverage. Suites that need the integration
    layer author the xrt leg; the cheap breadth sweep authors rtlsim. Checks
    are exempt -- sim_gate pins rtlsim as the cycle-truth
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


def execute(argv, env_extra=None, cwd=None, timeout=None):
    """Run argv with CONFIGS et al. merged into the environment; return exit code
    (None if it outlived `timeout` seconds and was killed)."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    # The case runs in its own session so a timeout takes down everything it
    # started (blackbox.sh -> make -> the simulator), not only the shell.
    proc = subprocess.Popen(argv, env=env, cwd=cwd, start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return None


def execute_capture(argv, env_extra=None, cwd=None, timeout=None):
    """Like execute(), but also return the combined stdout/stderr text. Output
    is still echoed line-by-line so CI logs keep the full run. With `timeout`,
    the run gets its own session as in execute(), and the exit code is None if
    it outlived `timeout` seconds and was killed."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace",
                            start_new_session=bool(timeout))
    expired = []
    timer = None
    if timeout:
        def kill():
            expired.append(True)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        timer = threading.Timer(timeout, kill)
        timer.start()
    lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
    proc.stdout.close()
    rc = proc.wait()
    if timer is not None:
        timer.cancel()
    return (None if expired else rc), "".join(lines)


# --------------------------------------------------------------------------- #
# Planner CLI — lint / matrix / select. Reads the same data the harness runs,
# but needs no pytest or build env, so the ci.yml plan job can call it.
# --------------------------------------------------------------------------- #

# A pull request and a push plan their drivers from the diff alone, at the
# smoke tier: each changed file plans what the rows below give it, a file
# under _NO_TEST nothing, and a file no row names every driver and every case
# (fail-safe). Every row whose prefix a file starts with applies. A row gives
# driver markers and triggers (the names `matrix --drivers` selects cells by),
# SIM_GATE for every sim_gate suite whole on both engines (their parity
# compares them), `rtl` for the logic gate, `profile` for every hardware
# profile's SimX build, each path-scaled to the cases the diff reaches
# (path_selected). Whatever the rows give, a case whose touches or own paths
# the diff reaches is planned on its own driver (_reached); a row of no
# markers plans those cases alone. A build file runs every smoke case of
# simx and rtlsim, the sim_gate suites among them, and the harness every case
# runs through every smoke case (_reaches_every_case). The third field marks an RTL input: what
# of rtl-lint a diff needs (lint_scope).
SIM_GATE = "sim_gate"
_RTL = ("rtlsim", "rtl", SIM_GATE)
_CONFIG = ("simx", "rtlsim", "rtl", SIM_GATE, "profile")
_CASES = ()
_PATH_ROWS = [
    # The RTL: its simulator, the logic gate and the sim_gate suites. The AFU
    # and the display are the host surfaces of the xrt, opae and kria shells.
    ("hw/rtl/afu/", _RTL + ("xrt", "opae", "kria"), True),
    ("hw/rtl/display/", _RTL + ("kria",), True),
    ("hw/rtl/", _RTL, True),
    ("hw/dpi/", _RTL, True),
    ("sim/rtlsim/", _RTL, True),
    ("third_party/cvfpu/", _RTL, True),
    ("hw/scripts/", _RTL, True),
    ("sim/xrtsim/", ("xrt", "kria"), True),
    ("sim/kriasim/", ("kria",), True),
    ("sim/common/video_sink", ("kria",), True),
    ("sim/opaesim/", ("opae",), True),
    ("vortex_opae.toml", ("opae",), True),
    # The RTL engines' build rules and the Verilator flags every driver build
    # takes (and a build file besides).
    ("sim/engine.mk", ("rtlsim", "xrt", "opae"), True),
    ("sim/common.mk", ("rtlsim", "xrt", "opae"), True),
    # The fsim engine CI runs rtlsim on (VX_SIM_TOOL).
    ("sim/foldsim/", ("rtlsim", SIM_GATE), False),
    # The SimX model, and every hardware profile built on it.
    ("sim/simx/", ("simx", SIM_GATE, "profile"), False),
    # What both models are built from.
    ("sim/common/", ("simx", "rtlsim", SIM_GATE), False),
    # The configuration regenerates both models' parameters.
    ("VX_config.toml", _CONFIG, True),
    ("VX_types.toml", _CONFIG, True),
    ("profiles/", _CONFIG, True),
    # The software the cases run: both engines, on the cases it reaches; a
    # sim_gate suite when a case of it is reached (_gate_ok).
    ("sw/", ("simx", "rtlsim"), False),
    ("tests/", ("simx", "rtlsim"), False),
    # The logic gate's DUT wrappers, flows and baselines.
    ("hw/syn/", ("rtl",), False),
    ("hw/unittest/", ("rtl",), False),
    ("ci/synth_gate.py", ("rtl",), False),
    ("ci/logic_gate.py", ("rtl",), False),
    ("ci/baselines/synthesis/beacon/", ("rtl",), False),
    ("ci/baselines/synthesis/beacon_asic/", ("rtl",), False),
    ("ci/baselines/sim_gate/", (SIM_GATE,), False),
    # A catalog file, the planner, the workflows and the scripts with unit
    # tests of their own: the cases that name them.
    ("ci/testcases/", _CASES, False),
    (".github/workflows/", _CASES, False),
    ("ci/test_", _CASES, False),
    ("ci/runtimes.json", _CASES, False),
    ("ci/wall_budget.py", _CASES, False),
    ("ci/schedules.py", _CASES, False),
    ("ci/schedule_dispatch.sh", _CASES, False),
    ("ci/cache_store.py", _CASES, False),
    ("ci/run_deadline.py", _CASES, False),
    ("ci/last_green.py", _CASES, False),
    ("ci/last_report.py", _CASES, False),
    ("ci/record_runtimes.py", _CASES, False),
    ("ci/smoke_budget.py", _CASES, False),
    ("ci/change_impact.py", _CASES, False),
    ("ci/gate_ledger.py", _CASES, False),
    ("ci/asic_gate.py", _CASES, False),
    ("ci/fpga_image_gate.py", _CASES, False),
    ("ci/fpga_gate_dispatch.sh", _CASES, False),
    ("ci/decl_before_use.py", _CASES, False),
]

# Files no test reads: a diff of only these plans no test cell (ci.yml's
# boundaries job still runs). An allowlist: anything else is planned. The
# FPGA and ASIC gates' baselines are read by their own workflows alone.
_NO_TEST_PREFIXES = ("docs/", "LICENSE", "miscs/apptainer/", "ci/baselines/synthesis/yosys/",
                     "ci/baselines/fpga_image/")
_NO_TEST_SUFFIXES = (".md", ".png", ".svg", ".jpg", ".jpeg", ".gif", ".pdf")

# Build files: every smoke case of simx and rtlsim, with no path scaling.
_BUILD_FILES = ("Makefile.in", "configure", "config.mk.in", "VERSION", "ci/regression.sh.in",
                ".github/workflows/ci.yml")
_BUILD_PREFIXES = ("ci/toolchain", ".github/actions/")
# Make files a row plans on its own: the logic gate's flows.
_BUILD_EXEMPT = ("hw/syn/", "hw/unittest/")


def _no_test(f):
    return f.startswith(_NO_TEST_PREFIXES) or f.endswith(_NO_TEST_SUFFIXES)


def _build_file(f):
    """A file every build reads: the top-level and the drivers' Makefiles and
    make includes, configure, the toolchain installers and pin, the workflow
    and action that build and run every cell. A test app's
    own Makefile (tests/<suite>/<app>/Makefile) is not: path-scaling keeps
    its cases (own_paths)."""
    if f in _BUILD_FILES or f.startswith(_BUILD_PREFIXES) or re.fullmatch(r"ci/\w+_install\.sh\.in", f):
        return True
    if os.path.basename(f) != "Makefile" and not f.endswith(".mk"):
        return False
    if f.startswith(_BUILD_EXEMPT):
        return False
    return not (f.startswith("tests/") and f.count("/") >= 3 and os.path.basename(f) == "Makefile")


def path_rows(f):
    """[(markers, rtl input)] of the rows naming the file `f`."""
    return [(tuple(driver_marker(d) for d in drvs), rtl) for prefix, drvs, rtl in _PATH_ROWS
            if f.startswith(prefix)]


def _reaches_every_case(changed):
    """Whether the diff reaches every case it plans: a build file, the
    harness, or a file no row names."""
    return _reaches_every(tuple(changed))


@functools.lru_cache(maxsize=None)
def _reaches_every(changed):
    return any(f in HARNESS_PATHS or _build_file(f) or (not _no_test(f) and not path_rows(f))
               for f in changed)


def drivers_for_changes(changed):
    """The driver markers and triggers the files `changed` plan (SIM_GATE
    among them), or None for every driver: the harness, a file no row names."""
    out = _drivers_of(tuple(changed))
    return None if out is None else set(out)


@functools.lru_cache(maxsize=None)
def _drivers_of(changed):
    out = set()
    for f in changed:
        if _no_test(f):
            continue
        rows = path_rows(f)
        if f in HARNESS_PATHS or not (rows or _build_file(f)):
            return None
        if _build_file(f):
            out.update(("simx", "rtlsim", SIM_GATE))
        for markers, _ in rows:
            out.update(markers)
    return frozenset(out)


def _toolchain_rev(ref):
    """VERSION's TOOLCHAIN_REV at `ref`, or None if git cannot read it."""
    out = subprocess.run(["git", "show", ref + ":VERSION"], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    revs = [line.split("=", 1)[1].strip() for line in out.stdout.splitlines()
            if line.startswith("TOOLCHAIN_REV=")]
    return revs[0] if revs else None


def _changed_files(ref):
    """Files changed vs `ref`, or None if the diff is indeterminate (bad/zero
    base, missing history) — callers treat None as 'fall back to full coverage'.
    A new toolchain (VERSION's TOOLCHAIN_REV) is indeterminate too: it rebuilds
    every driver's sims and kernels. Another change to VERSION is not."""
    out = subprocess.run(["git", "diff", "--name-only", ref + "...HEAD"],
                         capture_output=True, text=True)
    base = ref
    if out.returncode != 0:  # fall back to a two-dot diff if no merge base
        out = subprocess.run(["git", "diff", "--name-only", ref],
                             capture_output=True, text=True)
    else:
        mb = subprocess.run(["git", "merge-base", ref, "HEAD"], capture_output=True, text=True)
        base = mb.stdout.strip() if mb.returncode == 0 else ref
    if out.returncode != 0:
        return None
    changed = [line for line in out.stdout.splitlines() if line]
    if "VERSION" in changed:
        old = _toolchain_rev(base)
        if old is None or old != _toolchain_rev("HEAD"):
            return None
    return changed


def _touched(case, changed):
    return any(f.startswith(prefix) for prefix in case.touches for f in changed)


# What every case runs through: a change to it reaches every case, whatever
# the case's touches.
HARNESS_PATHS = ("ci/testcase.py", "ci/conftest.py", "ci/test_runner.py", "ci/blackbox.sh",
                 "ci/sim_baseline.py", "ci/gate_report.py")


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUN_SCRIPT = re.compile(r"[\w./-]+\.(?:py|sh)\b")


def own_paths(case):
    """The repository paths a case is built or run from, whatever its
    touches: its catalog file, the directory whose Makefile builds it (an
    app's, a make-run case's; ending in /) and the scripts its run names."""
    own = [getattr(case, "source", None)]
    if getattr(case, "via", "script") != "script":
        d = _app_dir(case, _ROOT)
        rel = os.path.relpath(d, _ROOT) if d else "."
        if rel != ".":
            own.append(rel + "/")
    own += [os.path.normpath(t) for t in _RUN_SCRIPT.findall(getattr(case, "run", "") or "")
            if os.path.isfile(os.path.join(_ROOT, t))]
    return [p for p in own if p]


def path_selected(case, changed):
    """Path-scaling: whether the diff `changed` (None: indeterminate) keeps
    `case`. Only a case that declares `touches` is subject to it; one with
    none has no path opinion and always runs, as does every case when the diff
    is indeterminate or reaches every case (a build file, the harness, a file
    no row names: _reaches_every_case). A change to the case's own sources
    (own_paths) counts as touched."""
    if changed is None or not case.touches:
        return True
    return _reaches_every_case(changed) or _reached(case, changed)


def _reached(case, changed):
    """Whether the diff `changed` reaches `case` itself: its touches or its
    own sources (own_paths). Such a case is planned on its own driver
    whatever the rows plan."""
    own = own_paths(case)
    return _touched(case, changed) or any(f == p or (p.endswith("/") and f.startswith(p))
                                          for p in own for f in changed)


def _gate_suite(case):
    return case.category in SIM_GATE_SUITES + (SIM_GATE_VARIANTS,)


def _driver_ok(case, drivers):
    """Whether a run of `drivers` (None: every driver) plans `case`. A triggered
    case is planned with its trigger's driver, or by name; a driverless case
    without one runs in its category's host cell, planned by the name `host`.
    SIM_GATE plans every sim_gate suite's cases on both engines."""
    if drivers is None:
        return True
    if SIM_GATE in drivers and _gate_suite(case) and case.marker_driver in ("simx", "rtlsim"):
        return True
    if case.trigger:
        return case.trigger in drivers or TRIGGERS.get(case.trigger) in drivers
    return (case.marker_driver or "host") in drivers


def _tier_ok(case, tiers):
    """Whether a run of `tiers` (None: every tier) plans `case`. An opt-in tier
    is never swept in by the "everything" default: it needs hardware or a
    licensed tool a hosted runner lacks."""
    if case.tier in OPT_IN_TIERS and not (tiers and case.tier in tiers):
        return False
    return not tiers or case.tier in tiers


def _gate_forced(changed):
    """Whether the diff (None: indeterminate) plans every sim_gate suite."""
    if changed is None:
        return True
    drivers = drivers_for_changes(changed)
    return drivers is None or SIM_GATE in drivers


def _gate_ok(case, gate_changed):
    """A sim_gate suite runs when the diff touches its cases (each suite's
    `touches` names the shared code too, so a change to it runs them all) or
    their catalog file, and whole when a row plans SIM_GATE; an indeterminate
    diff (None) runs every suite."""
    return (not _gate_suite(case) or _gate_forced(gate_changed) or _touched(case, gate_changed)
            or case.source in gate_changed)


def _scaled_out(case, changed):
    """Whether path-scaling drops `case`: a suite SIM_GATE plans runs whole."""
    return not path_selected(case, changed) and not (_gate_suite(case) and _gate_forced(changed))


def _filter(cases, args):
    """The cases a run plans from one diff. With --drivers-from-diff (a pull
    request) the diff plans the drivers too (drivers_for_changes)."""
    drivers = set(args.drivers.split(",")) if getattr(args, "drivers", None) else None
    tiers = set(args.tier.split(",")) if getattr(args, "tier", None) else None
    changed = _changed_files(args.changed_from) if getattr(args, "changed_from", None) else None
    gate_ref = getattr(args, "gate_changed_from", None)
    gate_changed = _changed_files(gate_ref) if gate_ref and set(gate_ref) - set("0") else None
    if getattr(args, "drivers_from_diff", False):
        drivers = None if changed is None else drivers_for_changes(changed)
    from_diff = getattr(args, "drivers_from_diff", False) and changed is not None
    out = []
    for c in cases:
        if not _tier_ok(c, tiers):
            continue
        if not (_driver_ok(c, drivers) or (from_diff and _reached(c, changed))):
            continue
        if _scaled_out(c, changed):
            continue
        if not _gate_ok(c, gate_changed):
            continue
        out.append(c)
    return out


# --------------------------------------------------------------------------- #
# Per-cell bases. A push plans each cell from the newest commit where that
# cell passed (ci/last_green.py), not from the newest commit where the whole
# run passed: one red cell then re-runs itself, and leaves the others planned
# from their own passes. A cell is keyed `category/driver/xlen` (a packed job
# carries several, a sharded cell's shards one); rtl-lint's are
# `rtl-lint/<xlen>` (every lint job of that XLEN passed) and
# `rtl-lint/<xlen>/<i>of<n>` (one shard of a full lint).
# --------------------------------------------------------------------------- #

# The XLENs and the shards per XLEN of a full rtl-lint (ci.yml's rtl-lint job).
LINT_XLENS = (32, 64)
LINT_SHARDS = 2


def cell_key(category, driver, xlen):
    return "{}/{}/{}".format(category, driver, xlen)


def lint_key(xlen, shard=None, shards=None):
    return "rtl-lint/{}".format(xlen) + ("/{}of{}".format(shard, shards) if shard else "")


def cell_keys(cases, tiers=None):
    """Every key a plan of `tiers` (None: every tier) can read a base for:
    each cell it plans, and every rtl-lint key."""
    keys = {cell_key(cell_name(c), c.marker_driver or "host", x)
            for c in cases if _tier_ok(c, tiers) for x in c.xlens}
    for x in LINT_XLENS:
        keys.add(lint_key(x))
        keys.update(lint_key(x, i, LINT_SHARDS) for i in range(1, LINT_SHARDS + 1))
    return sorted(keys)


class CellBases:
    """{key: the newest commit where it passed}, as ci/last_green.py prints it.
    `changes(key)` is the files changed since that commit, or None when the
    key has none or the diff is indeterminate: the caller then plans the cell
    as for an indeterminate diff."""

    def __init__(self, bases, red=()):
        self.bases = {k: v for k, v in bases.items() if v and set(v) - set("0")}
        self.red = set(red)
        self._diffs = {}

    @classmethod
    def load(cls, path, red_path=None):
        """The bases at `path`, and the red keys at `red_path`
        (last_green.py --red)."""
        def read(p, kind):
            try:
                with open(p) as fh:
                    data = json.load(fh)
            except (OSError, ValueError, TypeError):
                return kind()
            return data if isinstance(data, kind) else kind()
        return cls(read(path, dict), read(red_path, list) if red_path else ())

    def base(self, key):
        return self.bases.get(key)

    def changes(self, key):
        sha = self.base(key)
        if sha is None:
            return None
        if sha not in self._diffs:
            self._diffs[sha] = _changed_files(sha)
        return self._diffs[sha]


def cell_planned(case, drivers, changed, red=False):
    """Whether a push plans `case` in a cell whose base diff is `changed`
    (None: indeterminate). `drivers` are planned whatever the diff (a push
    plans none); the diff adds the drivers it plans (drivers_for_changes),
    the sim_gate suites it plans or touches, the cases whose touches it
    reaches (path_selected), and on its own driver a case it reaches
    (_reached). A red cell runs whole, whatever its diff, until it passes. An
    indeterminate diff, or a file no row names, plans every driver, every
    suite and every case."""
    if changed is None or red:
        return True
    diff = drivers_for_changes(changed)
    planned = None if diff is None else set(drivers or ()) | diff
    return ((_driver_ok(case, planned) or _reached(case, changed)) and _gate_ok(case, changed)
            and not _scaled_out(case, changed))


def _cell_changes(args):
    """key -> the diff path-scaling narrows a cell by (None: none): its own
    base's with --cell-bases, but for a red cell, else --changed-from's."""
    path = getattr(args, "cell_bases", None)
    if path:
        bases = CellBases.load(path, getattr(args, "cell_red", None))
        return lambda key: None if cell_key(*key) in bases.red else bases.changes(cell_key(*key))
    ref = getattr(args, "changed_from", None)
    changed = _changed_files(ref) if ref and set(ref) - set("0") else None
    return lambda key: changed


def _cell_plan(cases, args):
    """[(case, xlen)] a run plans. With --cell-bases each (case, xlen) is
    planned from its own cell's base (cell_planned); else from the event's
    single diff (_filter)."""
    path = getattr(args, "cell_bases", None)
    if not path:
        return [(c, x) for c in _filter(cases, args) for x in c.xlens]
    bases = CellBases.load(path, getattr(args, "cell_red", None))
    drivers = set(args.drivers.split(",")) if getattr(args, "drivers", None) else set()
    tiers = _tiers(getattr(args, "tier", None) or "")
    out, why = [], {}
    for c in cases:
        if not _tier_ok(c, tiers):
            continue
        for x in c.xlens:
            key = cell_key(cell_name(c), c.marker_driver or "host", x)
            changed = bases.changes(key)
            if cell_planned(c, drivers, changed, key in bases.red):
                out.append((c, x))
                if not _driver_ok(c, drivers) or c.category in SIM_GATE_SUITES + (SIM_GATE_VARIANTS,):
                    why[key] = ("no passing run" if changed is None
                                else "changes since {}".format(bases.base(key)[:9]))
    for key in sorted(why):
        sys.stderr.write("cell {}: {}\n".format(key, why[key]))
    return out


def case_timeout(case, xlen):
    """Seconds after which a run of `case` is killed, or None for no limit: the
    case's own `timeout` (or VX_CI_CASE_TIMEOUT), else, with
    VX_CI_CASE_TIMEOUT_FACTOR set, that multiple of the wall time CI recorded
    for the case (ci/runtimes.json, else its est_s) plus its sim group's build,
    which the case may be the one to pay, and no less than
    VX_CI_CASE_TIMEOUT_MIN (default 1800 s), so a hang fails its case, not the
    job. A case with neither a recorded time nor an est_s has no limit but the
    job's: nothing bounds its runtime, and a floor under it fails it on every
    run."""
    if case.timeout:
        return case.timeout
    factor = float(os.environ.get("VX_CI_CASE_TIMEOUT_FACTOR", "0") or 0)
    if not factor:
        return None
    base = load_runtimes(xlen).get(case.id) or case.est_s.get(int(xlen), 0)
    if not base:
        return None
    group, build, _, _ = _recorded_costs(xlen)
    base += build.get(group.get(case.id), 0)
    floor = int(os.environ.get("VX_CI_CASE_TIMEOUT_MIN", "1800") or 1800)
    if builds_engine(case):
        floor += COLD_BUILD_S
    return max(floor, int(factor * base))


# What a case that builds an RTL engine's model may spend compiling it cold, on
# top of the floor. fsim's class store holds what a finished build compiled, but
# a build killed part way keeps nothing; Verilator keeps nothing between runs.
# A floor under the cold build fails the case on every run. A hosted runner
# compiled a 32-thread core on fsim cold in 1411 s (gfx_tex) and 2050 s
# (occupancy, 4 cores); sgemm_tcu_sp at 32 threads and int4 was killed at
# 1800 s and takes 2175 s on 12 cores. Verilator compiled sgemm_tcu-nt64's
# 64-thread core in about 2000 s (8 threads).
COLD_BUILD_S = 2400


def builds_engine(case):
    """Whether a run of `case` builds a driver on an RTL engine (fsim or
    Verilator)."""
    legs = case.legs if case.check else [case.driver or ""]
    return any(split_leg(leg)[0] in ENGINE_DRIVERS for leg in legs)


def load_runtimes(xlen):
    try:
        with open(RUNTIMES_FILE) as fh:
            return json.load(fh).get(str(xlen), {})
    except OSError:
        return {}


_ESTIMATES = {}


def case_estimates(xlen):
    """{case id: est_s} of the catalog's cases that set est_s for `xlen`."""
    x = int(xlen)
    if x not in _ESTIMATES:
        _ESTIMATES[x] = {c.id: c.est_s[x] for c in load_all() if x in c.est_s}
    return _ESTIMATES[x]


def cell_name(case):
    """The matrix cell a case runs in: its category's. A sim_gate case lives in
    a suite file (lint), so each suite is its own cell."""
    return case.category


_INDEX = {}


def _case_index():
    """{case id: Spec} of the catalog."""
    if not _INDEX:
        for c in load_all():
            _INDEX.setdefault(c.id, c)
    return _INDEX


def shard_budget(case_ids):
    """The per-shard budget, sim builds included, of the cell `case_ids` make up."""
    return SHARD_BUDGET_S


def sim_group(case_id, xlen):
    """The cases of one cell that compile one sim. A shard runs them back to
    back (conftest), so it builds that sim once, in the first of them it runs."""
    case = _case_index().get(case_id)
    sig = case.sim_signature(xlen) if case else None
    if sig is None:
        return ("#", case_id)
    return (cell_name(case), case.marker_driver, sig)


def load_builds(xlen):
    """{case id: seconds}: the sim build a case paid in its recorded run, which
    ci/record_runtimes.py holds apart from the case's own time; on a cold plan
    (PLAN_BUILDS) the one it paid in its last cold run, where there was one."""
    try:
        with open(RUNTIMES_FILE) as fh:
            table = json.load(fh)
    except OSError:
        return {}
    builds = dict(table.get("build", {}).get(str(xlen), {}))
    if PLAN_BUILDS == "cold":
        builds.update(table.get("build_cold", {}).get(str(xlen), {}))
    return builds


_RECORDED = {}


def _recorded_costs(xlen):
    """What `xlen` records, by sim group: ({case id: group}, {group: build s},
    {group: build s of a time that holds it}, {case id: run s}).

    A group's build is the longest its cases paid. A case recorded with its
    build left in its time (no record says which case paid it) holds the build
    in its run: a group of such cases weighs right as one piece. A piece cut
    from it is charged the group's top-decile time over its median, since the
    cases that paid the build, one per shard the group ran in, are its longest."""
    key = (RUNTIMES_FILE, int(xlen), PLAN_BUILDS)
    if key not in _RECORDED:
        times, paid = load_runtimes(xlen), load_builds(xlen)
        groups = {}
        for i in times:
            if i in _case_index():
                groups.setdefault(sim_group(i, xlen), []).append(i)
        group, build, held = {}, {}, {}
        for g, ids in groups.items():
            group.update(dict.fromkeys(ids, g))
            if any(i in paid for i in ids):
                build[g] = max(paid.get(i, 0) for i in ids)
            elif len(ids) > 1:
                t = [times[i] for i in ids]
                held[g] = statistics.quantiles(t, n=10, method="inclusive")[-1] - statistics.median(t)
        _RECORDED[key] = group, build, held, {i: times[i] for i in group}
    return _RECORDED[key]


def case_costs(case_ids, xlen):
    """({case id: run s}, {case id: sim group}, {group: build s},
    {group: build s of each piece cut from it}): what the planner weighs a
    cell's cases with (_recorded_costs).

    A case with no time on this xlen takes its est_s, else its time on the
    other xlen, else DEFAULT_CASE_S. A group this xlen records no build for takes the one
    the other xlen records for its cases' group.
    """
    x = int(xlen)
    other = {32: 64, 64: 32}.get(x)
    _, build, held, run = _recorded_costs(x)
    ogroup, obuild, _, orun = _recorded_costs(other) if other else ({}, {}, {}, {})
    est = case_estimates(x)
    runs, groups, builds, cuts = {}, {}, {}, {}
    for i in case_ids:
        runs[i] = next(v for v in (run.get(i), est.get(i), orun.get(i), DEFAULT_CASE_S)
                       if v is not None)
        g = groups[i] = sim_group(i, x)
        builds[g] = build[g] if g in build else \
            max(builds.get(g, 0), obuild.get(ogroup.get(i), 0))
        if g not in build and ogroup.get(i) not in obuild and i not in run and i not in orun:
            builds[g] = max(builds[g], _default_build(x, i.rpartition(":")[2]))
        cuts[g] = max(builds[g], held.get(g, 0))
    return runs, groups, builds, cuts


_DEFAULT_BUILD = {}


def _default_build(xlen, driver):
    """The build of a sim no run has measured, for a case no run has timed:
    the upper quartile of the builds `xlen` records for `driver`'s cases (at
    PLAN_BUILDS), 0 with fewer than 4 recorded. Such a case would otherwise
    plan its build as free, where an RTL engine's build can take an hour."""
    key = (RUNTIMES_FILE, int(xlen), PLAN_BUILDS, driver)
    if key not in _DEFAULT_BUILD:
        paid = [b for i, b in load_builds(xlen).items() if i.rpartition(":")[2] == driver and b]
        _DEFAULT_BUILD[key] = statistics.quantiles(paid, n=4)[-1] if len(paid) >= 4 else 0
    return _DEFAULT_BUILD[key]


def _lpt(weight, bins):
    """Longest first onto the least-loaded bin, ties broken on key and bin
    index: ({key: 0-based bin}, [load of each bin])."""
    load = [0.0] * bins
    where = {}
    for k in sorted(weight, key=lambda k: (-weight[k], k)):
        b = min(range(bins), key=lambda s: (load[s], s))
        where[k] = b
        load[b] += weight[k]
    return where, load


def shard_plan(case_ids, xlen, shards=None):
    """Split a cell's cases into shards balanced on their recorded runtimes
    (case_costs).

    A shard compiles each sim once, so the cases that share one are kept
    together and the build is weighed once per shard they run in: a group over
    the cell's budget (shard_budget) is cut into the fewest pieces that fit it,
    each carrying the build. Pieces are placed longest first onto the
    least-loaded shard (_lpt), so the planner and every shard derive the same
    split from the same ids. Unless `shards` is given, the count is the fewest
    whose heaviest shard fits the budget (or holds a single piece).
    Returns (shards, {case id: 0-based shard}).
    """
    if not case_ids:
        return 1, {}
    run, group, build, cut = case_costs(case_ids, xlen)
    budget, run_budget = shard_budget(case_ids), SHARD_RUN_BUDGET_S
    members = {}
    for i in sorted(case_ids):
        members.setdefault(group[i], []).append(i)
    pieces, cost, runs = {}, {}, {}
    for g, ids in members.items():
        # A piece holds at least the group's longest case, so the budgets
        # stretch to it: past them a group would split into one piece per
        # case, each paying the build again.
        top = max(run[i] for i in ids)
        n, b = 1, build[g]
        while True:
            where, load = _lpt({i: run[i] for i in ids}, n)
            if n >= len(ids) or (b + max(load) <= max(budget, cut[g] + top)
                                 and max(load) <= max(run_budget, top)):
                break
            n, b = n + 1, cut[g]
        for k in range(n):
            piece = [i for i in ids if where[i] == k]
            if piece:
                pieces[piece[0]], cost[piece[0]], runs[piece[0]] = piece, b + load[k], load[k]
    # A piece does not split further, so no more shards than pieces.
    n = shards or min(len(cost), max(1, math.ceil(sum(cost.values()) / budget),
                                     math.ceil(sum(runs.values()) / run_budget)))
    while True:
        where, load = _lpt(cost, n)
        run_load = [sum(runs[k] for k in where if where[k] == s) for s in range(n)]
        if shards or n >= len(cost) or (max(load) <= max(budget, max(cost.values()))
                                        and max(run_load) <= max(run_budget, max(runs.values()))):
            break
        n += 1
    return n, {i: where[k] for k, p in pieces.items() for i in p}


def _tiers(tier):
    """The tiers a `--tier` list names, or None for every tier (an empty list)."""
    return set(tier.split(",")) if tier else None


def in_cell_tiers(case, tiers):
    """Whether a cell planned for `tiers` (None: every tier) runs `case`. An
    opt-in tier runs only where the list names it; the matrix never plans one."""
    if tiers is None:
        return case.tier not in OPT_IN_TIERS
    return case.tier in tiers


def cell_expr(name, driver, tiers=None):
    """The pytest -m expression a matrix cell runs.

    `name` is a category, or several joined by '+' (a packed cell: the small
    cells of one driver and xlen in one job, _pack). A host cell holds a
    category's driverless cases only: its driver cases run in their own
    driver's cell, and without the exclusion a host cell re-ran all of them. A
    cell runs only the cases of the tiers it was planned for (`tiers`, None for
    every tier), so a smoke run does not run the full and nightly cases of the
    categories it plans. An opt-in tier's cases are never planned into a cell,
    and naming the category opts them in at collection, so the cell excludes
    them.
    """
    names = name.split("+")
    expr = names[0] if len(names) == 1 else "({})".format(" or ".join(names))
    if driver == "host":
        expr += " and not ({})".format(" or ".join(DRIVER_MARKERS))
    else:
        expr += " and " + driver
    # Only tiers some case uses are registered markers (--strict-markers).
    used = {c.tier for c in load_all()}
    if tiers is not None:
        named = sorted(tiers & used)
        expr += " and ({})".format(" or ".join(named)) if named else " and not ({})".format(
            " or ".join(sorted(used)))
    for tier in sorted((OPT_IN_TIERS & used) - (tiers or set())):
        expr += " and not " + tier
    return expr


def _pack(cells, cost):
    """Pack the small cells of one driver and xlen into shared jobs.

    `cells`: the planned cells, `cost`: {(category, driver, xlen): planned
    seconds} of the single-shard ones. A cell planned under PACK_BELOW_S, and
    not PACK_EXEMPT, goes into the first job of its driver and xlen that stays
    within SHARD_RUN_BUDGET_S, longest first; a job of one cell keeps its name. A
    packed job is named by its categories joined with '+', and its needs are
    the union of theirs."""
    keep, bins = [], {}
    for cell in cells:
        key = (cell["category"], cell["driver"], cell["xlen"])
        if key not in cost or cell["category"] in PACK_EXEMPT or cost[key] >= PACK_BELOW_S:
            keep.append(cell)
            continue
        bins.setdefault(key[1:], []).append((cost[key], cell))
    for group in bins.values():
        jobs = []
        for secs, cell in sorted(group, key=lambda sc: (-sc[0], sc[1]["category"])):
            job = next((j for j in jobs if j[0] + secs <= SHARD_RUN_BUDGET_S), None)
            if job is None:
                job = [0, []]
                jobs.append(job)
            job[0] += secs
            job[1].append(cell)
        for _, members in jobs:
            keep.append(dict(members[0], category="+".join(sorted(c["category"] for c in members)),
                             needs=sorted({n for c in members for n in c["needs"]})))
    return keep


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
    # event's filters planned the cell for, because that is what the cell runs:
    # its category, driver and xlen at the tiers the cell is planned for (its
    # `tier`, cell_expr). The small cells of one driver and xlen then share
    # jobs (_pack).
    #
    # --builds=cold weighs each sim build at its cold cost (PLAN_BUILDS), and
    # each job carries `builds` so its shard splits the cell the same way.
    global PLAN_BUILDS
    if getattr(args, "drivers_from_diff", False) and (
            not getattr(args, "changed_from", None) or getattr(args, "drivers", None)
            or getattr(args, "cell_bases", None)):
        sys.exit("matrix: --drivers-from-diff takes --changed-from, without --drivers or --cell-bases")
    PLAN_BUILDS = getattr(args, "builds", None) or PLAN_BUILDS
    xfilter = {int(x) for x in args.xlen.split(",")} if getattr(args, "xlen", None) else None
    tier = getattr(args, "tier", None) or ""
    tiers = _tiers(tier)
    cases = load_all()
    cells = {}
    for c, xlen in _cell_plan(cases, args):
        drv = c.marker_driver or "host"
        if xfilter and xlen not in xfilter:
            continue
        name = cell_name(c)
        cells.setdefault((name, drv, xlen), {
            "category": name, "driver": drv, "xlen": xlen, "tier": tier,
        })
    # A cell's needs are those of every case its -m expression runs, not only of
    # the cases this event's filters planned it for. Path-scaling narrows a
    # cell to the cases its diff reaches (path_selected); a sim_gate suite's
    # cell runs whole, as the gate ledger selects it (gate_ledger.selected).
    changes = _cell_changes(args)
    members, needs, scaled = {}, {}, set()
    for c in cases:
        if not in_cell_tiers(c, tiers):
            continue
        for xlen in c.xlens:
            key = (cell_name(c), c.marker_driver or "host", xlen)
            if (key in cells and c.category not in SIM_GATE_SUITES + (SIM_GATE_VARIANTS,)
                    and not path_selected(c, changes(key))):
                scaled.add(key)
                continue
            members.setdefault(key, []).append(c.id)
            needs.setdefault(key, set()).update(c.needs)
    out, cost = [], {}
    for key, cell in cells.items():
        cell["needs"] = sorted(needs.get(key, ()))
        ids = members.get(key, [])
        if not ids:
            continue
        shards, _ = shard_plan(ids, key[2])
        if shards == 1:
            run, _, build, _ = case_costs(ids, key[2])
            cost[key] = sum(run.values()) + sum(build.values())
            out.append(cell)
            continue
        for k in range(shards):
            out.append(dict(cell, shard=k + 1, shards=shards))
    out = _pack(out, cost)
    # A job of a path-scaled cell names the cases it runs (pytest --cases);
    # a packed job names every case of its cells.
    for cell in out:
        keys = [(cat, cell["driver"], cell["xlen"]) for cat in cell["category"].split("+")]
        if any(k in scaled for k in keys):
            cell["cases"] = " ".join(sorted(i for k in keys for i in members.get(k, [])))
    # Longest first: GitHub starts a matrix's jobs in its order as slots free
    # up, so a long job queued last would end the run alone.
    out.sort(key=lambda c: (c["category"], c["driver"], c["xlen"], c.get("shard", 0)))
    out.sort(key=lambda c: -job_cost(c, members))
    if PLAN_BUILDS != "warm":
        for cell in out:
            cell["builds"] = PLAN_BUILDS
    print(json.dumps(out))
    return 0


def _cell_cost(ids, xlen, shard=None, shards=None):
    """Planned seconds of a cell, or of one shard of it: its cases, and each
    sim build once at its cold cost (a cut group's piece cost when the group
    spans shards)."""
    run, group, build, cut = case_costs(ids, xlen)
    if not shards:
        return sum(run.values()) + sum(build[g] for g in set(group.values()))
    _, where = shard_plan(ids, xlen, shards)
    mine = [i for i in ids if where[i] == shard - 1]
    spans = {}
    for i in ids:
        spans.setdefault(group[i], set()).add(where[i])
    return sum(run[i] for i in mine) + sum(
        cut[g] if len(spans[g]) > 1 else build[g] for g in {group[i] for i in mine})


def job_cost(cell, members):
    """Planned seconds of a matrix job (a cell, a shard or a packed job);
    `members` is {(category, driver, xlen): [case ids]} at the job's tiers."""
    return sum(_cell_cost(members.get((cat, cell["driver"], cell["xlen"]), []), cell["xlen"],
                          cell.get("shard"), cell.get("shards"))
               for cat in cell["category"].split("+"))


def cmd_expr(args):
    print(cell_expr(args.cell, args.driver, _tiers(args.tier)))
    return 0


def cmd_select(args):
    print(" ".join(sorted({c.category for c in _filter(load_all(), args)})))
    return 0


def cmd_drivers(args):
    """The drivers and triggers a diff plans (_PATH_ROWS; besides them, the
    cases it reaches on their own drivers). Prints 'ALL' when the diff is
    indeterminate (zero/empty/missing base) or names a file no row does."""
    ref = getattr(args, "changed_from", None)
    if not ref or set(ref) <= set("0"):
        print("ALL")
        return 0
    changed = _changed_files(ref)
    if changed is None:
        print("ALL")
        return 0
    drivers = drivers_for_changes(changed)
    print("ALL" if drivers is None else ",".join(sorted(drivers)))
    return 0


# The opt-in tier `long` (long_tier.yml) runs weekly, every case in one run:
# a weekly run has a 7 h wall budget, each job its own. Its hosted jobs take
# at most LONG_HOSTED_SLOTS of the 20 slots every workflow shares, in a window
# no ci.yml leg, ASIC nightly or sim_parts run meets (ci/wall_budget.py).
LONG_TIER = "long"
LONG_HOSTED_SLOTS = 14


def long_runner(case):
    """self-hosted for a case whose build's lint was measured over a hosted
    runner's 16 GB (`lint_self_hosted`), else hosted."""
    return "self-hosted" if case.lint_self_hosted else "hosted"


def long_cost(job):
    """Seconds a long-tier job runs its case: the case's time and its sim's
    build, cold (no store reaches a long-tier job), as the planner weighs them."""
    global PLAN_BUILDS
    held, PLAN_BUILDS = PLAN_BUILDS, "cold"
    try:
        runs, groups, builds, _ = case_costs([job["node"]], job["xlen"])
    finally:
        PLAN_BUILDS = held
    return runs[job["node"]] + builds[groups[job["node"]]]


def long_plan(cases, ids=None):
    """{runner: [job]} of the long-tier (case, xlen) runs, those of `ids` (case
    ids without category and driver) when given, longest first: GitHub starts
    a matrix in its order, so the long jobs do not trail the run."""
    jobs = {r: [] for r in LINT_RUNNERS}
    for c in sorted((c for c in cases if c.tier == LONG_TIER), key=lambda c: c.id):
        cid = c.id.split(":")[1]
        if ids is not None and cid not in ids:
            continue
        for x in c.xlens:
            jobs[long_runner(c)].append({"id": cid, "node": c.id, "xlen": x,
                                         "profile": c.env.get("PROFILE", "")})
    for r in jobs:
        jobs[r].sort(key=lambda j: -long_cost(j))
    return jobs


# sim_parts.yml runs its jobs one at a time on the self-hosted runner, so a
# night takes what fits 3 h in series: the plan (5 min), at most one case job
# (110 min) and the lint jobs (65 min each) the rest leaves. One case a night
# covers the week for up to seven cases; an eighth needs a second runner or
# a shorter case job (ci/test_workflow_budget.py fails until then).
PARTS_TIER = "parts"
PARTS_STEP_MIN = {"plan": 5, "case": 110, "lint": 65}


def rotation(items, per_run, day):
    """The items a run on `day` takes, at most `per_run` of them: item i runs
    on the days whose ordinal is i modulo the number of runs a full pass
    takes, so every item runs once in that many days."""
    if not items:
        return []
    runs = -(-len(items) // per_run)
    return [it for i, it in enumerate(items) if i % runs == day.toordinal() % runs]


def parts_plan(cases, run_cases, day, ids=None):
    """sim_parts.yml's night: {cases, lint_cells, lint_scope}. With the cases
    (SIM_PARTS_RUNNER, or a dispatch) one case of the rotation, or the
    dispatch's `ids`, and one lint job of every sim_gate image of one XLEN;
    without them the lint of the lint_self_hosted builds, one per job, as
    many as fit."""
    budget = 180 - PARTS_STEP_MIN["plan"]
    catalog = sorted((c for c in cases if c.tier == PARTS_TIER), key=lambda c: c.id)
    runs = [{"id": c.id.split(":")[1], "node": c.id, "xlen": x} for c in catalog for x in c.xlens]
    if run_cases:
        sel = [r for r in runs if r["id"] in ids] if ids is not None else rotation(runs, 1, day)
        per = sorted({x for c in cases if lint_runner(c) == "self-hosted" for x in c.xlens})
        lint = [{"xlen": x, "shard": 1, "shards": 1} for x in per]
        left = budget - PARTS_STEP_MIN["case"] * len(sel)
        scope = "full"
        if left < 0:
            raise ValueError("{} case jobs in series outlast 3 h".format(len(sel)))
    else:
        sel, per = [], {}
        for c in cases:
            if c.lint_self_hosted:
                for x in c.xlens:
                    per[x] = per.get(x, 0) + 1
        lint = [{"xlen": x, "shard": k, "shards": n} for x, n in sorted(per.items()) for k in range(1, n + 1)]
        left = budget
        scope = "lint_self_hosted"
    lint = rotation(lint, left // PARTS_STEP_MIN["lint"], day) if left >= PARTS_STEP_MIN["lint"] else []
    return {"cases": sel, "lint_cells": lint, "lint_scope": scope}


def cmd_parts_plan(args):
    import datetime
    cases = load_all()
    ids = set(args.cases.split()) if args.cases and args.cases.strip() else None
    if ids is not None:
        unknown = ids - {c.id.split(":")[1] for c in cases if c.tier == PARTS_TIER}
        if unknown:
            sys.stderr.write("unknown parts case(s): {}\n".format(" ".join(sorted(unknown))))
            return 2
    day = datetime.date.fromisoformat(args.date) if args.date else datetime.datetime.now(datetime.timezone.utc).date()
    try:
        night = parts_plan(cases, args.run_cases == "true", day, ids)
    except ValueError as exc:
        sys.stderr.write("parts-plan: {}\n".format(exc))
        return 2
    for k, v in night.items():
        print("{}={}".format(k, v if isinstance(v, str) else json.dumps(v)))
    return 0


def cmd_long_plan(args):
    cases = load_all()
    ids = set(args.cases.split()) if args.cases and args.cases.strip() else None
    if ids is not None:
        known = {c.id.split(":")[1] for c in cases if c.tier == LONG_TIER}
        if ids - known:
            sys.stderr.write("unknown long-tier case(s): {}\n".format(" ".join(sorted(ids - known))))
            return 2
    print(json.dumps(long_plan(cases, ids)))
    return 0


def _test_makefile(f):
    """A test's Makefile or make include: it can add to the CONFIGS its
    driver is built with."""
    return f.startswith("tests/") and (os.path.basename(f) == "Makefile" or f.endswith(".mk"))


def cmd_lint_scope(args):
    """What of rtl-lint a diff needs: `full` when it reaches the RTL (it
    escalates a driver that runs on an RTL engine), changes this planner or is
    indeterminate; `changed` when it changes only test cases or test Makefiles
    (a new or changed configuration can expose a warning: `rtl-lint
    --changed-from` lints those); else `none`. A change that escalates only
    SimX, the hardware profiles or the logic gate needs none."""
    ref = args.changed_from
    print(lint_scope(None if not ref or set(ref) <= set("0") else _changed_files(ref)))
    return 0


def lint_scope(changed):
    """cmd_lint_scope's answer for the files `changed` (None: indeterminate)."""
    if changed is None or drivers_for_changes(changed) is None or any(
            f.startswith(_BUILD_PREFIXES) or re.fullmatch(r"ci/\w+_install\.sh\.in", f)
            or any(rtl for _, rtl in path_rows(f)) for f in changed):
        return "full"
    if any(f.startswith("ci/testcases/") or _test_makefile(f) for f in changed):
        return "changed"
    return "none"


# What ci.yml's baseline-design job reads: the synthesis baselines and the
# check with the digest it compares them on.
_BASELINE_DESIGN_PATHS = ("ci/baselines/synthesis/", "ci/check_baseline_design.py", "ci/synth_gate.py")


def cmd_baseline_design(args):
    """Whether a pull request's diff runs ci.yml's baseline-design job: true
    when it changes a synthesis baseline or the check, or is indeterminate."""
    ref = args.changed_from
    changed = None if not ref or set(ref) <= set("0") else _changed_files(ref)
    print("true" if baseline_design_planned(changed) else "false")
    return 0


def baseline_design_planned(changed):
    """cmd_baseline_design's answer for the files `changed` (None: indeterminate)."""
    return changed is None or any(f.startswith(_BASELINE_DESIGN_PATHS) for f in changed)


def _lint_job(xlen, shard=1, shards=LINT_SHARDS, base=""):
    return {"xlen": xlen, "shard": shard, "shards": shards, "from": base}


def lint_plan(scope_of, base_of, adds=lambda xlen, base: True):
    """The rtl-lint jobs of a run: [{xlen, shard, shards, from}], one per
    shard of a full lint, or one per XLEN that lints only the builds new since
    `from`. `scope_of(key)` is lint_scope of a key's diff, `base_of(key)` its
    base, and `adds(xlen, base)` whether that XLEN can have a build new since
    the base (lint_adds_builds): a lint of the new builds that has none is
    not planned.

    An XLEN's lint is planned from the base of `rtl-lint/<xlen>`, the newest
    commit where all of its lint passed: a full lint, or the builds new since
    the commit before, which chains. A full lint leaves out a shard whose own
    diff needs none (`rtl-lint/<xlen>/<i>of<n>`): no change since its pass
    reaches the RTL or the list of builds, so its builds are those it passed
    and lint the same; a red shard runs again alone."""
    jobs = []
    for x in LINT_XLENS:
        scope = scope_of(lint_key(x))
        if scope == "full":
            jobs += [_lint_job(x, i) for i in range(1, LINT_SHARDS + 1)
                     if scope_of(lint_key(x, i, LINT_SHARDS)) != "none"]
        elif scope == "changed" and adds(x, base_of(lint_key(x))):
            jobs.append(_lint_job(x, 1, 1, base_of(lint_key(x))))
    return jobs


def cmd_lint_plan(args):
    """The rtl-lint jobs as JSON: all of them with --full; from one diff with
    --changed-from (a pull request); from each key's own base with
    --cell-bases (a push)."""
    if args.full:
        jobs = lint_plan(lambda k: "full", lambda k: "")
    elif args.cell_bases:
        bases = CellBases.load(args.cell_bases)
        jobs = lint_plan(lambda k: lint_scope(bases.changes(k)), lambda k: bases.base(k) or "",
                         lambda x, base: lint_adds_builds(base, x))
    else:
        ref = args.changed_from
        changed = None if not ref or set(ref) <= set("0") else _changed_files(ref)
        scope = lint_scope(changed)
        jobs = lint_plan(lambda k: scope, lambda k: ref, lambda x, base: lint_adds_builds(base, x))
    print(json.dumps(jobs))
    return 0


def cmd_cell_keys(args):
    print(json.dumps(cell_keys(load_all(), _tiers(args.tier or ""))))
    return 0


def _testcases_at(ref, dest):
    """ci/testcases at the merge base of `ref` and HEAD, extracted under
    `dest`; None if git cannot."""
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        return None
    top = top.stdout.strip()
    # as _changed_files diffs: from the merge base, so the base's own later
    # changes do not count as this change's
    mb = subprocess.run(["git", "-C", top, "merge-base", ref, "HEAD"], capture_output=True, text=True)
    arch = subprocess.run(["git", "-C", top, "archive", mb.stdout.strip() if mb.returncode == 0 else ref,
                           "ci/testcases"], capture_output=True)
    if arch.returncode != 0:
        return None
    if subprocess.run(["tar", "-x", "-C", dest], input=arch.stdout).returncode != 0:
        return None
    return os.path.join(dest, "ci", "testcases")


# The knobs a sim_gate image may set over its profile: the core count a runner
# holds, never a feature or a per-core shape.
_IMAGE_SHAPE_KNOBS = {"VX_CFG_NUM_CLUSTERS", "VX_CFG_NUM_CORES", "VX_CFG_SOCKET_SIZE"}


def sim_gate_image(case):
    """What a sim_gate case's hardware is: its profile, XLEN, shape and
    hardware flags. An app's own defines (-DITYPE=...) are software."""
    hw = tuple(sorted(t for t in case.configs.split() if t.startswith("-DVX_CFG_")))
    return (case.env.get("PROFILE", ""), tuple(case.xlens), tuple(sorted(case.shape.items())), hw)


# The knobs a variant may set over the image: one side of an exclusive choice,
# a memory mechanism the image leaves off, or an opt-in mode it leaves off (the
# scoped barrier drain) (_VARIANT_CHOICES), and what goes with a choice
# (_VARIANT_NEEDS), set only beside it, so no variant changes it alone: UMMA
# variants with linear operands leave the image's swizzle out, and one takes the
# ahead fetcher; row engines need VX_CFG_LMEM_STORE_MERGE_UNIT=1 when store
# merging is on; two DXA ports need two socket memory ports (D-cache banks); SM
# groups exclude the cluster's graphics caches; slice binding needs one L2 slice
# per memory channel.
_VARIANT_CHOICES = {"VX_CFG_TCU_TYPE_WMMA", "VX_CFG_TCU_TYPE_WGMMA", "VX_CFG_TCU_TYPE_UMMA",
                    "VX_CFG_LMEM_WR_ROW_ENABLE", "VX_CFG_LMEM_RD_ROW_ENABLE",
                    "VX_CFG_DXA_MEM_PORTS", "VX_CFG_DXA_LMEM_ROW",
                    "VX_CFG_NOC_GROUP_SIZE", "VX_CFG_L2_SLICE_BIND", "VX_CFG_BAR_DRAIN_SCOPE"}
_NOC_GROUPS = {"VX_CFG_NOC_GROUP_SIZE"}
_VARIANT_NEEDS = {
    "VX_CFG_TCU_SWIZZLE_DISABLE": {"VX_CFG_TCU_TYPE_UMMA"},
    "VX_CFG_TCU_UMMA_B_AHEAD": {"VX_CFG_TCU_TYPE_UMMA"},
    "VX_CFG_LMEM_STORE_MERGE_UNIT": {"VX_CFG_LMEM_WR_ROW_ENABLE"},
    "VX_CFG_DCACHE_NUM_BANKS": {"VX_CFG_DXA_MEM_PORTS"},
    "VX_CFG_NOC_UPLINK_PORTS": _NOC_GROUPS,
    "VX_CFG_EXT_RASTER_DISABLE": _NOC_GROUPS, "VX_CFG_RASTER_EARLYZ_DISABLE": _NOC_GROUPS,
    "VX_CFG_EXT_OM_DISABLE": _NOC_GROUPS, "VX_CFG_EXT_OM_SRGB_DISABLE": _NOC_GROUPS,
    "VX_CFG_EXT_GEOM_DISABLE": _NOC_GROUPS,
    "VX_CFG_L2_NUM_BANKS": {"VX_CFG_L2_SLICE_BIND"},
}
_VARIANT_KNOBS = _VARIANT_CHOICES | set(_VARIANT_NEEDS)


# A UMMA variant at the DSP FEDP: the FEDP type and what it requires (the zero
# gate is TFR's only, and the DSP FEDP has no scale-factor input for MX).
_VARIANT_KNOBS |= {"VX_CFG_TCU_FEDP_TYPE_DSP", "VX_CFG_TCU_ZERO_GATE_DISABLE",
                   "VX_CFG_TCU_MX_DISABLE"}


# A register-file variant: the registers per thread and the rows that hold
# them. Above 128 registers the scoreboard keeps a sectored in-flight table,
# and fewer rows than a full set per warp pack the sets by the kernel's count
# and bound the resident warps. The image builds both (256 registers in 512
# rows); a variant takes another file, such as the full file at 64.
_VARIANT_CHOICES |= {"VX_CFG_NUM_RV_REGS", "VX_CFG_GPR_ROWS"}
_VARIANT_KNOBS |= {"VX_CFG_NUM_RV_REGS", "VX_CFG_GPR_ROWS"}


# The front end without C, the default build: an 8-byte fetch word, where a
# window write fuses with the instruction after it. The image builds C, whose
# 4-byte word takes every window write alone.
_VARIANT_CHOICES |= {"VX_CFG_EXT_C_DISABLE"}
_VARIANT_KNOBS |= {"VX_CFG_EXT_C_DISABLE"}


def lint_sim_gate(cases):
    """sim_gate cases live in the suite files, and each suite runs one image:
    every case of the pull-request suites the same one, built once; a variant
    case that image with one exclusive choice taken the other way; a parts
    case one reference part, at a core count of its own. Two kinds of case
    stay where they are: a negative control of the parity check, which builds
    the disagreement it must catch, and a simulator-against-simulator case
    (SIM_TOOL_PARITY)."""
    errors, images, base = [], {}, {}
    suites = set(SIM_GATE_SUITES) | {SIM_GATE_VARIANTS, SIM_GATE_PARTS}
    for c in cases:
        exempt = c.expect_fail or c.category in SIM_TOOL_PARITY
        if c.check == "sim_gate" and exempt:
            continue
        if (c.check == "sim_gate") != (c.category in suites):
            errors.append("{}: sim_gate cases live in the suites ({}), and every case "
                          "there is one".format(c.id, ", ".join(sorted(suites))))
            continue
        if c.check != "sim_gate":
            continue
        profile, xlens, shape, hw = sim_gate_image(c)
        if not profile:
            errors.append("{}: a sim_gate case runs a profile (env PROFILE)".format(c.id))
        allowed = _IMAGE_SHAPE_KNOBS | (_VARIANT_KNOBS if c.category == SIM_GATE_VARIANTS else set())
        extra = [t for t in hw if t[2:].split("=")[0] not in allowed]
        if extra or any(k not in ("cores", "clusters") for k, _ in shape):
            errors.append("{}: a sim_gate image sets the core count only over its profile{} "
                          "({})".format(c.id, ", and a variant its exclusive choice"
                                        if c.category == SIM_GATE_VARIANTS else "",
                                        " ".join(extra) or dict(shape)))
        if c.category in SIM_GATE_SUITES:
            images.setdefault(sim_gate_image(c), []).append(c.id)
        elif c.category == SIM_GATE_VARIANTS:
            names = {t[2:].split("=")[0] for t in hw}
            if not names & _VARIANT_CHOICES:
                errors.append("{}: a variant case takes an exclusive choice".format(c.id))
            for k in sorted(names & set(_VARIANT_NEEDS)):
                if not names & _VARIANT_NEEDS[k]:
                    errors.append("{}: {} is set only with {}".format(
                        c.id, k, " or ".join(sorted(_VARIANT_NEEDS[k]))))
            base[c.id] = (profile, xlens, shape,
                          tuple(t for t in hw if t[2:].split("=")[0] not in _VARIANT_KNOBS))
    if len(images) > 1:
        errors.append("the sim_gate suites run {} images, not one: {}".format(
            len(images), "; ".join("{} ({})".format(k, v[0]) for k, v in images.items())))
    image = next(iter(images), None)
    for cid, b in base.items():
        if image and b != image:
            errors.append("{}: a variant is the suites' image {} with one choice taken; it "
                          "builds {}".format(cid, image, b))
    return errors


def effective_run(case):
    """What a check case simulates: its app, args and run flags, plus its
    configuration resolved the way the build resolves it, so a knob spelled at
    its default value (`threads: 4`) is the same run as leaving it out."""
    import contextlib
    import io
    import gen_config
    import sim_baseline
    flags = sim_baseline.resolved_configs(case)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gen_config.main(["-c", os.path.join(sim_baseline._source_root(), "VX_config.toml"),
                         "--profile=" + case.env.get("PROFILE", ""),
                         "--cflags=" + flags + " -DVX_CFG_XLEN=" + str(case.xlens[0])])
    app_defines = sorted(t for t in flags.split() if not t.startswith("-DVX_CFG_"))
    return (case.app, case.args, case.flags, tuple(sorted(out.getvalue().split())),
            tuple(app_defines), tuple(case.xlens), tuple(case.legs),
            tuple(sorted(case.env.items())))


def needs_verilator(case):
    """What in a case only Verilator can run (its flags, make variables or
    shape), or "" when any engine can."""
    m = _VERILATOR_FLAGS.search(case.flags)
    if m:
        return m.group(0)
    if case.shape.get("scope"):
        return "shape scope"
    v = sorted(_VERILATOR_VARS & set(case.vars))
    if v:
        return v[0]
    return ""


def runs_engine(case):
    """Whether a case's run reaches a driver that takes an engine."""
    legs = case.legs if case.check else [case.driver or ""]
    return any(split_leg(leg)[0] in ENGINE_DRIVERS for leg in legs)


def lint_engine(c):
    """A case on an engine driver that needs Verilator must say so, with a
    reason, so the cases that stay on Verilator are an explicit list."""
    errors = []
    if not isinstance(c.lint_self_hosted, str):
        errors.append("{}: lint_self_hosted is a reason string".format(c.id))
    elif c.lint_self_hosted and (c.verilator_only or not runs_engine(c)):
        errors.append("{}: lint_self_hosted on a case rtl-lint does not lint (it lints "
                      "the builds of engine legs that do not run on Verilator)".format(c.id))
    if not isinstance(c.verilator_only, str):
        errors.append("{}: verilator_only is a reason string".format(c.id))
    elif c.verilator_only and not runs_engine(c):
        errors.append("{}: verilator_only on a case no engine driver runs".format(c.id))
    elif not c.verilator_only and runs_engine(c) and c.via != "script":
        why = needs_verilator(c)
        if why:
            errors.append("{}: runs with {}, which only Verilator has -- add "
                          "verilator_only: <reason>".format(c.id, why))
    return errors


def cmd_engines(args):
    """The cases that run on Verilator whatever the run's engine, with why."""
    for c in load_all():
        if c.verilator_only and runs_engine(c):
            print("{}\t{}".format(c.id, c.verilator_only))
    return 0


def cmd_perf_varies(args):
    """The cases whose PERF totals vary from run to run, with why: a
    comparison of two runs (two engines, or a baseline) checks only their
    result."""
    for c in load_all():
        if c.perf_varies:
            print("{}\t{}".format(c.id, c.perf_varies))
    return 0


_SHAPE_DEFINES = {"clusters": "-DVX_CFG_NUM_CLUSTERS={}", "cores": "-DVX_CFG_NUM_CORES={}",
                  "warps": "-DVX_CFG_NUM_WARPS={}", "threads": "-DVX_CFG_NUM_THREADS={}",
                  "l2cache": "-DVX_CFG_L2_ENABLE", "l3cache": "-DVX_CFG_L3_ENABLE"}


_APP_DIRS = ("", "regression", "raytracing", "graphics", "mpi", "opencl", "hip")


def _app_dir(c, root):
    """The directory whose Makefile builds a case's driver: blackbox.sh's
    --app lookup, or a make-run case's dir."""
    if c.via != "blackbox":
        return os.path.join(root, c.dir)
    if os.path.isdir(os.path.join(root, c.app)):
        return os.path.join(root, c.app)
    for sub in _APP_DIRS:
        d = os.path.join(root, "tests", sub, c.app)
        if os.path.isdir(d):
            return d
    return None


_RESOLVED = {}


def _resolved_configs(app_dir, configs, make_vars, env):
    """The CONFIGS an app's Makefile hands its driver build (RUNTIME_ARGS),
    and whether it passes PERF: the app adds defines of its own (a profile
    merged in, a test's `CONFIGS +=`, -DPERF_ENABLE for the counters it
    checks). None if the Makefile cannot be read."""
    key = (app_dir, configs, make_vars, env)
    if key not in _RESOLVED:
        argv = ["make", "-s", "--no-print-directory", "-C", app_dir] + list(make_vars) + [
            "--eval=__vx_driver_configs: ; @echo 'CONFIGS=$(CONFIGS)'; echo 'PERF=$(PERF)'",
            "__vx_driver_configs"]
        try:
            out = subprocess.run(argv, env={**os.environ, **dict(env), "CONFIGS": configs},
                                 capture_output=True, text=True, timeout=120).stdout
            got = dict(l.split("=", 1) for l in out.splitlines() if l.startswith(("CONFIGS=", "PERF=")))
            _RESOLVED[key] = (got["CONFIGS"], got.get("PERF", "").strip()) if "CONFIGS" in got else None
        except (OSError, subprocess.SubprocessError):
            _RESOLVED[key] = None
    return _RESOLVED[key]


# How make runs, not what it builds: a case env's make flags (MAKEFLAGS: -k)
# name no build of their own.
_MAKE_ENV = ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")


def rtl_lint_set(cases, xlen, root=None):
    """The RTL builds that no Verilator build lints: one (sim dir, make
    environment) per distinct top, CONFIGS and case environment that a leg runs
    on another engine. A Verilator build stops on any -Wall warning; an fsim
    build does not lint, so these are linted on their own (`rtl-lint`).

    The CONFIGS are those the driver is really built with: blackbox.sh's (the
    case's, the shape's defines, -DPERF_ENABLE for --perf) as the app's Makefile
    resolves them, read from that Makefile in the build tree `root` (the
    working directory). A Makefile that cannot be read keeps the case's own."""
    from concurrent.futures import ThreadPoolExecutor
    root = root or os.getcwd()
    todo = _lint_builds(cases, xlen, root)
    jobs = min(16, len(os.sched_getaffinity(0)) * 2)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        resolved = list(pool.map(
            lambda t: _resolved_configs(t[2], t[3], t[4], t[5]) if t[2] else None, todo))
    points = {}
    for (cid, drv, _, defs, _, env), r in zip(todo, resolved):
        configs, perf = r if r else (defs, "")
        toks = list(dict.fromkeys(configs.split()))
        if perf and "-DPERF_ENABLE" not in toks:
            toks.append("-DPERF_ENABLE")
        menv = dict(env)
        if toks:
            menv["CONFIGS"] = " ".join(toks)
        key_env = dict(menv, CONFIGS=build_configs(menv["CONFIGS"])) if toks else menv
        key = ("sim/" + _DRIVER_TO_SIMDIR[drv], tuple(sorted(key_env.items())))
        points.setdefault(key, cid)
    return points


def _lint_builds(cases, xlen, root):
    """rtl_lint_set's builds before the app Makefiles resolve their CONFIGS:
    [(case id, driver, app dir, defines, make vars, environment)]."""
    todo = []
    for c in cases:
        if not c.applies_to_xlen(xlen) or c.via == "script":
            continue
        for leg in (c.legs if c.check else [c.driver or ""]):
            drv = split_leg(leg)[0]
            if drv not in ENGINE_DRIVERS or c.sim_tool(leg) in (None, "verilator"):
                continue
            defs = _subst(c.configs, xlen).split()
            make_vars = ()
            if c.via == "blackbox":
                for knob, fmt in _SHAPE_DEFINES.items():
                    v = c.shape.get(knob)
                    if v:
                        defs.append(fmt.format(v))
                if re.search(r"(^|\s)--perf=", c.flags):
                    defs.append("-DPERF_ENABLE")
            else:
                make_vars = tuple("{}={}".format(k, v) for k, v in c.vars.items())
            env = tuple(sorted((k, v) for k, v in c.env.items() if k not in _MAKE_ENV))
            todo.append((c.id, drv, _app_dir(c, root), " ".join(dict.fromkeys(defs)), make_vars, env))
    return todo


def lint_runner(case):
    """The runner that lints a case's RTL builds (SELF_HOSTED_LINT)."""
    return "self-hosted" if case.category in SELF_HOSTED_LINT or case.lint_self_hosted else "hosted"


def rtl_lint_plan(cases, xlen, runner, root=None):
    """The builds of rtl_lint_set that one runner lints: on the hosted
    runner, every build of the cases lint_runner gives it but those of the
    cases that lint self-hosted for their size (lint_self_hosted); on the
    self-hosted runner, the builds of its cases that the hosted runner does
    not lint."""
    heavy = rtl_lint_set([c for c in cases if c.lint_self_hosted], xlen, root)
    hosted = {k: v for k, v in rtl_lint_set([c for c in cases if lint_runner(c) == "hosted"],
                                             xlen, root).items() if k not in heavy}
    if runner == "hosted":
        return hosted
    own = rtl_lint_set([c for c in cases if lint_runner(c) == runner], xlen, root)
    return {k: v for k, v in own.items() if k not in hosted}


def lint_adds_builds(ref, xlen):
    """Whether the hosted rtl-lint of HEAD's test cases can have a build that
    the one at `ref` (from its merge base) did not, judged before the app
    Makefiles resolve CONFIGS: false only when no test Makefile changed, every
    unresolved hosted build was already one, and no self-hosted build left
    (its builds would move to the hosted lint). A planned `changed` lint that
    cannot add a build would lint none."""
    import tempfile
    changed = None if not ref or set(ref) <= set("0") else _changed_files(ref)
    if changed is None or any(_test_makefile(f) for f in changed):
        return True

    def builds(cases):
        def unresolved(sel):
            return {t[1:] for t in _lint_builds([c for c in cases if sel(c)], xlen, _ROOT)}
        return unresolved(lambda c: lint_runner(c) == "hosted"), unresolved(lambda c: c.lint_self_hosted)

    with tempfile.TemporaryDirectory() as tmp:
        base_dir = _testcases_at(ref, tmp)
        try:
            base = builds(load_all(base_dir)) if base_dir else None
        except Exception:  # a catalog this planner no longer reads
            base = None
    if base is None:
        return True
    hosted, heavy = builds(load_all())
    return not (hosted <= base[0] and heavy >= base[1])


def _mem_available_kb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return 0


def cmd_rtl_lint(args):
    """Verilator's lint (`make -C sim/<driver> lint`) of every RTL build of the
    run's cases that runs on another engine; with --list, only print them. Run
    from a build tree.

    A lint's memory goes from under 1 GB to 12 GB (a wide tensor core), so the
    lints run --jobs at a time each under an equal share of the free memory
    (RLIMIT_DATA), and one that stops on its share runs again alone, without one,
    after the others: a runner's memory holds any one lint, never four large
    ones. --shard i/n lints every n-th build, so the large ones spread out.
    --runner picks the builds one runner lints (rtl_lint_plan)."""
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    xlen = int(args.xlen or os.environ.get("VX_XLEN", 32))
    cases = load_all()
    if args.lint_self_hosted_only:
        if args.runner != "self-hosted":
            sys.exit("rtl-lint: --lint-self-hosted-only takes --runner self-hosted")
        cases = [c for c in cases if c.lint_self_hosted]
    points = rtl_lint_plan(cases, xlen, args.runner)
    if args.changed_from:
        # only the builds the test cases at that commit did not have; all of
        # them if its test cases cannot be read. A changed test Makefile or
        # include changes the CONFIGS of every case built under its directory,
        # which resolving the base's cases with today's Makefiles cannot show,
        # so those base cases count as having had no build.
        dirs = {os.path.dirname(f) for f in (_changed_files(args.changed_from) or [])
                if _test_makefile(f)}

        def unchanged(c):
            d = _app_dir(c, ".") if c.via != "script" else None
            d = os.path.relpath(d) if d else ""
            return not any(d == m or d.startswith(m + os.sep) for m in dirs)

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = _testcases_at(args.changed_from, tmp)
            try:
                base = rtl_lint_plan([c for c in load_all(base_dir) if unchanged(c)],
                                     xlen, args.runner) if base_dir else None
            except Exception as e:  # a catalog this planner no longer reads
                print("rtl-lint: {}'s test cases unreadable ({}): linting all".format(args.changed_from, e))
                base = None
        if base is not None:
            points = {k: v for k, v in points.items() if k not in base}
            print("rtl-lint: {} builds new since {}".format(len(points), args.changed_from))
    items = sorted(points.items())
    if args.shard:
        k, n = (int(v) for v in args.shard.split("/"))
        items = items[k - 1::n]
    if args.list:
        for (sim_dir, env), cid in items:
            print("{}\t{}\t{}".format(cid, sim_dir, " ".join("{}={}".format(k, v) for k, v in env)))
        return 0
    jobs = args.jobs or len(os.sched_getaffinity(0))
    share = int((args.mem_gb * 2**20 if args.mem_gb else _mem_available_kb()) * 1024) // jobs

    def lint(item, cap=None):
        (sim_dir, env), cid = item
        argv = ["make", "-s", "-C", sim_dir, "lint"]
        if cap:   # RLIMIT_DATA (writable memory; reserved address space, which a
            # many-threaded Verilator has plenty of, is not counted), set in a fresh
            # shell: a forked Python already maps more than a share
            argv = ["sh", "-c", 'ulimit -d {} && exec "$@"'.format(cap // 1024), "sh"] + argv
        with tempfile.TemporaryFile(mode="w+") as out:
            t0 = time.monotonic()
            p = subprocess.Popen(argv, env={**os.environ, **dict(env)},
                                 stdout=out, stderr=subprocess.STDOUT)
            _, status, ru = os.wait4(p.pid, 0)
            wall = time.monotonic() - t0
            out.seek(0)
            # ru_maxrss: the largest of make and the descendants it waited for (KB)
            return item, os.waitstatus_to_exitcode(status), out.read(), wall, ru.ru_maxrss

    def done(r, tag):
        # flushed as each lint ends, so a runner that dies part way names the
        # builds it finished, and the rerun it died in
        (_, cid), rc, _, wall, rss = r
        print("rtl-lint: [{}] {} {} {:.0f} s {:.2f} GB".format(
            tag, "ok" if not rc else "rc={}".format(rc), cid, wall, rss / 2**20), flush=True)

    print("rtl-lint: {} builds, {} at a time, {:.1f} GB share".format(
        len(items), jobs, share / 2**30), flush=True)
    rows, retry = [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(lint, it, share if jobs > 1 else None) for it in items]
        for k, f in enumerate(as_completed(futures), 1):
            r = f.result()
            done(r, "{}/{}".format(k, len(items)))
            (retry if r[1] and jobs > 1 else rows).append(r)
    for r in retry:   # alone, with all of the memory
        print("rtl-lint: rerun alone {}".format(r[0][1]), flush=True)
        rows.append(lint(r[0]))
        done(rows[-1], "alone")
    rows.sort(key=lambda r: r[0])
    failed = 0
    for ((sim_dir, env), cid), rc, out, wall, rss in rows:
        if rc:
            failed += 1
            print("FAIL {} ({} {}):\n{}".format(cid, sim_dir, " ".join("{}={}".format(k, v) for k, v in env), out))
    if args.report:
        with open(args.report, "w") as f:
            for ((sim_dir, env), cid), rc, out, wall, rss in rows:
                f.write("{}\t{}\t{}\t{:.1f}\t{}\t{}\n".format(
                    cid, sim_dir, rc, wall, rss, " ".join("{}={}".format(k, v) for k, v in env)))
    if rows:
        slow = max(rows, key=lambda r: r[3])
        big = max(rows, key=lambda r: r[4])
        print("rtl-lint: slowest {} {:.1f} s; largest {} {:.2f} GB; {} rerun alone over a {:.1f} GB share".format(
            slow[0][1], slow[3], big[0][1], big[4] / 2**20, len(retry), share / 2**30))
    print("rtl-lint: {} builds, {} failed (xlen {}, {} runner{})".format(
        len(rows), failed, xlen, args.runner, ", shard " + args.shard if args.shard else ""))
    return 1 if failed else 0


def lint_path_rows(cases):
    """Errors for the smoke cases the diff cannot scale: one without
    `touches`, which every diff that plans its driver runs, and one with an
    own path no _PATH_ROWS row names, a change to which plans every smoke
    case."""
    out = []
    for c in cases:
        if c.tier != "smoke":
            continue
        if not c.touches:
            out.append("{}: smoke case without touches -- every diff that plans its "
                       "driver runs it".format(c.id))
        for p in own_paths(c):
            if not (_no_test(p) or p in HARNESS_PATHS or _build_file(p) or path_rows(p)):
                out.append("{}: own path {} matches no row of _PATH_ROWS -- a change to it "
                           "plans every smoke case".format(c.id, p))
    return out


def lint_case_rows(cases):
    """Warnings for the rows of no markers (_CASES) that no smoke case names
    by its touches or own paths: a change to them plans nothing."""
    names = [p for c in cases if c.tier == "smoke" for p in list(c.touches) + own_paths(c)]
    return ["_PATH_ROWS row {} plans nothing: no smoke case touches or runs it".format(prefix)
            for prefix, drvs, _ in _PATH_ROWS
            if not drvs and not any(n.startswith(prefix) or prefix.startswith(n) for n in names)]


def cmd_lint(args):
    cases = load_all()
    errors, seen = [], {}

    # A file, or a directory of files, is named after the SUITE it holds. A
    # check (`sim_gate`) is a marker its suites' cases carry, never a file or a
    # category. A driver or tier name is a marker too, so
    # `-m "<category> and <driver>"` must not repeat one.
    reserved = VALID_CHECK | set(DRIVER_MARKERS) | set(TRIGGERS) | {"host"} | \
        {c.tier for c in cases}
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
    # One run gives every verdict, so two sim_gate cases of the same run would
    # simulate it twice for the same verdicts.
    runs = {}
    for c in cases:
        if c.check != "sim_gate":
            continue
        twin = runs.setdefault(effective_run(c), c.id)
        if twin != c.id:
            errors.append("{}: the same run as {}, whose verdicts already cover it -- "
                          "remove this case (move any parity_counters or tolerance "
                          "onto {})".format(c.id, twin, twin))
    errors.extend(lint_sim_gate(cases))
    for c in cases:
        if c.id in seen:
            errors.append("duplicate id: {}".format(c.id))
        seen[c.id] = c
        if c.via not in VALID_VIA:
            errors.append("{}: invalid via {!r}".format(c.id, c.via))
        if c.driver is not None and c.driver not in VALID_DRIVERS:
            errors.append("{}: invalid driver {!r}".format(c.id, c.driver))
        if c.trigger:
            if c.trigger not in TRIGGERS:
                errors.append("{}: invalid trigger {!r} (one of {})".format(
                    c.id, c.trigger, ", ".join(sorted(TRIGGERS))))
            # A driver case is planned by its driver; a check by its cell.
            if c.authored_drivers or c.check:
                errors.append("{}: trigger is for driverless cases".format(c.id))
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
            # a make-run check names its leg in the target (run-{driver}): the
            # runner formats it once per leg
            if c.via != "blackbox" and not (c.via == "make-run" and "{driver}" in c.target):
                errors.append("{}: check cases must be via blackbox, or make-run "
                              "with a run-{{driver}} target".format(c.id))
            if c.authored_drivers:
                errors.append("{}: check cases must not set driver/drivers "
                              "(the runner drives the legs itself)".format(c.id))
            legs = [split_leg(leg) for leg in c.legs]
            if len(c.legs) != 2 or len(set(c.legs)) != 2 or \
                    not {d for d, _ in legs} <= PARITY_DRIVERS:
                errors.append("{}: legs must be two distinct drivers of {}".format(
                    c.id, sorted(PARITY_DRIVERS)))
            for d, e in legs:
                if e and (d not in ENGINE_DRIVERS or e not in SIM_TOOLS):
                    errors.append("{}: leg {}:{} -- an engine ({}) is named on a "
                                  "driver of {} only".format(c.id, d, e, "/".join(SIM_TOOLS),
                                                             sorted(ENGINE_DRIVERS)))
            # 0 asks for exact cycles, from a model that is cycle-exact by
            # construction.
            if not (0.0 <= c.tolerance < 1.0):
                errors.append("{}: tolerance must be in [0, 1)".format(c.id))
        errors.extend(lint_engine(c))
        if c.parity_known_issue and (not c.check
                                     or not isinstance(c.parity_known_issue, str)):
            errors.append("{}: parity_known_issue is a reason string, on a "
                          "sim_gate case".format(c.id))
        if c.parity_cycles not in ("gate", "report"):
            errors.append("{}: parity_cycles is gate or report".format(c.id))
        elif c.parity_cycles != "gate" and c.check != "sim_gate":
            errors.append("{}: parity_cycles needs check: sim_gate".format(c.id))
        if not isinstance(c.perf_varies, str):
            errors.append("{}: perf_varies is a reason string".format(c.id))
        elif c.perf_varies and c.check:
            errors.append("{}: perf_varies: its PERF totals cannot be gated, so "
                          "no {} check".format(c.id, c.check))
        if c.parity_geom and c.check != "sim_gate":
            errors.append("{}: parity_geom needs check: sim_gate".format(c.id))
        if c.parity_counters:
            pc = c.parity_counters
            if not c.check:
                errors.append("{}: parity_counters needs check: sim_gate".format(c.id))
            if not isinstance(pc.get("prefix"), str) or not pc.get("prefix"):
                errors.append("{}: parity_counters needs a 'prefix'".format(c.id))
            if set(pc) - {"prefix", "exact", "tolerance"}:
                errors.append("{}: parity_counters keys are prefix/exact/tolerance".format(c.id))
            if not (pc.get("exact") or pc.get("tolerance")):
                errors.append("{}: parity_counters compares nothing".format(c.id))
            if "--perf=" not in c.flags:
                errors.append("{}: parity_counters needs --perf=<class> in flags".format(c.id))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    errors.extend(lint_config_knobs(cases, root))
    # The gate configurations: fullgpu64's completeness, the CI layers, the
    # split builds, stale profile pins and logic_gate.yaml's builds.
    import config_lint
    errors.extend(config_lint.errors(root))
    errors.extend(lint_profiles(cases, root))
    errors.extend(lint_path_rows(cases))
    for w in lint_case_rows(cases):
        sys.stderr.write("LINT WARNING: " + w + "\n")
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
    m.add_argument("--gate-changed-from", dest="gate_changed_from",
                   help="plan only the sim_gate suites whose touches[] hit the diff from this ref")
    m.add_argument("--drivers-from-diff", dest="drivers_from_diff", action="store_true",
                   help="with --changed-from: the drivers the diff plans (testcase.py _PATH_ROWS),"
                        " none for a diff of docs alone")
    m.add_argument("--cell-bases", dest="cell_bases",
                   help="JSON {cell key: base} (ci/last_green.py): plan each cell from its own base,"
                        " with --drivers the drivers planned whatever the diff")
    m.add_argument("--cell-red", dest="cell_red",
                   help="JSON list of the red keys (last_green.py --red): those cells run whole")
    m.add_argument("--builds", choices=PLAN_BUILD_KINDS,
                   help="weigh each sim build warm (default) or cold: a run whose cells find no "
                        "class store saved on their fsim tools")
    m.set_defaults(func=cmd_matrix)

    k = sub.add_parser("cell-keys", help="JSON list of every key a plan can read a base for")
    k.add_argument("--tier", default="", help="comma-separated tiers the plan runs (blank = all)")
    k.set_defaults(func=cmd_cell_keys)

    lp = sub.add_parser("lint-plan", help="JSON rtl-lint jobs: [{xlen, shard, shards, from}]")
    g = lp.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true", help="every shard of every XLEN")
    g.add_argument("--changed-from", dest="changed_from", help="from one diff (lint-scope)")
    g.add_argument("--cell-bases", dest="cell_bases", help="from each rtl-lint key's own base")
    lp.set_defaults(func=cmd_lint_plan)

    s = sub.add_parser("select", help="categories whose touches[] hit a diff")
    s.add_argument("--drivers")
    s.add_argument("--tier")
    s.add_argument("--changed-from", dest="changed_from")
    s.set_defaults(func=cmd_select)

    d = sub.add_parser("drivers", help="drivers a diff plans (_PATH_ROWS)")
    d.add_argument("--changed-from", dest="changed_from")
    d.set_defaults(func=cmd_drivers)

    lt = sub.add_parser("long-plan", help="JSON long-tier jobs: {runner: [job]}")
    lt.add_argument("--cases", help="case ids, space separated (blank = all)")
    lt.set_defaults(func=cmd_long_plan)

    pp = sub.add_parser("parts-plan", help="sim_parts.yml's night as GITHUB_OUTPUT lines")
    pp.add_argument("--run-cases", choices=("true", "false"), required=True,
                    help="run the cases (SIM_PARTS_RUNNER or a dispatch), else lint only")
    pp.add_argument("--cases", help="case ids, space separated (overrides the rotation)")
    pp.add_argument("--date", help="YYYY-MM-DD whose rotation runs (default: today, UTC)")
    pp.set_defaults(func=cmd_parts_plan)

    e = sub.add_parser("expr", help="the pytest -m expression a matrix cell runs")
    e.add_argument("--cell", required=True, help="category, or categories joined with +")
    e.add_argument("--driver", required=True, help="driver marker, or host")
    e.add_argument("--tier", help="the tiers the cell was planned for (blank: every tier)")
    e.set_defaults(func=cmd_expr)

    sub.add_parser("lint", help="validate the test cases").set_defaults(func=cmd_lint)
    sub.add_parser("engines", help="the cases that stay on Verilator, and why"
                   ).set_defaults(func=cmd_engines)
    sub.add_parser("perf-varies", help="the cases whose PERF totals vary run to run, and why"
                   ).set_defaults(func=cmd_perf_varies)

    ls = sub.add_parser("lint-scope", help="what of rtl-lint a diff needs: full, changed or none")
    ls.add_argument("--changed-from", dest="changed_from")
    ls.set_defaults(func=cmd_lint_scope)

    bd = sub.add_parser("baseline-design", help="whether a diff runs the baseline-design job: true or false")
    bd.add_argument("--changed-from", dest="changed_from")
    bd.set_defaults(func=cmd_baseline_design)

    r = sub.add_parser("rtl-lint", help="Verilator's lint of the RTL builds that run on another engine")
    r.add_argument("--xlen")
    r.add_argument("--list", action="store_true", help="print the builds, lint none")
    r.add_argument("--runner", choices=LINT_RUNNERS, default="hosted",
                   help="lint the builds this runner lints: hosted (ci.yml), or self-hosted, the "
                        "sim_gate images (sim_parts.yml)")
    r.add_argument("-j", "--jobs", type=int)
    r.add_argument("--shard", help="i/n: lint every n-th build from the i-th")
    r.add_argument("--lint-self-hosted-only", action="store_true",
                   help="with --runner self-hosted, only the builds of the cases that say "
                        "lint_self_hosted, not the sim_gate images")
    r.add_argument("--changed-from", dest="changed_from",
                   help="lint only the builds the test cases at this commit did not have")
    r.add_argument("--mem-gb", type=float, help="the memory the lints share (default: MemAvailable)")
    r.add_argument("--report", help="write one row per lint: case, sim dir, status, seconds, max RSS (KB), environment")
    r.set_defaults(func=cmd_rtl_lint)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
