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
VALID_CHECK = {"model_parity", "perf_gate"}

# Tiers that must be asked for BY NAME. An empty --tier means "everything" (the
# nightly), and everything is what ci.yml's matrix can run as a CELL -- these
# cannot be. `fpga` needs a licensed Vivado and hours of a whole machine;
# `asic` needs 1-2 hours PER DUT, which is a fan-out of standalone jobs, not one
# cell; `timing_gpu` (Beacon on the whole GPU) needs 36-43 GB per build. Each has
# its own workflow (.github/workflows/{fpga,asic,logic}_gate.yml). `apps` runs
# third-party application binaries (the PowerVR SDK examples) that a hosted
# runner does not have. `long` holds cases that each outlive a hosted runner's
# 6 h job limit (the Vulkan scenarios on software raster, 3-10 h each); they run
# on the self-hosted runner (.github/workflows/long_tier.yml). Opting in is
# explicit, never implied.
OPT_IN_TIERS = {"fpga", "asic", "timing_gpu", "apps", "long"}

# A driverless case's `trigger`: the planner selector it is planned with, and
# the driver whose cells it follows (None: none). `rtl` runs whenever the RTL is
# exercised (the rtlsim cells: every pull request, a push whose diff forces
# rtlsim in), and _DRIVER_PATHS also forces it in by itself for the gates' own
# inputs. `profile` (the SimX build of every hardware profile) follows no
# driver: it runs only when _DRIVER_PATHS forces it in, or in a run that
# selects every driver.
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

# All-features model parity: a model_parity case in a file (or entry) that sets
# `allfeat: true` also runs as `<id>-allfeat`, with every graphics feature of the
# gfx synthesis DUT built in, at XLEN 32 and 64. The set is gfx_CFG's feature
# flags in hw/syn/{yosys,xilinx}/dut/catalog.mk; lint holds the two equal, so a
# feature added to the DUT cannot be missing from the parity gate.
ALLFEAT_CONFIGS = ("-DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_ENABLE "
                   "-DVX_CFG_TEX_FMT_BPTC_ENABLE "
                   "-DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE "
                   "-DVX_CFG_EXT_GEOM_ENABLE -DVX_CFG_EXT_OM_ENABLE "
                   "-DVX_CFG_EXT_OM_SRGB_ENABLE -DVX_CFG_EXT_RTU_ENABLE "
                   "-DVX_CFG_EXT_DXA_ENABLE")
# gfx_CFG flags that set the DUT's shape and memory system, not a feature.
_DUT_SHAPE_FLAGS = ("VX_CFG_NUM_THREADS", "VX_CFG_NUM_WARPS", "VX_CFG_NUM_CORES",
                    "VX_CFG_SOCKET_SIZE", "VX_CFG_PLATFORM_MEMORY_NUM_BANKS",
                    "VX_CFG_L2_ENABLE", "VX_CFG_L2_SIZE")
# make-run variables that switch a feature of the set off.
_ALLFEAT_OFF_VARS = {"NO_TEX": "1", "NO_RASTER": "1", "NO_OM": "1",
                     "TEX_FMT": "0", "TEX_FMT_BPTC": "0"}
_ALLFEAT_TIER = "full"

# Per-case wall times (seconds, per xlen) measured by a CI run, recorded by
# ci/record_runtimes.py from the run's junit reports. A cell whose recorded total
# exceeds SHARD_BUDGET_S is split into shards balanced on them, so no cell runs
# into the 170-minute interrupt of its pytest (ci.yml). The same cases run up to
# 1.8x slower on one runner than on another, so a shard is planned 1.8x under it.
RUNTIMES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes.json")
SHARD_BUDGET_S = 90 * 60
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
        # Why the case runs on Verilator whatever the run's engine (ENGINE_DRIVERS).
        self.verilator_only = entry.get("verilator_only", defaults.get("verilator_only", ""))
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
        # a long case added under a new id still gets a cell of its own. An
        # -allfeat variant takes its authored case's `allfeat_est_s`.
        est = entry.get("est_s", defaults.get("est_s", 0))
        if isinstance(est, dict):
            self.est_s = {int(k): int(v) for k, v in est.items()}
        else:
            self.est_s = {x: int(est) for x in self.xlens} if est else {}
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
        # model_parity of the geometry front end: its passes' records and
        # small-primitive culls must match and its busy cycles agree within the
        # case tolerance (SimX's [VXLAUNCH] launch log, VX_SIMX_LAUNCH_LOG=1,
        # against the RTL's [VXGEOM] pass lines). The unit works while the cores
        # wait for its records, which the cores' cycle counters do not charge, so
        # the PERF summary alone cannot see its timing.
        self.parity_geom = bool(entry.get("parity_geom", defaults.get("parity_geom", False)))
        # The two drivers a model_parity case runs: the model, then the RTL it
        # is checked against.
        self.legs = list(entry.get("legs", defaults.get("legs", DEFAULT_PARITY_LEGS)))
        # A perf_gate case is also a parity case: its rtlsim run is checked
        # against SimX too. A measured, triaged parity failure is named here:
        # the parity checks still run and are reported, but do not fail CI.
        self.parity_known_issue = entry.get("parity_known_issue", "")
        # `report`: a parity case's cycles are printed, not checked -- legs whose
        # host paces the device by wall-clock time (xrtsim's free-running ticker)
        # differ in cycles from run to run on any engine; instructions and the
        # result stay exact.
        self.parity_cycles = entry.get("parity_cycles", defaults.get("parity_cycles", "gate"))
        # `perf_varies: <reason>`: the run's PERF totals (instructions, cycles)
        # differ from run to run on any engine, so they cannot be gated or
        # compared between engines -- only the result is. No check may use them.
        self.perf_varies = entry.get("perf_varies", defaults.get("perf_varies", ""))
        # an `-allfeat` variant: what it changed in the authored case (printed by
        # the runner, so a run shows which of the case's flags it overrode)
        self.allfeat_note = entry.get("_allfeat_note", "")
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
        self.env = {k: str(v) for k, v in dict(entry.get("env", {})).items()}
        # A script case whose output is its report (a gate's verdict table)
        # streams it into the CI log; pytest otherwise shows a passing case's
        # output nowhere.
        self.stream = bool(entry.get("stream", defaults.get("stream", False)))
        # Stable, unique id: <category>:<authored-id>:<marker-driver>
        self.id = "{}:{}:{}".format(category, entry["id"], self.marker_driver)
        # an `-allfeat` variant: the id of the case it derives from
        base = entry.get("_allfeat_base")
        self.allfeat_base = "{}:{}:{}".format(category, base, self.marker_driver) if base else ""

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
        return (self.driver, self.configs, self.sim_tool())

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


def _macro(tok):
    """The macro a -D flag defines (-DVX_CFG_X=1 -> VX_CFG_X), else None."""
    return tok[2:].split("=", 1)[0] if tok.startswith("-D") else None


def allfeat_configs(configs):
    """(configs, note) of a case's all-features variant.

    Every flag of ALLFEAT_CONFIGS is set, in its order, so every variant of the
    same shape shares one sim build. A value the case gives a flag of the set
    itself is kept. A `<X>_DISABLE` that switches a feature of the set off is
    dropped. The case's other flags (its debug controls, slot counts) follow
    unchanged.
    """
    feats = ALLFEAT_CONFIGS.split()
    names = {_macro(t) for t in feats}
    own = {_macro(t): t for t in configs.split() if _macro(t)}
    out, kept, dropped = [], [], []
    for f in feats:
        t = own.get(_macro(f), f)
        if t != f:
            kept.append(t)
        out.append(t)
    for t in configs.split():
        m = _macro(t)
        if m in names:
            continue
        if m and m.endswith("_DISABLE") and m[:-len("_DISABLE")] + "_ENABLE" in names:
            dropped.append(t)
            continue
        out.append(t)
    note = []
    if kept:
        note.append("case value kept: " + " ".join(kept))
    if dropped:
        note.append("dropped: " + " ".join(dropped))
    return " ".join(out), "; ".join(note)


def _allfeat_variant(entry, defaults):
    """The `<id>-allfeat` entry of a model_parity entry (see ALLFEAT_CONFIGS)."""
    v = copy.deepcopy(entry)
    v.pop("allfeat_only", None)
    configs, note = allfeat_configs(_merge_configs(defaults.get("configs", ""), entry))
    v.pop("configs+", None)
    v["configs"] = configs
    vars_ = dict(v.get("vars", {}))
    off = sorted(k for k, val in vars_.items()
                 if k in _ALLFEAT_OFF_VARS and _ALLFEAT_OFF_VARS[k] == str(val))
    for k in off:
        del vars_[k]
        note = "; ".join(filter(None, [note, "dropped var " + k]))
    if "vars" in v:
        v["vars"] = vars_
    v["id"] = entry["id"] + "-allfeat"
    # Both widths unless the case is pinned to one (64 threads need RV64's
    # 64-bit thread masks).
    v["xlen"] = list(entry.get("xlen", [32, 64]))
    v["tier"] = _ALLFEAT_TIER
    v["known_issue"] = ""
    v["_allfeat_note"] = note
    v["_allfeat_base"] = entry["id"]
    # The authored case's est_s weighs a run on its own sim; the variant builds
    # and runs the all-features one, so it takes `allfeat_est_s` instead.
    v.pop("est_s", None)
    if "allfeat_est_s" in v:
        v["est_s"] = v.pop("allfeat_est_s")
    return v


def gfx_cfg_features(catalog):
    """The feature flags of gfx_CFG in a DUT catalog.mk (shape flags dropped)."""
    with open(catalog) as fh:
        text = fh.read().replace("\\\n", " ")
    m = re.search(r"^gfx_CFG\s*:=(.*)$", text, re.M)
    if not m:
        return None
    return {t for t in m.group(1).split() if _macro(t) not in _DUT_SHAPE_FLAGS}


# Each synthesis gate and the catalog its builds are made from; logic_gate's
# builds are made from the flow of each platform they list.
_GATE_FLOWS = (("fpga_gate", "xilinx"), ("asic_gate", "yosys"))
_PLATFORM_GATE = "logic_gate"
# The TEX build knobs every TEX entry of one flow sets alike: on the Xilinx flow
# explicitly (the U55C TEX), on the ASIC flow at the toml defaults.
_TEX_KNOBS = ("VX_CFG_TEX_DEC_STAGES", "VX_CFG_TEX_WIDE_STAGES")
# Knobs the toml derives from the flow's target ($VIVADO), as it does the FPU
# latencies: a gate entry or catalog that set one would build another target's
# unit than the flow ships.
_TARGET_KNOBS = ("VX_CFG_TEX_XCUTS",)


def catalog_cfgs(catalog):
    """Every <dut>_CFG of a DUT catalog.mk as its -D flags, $(x_CFG) expanded."""
    with open(catalog) as fh:
        text = fh.read().replace("\\\n", " ")
    raw = {m.group(1): m.group(2) for m in
           re.finditer(r"^(\w+)_CFG\s*:?=(.*)$", text, re.M)}

    def expand(s, depth=0):
        if depth > 8:
            return s
        return re.sub(r"\$\((\w+)_CFG\)",
                      lambda m: expand(raw.get(m.group(1), ""), depth + 1), s)
    return {k: expand(v).split() for k, v in raw.items()}


def _defines(flags):
    """-D flags as {macro: value}, the last definition winning."""
    d = {}
    for t in flags:
        if t.startswith("-D"):
            k, _, val = t[2:].partition("=")
            d[k] = val if val else "1"
    return d


def _profile_defines(root, name):
    """The VX_CFG_* settings of profiles/<name>.json, which a build's configs override."""
    d = {}
    if not name:
        return d
    with open(os.path.join(root, "profiles", name + ".json")) as fh:
        prof = json.load(fh)
    for sect in prof.values():
        if isinstance(sect, dict):
            for k, v in sect.items():
                if k.startswith("VX_CFG_"):
                    d[k] = str(int(v)) if isinstance(v, bool) else str(v)
    return d


def _gate_build_sets(root):
    """(label, flow, builds) per synthesis gate, and per platform of the
    platform gate: the builds each flow's catalog makes."""
    out = []
    for gate, flow in _GATE_FLOWS:
        spec = os.path.join(root, "ci", "testcases", gate + ".yaml")
        if os.path.exists(spec):
            with open(spec) as fh:
                out.append((gate, flow, yaml.safe_load(fh).get("builds") or []))
    spec = os.path.join(root, "ci", "testcases", _PLATFORM_GATE + ".yaml")
    if os.path.exists(spec):
        with open(spec) as fh:
            doc = yaml.safe_load(fh)
        for name, p in (doc.get("platforms") or {}).items():
            m = re.fullmatch(r"hw/syn/(\w+)/dut", str((p or {}).get("flow", "")))
            if m:
                out.append(("{}[{}]".format(_PLATFORM_GATE, name), m.group(1),
                            [b for b in doc.get("builds") or []
                             if name in (b.get("platforms") or ())]))
    return out


def lint_platforms(root):
    """The platform gate's manifest, and each build's platforms and per-platform
    overrides (ci/synth_gate.py platform_errors)."""
    import synth_gate
    spec = os.path.join(root, "ci", "testcases", _PLATFORM_GATE + ".yaml")
    with open(spec) as fh:
        doc = yaml.safe_load(fh)
    return ["{}: {}".format(_PLATFORM_GATE, e) for e in synth_gate.platform_errors(doc)]


def lint_config_knobs(cases, root):
    """Every -DVX_CFG_* a case or a gate entry sets names a knob of VX_config.toml.

    gen_config.py rejects such a build; the lint names the case before any
    build, by the same rule (gen_config.unknown_knobs).
    """
    import gen_config
    cfg = gen_config._load_config(os.path.join(root, "VX_config.toml"))
    sources = [(c.id, _subst(c.configs, c.xlens[0])) for c in cases]
    seen = set()
    for gate, _flow, builds in _gate_build_sets(root):
        gate = gate.split("[")[0]
        for b in builds:
            where = "{}:{}".format(gate, b["id"])
            if where in seen:
                continue
            seen.add(where)
            sources.append((where, b.get("configs") or ""))
            for plat in ("fpga", "asic"):
                over = b.get(plat)
                if isinstance(over, dict) and over.get("configs"):
                    sources.append(("{}[{}]".format(where, plat), over["configs"]))
    errors = []
    for where, configs in sources:
        for knob in gen_config.unknown_knobs(cfg, gen_config._parse_defines(configs.split())):
            errors.append("{}: configs set {}, which VX_config.toml does not define "
                          "(renamed or removed?)".format(where, knob))
    return errors


def lint_gate_tex(root):
    """TEX gate entries against ALLFEAT_CONFIGS and against each other; no gate
    entry sets a knob the toml derives from the target."""
    errors = []
    want = _defines(t for t in ALLFEAT_CONFIGS.split() if "_TEX_" in t)
    for gate, flow, builds in _gate_build_sets(root):
        cat = os.path.join(root, "hw", "syn", flow, "dut", "catalog.mk")
        if not os.path.exists(cat):
            continue
        cfgs = catalog_cfgs(cat)
        knobs = {}
        for b in builds:
            d = _profile_defines(root, b.get("profile"))
            d.update(_defines(cfgs.get(b["dut"], []) + (b.get("configs") or "").split()))
            where = "{}:{}".format(gate, b["id"])
            for k in _TARGET_KNOBS:
                if k in d:
                    errors.append("{}: sets {}, which the toml derives from the target".format(
                        where, k))
            if d.get("VX_CFG_EXT_TEX_ENABLE", "0") == "0":
                continue
            for k, v in want.items():
                if d.get(k) != v:
                    errors.append("{}: TEX entry builds {}={}, ALLFEAT_CONFIGS has {}".format(
                        where, k, d.get(k, "(unset)"), v))
            knobs[b["id"]] = tuple(d.get(k) for k in _TEX_KNOBS)
            if flow == "xilinx":
                unset = [k for k in _TEX_KNOBS if k not in d]
                if unset:
                    errors.append("{}: U55C TEX entry leaves {} to the toml".format(
                        where, " ".join(unset)))
        ref = knobs.get("tex")
        for bid, kv in knobs.items():
            if ref is not None and kv != ref:
                errors.append("{}:{}: TEX knobs {} differ from the tex entry's {}".format(
                    gate, bid, dict(zip(_TEX_KNOBS, kv)), dict(zip(_TEX_KNOBS, ref))))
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
        # `allfeat_only: true`: the authored run is a perf_gate case's run,
        # whose parity check already covers it, so only its -allfeat variant runs.
        if not raw.get("allfeat_only"):
            raws.append(raw)
        elif raw.get("check") != "model_parity" or \
                not raw.get("allfeat", defaults.get("allfeat", False)):
            raise ValueError("{}: {}: allfeat_only needs a model_parity case with "
                             "allfeat on".format(path, raw.get("id")))
        if raw.get("check") == "model_parity" and \
                raw.get("allfeat", defaults.get("allfeat", False)):
            raws.append(_allfeat_variant(raw, defaults))
    for raw in raws:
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

# A changed file under one of these prefixes FORCES the listed sim driver(s)
# into the run regardless of the event tier — the RTL is shared by every sim
# backend and simx (a separate C++ model) cannot exercise it, so an RTL change
# with simx-only coverage is effectively untested. rtlsim is the cheapest driver
# that elaborates the RTL; AFU/host-surface paths additionally need xrt/opae.
_DRIVER_PATHS = [
    ("hw/rtl/afu/", ("rtlsim", "xrt", "opae", "kria")),
    ("hw/rtl/display/", ("rtlsim", "kria")),
    ("hw/rtl/", ("rtlsim",)),
    ("hw/dpi/", ("rtlsim",)),
    ("sim/rtlsim/", ("rtlsim",)),
    ("sim/xrtsim/", ("xrt", "kria")),
    ("sim/kriasim/", ("kria",)),
    ("sim/common/video_sink", ("kria",)),
    ("sim/opaesim/", ("opae",)),
    # The RTL engines' build rules and the Verilator flags (and lint) every
    # driver build takes.
    ("sim/engine.mk", ("rtlsim", "xrt", "opae")),
    ("sim/common.mk", ("rtlsim", "xrt", "opae")),
    ("third_party/cvfpu/", ("rtlsim",)),
    ("third_party/hardfloat/", ("rtlsim",)),
    # Config inputs regenerate the RTL parameters, so exercise the RTL too, and
    # can break a hardware profile's build.
    ("VX_config.toml", ("rtlsim", "profile")),
    ("profiles/", ("rtlsim", "profile")),
    ("VX_types.toml", ("rtlsim",)),
    ("vortex_opae.toml", ("opae",)),
    # The logic gate's DUT wrappers, flows, spec and baselines: its cases
    # (trigger: rtl) without the rtlsim cells.
    ("hw/unittest/", ("rtl",)),
    ("hw/syn/xilinx/", ("rtl",)),
    ("hw/syn/yosys/", ("rtl",)),
    ("hw/syn/libs/", ("rtl",)),
    ("ci/synth_gate.py", ("rtl",)),
    ("ci/logic_gate.py", ("rtl",)),
    ("ci/testcases/logic_gate.yaml", ("rtl",)),
    ("ci/baselines/synthesis/beacon", ("rtl",)),
    # Every hardware profile's SimX build and its kernels (trigger: profile).
    ("sim/simx/", ("profile",)),
    ("ci/testcases/profiles.yaml", ("profile",)),
]


def drivers_for_changes(changed):
    """Driver markers and triggers a diff forces in (path->driver escalation):
    the names `matrix --drivers` selects cells by."""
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
        # A triggered case is planned with its trigger's driver, or by name.
        if drivers and (c.trigger not in drivers and TRIGGERS.get(c.trigger) not in drivers
                        if c.trigger else c.marker_driver not in drivers):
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


def case_timeout(case, xlen):
    """Seconds after which a run of `case` is killed, or None for no limit: the
    case's own `timeout` (or VX_CI_CASE_TIMEOUT), else, with
    VX_CI_CASE_TIMEOUT_FACTOR set, that multiple of the wall time CI recorded
    for the case (ci/runtimes.json, else its est_s) plus its sim group's build,
    which the case may be the one to pay, and no less than
    VX_CI_CASE_TIMEOUT_MIN (default 1800 s), so a hang fails its case, not the
    job."""
    if case.timeout:
        return case.timeout
    factor = float(os.environ.get("VX_CI_CASE_TIMEOUT_FACTOR", "0") or 0)
    if not factor:
        return None
    base = load_runtimes(xlen).get(case.id) or case.est_s.get(int(xlen), 0)
    group, build, _, _ = _recorded_costs(xlen)
    base += build.get(group.get(case.id), 0)
    return max(int(os.environ.get("VX_CI_CASE_TIMEOUT_MIN", "1800") or 1800), int(factor * base))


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
    """The matrix cell a case runs in: its check's cell for a check case (see
    cmd_matrix), its category's otherwise."""
    return case.check or case.category


_INDEX = {}


def _case_index():
    """{case id: Spec} of the catalog."""
    if not _INDEX:
        for c in load_all():
            _INDEX.setdefault(c.id, c)
    return _INDEX


def shard_budget(case_ids):
    """The per-shard budget of the cell `case_ids` make up."""
    case = next((_case_index().get(i) for i in case_ids), None)
    return CELL_SHARD_BUDGET_S.get(cell_name(case), SHARD_BUDGET_S) if case else SHARD_BUDGET_S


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
    ci/record_runtimes.py holds apart from the case's own time."""
    try:
        with open(RUNTIMES_FILE) as fh:
            return json.load(fh).get("build", {}).get(str(xlen), {})
    except OSError:
        return {}


_RECORDED = {}


def _recorded_costs(xlen):
    """What `xlen` records, by sim group: ({case id: group}, {group: build s},
    {group: build s of a time that holds it}, {case id: run s}).

    A group's build is the longest its cases paid. A case recorded with its
    build left in its time (no record says which case paid it) holds the build
    in its run: a group of such cases weighs right as one piece. A piece cut
    from it is charged the group's top-decile time over its median, since the
    cases that paid the build, one per shard the group ran in, are its longest."""
    key = (RUNTIMES_FILE, int(xlen))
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
    other xlen, else the time of the case an -allfeat variant derives from,
    else DEFAULT_CASE_S. A group this xlen records no build for takes the one
    the other xlen records for its cases' group.
    """
    x = int(xlen)
    other = {32: 64, 64: 32}.get(x)
    _, build, held, run = _recorded_costs(x)
    ogroup, obuild, _, orun = _recorded_costs(other) if other else ({}, {}, {}, {})
    est = case_estimates(x)
    index = _case_index()
    runs, groups, builds, cuts = {}, {}, {}, {}
    for i in case_ids:
        base = index[i].allfeat_base if i in index else ""
        runs[i] = next(v for v in (run.get(i), est.get(i), orun.get(i), run.get(base),
                                   orun.get(base), DEFAULT_CASE_S) if v is not None)
        g = groups[i] = sim_group(i, x)
        builds[g] = build[g] if g in build else \
            max(builds.get(g, 0), obuild.get(ogroup.get(i), 0))
        cuts[g] = max(builds[g], held.get(g, 0))
    return runs, groups, builds, cuts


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
    budget = shard_budget(case_ids)
    members = {}
    for i in sorted(case_ids):
        members.setdefault(group[i], []).append(i)
    pieces, cost = {}, {}
    for g, ids in members.items():
        n, b = 1, build[g]
        while True:
            where, load = _lpt({i: run[i] for i in ids}, n)
            if n >= len(ids) or b + max(load) <= budget:
                break
            n, b = n + 1, cut[g]
        for k in range(n):
            piece = [i for i in ids if where[i] == k]
            if piece:
                pieces[piece[0]], cost[piece[0]] = piece, b + load[k]
    n = shards or max(1, math.ceil(sum(cost.values()) / budget))
    while True:
        where, load = _lpt(cost, n)
        if shards or n >= len(cost) or max(load) <= max(budget, max(cost.values())):
            break
        n += 1
    return n, {i: where[k] for k, p in pieces.items() for i in p}


def cell_expr(name, driver):
    """The pytest -m expression a matrix cell runs.

    A host cell holds a category's driverless cases only: its driver cases run in
    their own driver's cell, and without the exclusion a host cell re-ran all of
    them. A check's cases run once, in the check's cell, so every other cell
    excludes them. An opt-in tier's cases are never planned into a cell, and
    naming the category opts them in at collection, so the cell excludes them.
    """
    expr = name
    if driver == "host":
        expr += " and not ({})".format(" or ".join(DRIVER_MARKERS))
    else:
        expr += " and " + driver
    for check in sorted(VALID_CHECK):
        if check != name:
            expr += " and not " + check
    # Only tiers some case uses are registered markers (--strict-markers).
    for tier in sorted(OPT_IN_TIERS & {c.tier for c in load_all()}):
        expr += " and not " + tier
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
        shards, _ = shard_plan(members.get(key, []), key[2])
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
    changed = None if not ref or set(ref) <= set("0") else _changed_files(ref)
    engines = {driver_marker(d) for d in ENGINE_DRIVERS}
    if changed is None or drivers_for_changes(changed) & engines or "ci/testcase.py" in changed:
        print("full")
    elif any(f.startswith("ci/testcases/") or _test_makefile(f) for f in changed):
        print("changed")
    else:
        print("none")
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
    config = os.path.join(perf_baseline._source_root(), "VX_config.toml")
    resolved = []
    for xlen in case.xlens:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gen_config.main(["-c", config, f"--cflags={flags} -DVX_CFG_XLEN={xlen}"])
        resolved.append(tuple(sorted(out.getvalue().split())))
    app_defines = sorted(t for t in flags.split() if not t.startswith("-DVX_CFG_"))
    return (case.app, case.args, case.flags, tuple(resolved),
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
            env = tuple(sorted(c.env.items()))
            todo.append((c.id, drv, _app_dir(c, root), " ".join(dict.fromkeys(defs)), make_vars, env))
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
        key = ("sim/" + _DRIVER_TO_SIMDIR[drv], tuple(sorted(menv.items())))
        points.setdefault(key, cid)
    return points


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
    ones. --shard i/n lints every n-th build, so the large ones spread out."""
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    xlen = int(args.xlen or os.environ.get("VX_XLEN", 32))
    points = rtl_lint_set(load_all(), xlen)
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
                base = rtl_lint_set([c for c in load_all(base_dir) if unchanged(c)],
                                    xlen) if base_dir else None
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

    rows, retry = [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(lambda it: lint(it, share if jobs > 1 else None), items):
            (retry if r[1] and jobs > 1 else rows).append(r)
    rows += [lint(r[0]) for r in retry]   # alone, with all of the memory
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
    print("rtl-lint: {} builds, {} failed (xlen {}{})".format(
        len(rows), failed, xlen, ", shard " + args.shard if args.shard else ""))
    return 1 if failed else 0


def cmd_lint(args):
    cases = load_all()
    errors, seen = [], {}

    # A file, or a directory of files, is named after the SUITE it holds. A
    # check (`perf_gate`, `model_parity`) is a marker carried by cases across
    # many suites, never a file or a category: a name collision would let a
    # category rename decide whether a gate runs at all. A driver or tier name
    # is a marker too, so `-m "<category> and <driver>"` must not repeat one.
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
            # The perf baseline is an rtlsim number, so a perf case's parity
            # reference leg is its rtlsim run.
            if c.check == "perf_gate" and split_leg(c.legs[-1])[0] != "rtlsim":
                errors.append("{}: a perf_gate case's parity legs must end with "
                              "rtlsim, the run its baseline measures".format(c.id))
        errors.extend(lint_engine(c))
        if c.parity_known_issue and (not c.check
                                     or not isinstance(c.parity_known_issue, str)):
            errors.append("{}: parity_known_issue is a reason string, on a "
                          "perf_gate or model_parity case".format(c.id))
        if c.parity_cycles not in ("gate", "report"):
            errors.append("{}: parity_cycles is gate or report".format(c.id))
        elif c.parity_cycles != "gate" and c.check != "model_parity":
            errors.append("{}: parity_cycles needs check: model_parity".format(c.id))
        if not isinstance(c.perf_varies, str):
            errors.append("{}: perf_varies is a reason string".format(c.id))
        elif c.perf_varies and c.check:
            errors.append("{}: perf_varies: its PERF totals cannot be gated, so "
                          "no {} check".format(c.id, c.check))
        if c.parity_geom and c.check != "model_parity":
            errors.append("{}: parity_geom needs check: model_parity".format(c.id))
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
    # The all-features parity set is the gfx DUT's feature set, in both catalogs.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    want = set(ALLFEAT_CONFIGS.split())
    for flow in ("yosys", "xilinx"):
        cat = os.path.join(root, "hw", "syn", flow, "dut", "catalog.mk")
        if not os.path.exists(cat):
            continue
        have = gfx_cfg_features(cat)
        if have is None:
            errors.append("{}: no gfx_CFG".format(os.path.relpath(cat, root)))
        elif have != want:
            errors.append("ALLFEAT_CONFIGS differs from gfx_CFG in {}: missing {} extra {}".format(
                os.path.relpath(cat, root), sorted(have - want), sorted(want - have)))
    errors.extend(lint_config_knobs(cases, root))
    errors.extend(lint_gate_tex(root))
    errors.extend(lint_platforms(root))
    errors.extend(lint_profiles(cases, root))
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
    sub.add_parser("engines", help="the cases that stay on Verilator, and why"
                   ).set_defaults(func=cmd_engines)
    sub.add_parser("perf-varies", help="the cases whose PERF totals vary run to run, and why"
                   ).set_defaults(func=cmd_perf_varies)

    ls = sub.add_parser("lint-scope", help="what of rtl-lint a diff needs: full, changed or none")
    ls.add_argument("--changed-from", dest="changed_from")
    ls.set_defaults(func=cmd_lint_scope)

    r = sub.add_parser("rtl-lint", help="Verilator's lint of the RTL builds that run on another engine")
    r.add_argument("--xlen")
    r.add_argument("--list", action="store_true", help="print the builds, lint none")
    r.add_argument("-j", "--jobs", type=int)
    r.add_argument("--shard", help="i/n: lint every n-th build from the i-th")
    r.add_argument("--changed-from", dest="changed_from",
                   help="lint only the builds the test cases at this commit did not have")
    r.add_argument("--mem-gb", type=float, help="the memory the lints share (default: MemAvailable)")
    r.add_argument("--report", help="write one row per lint: case, sim dir, status, seconds, max RSS (KB), environment")
    r.set_defaults(func=cmd_rtl_lint)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
