"""pytest hooks + fixtures for the Vortex test cases.

Registers markers dynamically from the data, turns each test case
(ci/testcase.py) into a parametrized pytest item, and builds each sim once per
build-key. The test itself is ci/test_runner.py. No pytest config file is
needed — markers and collection are handled here. Run from a build tree:

  VX_XLEN=32 pytest ci -m "amo and simx" --strict-markers --dist=loadgroup -n auto

See docs/designs/continuous_integration.md.
"""

import filecmp
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402


def ambient_xlen():
    """The XLEN of the build tree pytest runs in (build32/ or build64/)."""
    return int(os.environ.get("VX_XLEN", "32"))


def pytest_addoption(parser):
    # sim_gate record-mode: measure and rewrite the golden cycle baselines
    # of every case with a perf verdict instead of asserting against them. Run
    # per X-EV-1 and reviewed; CI never passes this flag (every run already
    # writes its measurements to gate_results/sim_gate). See ci/sim_baseline.py.
    parser.addoption("--update-baselines", action="store_true", default=False,
                     help="sim_gate: record measured cycles into "
                          "ci/baselines/sim_gate/ instead of comparing")
    parser.addoption("--cases", default=None, metavar="IDS",
                     help="run only these case ids (space separated) of the selection: "
                          "a path-scaled CI cell's (testcase.py matrix)")
    parser.addoption("--shard", default=None, metavar="K/N",
                     help="run only shard K of N of the selected cases, split "
                          "on their recorded runtimes (ci/runtimes.json)")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep the --cases of the selection and this --shard's slice of them,
    then run cases that compile the same sim back to back. trylast: all act
    on what -m selected, which is the set the planner sized the cell from."""
    _select_cases(config, items)
    _select_shard(config, items)
    _group_by_sim(items)


def _group_by_sim(items):
    """Order cases so those with one sim build signature run consecutively.

    A sim is rebuilt whenever a case's flags differ from the previous case's, so
    a selection that alternates configs A, B, A compiles A twice. Each group
    keeps the position of its first case, and cases keep their order within it.
    """
    xlen = ambient_xlen()
    first, keys = {}, []
    for pos, item in enumerate(items):
        case = item.callspec.params.get("case") if hasattr(item, "callspec") else None
        sig = case.sim_signature(xlen) if case is not None else None
        key = sig if sig is not None else ("#", pos)   # no sim: stays in place
        first.setdefault(key, pos)
        keys.append((first[key], pos))
    order = sorted(range(len(items)), key=lambda i: keys[i])
    items[:] = [items[i] for i in order]


def _select_cases(config, items):
    spec = config.getoption("--cases")
    if spec is None:
        return
    want = set(spec.split())
    keep, drop = [], []
    for item in items:
        cid = item.callspec.id if hasattr(item, "callspec") else None
        (keep if cid in want else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


def _select_shard(config, items):
    spec = config.getoption("--shard")
    if not spec:
        return
    try:
        k, n = (int(x) for x in spec.split("/"))
    except ValueError:
        raise pytest.UsageError("--shard expects K/N, got {!r}".format(spec))
    if not 1 <= k <= n:
        raise pytest.UsageError("--shard {}: K must be in 1..N".format(spec))
    ids = [item.callspec.id for item in items if hasattr(item, "callspec")]
    _, plan = tc.shard_plan(ids, ambient_xlen(), n)
    keep, drop = [], []
    for item in items:
        cid = item.callspec.id if hasattr(item, "callspec") else None
        (keep if plan.get(cid, 0) == k - 1 else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


def pytest_sessionstart(session):
    """gate_results/ describes this session only: a measurement left by an
    earlier one would otherwise be merged into the baselines as current."""
    shutil.rmtree("gate_results", ignore_errors=True)


def pytest_sessionfinish(session):
    """Publish what the gate cases measured (gate_results/), and update the
    baselines with it under --update-baselines."""
    import gate_report
    import sim_baseline
    sim_baseline.flush(session.config.getoption("--update-baselines"))
    gate_report.write_summary()


def _build_vars():
    """(source root, XLEN, profile) for the build tree pytest is running in.

    config.mk is what configure recorded, so it is authoritative: an ambient
    XLEN in the environment may differ from the one this tree was generated
    with, and regenerating against the wrong width would report every header as
    stale.
    """
    root, xlen, profile = None, None, ""
    try:
        with open("config.mk") as fh:
            for line in fh:
                m = re.match(r"\s*VORTEX_HOME\s*[?:]?=\s*(\S+)", line)
                if m:
                    root = m.group(1)
                m = re.match(r"\s*XLEN\s*[?:]?=\s*(\S+)", line)
                if m:
                    xlen = m.group(1)
                m = re.match(r"\s*PROFILE\s*[?:]?=\s*(\S+)", line)
                if m:
                    profile = m.group(1)
    except OSError:
        pass
    return root, xlen, profile


def _assert_config_current():
    """Fail the session if the build tree's generated config is stale.

    configure regenerates <build>/{hw,sw}/*.{vh,h} from the source tomls behind
    an mtime guard, so a tree that was never re-configured after a toml edit or
    a branch switch keeps compiling against the previous configuration. Nothing
    downstream notices, because the drivers, the RTL and the stored perf
    baselines all agree with each other and disagree with the toml.
    Regeneration is byte-stable, so comparing against a fresh generation is an
    exact test.
    """
    source_root, xlen, profile = _build_vars()
    if not source_root or not xlen:
        return
    gen = os.path.join(source_root, "ci", "gen_config.py")
    tomls = sorted(glob.glob(os.path.join(source_root, "*.toml")))
    if not tomls or not os.path.exists(gen):
        return
    env = dict(os.environ)
    env["XLEN"] = xlen
    stale = []
    tmpdir = tempfile.mkdtemp(prefix="vx-cfgchk-", dir=os.getcwd())
    try:
        for toml in tomls:
            name = os.path.splitext(os.path.basename(toml))[0]
            extra = ["--resolved"] if name == "VX_types" else []
            if name == "VX_config" and profile:
                extra = ["--profile=" + profile]
            for subdir, ext, fmt in (("hw", ".vh", "verilog"), ("sw", ".h", "cpp")):
                built = os.path.join(subdir, name + ext)
                if not os.path.exists(built):
                    continue
                ref = os.path.join(tmpdir, subdir, name + ext)
                os.makedirs(os.path.dirname(ref), exist_ok=True)
                rc = subprocess.call(
                    [sys.executable, gen, "--config", toml, "--output", ref,
                     "--format", fmt] + extra, env=env)
                if rc != 0:
                    stale.append("{} (could not regenerate)".format(built))
                elif not filecmp.cmp(built, ref, shallow=False):
                    stale.append(built)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if stale:
        raise pytest.UsageError(
            "build tree is stale against the source configuration: {}. "
            "Re-run configure from this build directory before testing — "
            "results and perf baselines would otherwise describe a "
            "configuration that is no longer in the tree.".format(", ".join(stale)))


def _assert_xlen_matches():
    """Fail the session if VX_XLEN names another XLEN than the tree's: the
    tree's configure decides the width every build and run takes, so a
    mismatched VX_XLEN would otherwise run the other width under this one's
    name (case selection, baselines, reports)."""
    want = os.environ.get("VX_XLEN")
    _, have, _ = _build_vars()
    if want and have and int(want) != int(have):
        raise pytest.UsageError(
            "VX_XLEN={} but this build tree is configured for XLEN={} (config.mk): "
            "run from the build tree of that XLEN.".format(want, have))


def pytest_configure(config):
    _assert_xlen_matches()
    _assert_config_current()
    # Register every marker the test cases use, derived from the data — so adding
    # a category/driver needs no edit here. With --strict-markers this also makes
    # a typo'd `-m` expression an error instead of a silent empty selection.
    for marker in sorted({m for c in tc.load_all() for m in c.markers()}):
        config.addinivalue_line("markers", "{}: test-case selector".format(marker))


def pytest_generate_tests(metafunc):
    if "case" not in metafunc.fixturenames:
        return
    xlen = ambient_xlen()
    # An opt-in tier needs hardware or a licensed tool a general run does not
    # have (fpga: a Vivado sweep, hours of a whole machine). A bare `pytest ci`
    # -- or regression.sh --all -- must not launch it, so it is skipped unless
    # the selection asks for it by name. The planner's OPT_IN_TIERS check only
    # covers the GitHub matrix; collection is the other way in.
    selected = metafunc.config.getoption("markexpr") or ""
    params = []
    for case in tc.load_all():
        if not case.applies_to_xlen(xlen):
            continue
        marks = [getattr(pytest.mark, name) for name in case.markers()]
        if case.tier in tc.OPT_IN_TIERS and not (
                case.tier in selected or case.category in selected):
            marks.append(pytest.mark.skip(
                reason="opt-in tier '{}': select it by name to run "
                       "(-m {})".format(case.tier, case.tier)))
        if case.known_issue:
            # Tracked expected-failure: the case still builds and runs (so its
            # logs and an unexpected pass are visible as XPASS), but its failure
            # does not fail CI. strict=False tolerates an XPASS rather than
            # converting it to a hard failure.
            marks.append(pytest.mark.xfail(reason="known issue: " + case.known_issue,
                                           strict=False))
        params.append(pytest.param(case, marks=marks, id=case.id))
    metafunc.parametrize("case", params)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Record a gate case's outcome in the checkout's gate ledger
    (ci/gate_ledger.py), which ci/precheck.sh reads: its run, or the setup
    that failed before it. A skip is not a result, and does not replace one.
    Under --update-baselines a pass is a re-record."""
    rep = (yield).get_result()
    case = getattr(getattr(item, "callspec", None), "params", {}).get("case")
    if rep.when != "call" and (rep.when != "setup" or not rep.failed):
        return
    if rep.skipped and not hasattr(rep, "wasxfail"):
        return
    import gate_ledger
    if case is None or case.category not in gate_ledger.GATE_CATEGORIES:
        return
    root = _build_vars()[0]
    if not root:
        return
    if hasattr(rep, "wasxfail"):
        outcome = "xfailed" if rep.skipped else "passed"
    else:
        outcome = rep.outcome
    if outcome == "passed" and item.config.getoption("--update-baselines"):
        outcome = "recorded"
    gate_ledger.record(root, case, ambient_xlen(), outcome)


@pytest.fixture(autouse=True)
def _driver_build_time(request):
    """The seconds a case spent on sim builds, as its junit property
    `build_s`: the rows blackbox.sh and sim_build appended to VX_BUILD_TIMES
    while the case ran (cases run serially in a cell). ci/record_runtimes.py
    holds them apart from the case's own time. A case that builds no sim
    itself records none. Beside it, `store_warm` (VX_STORE_WARM, ci.yml) says
    whether the cell restored a class store of these tools: only a warm
    build is recorded as the build's cost."""
    path = os.environ.get("VX_BUILD_TIMES")
    case = getattr(getattr(request.node, "callspec", None), "params", {}).get("case")
    if not path or case is None or not case.needs_sim:
        yield
        return
    start = os.path.getsize(path) if os.path.exists(path) else 0
    yield
    secs = 0.0
    if os.path.exists(path):
        with open(path) as fh:
            fh.seek(start)
            for row in fh.read().splitlines():
                cols = row.split("\t")
                if len(cols) > 3 and cols[3] == "0":
                    secs += float(cols[2])
    # user_properties, as record_property fills it, without its warning
    # under junit_family xunit2: junitxml writes them either way.
    request.node.user_properties.append(("build_s", round(secs)))
    warm = os.environ.get("VX_STORE_WARM")
    if warm in ("0", "1"):
        request.node.user_properties.append(("store_warm", warm))


def _log_build(case, env, secs, rc):
    """A row of VX_BUILD_TIMES, in blackbox.sh's columns: driver, engine,
    seconds, exit status, app, CONFIGS."""
    path = os.environ.get("VX_BUILD_TIMES")
    if path:
        with open(path, "a") as fh:
            fh.write("\t".join([case.marker_driver or "", env.get("SIM_TOOL", "verilator"),
                                 "%.1f" % secs, str(rc), os.path.basename(case.sim_dir),
                                 env.get("CONFIGS", "")]) + "\n")


# Sim builds are deduped per (driver, configs) build-key. Cases run serially
# within a cell (parallelism is across GitHub matrix cells, each its own build
# tree), so this cache builds each sim once and successive CONFIGS never clobber
# a build that is still in use.
_BUILT = set()


@pytest.fixture
def sim_build(case):
    if not case.needs_sim:        # driverless via:script cases self-build
        return None
    # blackbox cases build their own sim at run time with the FULL flag set
    # (configs + the shape-derived -DVX_CFG_NUM_* defines that blackbox.sh
    # appends). A fixture pre-build here uses configs only, so it would compile
    # a shape-stripped config the test never runs — e.g. NUM_TEX_CORES without
    # the matching core count, which elaborates an unreachable arbiter geometry
    # and trips spurious Verilator width lints — and blackbox would rebuild it
    # anyway. Let the run own the build; the sim Makefile's flag stamp clears a
    # stale obj_dir on any flag change, so cross-config builds stay clean.
    if case.via == "blackbox":
        return None
    key = case.build_key()
    if key not in _BUILT:
        # Clean first: a new CONFIGS must not reuse the previous config's obj_dir
        # (stale Verilator state -> spurious lint errors). The regression.sh flow
        # does the same: `make -C sim/<d> clean && CONFIGS=… make -C sim/<d>`.
        tc.execute(["make", "-C", case.sim_dir, "clean"])
        argv, env = case.build_command(ambient_xlen())
        t0 = time.time()
        rc = tc.execute(argv, env)
        _log_build(case, env, time.time() - t0, rc)
        if rc != 0:
            pytest.fail("sim build failed (exit {}): {}".format(rc, " ".join(argv)))
        _BUILT.add(key)
    return key
