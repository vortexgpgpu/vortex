"""The Vortex test case.

Every catalog entry becomes one `test_case` item (parametrization, markers and
the sim_build fixture live in ci/conftest.py). The body shells out to the
existing executor (blackbox.sh / make) and asserts a clean exit, so those stay
the execution primitives. See docs/designs/continuous_integration.md.

Every failure (and every warning the build escalates to an error) is a real, red
failure — the one exception is a case carrying a `known_issue:` reason in the
catalog, which conftest turns into a tracked xfail: it still builds and runs, but
its failure is expected and does not fail CI (and an unexpected pass shows as
XPASS). Use it only for triaged, documented breakage.

A `check: model_parity` case runs the same app/args/configs on its two `legs`
(simx and rtlsim by default) and compares the runtime's final `PERF: instrs=…,
cycles=…` summary: retired instructions must match exactly (both are
deterministic ISA-level executions, so any delta is functional divergence) and
cycles must agree within the case's `tolerance` (SimX is the timing model of the
RTL, not just a functional oracle; Foldsim is cycle-exact, so its tolerance is 0).
A case with `parity_counters` also compares that MPM class's counters.

A `check: perf_gate` case is one execution with two assertions: its rtlsim run
is compared with the recorded baseline, and the same run is the reference of a
parity check against SimX.

A gate case evaluates every one of its checks and fails once, listing all the
failed ones (ci/gate_report.py), so one fault never hides another. A case with
a `parity_known_issue:` reason still runs and reports its parity checks, but a
failed one does not fail the case.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402
import perf_baseline as pb  # noqa: E402
import gate_report as gr  # noqa: E402

# The device-level summary vx_device_dump_perf always prints (per-core lines
# have a `coreN:` prefix and don't match). cycles is max across cores.
_PERF_RE = re.compile(r"^PERF: instrs=(\d+), cycles=(\d+), IPC=", re.M)


class LegFailed(Exception):
    """A leg that produced no numbers: it exited non-zero or printed no summary."""


def _run_one(case, xlen, driver):
    """One leg: run under `driver`, return (instrs, cycles, output)."""
    argv, env = case.run_command(xlen, driver=driver)
    rc, out = tc.execute_capture(argv, env)
    if rc != 0:
        raise LegFailed("exit {}: {}".format(rc, " ".join(argv)))
    perf = _PERF_RE.findall(out)
    if not perf:
        raise LegFailed("no 'PERF: instrs=…, cycles=…' summary in output "
                        "(app must call vx_device_dump_perf)")
    instrs, cycles = perf[-1]
    return int(instrs), int(cycles), out


def _run_legs(case, xlen, drivers, verdicts):
    """Run every leg, even after one fails; {driver: (instrs, cycles, out)}."""
    results = {}
    for driver in drivers:
        try:
            results[driver] = _run_one(case, xlen, driver)
        except LegFailed as e:
            verdicts.fail("{} run".format(driver), str(e))
    return results


def parse_counters(out, prefix):
    """The raw `name=value` counters of an MPM class's device-total lines
    (`PERF: <prefix>: ...`; per-unit lines carry a `coreN:` prefix and do not
    match). Derived metrics in parentheses are dropped. Several lines share a
    prefix (the pipeline's and the off-chip `memory:` lines), so all of them
    are read, a later value of a name replacing an earlier one. A value with a
    fraction (an average such as load_lat) is a float."""
    lines = re.findall(r"^PERF: {}: (.*)$".format(re.escape(prefix)), out, re.M)
    if not lines:
        return None
    counters = {}
    for line in lines:
        raw = re.sub(r"\([^)]*\)", "", line.split(";")[0])
        for k, v in re.findall(r"(\w+)=(\d+(?:\.\d+)?)\b", raw):
            counters[k] = float(v) if "." in v else int(v)
    return counters


def rtu_invariants(c, cycles):
    """Violations of the RTU counters' definitions (empty when consistent)."""
    errs = []
    if c["hits"] > c["rays"]:
        errs.append("hits {} > rays {}".format(c["hits"], c["rays"]))
    if c["busy"] > cycles:
        errs.append("busy {} > cycles {}".format(c["busy"], cycles))
    return errs


def _counter_failures(case, model_leg, ref_leg):
    """The parity_counters mismatches of a case (empty when they agree); each
    leg is given as (driver, output, cycles)."""
    pc = case.parity_counters
    prefix = pc["prefix"]
    (m, m_out, m_cycles), (r, r_out, r_cycles) = model_leg, ref_leg
    mc = parse_counters(m_out, prefix)
    rc = parse_counters(r_out, prefix)
    if not (mc and rc):
        return ["no 'PERF: {}: ...' counter line ({}={}, {}={})".format(
            prefix, m, mc is not None, r, rc is not None)]
    fails = []
    if prefix == "rtu":
        for drv, c, cyc in ((m, mc, m_cycles), (r, rc, r_cycles)):
            fails += ["[{}] RTU counter invariant: {}".format(drv, e)
                      for e in rtu_invariants(c, cyc)]
    for name in pc.get("exact", []):
        print("PARITY: {}: {} {}={} {}={}".format(case.id, name, m, mc.get(name), r, rc.get(name)))
        if name not in mc or mc[name] != rc.get(name):
            fails.append("{} {}={} {}={}".format(name, m, mc.get(name), r, rc.get(name)))
    for name in pc.get("tolerance", []):
        s, t = mc.get(name), rc.get(name)
        gap = abs(t - s) / float(max(t, 1)) if (s is not None and t is not None) else 1.0
        print("PARITY: {}: {} {}={} {}={} gap={:.2%}".format(case.id, name, m, s, r, t, gap))
        if gap > case.tolerance:
            fails.append("{} {}={} {}={} gap={:.2%}".format(name, m, s, r, t, gap))
    return fails


def _perf_of(text, what):
    perf = _PERF_RE.findall(text)
    assert perf, "{}: no 'PERF: instrs=…, cycles=…' summary " \
                 "(app must call vx_device_dump_perf)".format(what)
    instrs, cycles = perf[-1]
    return int(instrs), int(cycles)


def _release_parity(case, xlen):
    """Run the debug case, then (xlen 32) the same run built release; both
    must report identical instructions and cycles."""
    argv, env = case.run_command(xlen)
    rc = tc.execute(argv, env)
    assert rc == 0, "{} failed (exit {}): {}".format(case.id, rc, " ".join(argv))
    if xlen != 32:
        return
    # a debug run sends its output to the --log file (blackbox.sh)
    log = next((a.split("=", 1)[1] for a in argv if a.startswith("--log=")), "run.log")
    with open(log, errors="replace") as fh:
        dbg_instrs, dbg_cycles = _perf_of(fh.read(), case.id + " [debug]")
    rel_argv = [a for a in argv if not a.startswith(("--debug", "--log="))]
    rc, out = tc.execute_capture(rel_argv, env)
    assert rc == 0, "{} [release] failed (exit {}): {}".format(
        case.id, rc, " ".join(rel_argv))
    rel_instrs, rel_cycles = _perf_of(out, case.id + " [release]")
    print("RELEASE-PARITY: {}: instrs debug={} release={}, cycles debug={} "
          "release={}".format(case.id, dbg_instrs, rel_instrs, dbg_cycles, rel_cycles))
    assert (dbg_instrs, dbg_cycles) == (rel_instrs, rel_cycles), \
        "{}: the debug build changes the run (instrs {} vs {}, cycles {} vs {}) " \
        "-- debug-only state must not reach timing".format(
            case.id, dbg_instrs, rel_instrs, dbg_cycles, rel_cycles)


def _parity_checks(case, legs, results, v):
    """SimX (the model leg) against the RTL leg: instructions exactly, cycles
    within the case tolerance, and the case's parity_counters."""
    model, ref = legs
    if model not in results or ref not in results:
        return
    model_instrs, model_cycles, model_out = results[model]
    ref_instrs, ref_cycles, ref_out = results[ref]
    known = case.parity_known_issue
    gap = abs(ref_cycles - model_cycles) / float(ref_cycles)
    print("PARITY: {}: instrs {m}={} {r}={}, cycles {m}={} {r}={}, "
          "gap={:.2%} (tolerance {:.0%})".format(
              case.id, model_instrs, ref_instrs, model_cycles, ref_cycles,
              gap, case.tolerance, m=model, r=ref))
    v.check("parity instrs", model_instrs == ref_instrs,
            "{m}={} {r}={}{}".format(
                model_instrs, ref_instrs,
                "" if model_instrs == ref_instrs
                else " (functional divergence, not a timing gap)", m=model, r=ref),
            known)
    v.check("parity cycles", gap <= case.tolerance,
            "{m}={} {r}={} gap={:.2%} (tolerance {:.0%})".format(
                model_cycles, ref_cycles, gap, case.tolerance, m=model, r=ref),
            known)
    if case.parity_counters:
        fails = _counter_failures(case, (model, model_out, model_cycles),
                                  (ref, ref_out, ref_cycles))
        v.check("parity counters", not fails,
                "; ".join(fails) or "{} agree".format(case.parity_counters["prefix"]),
                known)


def _perf_checks(case, xlen, instrs, cycles, update, v):
    """The rtlsim run against its recorded baseline. The measurement is always
    kept (gate_results/perf), so a missing or moved baseline can be recorded
    from this run."""
    pb.record(case, xlen, cycles, instrs)
    measured = "cycles={} instrs={}".format(cycles, instrs)
    if update:
        print("PERF-BASELINE: {} xlen={} record {}".format(case.id, xlen, measured))
        v.check("perf baseline", True, "recorded " + measured)
        return
    base = pb.load(case.category).get(case.id)
    ref = base.get(str(xlen)) if base else None
    if not ref:
        v.fail("perf baseline", "none at xlen {}; measured {}".format(xlen, measured))
        return
    stale = base.get("config_hash") != pb.config_hash(case)
    v.check("perf config", not stale,
            "the run's configuration changed since the baseline was recorded"
            if stale else "matches the baseline")
    v.check("perf instrs", instrs == ref["instrs"],
            "{} (baseline {}){}".format(instrs, ref["instrs"],
                                        "" if instrs == ref["instrs"]
                                        else ": the workload changed"))
    ratio = cycles / float(ref["cycles"])
    print("PERF: {}: cycles={} baseline={} ratio={:.3f} (tolerance +/-{:.0%})".format(
        case.id, cycles, ref["cycles"], ratio, pb.TOLERANCE))
    if ratio > 1 + pb.TOLERANCE:
        what = ": REGRESSION"
    elif ratio < 1 - pb.TOLERANCE:
        what = ": IMPROVEMENT beyond the ratchet, re-record to lock it in"
    else:
        what = ""
    v.check("perf cycles", not what,
            "{} (baseline {}, {:+.1%}, tolerance +/-{:.0%}){}".format(
                cycles, ref["cycles"], ratio - 1, pb.TOLERANCE, what))


def _model_parity(case, xlen):
    with gr.Verdicts(case.id) as v:
        results = _run_legs(case, xlen, case.legs, v)
        _parity_checks(case, case.legs, results, v)


def _perf_gate(case, xlen, update):
    """One execution, two assertions: the rtlsim run against its baseline,
    and SimX against that same run."""
    with gr.Verdicts(case.id) as v:
        results = _run_legs(case, xlen, case.legs, v)
        if "rtlsim" in results:
            instrs, cycles, _ = results["rtlsim"]
            _perf_checks(case, xlen, instrs, cycles, update, v)
        _parity_checks(case, case.legs, results, v)


def test_case(case, sim_build, request):
    xlen = int(os.environ.get("VX_XLEN", "32"))
    if case.check == "model_parity":
        _model_parity(case, xlen)
        return
    if case.check == "perf_gate":
        _perf_gate(case, xlen, request.config.getoption("--update-baselines"))
        return
    if case.release_parity:
        _release_parity(case, xlen)
        return
    argv, env = case.run_command(xlen)
    capture = request.config.pluginmanager.getplugin("capturemanager")
    if case.stream and capture is not None:
        with capture.global_and_fixture_disabled():
            rc = tc.execute(argv, env)
    else:
        rc = tc.execute(argv, env)
    assert rc == 0, "{} failed (exit {}): {}".format(case.id, rc, " ".join(argv))
