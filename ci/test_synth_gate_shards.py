#!/usr/bin/env python3
"""synth_gate.py --matrix --shards: the asic gate's jobs, packed longest first
onto the least-loaded shard, weighed by the previous run's build_time_s where
it measured one and by the per-DUT estimate where it did not. A build is
admitted with the peak memory of its flow, and the lint names a yosys
impl_strategy the flow does not have.

  python3 -m pytest ci/test_synth_gate_shards.py
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
import synth_gate  # noqa: E402

TOOL = synth_gate.TOOLS["yosys"]


def build(bid, dut="unknown_dut"):
    return {"id": bid, "dut": dut, "baseline": None}


def test_long_builds_run_alone_and_short_ones_share():
    times = {"big": 7200, "mid": 3600, "a": 1200, "b": 1200, "c": 600, "d": 600}
    out = synth_gate.shards([build(b) for b in times], 3, TOOL, times)
    assert [s["builds"] for s in out] == ["big", "mid", "a b c d"]
    assert [s["minutes"] for s in out] == [120, 60, 60]


def test_no_more_shards_than_builds():
    out = synth_gate.shards([build("a"), build("b")], 6, TOOL, {"a": 60, "b": 60})
    assert [s["id"] for s in out] == ["shard1", "shard2"]


def test_a_build_without_a_measured_time_weighs_its_estimate():
    # "core" is estimated in hours; an unmeasured core build is not packed as
    # if it were short.
    out = synth_gate.shards([build("c", "core"), build("x"), build("y")], 2, TOOL,
                            {"x": 600, "y": 600})
    assert out[0]["builds"] == "c"
    assert out[1]["builds"] == "x y"


def test_report_times_reads_each_measured_time(tmp_path):
    rep = tmp_path / "r.json"
    rep.write_text(json.dumps({"builds": [
        {"id": "om", "metrics": {"build_time_s": 45}},
        {"id": "cp", "metrics": {}},
    ]}))
    assert synth_gate.report_times([str(rep), str(tmp_path / "missing.json")]) == {"om": 45}


def test_a_build_that_errored_last_run_runs_alone(tmp_path):
    rep = tmp_path / "r.json"
    rep.write_text(json.dumps({"builds": [
        {"id": "hung", "metrics": None, "error": "timed out in timing"},
        {"id": "skipped", "verdict": "BUILD-FAIL", "not_started": True, "error": "not started"},
        {"id": "a", "metrics": {"build_time_s": 600}},
        {"id": "b", "metrics": {"build_time_s": 600}},
    ]}))
    times = synth_gate.report_times([str(rep)])
    assert times["hung"] == synth_gate.DIED_WEIGHT
    assert "skipped" not in times
    out = synth_gate.shards([build(b) for b in ("hung", "a", "b")], 2, TOOL, times)
    assert out[0]["builds"] == "hung"
    assert out[1]["builds"] == "a b" and out[1]["times"] == "10 10"


def _report(tmp_path, builds):
    import synth_report
    for b in builds:
        (tmp_path / ("asic_gate_%s.json" % b["id"])).write_text(json.dumps({"builds": [b]}))
    return synth_report.main([str(tmp_path)])


def test_a_build_that_did_not_run_is_neither_a_pass_nor_a_regression(tmp_path):
    # 2 leaves the commit ungated and re-arms the nightly; 1 would blame the RTL.
    assert _report(tmp_path, [{"id": "om", "verdict": "PASS"},
                              {"id": "x", "verdict": "NOT-RUN", "error": "not run"}]) == 2


def test_a_regression_still_reads_as_one(tmp_path):
    assert _report(tmp_path, [{"id": "om", "verdict": "PASS"},
                              {"id": "y", "verdict": "FAIL"}]) == 1


def test_admission_memory_follows_the_flow():
    # The unique-module flow's peak is measured; a flat core build's is not.
    assert synth_gate.mem_need({"dut": "core", "impl_strategy": "hier"}, TOOL) == 11.9
    assert synth_gate.mem_need({"dut": "core"}, TOOL) == 0


def test_lint_names_an_unknown_yosys_impl_strategy():
    doc = synth_gate.load_manifest(str(ROOT))
    assert synth_gate.platform_errors(doc) == []
    core = next(e for e in doc["builds"] if e["id"] == "core_simt")
    core["yosys"] = dict(core.get("yosys") or {}, impl_strategy="hierarchical")
    assert any("impl_strategy 'hierarchical'" in e for e in synth_gate.platform_errors(doc))
