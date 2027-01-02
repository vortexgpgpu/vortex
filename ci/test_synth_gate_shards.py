#!/usr/bin/env python3
"""synth_gate.py --matrix --shards: the asic gate's jobs, packed longest first
onto the least-loaded shard, weighed by the previous run's build_time_s where
it measured one and by the per-DUT estimate where it did not. A build is
admitted with the peak memory of its flow, and the lint names a yosys
impl_strategy the flow does not have. A resumed build reuses its fit-check
verdict. A re-record drops the baseline entries of builds the catalog no
longer has in that group.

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


def test_resume_reuses_the_recorded_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(TOOL, "work_dir", lambda dut_root, prefix, b: str(tmp_path / prefix))
    estimated = []
    monkeypatch.setattr(TOOL, "estimate",
                        lambda dut_root, b: estimated.append(b["id"]) or ("hier", "estimated"))

    def build():
        return {"id": "core_simt", "dut": "core", "make_configs": "-DX", "profile": "fullgpu64"}
    (tmp_path / "asic_gate_core_simt").mkdir()
    TOOL.save_flow(str(tmp_path / "asic_gate_core_simt"), dict(build(), yosys_flow="hier"))

    b = build()
    TOOL.resolve("", [b], 1, resume=True)
    assert estimated == [] and b["impl_strategy"] == "hier"
    # Without --resume the design may have changed since; with other configs,
    # the verdict is another build's.
    TOOL.resolve("", [build()], 1)
    TOOL.resolve("", [dict(build(), make_configs="-DY")], 1, resume=True)
    assert estimated == ["core_simt", "core_simt"]


def test_a_re_record_drops_the_entries_the_catalog_no_longer_builds(tmp_path):
    env = {"pdk": "asap7", "vt": "rvt", "corner": "tt", "yosys": "Yosys 0.72", "sta": "3.1.0"}
    bdir = tmp_path / "yosys"
    bdir.mkdir()
    old = {"dut": "om", "clock_mhz": 1000, "result": {}}
    # `core` left the catalog, `moved` now records under graphics; `om` is
    # rebuilt, `kept` is not run but still in the catalog.
    (bdir / "core.json").write_text(json.dumps({"core": old, "kept": old, "moved": old}))
    (bdir / "tensor.json").write_text(json.dumps({"tensor": old}))
    catalog = {"om": {"group": "graphics"}, "kept": {"group": "core"},
               "moved": {"group": "graphics"}}
    om = {"id": "om", "group": "graphics", "dut": "om", "clock_mhz": 1000, "configs": "",
          "resolved_configs": "", "xlen": 64}
    synth_gate.save_baselines(str(ROOT), TOOL, [{"build": om, "metrics": {"fmax_mhz": 1.0}}],
                              env, catalog, override=str(tmp_path))
    assert sorted(json.loads((bdir / "core.json").read_text())) == ["kept"]
    assert sorted(json.loads((bdir / "graphics.json").read_text())) == ["om"]
    assert not (bdir / "tensor.json").exists()
