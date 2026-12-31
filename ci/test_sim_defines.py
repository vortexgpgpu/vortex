"""ci/sim_defines.py: the CONFIGS a simulator or runtime build compiles with.

A filter that drops a name the RTL or a simulator reads would build a model
other than the one the case asks for, and every run on it would still pass.
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_defines  # noqa: E402

ROOT = sim_defines.HOME

# Preprocessor references only, by a pattern apart from the filter's own.
_V_KEYWORDS = ("ifdef|ifndef|elsif|else|endif|define|undef|include|timescale|default_nettype|resetall"
               "|line|celldefine|endcelldefine|pragma|begin_keywords|end_keywords|unconnected_drive"
               "|nounconnected_drive|__FILE__|__LINE__")
_V_REF = re.compile(r"`(?:ifdef|ifndef|elsif)\s+(\w+)|`(?!(?:%s)\b)(\w+)" % _V_KEYWORDS)
_C_REF = re.compile(r"^\s*#\s*(?:ifdef|ifndef)\s+(\w+)|defined\s*\(?\s*(\w+)", re.M)
_C_IF = re.compile(r"^\s*#\s*(?:el)?if\b(.*)$", re.M)


@pytest.fixture(scope="module")
def dropped():
    return sim_defines.kernel_only(ROOT)


def _preprocessor_refs(texts):
    refs = set()
    for ext, text in texts:
        if ext in sim_defines.VERILOG_EXTS:
            text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
            refs.update(a or b for a, b in _V_REF.findall(text))
        elif ext in sim_defines.C_EXTS:
            text = re.sub(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"", " ", text, flags=re.S)
            refs.update(a or b for a, b in _C_REF.findall(text))
            for expr in _C_IF.findall(text):
                refs.update(re.findall(r"[A-Za-z_]\w*", expr))
    return refs - {"defined"}


def _sources(*roots):
    for root in roots:
        for d, dirs, files in os.walk(os.path.join(ROOT, root)):
            dirs[:] = [x for x in dirs if not sim_defines.SKIP_DIRS.match(x)]
            for f in files:
                with open(os.path.join(d, f), errors="ignore") as fh:
                    yield os.path.splitext(f)[1], fh.read()


def test_every_macro_the_rtl_simulators_and_config_headers_test_is_kept(dropped):
    """Each macro hw/rtl, hw/dpi, the simulators, the runtime and the headers
    gen_config.py generates test (`ifdef, #if, defined()) or expand (`NAME)
    passes the filter."""
    texts = list(_sources("hw/rtl", "hw/dpi", "sim", "sw/runtime", "sw/common", "tests/unittest"))
    texts += sim_defines.generated_headers(ROOT)
    refs = _preprocessor_refs(texts)
    assert len(refs) > 100
    flags = " ".join("-D" + r for r in sorted(refs))
    assert sim_defines.sim_cflags(flags, dropped) == flags


def test_the_config_headers_tests_are_kept(dropped):
    """VX_config.vh tests target switches no source of the tree names."""
    for name in ("ASIC", "SYNTHESIS", "SV_DPI", "VIVADO", "QUARTUS", "ALTERA_S10",
                 "VX_DBG_STALL_TIMEOUT", "VX_DBG_DEBUG_LEVEL"):
        assert name not in dropped


@pytest.mark.parametrize("name", ["SIMULATION", "SV_DPI", "NDEBUG", "ASIC", "SYNTHESIS",
                                  "PERF_ENABLE", "EXT_SCHED_STALL_TIMEOUT", "VX_DBG_STALL_TIMEOUT",
                                  "VX_DBG_RTLSIM_SEED", "SIMX_FUNCTIONAL", "VERILATOR_RESET_VALUE",
                                  "VL_DEBUG", "_GLIBCXX_ASSERTIONS", "PLATFORM_MEMORY_ID_WIDTH"])
def test_switches_outside_vx_cfg_are_kept(name):
    """Among them switches only an external header or a Makefile reads."""
    assert sim_defines.build_configs("-D%s=1" % name) == "-D%s=1" % name


@pytest.mark.parametrize("name", ["ITYPE", "OTYPE", "WGMMA_NRC", "A_BLOCKMAJOR", "PIPE_N", "UMMA",
                                  "UMMA_SPARSE", "TMEM_A", "STAGES", "SWIZZLE", "SPARSE"])
def test_kernel_only_defines_are_dropped(name):
    """Kernel defines no simulator source reads, among them names the RTL uses
    only as a parameter (STAGES), in a comment (SPARSE), or as the value of an
    enum knob no source expands (UMMA: VX_CFG_TCU_TYPE UMMA)."""
    assert sim_defines.build_configs("-DVX_CFG_NUM_THREADS=8 -D%s=1" % name) == \
        "-DVX_CFG_NUM_THREADS=8"


def test_a_knob_change_keys_a_new_build_and_a_kernel_change_does_not():
    """The known-bad pair: CONFIGS that differ in a VX_CFG define stay apart,
    CONFIGS that differ in kernel defines, or in their order, meet."""
    base = "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DITYPE=fp16 -DWGMMA_NRC=32"
    knob = base.replace("NUM_THREADS=8", "NUM_THREADS=16")
    kernel = base.replace("ITYPE=fp16", "ITYPE=bf16").replace("NRC=32", "NRC=8")
    reordered = "-DWGMMA_NRC=32 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=8"
    assert sim_defines.build_configs(base) != sim_defines.build_configs(knob)
    assert sim_defines.build_configs(base) == sim_defines.build_configs(kernel) == \
        sim_defines.build_configs(reordered) == "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=8"


def test_a_later_define_replaces_an_earlier_one():
    assert sim_defines.canonical("-DVX_CFG_B=1 -DVX_CFG_A -DVX_CFG_B=2") == "-DVX_CFG_A -DVX_CFG_B=2"


def test_other_flags_pass_verbatim_and_a_U_keeps_the_order():
    assert sim_defines.build_configs("-DVX_CFG_B=2 -I/x -DITYPE=fp16 -DNDEBUG") == \
        "-I/x -DNDEBUG -DVX_CFG_B=2"
    assert sim_defines.canonical("-DVX_CFG_B -UVX_CFG_B -DVX_CFG_A") == "-DVX_CFG_B -UVX_CFG_B -DVX_CFG_A"


def test_only_vx_cfg_flags_skip_the_scan():
    assert not sim_defines.needs_scan("-DVX_CFG_A=1 -I/x")
    assert sim_defines.needs_scan("-DVX_CFG_A=1 -DITYPE=fp16")


def test_the_names_cache_hits_and_ignores_an_in_tree_build(monkeypatch):
    """A second read comes from the cache file, and writing that file inside the
    tree (an in-tree build directory) does not change its key."""
    cache = os.path.join(ROOT, "build_simkey_test", "names.json")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    try:
        monkeypatch.setattr(sim_defines, "_NAMES", {})
        first = sim_defines._names(ROOT, cache)
        monkeypatch.setattr(sim_defines, "_NAMES", {})
        monkeypatch.setattr(sim_defines, "kernel_only", lambda home: pytest.fail("cache missed"))
        assert sim_defines._names(ROOT, cache) == first
    finally:
        os.remove(cache)
        os.rmdir(os.path.dirname(cache))


def _case(configs, case_id="c"):
    import testcase
    entry = {"id": case_id, "app": "sgemm_tcu_wg", "args": "-m 64", "configs": configs, "xlen": [32]}
    return testcase.Spec("tensor_wg", entry, "rtlsim", {})


def test_the_plan_counts_one_build_for_configs_the_build_reads_alike():
    """The planner's build identity is the builds' own: configs that differ
    only in kernel defines, or in text that merges to the same flags, are one
    build; a VX_CFG change is another."""
    base = "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DITYPE=fp16 -DWGMMA_NRC=32"
    same = [base,
            "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DITYPE=bf16 -DWGMMA_NRC=8 -DUMMA",
            "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_THREADS=8"]
    other = base.replace("NUM_THREADS=8", "NUM_THREADS=16")
    sigs = {_case(c).sim_signature(32) for c in same}
    keys = {_case(c).build_key() for c in same}
    assert len(sigs) == 1 and len(keys) == 1
    assert _case(other).sim_signature(32) not in sigs
    assert _case(other).build_key() not in keys


def test_the_plan_reads_the_source_tree_from_a_build_tree(monkeypatch, tmp_path):
    """configure copies ci/ into a build tree, which holds no VX_config.toml
    and no sources: the planner reads them from config.mk's VORTEX_HOME."""
    import testcase
    configs = "-DVX_CFG_NUM_THREADS=8 -DITYPE=fp16"
    expected = testcase.build_configs(configs)
    monkeypatch.setattr(testcase, "_BUILD_CONFIGS", {})
    monkeypatch.setattr(testcase, "_VX_CONFIG", [])
    monkeypatch.setattr(testcase, "_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        testcase.build_configs(configs)
    (tmp_path / "config.mk").write_text("VORTEX_HOME ?= {}\n".format(ROOT))
    assert testcase.build_configs(configs) == expected
