#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/gen_config.py's [[check]] rules: loading, evaluation and the exit status.

  python3 -m pytest ci/test_gen_config.py

The resolve cases run the repository's VX_config.toml; the loader cases write a
small config to a scratch directory. The L1 shape cases also compile the
generated C++ header, as SimX does.
"""

import os
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_config as gc  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VX_CONFIG = os.path.join(REPO, "VX_config.toml")
FPNEW_ERROR = "VX_CFG_FPU_TYPE FPNEW requires every VX_CFG_*_PE_RATIO to be 1"


def test_fpnew_with_a_ratio_above_1_is_rejected():
    with pytest.raises(ValueError, match=re.escape(FPNEW_ERROR)):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_FPU_TYPE_FPNEW -DVX_CFG_FDIV_PE_RATIO=2", xlen=32)


@pytest.mark.parametrize("cflags", [
    "-DVX_CFG_FPU_TYPE_FPNEW",
    "-DVX_CFG_FPU_TYPE_DSP -DVX_CFG_FDIV_PE_RATIO=8 -DVX_CFG_FSQRT_PE_RATIO=8",
])
def test_configurations_the_rule_allows_resolve(cflags):
    gc.resolve_config(VX_CONFIG, cflags, xlen=32)


# On Vivado and Quartus, TFR takes its second normalize cycle at every FEDP
# width (TC_K words, 2 x TC_K with FEDP2K): Beacon puts the normalize stage at
# 19 to 20 logic levels at latency 5 from 1 to 4 words. Simulation and ASIC
# keep their latencies, and a format floor above 6 still wins.
@pytest.mark.parametrize("threads, fedp2k, flow, latency", [
    (2, False, "-DVIVADO -DSYNTHESIS", 6),
    (4, False, "-DVIVADO -DSYNTHESIS", 6),
    (8, False, "-DVIVADO -DSYNTHESIS", 6),
    (2, True, "-DVIVADO -DSYNTHESIS", 6),
    (4, True, "-DVIVADO -DSYNTHESIS", 6),
    (8, True, "-DVIVADO -DSYNTHESIS", 6),
    (8, True, "-DQUARTUS -DSYNTHESIS", 6),
    (4, False, "-DQUARTUS -DSYNTHESIS", 6),
    (16, False, "-DVIVADO -DSYNTHESIS", 6),
    (32, True, "-DVIVADO -DSYNTHESIS", 6),
    (8, True, "", 4),
    (4, False, "", 4),
    (8, True, "-DASIC -DSYNTHESIS -DYOSYS", 5),
    (4, False, "-DASIC -DSYNTHESIS -DYOSYS", 5),
    (8, True, "-DVIVADO -DSYNTHESIS -DVX_CFG_TCU_SPARSE_ENABLE", 7),
])
def test_tfr_fpga_latency_takes_the_normalize_cycle_at_every_width(threads, fedp2k, flow, latency):
    flags = f"-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_THREADS={threads} {flow}"
    if fedp2k:
        flags += " -DVX_CFG_TCU_FEDP2K"
    assert gc.resolve_config(VX_CONFIG, flags, xlen=64).values["VX_CFG_TCU_LATENCY"] == latency


@pytest.mark.parametrize("shared", ["MULTI_REQ_ENABLE", "STORE_MERGE_ENABLE"])
def test_lmem_exclusive_engines(shared):
    flags = "-DVX_CFG_LMEM_WR_ROW_ENABLE"
    gc.resolve_config(VX_CONFIG, flags, xlen=32)
    with pytest.raises(ValueError, match=f"LMEM_{shared}"):
        gc.resolve_config(VX_CONFIG, flags + f" -DVX_CFG_LMEM_{shared}", xlen=32)


def test_lmem_read_engines_require_write_engines():
    with pytest.raises(ValueError, match="requires VX_CFG_LMEM_WR_ROW_ENABLE"):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_LMEM_RD_ROW_ENABLE", xlen=32)


@pytest.mark.parametrize("xlen", [32, 64])
def test_lmem_byte_merging(xlen):
    unit = "-DVX_CFG_LMEM_STORE_MERGE_UNIT=1"
    merge = "-DVX_CFG_LMEM_STORE_MERGE_ENABLE"
    with pytest.raises(ValueError, match="LMEM_STORE_MERGE_UNIT"):
        gc.resolve_config(VX_CONFIG, unit, xlen=xlen)
    with pytest.raises(ValueError, match="LMEM_STORE_MERGE_UNIT"):
        gc.resolve_config(VX_CONFIG, merge + " -DVX_CFG_LMEM_STORE_MERGE_UNIT=2", xlen=xlen)
    with pytest.raises(ValueError, match="LMEM_MULTI_REQ_ENABLE"):
        gc.resolve_config(VX_CONFIG, f"{merge} {unit} -DVX_CFG_LMEM_MULTI_REQ_ENABLE", xlen=xlen)
    gc.resolve_config(VX_CONFIG, f"{merge} {unit} -DVX_CFG_LMEM_WR_ROW_ENABLE", xlen=xlen)


@pytest.mark.parametrize("key, value", [
    ("DCACHE_WORD_SIZE", 32),
    ("DCACHE_WORD_SIZE", 0),
    ("DCACHE_CHANNELS", 3),
    ("DCACHE_CHANNELS", 0),
])
def test_invalid_coalescer_geometry_is_rejected(key, value):
    with pytest.raises(ValueError, match="VX_CFG_" + key):
        gc.resolve_config(VX_CONFIG, f"-DVX_CFG_NUM_LSU_LANES=4 -DVX_CFG_{key}={value}", xlen=32)


def test_a_platform_beat_must_hold_a_last_level_sector_and_a_memory_block():
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_MEM_BLOCK_SIZE=16 -DVX_CFG_PLATFORM_MEMORY_DATA_SIZE=16", xlen=64)
    # An L2-less build whose 32-byte L1 line is the last-level sector would fit
    # a 32-byte beat, but its 64-byte memory block does not.
    for flags in ("-DVX_CFG_PLATFORM_MEMORY_DATA_SIZE=32",
                  "-DVX_CFG_L2_ENABLE -DVX_CFG_PLATFORM_MEMORY_DATA_SIZE=32",
                  "-DVX_CFG_L1_LINE_SIZE=32 -DVX_CFG_PLATFORM_MEMORY_DATA_SIZE=32"):
        with pytest.raises(ValueError, match="VX_CFG_PLATFORM_MEMORY_DATA_SIZE must hold a whole last-level sector"):
            gc.resolve_config(VX_CONFIG, flags, xlen=64)


def test_unmerged_lanes_need_one_channel_each():
    flags = "-DVX_CFG_NUM_LSU_LANES=4 -DVX_CFG_DCACHE_WORD_SIZE=4"
    gc.resolve_config(VX_CONFIG, flags, xlen=32)
    with pytest.raises(ValueError, match="VX_CFG_DCACHE_CHANNELS"):
        gc.resolve_config(VX_CONFIG, flags + " -DVX_CFG_DCACHE_CHANNELS=2", xlen=32)


def test_two_channels_can_serve_one_wide_word():
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_NUM_LSU_LANES=8 -DVX_CFG_DCACHE_WORD_SIZE=64 "
                      "-DVX_CFG_DCACHE_CHANNELS=2", xlen=64)


def test_dxa_ports_only_need_socket_capacity_when_dxa_is_enabled():
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_ICACHE_DISABLE -DVX_CFG_DCACHE_DISABLE", xlen=32)
    with pytest.raises(ValueError, match="VX_CFG_DXA_MEM_PORTS"):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_NUM_DXA_CORES=1 -DVX_CFG_DXA_MEM_PORTS=2", xlen=32)


L1_SHAPE_KNOBS = ("VX_CFG_DCACHE_NUM_REQS", "VX_CFG_DCACHE_NUM_BANKS", "VX_CFG_L1_MEM_PORTS")


# SimX and the RTL build from the generated header and the CONFIGS overrides;
# kernels and host code get the resolved cflags. The data cache shape has to
# come out the same both ways, including where a [[param]] would resolve to 0.
@pytest.mark.parametrize("xlen, cflags", [
    (32, ""),
    (32, "-DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_DXA_ENABLE"),
    (32, "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_ISSUE_WIDTH=2"),
    (32, "-DVX_CFG_ICACHE_DISABLE -DVX_CFG_DCACHE_DISABLE"),
    (64, "-DVX_CFG_NUM_THREADS=32 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=16"),
])
def test_resolved_l1_shape_matches_the_header_the_simulators_build(tmp_path, xlen, cflags):
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    header = tmp_path / "VX_config.h"
    subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), f"--config={VX_CONFIG}",
                    "--format=cpp", f"--output={header}"], check=True)
    probe = tmp_path / "probe.cpp"
    probe.write_text('#include "VX_config.h"\n#include <cstdio>\nint main() {\n'
                     + "".join(f'  std::printf("%d\\n", int({k}));\n' for k in L1_SHAPE_KNOBS) + "}\n")
    exe = tmp_path / "probe"
    subprocess.run([cxx, "-std=c++17", f"-I{tmp_path}", f"-DVX_CFG_XLEN={xlen}", f"-DVX_CFG_XLEN_{xlen}",
                    *cflags.split(), str(probe), "-o", str(exe)], check=True)
    built = [int(v) for v in subprocess.run([str(exe)], capture_output=True, text=True,
                                            check=True).stdout.split()]
    resolved = gc.resolve_config(VX_CONFIG, cflags, xlen=xlen).values
    assert dict(zip(L1_SHAPE_KNOBS, built)) == {k: resolved[k] for k in L1_SHAPE_KNOBS}


def test_32_threads_build_two_l1_memory_ports():
    # 32 lanes x 4 B over 32 B words: 4 coalescer channels on one LSU block,
    # 4 banks, and the platform's 2 memory banks cap the ports.
    values = gc.resolve_config(VX_CONFIG, "-DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_DXA_ENABLE", xlen=32).values
    assert [values[k] for k in L1_SHAPE_KNOBS] == [4, 4, 2]


SLICE_BIND = "-DVX_CFG_L2_ENABLE -DVX_CFG_L2_SLICE_BIND=1"


@pytest.mark.parametrize("cflags", [
    "-DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1",
    "-DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=64",
])
def test_slice_binding_resolves_at_its_bounds(cflags):
    gc.resolve_config(VX_CONFIG, f"{SLICE_BIND} {cflags}", xlen=64)


@pytest.mark.parametrize("cflags, xlen", [
    ("-DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=3", 64),     # not a power of two
    ("-DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=128", 64),   # more channels than Vortex.sv binds
    ("-DVX_CFG_L2_NUM_BANKS=4", 64),                  # banks without a channel each
    ("-DVX_CFG_L2_MEM_PORTS=1", 64),                  # channels without a port each
    ("-DVX_CFG_PLATFORM_MEMORY_DATA_SIZE=32", 64),    # a block split across DRAM beats
    ("-DVX_CFG_L2_SLICE_GRANULE=2147483648", 32),     # granule and channel bits past the address
])
def test_slice_binding_without_one_channel_per_bank_is_rejected(cflags, xlen):
    with pytest.raises(ValueError, match="VX_CFG_L2_SLICE_BIND needs one L2 bank"):
        gc.resolve_config(VX_CONFIG, f"{SLICE_BIND} {cflags}", xlen=xlen)


@pytest.mark.parametrize("groups", [0, 3, 32])
def test_dram_bank_groups_outside_the_timing_geometry_are_rejected(groups):
    flags = f"-DVX_CFG_PLATFORM_MEMORY_BANK_GROUPS={groups}"
    with pytest.raises(ValueError, match="VX_CFG_PLATFORM_MEMORY_BANK_GROUPS"):
        gc.resolve_config(VX_CONFIG, flags, xlen=32)
    gc.resolve_config(VX_CONFIG, flags + " -DVX_CFG_PLATFORM_MEMORY_TYPE=GDDR6", xlen=32)


@pytest.mark.parametrize("window, ok", [(0, False), (1, True), (2147483647, True), (2147483648, False)])
def test_dram_scheduler_window_fits_ramulator(window, ok):
    flags = f"-DVX_CFG_PLATFORM_MEMORY_SCHED_WINDOW={window}"
    if ok:
        gc.resolve_config(VX_CONFIG, flags, xlen=32)
    else:
        with pytest.raises(ValueError, match="VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW"):
            gc.resolve_config(VX_CONFIG, flags, xlen=32)


@pytest.mark.parametrize("flags, ok", [
    ("-DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_NUM_WARPS=32 -DVX_CFG_ISSUE_WIDTH=1", False),  # 8192 rows
    ("-DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_ISSUE_WIDTH=1", True),   # 4096 rows
    ("-DVX_CFG_ISSUE_WIDTH=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_OPCS=8", False),      # 128 collectors
    ("-DVX_CFG_ISSUE_WIDTH=8 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_OPCS=8", True),        # 64 collectors
])
def test_register_file_fits_its_caps_word(flags, ok):
    if ok:
        gc.resolve_config(VX_CONFIG, flags, xlen=64)
    else:
        with pytest.raises(ValueError, match="the register file's caps word"):
            gc.resolve_config(VX_CONFIG, flags, xlen=64)


def test_cflags_of_a_rejected_configuration_exit_non_zero():
    p = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), f"--config={VX_CONFIG}",
                        "--cflags=-DVX_CFG_FPU_TYPE_FPNEW -DVX_CFG_FMA_PE_RATIO=2 -DVX_CFG_XLEN=32"],
                       capture_output=True, text=True, check=False)
    assert p.returncode != 0
    assert p.stdout == ""
    assert p.stderr.strip() == f"gen_config.py: error: {FPNEW_ERROR}; use the STD or DSP FPU for serialized lanes " \
                               "(VX_config.toml [[check]])"


def test_a_64_bit_profile_is_refused_by_a_32_bit_build():
    # h200s names no xlen itself: it inherits h100's 64 through h200.
    def gen(xlen):
        return subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), f"--config={VX_CONFIG}",
                               "--profile=h200s", f"--xlen={xlen}", "--merge-configs", "--cflags="],
                              capture_output=True, text=True, check=False)
    p = gen(32)
    assert p.returncode != 0
    assert "models a 64-bit machine" in p.stderr
    p = gen(64)
    assert p.returncode == 0, p.stderr


def test_a_knob_the_toml_does_not_define_is_rejected():
    # The knob VX_CFG_NUM_DXA_CORES replaced: nothing would read it.
    with pytest.raises(ValueError, match="VX_CFG_NUM_DXA_UNITS"):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_NUM_DXA_UNITS=4", xlen=32)
    p = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), f"--config={VX_CONFIG}",
                        "--cflags=-DVX_CFG_NUM_DXA_UNITS=4 -DVX_CFG_XLEN=32"],
                       capture_output=True, text=True, check=False)
    assert p.returncode != 0
    assert p.stdout == ""


@pytest.mark.parametrize("flag", [
    "-DDCACHE_DISABLE",                      # X_DISABLE of VX_CFG_DCACHE_ENABLE
    "-DNUM_THREADS=8",                       # a plain knob
    "-DFPU_TYPE_DSP",                        # <ENUM>_<value> of VX_CFG_FPU_TYPE
])
def test_a_knob_without_its_prefix_is_rejected(flag):
    # Nothing reads the bare name: the build would keep the knob's default.
    name = flag[2:].split("=")[0]
    with pytest.raises(ValueError, match=re.escape(f"use -DVX_CFG_{name}")):
        gc.resolve_config(VX_CONFIG, flag, xlen=32)


@pytest.mark.parametrize("cflags", [
    "-DVX_CFG_EXT_DXA_DISABLE",              # X_DISABLE sets X_ENABLE
    "-DVX_CFG_TCU_FEDP_TYPE_DPI",                 # <ENUM>_<value> sets <ENUM>
    "-DVX_CFG_NUM_DXA_CORES=4",              # a derived knob a case may set
    "-DUSE_DXA=1 -DWGMMA_NRC=32",            # an app's own macros are not knobs
])
def test_flags_that_name_a_knob_or_no_knob_resolve(cflags):
    gc.resolve_config(VX_CONFIG, cflags, xlen=64)


def write_config(tmp_path, check, extra=""):
    path = tmp_path / "VX_config.toml"
    path.write_text(f"""\
{extra}
[core]
VX_CFG_A = 1

[[check]]
{check}
""")
    return str(path)


def test_a_check_without_an_error_is_rejected(tmp_path):
    path = write_config(tmp_path, 'rule = "expr: $VX_CFG_A == 1"')
    with pytest.raises(ValueError, match=r"check\[0\] must hold rule"):
        gc.resolve_config(path)


def test_a_check_rule_that_is_not_an_expr_is_rejected(tmp_path):
    path = write_config(tmp_path, 'rule = "1"\nerror = "e"')
    with pytest.raises(ValueError, match=r"check\[0\] must hold rule"):
        gc.resolve_config(path)


def test_a_check_on_an_extern_is_an_error(tmp_path):
    path = write_config(tmp_path, 'rule = "expr: $VX_CFG_B > 1"\nerror = "B too small"',
                        extra='[[extern]]\nVX_CFG_N = "int"\n\n[ext]\nVX_CFG_B = "expr: $VX_CFG_N + 1"\n')
    with pytest.raises(ValueError, match=r"depends on the \[\[extern\]\] macro"):
        gc.resolve_config(path)


def test_a_broken_check_raises_its_error(tmp_path):
    path = write_config(tmp_path, 'rule = "expr: $VX_CFG_A == 1"\nerror = "A must be 1"')
    gc.resolve_config(path)
    with pytest.raises(ValueError, match="A must be 1"):
        gc.resolve_config(path, "-DVX_CFG_A=2")


@pytest.mark.parametrize("arch, buffers, engine", [
    ("WMMA", False, False),
    ("WGMMA", True, False),
    ("UMMA", True, True),
])
def test_tcu_architecture_and_fedp_are_independent(arch, buffers, engine):
    cfg = gc.resolve_config(VX_CONFIG, f"-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE "
                            f"-DVX_CFG_TCU_TYPE_{arch} -DVX_CFG_TCU_FEDP_TYPE_DPI "
                            "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_LMEM_NUM_BANKS=8", xlen=64)
    assert cfg.values["VX_CFG_TCU_FEDP_TYPE"] == "DPI"
    assert cfg.values["VX_CFG_TCU_WGMMA_ENABLE"] is buffers
    assert cfg.values["VX_CFG_TCU_UMMA_ENABLE"] is engine


def test_umma_copy_rejects_an_oversized_bank_row():
    flags = ("-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA "
             "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_TCU_FEDP2K -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_LMEM_NUM_BANKS=16")
    with pytest.raises(ValueError, match="whole bank rows"):
        gc.resolve_config(VX_CONFIG, flags, xlen=64)
    gc.resolve_config(VX_CONFIG, flags, xlen=32)


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("tcu", ["", " -DVX_CFG_EXT_TCU_ENABLE"])
def test_a_warp_is_a_power_of_two_threads(xlen, tcu):
    # 6 threads: the warp-group ALU ops and the tensor core's TC_K assume a power of two
    with pytest.raises(ValueError, match="NUM_THREADS must be a power of two"):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_NUM_THREADS=6 -DVX_CFG_NUM_LSU_LANES=2" + tcu, xlen=xlen)
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_NUM_THREADS=8" + tcu, xlen=xlen)


@pytest.mark.parametrize("xlen", [32, 64])
def test_an_issue_width_is_a_power_of_two(xlen):
    # 3 and 6 slices: SimX does not compile, and rtlsim stops at the CTA dispatch's parameter check
    for flags in ("-DVX_CFG_ISSUE_WIDTH=3", "-DVX_CFG_ISSUE_WIDTH=6 -DVX_CFG_NUM_WARPS=12"):
        with pytest.raises(ValueError, match="VX_CFG_ISSUE_WIDTH must be a power of two"):
            gc.resolve_config(VX_CONFIG, flags, xlen=xlen)
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_WARPS=16", xlen=xlen)


@pytest.mark.parametrize("xlen", [32, 64])
def test_the_tensor_core_takes_one_block_per_issue_slot(xlen):
    # VX_tcu_unit and SimX's core assert it; fewer blocks elaborated to a
    # truncated tag in the TCU's shared LSU client
    base = "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_WARPS=16"
    for blocks in (1, 2):
        with pytest.raises(ValueError, match="one TCU block per issue slot"):
            gc.resolve_config(VX_CONFIG, base + " -DVX_CFG_NUM_TCU_BLOCKS=%d" % blocks, xlen=xlen)
    gc.resolve_config(VX_CONFIG, base + " -DVX_CFG_NUM_TCU_BLOCKS=4", xlen=xlen)
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_ISSUE_WIDTH=1 -DVX_CFG_NUM_TCU_BLOCKS=1", xlen=xlen)
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_TCU_BLOCKS=1", xlen=xlen)


@pytest.mark.parametrize("xlen", [32, 64])
def test_the_swizzle_excludes_bank_row_reads_of_a(xlen):
    flags = ("-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA "
             "-DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_LMEM_NUM_BANKS=8")
    swizzle, bankrow = " -DVX_CFG_TCU_SWIZZLE_ENABLE", " -DVX_CFG_TCU_UMMA_A_BANKROW=1"
    with pytest.raises(ValueError, match="set VX_CFG_TCU_UMMA_A_BANKROW=0 with the swizzle"):
        gc.resolve_config(VX_CONFIG, flags + swizzle + bankrow, xlen=xlen)
    gc.resolve_config(VX_CONFIG, flags + swizzle, xlen=xlen)
    gc.resolve_config(VX_CONFIG, flags + bankrow, xlen=xlen)


def test_only_umma_can_drop_the_warp_datapath():
    with pytest.raises(ValueError, match="Disabling warp MMA"):
        gc.resolve_config(VX_CONFIG, "-DVX_CFG_TCU_WMMA_DISABLE", xlen=32)


@pytest.mark.parametrize("threads", [4, 8, 16, 32])
def test_doubled_k_row_limit_is_specific_to_umma(threads):
    flags = (f"-DVX_CFG_NUM_THREADS={threads} -DVX_CFG_EXT_TCU_ENABLE "
             "-DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_FEDP2K -DVX_CFG_ISSUE_WIDTH=4 "
             f"-DVX_CFG_LMEM_NUM_BANKS={threads // 2}")
    gc.resolve_config(VX_CONFIG, flags + " -DVX_CFG_TCU_TYPE_WGMMA -DVX_CFG_TCU_SWIZZLE_ENABLE", xlen=64)
    flags += " -DVX_CFG_TCU_TYPE_UMMA"
    if threads in (4, 16):
        with pytest.raises(ValueError, match="doubled K"):
            gc.resolve_config(VX_CONFIG, flags, xlen=64)
    else:
        gc.resolve_config(VX_CONFIG, flags, xlen=64)


# A boolean knob turned off reaches the HDL as the HDL reads it: -DX=0 defines
# X, and `ifdef X` (the RTL's and the generated header's test) reads that as on.
# --merge-configs (the regression apps, the Xilinx and Yosys DUT flows, the
# gates) gives X_DISABLE for an X_ENABLE knob and drops the flag of a knob off
# by default, for every boolean knob, and the resolved configuration is the
# same.
@pytest.mark.parametrize("value", ["0", "false"])
def test_merged_flags_turn_every_boolean_knob_off_for_ifdef(value):
    c = gc._load_config(VX_CONFIG)
    bools = gc.bool_knobs(c)
    assert "VX_CFG_TCU_FEDP2K" in bools and "VX_CFG_EXT_A_ENABLE" in bools
    for knob in sorted(bools):
        flag = f"-D{knob}={value}"
        merged = gc.merge_configs(None, flag, c.enums, bools)
        assert knob not in [t.split("=")[0][2:] for t in merged.split()], (flag, merged)
        if knob.endswith("_ENABLE"):
            assert merged == f"-D{knob[:-len('_ENABLE')]}_DISABLE", (flag, merged)
        else:
            assert merged == "", (flag, merged)


def test_merged_off_flags_resolve_off():
    c = gc._load_config(VX_CONFIG)
    flags = "-DVX_CFG_TCU_FEDP2K=0 -DVX_CFG_EXT_A_ENABLE=1 -DVX_CFG_EXT_F_ENABLE=0 -DVX_CFG_NUM_CORES=2"
    merged = gc.merge_configs(None, flags, c.enums, gc.bool_knobs(c))
    assert merged == "-DVX_CFG_EXT_A_ENABLE=1 -DVX_CFG_EXT_F_DISABLE -DVX_CFG_NUM_CORES=2"
    values = gc.resolve_config(VX_CONFIG, merged, xlen=32).values
    assert not values["VX_CFG_TCU_FEDP2K"] and not values["VX_CFG_EXT_F_ENABLE"]
    assert values["VX_CFG_EXT_A_ENABLE"] and values["VX_CFG_NUM_CORES"] == 2


# The flows that take CONFIGS raw (sim/rtlsim, direct SimX, xrtsim and opaesim
# builds, the Altera, XRT and OPAE flows) resolve them here and hand the same
# flags to the HDL, which would build the opposite of what is resolved: the
# flag is refused, and the error names the one to use.
@pytest.mark.parametrize("value", ["0", "false"])
def test_a_raw_off_boolean_is_refused(value):
    bools = gc.bool_knobs(gc._load_config(VX_CONFIG))
    for knob in sorted(bools):
        use = f"use -D{knob[:-len('_ENABLE')]}_DISABLE" if knob.endswith("_ENABLE") else "drop the flag"
        with pytest.raises(ValueError, match=f"-D{knob}={value} \\({use}\\)"):
            gc.resolve_config(VX_CONFIG, f"-D{knob}={value}", xlen=32)
    with pytest.raises(ValueError, match="use -DVX_CFG_EXT_F_ENABLE"):
        gc.resolve_config(VX_CONFIG, f"-DVX_CFG_EXT_F_DISABLE={value}", xlen=32)
    # an integer knob's 0 and a boolean turned on with a value are read alike
    gc.resolve_config(VX_CONFIG, "-DVX_CFG_DCACHE_REPL_POLICY=0 -DVX_CFG_EXT_F_ENABLE=1", xlen=32)


def test_the_cli_refuses_a_raw_off_boolean():
    r = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), "--config=" + VX_CONFIG,
                        "--cflags=-DVX_CFG_EXT_F_ENABLE=0"], capture_output=True, text=True)
    assert r.returncode != 0 and "use -DVX_CFG_EXT_F_DISABLE" in r.stderr


# fullgpu64 turns FEDP2K on and the knob has no _DISABLE form: dropping the flag
# would build FEDP2K, so the refusal must not advise it.
def test_the_cli_refuses_an_off_boolean_the_profile_turns_on_without_advising_the_default():
    r = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), "--config=" + VX_CONFIG,
                        "--profile=fullgpu64", "--xlen=64",
                        "--cflags=-DVX_CFG_TCU_FEDP2K=0 -DVX_CFG_XLEN=64 -DVX_CFG_XLEN_64"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "no flag turns it off" in r.stderr and "drop the flag" not in r.stderr


def test_merge_configs_cli_drops_an_off_boolean():
    out = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), "--config=" + VX_CONFIG,
                          "--merge-configs", "--cflags=-DVX_CFG_TCU_FEDP2K=0 -DVX_CFG_NUM_CORES=2"],
                         check=True, capture_output=True, text=True).stdout.split()
    assert out == ["-DVX_CFG_NUM_CORES=2"]


# A knob a profile turns on is on by default for the flags merged under it.
# Dropping -DVX_CFG_TCU_FEDP2K=0 there would not turn it off: config.mk merges
# the profile, tests/regression/common.mk and every sub-make merge it again,
# and the second merge restores the profile's -DVX_CFG_TCU_FEDP2K=1. The flag
# is refused, as for a knob on in the TOML with no _DISABLE form.
@pytest.mark.parametrize("profile", ["fullgpu64", "h100", "h200s"])
def test_an_off_boolean_a_profile_turns_on_is_refused(profile):
    c = gc._load_config(VX_CONFIG)
    prof = gc._load_checked_profile(c, VX_CONFIG, profile, None)
    assert gc.bool_knobs(c, prof)["VX_CFG_TCU_FEDP2K"] and not gc.bool_knobs(c)["VX_CFG_TCU_FEDP2K"]
    with pytest.raises(ValueError, match="VX_CFG_TCU_FEDP2K"):
        gc.merge_configs(prof, "-DVX_CFG_TCU_FEDP2K=0", c.enums, gc.bool_knobs(c, prof))
    cli = subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), "--config=" + VX_CONFIG,
                          "--profile=" + profile, "--merge-configs", "--cflags=-DVX_CFG_TCU_FEDP2K=0"],
                         capture_output=True, text=True)
    assert cli.returncode != 0 and "VX_CFG_TCU_FEDP2K" in cli.stderr


# Under a profile, an off boolean keeps its off form through the second merge.
def test_an_off_boolean_survives_merging_the_profile_again():
    def merge(cflags, profile):
        return subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"), "--config=" + VX_CONFIG,
                               "--profile=" + profile, "--merge-configs", "--cflags=" + cflags],
                              check=True, capture_output=True, text=True).stdout.strip()
    once = merge("-DVX_CFG_EXT_DXA_ENABLE=0", "h100")
    twice = merge(once, "h100")
    for flags in (once, twice):
        toks = flags.split()
        assert "-DVX_CFG_EXT_DXA_DISABLE" in toks and "-DVX_CFG_EXT_DXA_ENABLE" not in toks, flags
    # A profile that leaves FEDP2K off: the dropped flag stays dropped.
    once = merge("-DVX_CFG_TCU_FEDP2K=0", "tinygpu")
    assert "VX_CFG_TCU_FEDP2K" not in merge(once, "tinygpu")


# The TCU's structural modes build datapath and ports only inside a tensor
# core; its number formats are selections inside the TCU, inert without one.
TCU_MODES = ["-DVX_CFG_TCU_TYPE_WGMMA", "-DVX_CFG_TCU_SPARSE_ENABLE",
             "-DVX_CFG_TCU_MX_ENABLE", "-DVX_CFG_TCU_ZERO_GATE_ENABLE"]


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("mode", TCU_MODES)
def test_a_tcu_mode_requires_the_tcu(xlen, mode):
    with pytest.raises(ValueError, match="requires VX_CFG_EXT_TCU_ENABLE"):
        gc.resolve_config(VX_CONFIG, mode, xlen=xlen)
    gc.resolve_config(VX_CONFIG, mode + " -DVX_CFG_EXT_TCU_ENABLE", xlen=xlen)


@pytest.mark.parametrize("mode", TCU_MODES)
def test_an_unresolved_header_stops_a_tcu_mode_without_the_tcu(tmp_path, mode):
    header = tmp_path / "VX_config.h"
    header.write_text(subprocess.run([sys.executable, os.path.join(REPO, "ci", "gen_config.py"),
                                      "-c", VX_CONFIG, "-f", "cpp"], check=True,
                                     capture_output=True, text=True).stdout)
    src = tmp_path / "t.c"
    src.write_text('#include "VX_config.h"\n')

    def compile(flags):
        return subprocess.run(["cc", "-E", "-DVX_CFG_XLEN=32", "-DVX_CFG_XLEN_32", *flags.split(),
                               str(src)], capture_output=True, text=True)

    r = compile(mode)
    assert r.returncode != 0 and "requires VX_CFG_EXT_TCU_ENABLE" in r.stderr
    assert compile(mode + " -DVX_CFG_EXT_TCU_ENABLE").returncode == 0


@pytest.mark.parametrize("engine", ["DPI", "DSP", "FPNEW"])
def test_the_zero_gate_requires_the_tfr_fedp(engine):
    flags = "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_ZERO_GATE_ENABLE"
    with pytest.raises(ValueError, match="VX_CFG_TCU_ZERO_GATE_ENABLE requires VX_CFG_TCU_FEDP_TYPE=TFR"):
        gc.resolve_config(VX_CONFIG, f"{flags} -DVX_CFG_TCU_FEDP_TYPE_{engine}", xlen=32)
    gc.resolve_config(VX_CONFIG, f"{flags} -DVX_CFG_TCU_FEDP_TYPE_TFR", xlen=32)


@pytest.mark.parametrize("xlen", [32, 64])
def test_mx_requires_a_fedp_that_takes_scale_factors(xlen):
    flags = "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_MX_ENABLE"
    for engine in ("DSP", "FPNEW"):
        with pytest.raises(ValueError, match="VX_CFG_TCU_MX_ENABLE requires VX_CFG_TCU_FEDP_TYPE=DPI or TFR"):
            gc.resolve_config(VX_CONFIG, f"{flags} -DVX_CFG_TCU_FEDP_TYPE_{engine}", xlen=xlen)
    for engine in ("DPI", "TFR"):
        gc.resolve_config(VX_CONFIG, f"{flags} -DVX_CFG_TCU_FEDP_TYPE_{engine}", xlen=xlen)



@pytest.mark.parametrize("xlen", [32, 64])
def test_umma_requires_whole_bank_rows_per_dense_a_block(xlen):
    # The A buffer (VX_tcu_abuf) takes a block of A from TMEM with no padding: NUM_THREADS words, 2x with FEDP2K.
    umma = ("-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_TCU_TYPE_UMMA -DVX_CFG_NUM_THREADS=8 "
            "-DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_FETCH_WIDTH=4 -DVX_CFG_NUM_WARPS=8")
    gc.resolve_config(VX_CONFIG, f"{umma} -DVX_CFG_LMEM_NUM_BANKS=8", xlen=xlen)
    gc.resolve_config(VX_CONFIG, f"{umma} -DVX_CFG_LMEM_NUM_BANKS=16 -DVX_CFG_TCU_FEDP2K", xlen=xlen)
    with pytest.raises(ValueError, match="UMMA requires a dense A block"):
        gc.resolve_config(VX_CONFIG, f"{umma} -DVX_CFG_LMEM_NUM_BANKS=16", xlen=xlen)


def _csr_config(tmp_path, body):
    path = tmp_path / "VX_types.toml"
    path.write_text(body)
    return str(path)


def test_a_csr_address_is_rejected_when_reused(tmp_path):
    same = _csr_config(tmp_path, "[csr_cta]\nVX_CSR_A = 0xCE5\nVX_CSR_B = 0xCE5\n")
    with pytest.raises(ValueError, match=r"\[csr_cta\] VX_CSR_B = 0xce5 is the address of \[csr_cta\] VX_CSR_A"):
        gc._load_config(same)
    across = _csr_config(tmp_path, "[csr_gpgpu]\nVX_CSR_A = 0xCE5\n[csr_cta]\nVX_CSR_B = 0xCE5\n")
    with pytest.raises(ValueError, match=r"\[csr_cta\] VX_CSR_B = 0xce5 is the address of \[csr_gpgpu\] VX_CSR_A"):
        gc._load_config(across)
    gc._load_config(_csr_config(tmp_path, "[csr_gpgpu]\nVX_CSR_A = 0xCE5\n[csr_cta]\nVX_CSR_B = 0xCE6\n"))


def test_only_the_mpm_classes_alias_each_other(tmp_path):
    gc._load_config(_csr_config(tmp_path, "[csr_mpm_core]\nVX_CSR_A = 0xB03\n[csr_mpm_tex]\nVX_CSR_B = 0xB03\n"))
    clash = _csr_config(tmp_path, "[csr_mpm_core]\nVX_CSR_A = 0xB03\n[csr_cta]\nVX_CSR_B = 0xB03\n")
    with pytest.raises(ValueError, match=r"\[csr_cta\] VX_CSR_B = 0xb03 is the address of \[csr_mpm_core\] VX_CSR_A"):
        gc._load_config(clash)
    reverse = _csr_config(tmp_path, "[csr_cta]\nVX_CSR_A = 0xB03\n[csr_mpm_core]\nVX_CSR_B = 0xB03\n")
    with pytest.raises(ValueError, match=r"\[csr_mpm_core\] VX_CSR_B = 0xb03 is the address of \[csr_cta\] VX_CSR_A"):
        gc._load_config(reverse)


def test_an_mpm_class_does_not_reuse_its_own_address(tmp_path):
    same = _csr_config(tmp_path, "[csr_mpm_core]\nVX_CSR_A = 0xB03\nVX_CSR_B = 0xB03\n")
    with pytest.raises(ValueError, match=r"\[csr_mpm_core\] VX_CSR_B = 0xb03 is the address of \[csr_mpm_core\] VX_CSR_A"):
        gc._load_config(same)


def test_the_repository_csr_addresses_are_unique():
    gc._load_config(os.path.join(REPO, "VX_types.toml"))
