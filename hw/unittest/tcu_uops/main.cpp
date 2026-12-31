// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The tensor micro-op expanders against SimX's register layout.
//
// VX_tcu_uops: every micro-op of a WMMA (dense, block-scaled) and of a warp
// WGMMA (A in registers or shared memory, 8/16/32 C registers) names the
// registers, steps and operand reads SimX's micro-op generator gives it, from
// the fragment layout's offsets (sim/simx/fragment_layout.h): at XLEN 64 the
// packed micro-ops (#1098), half as many (a quarter for a FEDP2K WMMA paired
// along K), whose step is the pair's first (the tensor core adds the pass).
// VX_uop_packld: every micro-op of a vx_ldm/vx_stm fragment shape moves the
// register, row group, column and word the layout gives it, a whole packed
// register as a doubleword access.

#include "VVX_tcu_uops_top.h"
#include <verilated.h>

#include <cstdint>
#include <cstdio>
#include <memory>

#include "VX_config.h"
#include "fragment_layout.h"

using namespace vortex::frag;

double sc_time_stamp() { return 0; }

namespace {

#ifdef VX_CFG_TCU_FEDP2K
constexpr bool kFedp2K = true;
#else
constexpr bool kFedp2K = false;
#endif

constexpr uint32_t kRegBits = 6;   // RV_REGS_BITS at the default 64 registers
constexpr uint32_t kRegMask = (1u << kRegBits) - 1;

// op_type encodings (VX_gpu_pkg.sv)
constexpr uint32_t INST_TCU_WMMA  = 0;
constexpr uint32_t INST_TCU_WGMMA = 1;
constexpr uint32_t INST_LSU_LW = 0x2, INST_LSU_LD = 0x3, INST_LSU_SW = 0xa, INST_LSU_SD = 0xb;

constexpr uint32_t kFp16 = 2, kMxfp8 = 8;
constexpr uint32_t kWgRa = 56; // a WGMMA's A in registers, x56

int failures = 0;

void fail(const char *what, uint32_t a, uint32_t b, uint32_t e, uint32_t got, uint32_t exp) {
  if (failures < 40) {
    printf("FAILED: %s (case %u/%u uop %u): got %u, expected %u\n", what, a, b, e, got, exp);
  }
  ++failures;
}

#define CHECK(what, got, exp)                         \
  do {                                                \
    if (uint32_t(got) != uint32_t(exp))               \
      fail(what, ca, cb, e, uint32_t(got), uint32_t(exp)); \
  } while (0)

// SimX's pairing of a WMMA (tcu_unit.cpp wmma_pair)
enum class Pair { none, m, k, kn };

bool mx_format(uint32_t fmt) {
  return fmt >= 8 && fmt <= 12;
}

Pair wmma_pair(uint32_t fmt) {
  if (!kPacked) return Pair::none;
  if (kKPairOk && !mx_format(fmt)) return kFedp2K ? Pair::k : Pair::kn;
  return Pair::m;
}

struct MmaUop {
  uint32_t step_m, step_n, step_k, rd, rs1, rs2;
};

// SimX's dense WMMA micro-op generator (TcuUopGen::get), with the RTL's step
// encoding: a packed micro-op's step is its pair's first.
uint32_t wmma_count(uint32_t fmt) {
  uint32_t steps = cfg::m_steps * cfg::n_steps * cfg::k_steps;
  switch (wmma_pair(fmt)) {
  case Pair::m:
  case Pair::kn: return steps / 2;
  case Pair::k:  return steps / 4;
  default:       return steps;
  }
}

MmaUop wmma_uop(uint32_t fmt, uint32_t idx, uint32_t rc, uint32_t ra, uint32_t rb) {
  MmaUop u{};
  switch (wmma_pair(fmt)) {
  case Pair::m: {
    constexpr uint32_t mp_count = cfg::m_steps / 2;
    uint32_t k = idx / (cfg::n_steps * mp_count), rem = idx % (cfg::n_steps * mp_count);
    uint32_t n = rem / mp_count, mp = rem % mp_count;
    u = {2 * mp, n, k, rc + pc_off_m(mp, n), ra + pa_off_m(mp, k), rb + pb_off_m(n >> kLgBSb, k / 2)};
  } break;
  case Pair::kn:
  case Pair::k: {
    constexpr uint32_t np_count = cfg::n_steps / 2;
    uint32_t k = idx / (np_count * cfg::m_steps), rem = idx % (np_count * cfg::m_steps);
    uint32_t np = rem / cfg::m_steps, m = rem % cfg::m_steps;
    uint32_t kp = (wmma_pair(fmt) == Pair::k) ? k : (k / 2);
    u = {m, 2 * np, k, rc + pc_off_k(m, np), ra + pa_off_k(m, kp), rb + pb_off_k(np, kp)};
  } break;
  default: {
    uint32_t mn = cfg::m_steps * cfg::n_steps;
    uint32_t k = idx / mn, rem = idx % mn, m = rem / cfg::n_steps, n = rem % cfg::n_steps;
    u = {m, n, k, rc + rc_off(m, n), ra + ra_off(m, k), rb + rb_off(n, k)};
  } break;
  }
  return u;
}

class Bench {
public:
  Bench() : dut_(std::make_unique<VVX_tcu_uops_top>()) {
    dut_->clk = 0;
    dut_->reset = 0;
  }

  void wmma(uint32_t fmt) {
    // the groups decode allows: C/D and B at 0 mod 4, A at 2 mod 4
    const uint32_t rc = 8, ra = 34, rb = 48;
    dut_->mma_op_type = INST_TCU_WMMA;
    dut_->mma_fmt_s = fmt;
    dut_->mma_a_from_smem = 0;
    dut_->mma_cd_nregs = 0;
    dut_->mma_rd = rc;
    dut_->mma_rs1 = ra;
    dut_->mma_rs2 = rb;
    dut_->mma_idx = 0;
    dut_->eval();
    const uint32_t ca = fmt, cb = 0;
    uint32_t e = 0;
    CHECK("wmma uop count", dut_->mma_count, wmma_count(fmt));
    for (e = 0; e < wmma_count(fmt); ++e) {
      dut_->mma_idx = e;
      dut_->eval();
      MmaUop u = wmma_uop(fmt, e, rc, ra, rb);
      CHECK("wmma step_m", dut_->mma_step_m, u.step_m);
      CHECK("wmma step_n", dut_->mma_step_n, u.step_n);
      CHECK("wmma step_k", dut_->mma_step_k, u.step_k);
      CHECK("wmma rd", dut_->mma_uop_rd & kRegMask, u.rd);
      CHECK("wmma rs3", dut_->mma_uop_rs3 & kRegMask, u.rd);
      CHECK("wmma rs1", dut_->mma_uop_rs1 & kRegMask, u.rs1);
      CHECK("wmma rs2", dut_->mma_uop_rs2 & kRegMask, u.rs2);
      CHECK("wmma used_rs", dut_->mma_used_rs & 7, 7);
    }
  }

#ifdef VX_CFG_TCU_WGMMA_ENABLE
  // SimX's dense warp WGMMA micro-ops: a setup micro-op where A is in
  // registers and (FEDP2K or packed), then k outer, n, m inner; a packed
  // micro-op covers both m-steps (m 0, C register rc + n).
  void wgmma(uint32_t cd, bool a_smem) {
    using wg = vortex::tensor::wgmma_config_t<VX_CFG_NUM_THREADS, vortex::tensor::fp32, vortex::tensor::fp32>;
    const uint32_t nrc = 8u << cd;
    const uint32_t rc = 32;
    const bool setup = (kFedp2K || kPacked) && !a_smem;
    const uint32_t m_count = kPacked ? 1 : wg::m_steps;
    const uint32_t mn = (kPacked ? nrc / 2 : nrc);
    const uint32_t count = wg::k_steps * mn + setup;
    dut_->mma_op_type = INST_TCU_WGMMA;
    dut_->mma_fmt_s = kFp16;
    dut_->mma_a_from_smem = a_smem;
    dut_->mma_cd_nregs = cd;
    dut_->mma_rd = rc;
    dut_->mma_rs1 = 0;
    dut_->mma_rs2 = (a_smem << 3) | (cd << 1);
    dut_->mma_idx = 0;
    dut_->eval();
    const uint32_t ca = cd, cb = a_smem;
    uint32_t e = 0;
    CHECK("wgmma uop count", dut_->mma_count, count);
    for (e = 0; e < count; ++e) {
      dut_->mma_idx = e;
      dut_->eval();
      if (setup && e == 0) {
        CHECK("wgmma setup wb", dut_->mma_wb, 0);
        CHECK("wgmma setup used_rs", dut_->mma_used_rs & 7, 2);
        CHECK("wgmma setup rs2", dut_->mma_uop_rs2 & kRegMask, 11);
        continue;
      }
      uint32_t i = e - setup;
      uint32_t k = i / mn, rem = i % mn, n = rem / m_count, m = rem % m_count;
      bool first = (i == 0);
      CHECK("wgmma wb", dut_->mma_wb, 1);
      CHECK("wgmma step_m", dut_->mma_step_m, m);
      CHECK("wgmma step_n", dut_->mma_step_n, n);
      CHECK("wgmma step_k", dut_->mma_step_k, k);
      CHECK("wgmma rd", dut_->mma_uop_rd & kRegMask, rc + n * m_count + m);
      CHECK("wgmma rs3", dut_->mma_uop_rs3 & kRegMask, rc + n * m_count + m);
      bool rs1_used, rs2_used;
      if (!a_smem) {
        uint32_t ra = kPacked ? (kWgRa + (kFedp2K ? 0 : k)) : (kWgRa + m * 2 + k);
        CHECK("wgmma rs1", dut_->mma_uop_rs1 & kRegMask, ra);
        rs1_used = true;
        // without a setup uop, the first compute uop carries the B descriptor
        rs2_used = setup ? kFedp2K : first;
        if (setup && kFedp2K)
          CHECK("wgmma rs2", dut_->mma_uop_rs2 & kRegMask, ra + 1);
        if (!setup && first)
          CHECK("wgmma rs2 (desc b)", dut_->mma_uop_rs2 & kRegMask, 11);
      } else {
        rs1_used = first;
        rs2_used = first;
        if (first) {
          CHECK("wgmma rs1 (desc a)", dut_->mma_uop_rs1 & kRegMask, 10);
          CHECK("wgmma rs2 (desc b)", dut_->mma_uop_rs2 & kRegMask, 11);
        }
      }
      CHECK("wgmma used_rs", dut_->mma_used_rs & 7, 4 | (rs2_used << 1) | rs1_used);
    }
  }
#endif

  // Every micro-op of fragment shape imm (an access at byte offset base).
  void ldm(int32_t imm_shape, bool store) {
    const uint32_t shape = ldm_shape(imm_shape);
    const uint32_t base = (shape == kLdmAMh) ? 0x120 : 0x100;
    const uint32_t imm = base | uint32_t(imm_shape);
    const uint32_t rd = 8, rs1 = 16, rs2 = 40;
    dut_->ldm_store = store;
    dut_->ldm_imm = imm;
    dut_->ldm_rd = rd;
    dut_->ldm_rs1 = rs1;
    dut_->ldm_rs2 = rs2;
    dut_->ldm_idx = 0;
    dut_->eval();
    const uint32_t ca = uint32_t(imm_shape), cb = store;
    uint32_t e = 0;
    CHECK("ldm valid", dut_->ldm_valid, ldm_valid(shape));
    if (!ldm_valid(shape))
      return;
    CHECK("ldm uop count", dut_->ldm_count, ldm_count(shape));
    const uint32_t off = uint32_t(ldm_offset(int32_t(imm), shape));
    for (e = 0; e < ldm_count(shape); ++e) {
      dut_->ldm_idx = e;
      dut_->eval();
      LdmUop u = ldm_uop(shape, e);
      const uint32_t reg = (store ? dut_->ldm_uop_rs2 : dut_->ldm_uop_rd) & 31;
      CHECK("ldm register", reg, ((store ? rs2 : rd) & 31) + u.reg_off);
      CHECK("ldm row group", dut_->ldm_uop_rs1 & kRegMask, rs1 | u.grp);
      CHECK("ldm offset", dut_->ldm_uop_offset, off | u.col);
      const bool whole = (u.word == kLdmWhole);
      const uint32_t op = store ? ((kPacked && whole && ldm_whole(shape)) ? INST_LSU_SD : INST_LSU_SW)
                                : ((kPacked && whole && ldm_whole(shape)) ? INST_LSU_LD : INST_LSU_LW);
      CHECK("ldm access", dut_->ldm_uop_op_type, op);
      if (!whole) {
        // a packed word: 4 bytes at byte offset 4 * word of the register
        constexpr uint32_t xlenb_w = (VX_CFG_XLEN == 64) ? 3 : 2;
        CHECK("ldm word bytesel", dut_->ldm_uop_bytesel & ((1u << (2 * xlenb_w)) - 1), (3u << xlenb_w) | (u.word << 2));
      }
    }
  }

private:
  std::unique_ptr<VVX_tcu_uops_top> dut_;
};

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  // failures per group, so that a broken table is named even past the
  // first 40 printed mismatches
  int mark = 0;
  auto group = [&](const char *name) {
    if (failures != mark)
      printf("%s: %d check(s) FAILED\n", name, failures - mark);
    mark = failures;
  };
  b.wmma(kFp16);
  group("wmma fp16");
#ifdef VX_CFG_TCU_MX_ENABLE
  b.wmma(kMxfp8);
  group("wmma mxfp8");
#endif
#ifdef VX_CFG_TCU_WGMMA_ENABLE
  for (uint32_t cd = 0; cd < 3; ++cd) {
    b.wgmma(cd, false);
    b.wgmma(cd, true);
  }
  group("wgmma");
#endif
  for (int32_t imm = 0; imm < 16; ++imm) {
    if ((imm & 8) && imm != int32_t(kLdmAMh))
      continue;
    b.ldm(imm, false);
    b.ldm(imm, true);
  }
  group("ldm/stm");
  if (failures) {
    printf("%d check(s) FAILED (NT=%d, XLEN=%d)\n", failures, VX_CFG_NUM_THREADS, VX_CFG_XLEN);
    return 1;
  }
  printf("PASSED (NT=%d, XLEN=%d, packed=%d, kpair=%d, fedp2k=%d)\n", VX_CFG_NUM_THREADS, VX_CFG_XLEN,
         int(kPacked), int(kKPairOk), int(kFedp2K));
  return 0;
}
