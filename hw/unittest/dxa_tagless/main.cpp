// Copyright © 2019-2023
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

// DXA copy test: VX_dxa_core runs a set of copies against a global memory
// that answers line reads after random delays and in random order, and an
// LMEM that checks every byte written against a reference of each copy:
//   - dense row-major copies, swizzle off and on, one of 512 lines (every
//     line index, twice), one with out-of-bounds rows, one of rank 3;
//   - copies that are not dense (an unaligned start, an 80-byte row, a
//     K-major destination);
//   - four small copies back to back, so the transfer contexts overlap and
//     finish in any order.
// A copy's completion must come with its last write, once, after all its
// bytes. NEG=<n> injects a fault the test must catch (exit code 1):
//   1: one response's tag has bit 0 flipped; 2: one read is never answered;
//   3: the reference unswizzles the swizzled copies; 4: one response's tag
//   has bit 8 flipped (the context field of a TAGLESS tag).
// With TAGLESS it also checks the read tags and the line count:
//   - a read's tag value is {context, line index} in log2(CONTEXTS) + 8 bits
//     (a table copy's: {context, entry < 4}); a dense copy's line n carries
//     n mod 256, its copy's context, and no context is reused while reads
//     of an earlier copy on it are in flight; no out-of-bounds line is read;
//   - the reads in flight never exceed MAX_INFLIGHT, reach it (full) while
//     the memory holds every response at the start, and end at 0 (empty);
//   - one copy's responses are held back, so with CONTEXTS > 1 a later copy
//     completes first (out of order), and with one context none does.
//   5: the bench's in-flight bound is MAX_INFLIGHT - 1; 6: it expects each
//   dense line index + 1; 7: it requires completions in issue order.

#include "VVX_dxa_tagless_top.h"
#include "VX_config.h"
#include "VX_types.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <type_traits>
#include <vector>

namespace {

VVX_dxa_tagless_top *dut = nullptr;
uint64_t cycle = 0;
int neg = 0;
std::mt19937 rng(12345);

template <typename T>
uint64_t getb(const T &v, int lsb, int w) {
  if constexpr (std::is_integral_v<T>) {
    return (uint64_t(v) >> lsb) & ((w >= 64) ? ~0ull : ((1ull << w) - 1));
  } else {
    uint64_t r = 0;
    for (int i = 0; i < w; ++i) {
      int b = lsb + i;
      r |= uint64_t((v.data()[b / 32] >> (b % 32)) & 1u) << i;
    }
    return r;
  }
}

template <typename T>
void setb(T &v, int lsb, int w, uint64_t x) {
  if constexpr (std::is_integral_v<T>) {
    uint64_t m = ((w >= 64) ? ~0ull : ((1ull << w) - 1)) << lsb;
    v = T((uint64_t(v) & ~m) | ((x << lsb) & m));
  } else {
    for (int i = 0; i < w; ++i) {
      int b = lsb + i;
      uint32_t bit = uint32_t((x >> i) & 1u) << (b % 32);
      v.data()[b / 32] = (v.data()[b / 32] & ~(1u << (b % 32))) | bit;
    }
  }
}

// global memory content: a byte per address, from the address
uint8_t src_byte(uint64_t a) { return uint8_t((a * 2654435761ull) >> 13); }

uint64_t swz(uint64_t a) { return a ^ (((a >> 7) & 7) << 4); }

struct Copy {
  uint32_t slot;
  uint32_t rank;
  uint32_t layout;  // 0 row-major, 1 K-major
  uint32_t swizzle; // 0 or 3 (128 B)
  uint32_t tile[3];
  uint32_t size[3];
  uint32_t stride[2]; // bytes
  uint32_t coord[3];
  uint64_t base;
  uint32_t smem;
  uint32_t cfill;
  uint32_t bar;
  std::map<uint32_t, uint8_t> expect; // LMEM byte -> value
  uint32_t written = 0;
  bool done = false;
  bool dense = false;                    // whole 64 B lines, line n at smem + 64 n
  std::map<uint64_t, uint32_t> line_idx; // dense: in-bounds GMEM line -> line index
  int ctx = -1;                          // the context its reads carry
  uint32_t out = 0;                      // its reads in flight
};

constexpr uint32_t kEsz = 4; // fp32 elements
constexpr uint32_t kLmemSize = 1u << VX_CFG_LMEM_LOG_SIZE;

void build_expect(Copy &c) {
  const bool unswz = (neg == 3);
  uint32_t rows = 1;
  for (uint32_t d = 1; d < c.rank; ++d) {
    rows *= c.tile[d];
  }
  const uint32_t row_len = c.tile[0] * kEsz;
  {
    uint64_t g0 = c.base + uint64_t(c.coord[0]) * kEsz;
    uint64_t st = 0;
    if (c.rank > 1) {
      g0 += uint64_t(c.coord[1]) * c.stride[0];
      st |= c.stride[0];
    }
    if (c.rank > 2) {
      g0 += uint64_t(c.coord[2]) * c.stride[1];
      st |= c.stride[1];
    }
    c.dense = (c.layout == 0) && (((g0 | st | row_len | c.smem) & 63) == 0);
  }
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t i1 = r % c.tile[1];
    uint32_t i2 = (c.rank > 2) ? (r / c.tile[1]) : 0;
    bool oob = (c.rank > 1 && c.coord[1] + i1 >= c.size[1]) || (c.rank > 2 && c.coord[2] + i2 >= c.size[2]);
    uint64_t g = c.base + uint64_t(c.coord[0]) * kEsz;
    if (c.rank > 1) {
      g += uint64_t(c.coord[1] + i1) * c.stride[0];
    }
    if (c.rank > 2) {
      g += uint64_t(c.coord[2] + i2) * c.stride[1];
    }
    if (c.dense && !oob) {
      for (uint32_t j = 0; j < row_len / 64; ++j) {
        c.line_idx[(g + 64 * j) / 64] = r * (row_len / 64) + j;
      }
    }
    for (uint32_t b = 0; b < row_len; ++b) {
      uint32_t dst;
      if (c.layout == 1) {
        uint32_t e0 = b / kEsz;
        dst = c.smem + i1 * kEsz + e0 * (c.tile[1] * kEsz) + (b % kEsz);
      } else {
        dst = c.smem + r * row_len + b;
      }
      uint8_t v = oob ? uint8_t(c.cfill >> ((dst & 3) * 8)) : src_byte(g + b);
      if (c.swizzle && !unswz) {
        dst = uint32_t(swz(dst));
      }
      c.expect[dst % kLmemSize] = v;
    }
  }
}

void eval() { dut->eval(); }

void tick() {
  dut->clk = 1;
  dut->eval();
  dut->clk = 0;
  dut->eval();
  ++cycle;
}

void dcr_write(uint32_t addr, uint32_t data) {
  dut->dcr_req_valid = 1;
  dut->dcr_req_addr = addr;
  dut->dcr_req_data = data;
  eval();
  tick();
  dut->dcr_req_valid = 0;
}

void program(const Copy &c) {
  const uint32_t b = VX_DCR_DXA_DESC_BASE + c.slot * VX_DCR_DXA_DESC_STRIDE;
  // meta: rank [2:0], log2 elem [4:3], layout [6:5], swizzle [8:7] (VX_dxa_pkg DXA_DESC_META_*)
  uint32_t meta = c.rank | (2u << 3) | (c.layout << 5) | (c.swizzle << 7);
  dcr_write(b + VX_DCR_DXA_DESC_BASE_LO_OFF, uint32_t(c.base));
  dcr_write(b + VX_DCR_DXA_DESC_BASE_HI_OFF, uint32_t(c.base >> 32));
  dcr_write(b + VX_DCR_DXA_DESC_SIZE0_OFF, c.size[0]);
  dcr_write(b + VX_DCR_DXA_DESC_SIZE1_OFF, c.size[1]);
  dcr_write(b + VX_DCR_DXA_DESC_SIZE2_OFF, c.size[2]);
  dcr_write(b + VX_DCR_DXA_DESC_SIZE3_OFF, 1);
  dcr_write(b + VX_DCR_DXA_DESC_SIZE4_OFF, 1);
  dcr_write(b + VX_DCR_DXA_DESC_STRIDE0_OFF, c.stride[0]);
  dcr_write(b + VX_DCR_DXA_DESC_STRIDE1_OFF, c.stride[1]);
  dcr_write(b + VX_DCR_DXA_DESC_STRIDE2_OFF, 0);
  dcr_write(b + VX_DCR_DXA_DESC_STRIDE3_OFF, 0);
  dcr_write(b + VX_DCR_DXA_DESC_META_OFF, meta);
  dcr_write(b + VX_DCR_DXA_DESC_TILESIZE01_OFF, c.tile[0] | (c.tile[1] << 16));
  dcr_write(b + VX_DCR_DXA_DESC_TILESIZE23_OFF, c.tile[2] | (1u << 16));
  dcr_write(b + VX_DCR_DXA_DESC_TILESIZE4_OFF, 1);
  dcr_write(b + VX_DCR_DXA_DESC_CFILL_OFF, c.cfill);
  dcr_write(b + VX_DCR_DXA_DESC_SMEM_STRIDE_OFF, 0);
  dcr_write(b + VX_DCR_DXA_DESC_ESTRIDE2_OFF, 0);
}

struct Pending {
  uint32_t port;
  uint64_t tag;
  uint64_t addr;
  uint64_t ready;
};

} // namespace

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  if (const char *e = std::getenv("NEG")) {
    neg = std::atoi(e);
  }
  dut = new VVX_dxa_tagless_top;
  dut->clk = 0;
  dut->reset = 1;
  dut->dcr_req_valid = 0;
  dut->dxa_req_valid = 0;
  dut->lmem_req_ready = 1;
  dut->gmem_req_ready = 0;
  dut->gmem_rsp_valid = 0;
  for (int i = 0; i < 8; ++i) {
    eval();
    tick();
  }
  dut->reset = 0;
  eval();
  const int tag_w = dut->p_gmem_tag_w;
  const int val_w = tag_w - dut->p_uuid_w;
  const int addr_w = dut->p_gmem_addr_w;
  const int bar_w = dut->p_bar_addr_w;
  // with two channels the attr carries the row of the write's high half
  const int hi_w = dut->p_lmem_hi_w;
  const int bar_shift = dut->p_bar_id_shift;
  const int ports = dut->p_ports;
  const int nb_bits = __builtin_ctz(VX_CFG_NUM_BARRIERS);
  std::printf("tag_w=%d addr_w=%d bar_w=%d hi_w=%d ports=%d tagless=%d channels=%d max_inflight=%d contexts=%d neg=%d\n",
              tag_w, addr_w, bar_w, hi_w, ports, VX_CFG_DXA_TAGLESS, VX_CFG_DXA_ISSUE_WIDTH, VX_CFG_DXA_MAX_INFLIGHT,
              VX_CFG_DXA_CONTEXTS, neg);

  // ---- the copies -------------------------------------------------------
  std::vector<Copy> copies;
  auto add = [&](uint32_t rank, uint32_t layout, uint32_t sw, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t s1,
                 uint32_t c0, uint32_t c1, uint32_t smem) {
    Copy c{};
    c.slot = uint32_t(copies.size());
    c.rank = rank;
    c.layout = layout;
    c.swizzle = sw;
    c.tile[0] = t0;
    c.tile[1] = t1;
    c.tile[2] = t2;
    c.size[0] = 4096;
    c.size[1] = s1;
    c.size[2] = 64;
    c.stride[0] = 1u << 14;
    c.stride[1] = 1u << 24;
    c.coord[0] = c0;
    c.coord[1] = c1;
    c.coord[2] = 1;
    c.base = 0x100000000ull + (uint64_t(c.slot) << 28);
    c.smem = smem;
    c.cfill = 0xA5C3E10Fu;
    c.bar = c.slot;
    copies.push_back(c);
  };
  add(2, 0, 0, 32, 64, 1, 1024, 0, 0, 0x00000);   // dense, 128 lines
  add(2, 0, 3, 32, 64, 1, 1024, 32, 64, 0x04000); // dense, swizzled
  add(2, 0, 3, 32, 256, 1, 1024, 64, 8, 0x08000); // dense, 512 lines: every index twice
  add(2, 0, 3, 32, 64, 1, 1000, 0, 976, 0x10000); // dense, rows 24..63 out of bounds
  add(2, 0, 0, 32, 32, 1, 1024, 3, 5, 0x12000);   // not dense: unaligned start
  add(2, 0, 0, 20, 32, 1, 1024, 0, 7, 0x14000);   // not dense: 80-byte rows
  add(2, 1, 0, 16, 32, 1, 1024, 16, 2, 0x16000);  // not dense: K-major
  add(3, 0, 3, 32, 8, 8, 1024, 0, 3, 0x18000);    // dense, rank 3
  for (uint32_t k = 0; k < 4; ++k) {
    add(2, 0, k & 1 ? 3 : 0, 32, 4, 1, 1024, 32 * k, 9 * k, 0x1C000 + k * 0x800); // small, back to back
  }
  for (auto &c : copies) {
    build_expect(c);
    program(c);
  }

  // ---- run ----------------------------------------------------------------
  std::vector<uint8_t> lmem(kLmemSize, 0);
  std::vector<uint8_t> wrote(kLmemSize, 0);
  std::map<uint32_t, int> owner; // LMEM byte -> copy
  for (auto &c : copies) {
    for (auto &kv : c.expect) {
      if (owner.count(kv.first)) {
        std::printf("TB error: copies %d and %u overlap\n", owner[kv.first], c.slot);
        return 2;
      }
      owner[kv.first] = int(c.slot);
    }
  }
  std::vector<Pending> pend;
  std::vector<int> presenting(ports, -1);
  std::vector<Pending> presented(ports);
  uint32_t next_req = 0, n_rsp = 0, n_req = 0, done = 0, errors = 0;
  uint64_t last_progress = 0;
  std::vector<uint32_t> order;
  std::uniform_int_distribution<int> lat(20, 400);
  std::uniform_int_distribution<int> pct(0, 99);
  // reads in flight on the bus; the memory holds every response at the start
  // until the reads stop growing (the count is full)
  const uint32_t kMax = VX_CFG_DXA_MAX_INFLIGHT - (neg == 5 ? 1 : 0);
  const uint32_t ctx_bits = (VX_CFG_DXA_CONTEXTS > 1) ? __builtin_ctz(VX_CFG_DXA_CONTEXTS) : 0;
  const uint32_t kHeldCopy = 8; // its responses come late: a later copy completes first
  uint32_t n_out = 0, n_out_max = 0, hold_max = 0;
  bool hold = true;
  uint64_t last_inc = 0;
  (void)val_w;
  (void)ctx_bits;

  while (done < copies.size()) {
    if (cycle - last_progress > 200000) {
      std::printf("FAILED: timeout at cycle %lu (%u of %zu copies done, %u reads, %u responses)\n", (unsigned long)cycle,
                  done, copies.size(), n_req, n_rsp);
      return 1;
    }
    // inputs
    if (next_req < copies.size()) {
      const auto &c = copies[next_req];
      dut->dxa_req_valid = 1;
      dut->dxa_smem_addr = c.smem;
      dut->dxa_meta = c.slot | (c.bar << (4 + bar_shift));
      dut->dxa_coord0 = c.coord[0];
      dut->dxa_coord1 = c.coord[1];
      dut->dxa_coord2 = c.coord[2];
    } else {
      dut->dxa_req_valid = 0;
    }
    uint64_t rq_ready = 0;
    for (int p = 0; p < ports; ++p) {
      if (pct(rng) < 85) {
        rq_ready |= 1ull << p;
      }
    }
    setb(dut->gmem_req_ready, 0, ports, rq_ready);
    uint64_t rs_valid = 0;
    for (int p = 0; p < ports; ++p) {
      if (presenting[p] < 0 && !hold) {
        std::vector<size_t> ready;
        for (size_t i = 0; i < pend.size(); ++i) {
          if (pend[i].port == uint32_t(p) && pend[i].ready <= cycle) {
            ready.push_back(i);
          }
        }
        if (!ready.empty() && pct(rng) < 90) {
          size_t pick = ready[std::uniform_int_distribution<size_t>(0, ready.size() - 1)(rng)];
          presented[p] = pend[pick];
          pend.erase(pend.begin() + pick);
          presenting[p] = 1;
          ++n_rsp;
          if (neg == 1 && n_rsp == 37) {
            presented[p].tag ^= 1;
          }
          if (neg == 4 && n_rsp == 37) {
            presented[p].tag ^= 1ull << 8;
          }
        }
      }
      if (presenting[p] > 0) {
        rs_valid |= 1ull << p;
        setb(dut->gmem_rsp_tag, p * tag_w, tag_w, presented[p].tag);
        for (int w = 0; w < 16; ++w) {
          uint32_t word = 0;
          for (int k = 0; k < 4; ++k) {
            word |= uint32_t(src_byte(presented[p].addr * 64 + w * 4 + k)) << (8 * k);
          }
          setb(dut->gmem_rsp_data, p * 512 + w * 32, 32, word);
        }
      }
    }
    setb(dut->gmem_rsp_valid, 0, ports, rs_valid);
    dut->lmem_req_ready = (pct(rng) < 90) ? 1 : 0;
    eval();

    // handshakes before the edge
    bool req_fire = dut->dxa_req_valid && dut->dxa_req_ready;
    for (int p = 0; p < ports; ++p) {
      if (getb(dut->gmem_req_valid, p, 1) && ((rq_ready >> p) & 1)) {
        Pending e{uint32_t(p), getb(dut->gmem_req_tag, p * tag_w, tag_w), getb(dut->gmem_req_addr, p * addr_w, addr_w),
                  cycle + uint64_t(lat(rng))};
        ++n_req;
        ++n_out;
        last_inc = cycle;
        n_out_max = std::max(n_out_max, n_out);
        if (n_out > kMax && errors++ < 10) {
          std::printf("error: %u reads in flight, above MAX_INFLIGHT %u\n", n_out, kMax);
        }
        const uint64_t s = ((e.addr * 64) - 0x100000000ull) >> 28;
        if (s >= copies.size()) {
          if (errors++ < 10) {
            std::printf("error: read of 0x%lx, no copy's\n", (unsigned long)(e.addr * 64));
          }
        } else {
          auto &c = copies[s];
          ++c.out;
          if (s == kHeldCopy) {
            e.ready += 3000;
          }
#if VX_CFG_DXA_TAGLESS
          const uint64_t val = e.tag & ((val_w >= 64) ? ~0ull : ((1ull << val_w) - 1));
          const int ctx = int((val >> 8) & ((1u << ctx_bits) - 1));
          if ((val >> (8 + ctx_bits)) != 0 && errors++ < 10) {
            std::printf("error: copy %u read tag 0x%lx wider than log2(CONTEXTS) + 8 bits\n", c.slot, (unsigned long)val);
          }
          if (c.ctx < 0) {
            c.ctx = ctx;
            for (auto &o : copies) {
              if (o.slot != c.slot && o.ctx == ctx && o.out != 0 && errors++ < 10) {
                std::printf("error: copy %u takes context %d while %u reads of copy %u on it are in flight\n", c.slot, ctx,
                            o.out, o.slot);
              }
            }
          } else if (c.ctx != ctx && errors++ < 10) {
            std::printf("error: copy %u read on context %d, its reads carry %d\n", c.slot, ctx, c.ctx);
          }
          if (c.dense) {
            auto it = c.line_idx.find(e.addr);
            if (it == c.line_idx.end()) {
              if (errors++ < 10) {
                std::printf("error: copy %u reads line 0x%lx: out of bounds or not its own\n", c.slot, (unsigned long)e.addr);
              }
            } else if ((val & 0xff) != ((it->second + (neg == 6 ? 1 : 0)) & 0xff) && errors++ < 10) {
              std::printf("error: copy %u line %u tagged index %lu\n", c.slot, it->second, (unsigned long)(val & 0xff));
            }
          } else if ((val & 0xff) >= 4 && errors++ < 10) {
            std::printf("error: copy %u (not dense) tagged entry %lu\n", c.slot, (unsigned long)(val & 0xff));
          }
#endif
        }
        if (!(neg == 2 && n_req == 37)) {
          pend.push_back(e);
        }
      }
      if (presenting[p] > 0 && getb(dut->gmem_rsp_ready, p, 1)) {
        presenting[p] = -1;
        last_progress = cycle;
        --n_out;
        const uint64_t rs = ((presented[p].addr * 64) - 0x100000000ull) >> 28;
        if (rs < copies.size()) {
          --copies[rs].out;
        }
      }
    }
    if (dut->lmem_req_valid && dut->lmem_req_ready) {
      last_progress = cycle;
      const uint32_t attr = uint32_t(dut->lmem_req_attr);
      const uint32_t row = uint32_t(dut->lmem_req_addr);
      const uint32_t row_hi = hi_w ? ((attr >> bar_w) & ((1u << hi_w) - 1)) : row;
      for (int i = 0; i < 128; ++i) {
        if (!getb(dut->lmem_req_byteen, i, 1)) {
          continue;
        }
        uint32_t a = (((i < 64) ? row : row_hi) * 128 + i) % kLmemSize;
        uint8_t v = uint8_t(getb(dut->lmem_req_data, i * 8, 8));
        auto it = owner.find(a);
        if (it == owner.end()) {
          if (errors++ < 10) {
            std::printf("error: stray write to LMEM 0x%x\n", a);
          }
          continue;
        }
        auto &c = copies[it->second];
        if (wrote[a]) {
          if (errors++ < 10) {
            std::printf("error: LMEM 0x%x written twice (copy %u)\n", a, c.slot);
          }
        }
        wrote[a] = 1;
        lmem[a] = v;
        ++c.written;
        if (c.expect[a] != v && errors++ < 10) {
          std::printf("error: copy %u LMEM 0x%x = 0x%02x, expected 0x%02x\n", c.slot, a, v, c.expect[a]);
        }
      }
      if ((attr >> (bar_w + hi_w)) & 1) {
        const uint32_t bar = attr & ((1u << nb_bits) - 1);
        if (bar >= copies.size() || copies[bar].done) {
          std::printf("error: completion of copy %u that is not running\n", bar);
          ++errors;
        } else {
          auto &c = copies[bar];
          if (c.written != c.expect.size()) {
            std::printf("error: copy %u completes after %u of %zu bytes\n", bar, c.written, c.expect.size());
            ++errors;
          }
          c.done = true;
          ++done;
          order.push_back(bar);
        }
      }
    }
    tick();
    if (req_fire) {
      ++next_req;
    }
    if (hold && n_out > 0 && cycle - last_inc > 300) {
      hold = false;
      hold_max = n_out;
      last_progress = cycle;
    }
  }
  // a few more cycles: nothing else may be written
  for (int i = 0; i < 1000; ++i) {
    dut->dxa_req_valid = 0;
    dut->gmem_rsp_valid = 0;
    eval();
    if (dut->lmem_req_valid) {
      std::printf("error: write after the last completion\n");
      ++errors;
    }
    tick();
  }
  for (auto &c : copies) {
    for (auto &kv : c.expect) {
      if (!wrote[kv.first] || lmem[kv.first] != kv.second) {
        if (errors++ < 20) {
          std::printf("error: copy %u LMEM 0x%x not written as expected\n", c.slot, kv.first);
        }
      }
    }
  }
  std::printf("cycles=%lu reads=%u responses=%u completion order:", (unsigned long)cycle, n_req, n_rsp);
  for (auto b : order) {
    std::printf(" %u", b);
  }
  std::printf("\n");
  bool in_order = true;
  for (size_t i = 1; i < order.size(); ++i) {
    in_order = in_order && (order[i] > order[i - 1]);
  }
  std::printf("completions %s issue order\n", in_order ? "in" : "out of");
  std::printf("reads in flight: max %u, %u with every response held, %u at the end (MAX_INFLIGHT %u)\n", n_out_max,
              hold_max, n_out, VX_CFG_DXA_MAX_INFLIGHT);
#if VX_CFG_DXA_TAGLESS
  if (hold_max < std::min<uint32_t>(VX_CFG_DXA_MAX_INFLIGHT, 256)) {
    std::printf("error: the line count never filled (%u reads held)\n", hold_max);
    ++errors;
  }
  if (n_out != 0) {
    std::printf("error: %u reads still in flight at the end\n", n_out);
    ++errors;
  }
  const bool want_in_order = (VX_CFG_DXA_CONTEXTS == 1) || (neg == 7);
  if (in_order != want_in_order) {
    std::printf("error: completions %s issue order with %d contexts\n", in_order ? "in" : "out of", VX_CFG_DXA_CONTEXTS);
    ++errors;
  }
#endif
  dut->final();
  delete dut;
  if (errors) {
    std::printf("FAILED: %u errors\n", errors);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
