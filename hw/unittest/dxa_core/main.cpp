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

// DXA core unit test. Without DXA_LMEM_ROW: reset and idle cycles (the core
// elaborates and resets cleanly). With DXA_LMEM_ROW and bank rows wider than
// a memory line, the row assembly of one worker:
// - tile rows narrower than a bank row share it, and the beats of one bank
//   row leave as one write;
// - a tile row as wide as a bank row fills it alone, so the beat of its first
//   line is written without waiting for the second line;
// - a beat that fills a bank row of packed narrow tile rows leaves at once,
//   as fast as the wide row's;
// - a multicast writes each receiver's bank row apart, at once, without
//   holding the last receiver's for more of its row.
// With workers behind an arbiter, a transfer staged behind a running one on a
// stalled memory: its first read reaches memory three cycles after the
// running one's last.

#include "VVX_dxa_core_top.h"
#include "VX_config.h"
#include "VX_types.h"
#include "dxa_meta.h"
#include "verilated.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <type_traits>
#include <vector>
#ifdef VCD_OUTPUT
#include "verilated_vcd_c.h"
#endif
#ifdef SAIF_OUTPUT
#include "verilated_saif_c.h"
#endif

#if defined(VCD_OUTPUT) && defined(SAIF_OUTPUT)
#error "VCD_OUTPUT and SAIF_OUTPUT cannot both be defined"
#endif

#define MAX_SIM_CYCLES 1000

// The socket's configurations whose workers share a memory port, staging by
// first ready.
#define DXA_HANDOVER_CASE (VX_CFG_NUM_DXA_CORES > 1 && VX_CFG_DXA_MEM_PORTS < VX_CFG_NUM_DXA_CORES && !VX_CFG_DXA_PREFER_IDLE && !VX_CFG_DXA_LMEM_ROW && VX_CFG_DXA_CONTEXTS > 1)

static VVX_dxa_core_top* dut;
static uint64_t sim_time = 0;

#ifdef VCD_OUTPUT
static VerilatedVcdC* vcd;
#endif
#ifdef SAIF_OUTPUT
static VerilatedSaifC* saif;
#endif

static void tick() {
    dut->clk ^= 1;
    dut->eval();
#ifdef VCD_OUTPUT
    vcd->dump(sim_time);
#endif
#ifdef SAIF_OUTPUT
    saif->dump(sim_time);
#endif
    ++sim_time;
}

static void clock_cycle() {
    tick(); // posedge
    tick(); // negedge
}

static void reset_dut(int cycles = 4) {
    dut->reset = 1;
    for (int i = 0; i < cycles; i++)
        clock_cycle();
    dut->reset = 0;
}

#if VX_CFG_DXA_LMEM_ROW || DXA_HANDOVER_CASE

[[noreturn]] static void fail(const char *msg) {
  std::cout << "FAILED: " << msg << std::endl;
  std::exit(1);
}

constexpr uint32_t ROW_BYTES = VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8); // bank row
constexpr uint32_t LINE_BYTES = VX_CFG_L2_WORD_SIZE;                      // memory line

using gtag_t = std::remove_reference_t<decltype(dut->gmem_req_tag)>;

struct Read {
  uint64_t addr;
  gtag_t tag;
  uint64_t cycle;
};
struct Write {
  uint64_t cycle;
  uint64_t addr;
  std::vector<uint8_t> byteen;
  std::vector<uint8_t> data;
  bool done;
};

static uint64_t cycle = 0;
static std::deque<Read> reads;
static std::vector<Write> writes;

template <typename T>
static uint8_t byte_of(const T &v, uint32_t i) {
  return reinterpret_cast<const uint8_t *>(&v)[i];
}
template <typename T>
static void set_byte(T &v, uint32_t i, uint8_t b) {
  reinterpret_cast<uint8_t *>(&v)[i] = b;
}

// Port 0's field of a packed port array (a scalar or a wide word), `width` bits.
template <typename T>
static uint64_t port0_bits(const T &v, uint32_t width) {
  uint64_t x = 0;
  for (uint32_t b = 0; b < width; ++b)
    x |= uint64_t((byte_of(v, b / 8) >> (b % 8)) & 1) << b;
  return x;
}

// One clock; records the memory read taken at its edge on port 0 and the LMEM
// write presented after it.
static void step() {
  constexpr uint32_t GMEM_ADDR_BITS = VX_CFG_MEM_ADDR_WIDTH - __builtin_ctz(LINE_BYTES);
  dut->eval(); // the inputs set since the last edge
  const bool read = dut->gmem_req_valid & dut->gmem_req_ready & 1;
  const Read r{port0_bits(dut->gmem_req_addr, GMEM_ADDR_BITS) * LINE_BYTES, dut->gmem_req_tag, cycle};
  if (read && (dut->gmem_req_rw & 1))
    fail("unexpected memory write");
  clock_cycle();
  ++cycle;
  if (read)
    reads.push_back(r);
#if VX_CFG_DXA_LMEM_ROW
  if (dut->lmem_req_valid & 1) {
    Write w;
    w.cycle = cycle;
    w.addr = uint64_t(dut->lmem_req_addr) * ROW_BYTES;
    w.byteen.resize(ROW_BYTES);
    w.data.resize(ROW_BYTES);
    for (uint32_t i = 0; i < ROW_BYTES; ++i) {
      w.byteen[i] = (byte_of(dut->lmem_req_byteen, i / 8) >> (i % 8)) & 1;
      w.data[i] = byte_of(dut->lmem_req_data, i);
    }
    w.done = (dut->lmem_req_done & 1) != 0;
    writes.push_back(w);
  }
#endif
}

static void dcr_write(uint32_t addr, uint32_t value) {
  dut->dcr_req_valid = 1;
  dut->dcr_req_rw = 1;
  dut->dcr_req_addr = addr;
  dut->dcr_req_data = value;
  step();
  dut->dcr_req_valid = 0;
}

// Descriptor slot 0: a byte tensor of rows `size0` bytes long, `pitch` apart.
static void set_desc(uint64_t base, uint32_t rank, uint32_t size0, uint32_t size1,
                     uint32_t pitch, uint32_t tile0, uint32_t tile1, uint32_t smem_stride = 0) {
  const uint32_t d = VX_DCR_DXA_DESC_BASE;
  dcr_write(d + VX_DCR_DXA_DESC_BASE_LO_OFF, uint32_t(base));
  dcr_write(d + VX_DCR_DXA_DESC_BASE_HI_OFF, uint32_t(base >> 32));
  dcr_write(d + VX_DCR_DXA_DESC_SIZE0_OFF, size0);
  dcr_write(d + VX_DCR_DXA_DESC_SIZE1_OFF, size1);
  dcr_write(d + VX_DCR_DXA_DESC_STRIDE0_OFF, pitch);
  dcr_write(d + VX_DCR_DXA_DESC_META_OFF, rank << DXA_DESC_META_DIM_LSB); // 1-byte elements, row-major
  dcr_write(d + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dcr_write(d + VX_DCR_DXA_DESC_ESTRIDE1_OFF, 1);
  dcr_write(d + VX_DCR_DXA_DESC_TILESIZE01_OFF, tile0 | (tile1 << 16));
  dcr_write(d + VX_DCR_DXA_DESC_CFILL_OFF, 0);
  dcr_write(d + VX_DCR_DXA_DESC_SMEM_STRIDE_OFF, smem_stride);
}

// dxa_req_data_t, from its LSB: cta_mask, coords[0..4], meta, smem_addr, then
// wid, uuid and core_id (all 0 here: core 0, warp 0).
static void issue(uint32_t smem_addr, uint32_t cta_mask = 1) {
  constexpr uint32_t CTA_MASK_LSB = 0;
  constexpr uint32_t META_LSB = VX_CFG_NUM_WARPS + 5 * 32;
  constexpr uint32_t SMEM_ADDR_LSB = META_LSB + 32;
  auto &req = dut->dxa_req_data;
  std::memset(&req, 0, sizeof(req));
  auto set_bits = [&](uint32_t lsb, uint32_t width, uint64_t value) {
    for (uint32_t i = 0; i < width; ++i) {
      const uint32_t b = lsb + i;
      uint8_t &byte = reinterpret_cast<uint8_t *>(&req)[b / 8];
      byte = uint8_t((byte & ~(1u << (b % 8))) | (((value >> i) & 1) << (b % 8)));
    }
  };
  set_bits(CTA_MASK_LSB, 2, cta_mask); // one CTA, or two for a multicast
  set_bits(META_LSB, 32, 0);           // descriptor slot 0, barrier 0
  set_bits(SMEM_ADDR_LSB, 32, smem_addr);
  dut->dxa_req_valid = 1;
  for (int i = 0; i < 100 && !dut->dxa_req_ready; ++i)
    step();
  if (!dut->dxa_req_ready)
    fail("the DXA did not take the request");
  step();
  dut->dxa_req_valid = 0;
}

static void run_idle(int n) {
  for (int i = 0; i < n; ++i)
    step();
}

#if VX_CFG_DXA_LMEM_ROW
static_assert(ROW_BYTES == 2 * LINE_BYTES, "the row cases take a bank row of two lines");

static uint8_t pattern(uint64_t byte_addr) { return uint8_t(byte_addr * 7 + 3); }

static void wait_reads(size_t n) {
  for (int i = 0; i < 200 && reads.size() < n; ++i)
    step();
  if (reads.size() != n)
    fail("unexpected number of memory reads");
}

// Returns the read of line `addr` with that line's pattern, for one cycle.
static void respond(uint64_t addr) {
  for (auto it = reads.begin(); it != reads.end(); ++it) {
    if (it->addr != addr)
      continue;
    dut->gmem_rsp_valid = 1;
    dut->gmem_rsp_tag = it->tag;
    for (uint32_t i = 0; i < LINE_BYTES; ++i)
      set_byte(dut->gmem_rsp_data, i, pattern(addr + i));
    reads.erase(it);
    for (int i = 0; i < 100 && !(dut->gmem_rsp_ready & 1); ++i)
      step();
    step();
    dut->gmem_rsp_valid = 0;
    return;
  }
  fail("no read of the line to answer");
}

// Four 32-byte tile rows, one per memory line, fill one bank row.
static void test_narrow_rows() {
  const uint64_t gbase = 0x10000;
  const uint32_t tile0 = ROW_BYTES / 4, smem = 8 * ROW_BYTES;
  set_desc(gbase, 2, tile0, 4, LINE_BYTES, tile0, 4);
  writes.clear();
  issue(smem);
  wait_reads(4);
  for (uint32_t r = 0; r < 4; ++r)
    respond(gbase + r * LINE_BYTES);
  run_idle(100);
  std::cout << "narrow rows: " << writes.size() << " write(s)" << std::endl;
  if (writes.size() != 1)
    fail("the beats of a bank row shared by narrow tile rows must leave as one write");
  const auto &w = writes[0];
  if (w.addr != smem || !w.done)
    fail("narrow rows: unexpected address or completion");
  for (uint32_t i = 0; i < ROW_BYTES; ++i) {
    const uint32_t r = i / tile0, c = i % tile0;
    if (!w.byteen[i] || w.data[i] != pattern(gbase + r * LINE_BYTES + c))
      fail("narrow rows: unexpected bytes");
  }
}

// cycles from a line's response to the write of a beat that goes at once
static uint64_t wide_latency = 0;

// One tile row as wide as a bank row: its first line is written at once.
static void test_wide_row() {
  const uint64_t gbase = 0x20000;
  const uint32_t smem = 16 * ROW_BYTES;
  set_desc(gbase, 1, ROW_BYTES, 1, 0, ROW_BYTES, 1);
  writes.clear();
  issue(smem);
  wait_reads(2);
  const uint64_t t0 = cycle;
  respond(gbase);
  run_idle(32); // half of DXA_ROW_HOLD
  if (!writes.empty())
    wide_latency = writes[0].cycle - t0;
  std::cout << "wide row: " << writes.size() << " write(s) within 32 cycles";
  if (!writes.empty())
    std::cout << ", first after " << (writes[0].cycle - t0) << " cycles";
  std::cout << std::endl;
  if (writes.size() != 1)
    fail("a beat of a tile row as wide as a bank row must not wait for the rest of the row");
  respond(gbase + LINE_BYTES);
  run_idle(100);
  if (writes.size() != 2 || !writes[1].done)
    fail("wide row: the second line must complete the transfer");
  for (uint32_t k = 0; k < 2; ++k) {
    for (uint32_t i = 0; i < ROW_BYTES; ++i) {
      const bool mine = (i / LINE_BYTES) == k;
      if (writes[k].byteen[i] != mine || (mine && writes[k].data[i] != pattern(gbase + i)))
        fail("wide row: unexpected bytes");
    }
  }
  if (writes[0].addr != smem || writes[1].addr != smem)
    fail("wide row: unexpected address");
}

// Answers the reads outstanding, lowest address first, until none is left.
static void respond_all() {
  for (int i = 0; i < 100 && !reads.empty(); ++i) {
    uint64_t lo = reads.front().addr;
    for (const auto &r : reads)
      lo = std::min(lo, r.addr);
    respond(lo);
    run_idle(4);
  }
}

// Eight 32-byte tile rows packed in 256 bytes of memory and of the shared
// memory: two bank rows of four tile rows each, a read per tile row. The
// transfer waits for rows (its tile rows are narrower than a bank row), but
// the beat that fills a row has nothing to wait for: it leaves as fast as the
// wide row's beat.
static void test_full_row_beat() {
  const uint64_t gbase = 0x30000;
  const uint32_t tile0 = ROW_BYTES / 4, smem = 24 * ROW_BYTES;
  set_desc(gbase, 2, tile0, 8, tile0, tile0, 8);
  writes.clear();
  reads.clear();
  issue(smem);
  wait_reads(8);
  for (uint32_t r = 0; r < 3; ++r) {
    respond(gbase + (r * tile0) / LINE_BYTES * LINE_BYTES);
    run_idle(4);
  }
  const uint64_t t0 = cycle;
  respond(gbase + (3 * tile0) / LINE_BYTES * LINE_BYTES);
  run_idle(32);
  std::cout << "full-row beat: " << writes.size() << " write(s) before the second row";
  if (!writes.empty())
    std::cout << ", first write " << (writes[0].cycle - t0) << " cycles after its row's last line";
  std::cout << " (wide row: " << wide_latency << ")" << std::endl;
  if (writes.empty() || writes[0].cycle - t0 != wide_latency)
    fail("a beat that fills its bank row must leave as fast as a wide row's beat");
  if (writes[0].addr != smem)
    fail("full-row beat: unexpected address");
  for (uint32_t i = 0; i < ROW_BYTES; ++i) {
    if (!writes[0].byteen[i] || writes[0].data[i] != pattern(gbase + i))
      fail("full-row beat: unexpected bytes");
  }
  respond_all();
  run_idle(100);
  if (writes.empty() || !writes.back().done)
    fail("full-row beat: the transfer must complete");
}

// Four 32-byte tile rows multicast to two CTAs: each line's beat is replayed
// to both receivers' rows, which no later beat of the same receiver reaches
// before the next line. Both go at once; the second receiver's is not held
// for more of its row.
static void test_multicast_row() {
  const uint64_t gbase = 0x40000;
  const uint32_t tile0 = ROW_BYTES / 4, smem = 32 * ROW_BYTES;
  set_desc(gbase, 2, tile0, 4, LINE_BYTES, tile0, 4, 8 * ROW_BYTES);
  writes.clear();
  reads.clear();
  issue(smem, 3);
  wait_reads(4);
  respond(gbase);
  run_idle(32); // half of DXA_ROW_HOLD
  std::cout << "multicast row: " << writes.size() << " write(s) within 32 cycles" << std::endl;
  if (writes.size() != 2)
    fail("a multicast beat must be written to each receiver at once");
  if (writes[0].addr != smem || writes[1].addr == smem)
    fail("multicast row: unexpected addresses");
  for (uint32_t k = 0; k < 2; ++k) {
    for (uint32_t i = 0; i < ROW_BYTES; ++i) {
      const bool mine = i < tile0;
      if (writes[k].byteen[i] != mine || (mine && writes[k].data[i] != pattern(gbase + i)))
        fail("multicast row: unexpected bytes");
    }
  }
  for (uint32_t r = 1; r < 4; ++r)
    respond(gbase + r * LINE_BYTES);
  run_idle(100);
  if (writes.empty() || !writes.back().done)
    fail("multicast row: the transfer must complete");
}

#endif // VX_CFG_DXA_LMEM_ROW

#if DXA_HANDOVER_CASE

// A transfer staged behind a running one on the same worker, behind a stalled
// memory: it starts two cycles after the running one issues its last read
// into the worker's request buffer, whose ready is registered, and issues its
// first read a cycle later. Its first read reaches memory three cycles after
// the running one's last (the SimX case in tests/unittest/dxa_ooo).
// The gap comes from the worker's buffer alone, so it holds with or without
// an arbiter in front of memory; case hw-dxa-core-handover runs it with the
// top's memory ports as the socket's (PARAMS=-GGMEM_OUT_PORTS=<DXA_MEM_PORTS>),
// so the workers share their arbiters as in the GPU.
static void test_stalled_handover() {
  constexpr uint32_t lines = 8;
  const uint64_t gbase = 0x40000;
  set_desc(gbase, 1, lines * LINE_BYTES, 1, 0, lines * LINE_BYTES, 1);
  reads.clear();
  dut->gmem_req_ready = 0;
  // Both requests take the first worker: the second reaches it once the first
  // has started and freed its setup slot, and is staged behind it.
  issue(0);
  run_idle(20);
  issue(lines * LINE_BYTES);
  run_idle(40);
  dut->gmem_req_ready = 1;
  run_idle(100);
  if (reads.size() != 2 * lines)
    fail("stalled handover: unexpected number of reads");
  const uint64_t last = reads[lines - 1].cycle, first = reads[lines].cycle;
  std::cout << "stalled handover: last read of the first transfer at " << last
            << ", first of the second at " << first << std::endl;
  if (first - last != 3)
    fail("stalled handover: the staged transfer's first read must reach memory three cycles after the last");
}

#endif // DXA_HANDOVER_CASE

#endif // VX_CFG_DXA_LMEM_ROW || DXA_HANDOVER_CASE

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    dut = new VVX_dxa_core_top;
    dut->clk   = 0;
    dut->reset = 0;

#ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    vcd = new VerilatedVcdC;
    dut->trace(vcd, 99);
    const char* vcd_file = std::getenv("VCD_FILE");
    vcd->open(vcd_file ? vcd_file : "trace.vcd");
#endif
#ifdef SAIF_OUTPUT
    Verilated::traceEverOn(true);
    saif = new VerilatedSaifC;
    dut->trace(saif, 99);
    const char* saif_file = std::getenv("SAIF_FILE");
    saif->open(saif_file ? saif_file : "trace.saif");
#endif

    // ---- tie off unused inputs -------------------------------------------
    dut->dcr_req_valid  = 0;
    dut->dcr_req_rw     = 0;
    dut->dxa_req_valid  = 0;
    dut->gmem_rsp_valid = 0;
    auto all_ready = [](uint32_t ports) { return (ports >= 32) ? ~0u : ((1u << ports) - 1); };
    dut->gmem_req_ready = all_ready(VX_CFG_NUM_DXA_CORES);
    dut->lmem_req_ready = all_ready(VX_CFG_SOCKET_SIZE);

    reset_dut();

    // ---- run a few idle cycles -------------------------------------------
    for (int i = 0; i < MAX_SIM_CYCLES; i++)
        clock_cycle();

#if VX_CFG_DXA_LMEM_ROW
    test_narrow_rows();
    test_wide_row();
    test_full_row_beat();
    test_multicast_row();
#endif
#if DXA_HANDOVER_CASE
    test_stalled_handover();
#endif

    std::cout << "PASSED" << std::endl;

#ifdef VCD_OUTPUT
    vcd->close();
    delete vcd;
#endif
#ifdef SAIF_OUTPUT
    saif->close();
    delete saif;
#endif
    dut->final();
    delete dut;
    return 0;
}
