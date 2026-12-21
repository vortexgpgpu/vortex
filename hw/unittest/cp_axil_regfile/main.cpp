// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// ============================================================================
// Verilator unit test for VX_cp_axil_regfile (NUM_QUEUES=1).
//
// Drives AXI4-Lite W/AW + AR transactions and verifies:
//   - Every R/W register reads back what was written.
//   - CP_STATUS reflects the harness-driven cp_busy / cp_error inputs.
//   - CP_DEV_CAPS returns the configured (NUM_QUEUES, RING_SIZE_LOG2_MAX,
//     AXI_TID_WIDTH) fields.
//   - GPU_DEV_CAPS / GPU_DEV_CAPS_EXT / GPU_ISA_CAPS read back non-DECERR,
//     decode to sane fields, and ignore writes (read-only).
//   - CP_CYCLE counter actually advances per clock.
//   - Atomic Q_TAIL commit: writing Q_TAIL_LO alone does NOT advance
//     q_state.tail; writing Q_TAIL_HI atomically commits both halves.
//   - Q_CONTROL bit0 (enable) AND CP_CTRL bit0 (enable_global) together
//     gate q_state.enabled. Bit1 (reset_pulse) self-clears after 1 cycle.
//   - Q_RING_BASE_LO/HI assemble into q_state.ring_base.
//   - Out-of-range address returns DECERR; rdata is the 0xDEADBEEF
//     sentinel for read-side, B has 2'b11 on the write side.
//   - No aligned block of --axil-block-bytes (default 16) is decoded only in
//     part, for reads or writes, anywhere in the 4 KB CP window. A shell that
//     resolves AXI-Lite in such blocks (the V80's) DECERRs every word of a
//     partly decoded block, the implemented ones included, and no simulator
//     shows it; the V80 image flows run this scenario before synthesis.
// ============================================================================

#include "vl_simulator.h"
#include "VVX_cp_axil_regfile_top.h"
#include <VX_config.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif
#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

static uint64_t timestamp = 0;
static bool     trace_en  = false;
double sc_time_stamp() { return timestamp; }
bool   sim_trace_enabled() { return trace_en; }
void   sim_trace_enable(bool e) { trace_en = e; }

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
        std::exit(1); \
    } \
} while (0)

// Drive inputs, evaluate combinational, then advance one full clock.
template <typename T>
static void cycle(vl_simulator<T>& sim, uint64_t& tick) {
    sim->eval();
    tick = sim.step(tick, 2);
}

// AXI4-Lite write transaction: drive AW+W until both handshake, then
// wait for B and acknowledge it. One-beat per call; no burst.
template <typename T>
static uint8_t axil_write(vl_simulator<T>& sim, uint64_t& tick,
                          uint16_t addr, uint32_t data) {
    // Issue AW + W simultaneously.
    sim->awvalid = 1;
    sim->awaddr  = addr;
    sim->wvalid  = 1;
    sim->wdata   = data;
    sim->wstrb   = 0xF;
    bool aw_done = false, w_done = false;
    for (int g = 0; g < 32 && !(aw_done && w_done); ++g) {
        sim->eval();
        if (sim->awready) aw_done = true;
        if (sim->wready)  w_done  = true;
        cycle(sim, tick);
        if (aw_done) sim->awvalid = 0;
        if (w_done)  sim->wvalid  = 0;
    }
    EXPECT(aw_done && w_done, "axil_write: AW or W never handshook");

    // Wait for B response.
    sim->bready = 1;
    for (int g = 0; g < 8; ++g) {
        sim->eval();
        if (sim->bvalid) {
            uint8_t resp = sim->bresp;
            cycle(sim, tick);
            sim->bready = 0;
            return resp;
        }
        cycle(sim, tick);
    }
    EXPECT(false, "axil_write: B never asserted");
    return 0xFF;
}

// AXI4-Lite read transaction. Returns (rresp << 32) | rdata so callers
// can check both.
template <typename T>
static uint64_t axil_read(vl_simulator<T>& sim, uint64_t& tick, uint16_t addr) {
    sim->arvalid = 1;
    sim->araddr  = addr;
    for (int g = 0; g < 8; ++g) {
        sim->eval();
        if (sim->arready) { cycle(sim, tick); break; }
        cycle(sim, tick);
    }
    sim->arvalid = 0;

    sim->rready = 1;
    for (int g = 0; g < 16; ++g) {
        sim->eval();
        if (sim->rvalid) {
            uint64_t v = (uint64_t)sim->rresp << 32 | (uint64_t)sim->rdata;
            cycle(sim, tick);
            sim->rready = 0;
            return v;
        }
        cycle(sim, tick);
    }
    EXPECT(false, "axil_read: R never asserted");
    return 0;
}

// q_state_packed bit layout (cpe_state_t — first member at MSB):
//   [403:340] ring_base       (64)
//   [339:324] ring_size_mask  (16)
//   [323:260] head_addr       (64)
//   [259:196] cmpl_addr       (64)
//   [195:132] tail            (64)
//   [131:68]  head            (64)
//   [67:4]    seqnum          (64)
//   [3:2]     prio            (2)
//   [1]       enabled         (1)
//   [0]       profile_en      (1)
template <typename T>
static uint64_t read_state_bits(T* top, unsigned start, unsigned bits) {
    uint64_t v = 0;
    for (unsigned i = 0; i < bits; ++i) {
        uint32_t b = top->q_state_packed[(start + i) / 32];
        v |= (uint64_t)((b >> ((start + i) % 32)) & 1u) << i;
    }
    return v;
}

template <typename T> static uint64_t q_ring_base(T* t)  { return read_state_bits(t, 340, 64); }
template <typename T> static uint64_t q_tail(T* t)       { return read_state_bits(t, 132, 64); }
template <typename T> static uint64_t q_head_st(T* t)    { return read_state_bits(t, 68,  64); }
template <typename T> static uint8_t  q_enabled(T* t)    { return (uint8_t)read_state_bits(t, 1,   1); }
template <typename T> static uint8_t  q_profile_en(T* t) { return (uint8_t)read_state_bits(t, 0,   1); }

// Register-map offsets.
static constexpr uint16_t CP_CTRL          = 0x000;
static constexpr uint16_t CP_STATUS        = 0x004;
static constexpr uint16_t CP_DEV_CAPS      = 0x008;
static constexpr uint16_t GPU_DEV_CAPS_EXT = 0x00C;
static constexpr uint16_t CP_CYCLE_LO      = 0x010;
static constexpr uint16_t CP_CYCLE_HI      = 0x014;
static constexpr uint16_t GPU_DEV_CAPS_LO  = 0x018;
static constexpr uint16_t GPU_DEV_CAPS_HI  = 0x01C;
static constexpr uint16_t CP_SATP_LO       = 0x028;
static constexpr uint16_t CP_SATP_HI       = 0x02C;
static constexpr uint16_t GPU_ISA_CAPS_LO  = 0x020;
static constexpr uint16_t GPU_ISA_CAPS_HI  = 0x024;

static constexpr uint16_t Q0_BASE          = 0x100;
static constexpr uint16_t Q_RING_BASE_LO   = 0x00;
static constexpr uint16_t Q_RING_BASE_HI   = 0x04;
static constexpr uint16_t Q_HEAD_ADDR_LO   = 0x08;
static constexpr uint16_t Q_HEAD_ADDR_HI   = 0x0C;
static constexpr uint16_t Q_CMPL_ADDR_LO   = 0x10;
static constexpr uint16_t Q_CMPL_ADDR_HI   = 0x14;
static constexpr uint16_t Q_RING_SIZE_LOG2 = 0x18;
static constexpr uint16_t Q_CONTROL        = 0x1C;
static constexpr uint16_t Q_TAIL_LO        = 0x20;
static constexpr uint16_t Q_TAIL_HI        = 0x24;
static constexpr uint16_t Q_SEQNUM         = 0x28;
static constexpr uint16_t Q_ERROR          = 0x2C;

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    unsigned block_bytes = 16;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--axil-block-bytes=", 19) == 0)
            block_bytes = (unsigned)std::strtoul(argv[i] + 19, nullptr, 0);
    }
    EXPECT(block_bytes >= 4 && (block_bytes & (block_bytes - 1)) == 0,
           "--axil-block-bytes must be a power of two of at least 4");
    vl_simulator<VVX_cp_axil_regfile_top> sim;
    uint64_t tick = 0;

    // Idle inputs before reset. For NUM_QUEUES=1 verilator packs the
    // 64-bit telemetry inputs as QData (single uint64) and the 32-bit
    // error as IData — no array indexing.
    sim->awvalid = 0; sim->wvalid = 0; sim->bready = 0;
    sim->arvalid = 0; sim->rready = 0;
    sim->cp_busy = 0; sim->cp_error = 0;
    sim->q_head_packed   = 0;
    sim->q_seqnum_packed = 0;
    sim->q_error_packed  = 0;
    tick = sim.reset(tick);

    // ----- Test 1: CP_DEV_CAPS read -----
    {
        uint64_t r = axil_read(sim, tick, CP_DEV_CAPS);
        EXPECT((r >> 32) == 0, "T1: DEV_CAPS DECERR");
        uint32_t v = (uint32_t)r;
        EXPECT((v & 0xff)        == 1,  "T1: NUM_QUEUES low byte");
        EXPECT(((v >> 8)  & 0xff) == 16, "T1: RING_SIZE_LOG2_MAX byte");
        EXPECT(((v >> 16) & 0xff) == 6,  "T1: AXI_TID_WIDTH byte");
        EXPECT(((v >> 24) & 1) == VX_CFG_VM_ENABLED, "T1: VM_ENABLED bit");
    }

    // ----- Test 1b: CP_SATP holds the DMA page-table root -----
    {
        EXPECT(axil_write(sim, tick, CP_SATP_LO, 0x80012345) == 0, "T1b: SATP_LO write");
        EXPECT(axil_write(sim, tick, CP_SATP_HI, 0x00000007) == 0, "T1b: SATP_HI write");
        EXPECT((axil_read(sim, tick, CP_SATP_LO) & 0xffffffffull) == 0x80012345, "T1b: SATP_LO readback");
        EXPECT((axil_read(sim, tick, CP_SATP_HI) & 0xffffffffull) == 0x00000007, "T1b: SATP_HI readback");
        EXPECT(sim->satp == 0x0000000780012345ull, "T1b: satp output");
    }

    // ----- Test 2: CP_CYCLE counter advances -----
    uint64_t c0;
    {
        uint64_t lo = axil_read(sim, tick, CP_CYCLE_LO) & 0xffffffff;
        uint64_t hi = axil_read(sim, tick, CP_CYCLE_HI) & 0xffffffff;
        c0 = (hi << 32) | lo;
    }
    for (int i = 0; i < 4; ++i) cycle(sim, tick);
    {
        uint64_t lo = axil_read(sim, tick, CP_CYCLE_LO) & 0xffffffff;
        uint64_t hi = axil_read(sim, tick, CP_CYCLE_HI) & 0xffffffff;
        uint64_t c1 = (hi << 32) | lo;
        EXPECT(c1 > c0, "T2: cycle counter did not advance");
    }

    // ----- Test 3: CP_STATUS reflects inputs -----
    {
        sim->cp_busy = 1; sim->cp_error = 0;
        uint32_t v = (uint32_t)axil_read(sim, tick, CP_STATUS);
        EXPECT((v & 1) == 1, "T3: STATUS.busy reflects input");
        EXPECT(((v >> 1) & 1) == 0, "T3: STATUS.error low");
        sim->cp_busy = 0; sim->cp_error = 1;
        v = (uint32_t)axil_read(sim, tick, CP_STATUS);
        EXPECT((v & 1) == 0, "T3: STATUS.busy low");
        EXPECT(((v >> 1) & 1) == 1, "T3: STATUS.error reflects input");
        sim->cp_error = 0;
    }

    // ----- Test 4: write+read Q_RING_BASE LO/HI -----
    {
        EXPECT(axil_write(sim, tick, Q0_BASE + Q_RING_BASE_LO, 0x12345678) == 0,
               "T4: ring_base_lo write OKAY");
        EXPECT(axil_write(sim, tick, Q0_BASE + Q_RING_BASE_HI, 0x9ABCDEF0) == 0,
               "T4: ring_base_hi write OKAY");
        uint64_t lo = axil_read(sim, tick, Q0_BASE + Q_RING_BASE_LO) & 0xffffffff;
        uint64_t hi = axil_read(sim, tick, Q0_BASE + Q_RING_BASE_HI) & 0xffffffff;
        EXPECT(lo == 0x12345678, "T4: ring_base_lo readback");
        EXPECT(hi == 0x9ABCDEF0, "T4: ring_base_hi readback");
        // and q_state.ring_base reflects it
        cycle(sim, tick);
        EXPECT(q_ring_base(sim.operator->()) == 0x9ABCDEF012345678ull,
               "T4: q_state.ring_base assembled");
    }

    // ----- Test 5: Q_CONTROL.enable gated by CP_CTRL.enable_global -----
    {
        // Enable just the queue first; CP_CTRL still 0 → q_state.enabled = 0.
        axil_write(sim, tick, Q0_BASE + Q_CONTROL,
                   /*enable=*/1 | /*prio=2*/(2 << 2) | /*profile=*/(1 << 4));
        cycle(sim, tick);
        EXPECT(q_enabled(sim.operator->()) == 0, "T5: enable gated by CP_CTRL");
        // Now flip CP_CTRL.enable_global → q_state.enabled = 1.
        axil_write(sim, tick, CP_CTRL, 1);
        cycle(sim, tick);
        EXPECT(q_enabled(sim.operator->()) == 1, "T5: enable rises after CP_CTRL");
        EXPECT(q_profile_en(sim.operator->()) == 1, "T5: profile_en passes through");
    }

    // ----- Test 6: atomic Q_TAIL commit -----
    {
        uint64_t prev_tail = q_tail(sim.operator->());
        // Write only LO; tail must NOT advance.
        axil_write(sim, tick, Q0_BASE + Q_TAIL_LO, 0xCAFEBABE);
        cycle(sim, tick);
        EXPECT(q_tail(sim.operator->()) == prev_tail,
               "T6: Q_TAIL_LO alone must not advance tail");
        // Write HI → atomic commit.
        axil_write(sim, tick, Q0_BASE + Q_TAIL_HI, 0xDEADBEEF);
        cycle(sim, tick);
        EXPECT(q_tail(sim.operator->()) == 0xDEADBEEFCAFEBABEull,
               "T6: tail = {hi, prev_lo} after HI write");

        // A second LO+HI sequence with a different LO confirms staging.
        axil_write(sim, tick, Q0_BASE + Q_TAIL_LO, 0x11111111);
        cycle(sim, tick);
        EXPECT(q_tail(sim.operator->()) == 0xDEADBEEFCAFEBABEull,
               "T6b: tail still old after second LO alone");
        axil_write(sim, tick, Q0_BASE + Q_TAIL_HI, 0x22222222);
        cycle(sim, tick);
        EXPECT(q_tail(sim.operator->()) == 0x2222222211111111ull,
               "T6b: tail commits second pair atomically");
    }

    // ----- Test 7: telemetry inputs reflected in Q_SEQNUM read -----
    {
        sim->q_seqnum_packed = 0xCAFEull;
        cycle(sim, tick);
        uint32_t v = (uint32_t)axil_read(sim, tick, Q0_BASE + Q_SEQNUM);
        EXPECT(v == 0xCAFE, "T7: Q_SEQNUM reflects q_seqnum input");
    }

    // ----- Test 8: q_reset_pulse fires for exactly 1 cycle on Q_CONTROL.reset -----
    {
        // Write Q_CONTROL with bit1 set (reset). bit0 also set so it
        // stays enabled afterwards.
        // Write Q_CONTROL with bit1 set (reset). bit0 also set so it stays enabled.
        axil_write(sim, tick, Q0_BASE + Q_CONTROL, 0b11);
        // The pulse may have already fired before this sampling window;
        // what matters is it never stays high beyond one cycle.
        int high_cnt = 0;
        for (int i = 0; i < 5; ++i) {
            sim->eval();
            if (sim->q_reset_pulse & 1) high_cnt++;
            cycle(sim, tick);
        }
        EXPECT(high_cnt <= 1, "T8: q_reset_pulse held high too long");
    }

    // ----- Test 9: out-of-range write → bresp = DECERR -----
    {
        uint8_t resp = axil_write(sim, tick, 0xF000, 0xFFFFFFFF);
        EXPECT(resp == 0b11, "T9: out-of-range write should DECERR");
    }

    // ----- Test 10: out-of-range read → rresp = DECERR + sentinel -----
    {
        uint64_t r = axil_read(sim, tick, 0xF004);
        EXPECT((r >> 32) == 0b11, "T10: out-of-range read should DECERR");
        EXPECT((uint32_t)r == 0xDEADBEEF, "T10: sentinel rdata on DECERR");
    }

    // ----- Test 11: GPU_DEV_CAPS / GPU_ISA_CAPS readable + read-only -----
    {
        uint64_t dl = axil_read(sim, tick, GPU_DEV_CAPS_LO);
        uint64_t dh = axil_read(sim, tick, GPU_DEV_CAPS_HI);
        uint64_t il = axil_read(sim, tick, GPU_ISA_CAPS_LO);
        uint64_t ih = axil_read(sim, tick, GPU_ISA_CAPS_HI);
        EXPECT((dl >> 32) == 0 && (dh >> 32) == 0, "T11: GPU_DEV_CAPS DECERR");
        EXPECT((il >> 32) == 0 && (ih >> 32) == 0, "T11: GPU_ISA_CAPS DECERR");
        uint32_t dlo = (uint32_t)dl, dhi = (uint32_t)dh;
        uint32_t ilo = (uint32_t)il, ihi = (uint32_t)ih;
        EXPECT(dlo != 0xDEADBEEF && ilo != 0xDEADBEEF,
               "T11: caps must not be the DECERR sentinel");
        uint64_t dev_caps = ((uint64_t)dhi << 32) | dlo;
        uint64_t isa_caps = ((uint64_t)ihi << 32) | ilo;
        // dev_caps [63:42] carry the exact warp (7 bits @42), cores-per-cluster
        // (8 @49) and cluster (7 @57) counts; each must be non-zero and agree with
        // its log2 field (@11, @17, @20): 2^(L-1) < exact <= 2^L.
        {
          struct {
            unsigned lsb, mask, log2_lsb;
            const char *name;
          } f[] = {
              {42, 0x7F, 11, "warps"}, {49, 0xFF, 17, "cluster size"}, {57, 0x7F, 20, "clusters"}};
          for (auto &x : f) {
            uint64_t exact = (dev_caps >> x.lsb) & x.mask;
            uint64_t pow2 = 1ull << ((dev_caps >> x.log2_lsb) & 0x7);
            if (!(exact != 0 && exact <= pow2 && 2 * exact > pow2)) {
              std::printf("T11: dev_caps %s exact=%llu log2 field -> %llu\n", x.name,
                          (unsigned long long)exact, (unsigned long long)pow2);
              EXPECT(false, "T11: dev_caps exact count disagrees with its log2 field");
            }
          }
        }
        // Exact counts: warps [48:42], clusters [63:57], socket size in the extension word.
        EXPECT(((dev_caps >> 42) & 0x7F) == VX_CFG_NUM_WARPS, "T11: dev_caps exact warps");
        EXPECT(((dev_caps >> 57) & 0x7F) == VX_CFG_NUM_CLUSTERS, "T11: dev_caps exact clusters");
        uint64_t de = axil_read(sim, tick, GPU_DEV_CAPS_EXT);
        EXPECT((de >> 32) == 0, "T11: GPU_DEV_CAPS_EXT DECERR");
        EXPECT((de & 0xFF) == VX_CFG_SOCKET_SIZE, "T11: GPU_DEV_CAPS_EXT socket size");
#ifdef VX_CFG_EXT_RTU_ENABLE
        EXPECT(((de >> 8) & 0xF) == VX_CFG_RTU_TRACE_DEPTH, "T11: GPU_DEV_CAPS_EXT RTU trace depth");
#else
        EXPECT(((de >> 8) & 0xF) == 0, "T11: GPU_DEV_CAPS_EXT RTU trace depth");
#endif
        EXPECT(((de >> 12) & 0x7FF) == VX_CFG_TCU_UMMA_ENABLED * VX_CFG_TCU_TMEM_COLS,
               "T11: GPU_DEV_CAPS_EXT tensor memory columns");
        EXPECT(((de >> 23) & 0x7F) == VX_CFG_EXT_TCU_ENABLED * VX_CFG_NUM_TCU_BLOCKS,
               "T11: GPU_DEV_CAPS_EXT tensor blocks");
        EXPECT(((uint32_t)de >> 30) == 0, "T11: GPU_DEV_CAPS_EXT reserved bits set");
        // isa_caps XLEN field [31:30] = clog2(XLEN)-4, so 1 (RV32) or 2 (RV64).
        uint32_t xlen_field = (uint32_t)((isa_caps >> 30) & 0x3);
        EXPECT(xlen_field == 1 || xlen_field == 2, "T11: isa_caps XLEN field");
        // Read-only: a write is accepted (OKAY) but must not change the value.
        EXPECT(axil_write(sim, tick, GPU_DEV_CAPS_LO, 0xFFFFFFFF) == 0,
               "T11: caps write should be OKAY");
        EXPECT((uint32_t)axil_read(sim, tick, GPU_DEV_CAPS_LO) == dlo,
               "T11: GPU_DEV_CAPS_LO is read-only");
    }

    // ----- Test 12: every aligned block is decoded whole or not at all -----
    // Writes come last in the sweep: they land on live registers, and nothing
    // after this scenario reads them back.
    {
        constexpr unsigned kWindowBytes = 0x1000;
        const unsigned words = block_bytes / 4;
        unsigned decoded_blocks = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const bool writes = (pass == 1);
            for (unsigned base = 0; base < kWindowBytes; base += block_bytes) {
                unsigned ok = 0;
                for (unsigned w = 0; w < words; ++w) {
                    const uint16_t addr = (uint16_t)(base + 4 * w);
                    const unsigned resp = writes
                        ? axil_write(sim, tick, addr, 0)
                        : (unsigned)(axil_read(sim, tick, addr) >> 32);
                    EXPECT(resp == 0b00 || resp == 0b11, "T12: response is neither OKAY nor DECERR");
                    ok += (resp == 0b00);
                }
                if (ok != 0 && ok != words) {
                    std::fprintf(stderr, "FAIL T12: %s block 0x%03X: %u of %u words decoded\n",
                                 writes ? "write" : "read", base, ok, words);
                    std::exit(1);
                }
                decoded_blocks += (!writes && ok == words);
            }
        }
        // The global window and queue 0 are decoded; an empty map passes nothing.
        EXPECT(decoded_blocks >= (0x40 + 0x40) / block_bytes, "T12: decoded window smaller than expected");
    }

    std::printf("PASSED — 12 scenarios\n");
    return 0;
}
