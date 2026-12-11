// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// ============================================================================
// Verilator unit test for VX_cp_event_unit (CMD_EVENT_SIGNAL / CMD_EVENT_WAIT).
//
// The slave is an AXI memory of 64-byte lines: a narrow transfer carries its
// data on the byte lanes of its address, as AXI requires, so a read returns
// the whole line holding the address and a write changes only the strobed
// bytes of that line.
//
// Scenarios:
//   1. WAIT EQ on a word in the middle of a line (offset 8) matches at once.
//   2. WAIT NE at offset 8 spins until that word changes, not before.
//   3. WAIT GE at offset 48 spins until the word reaches the target.
//   4. WAIT EQ on a line-aligned word.
//   5. SIGNAL at offset 24 writes those 8 bytes and leaves the rest of the
//      line intact.
// ============================================================================

#include "vl_simulator.h"
#include "util.h"
#include "VVX_cp_event_top.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <unordered_map>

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

static constexpr uint8_t CMD_EVENT_SIGNAL = 0x08;
static constexpr uint8_t CMD_EVENT_WAIT   = 0x09;
static constexpr uint64_t WAIT_OP_EQ = 0, WAIT_OP_GE = 1, WAIT_OP_NE = 3;

// cmd_t packer: header in word 8, arg0/1/2 in words [6..7], [4..5], [2..3].
static void pack_cmd(uint32_t w[9], uint8_t opcode,
                     uint64_t arg0, uint64_t arg1, uint64_t arg2) {
    for (int i = 0; i < 9; ++i) w[i] = 0;
    w[2] = uint32_t(arg2); w[3] = uint32_t(arg2 >> 32);
    w[4] = uint32_t(arg1); w[5] = uint32_t(arg1 >> 32);
    w[6] = uint32_t(arg0); w[7] = uint32_t(arg0 >> 32);
    w[8] = opcode;
}

struct AxiMem {
    std::unordered_map<uint64_t, std::array<uint8_t, 64>> lines;

    std::array<uint8_t, 64>& line(uint64_t a) {
        auto it = lines.find(a >> 6);
        if (it == lines.end()) it = lines.emplace(a >> 6, std::array<uint8_t, 64>{}).first;
        return it->second;
    }
    void write64(uint64_t a, uint64_t v) {
        for (int b = 0; b < 8; ++b) line(a)[(a + b) & 63] = uint8_t(v >> (8 * b));
    }
    uint64_t read64(uint64_t a) {
        uint64_t v = 0;
        for (int b = 0; b < 8; ++b) v |= uint64_t(line(a)[(a + b) & 63]) << (8 * b);
        return v;
    }

    bool     r_busy = false; uint64_t r_addr = 0; uint32_t r_id = 0;
    bool     aw_taken = false; uint64_t aw_addr = 0; uint32_t aw_id = 0;
    bool     b_busy = false; uint32_t b_id = 0;
    int      reads = 0;

    template <typename T> void comb(T* top) {
        top->m_arready = !r_busy;
        top->m_rvalid  = r_busy;
        top->m_rid     = r_id;
        top->m_rlast   = 1;
        top->m_rresp   = 0;
        auto* rd = vortex::VDataCast<uint32_t*, sizeof(top->m_rdata)>::get(top->m_rdata);
        auto& l = line(r_addr);
        for (int w = 0; w < 16; ++w) {
            uint32_t v = 0;
            for (int b = 0; b < 4; ++b) v |= uint32_t(l[w * 4 + b]) << (8 * b);
            rd[w] = v;
        }
        top->m_awready = !aw_taken;
        top->m_wready  = aw_taken && !b_busy;
        top->m_bvalid  = b_busy;
        top->m_bid     = b_id;
        top->m_bresp   = 0;
    }

    template <typename T> void edge(T* top) {
        if (r_busy && top->m_rready) r_busy = false;
        if (!r_busy && top->m_arvalid) {
            EXPECT(top->m_arsize == 3 && top->m_arlen == 0, "WAIT read is one 8-byte beat");
            r_busy = true; r_addr = top->m_araddr; r_id = top->m_arid; ++reads;
        }
        if (b_busy && top->m_bready) b_busy = false;
        if (aw_taken && !b_busy && top->m_wvalid) {
            auto* wd = vortex::VDataCast<uint32_t*, sizeof(top->m_wdata)>::get(top->m_wdata);
            auto* ws = vortex::VDataCast<uint32_t*, sizeof(top->m_wstrb)>::get(top->m_wstrb);
            auto& l = line(aw_addr);
            for (int i = 0; i < 64; ++i) {
                if ((ws[i / 32] >> (i % 32)) & 1) l[i] = uint8_t(wd[i / 4] >> (8 * (i % 4)));
            }
            aw_taken = false; b_busy = true; b_id = aw_id;
        }
        if (!aw_taken && top->m_awvalid) {
            EXPECT(top->m_awsize == 3 && top->m_awlen == 0, "SIGNAL write is one 8-byte beat");
            aw_taken = true; aw_addr = top->m_awaddr; aw_id = top->m_awid;
        }
    }
};

static vl_simulator<VVX_cp_event_top>* g_sim;
static AxiMem g_mem;

static void tick() {
    auto& sim = *g_sim;
    g_mem.comb(sim.operator->());
    sim->eval();
    g_mem.edge(sim.operator->());
    timestamp = sim.step(timestamp, 2);
}

static void issue(uint8_t opcode, uint64_t addr, uint64_t value, uint64_t op) {
    auto& sim = *g_sim;
    pack_cmd(vortex::VDataCast<uint32_t*, sizeof(sim->cmd_packed)>::get(sim->cmd_packed),
             opcode, addr, value, op);
    sim->grant = 1;
    tick();
    sim->grant = 0;
}

// Ticks until done or the limit; returns the cycles taken, or -1.
static int wait_done(int limit, uint64_t change_at = 0, uint64_t change_addr = 0,
                     uint64_t change_value = 0) {
    auto& sim = *g_sim;
    for (int c = 0; c < limit; ++c) {
        if (change_at && uint64_t(c) == change_at) g_mem.write64(change_addr, change_value);
        sim->eval();
        if (sim->done) { tick(); return c; }
        tick();
    }
    return -1;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    vl_simulator<VVX_cp_event_top> sim;
    g_sim = &sim;
    sim->grant = 0;
    timestamp = sim.reset(0);

    // A vblank record {count, base} and neighbours in one line.
    const uint64_t L = 0x1000;
    for (int i = 0; i < 8; ++i) g_mem.write64(L + 8 * i, 0x1111111111111111ull * (i + 1));
    g_mem.write64(L + 0, 7);            // frame count
    g_mem.write64(L + 8, 0xABC0);       // active base

    // 1. EQ at offset 8.
    issue(CMD_EVENT_WAIT, L + 8, 0xABC0, WAIT_OP_EQ);
    EXPECT(wait_done(200) >= 0, "EQ wait at offset 8 never matched");

    // 2. NE at offset 8: spins until the word changes at cycle 100.
    int reads0 = g_mem.reads;
    issue(CMD_EVENT_WAIT, L + 8, 0xABC0, WAIT_OP_NE);
    int c = wait_done(1000, 100, L + 8, 0xDEF0);
    EXPECT(c >= 100, "NE wait at offset 8 finished before the word changed");
    EXPECT(g_mem.reads - reads0 > 2, "NE wait did not poll");

    // 3. GE at offset 48: spins until the word reaches the target.
    g_mem.write64(L + 48, 5);
    issue(CMD_EVENT_WAIT, L + 48, 9, WAIT_OP_GE);
    c = wait_done(1000, 150, L + 48, 9);
    EXPECT(c >= 150, "GE wait at offset 48 finished early or never");

    // 4. EQ on a line-aligned word.
    issue(CMD_EVENT_WAIT, L + 64, 0, WAIT_OP_EQ);
    EXPECT(wait_done(200) >= 0, "EQ wait on an aligned word never matched");

    // 5. SIGNAL at offset 24 writes only those 8 bytes.
    std::array<uint64_t, 8> before;
    for (int i = 0; i < 8; ++i) before[i] = g_mem.read64(L + 8 * i);
    issue(CMD_EVENT_SIGNAL, L + 24, 0x0123456789ABCDEFull, 0);
    EXPECT(wait_done(200) >= 0, "SIGNAL never completed");
    for (int i = 0; i < 8; ++i) {
        uint64_t want = (i == 3) ? 0x0123456789ABCDEFull : before[i];
        if (g_mem.read64(L + 8 * i) != want) {
            std::fprintf(stderr, "FAIL: SIGNAL at offset 24: word %d = 0x%016llx, want 0x%016llx\n",
                         i, (unsigned long long)g_mem.read64(L + 8 * i), (unsigned long long)want);
            return 1;
        }
    }

    std::printf("PASSED!\n");
    return 0;
}
