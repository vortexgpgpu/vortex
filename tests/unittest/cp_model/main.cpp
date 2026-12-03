// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// Unit test for the C++ command processor's launch descriptors: a QMD and an
// ILD replay their pairs and start the kernel; a descriptor off its 64-byte
// line is refused (no DCR write, no start) with Q_ERROR bit 0 set; a skipped
// indirect launch retires the commands of its range unexecuted. A backend
// whose busy holds from its start (SimX, rtlsim) may finish a kernel before
// the CP's next tick: the launch, ring or draw step, still retires. So may a
// device the CP sees only through busy polls that each let it run on (FireSim,
// foldsim, gem5): a kernel shorter than the gap between two polls retires,
// and a longer one only once busy has fallen.

#include "cmd_processor.h"
#include <cp_launch_abi.h>
#include <VX_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#define EXPECT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr uint64_t RING = 0x10000;
constexpr uint64_t CMPL = 0x20000;
constexpr uint64_t DESC = 0x30000;
constexpr uint64_t PRED = 0x40000;

std::vector<uint8_t> g_mem(1u << 20, 0);
std::vector<std::pair<uint32_t, uint32_t>> g_writes;
int g_starts = 0;
int g_busy = 0;
// The kernel each start runs is over before the CP ticks again: SimX's
// processor_.run() on its async thread, done while the host thread that ticks
// the CP was off the CPU. Busy is true from the start until then.
bool g_instant = false;

// A device on its own clock, seen only through busy polls: each poll first
// lets it run `g_step` cycles -- FireSim's lockstep target stepped a batch
// before its busy is sampled, foldsim's running on while the host polls over
// PCIe or is off the CPU -- and a kernel runs `g_len` cycles from its start.
// Busy is high from the start (the target takes it on its first cycle; the
// foldsim shell counts a start not yet answered as busy) until the kernel
// ends, so a kernel shorter than a poll's step is never seen busy, and an
// empty one (g_len 0) never is.
bool g_polled = false;
uint64_t g_now = 0, g_end = 0, g_step = 16, g_len = 0;
// The backend's Hooks::busy_from_start declaration.
bool g_from_start = false;

void wr32(uint64_t a, uint32_t v) { std::memcpy(&g_mem[a], &v, 4); }
void wr64(uint64_t a, uint64_t v) { std::memcpy(&g_mem[a], &v, 8); }

vortex::CommandProcessor::Hooks hooks() {
    vortex::CommandProcessor::Hooks h;
    h.dram_read  = [](uint64_t a, void* d, std::size_t n) { std::memcpy(d, &g_mem[a], n); };
    h.dram_write = [](uint64_t a, const void* s, std::size_t n) { std::memcpy(&g_mem[a], s, n); };
    h.vortex_dcr_write = [](uint32_t a, uint32_t v) { g_writes.push_back({a, v}); };
    h.vortex_dcr_read  = [](uint32_t, uint32_t) -> uint32_t { return 0; };
    h.vortex_start = [] {
        ++g_starts;
        g_busy = g_instant ? 0 : 3;
        g_end = g_now + g_len;
    };
    h.vortex_busy  = [] {
        if (g_polled) {
            g_now += g_step;
            return g_now < g_end;
        }
        return g_busy > 0 && g_busy-- > 0;
    };
    h.busy_from_start = g_instant || g_from_start;
    return h;
}

// One command per ring line, as the runtime submits them.
void put_cmd(int slot, uint8_t op, uint64_t a0) {
    uint8_t* cl = &g_mem[RING + 64 * slot];
    std::memset(cl, 0, 64);
    cl[0] = op;
    std::memcpy(cl + 4, &a0, 8);
}

void put_qmd(uint64_t at, uint32_t n) {
    wr32(at, n);
    wr32(at + 4, 0);
    for (uint32_t i = 0; i < n; ++i) {
        wr32(at + 8 + 8 * i, 0x010 + i);
        wr32(at + 12 + 8 * i, 0x100 + i);
    }
}

void put_ild(uint64_t at, uint32_t ctl, uint16_t skip, uint32_t n) {
    std::memset(&g_mem[at], 0, 64);
    wr32(at + vortex::CP_ILD_OFF_CTL, ctl);
    wr32(at + vortex::CP_ILD_OFF_SKIP, skip);
    wr64(at + vortex::CP_ILD_OFF_PRED, PRED);
    wr32(at + vortex::CP_ILD_OFF_COUNT, n);
    for (uint32_t i = 0; i < n; ++i) {
        wr32(at + 64 + 8 * i, 0x010 + i);
        wr32(at + 68 + 8 * i, 0x200 + i);
    }
}

// Run `n` ring commands from the start of the ring on a fresh CP.
uint32_t run(int n) {
    g_writes.clear();
    g_starts = 0;
    vortex::CommandProcessor cp(hooks());
    cp.mmio_write(0x100, uint32_t(RING));
    cp.mmio_write(0x104, 0);
    cp.mmio_write(0x110, uint32_t(CMPL));
    cp.mmio_write(0x114, 0);
    cp.mmio_write(0x118, 16);
    cp.mmio_write(0x11C, 1);
    cp.mmio_write(0x000, 1);
    cp.mmio_write(0x120, uint32_t(64 * n));
    cp.mmio_write(0x124, 0);
    for (int i = 0; i < 10000 && cp.busy(); ++i) {
        cp.tick();
    }
    EXPECT(!cp.busy(), "the CP did not drain");
    EXPECT(cp.mmio_read(0x128) == uint32_t(n), "retired %u commands, expected %d",
           cp.mmio_read(0x128), n);
    return cp.mmio_read(0x12C);
}

} // namespace

int main() {
    constexpr uint8_t OP_DCR_WRITE = 0x04, OP_LAUNCH_QMD = 0x0B, OP_DRAW = 0x0C,
                      OP_LAUNCH_IND = 0x0D;

    put_qmd(DESC, 5);
    put_cmd(0, OP_LAUNCH_QMD, DESC);
    EXPECT(run(1) == 0, "aligned QMD set Q_ERROR");
    EXPECT(g_writes.size() == 5 && g_starts == 1, "aligned QMD: %zu writes, %d starts",
           g_writes.size(), g_starts);

    for (uint64_t off : {4ull, 8ull, 60ull}) {
        put_cmd(0, OP_LAUNCH_QMD, DESC + off);
        EXPECT(run(1) == vortex::CP_Q_ERROR_DESC_ALIGN, "QMD at +%llu not refused",
               (unsigned long long)off);
        EXPECT(g_writes.empty() && g_starts == 0, "refused QMD ran");

        put_ild(DESC + 0x100, 0, 0, 3);
        put_cmd(0, OP_LAUNCH_IND, DESC + 0x100 + off);
        EXPECT(run(1) == vortex::CP_Q_ERROR_DESC_ALIGN, "ILD at +%llu not refused",
               (unsigned long long)off);
        EXPECT(g_writes.empty() && g_starts == 0, "refused ILD ran");
    }

    // Predicated off (0 > 0 fails), skip the next two commands; the third runs.
    wr32(PRED, 0);
    put_ild(DESC + 0x200, vortex::CP_ILD_HAS_PRED, 2, 3);
    put_cmd(0, OP_LAUNCH_IND, DESC + 0x200);
    put_cmd(1, OP_DCR_WRITE, 0);
    put_cmd(2, OP_LAUNCH_QMD, DESC);
    put_cmd(3, OP_LAUNCH_QMD, DESC);
    EXPECT(run(4) == 0, "skip set Q_ERROR");
    EXPECT(g_writes.size() == 5 && g_starts == 1, "skip range: %zu writes, %d starts",
           g_writes.size(), g_starts);

    // Predicate true: the ILD replays its pairs and starts.
    wr32(PRED, 1);
    put_cmd(0, OP_LAUNCH_IND, DESC + 0x200);
    EXPECT(run(1) == 0, "aligned ILD set Q_ERROR");
    EXPECT(g_writes.size() == 3 && g_writes[0].second == 0x200 && g_starts == 1,
           "aligned ILD: %zu writes, %d starts", g_writes.size(), g_starts);

    // A kernel over before the CP's next tick: a ring launch, then a draw
    // whose two launch steps end so, around an inline DCR write. Each start
    // happens once and the commands retire.
    g_instant = true;
    put_cmd(0, OP_LAUNCH_QMD, DESC);
    put_cmd(1, OP_LAUNCH_IND, DESC + 0x200);
    EXPECT(run(2) == 0, "instant launches set Q_ERROR");
    EXPECT(g_starts == 2, "instant launches: %d starts", g_starts);

    constexpr uint64_t DRAW = 0x50000;
    constexpr uint32_t STEP = 28;   // DRAW_STEP_BYTES
    auto put_step = [&](uint32_t i, uint8_t op, uint64_t a0, uint64_t a1) {
        uint8_t* s = &g_mem[DRAW + 4 + STEP * i];
        std::memset(s, 0, STEP);
        s[0] = op;
        std::memcpy(s + 4, &a0, 8);
        std::memcpy(s + 12, &a1, 8);
    };
    wr32(DRAW, 3);
    put_step(0, OP_LAUNCH_QMD, DESC, 0);
    put_step(1, OP_DCR_WRITE, 0x7, 0x77);
    put_step(2, OP_LAUNCH_IND, DESC + 0x200, 0);
    put_cmd(0, OP_DRAW, DRAW);
    EXPECT(run(1) == 0, "instant draw set Q_ERROR");
    EXPECT(g_starts == 2 && g_writes.size() == 5 + 1 + 3,
           "instant draw: %d starts, %zu writes", g_starts, g_writes.size());
    g_instant = false;

    // A polled device: kernels that start and end between two polls (empty,
    // and shorter than the step), one that ends exactly at the first poll,
    // and one that spans many. Each launch starts once, and none retires
    // before its kernel has ended.
    g_polled = true;
    g_from_start = true;
    for (uint64_t len : {0ull, 5ull, 15ull, 16ull, 1000ull}) {
        g_len = len;
        g_now = 0;
        put_cmd(0, OP_LAUNCH_QMD, DESC);
        put_cmd(1, OP_LAUNCH_IND, DESC + 0x200);
        EXPECT(run(2) == 0, "polled launches (%llu cycles) set Q_ERROR",
               (unsigned long long)len);
        EXPECT(g_starts == 2, "polled launches (%llu cycles): %d starts",
               (unsigned long long)len, g_starts);
        EXPECT(g_now >= g_end, "polled launch (%llu cycles) retired at %llu, "
               "before its kernel ended at %llu", (unsigned long long)len,
               (unsigned long long)g_now, (unsigned long long)g_end);

        put_cmd(0, OP_DRAW, DRAW);
        EXPECT(run(1) == 0, "polled draw (%llu cycles) set Q_ERROR",
               (unsigned long long)len);
        EXPECT(g_starts == 2 && g_writes.size() == 5 + 1 + 3,
               "polled draw (%llu cycles): %d starts, %zu writes",
               (unsigned long long)len, g_starts, g_writes.size());
        EXPECT(g_now >= g_end, "polled draw step (%llu cycles) retired early",
               (unsigned long long)len);
    }
    g_polled = false;
    g_from_start = false;

    std::printf("PASSED\n");
    return 0;
}
