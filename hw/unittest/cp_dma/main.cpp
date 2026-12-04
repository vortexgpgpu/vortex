// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// ============================================================================
// Verilator unit test for VX_cp_dma.
//
// Both AXI masters (h_* host memory, d_* device memory) are attached to
// burst AXI slave models (axi_mem_model.h) with their own memories.
//
// Scenarios:
//   1-2. COPY of one line, back to back.
//   3-6. With a page-table root in satp: both operands walk the table, a
//      superpage leaf, F_MEM_PHYSICAL, an unmapped VA passing through.
//   7-13. Byte-granular copies: an unaligned source (a texture row at
//      base + pitch), an unaligned destination, both, one byte, and copies
//      over several 4 KB pages; the bytes around the destination stay
//      untouched.
//   Full chunks behind a prime line: a source starting late in the last
//      line of its page and a destination on a page, so the first chunk
//      reads 65 lines; copy, upload and download, one page and several.
//   14+. Uploads and downloads at every alignment class; a download whose
//      writes become visible after their response (the flush retries); and
//      random commands, from and to the first and last lines of a page and
//      anywhere, short and over several pages, under per-cycle stalls,
//      per-handshake delay patterns and a one-request bridge port.
//   VM builds: unaligned transfers over several pages, through 4 KB pages
//      and a superpage, in every direction.
//
// `--perf` runs the cycle sweep of perf_cases.h instead: bytes checked, and
// every row's cycles equal to the engine model's (CpDmaModel) and, on
// aligned rows, not above the line-granular engine's (LineDma). `--aligned` keeps to
// line-aligned rows, `--max-size N` to rows up to N bytes, `--no-check`
// only prints.
// ============================================================================

#include "vl_simulator.h"
#include "VVX_cp_dma_top.h"
#include "axi_mem_model.h"
#include "perf_cases.h"
#include "dma_models.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <VX_config.h>
#include <VX_types.h>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif
#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

using namespace cpdma;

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

#define PORT_TO_RTL(P, top, x) do { \
    top->x##_awready = P.awready; \
    top->x##_wready  = P.wready; \
    top->x##_bvalid  = P.bvalid; \
    top->x##_bid     = P.bid; \
    top->x##_bresp   = 0; \
    top->x##_arready = P.arready; \
    top->x##_rvalid  = P.rvalid; \
    top->x##_rid     = P.rid; \
    top->x##_rlast   = P.rlast; \
    top->x##_rresp   = 0; \
    for (int w_ = 0; w_ < 16; ++w_) { \
        uint32_t v_; \
        std::memcpy(&v_, P.rdata.data() + 4 * w_, 4); \
        top->x##_rdata[w_] = v_; \
    } \
} while (0)

#define PORT_FROM_RTL(P, top, x) do { \
    P.awvalid = top->x##_awvalid; \
    P.awaddr  = top->x##_awaddr; \
    P.awid    = top->x##_awid; \
    P.awlen   = top->x##_awlen; \
    P.wvalid  = top->x##_wvalid; \
    P.wstrb   = top->x##_wstrb; \
    P.wlast   = top->x##_wlast; \
    P.bready  = top->x##_bready; \
    P.arvalid = top->x##_arvalid; \
    P.araddr  = top->x##_araddr; \
    P.arid    = top->x##_arid; \
    P.arlen   = top->x##_arlen; \
    P.rready  = top->x##_rready; \
    for (int w_ = 0; w_ < 16; ++w_) { \
        uint32_t v_ = top->x##_wdata[w_]; \
        std::memcpy(P.wdata.data() + 4 * w_, &v_, 4); \
    } \
} while (0)

// cmd_t packer: opcode in MSB word (index 8), arg0/1/2 in words [6..7],
// [4..5], [2..3] respectively.
static void pack_cmd(uint32_t out_words[9],
                     uint8_t opcode, uint8_t flags,
                     uint64_t arg0, uint64_t arg1, uint64_t arg2) {
    for (int i = 0; i < 9; ++i) {
        out_words[i] = 0;
    }
    out_words[2] = (uint32_t)(arg2 & 0xffffffffu);
    out_words[3] = (uint32_t)(arg2 >> 32);
    out_words[4] = (uint32_t)(arg1 & 0xffffffffu);
    out_words[5] = (uint32_t)(arg1 >> 32);
    out_words[6] = (uint32_t)(arg0 & 0xffffffffu);
    out_words[7] = (uint32_t)(arg0 >> 32);
    out_words[8] = (uint32_t)opcode | ((uint32_t)flags << 8);
}

struct Bench {
    vl_simulator<VVX_cp_dma_top> sim;
    uint64_t    tick = 0;
    uint64_t    now  = 0;
    SparseMem   host_mem;
    SparseMem   dev_mem;
    AxiMemSlave host{host_mem, {}};
    AxiMemSlave dev{dev_mem, {}};
    AxiPort     hp, dp;

    void cycle() {
        auto* top = sim.operator->();
        host.drive(hp, now);
        dev.drive(dp, now);
        PORT_TO_RTL(hp, top, h);
        PORT_TO_RTL(dp, top, d);
        top->eval();
        PORT_FROM_RTL(hp, top, h);
        PORT_FROM_RTL(dp, top, d);
        host.update(hp, now);
        dev.update(dp, now);
        tick = sim.step(tick, 2);
        ++now;
    }

    // Cycles from the grant to the done pulse, both counted; 0 on timeout.
    uint64_t run(uint8_t op, uint64_t dst, uint64_t src, uint64_t size, uint8_t flags = 0) {
        sim->grant = 0;
        for (int i = 0; i < 2; ++i) {
            this->cycle();
        }
        uint32_t c[9];
        pack_cmd(c, op, flags, dst, src, size);
        for (int i = 0; i < 9; ++i) {
            sim->cmd_packed[i] = c[i];
        }
        sim->grant = 1;
        uint64_t start = now;
        const uint64_t budget = 2000 + 200 * (size / 64 + 1);
        for (uint64_t g = 0; g < budget; ++g) {
            this->cycle();
            sim->grant = 0;
            if (sim->done) {
                return now - start;
            }
        }
        return 0;
    }
};

static SparseMem& src_mem(Bench& b, uint8_t op) { return (op == OP_WRITE) ? b.host_mem : b.dev_mem; }
static SparseMem& dst_mem(Bench& b, uint8_t op) { return (op == OP_READ) ? b.host_mem : b.dev_mem; }

// A byte-granular transfer of `size` bytes with the command's addresses
// `src`/`dst`, memory filled and checked at `src_pa`/`dst_pa` (the same
// unless translated): the destination holds the source's bytes and the 64
// bytes on each side of it keep their guard value.
static int run_bytes(Bench& b, uint8_t op, uint64_t src, uint64_t dst, uint64_t size,
                     uint8_t seed, uint64_t* cycles = nullptr,
                     uint64_t src_pa = 0, uint64_t dst_pa = 0) {
    SparseMem& sm = src_mem(b, op);
    SparseMem& dm = dst_mem(b, op);
    const uint64_t sva = src, dva = dst;
    src = src_pa ? src_pa : src;
    dst = dst_pa ? dst_pa : dst;
    for (uint64_t i = 0; i < size + 128; ++i) {
        sm.byte(src - 64 + i) = uint8_t(seed + 13 * i + (i >> 8));
    }
    for (uint64_t i = 0; i < size + 128; ++i) {
        dm.byte(dst - 64 + i) = 0xEE;
    }
    uint64_t n = b.run(op, dva, sva, size);
    if (cycles) {
        *cycles = n;
    }
    int bad = (n == 0) ? 1 : 0;
    for (uint64_t i = 0; i < size; ++i) {
        if (dm.peek(dst + i) != sm.peek(src + i)) {
            ++bad;
        }
    }
    for (uint64_t i = 0; i < 64; ++i) {
        if (dm.peek(dst - 64 + i) != 0xEE) {
            ++bad;
        }
        if (dm.peek(dst + size + i) != 0xEE) {
            ++bad;
        }
    }
    if (bad) {
        std::fprintf(stderr, "%s src=0x%llx dst=0x%llx size=%llu: %d bad bytes%s\n",
                     op_name(op), (unsigned long long)sva, (unsigned long long)dva,
                     (unsigned long long)size, bad, n ? "" : " (timeout)");
    }
    return bad;
}

// Page-table builder in device memory: Sv32 at XLEN=32, Sv39 at 64.
struct PageTable {
    static constexpr int LEVEL_BITS = __builtin_ctz(VX_VM_PT_SIZE / VX_VM_PTE_SIZE);
    SparseMem& mem;
    uint64_t   root;
    uint64_t   next_table;

    PageTable(SparseMem& m, uint64_t root_pa) : mem(m), root(root_pa), next_table(root_pa + VX_VM_PT_SIZE) {}

    uint64_t satp() const {
#if VX_VM_PT_LEVEL == 2
        return (1ull << 31) | (root >> VX_VM_PAGE_LOG2_SIZE);
#else
        return (8ull << 60) | (root >> VX_VM_PAGE_LOG2_SIZE);
#endif
    }
    uint64_t pte_addr(uint64_t table, uint64_t va, int level) const {
        uint64_t idx = (va >> (VX_VM_PAGE_LOG2_SIZE + level * LEVEL_BITS)) & ((1ull << LEVEL_BITS) - 1);
        return table + idx * VX_VM_PTE_SIZE;
    }
    uint64_t read_pte(uint64_t a) const {
        uint64_t v = 0;
        for (int i = 0; i < VX_VM_PTE_SIZE; ++i) {
            v |= uint64_t(mem.peek(a + i)) << (8 * i);
        }
        return v;
    }
    void write_pte(uint64_t a, uint64_t v) {
        for (int i = 0; i < VX_VM_PTE_SIZE; ++i) {
            mem.byte(a + i) = uint8_t(v >> (8 * i));
        }
    }
    // Map one page (leaf_level 0) or one superpage (leaf_level > 0).
    void map(uint64_t va, uint64_t pa, int leaf_level) {
        uint64_t table = root;
        for (int level = VX_VM_PT_LEVEL - 1; level > leaf_level; --level) {
            uint64_t a = pte_addr(table, va, level);
            uint64_t pte = read_pte(a);
            if ((pte & 1) == 0) {
                pte = ((next_table >> VX_VM_PAGE_LOG2_SIZE) << 10) | 0x1;   // V, pointer
                write_pte(a, pte);
                next_table += VX_VM_PT_SIZE;
            }
            table = (pte >> 10) << VX_VM_PAGE_LOG2_SIZE;
        }
        write_pte(pte_addr(table, va, leaf_level), ((pa >> VX_VM_PAGE_LOG2_SIZE) << 10) | 0xC7);  // D A W R V
    }
};

static void fill_line(SparseMem& m, uint64_t a, uint8_t base, int step) {
    for (int i = 0; i < 64; ++i) {
        m.byte(a + i) = uint8_t(base + step * i);
    }
}

static bool same_line(const SparseMem& m, uint64_t a, uint64_t b) {
    for (int i = 0; i < 64; ++i) {
        if (m.peek(a + i) != m.peek(b + i)) {
            return false;
        }
    }
    return true;
}

// Cycles of a C++ engine model on the row's memory, filled as run_bytes
// fills it, on fresh memory with the row's profile; 0 when the model's
// self-checks of the hardware's ranges fail.
static uint64_t model_cycles(DmaModel& eng, const Profile& prof, uint8_t op,
                             uint64_t src, uint64_t dst, uint64_t size) {
    SparseMem hmem, dmem;
    AxiMemSlave host(hmem, prof.host), dev(dmem, prof.dev);
    AxiPort hp, dp;
    SparseMem& sm = (op == OP_WRITE) ? hmem : dmem;
    SparseMem& tm = (op == OP_READ) ? hmem : dmem;
    for (uint64_t i = 0; i < size + 128; ++i) {
        sm.byte(src - 64 + i) = uint8_t(0x5A + 13 * i + (i >> 8));
    }
    for (uint64_t i = 0; i < size + 128; ++i) {
        tm.byte(dst - 64 + i) = 0xEE;
    }
    uint64_t now = 0;
    auto cycle = [&]() {
        host.drive(hp, now);
        dev.drive(dp, now);
        eng.drive(hp, dp);
        host.update(hp, now);
        dev.update(dp, now);
        eng.update(hp, dp);
        ++now;
    };
    cycle();
    cycle();
    eng.grant({op, dst, src, size});
    uint64_t start = now;
    const uint64_t budget = 2000 + 200 * (size / 64 + 1);
    for (uint64_t g = 0; g < budget; ++g) {
        cycle();
        if (eng.done()) {
            return eng.hazards() ? 0 : now - start;
        }
    }
    return 0;
}

// The sweep of perf_cases.h. With `check`, every row's cycles must equal
// the engine model's, and on line-aligned rows not exceed the line-granular
// engine's.
static int run_perf(Bench& b, bool aligned_only, bool check, uint64_t max_size) {
    std::printf("profile,op,size,src_off,dst_off,cycles,bytes_per_cycle%s\n",
                check ? ",model,line" : "");
    int bad = 0;
    for (auto& prof : perf_profiles()) {
        for (auto& pc : perf_cases(aligned_only)) {
            if (pc.size > max_size) {
                continue;
            }
            // Each row starts the memory's delay patterns afresh, so rows compare
            // across sweeps that list different rows.
            b.host.set_config(prof.host);
            b.dev.set_config(prof.dev);
            uint64_t cycles = 0;
            const uint64_t src = PERF_SRC + pc.src_off, dst = PERF_DST + pc.dst_off;
            bad += run_bytes(b, pc.op, src, dst, pc.size, 0x5A, &cycles);
            std::printf("%s,%s,%llu,%u,%u,%llu,%.2f", prof.name, op_name(pc.op),
                        (unsigned long long)pc.size, pc.src_off, pc.dst_off,
                        (unsigned long long)cycles, cycles ? double(pc.size) / double(cycles) : 0.0);
            if (check) {
                CpDmaModel model;
                LineDma line;
                uint64_t m = model_cycles(model, prof, pc.op, src, dst, pc.size);
                bool aligned = (pc.src_off == 0 && pc.dst_off == 0 && (pc.size % 64) == 0);
                uint64_t l = aligned ? model_cycles(line, prof, pc.op, src, dst, pc.size) : 0;
                std::printf(",%llu,%llu", (unsigned long long)m, (unsigned long long)l);
                if (cycles != m) {
                    std::fprintf(stderr, "%s %s size=%llu off=%u/%u: %llu cycles, the model %llu\n",
                                 prof.name, op_name(pc.op), (unsigned long long)pc.size, pc.src_off,
                                 pc.dst_off, (unsigned long long)cycles, (unsigned long long)m);
                    ++bad;
                }
                if (aligned && cycles > l) {
                    std::fprintf(stderr, "%s %s size=%llu: %llu cycles, the line engine %llu\n",
                                 prof.name, op_name(pc.op), (unsigned long long)pc.size,
                                 (unsigned long long)cycles, (unsigned long long)l);
                    ++bad;
                }
            }
            std::printf("\n");
            b.host_mem.lines.clear();
            b.dev_mem.lines.clear();
        }
    }
    return bad;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    bool perf = false;
    bool aligned_only = false;
    bool check = true;
    uint64_t max_size = ~0ull;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--perf") {
            perf = true;
        } else if (a == "--aligned") {
            aligned_only = true;
        } else if (a == "--no-check") {
            check = false;
        } else if (a == "--max-size" && i + 1 < argc) {
            max_size = std::strtoull(argv[++i], nullptr, 0);
        }
    }

    Bench b;
    b.sim->grant = 0;
    b.sim->satp  = 0;
    for (int i = 0; i < 9; ++i) {
        b.sim->cmd_packed[i] = 0;
    }
    b.tick = b.sim.reset(b.tick);

    if (perf) {
        int bad = run_perf(b, aligned_only, check, max_size);
        EXPECT(bad == 0, "perf sweep: wrong bytes, or cycles off the model or above the line engine");
        EXPECT(b.host.stats().errors == 0 && b.dev.stats().errors == 0, "perf sweep: AXI protocol error");
        return 0;
    }

    int scenarios = 0;

    // ----- Tests 1-2: one line, back to back -----
    fill_line(b.dev_mem, 0x1000, 0xA0, 1);
    EXPECT(b.run(OP_COPY, 0x1100, 0x1000, 64) != 0, "T1: no done");
    EXPECT(same_line(b.dev_mem, 0x1000, 0x1100), "T1: dst doesn't match src after copy");
    fill_line(b.dev_mem, 0x1200, 0x5A, 2);
    EXPECT(b.run(OP_COPY, 0x1300, 0x1200, 64) != 0, "T2: no done");
    EXPECT(same_line(b.dev_mem, 0x1200, 0x1300), "T2: second copy mismatch");
    scenarios += 2;

    // ----- Tests 7-13: byte-granular copies -----
    {
        int bad = 0;
        // A 2x2 RGBA8 texture's second row: 8 bytes from base + pitch.
        bad += run_bytes(b, OP_COPY, 0x35008, 0x36040, 8, 0x11);
        bad += run_bytes(b, OP_COPY, 0x37000, 0x38013, 100, 0x22);
        bad += run_bytes(b, OP_COPY, 0x39031, 0x3A00C, 300, 0x33);
        bad += run_bytes(b, OP_COPY, 0x3B005, 0x3C03E, 300, 0x44);
        bad += run_bytes(b, OP_COPY, 0x3D021, 0x3E021, 1, 0x55);
        // Over several 4 KB boundaries on each side, at different page offsets.
        bad += run_bytes(b, OP_COPY, 0x40F3A, 0x50AC1, 9000, 0x66);
        bad += run_bytes(b, OP_COPY, 0x60010, 0x70FF0, 4200, 0x77);
        EXPECT(bad == 0, "T7-13: byte-granular copy mismatch");
        scenarios += 7;
    }

    // ----- Full chunks behind a prime line -----
    {
        int bad = 0;
        bad += run_bytes(b, OP_COPY,  0x30FC8, 0x40000, 4095, 0x12);
        bad += run_bytes(b, OP_COPY,  0x50FC8, 0x60000, 4096, 0x23);
        bad += run_bytes(b, OP_WRITE, 0x70FC8, 0xA0000, 4096, 0x34);
        bad += run_bytes(b, OP_READ,  0x80FC8, 0xC0000, 4096, 0x45);
        bad += run_bytes(b, OP_COPY,  0xD0FF1, 0xE0000, 13000, 0x56);
        bad += run_bytes(b, OP_READ,  0xF0FC1, 0x100000, 9000, 0x67);
        EXPECT(bad == 0, "prime line + full chunk mismatch or timeout");
        scenarios += 6;
    }

    // ----- Tests 14+: uploads and downloads, flush retry, random -----
    {
        int bad = 0;
        const uint32_t offs[][2] = {{0, 0}, {8, 0}, {0, 0x2C}, {0x3A, 0x11}, {0x11, 0x3A}};
        for (uint8_t op : {OP_WRITE, OP_READ}) {
            for (auto& o : offs) {
                bad += run_bytes(b, op, 0x80000 + o[0], 0x90000 + o[1], 5000, uint8_t(0x30 + o[0]));
                ++scenarios;
            }
        }
        // Host writes visible well after their response: each page's
        // read-back sees stale bytes until the write lands.
        AxiMemSlave::Config late;
        late.lat_b   = 4;
        late.lat_vis = 40;
        b.host.set_config(late);
        bad += run_bytes(b, OP_READ, 0xA0010, 0xB0FC0, 9000, 0x91);
        ++scenarios;

        AxiMemSlave::Config busy;
        busy.lat_r = 7;
        busy.lat_b = 5;
        busy.stall_pct = 30;
        busy.max_rd = 3;
        busy.max_wr = 2;
        b.dev.set_config(busy);
        busy.seed = 7;
        busy.lat_vis = 9;
        b.host.set_config(busy);
        uint64_t rng = 12345;
        auto next = [&](uint64_t n) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return (rng >> 33) % n;
        };
        // Random commands under per-cycle stalls, then per-handshake delay
        // patterns, then a device port that holds one read and one write
        // burst and moves one read beat per memory round trip.
        AxiMemSlave::Config pat;
        pat.lat_r = 20;
        pat.lat_b = 9;
        pat.pat_pct = 40;
        pat.pat_max = 12;
        AxiMemSlave::Config bridge;
        bridge.bridge_lat = 6;
        for (int i = 0; i < 120; ++i) {
            if (i == 40) {
                b.dev.set_config(pat);
                pat.seed = 9;
                pat.lat_vis = 30;
                b.host.set_config(pat);
            } else if (i == 80) {
                b.dev.set_config(bridge);
            }
            // Offsets in a page's last line, its first line, the last byte of
            // a line, or anywhere; sizes short, about whole lines, or over
            // several pages, each drawn on its own.
            auto off = [&]() -> uint64_t {
                switch (next(4)) {
                case 0:  return 0xFC0 + next(64);
                case 1:  return next(64);
                case 2:  return 64 * next(64) + 63;
                default: return next(8192);
                }
            };
            uint8_t op = uint8_t(1 + next(3));
            uint64_t src = 0x200000 + 0x10000 * next(4) + off();
            uint64_t dst = 0x400000 + 0x10000 * next(4) + off();
            uint64_t size;
            switch (next(3)) {
            case 0:  size = 1 + next(300); break;
            case 1:  size = 64 * (1 + next(70)) + next(3) - 1; break;
            default: size = 4000 + next(9000); break;
            }
            // Every sixth: a source late in a page's last line, a destination
            // earlier in a page's first line and more than a page, so the
            // first chunk is a full page behind the prime line.
            if (i % 6 == 0) {
                uint64_t so = 1 + next(63);
                src = (src & ~uint64_t(0xFFF)) + 0xFC0 + so;
                dst = (dst & ~uint64_t(0xFFF)) + next(so);
                size = 4096 + next(9000);
            }
            bad += run_bytes(b, op, src, dst, size, uint8_t(i));
        }
        scenarios += 120;
        b.host.set_config({});
        b.dev.set_config({});
        EXPECT(bad == 0, "T14+: upload/download/random mismatch");
    }

    EXPECT(b.host.stats().errors == 0 && b.dev.stats().errors == 0,
           "AXI protocol error (wlast or a 4 KB crossing)");

#if VX_CFG_VM_ENABLED
    PageTable pt(b.dev_mem, 0x100000);
    pt.map(0x80001000, 0x20000, 0);
    pt.map(0x80005000, 0x23000, 0);
    pt.map(0xC0000000, 0x400000, 1);
    b.sim->satp = pt.satp();

    // ----- Test 3: both operands walk the table -----
    fill_line(b.dev_mem, 0x20040, 0x3C, 7);
    EXPECT(b.run(OP_COPY, 0x80005080, 0x80001040, 64) != 0, "T3: no done");
    EXPECT(same_line(b.dev_mem, 0x20040, 0x23080), "T3: VA copy did not land at the mapped PA");
    EXPECT(b.dev_mem.lines.count(0x80005080 >> 6) == 0, "T3: VA copy wrote the untranslated address");

    // ----- Test 4: superpage leaf keeps the VA's low bits -----
    fill_line(b.dev_mem, 0x412340, 0x91, 3);
    EXPECT(b.run(OP_COPY, 0x80005100, 0xC0012340, 64) != 0, "T4: no done");
    EXPECT(same_line(b.dev_mem, 0x412340, 0x23100), "T4: superpage copy mismatch");

    // ----- Test 5: F_MEM_PHYSICAL skips the walk -----
    fill_line(b.dev_mem, 0x30000, 0x17, 1);
    EXPECT(b.run(OP_COPY, 0x30400, 0x30000, 64, 0x04) != 0, "T5: no done");
    EXPECT(same_line(b.dev_mem, 0x30000, 0x30400), "T5: physical copy mismatch");

    // ----- Test 6: an unmapped VA passes through -----
    fill_line(b.dev_mem, 0x31000, 0xE1, -1);
    EXPECT(b.run(OP_COPY, 0x80005140, 0x00031000, 64) != 0, "T6: no done");
    EXPECT(same_line(b.dev_mem, 0x31000, 0x23140), "T6: unmapped source did not pass through");
    scenarios += 4;

    // ----- VM: unaligned, over several pages, 4 KB pages and a superpage,
    // every direction -----
    {
        // VA 0x80100000.. on 4 KB pages onto one contiguous PA run.
        for (uint64_t p = 0; p < 16; ++p) {
            pt.map(0x80100000 + (p << 12), 0x60000 + (p << 12), 0);
        }
        auto pa = [](uint64_t va) {
            return (va >= 0xC0000000) ? 0x400000 + (va - 0xC0000000) : 0x60000 + (va - 0x80100000);
        };
        struct VmCase { uint8_t op; uint64_t src, dst, size; };
        const VmCase vm_cases[] = {
            {OP_COPY,  0x80100013, 0x80108FC1, 9000},   // both 4 KB-mapped, unaligned
            {OP_COPY,  0xC0001FC7, 0x80100F3A, 5000},   // superpage source
            {OP_WRITE, 0x00090005, 0x80102FFF, 4200},   // upload to a VA
            {OP_READ,  0xC0003F81, 0x000A0011, 8300},   // download from a superpage VA
            {OP_COPY,  0x80100FFE, 0xC0005001, 3},      // a few bytes across a page
        };
        int bad = 0;
        for (auto& c : vm_cases) {
            uint64_t spa = (c.op == OP_WRITE) ? c.src : pa(c.src);
            uint64_t dpa = (c.op == OP_READ) ? c.dst : pa(c.dst);
            bad += run_bytes(b, c.op, c.src, c.dst, c.size, uint8_t(c.size), nullptr, spa, dpa);
            ++scenarios;
        }
        EXPECT(bad == 0, "VM: unaligned/multi-page transfer mismatch");
    }
#endif

    std::printf("PASSED — %d scenarios\n", scenarios);
    return 0;
}
