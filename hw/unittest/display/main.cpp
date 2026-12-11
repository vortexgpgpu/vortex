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

// Verilator unit test for VX_display.
//
// The engine runs on two unrelated clocks (period 10 and 13). An AXI memory
// model with configurable read latency serves its fetches; a video sink on
// vid_clk captures every frame and checks its timing. Scenarios:
//   1. Border before the first flip; a flip shows the framebuffer from the
//      next frame on; CRC, FRAME_COUNT, ACTIVE_ADDR and the vblank record
//      written to memory all agree with the host's view.
//   2. A flip written mid-frame takes effect only at the next vblank.
//   3. RGB565 at a width that leaves the last word of each line partial;
//      frames the previous mode left in the line buffer never show.
//   4. Read latency longer than the line buffer covers underflows, shows the
//      border colour and counts it; once the latency recovers, the next frames
//      are exact again.
//   5. The memory-mapped port alone programs a mode and a flip; the vblank
//      interrupt follows IRQ_STATUS & IRQ_MASK; a DCR request takes the
//      registers ahead of an MMIO one presented in the same cycle.
//   6. A disable mid-line whose CTRL write also flips the sync polarities:
//      the line being cut keeps the old mode, so no sync is active during
//      active video. The sink checks that on every pixel.
//   7. Timestamps and an immediate flip, in a frame taller than the line
//      buffer: successive VBLANK_CYCLEs are one frame period apart, a vblank
//      flip's FLIP_CYCLE is its vblank's, the registers equal the 32-byte
//      record; an immediate flip armed near the top of a frame tears it at a
//      line boundary (old lines above, new below), the next frame is wholly
//      new, and its FLIP_CYCLE falls inside the torn frame.

#include "VVX_display_top.h"
#include "verilated.h"
#include <VX_config.h>
#include <VX_types.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <vector>

#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return true; }
void sim_trace_enable(bool) {}

#define EXPECT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr uint32_t LINE = 64;
constexpr uint64_t CLK_PERIOD = 10;
constexpr uint64_t VID_PERIOD = 13;

struct Mode {
    uint32_t hdisplay, hsync_start, hsync_end, htotal;
    uint32_t vdisplay, vsync_start, vsync_end, vtotal;
};

uint32_t crc_rgb(uint32_t crc, uint32_t rgb) {
    for (int i = 23; i >= 0; --i) {
        uint32_t fb = (crc >> 31) ^ ((rgb >> i) & 1);
        crc = (crc << 1) ^ (fb ? 0x04C11DB7u : 0);
    }
    return crc;
}

struct Frame {
    std::vector<uint32_t> rgb;   // hdisplay x vdisplay, {R,G,B}
    uint32_t crc = 0xFFFFFFFFu;
};

class Bench {
public:
    Bench() {
    #ifdef VCD_OUTPUT
        Verilated::traceEverOn(true);
        top_.trace(&tfp_, 99);
        tfp_.open("trace.vcd");
    #endif
        top_.clk = 0;
        top_.vid_clk = 0;
        top_.reset = 1;
        top_.vid_reset = 1;
        top_.dcr_req_valid = 0;
        top_.mmio_req_valid = 0;
        top_.m_axi_awready = 1;
        top_.m_axi_wready = 1;
        top_.m_axi_arready = 1;
        top_.m_axi_rvalid = 0;
        top_.m_axi_bvalid = 0;
        top_.m_axi_rresp = 0;
        top_.m_axi_bresp = 0;
        top_.m_axi_rid = 0;
        top_.m_axi_bid = 0;
        top_.eval();
        for (int i = 0; i < 20; ++i) {
            clk_cycle();
        }
        top_.reset = 0;
        top_.vid_reset = 0;
    }

    ~Bench() {
    #ifdef VCD_OUTPUT
        tfp_.close();
    #endif
        top_.final();
    }

    // ---- memory ----
    void mem_write(uint64_t addr, const void* src, size_t n) {
        auto p = static_cast<const uint8_t*>(src);
        for (size_t i = 0; i < n; ++i) {
            line(addr + i)[(addr + i) % LINE] = p[i];
        }
    }
    void mem_read(uint64_t addr, void* dst, size_t n) {
        auto p = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            p[i] = line(addr + i)[(addr + i) % LINE];
        }
    }
    void set_read_latency(uint64_t cycles) { latency_ = cycles; }

    // ---- DCR access ----
    void dcr_write(uint32_t addr, uint32_t value) {
        top_.dcr_req_valid = 1;
        top_.dcr_req_rw = 1;
        top_.dcr_req_addr = addr;
        top_.dcr_req_data = value;
        clk_cycle();
        top_.dcr_req_valid = 0;
        clk_cycle();
    }
    uint32_t dcr_read(uint32_t addr) {
        top_.dcr_req_valid = 1;
        top_.dcr_req_rw = 0;
        top_.dcr_req_addr = addr;
        top_.dcr_req_data = 0;
        clk_cycle();
        top_.dcr_req_valid = 0;
        for (int i = 0; i < 16; ++i) {
            if (top_.dcr_rsp_valid) {
                return top_.dcr_rsp_data;
            }
            clk_cycle();
        }
        EXPECT(false, "no DCR response for 0x%x", addr);
        return 0;
    }

    // The memory-mapped port: wait for the request to be taken, then for its
    // response, as the AXI-Lite bridge does.
    uint32_t mmio_access(bool rw, uint32_t addr, uint32_t value) {
        top_.mmio_req_valid = 1;
        top_.mmio_req_rw = rw;
        top_.mmio_req_addr = addr;
        top_.mmio_req_data = value;
        for (int i = 0; !top_.mmio_req_ready; ++i) {
            EXPECT(i < 16, "MMIO request 0x%x never taken", addr);
            clk_cycle();
        }
        clk_cycle();
        top_.mmio_req_valid = 0;
        for (int i = 0; i < 16; ++i) {
            if (top_.mmio_rsp_valid) {
                return top_.mmio_rsp_data;
            }
            clk_cycle();
        }
        EXPECT(false, "no MMIO response for 0x%x", addr);
        return 0;
    }
    void mmio_write(uint32_t addr, uint32_t value) { mmio_access(true, addr, value); }
    uint32_t mmio_read(uint32_t addr) { return mmio_access(false, addr, 0); }
    bool irq() const { return top_.disp_irq; }
    uint64_t dcr_read64(uint32_t lo) { return dcr_read(lo) | (uint64_t(dcr_read(lo + 1)) << 32); }
    size_t cur_lines() const { return mode_.hdisplay ? cur_.rgb.size() / mode_.hdisplay : 0; }

    // A DCR write and an MMIO read presented in the same cycle: the DCR is
    // taken first, the MMIO request the cycle after.
    uint32_t dcr_write_with_mmio_read(uint32_t dcr, uint32_t value, uint32_t mmio_addr) {
        top_.dcr_req_valid = 1;
        top_.dcr_req_rw = 1;
        top_.dcr_req_addr = dcr;
        top_.dcr_req_data = value;
        top_.mmio_req_valid = 1;
        top_.mmio_req_rw = 0;
        top_.mmio_req_addr = mmio_addr;
        top_.eval();
        EXPECT(!top_.mmio_req_ready, "MMIO taken alongside a DCR request");
        clk_cycle();
        top_.dcr_req_valid = 0;
        top_.eval();
        EXPECT(top_.mmio_req_ready, "MMIO not taken once the DCR port is idle");
        clk_cycle();
        top_.mmio_req_valid = 0;
        for (int i = 0; i < 16; ++i) {
            if (top_.mmio_rsp_valid) {
                return top_.mmio_rsp_data;
            }
            clk_cycle();
        }
        EXPECT(false, "no MMIO response");
        return 0;
    }

    // Tell the video sink a new mode starts: frames restart, and the vsync
    // pulse in progress may be cut short.
    void expect_mode(const Mode& m) {
        mode_ = m;
        frames_.clear();
        vs_settle_ = true;
        cur_.rgb.clear();
        cur_.crc = 0xFFFFFFFFu;
    }

    void set_mode(const Mode& m, uint32_t format, uint32_t border) {
        vs_settle_ = true;
        dcr_write(VX_DCR_DISP_CTRL, 0);
        dcr_write(VX_DCR_DISP_HTIMING0, m.hdisplay | (m.htotal << 16));
        dcr_write(VX_DCR_DISP_HTIMING1, m.hsync_start | (m.hsync_end << 16));
        dcr_write(VX_DCR_DISP_VTIMING0, m.vdisplay | (m.vtotal << 16));
        dcr_write(VX_DCR_DISP_VTIMING1, m.vsync_start | (m.vsync_end << 16));
        dcr_write(VX_DCR_DISP_BORDER, border);
        expect_mode(m);
        // hsync and vsync active high
        dcr_write(VX_DCR_DISP_CTRL, 1 | (format << 1) | (1 << 3) | (1 << 4));
    }

    void flip(uint64_t addr, uint32_t pitch) {
        dcr_write(VX_DCR_DISP_FB_PITCH, pitch);
        dcr_write(VX_DCR_DISP_FB_ADDR1, uint32_t(addr >> 32));
        dcr_write(VX_DCR_DISP_FB_ADDR0, uint32_t(addr));
    }

    // Run until `n` more frames have been captured.
    void run_frames(size_t n) {
        size_t target = frames_.size() + n;
        uint64_t limit = timestamp + uint64_t(n + 2) * mode_.htotal * mode_.vtotal * VID_PERIOD * 4;
        while (frames_.size() < target) {
            clk_cycle();
            EXPECT(timestamp < limit, "no frame for too long (%zu of %zu)", frames_.size(), target);
        }
    }

    bool de() const { return top_.vid_de; }
    uint64_t cycle() const { return top_.cycle; }
    void allow_cut() { cut_ok_ = true; }

    void run_clks(uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) {
            clk_cycle();
        }
    }

    const std::vector<Frame>& frames() const { return frames_; }

private:
    std::array<uint8_t, LINE>& line(uint64_t addr) {
        return mem_[addr / LINE];
    }

    // Advance simulated time to the next clock edge (either clock).
    void advance() {
        uint64_t next = std::min(next_clk_, next_vid_);
        timestamp = next;
        if (next_vid_ == next) {
            bool rising = !top_.vid_clk;
            if (rising) {
                sample_video();
            }
            top_.vid_clk = !top_.vid_clk;
            next_vid_ += VID_PERIOD / 2 + (rising ? 0 : VID_PERIOD % 2);
        }
        if (next_clk_ == next) {
            bool rising = !top_.clk;
            if (rising) {
                axi_pre_edge();
            }
            top_.clk = !top_.clk;
            next_clk_ += CLK_PERIOD / 2;
            top_.eval();
            if (rising) {
                axi_post_edge();
                ++cycle_;
            }
        } else {
            top_.eval();
        }
    #ifdef VCD_OUTPUT
        tfp_.dump(timestamp);
    #endif
    }

    void clk_cycle() {
        uint64_t c = cycle_;
        while (cycle_ == c) {
            advance();
        }
    }

    // ---- AXI slave ----
    struct Beat { uint64_t addr; uint64_t ready_at; bool last; };

    bool ar_fire_ = false, r_fire_ = false, aw_fire_ = false, w_fire_ = false, b_fire_ = false;
    uint64_t ar_addr_ = 0, aw_addr_ = 0;
    uint32_t ar_len_ = 0;
    std::array<uint8_t, LINE> w_data_{};
    uint64_t w_strb_ = 0;

    void axi_pre_edge() {
        ar_fire_ = top_.m_axi_arvalid && top_.m_axi_arready;
        ar_addr_ = top_.m_axi_araddr;
        ar_len_  = top_.m_axi_arlen;
        r_fire_  = top_.m_axi_rvalid && top_.m_axi_rready;
        aw_fire_ = top_.m_axi_awvalid && top_.m_axi_awready;
        aw_addr_ = top_.m_axi_awaddr;
        w_fire_  = top_.m_axi_wvalid && top_.m_axi_wready;
        if (w_fire_) {
            std::memcpy(w_data_.data(), top_.m_axi_wdata.data(), LINE);
            w_strb_ = top_.m_axi_wstrb;
        }
        b_fire_ = top_.m_axi_bvalid && top_.m_axi_bready;
    }

    void axi_post_edge() {
        if (ar_fire_) {
            EXPECT((ar_addr_ % LINE) == 0, "unaligned read 0x%lx", (unsigned long)ar_addr_);
            EXPECT((ar_addr_ / 4096) == ((ar_addr_ + uint64_t(ar_len_) * LINE) / 4096),
                   "burst crosses 4 KB at 0x%lx len %u", (unsigned long)ar_addr_, ar_len_ + 1);
            for (uint32_t i = 0; i <= ar_len_; ++i) {
                beats_.push_back({ar_addr_ + uint64_t(i) * LINE, cycle_ + latency_, i == ar_len_});
            }
        }
        if (r_fire_) {
            top_.m_axi_rvalid = 0;
        }
        if (!top_.m_axi_rvalid && !beats_.empty() && beats_.front().ready_at <= cycle_) {
            auto b = beats_.front();
            beats_.pop_front();
            std::memcpy(top_.m_axi_rdata.data(), line(b.addr).data(), LINE);
            top_.m_axi_rvalid = 1;
            top_.m_axi_rlast = b.last;
        }
        if (aw_fire_) {
            aw_q_.push_back(aw_addr_);
        }
        if (w_fire_) {
            w_q_.push_back({w_data_, w_strb_});
        }
        while (!aw_q_.empty() && !w_q_.empty()) {
            auto& l = line(aw_q_.front());
            for (uint32_t i = 0; i < LINE; ++i) {
                if ((w_q_.front().second >> i) & 1) {
                    l[i] = w_q_.front().first[i];
                }
            }
            aw_q_.pop_front();
            w_q_.pop_front();
            ++b_pending_;
        }
        if (b_fire_) {
            top_.m_axi_bvalid = 0;
        }
        if (!top_.m_axi_bvalid && b_pending_ != 0) {
            top_.m_axi_bvalid = 1;
            --b_pending_;
        }
    }

    // ---- video sink ----
    // Samples the registered outputs ahead of each vid_clk edge. Checks that
    // every line carries hdisplay pixels and that vsync spans the programmed
    // lines; a frame completes after vdisplay active lines.
    void sample_video() {
        bool de = top_.vid_de;
        bool hs = top_.vid_hsync;
        bool vs = top_.vid_vsync;
        uint32_t rgb = top_.vid_rgb;
        // Every mode here has active-high syncs; neither is ever active
        // during active video.
        EXPECT(!(de && (hs || vs)), "sync active during active video");
        if (de) {
            cur_.rgb.push_back(rgb);
            cur_.crc = crc_rgb(cur_.crc, rgb);
            ++line_px_;
        } else if (line_px_ != 0) {
            // A disable may cut the line it lands in, once.
            EXPECT(line_px_ == mode_.hdisplay || cut_ok_, "line of %u pixels, expected %u", line_px_, mode_.hdisplay);
            cut_ok_ = false;
            line_px_ = 0;
            if (cur_.rgb.size() == size_t(mode_.hdisplay) * mode_.vdisplay) {
                frames_.push_back(cur_);
                cur_.rgb.clear();
                cur_.crc = 0xFFFFFFFFu;
            }
        }
        if (vs) {
            ++vs_clks_;
        } else if (vs_clks_ != 0) {
            // The first pulse after a modeset may start before the mode did.
            EXPECT(vs_settle_ || vs_clks_ == (mode_.vsync_end - mode_.vsync_start) * mode_.htotal,
                   "vsync lasted %u pixel clocks", vs_clks_);
            vs_settle_ = false;
            vs_clks_ = 0;
        }
    }

    VVX_display_top top_;
#ifdef VCD_OUTPUT
    VerilatedVcdC tfp_;
#endif
    uint64_t next_clk_ = CLK_PERIOD / 2;
    uint64_t next_vid_ = VID_PERIOD / 2;
    uint64_t cycle_ = 0;
    uint64_t latency_ = 20;
    std::unordered_map<uint64_t, std::array<uint8_t, LINE>> mem_;
    std::deque<Beat> beats_;
    std::deque<uint64_t> aw_q_;
    std::deque<std::pair<std::array<uint8_t, LINE>, uint64_t>> w_q_;
    uint32_t b_pending_ = 0;

    Mode mode_{};
    Frame cur_;
    std::vector<Frame> frames_;
    uint32_t line_px_ = 0;
    uint32_t vs_clks_ = 0;
    bool vs_settle_ = true;
    bool cut_ok_ = false;
};

// Expected {R,G,B} of a framebuffer as the engine shows it.
std::vector<uint32_t> expected(Bench& tb, uint64_t addr, uint32_t pitch, const Mode& m, uint32_t format) {
    std::vector<uint32_t> out;
    for (uint32_t y = 0; y < m.vdisplay; ++y) {
        for (uint32_t x = 0; x < m.hdisplay; ++x) {
            if (format == VX_DISP_FMT_RGB565) {
                uint16_t p;
                tb.mem_read(addr + uint64_t(y) * pitch + 2 * x, &p, 2);
                uint32_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
                out.push_back((((r5 << 3) | (r5 >> 2)) << 16) | (((g6 << 2) | (g6 >> 4)) << 8) | ((b5 << 3) | (b5 >> 2)));
            } else {
                uint32_t p;
                tb.mem_read(addr + uint64_t(y) * pitch + 4 * x, &p, 4);
                out.push_back(p & 0xFFFFFF);
            }
        }
    }
    return out;
}

uint32_t crc_of(const std::vector<uint32_t>& px) {
    uint32_t c = 0xFFFFFFFFu;
    for (auto p : px) {
        c = crc_rgb(c, p);
    }
    return c;
}

void fill(Bench& tb, uint64_t addr, uint32_t pitch, uint32_t rows, uint32_t seed) {
    std::vector<uint8_t> buf(size_t(pitch) * rows);
    uint32_t s = seed;
    for (auto& b : buf) {
        s = s * 1103515245u + 12345u;
        b = uint8_t(s >> 16);
    }
    tb.mem_write(addr, buf.data(), buf.size());
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Bench tb;

    const Mode m1{64, 68, 72, 80, 8, 9, 10, 12};
    const uint64_t FB_A = 0x10000, FB_B = 0x20000, FB_C = 0x30000;
    const uint32_t PITCH = 512;
    const uint64_t VBLANK = 0x8020;     // 32-byte aligned, off the line's first lane
    const uint32_t BORDER = 0x123456;
    fill(tb, FB_A, PITCH, m1.vdisplay, 1);
    fill(tb, FB_B, PITCH, m1.vdisplay, 2);

    // 1. border, then a flip
    tb.dcr_write(VX_DCR_DISP_VBLANK_ADDR0, uint32_t(VBLANK));
    tb.dcr_write(VX_DCR_DISP_VBLANK_ADDR1, 0);
    tb.set_mode(m1, VX_DISP_FMT_XRGB8888, BORDER);
    tb.run_frames(1);
    for (auto p : tb.frames().back().rgb) {
        EXPECT(p == BORDER, "pixel 0x%06x before the first flip", p);
    }
    EXPECT(tb.dcr_read(VX_DCR_DISP_ACTIVE_ADDR0) == 0, "an active frame before the first flip");
    tb.flip(FB_A, PITCH);
    tb.run_frames(3);
    auto exp_a = expected(tb, FB_A, PITCH, m1, VX_DISP_FMT_XRGB8888);
    EXPECT(tb.frames().back().rgb == exp_a, "frame A differs");
    tb.run_frames(1);
    EXPECT(tb.dcr_read(VX_DCR_DISP_CRC) == crc_of(exp_a), "CRC 0x%08x, expected 0x%08x",
           tb.dcr_read(VX_DCR_DISP_CRC), crc_of(exp_a));
    EXPECT(tb.dcr_read(VX_DCR_DISP_ACTIVE_ADDR0) == FB_A, "ACTIVE_ADDR is not A");
    uint32_t fc = tb.dcr_read(VX_DCR_DISP_FRAME_COUNT);
    EXPECT(fc >= 5, "FRAME_COUNT %u", fc);
    uint64_t vbc = 0, vba = 0;
    tb.mem_read(VBLANK, &vbc, 8);
    tb.mem_read(VBLANK + 8, &vba, 8);
    EXPECT(vbc != 0 && vbc <= fc && vbc + 1 >= fc, "vblank counter %lu vs FRAME_COUNT %u", (unsigned long)vbc, fc);
    EXPECT(vba == FB_A, "vblank record active base 0x%lx", (unsigned long)vba);
    EXPECT(tb.dcr_read(VX_DCR_DISP_UNDERFLOW) == 0, "underflow in normal operation");
    std::printf("PASS: border, flip, CRC 0x%08x, FRAME_COUNT %u, vblank counter %lu\n",
                crc_of(exp_a), fc, (unsigned long)vbc);

    // 2. a flip mid-frame waits for the vblank
    tb.run_frames(1);
    size_t n0 = tb.frames().size();
    for (int i = 0; i < int(m1.htotal) * 3; ++i) {
        tb.dcr_read(VX_DCR_DISP_FRAME_COUNT);
    }
    tb.flip(FB_B, PITCH);
    tb.run_frames(3);
    auto exp_b = expected(tb, FB_B, PITCH, m1, VX_DISP_FMT_XRGB8888);
    const auto& fr = tb.frames();
    EXPECT(fr[n0].rgb == exp_a, "the frame in progress at the flip changed");
    EXPECT(fr.back().rgb == exp_b, "frame B differs");
    std::printf("PASS: flip takes effect at vblank\n");

    // 3. RGB565, partial last word. The mode changes in vertical blanking,
    //    once the next frame of B has been fetched into the line buffer.
    const Mode m3{40, 44, 46, 52, 6, 7, 8, 9};
    fill(tb, FB_C, 128, m3.vdisplay, 3);
    tb.run_clks(uint64_t(m1.htotal) * 2 * VID_PERIOD / CLK_PERIOD);
    tb.set_mode(m3, VX_DISP_FMT_RGB565, BORDER);
    tb.flip(FB_C, 128);
    tb.run_frames(4);
    auto exp_c = expected(tb, FB_C, 128, m3, VX_DISP_FMT_RGB565);
    EXPECT(tb.frames().back().rgb == exp_c, "RGB565 frame differs");
    // The line buffer still held frames of B when the mode changed: none of
    // them may reach the screen.
    std::vector<uint32_t> border_c(exp_c.size(), BORDER);
    for (size_t i = 0; i < tb.frames().size(); ++i) {
        EXPECT(tb.frames()[i].rgb == border_c || tb.frames()[i].rgb == exp_c,
               "frame %zu after the modeset is neither border nor C", i);
    }
    tb.run_frames(1);
    EXPECT(tb.dcr_read(VX_DCR_DISP_CRC) == crc_of(exp_c), "RGB565 CRC");
    std::printf("PASS: RGB565, width %u\n", m3.hdisplay);

    // 4. underflow and recovery
    tb.set_mode(m1, VX_DISP_FMT_XRGB8888, BORDER);
    tb.flip(FB_A, PITCH);
    tb.run_frames(2);
    tb.set_read_latency(uint64_t(m1.htotal) * m1.vtotal * 2);
    tb.run_frames(3);
    uint32_t ufl = tb.dcr_read(VX_DCR_DISP_UNDERFLOW);
    EXPECT(ufl > 0, "no underflow counted");
    bool saw_border = false;
    for (auto p : tb.frames().back().rgb) {
        saw_border |= (p == BORDER);
    }
    EXPECT(saw_border, "underflow without border pixels");
    tb.set_read_latency(20);
    tb.run_frames(6);
    EXPECT(tb.frames().back().rgb == exp_a, "no recovery after underflow");
    std::printf("PASS: underflow (%u pixels) and recovery\n", ufl);

    // 5. the memory-mapped port alone: modeset, flip, status, interrupt
    auto reg = [](uint32_t dcr) { return dcr; };
    tb.expect_mode(m1);
    tb.mmio_write(reg(VX_DCR_DISP_CTRL), 0);
    tb.mmio_write(reg(VX_DCR_DISP_HTIMING0), m1.hdisplay | (m1.htotal << 16));
    tb.mmio_write(reg(VX_DCR_DISP_HTIMING1), m1.hsync_start | (m1.hsync_end << 16));
    tb.mmio_write(reg(VX_DCR_DISP_VTIMING0), m1.vdisplay | (m1.vtotal << 16));
    tb.mmio_write(reg(VX_DCR_DISP_VTIMING1), m1.vsync_start | (m1.vsync_end << 16));
    tb.mmio_write(reg(VX_DCR_DISP_IRQ_STATUS), 1);
    EXPECT(tb.mmio_read(reg(VX_DCR_DISP_IRQ_STATUS)) == 0, "IRQ_STATUS not cleared");
    tb.mmio_write(reg(VX_DCR_DISP_IRQ_MASK), 1);
    tb.mmio_write(reg(VX_DCR_DISP_FB_PITCH), PITCH);
    tb.mmio_write(reg(VX_DCR_DISP_FB_ADDR1), 0);
    tb.mmio_write(reg(VX_DCR_DISP_FB_ADDR0), uint32_t(FB_B));
    EXPECT(!tb.irq(), "interrupt before any vblank");
    tb.mmio_write(reg(VX_DCR_DISP_CTRL), 1 | (1 << 3) | (1 << 4));
    tb.run_frames(3);
    EXPECT(tb.irq(), "no interrupt after vblanks");
    EXPECT(tb.mmio_read(reg(VX_DCR_DISP_IRQ_STATUS)) == 1, "IRQ_STATUS not set");
    EXPECT(tb.mmio_read(reg(VX_DCR_DISP_ACTIVE_ADDR0)) == FB_B, "MMIO flip not taken");
    EXPECT(tb.frames().back().rgb == exp_b, "MMIO-programmed frame differs");
    tb.run_frames(1);
    EXPECT(tb.mmio_read(reg(VX_DCR_DISP_CRC)) == crc_of(exp_b), "MMIO CRC");
    tb.mmio_write(reg(VX_DCR_DISP_IRQ_MASK), 0);
    tb.run_frames(1);
    EXPECT(!tb.irq(), "interrupt while disabled");
    tb.mmio_write(reg(VX_DCR_DISP_IRQ_STATUS), 1);
    tb.mmio_write(reg(VX_DCR_DISP_IRQ_MASK), 1);
    EXPECT(!tb.irq(), "interrupt with nothing pending");
    const uint32_t fc2 = tb.dcr_write_with_mmio_read(VX_DCR_DISP_BORDER, 0x0000FF, reg(VX_DCR_DISP_FRAME_COUNT));
    EXPECT(fc2 > 0, "arbitrated MMIO read");
    EXPECT(tb.dcr_read(VX_DCR_DISP_BORDER) == 0x0000FF, "arbitrated DCR write");
    std::printf("PASS: memory-mapped port, interrupt, arbitration\n");

    // 6. a disable mid-line that also changes the sync polarities in the same
    // CTRL write: enable crosses to the pixel clock through a synchronizer,
    // the mode does not, so the line being cut must keep the old mode.
    while (!tb.de()) {
        tb.run_clks(1);
    }
    tb.run_clks(4);
    tb.allow_cut();
    tb.dcr_write(VX_DCR_DISP_CTRL, 0);
    tb.run_clks(200);
    std::printf("PASS: disable with a mode change mid-line\n");

    // 7. timestamps and an immediate flip
    {
        const Mode m2{64, 68, 72, 80, 128, 129, 130, 132};
        const uint32_t P2 = 256;
        const uint64_t FB_D = 0x40000, FB_E = 0x50000;
        // One frame in clk cycles (the timebase counts clk).
        const uint64_t P = uint64_t(m2.htotal) * m2.vtotal * VID_PERIOD / CLK_PERIOD;
        fill(tb, FB_D, P2, m2.vdisplay, 4);
        fill(tb, FB_E, P2, m2.vdisplay, 5);
        auto exp_d = expected(tb, FB_D, P2, m2, VX_DISP_FMT_XRGB8888);
        auto exp_e = expected(tb, FB_E, P2, m2, VX_DISP_FMT_XRGB8888);
        struct Rec { uint64_t count, base, vblank, flip; };
        auto rec = [&]() { Rec r; tb.mem_read(VBLANK, &r, sizeof(r)); return r; };
        auto near = [&](uint64_t d, uint64_t frames) {
            uint64_t want = frames * P;
            return (d + 2 * frames >= want) && (d <= want + 2 * frames);
        };

        tb.set_mode(m2, VX_DISP_FMT_XRGB8888, BORDER);
        EXPECT(tb.dcr_read64(VX_DCR_DISP_FLIP_CYCLE0) == 0, "FLIP_CYCLE before any flip");
        tb.flip(FB_D, P2);
        tb.run_frames(3);
        EXPECT(tb.frames().back().rgb == exp_d, "frame D differs");
        Rec r1 = rec();
        tb.run_frames(1);
        Rec r2 = rec();
        EXPECT(r2.count == r1.count + 1, "record count %lu after %lu", (unsigned long)r2.count, (unsigned long)r1.count);
        EXPECT(near(r2.vblank - r1.vblank, 1), "vblanks %lu cycles apart, frame period %lu",
               (unsigned long)(r2.vblank - r1.vblank), (unsigned long)P);
        EXPECT(r2.base == FB_D, "record base 0x%lx", (unsigned long)r2.base);
        EXPECT(r2.flip != 0 && r2.flip < r2.vblank
               && near(r2.vblank - r2.flip, (r2.vblank - r2.flip + P / 2) / P),
               "vblank flip at %lu, not at a vblank (last %lu)", (unsigned long)r2.flip, (unsigned long)r2.vblank);
        for (;;) {
            uint32_t fc0 = tb.dcr_read(VX_DCR_DISP_FRAME_COUNT);
            uint64_t vb = tb.dcr_read64(VX_DCR_DISP_VBLANK_CYCLE0);
            uint64_t fl = tb.dcr_read64(VX_DCR_DISP_FLIP_CYCLE0);
            if (tb.dcr_read(VX_DCR_DISP_FRAME_COUNT) != fc0) {
                continue;
            }
            Rec r = rec();
            EXPECT(r.count == fc0 && r.vblank == vb && r.flip == fl, "registers differ from the vblank record");
            EXPECT(vb <= tb.cycle(), "VBLANK_CYCLE %lu ahead of the timebase", (unsigned long)vb);
            break;
        }

        tb.dcr_write(VX_DCR_DISP_FLIP_CTRL, 1);
        EXPECT(tb.dcr_read(VX_DCR_DISP_FLIP_CTRL) == 1, "FLIP_CTRL readback");
        size_t n0 = tb.frames().size();
        while (tb.frames().size() == n0) {
            tb.run_clks(1);
        }
        while (tb.cur_lines() < 2) {
            tb.run_clks(1);
        }
        Rec before = rec();
        tb.flip(FB_E, P2);
        tb.run_frames(1);
        const auto torn = tb.frames().back().rgb;
        const size_t W = m2.hdisplay;
        auto line_is = [&](const std::vector<uint32_t>& f, const std::vector<uint32_t>& ref, size_t y) {
            return std::equal(f.begin() + y * W, f.begin() + (y + 1) * W, ref.begin() + y * W);
        };
        size_t k = 0;
        while (k < m2.vdisplay && line_is(torn, exp_d, k)) {
            ++k;
        }
        EXPECT(k > 2 && k < m2.vdisplay, "immediate flip did not tear the frame (first new line %zu)", k);
        for (size_t y = k; y < m2.vdisplay; ++y) {
            EXPECT(line_is(torn, exp_e, y), "torn frame line %zu is neither wholly new below the tear", y);
        }
        tb.run_frames(1);
        EXPECT(tb.frames().back().rgb == exp_e, "the frame after the tear is not wholly new");
        Rec after = rec();
        EXPECT(after.count == before.count + 1 && after.base == FB_E, "record after the tear");
        EXPECT(after.flip > before.vblank && after.flip < after.vblank,
               "immediate FLIP_CYCLE %lu outside its frame (%lu, %lu)", (unsigned long)after.flip,
               (unsigned long)before.vblank, (unsigned long)after.vblank);
        tb.dcr_write(VX_DCR_DISP_FLIP_CTRL, 0);
        std::printf("PASS: timestamps (frame %lu cycles), immediate flip torn at line %zu of %u\n",
                    (unsigned long)(r2.vblank - r1.vblank), k, m2.vdisplay);
    }

    std::printf("PASSED!\n");
    return 0;
}
