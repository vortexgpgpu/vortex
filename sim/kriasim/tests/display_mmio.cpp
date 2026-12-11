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

// The Kria display through its MMIO register window alone, as the kernel
// drives it: a mode and a flip to a framebuffer above the device address
// space, FRAME_COUNT/ACTIVE/CRC read back, the vblank and flip timestamps,
// the 32-byte vblank record, an immediate flip that tears a frame at a line
// boundary, and the display interrupt (status at vblank, the line only while
// unmasked, write-1-to-clear). No command is submitted to the CP.

#include <kria_c.h>
#include <VX_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint32_t DISP_WINDOW = 0x2000;

// Lines of 16 bus words and more lines than the engine's line buffer holds,
// so the engine is still fetching the frame a third of the way into it.
constexpr uint32_t HDISPLAY = 256, HSYNC_START = 260, HSYNC_END = 268, HTOTAL = 280;
constexpr uint32_t VDISPLAY = 64, VSYNC_START = 66, VSYNC_END = 68, VTOTAL = 72;
constexpr uint32_t PITCH  = 1024;
constexpr uint32_t BORDER = 0x203040;

// Kernel framebuffers' IOVAs, above the device and host-memory windows.
constexpr uint64_t FB_ADDR     = 0x140000000ull;
constexpr uint64_t FB2_ADDR    = 0x140020000ull;
// The vblank record (32 bytes, 32-byte aligned), in device memory.
constexpr uint64_t RECORD_ADDR = 0x10000000ull;

constexpr int MAX_POLLS = 200000;

// The CP's free-running cycle counter, the display's timebase.
constexpr uint32_t CP_CYCLE_LO = 0x1010;
constexpr uint32_t CP_CYCLE_HI = 0x1014;

kria_device_h dev = nullptr;
int errors = 0;

void fail(const char* what) {
  printf("*** error: %s\n", what);
  ++errors;
}

void check(bool cond, const char* what) {
  if (!cond) {
    fail(what);
  }
}

uint32_t reg_addr(uint32_t dcr) {
  return DISP_WINDOW + 4 * (dcr - VX_DCR_DISP_STATE_BEGIN);
}

void disp_write(uint32_t dcr, uint32_t value) {
  if (kria_reg_write(dev, reg_addr(dcr), value) != 0) {
    printf("*** error: write of display register 0x%x failed\n", dcr);
    exit(1);
  }
}

uint32_t disp_read(uint32_t dcr) {
  uint32_t value = 0;
  if (kria_reg_read(dev, reg_addr(dcr), &value) != 0) {
    printf("*** error: read of display register 0x%x failed\n", dcr);
    exit(1);
  }
  return value;
}

uint64_t active_addr() {
  uint32_t lo = disp_read(VX_DCR_DISP_ACTIVE_ADDR0);
  uint32_t hi = disp_read(VX_DCR_DISP_ACTIVE_ADDR1);
  return (uint64_t(hi) << 32) | lo;
}

uint64_t disp_read64(uint32_t dcr_lo) {
  uint32_t hi0 = disp_read(dcr_lo + 1);
  uint32_t lo  = disp_read(dcr_lo);
  uint32_t hi  = disp_read(dcr_lo + 1);
  if (hi != hi0) {
    lo = disp_read(dcr_lo);
  }
  return (uint64_t(hi) << 32) | lo;
}

uint64_t cp_cycle() {
  uint32_t lo = 0, hi = 0, hi0 = 0;
  kria_reg_read(dev, CP_CYCLE_HI, &hi0);
  kria_reg_read(dev, CP_CYCLE_LO, &lo);
  kria_reg_read(dev, CP_CYCLE_HI, &hi);
  if (hi != hi0) {
    kria_reg_read(dev, CP_CYCLE_LO, &lo);
  }
  return (uint64_t(hi) << 32) | lo;
}

uint32_t irq_line() {
  uint32_t level = 0;
  if (kria_irq_level(dev, 1, &level) != 0) {
    printf("*** error: no display interrupt line\n");
    exit(1);
  }
  return level;
}

bool wait_frames(uint32_t count) {
  uint32_t start = disp_read(VX_DCR_DISP_FRAME_COUNT);
  for (int i = 0; i < MAX_POLLS; ++i) {
    if (disp_read(VX_DCR_DISP_FRAME_COUNT) - start >= count) {
      return true;
    }
  }
  fail("FRAME_COUNT does not advance");
  return false;
}

uint32_t crc_rgb(uint32_t crc, uint32_t rgb) {
  for (int shift : {16, 8, 0}) {
    crc ^= ((rgb >> shift) & 0xff) << 24;
    for (int k = 0; k < 8; ++k) {
      crc = (crc & 0x80000000u) ? ((crc << 1) ^ 0x04C11DB7u) : (crc << 1);
    }
  }
  return crc;
}

uint32_t pattern(uint32_t x, uint32_t y) {
  return (((x * 4) & 0xff) << 16) | (((y * 8) & 0xff) << 8) | ((x + y) & 0xff);
}

uint32_t pattern2(uint32_t x, uint32_t y) {
  return (((255 - x * 3) & 0xff) << 16) | (((y * 5 + 40) & 0xff) << 8) | ((x * y) & 0xff);
}

// CRC of a frame whose first `split` lines come from `top` and the rest
// from `bottom`.
template <typename Top, typename Bottom>
uint32_t torn_crc(uint32_t split, Top top, Bottom bottom) {
  uint32_t crc = 0xFFFFFFFF;
  for (uint32_t y = 0; y < VDISPLAY; ++y) {
    for (uint32_t x = 0; x < HDISPLAY; ++x) {
      crc = crc_rgb(crc, (y < split) ? top(x, y) : bottom(x, y));
    }
  }
  return crc;
}

}

int main() {
  dev = kria_open("/dev/vortex-kria0");
  if (dev == nullptr) {
    printf("*** error: cannot open the model\n");
    return 1;
  }

  // The engine reads the framebuffer through the IOMMU window the kernel
  // maps it at; the CPU wrote it through the kernel's mapping.
  std::vector<uint32_t> fb(PITCH / 4 * VDISPLAY, 0xEEEEEEEE);
  uint32_t fb_crc = 0xFFFFFFFF, border_crc = 0xFFFFFFFF;
  for (uint32_t y = 0; y < VDISPLAY; ++y) {
    for (uint32_t x = 0; x < HDISPLAY; ++x) {
      fb[y * PITCH / 4 + x] = pattern(x, y);
      fb_crc = crc_rgb(fb_crc, pattern(x, y));
      border_crc = crc_rgb(border_crc, BORDER);
    }
  }
  kria_mem_write(dev, FB_ADDR, fb.size() * 4, fb.data());
  std::vector<uint32_t> fb2(PITCH / 4 * VDISPLAY, 0xEEEEEEEE);
  for (uint32_t y = 0; y < VDISPLAY; ++y) {
    for (uint32_t x = 0; x < HDISPLAY; ++x) {
      fb2[y * PITCH / 4 + x] = pattern2(x, y);
    }
  }
  kria_mem_write(dev, FB2_ADDR, fb2.size() * 4, fb2.data());
  const char* div_s = getenv("KRIASIM_PIXEL_DIV");
  const uint64_t pixel_div = (div_s != nullptr && atoi(div_s) > 0) ? atoi(div_s) : 2;
  const uint64_t frame_cycles = uint64_t(HTOTAL) * VTOTAL * pixel_div;
  kria_map(dev, RECORD_ADDR, 4096);

  printf("mode %ux%u over MMIO\n", HDISPLAY, VDISPLAY);
  disp_write(VX_DCR_DISP_IRQ_MASK, 0);
  disp_write(VX_DCR_DISP_FLIP_CTRL, 0);
  disp_write(VX_DCR_DISP_CTRL, 0);
  disp_write(VX_DCR_DISP_HTIMING0, HTOTAL << 16 | HDISPLAY);
  disp_write(VX_DCR_DISP_HTIMING1, HSYNC_END << 16 | HSYNC_START);
  disp_write(VX_DCR_DISP_VTIMING0, VTOTAL << 16 | VDISPLAY);
  disp_write(VX_DCR_DISP_VTIMING1, VSYNC_END << 16 | VSYNC_START);
  disp_write(VX_DCR_DISP_BORDER, BORDER);
  disp_write(VX_DCR_DISP_VBLANK_ADDR0, uint32_t(RECORD_ADDR));
  disp_write(VX_DCR_DISP_VBLANK_ADDR1, uint32_t(RECORD_ADDR >> 32));
  check(disp_read(VX_DCR_DISP_HTIMING0) == (HTOTAL << 16 | HDISPLAY), "HTIMING0 does not read back");
  disp_write(VX_DCR_DISP_CTRL, 1);

  // Before any flip: border, no active frame.
  if (wait_frames(3)) {
    check(active_addr() == 0, "ACTIVE is set before the first flip");
    uint32_t crc = disp_read(VX_DCR_DISP_CRC);
    printf("border: frame=%u crc=0x%08x (expected 0x%08x)\n",
           disp_read(VX_DCR_DISP_FRAME_COUNT), crc, border_crc);
    check(crc == border_crc, "border CRC");
    check(disp_read64(VX_DCR_DISP_FLIP_CYCLE0) == 0, "FLIP_CYCLE is set before the first flip");
  }

  // VBLANK_CYCLE: CP cycles of the last vblank, one frame period apart.
  if (wait_frames(1)) {
    uint32_t f0 = disp_read(VX_DCR_DISP_FRAME_COUNT);
    uint64_t v0 = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
    wait_frames(1);
    uint32_t f1 = disp_read(VX_DCR_DISP_FRAME_COUNT);
    uint64_t v1 = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
    uint64_t now = cp_cycle();
    printf("vblank cycles: %lu -> %lu over %u frame(s), now %lu (frame %lu cycles)\n",
           (unsigned long)v0, (unsigned long)v1, f1 - f0, (unsigned long)now,
           (unsigned long)frame_cycles);
    check(v1 <= now, "VBLANK_CYCLE is ahead of CP_CYCLE");
    if (f1 - f0 == 1) {
      int64_t delta = int64_t(v1 - v0) - int64_t(frame_cycles);
      check(delta >= -8 && delta <= 8, "VBLANK_CYCLE delta is not one frame period");
    }
  }

  // Flip to the framebuffer above the device address space.
  disp_write(VX_DCR_DISP_FB_PITCH, PITCH);
  disp_write(VX_DCR_DISP_FB_ADDR1, uint32_t(FB_ADDR >> 32));
  disp_write(VX_DCR_DISP_FB_ADDR0, uint32_t(FB_ADDR));
  int polls = 0;
  while (active_addr() != FB_ADDR && ++polls < MAX_POLLS) {
  }
  check(polls < MAX_POLLS, "the flip is never taken");
  if (wait_frames(2)) {
    uint32_t crc = disp_read(VX_DCR_DISP_CRC);
    printf("frame: frame=%u active=0x%lx crc=0x%08x (expected 0x%08x) underflow=%u\n",
           disp_read(VX_DCR_DISP_FRAME_COUNT), (unsigned long)active_addr(), crc, fb_crc,
           disp_read(VX_DCR_DISP_UNDERFLOW));
    check(crc == fb_crc, "framebuffer CRC");
    check(disp_read(VX_DCR_DISP_UNDERFLOW) == 0, "underflow");
  }

  // A vblank flip took effect at its latching vblank, a frame or two ago.
  {
    uint64_t flip = disp_read64(VX_DCR_DISP_FLIP_CYCLE0);
    uint64_t vbl  = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
    printf("vblank flip: flip cycle %lu, last vblank %lu\n", (unsigned long)flip, (unsigned long)vbl);
    uint64_t phase = (flip <= vbl) ? (vbl - flip) % frame_cycles : frame_cycles;
    check(flip != 0 && flip <= vbl && (phase <= 8 || frame_cycles - phase <= 8),
          "FLIP_CYCLE is not a vblank's cycle");
  }

  // The vblank record: the status registers as of the last vblank.
  {
    uint64_t record[4] = {0, 0, 0, 0};
    uint32_t before = 0, after = 1;
    uint64_t vbl = 0, flip = 0;
    // The record is written a few cycles after its vblank: read it well
    // inside a frame.
    wait_frames(1);
    uint64_t settle = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0) + frame_cycles / 4;
    while (cp_cycle() < settle) {
    }
    for (int i = 0; i < 8 && before != after; ++i) {
      before = disp_read(VX_DCR_DISP_FRAME_COUNT);
      vbl  = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
      flip = disp_read64(VX_DCR_DISP_FLIP_CYCLE0);
      kria_mem_read(dev, RECORD_ADDR, sizeof(record), record);
      after = disp_read(VX_DCR_DISP_FRAME_COUNT);
    }
    printf("vblank record: count=%lu active=0x%lx vblank=%lu flip=%lu (FRAME_COUNT %u)\n",
           (unsigned long)record[0], (unsigned long)record[1], (unsigned long)record[2],
           (unsigned long)record[3], after);
    check(before == after, "no quiet window to read the record");
    check(record[0] == after, "record frame count");
    check(record[1] == FB_ADDR, "record active address");
    check(record[2] == vbl, "record vblank cycle");
    check(record[3] == flip, "record flip cycle");
  }

  // Immediate flip: armed mid-frame, it is taken at the next line the engine
  // fetches, before the next vblank; the frame tears at a line boundary, old
  // above new, and the next frame is wholly new.
  {
    disp_write(VX_DCR_DISP_FLIP_CTRL, 1);
    check(disp_read(VX_DCR_DISP_FLIP_CTRL) == 1, "FLIP_CTRL does not read back");
    wait_frames(1);
    uint32_t frame = disp_read(VX_DCR_DISP_FRAME_COUNT);
    uint64_t vbl0 = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
    // Into the active area: past the blanking lines and a third of the frame.
    uint64_t mid = vbl0 + uint64_t(VTOTAL - VDISPLAY + VDISPLAY / 3) * HTOTAL * pixel_div;
    while (cp_cycle() < mid) {
    }
    disp_write(VX_DCR_DISP_FB_ADDR1, uint32_t(FB2_ADDR >> 32));
    disp_write(VX_DCR_DISP_FB_ADDR0, uint32_t(FB2_ADDR));
    int polls = 0;
    while (active_addr() != FB2_ADDR && ++polls < MAX_POLLS) {
    }
    uint32_t taken_frame = disp_read(VX_DCR_DISP_FRAME_COUNT);
    uint64_t flip = disp_read64(VX_DCR_DISP_FLIP_CYCLE0);
    check(polls < MAX_POLLS, "the immediate flip is never taken");
    check(taken_frame == frame, "the immediate flip waited for a vblank");
    wait_frames(1);
    uint64_t vbl1 = disp_read64(VX_DCR_DISP_VBLANK_CYCLE0);
    uint32_t crc = disp_read(VX_DCR_DISP_CRC);
    uint32_t split = VDISPLAY + 1;
    for (uint32_t k = 1; k < VDISPLAY; ++k) {
      if (crc == torn_crc(k, pattern, pattern2)) {
        split = k;
      }
    }
    printf("immediate flip: vblank %lu < flip %lu < vblank %lu, torn frame crc=0x%08x split at line %u\n",
           (unsigned long)vbl0, (unsigned long)flip, (unsigned long)vbl1, crc, split);
    check(vbl0 < flip && flip < vbl1, "FLIP_CYCLE is not between the two vblanks");
    check(split <= VDISPLAY, "the torn frame is not old lines above new ones");
    wait_frames(1);
    uint32_t next = disp_read(VX_DCR_DISP_CRC);
    check(next == torn_crc(0, pattern, pattern2), "the frame after the tear is not wholly new");
    disp_write(VX_DCR_DISP_FLIP_CTRL, 0);
  }

  // Interrupt: the status sets at every vblank; the line follows it only
  // while unmasked; writing 1 clears it.
  disp_write(VX_DCR_DISP_IRQ_STATUS, 1);
  if (wait_frames(1)) {
    check((disp_read(VX_DCR_DISP_IRQ_STATUS) & 1) != 0, "IRQ_STATUS is not set at vblank");
    check(irq_line() == 0, "the interrupt line is high while masked");
  }
  disp_write(VX_DCR_DISP_IRQ_MASK, 1);
  check(disp_read(VX_DCR_DISP_IRQ_MASK) == 1, "IRQ_MASK does not read back");
  check(irq_line() == 1, "the interrupt line is low with a pending, unmasked vblank");
  disp_write(VX_DCR_DISP_IRQ_STATUS, 1);
  {
    uint32_t status = disp_read(VX_DCR_DISP_IRQ_STATUS);
    uint32_t line = irq_line();
    printf("after clear: IRQ_STATUS=%u line=%u\n", status, line);
    check((status & 1) == 0 && line == 0, "write-1-to-clear");
  }
  if (wait_frames(1)) {
    check(irq_line() == 1, "the interrupt line does not rise at the next vblank");
  }
  disp_write(VX_DCR_DISP_IRQ_MASK, 0);
  disp_read(VX_DCR_DISP_IRQ_MASK);
  check(irq_line() == 0, "the interrupt line stays high once masked");

  disp_write(VX_DCR_DISP_CTRL, 0);
  kria_unmap(dev, RECORD_ADDR);
  kria_close(dev);

  if (errors != 0) {
    printf("FAILED! (%d errors)\n", errors);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
