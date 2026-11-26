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
// space, FRAME_COUNT/ACTIVE/CRC read back, the vblank record, and the
// display interrupt (status at vblank, the line only while unmasked,
// write-1-to-clear). No command processor is involved.

#include <kria_c.h>
#include <VX_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint32_t DISP_WINDOW = 0x2000;

constexpr uint32_t HDISPLAY = 64, HSYNC_START = 66, HSYNC_END = 70, HTOTAL = 80;
constexpr uint32_t VDISPLAY = 32, VSYNC_START = 33, VSYNC_END = 34, VTOTAL = 36;
constexpr uint32_t PITCH  = 256;
constexpr uint32_t BORDER = 0x203040;

// A kernel framebuffer's IOVA, above the device and host-memory windows.
constexpr uint64_t FB_ADDR     = 0x140000000ull;
// The vblank record, in device memory.
constexpr uint64_t RECORD_ADDR = 0x10000000ull;

constexpr int MAX_POLLS = 200000;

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
  return ((x * 4) << 16) | ((y * 8) << 8) | ((x + y) & 0xff);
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
  kria_map(dev, RECORD_ADDR, 4096);

  printf("mode %ux%u over MMIO\n", HDISPLAY, VDISPLAY);
  disp_write(VX_DCR_DISP_IRQ_MASK, 0);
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

  // The vblank record: {frame count, active base} as of the last vblank.
  {
    uint64_t record[2] = {0, 0};
    uint32_t before = disp_read(VX_DCR_DISP_FRAME_COUNT);
    kria_mem_read(dev, RECORD_ADDR, sizeof(record), record);
    uint32_t after = disp_read(VX_DCR_DISP_FRAME_COUNT);
    printf("vblank record: count=%lu active=0x%lx (FRAME_COUNT %u..%u)\n",
           (unsigned long)record[0], (unsigned long)record[1], before, after);
    check(record[0] + 1 >= before && record[0] <= after, "record frame count");
    check(record[1] == FB_ADDR, "record active address");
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
