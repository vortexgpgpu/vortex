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

#include "display_engine.h"

#include <VX_types.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vortex {

namespace {

constexpr uint32_t CTRL_ENABLE    = 1u << 0;
constexpr uint32_t CTRL_FMT_SHIFT = 1;
constexpr uint32_t CTRL_FMT_MASK  = 0x3;
constexpr uint32_t IRQ_VBLANK     = 1u << 0;
constexpr uint32_t FLIP_IMMEDIATE = 1u << 0;
constexpr uint32_t RECORD_BYTES   = 32;

constexpr uint32_t LINE_WORD_BYTES = 64;
constexpr uint32_t CRC_INIT        = 0xFFFFFFFFu;
constexpr uint32_t CRC_POLY        = 0x04C11DB7u;

uint32_t crc_byte(uint32_t crc, uint8_t b) {
  crc ^= uint32_t(b) << 24;
  for (int k = 0; k < 8; ++k) {
    crc = (crc & 0x80000000u) ? ((crc << 1) ^ CRC_POLY) : (crc << 1);
  }
  return crc;
}

uint32_t bytes_per_pixel(uint32_t format) {
  return (format == VX_DISP_FMT_RGB565) ? 2 : 4;
}

uint32_t lo16(uint32_t v) {
  return v & 0xFFFF;
}

uint32_t hi16(uint32_t v) {
  return v >> 16;
}

} // namespace

DisplayEngine::DisplayEngine(const Hooks& hooks)
    : hooks_(hooks) {
  if (const char* dir = std::getenv("VORTEX_DISPLAY_DUMP")) {
    dump_dir_ = dir;
  }
}

bool DisplayEngine::owns(uint32_t addr) {
  return addr >= VX_DCR_DISP_STATE_BEGIN && addr < VX_DCR_DISP_STATUS_END;
}

void DisplayEngine::dcr_write(uint32_t addr, uint32_t value) {
  switch (addr) {
  case VX_DCR_DISP_CTRL: {
    const bool rise = (value & CTRL_ENABLE) && !(ctrl_ & CTRL_ENABLE);
    ctrl_ = value;
    if (!(value & CTRL_ENABLE)) {
      enabled_ = false;
    } else if (rise) {
      this->enable();
    }
  } break;
  case VX_DCR_DISP_FB_ADDR0:
    fb_addr_         = (fb_addr_ & ~uint64_t(0xFFFFFFFF)) | value;
    flip_armed_      = true;
    armed_immediate_ = (flip_ctrl_ & FLIP_IMMEDIATE) != 0;
    armed_addr_      = fb_addr_;
    break;
  case VX_DCR_DISP_FB_ADDR1:
    fb_addr_ = (fb_addr_ & 0xFFFFFFFFull) | (uint64_t(value) << 32);
    break;
  case VX_DCR_DISP_FB_PITCH:
    pitch_ = value;
    break;
  case VX_DCR_DISP_HTIMING0:
    htiming0_ = value;
    break;
  case VX_DCR_DISP_HTIMING1:
    htiming1_ = value;
    break;
  case VX_DCR_DISP_VTIMING0:
    vtiming0_ = value;
    break;
  case VX_DCR_DISP_VTIMING1:
    vtiming1_ = value;
    break;
  case VX_DCR_DISP_VBLANK_ADDR0:
    vblank_addr_ = (vblank_addr_ & ~uint64_t(0xFFFFFFFF)) | value;
    break;
  case VX_DCR_DISP_VBLANK_ADDR1:
    vblank_addr_ = (vblank_addr_ & 0xFFFFFFFFull) | (uint64_t(value) << 32);
    break;
  case VX_DCR_DISP_BORDER:
    border_ = value & 0xFFFFFF;
    break;
  case VX_DCR_DISP_IRQ_MASK:
    irq_mask_ = value;
    break;
  case VX_DCR_DISP_IRQ_STATUS:
    irq_status_ &= ~value;
    break;
  case VX_DCR_DISP_FLIP_CTRL:
    flip_ctrl_ = value & FLIP_IMMEDIATE;
    break;
  default:
    // Status registers are read-only.
    break;
  }
}

uint32_t DisplayEngine::dcr_read(uint32_t addr) const {
  switch (addr) {
  case VX_DCR_DISP_CTRL:         return ctrl_;
  case VX_DCR_DISP_FB_ADDR0:     return uint32_t(fb_addr_);
  case VX_DCR_DISP_FB_ADDR1:     return uint32_t(fb_addr_ >> 32);
  case VX_DCR_DISP_FB_PITCH:     return pitch_;
  case VX_DCR_DISP_HTIMING0:     return htiming0_;
  case VX_DCR_DISP_HTIMING1:     return htiming1_;
  case VX_DCR_DISP_VTIMING0:     return vtiming0_;
  case VX_DCR_DISP_VTIMING1:     return vtiming1_;
  case VX_DCR_DISP_VBLANK_ADDR0: return uint32_t(vblank_addr_);
  case VX_DCR_DISP_VBLANK_ADDR1: return uint32_t(vblank_addr_ >> 32);
  case VX_DCR_DISP_BORDER:       return border_;
  case VX_DCR_DISP_IRQ_MASK:     return irq_mask_;
  case VX_DCR_DISP_FLIP_CTRL:    return flip_ctrl_;
  case VX_DCR_DISP_FRAME_COUNT:  return frame_count_;
  case VX_DCR_DISP_ACTIVE_ADDR0: return has_active_ ? uint32_t(active_addr_) : 0;
  case VX_DCR_DISP_ACTIVE_ADDR1: return has_active_ ? uint32_t(active_addr_ >> 32) : 0;
  case VX_DCR_DISP_CRC:          return crc_;
  case VX_DCR_DISP_UNDERFLOW:    return underflow_;
  case VX_DCR_DISP_IRQ_STATUS:   return irq_status_;
  case VX_DCR_DISP_VBLANK_CYCLE0: return uint32_t(vblank_cycle_);
  case VX_DCR_DISP_VBLANK_CYCLE1: return uint32_t(vblank_cycle_ >> 32);
  case VX_DCR_DISP_FLIP_CYCLE0:  return uint32_t(flip_cycle_);
  case VX_DCR_DISP_FLIP_CYCLE1:  return uint32_t(flip_cycle_ >> 32);
  default:                       return 0;
  }
}

void DisplayEngine::enable() {
  timing_.hdisplay = lo16(htiming0_);
  timing_.htotal   = hi16(htiming0_);
  timing_.vdisplay = lo16(vtiming0_);
  timing_.vtotal   = hi16(vtiming0_);
  timing_.format   = (ctrl_ >> CTRL_FMT_SHIFT) & CTRL_FMT_MASK;
  // A mode without a blanking line has no vblank; like an empty one, it
  // scans nothing.
  enabled_ = timing_.hdisplay != 0 && timing_.hdisplay <= timing_.htotal
          && timing_.vdisplay != 0 && timing_.vdisplay < timing_.vtotal;
  if (!enabled_) {
    return;
  }
  h_            = 0;
  v_            = timing_.vdisplay;
  has_active_   = false;
  frame_count_  = 0;
  underflow_    = 0;
  vblank_cycle_ = 0;
  flip_cycle_   = 0;
  const uint32_t line_bytes = timing_.hdisplay * bytes_per_pixel(timing_.format);
  line_.assign((line_bytes + LINE_WORD_BYTES - 1) / LINE_WORD_BYTES * LINE_WORD_BYTES, 0);
  if (!dump_dir_.empty()) {
    frame_rgb_.assign(size_t(timing_.hdisplay) * timing_.vdisplay * 3, 0);
  }
  this->vblank_event(true);
}

uint64_t DisplayEngine::now() const {
  return hooks_.cp_cycle ? hooks_.cp_cycle() : 0;
}

void DisplayEngine::vblank_event(bool at_enable) {
  ++frame_count_;
  vblank_cycle_ = this->now();
  if (flip_armed_) {
    has_active_   = true;
    active_addr_  = armed_addr_;
    active_pitch_ = pitch_;
    flip_armed_   = false;
    flip_cycle_   = vblank_cycle_;
  }
  if (!at_enable) {
    ++frames_scanned_;
    crc_ = crc_acc_;
    if (!dump_dir_.empty() && (!dumped_any_ || crc_ != dumped_crc_)) {
      this->dump_frame(frames_scanned_);
      dumped_any_ = true;
      dumped_crc_ = crc_;
    }
  }
  crc_acc_ = CRC_INIT;
  irq_status_ |= IRQ_VBLANK;
  if (vblank_addr_ != 0) {
    const uint64_t record[RECORD_BYTES / 8] = {
        frame_count_, has_active_ ? active_addr_ : 0, vblank_cycle_, flip_cycle_};
    uint8_t bytes[RECORD_BYTES];
    for (uint32_t i = 0; i < RECORD_BYTES; ++i) {
      bytes[i] = uint8_t(record[i / 8] >> (8 * (i % 8)));
    }
    hooks_.dram_write(vblank_addr_, bytes, sizeof(bytes));
  }
}

void DisplayEngine::fetch_line() {
  // An immediate flip is taken as the next line of a frame starts its fetch;
  // it keeps the active pitch.
  if (flip_armed_ && armed_immediate_ && has_active_) {
    active_addr_ = armed_addr_;
    flip_armed_  = false;
    flip_cycle_  = this->now();
  }
  if (has_active_) {
    hooks_.dram_read(active_addr_ + uint64_t(v_) * active_pitch_, line_.data(), line_.size());
  }
}

void DisplayEngine::output_pixel() {
  uint8_t r, g, b;
  if (!has_active_) {
    r = uint8_t(border_ >> 16);
    g = uint8_t(border_ >> 8);
    b = uint8_t(border_);
  } else if (timing_.format == VX_DISP_FMT_RGB565) {
    const uint32_t p = line_[2 * h_] | (uint32_t(line_[2 * h_ + 1]) << 8);
    const uint32_t r5 = (p >> 11) & 0x1F;
    const uint32_t g6 = (p >> 5) & 0x3F;
    const uint32_t b5 = p & 0x1F;
    r = uint8_t((r5 << 3) | (r5 >> 2));
    g = uint8_t((g6 << 2) | (g6 >> 4));
    b = uint8_t((b5 << 3) | (b5 >> 2));
  } else {
    b = line_[4 * h_ + 0];
    g = line_[4 * h_ + 1];
    r = line_[4 * h_ + 2];
  }
  crc_acc_ = crc_byte(crc_acc_, r);
  crc_acc_ = crc_byte(crc_acc_, g);
  crc_acc_ = crc_byte(crc_acc_, b);
  if (!frame_rgb_.empty()) {
    uint8_t* px = &frame_rgb_[(size_t(v_) * timing_.hdisplay + h_) * 3];
    px[0] = r;
    px[1] = g;
    px[2] = b;
  }
}

void DisplayEngine::tick() {
  if (!enabled_) {
    return;
  }
  if (v_ < timing_.vdisplay && h_ < timing_.hdisplay) {
    if (h_ == 0) {
      this->fetch_line();
    }
    this->output_pixel();
  }
  if (++h_ == timing_.htotal) {
    h_ = 0;
    if (++v_ == timing_.vtotal) {
      v_ = 0;
    }
  }
  if (h_ == 0 && v_ == timing_.vdisplay) {
    this->vblank_event(false);
  }
}

void DisplayEngine::dump_frame(uint64_t frame) const {
  const std::string path = dump_dir_ + "/frame_" + std::to_string(frame) + ".ppm";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::fprintf(stderr, "display: cannot write %s\n", path.c_str());
    return;
  }
  std::fprintf(f, "P6\n%u %u\n255\n", timing_.hdisplay, timing_.vdisplay);
  std::fwrite(frame_rgb_.data(), 1, frame_rgb_.size(), f);
  std::fclose(f);
}

} // namespace vortex
