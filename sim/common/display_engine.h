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

// ============================================================================
// display_engine.h — functional model of the display engine (a KMS CRTC with
// one primary plane) that scans a framebuffer in device memory out to video.
//
// Programmed through the display DCRs (VX_DCR_DISP_*). One tick() is one pixel
// clock. The model keeps the engine's counters, vblank events, flip and CRC
// exactly; it fetches each line whole at its first active pixel, so it never
// underflows. Set VORTEX_DISPLAY_DUMP=<dir> to write every completed frame
// whose content differs from the last one written as <dir>/frame_<N>.ppm,
// N counting the frames scanned since the engine was created.
// ============================================================================

#ifndef VORTEX_DISPLAY_ENGINE_H
#define VORTEX_DISPLAY_ENGINE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vortex {

class DisplayEngine {
public:
  struct Hooks {
    // Read `bytes` bytes of device memory at `addr` into `dst` (scanout).
    std::function<void(uint64_t addr, void* dst, std::size_t bytes)> dram_read;

    // Write `bytes` bytes from `src` to device memory at `addr` (the vblank
    // record).
    std::function<void(uint64_t addr, const void* src, std::size_t bytes)> dram_write;
  };

  explicit DisplayEngine(const Hooks& hooks);

  // True if `addr` is one of the display DCRs.
  static bool owns(uint32_t addr);

  void     dcr_write(uint32_t addr, uint32_t value);
  uint32_t dcr_read(uint32_t addr) const;

  // Advance one pixel clock.
  void tick();

private:
  // Mode and format, sampled when the output is enabled.
  struct Timing {
    uint32_t hdisplay = 0;
    uint32_t htotal   = 0;
    uint32_t vdisplay = 0;
    uint32_t vtotal   = 0;
    uint32_t format   = 0;
  };

  void enable();
  void vblank_event(bool at_enable);
  void fetch_line();
  void output_pixel();
  void dump_frame(uint64_t frame) const;

  Hooks hooks_;

  // Programmed registers.
  uint32_t ctrl_        = 0;
  uint64_t fb_addr_     = 0;
  uint32_t pitch_       = 0;
  uint32_t htiming0_    = 0;
  uint32_t htiming1_    = 0;
  uint32_t vtiming0_    = 0;
  uint32_t vtiming1_    = 0;
  uint64_t vblank_addr_ = 0;
  uint32_t border_      = 0;
  uint32_t irq_mask_    = 0;
  uint32_t irq_status_  = 0;

  // A flip armed by an FB_ADDR0 write; the plane's base and pitch change
  // together at the next vblank.
  bool     flip_armed_  = false;
  uint64_t armed_addr_  = 0;
  uint32_t armed_pitch_ = 0;

  // Scanout state.
  bool     enabled_      = false;
  Timing   timing_;
  uint32_t h_            = 0;
  uint32_t v_            = 0;
  bool     has_active_   = false;
  uint64_t active_addr_  = 0;
  uint32_t active_pitch_ = 0;
  uint32_t frame_count_  = 0;
  uint32_t crc_          = 0;
  uint32_t crc_acc_      = 0;
  uint32_t underflow_    = 0;
  std::vector<uint8_t> line_;

  uint64_t             frames_scanned_ = 0;
  std::string          dump_dir_;
  std::vector<uint8_t> frame_rgb_;
  bool                 dumped_any_ = false;
  uint32_t             dumped_crc_ = 0;
};

} // namespace vortex

#endif // VORTEX_DISPLAY_ENGINE_H
