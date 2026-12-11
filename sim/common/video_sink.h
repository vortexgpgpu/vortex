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

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vortex {

// A monitor on a parallel video output (data enable, horizontal and vertical
// sync, 24-bit RGB), sampled once per pixel clock. It recovers each frame from
// the signals alone, checks that the timing stays the same from frame to frame
// while the output runs, and computes each frame's CRC over the R, G, B bytes
// of its active pixels in scan order (CRC-32, polynomial 0x04C11DB7, MSB
// first, initial value 0xFFFFFFFF, no final XOR). With VORTEX_DISPLAY_DUMP set
// to a directory, it writes frame_<N>.ppm for every frame whose CRC differs
// from the frame before it. With VORTEX_DISPLAY_LOG set to a file, it writes
// one line per complete frame: "<frame> <restarts so far> <W>x<H> <crc>
// <line crcs> <colour>": the CRC of each line, comma-separated, then the
// frame's RGB colour if all its pixels have one, else "-".
class VideoSink {
public:
  VideoSink();
  ~VideoSink();

  // One pixel clock. rgb = {R[23:16], G[15:8], B[7:0]}.
  void sample(bool de, bool hsync, bool vsync, uint32_t rgb);

  uint64_t frames() const {
    return frames_;
  }

  uint32_t last_crc() const {
    return last_crc_;
  }

private:

  struct geometry_t {
    uint32_t width;
    uint32_t height;
    uint64_t htotal;
  };

  void restart();
  void start_frame();
  void end_frame();
  void write_frame() const;
  void suspect(const char* what, uint64_t got, uint64_t expected);
  void suspect(const std::string& what);
  [[noreturn]] void fail(const char* what, uint64_t got, uint64_t expected) const;

  std::string dump_dir_;
  FILE*       log_ = nullptr;

  uint64_t t_ = 0;
  bool     prev_de_ = false;
  bool     prev_hs_ = false;
  bool     prev_vs_ = false;

  // Sync polarity, learned from the first active pixel: syncs are never
  // asserted during active video.
  bool     polarity_known_ = false;
  bool     hs_idle_ = false;
  bool     vs_idle_ = false;

  // Horizontal sync pulses come once per line while the output runs. A pulse
  // off that period, or none for two lines, marks a timing restart.
  uint64_t last_hs_t_ = 0;
  bool     hs_valid_ = false;
  uint64_t hs_period_ = 0;
  bool     stopped_ = true;
  uint64_t restarts_ = 0;

  // The first violation inside a line or frame, pending until the output
  // either runs on (an error) or stops.
  bool        suspect_ = false;
  std::string suspect_msg_;
  // Last pixel clock with any output asserted (data enable or a sync).
  uint64_t    last_busy_t_ = 0;

  bool       in_frame_ = false;
  bool       partial_ = false;
  uint64_t   line_start_t_ = 0;
  uint64_t   last_de_t_ = 0;
  uint32_t   line_width_ = 0;
  geometry_t cur_ = {};
  uint64_t   hsyncs_ = 0;
  uint64_t   vsyncs_ = 0;
  uint32_t   crc_ = 0;
  std::vector<uint8_t> pixels_;
  // CRC of each line of the frame, from the same initial value as a frame's.
  uint32_t   line_crc_ = 0;
  std::vector<uint32_t> line_crcs_;
  // Whether every pixel of the frame so far has one colour, and which.
  bool       uniform_ = true;
  uint32_t   uniform_rgb_ = 0;

  bool       have_prev_ = false;
  geometry_t prev_ = {};
  uint64_t   prev_start_t_ = 0;
  // Pixel clocks and horizontal syncs from one frame start to the next.
  uint64_t   ref_period_ = 0;
  uint64_t   ref_hsyncs_ = 0;

  uint64_t   frames_ = 0;
  uint32_t   last_crc_ = 0;
};

}
