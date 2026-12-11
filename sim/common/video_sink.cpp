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

#include "video_sink.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>

using namespace vortex;

namespace {

constexpr uint32_t CRC_POLY = 0x04C11DB7;
constexpr uint32_t CRC_INIT = 0xFFFFFFFF;

const std::array<uint32_t, 256>& crc_table() {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i << 24;
      for (int k = 0; k < 8; ++k) {
        c = (c & 0x80000000u) ? ((c << 1) ^ CRC_POLY) : (c << 1);
      }
      t[i] = c;
    }
    return t;
  }();
  return table;
}

inline uint32_t crc_byte(uint32_t crc, uint8_t b) {
  return (crc << 8) ^ crc_table()[((crc >> 24) ^ b) & 0xff];
}

}

VideoSink::VideoSink() {
  const char* dir = std::getenv("VORTEX_DISPLAY_DUMP");
  if (dir != nullptr && dir[0] != '\0') {
    dump_dir_ = dir;
    mkdir(dump_dir_.c_str(), 0755);
  }
  const char* log = std::getenv("VORTEX_DISPLAY_LOG");
  if (log != nullptr && log[0] != '\0') {
    log_ = fopen(log, "w");
    if (log_ == nullptr) {
      fprintf(stderr, "[VIDEO] Warning: cannot write %s\n", log);
    }
  }
}

VideoSink::~VideoSink() {
  if (log_ != nullptr) {
    fclose(log_);
  }
  if (frames_ != 0) {
    fprintf(stderr, "[VIDEO] %lu frames, last %ux%u crc=0x%08x, %lu timing restarts\n",
            (unsigned long)frames_, prev_.width, prev_.height, last_crc_,
            (unsigned long)restarts_);
  }
}

// A line or frame of the wrong size is judged once it is known whether the
// output ran on (an error) or stopped right after (an output turned off
// mid-frame cuts its last line). The frame it hit is not counted either way.
// Sync during active video is always an error: the engine holds its mode
// until the output is off.
void VideoSink::suspect(const char* what, uint64_t got, uint64_t expected) {
  char msg[256];
  snprintf(msg, sizeof(msg), "%s changed while the output ran: %lu, expected %lu",
           what, (unsigned long)got, (unsigned long)expected);
  this->suspect(msg);
}

void VideoSink::suspect(const std::string& what) {
  if (!suspect_) {
    suspect_ = true;
    suspect_msg_ = what + " (frame " + std::to_string(frames_)
                 + ", pixel clock " + std::to_string(t_) + ")";
  }
  if (in_frame_) {
    partial_ = true;
  }
}

void VideoSink::fail(const char* what, uint64_t got, uint64_t expected) const {
  fprintf(stderr, "[VIDEO] Error: %s changed while the output ran: %lu, expected %lu "
                  "(frame %lu, pixel clock %lu)\n",
          what, (unsigned long)got, (unsigned long)expected,
          (unsigned long)frames_, (unsigned long)t_);
  std::abort();
}

void VideoSink::sample(bool de, bool hsync, bool vsync, uint32_t rgb) {
  // Learned again after the output stopped: a new mode may flip polarity.
  if (de && (!polarity_known_ || (stopped_ && !in_frame_))) {
    polarity_known_ = true;
    hs_idle_ = hsync;
    vs_idle_ = vsync;
  }

  bool hs = polarity_known_ && (hsync != hs_idle_);
  bool vs = polarity_known_ && (vsync != vs_idle_);

  if (polarity_known_) {
    if (de && (hs || vs)) {
      fprintf(stderr, "[VIDEO] Error: sync asserted during active video "
                      "(frame %lu, pixel clock %lu)\n",
              (unsigned long)frames_, (unsigned long)t_);
      std::abort();
    }
    if (hs && !prev_hs_) {
      if (hs_valid_) {
        uint64_t period = t_ - last_hs_t_;
        if (hs_period_ == 0) {
          hs_period_ = period;
        } else if (period != hs_period_) {
          // New timing after a pause of the outputs is a modeset; a line that
          // just ran long or short is not.
          if (suspect_ && t_ - last_busy_t_ < hs_period_) {
            fprintf(stderr, "[VIDEO] Error: %s\n", suspect_msg_.c_str());
            std::abort();
          }
          this->restart();
        } else if (suspect_) {
          fprintf(stderr, "[VIDEO] Error: %s\n", suspect_msg_.c_str());
          std::abort();
        }
      }
      hs_valid_ = true;
      last_hs_t_ = t_;
      ++hsyncs_;
    }
    if (vs && !prev_vs_) {
      ++vsyncs_;
    }
    if (hs_period_ != 0 && t_ - last_hs_t_ > 2 * hs_period_) {
      this->restart();
    }
  }
  if (de || hs || vs) {
    last_busy_t_ = t_;
  }

  if (de) {
    if (!in_frame_) {
      this->start_frame();
    }
    if (!prev_de_) {
      if (cur_.height != 0) {
        uint64_t h = t_ - line_start_t_;
        if (cur_.htotal == 0) {
          cur_.htotal = h;
        } else if (h != cur_.htotal) {
          this->suspect("line period", h, cur_.htotal);
        }
      }
      line_start_t_ = t_;
      line_width_ = 0;
      line_crc_ = CRC_INIT;
      ++cur_.height;
    }
    uint8_t r = (rgb >> 16) & 0xff;
    uint8_t g = (rgb >> 8) & 0xff;
    uint8_t b = rgb & 0xff;
    crc_ = crc_byte(crc_byte(crc_byte(crc_, r), g), b);
    line_crc_ = crc_byte(crc_byte(crc_byte(line_crc_, r), g), b);
    if (cur_.height == 1 && line_width_ == 0) {
      uniform_rgb_ = rgb & 0xffffff;
    } else if ((rgb & 0xffffff) != uniform_rgb_) {
      uniform_ = false;
    }
    if (!dump_dir_.empty()) {
      pixels_.push_back(r);
      pixels_.push_back(g);
      pixels_.push_back(b);
    }
    ++line_width_;
    last_de_t_ = t_;
  } else {
    if (prev_de_) {
      line_crcs_.push_back(line_crc_);
      if (cur_.width == 0) {
        cur_.width = line_width_;
      } else if (line_width_ != cur_.width) {
        this->suspect("line width", line_width_, cur_.width);
      }
    }
    // A frame ends where the next line would have started its active pixels:
    // the same pixel clock as the vertical blanking that ends it.
    uint64_t blank = (cur_.htotal > cur_.width) ? (cur_.htotal - cur_.width) : 2ull * cur_.width;
    if (in_frame_ && t_ - last_de_t_ > blank) {
      this->end_frame();
    }
  }

  prev_de_ = de;
  prev_hs_ = hs;
  prev_vs_ = vs;
  ++t_;
}

// The line timing broke off: the output was turned off or its timing was
// reprogrammed. A display re-locks to the new timing; frames on either side of
// the break are not compared, and a frame cut by it has no complete content.
void VideoSink::restart() {
  if (!stopped_) {
    ++restarts_;
  }
  stopped_   = true;
  suspect_   = false;
  hs_valid_  = false;
  hs_period_ = 0;
  if (in_frame_) {
    partial_ = true;
  }
}

void VideoSink::start_frame() {
  if (have_prev_ && !stopped_) {
    // The sync counts run from the previous frame's start to this one's.
    if (vsyncs_ != 1) {
      this->fail("vertical syncs per frame", vsyncs_, 1);
    }
    uint64_t period = t_ - prev_start_t_;
    if (ref_period_ != 0 && period != ref_period_) {
      this->fail("frame period", period, ref_period_);
    }
    if (ref_hsyncs_ != 0 && hsyncs_ != ref_hsyncs_) {
      this->fail("lines per frame", hsyncs_, ref_hsyncs_);
    }
    ref_period_ = period;
    ref_hsyncs_ = hsyncs_;
  } else {
    have_prev_  = false;
    ref_period_ = 0;
    ref_hsyncs_ = 0;
  }
  prev_start_t_ = t_;
  hsyncs_  = 0;
  vsyncs_  = 0;
  stopped_ = false;

  in_frame_   = true;
  partial_    = false;
  line_width_ = 0;
  cur_ = {};
  crc_ = CRC_INIT;
  pixels_.clear();
  line_crcs_.clear();
  uniform_ = true;
}

void VideoSink::end_frame() {
  in_frame_ = false;
  if (partial_) {
    // The output stopped, or broke, inside this frame: no complete content.
    have_prev_ = false;
    return;
  }
  if (have_prev_) {
    if (cur_.width != prev_.width) {
      this->suspect("frame width", cur_.width, prev_.width);
    }
    if (cur_.height != prev_.height) {
      this->suspect("frame height", cur_.height, prev_.height);
    }
    if (cur_.height > 1 && prev_.height > 1 && cur_.htotal != prev_.htotal) {
      this->suspect("line period", cur_.htotal, prev_.htotal);
    }
  }
  if (suspect_) {
    have_prev_ = false;
    return;
  }
  bool changed = (frames_ == 0) || (crc_ != last_crc_);
  if (log_ != nullptr) {
    fprintf(log_, "%lu %lu %ux%u 0x%08x ", (unsigned long)frames_,
            (unsigned long)restarts_, cur_.width, cur_.height, crc_);
    for (size_t i = 0; i < line_crcs_.size(); ++i) {
      fprintf(log_, i ? ",%08x" : "%08x", line_crcs_[i]);
    }
    if (uniform_) {
      fprintf(log_, " %06x", uniform_rgb_);
    } else {
      fprintf(log_, " -");
    }
    fprintf(log_, "\n");
    fflush(log_);
  }
  prev_ = cur_;
  have_prev_ = true;
  last_crc_ = crc_;
  if (changed && !dump_dir_.empty()) {
    this->write_frame();
  }
  ++frames_;
}

void VideoSink::write_frame() const {
  std::string path = dump_dir_ + "/frame_" + std::to_string(frames_) + ".ppm";
  FILE* f = fopen(path.c_str(), "wb");
  if (f == nullptr) {
    fprintf(stderr, "[VIDEO] Warning: cannot write %s\n", path.c_str());
    return;
  }
  fprintf(f, "P6\n%u %u\n255\n", cur_.width, cur_.height);
  fwrite(pixels_.data(), 1, pixels_.size(), f);
  fclose(f);
  fprintf(stderr, "[VIDEO] frame %lu %ux%u crc=0x%08x -> %s\n",
          (unsigned long)frames_, cur_.width, cur_.height, crc_, path.c_str());
}
