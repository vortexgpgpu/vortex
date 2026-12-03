// Copyright © 2019-2026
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

// SimX launch checkpoints: replay one kernel launch of a long application run
// on a different SimX build -- typically a launch captured by the fast
// functional kernel, replayed on the timed one -- without re-running what came
// before it (a game trace's state load, say).
//
// A launch is fully described by the device memory at its start and the DCR
// writes the device has taken since reset (the command processor delivers
// every launch parameter -- KMU grid, startup address, texture and raster
// stages, MMU root -- as DCR writes before it pulses start). So:
//
//   save (the simx runtime, SIMX_CKPT=<dir>, SIMX_CKPT_FROM=<n>): at the start
//   of every launch with index >= n (the index SIMX_PCPROF numbers launches
//   by), append the device pages that changed to <dir>/pages.dat (content
//   deduplicated across launches) and write <dir>/L<index>.idx: the DCR-log
//   prefix length and every allocated page's (address, offset). The DCR log
//   is <dir>/dcr.log, appended as the device takes the writes.
//
//   load (the simx binary, -C <dir> -L <index>): allocate exactly those pages,
//   replay the DCR prefix in order, run the launch.
//
// What a checkpoint does not carry is cache contents: the replayed launch
// starts with every cache empty (the original met the last-level cache the
// launches before it left), so its memory stalls are an upper bound.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "mem.h"

namespace vortex {

class LaunchCkpt {
public:
  struct Rec { uint32_t addr, value; };

  // ── save side ───────────────────────────────────────────────────────────
  static LaunchCkpt* saver() {
    static LaunchCkpt* s = [] () -> LaunchCkpt* {
      const char* d = std::getenv("SIMX_CKPT");
      if (!d || !*d) return nullptr;
      auto* c = new LaunchCkpt();
      c->dir_ = d;
      const char* f = std::getenv("SIMX_CKPT_FROM");
      c->from_ = f ? std::strtoull(f, nullptr, 0) : 0;
      const char* t = std::getenv("SIMX_CKPT_TO");
      c->to_ = t ? std::strtoull(t, nullptr, 0) : ~uint64_t(0);
      c->dcr_ = std::fopen((c->dir_ + "/dcr.log").c_str(), "wb");
      c->pages_ = std::fopen((c->dir_ + "/pages.dat").c_str(), "wb");
      if (!c->dcr_ || !c->pages_) {
        std::fprintf(stderr, "simx-ckpt: cannot write %s\n", d);
        std::abort();
      }
      return c;
    }();
    return s;
  }

  void on_dcr_write(uint32_t addr, uint32_t value) {
    Rec r{addr, value};
    std::fwrite(&r, sizeof r, 1, dcr_);
    ++num_dcr_;
  }

  // Whether the next launch is one to save: the caller then makes device memory
  // whole first (a system-scope cache flush: the command processor's DMA lands
  // in the last-level cache, and a line not yet written back has no page).
  bool next_saved() const { return launch_ >= from_ && launch_ <= to_; }

  // At a launch's start (before the processor runs it), with memory whole.
  void on_launch(const RAM& ram) {
    const uint64_t idx = launch_++;
    if (idx < from_ || idx > to_) return;
    std::fflush(dcr_);
    const uint64_t psize = ram.page_size();
    std::vector<std::pair<uint64_t, uint64_t>> idxv;
    ram.for_each_page([&](uint64_t addr, const uint8_t* data) {
      const Key k = hash(data, psize);
      auto it = store_.find(k);
      uint64_t off;
      if (it != store_.end()) {
        off = it->second;
      } else {
        off = pages_off_;
        std::fwrite(data, 1, psize, pages_);
        pages_off_ += psize;
        store_.emplace(k, off);
      }
      idxv.emplace_back(addr, off);
    });
    std::fflush(pages_);
    const std::string p = dir_ + "/L" + std::to_string(idx) + ".idx";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "simx-ckpt: cannot write %s\n", p.c_str()); std::abort(); }
    const uint64_t hdr[3] = {psize, num_dcr_, (uint64_t)idxv.size()};
    std::fwrite(hdr, sizeof hdr, 1, f);
    std::fwrite(idxv.data(), sizeof(idxv[0]), idxv.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "simx-ckpt: launch %llu: %zu pages, store %.1f MB, dcr %llu\n",
                 (unsigned long long)idx, idxv.size(), pages_off_ / 1048576.0,
                 (unsigned long long)num_dcr_);
  }

  // ── load side ───────────────────────────────────────────────────────────
  // Fill `ram` with launch `idx`'s pages and return its DCR-write prefix.
  static bool load(const std::string& dir, uint64_t idx, RAM& ram, std::vector<Rec>* dcrs) {
    const std::string p = dir + "/L" + std::to_string(idx) + ".idx";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    uint64_t hdr[3];
    if (std::fread(hdr, sizeof hdr, 1, f) != 1) { std::fclose(f); return false; }
    std::vector<std::pair<uint64_t, uint64_t>> idxv(hdr[2]);
    if (hdr[2] && std::fread(idxv.data(), sizeof(idxv[0]), hdr[2], f) != hdr[2]) {
      std::fclose(f);
      return false;
    }
    std::fclose(f);
    if (hdr[0] != ram.page_size()) return false;
    FILE* pg = std::fopen((dir + "/pages.dat").c_str(), "rb");
    if (!pg) return false;
    std::vector<uint8_t> buf(hdr[0]);
    for (auto& e : idxv) {
      if (fseeko(pg, (off_t)e.second, SEEK_SET) != 0 || std::fread(buf.data(), 1, hdr[0], pg) != hdr[0]) {
        std::fclose(pg);
        return false;
      }
      ram.write(buf.data(), e.first, hdr[0]);
    }
    std::fclose(pg);
    FILE* d = std::fopen((dir + "/dcr.log").c_str(), "rb");
    if (!d) return false;
    dcrs->resize(hdr[1]);
    const size_t n = hdr[1] ? std::fread(dcrs->data(), sizeof(Rec), hdr[1], d) : 0;
    std::fclose(d);
    return n == hdr[1];
  }

private:
  struct Key {
    uint64_t a, b;
    bool operator==(const Key& o) const { return a == o.a && b == o.b; }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const { return size_t(k.a ^ (k.b * 0x9e3779b97f4a7c15ull)); }
  };
  // Two independent 64-bit word hashes of a page (collisions negligible).
  static Key hash(const uint8_t* p, uint64_t n) {
    uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
    for (uint64_t i = 0; i < n; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      a = (a ^ w) * 0x100000001b3ull;
      b = (b + w) * 0xff51afd7ed558ccdull;
      b ^= b >> 29;
    }
    return Key{a, b};
  }

  std::string dir_;
  uint64_t from_ = 0, to_ = ~uint64_t(0), launch_ = 0, num_dcr_ = 0, pages_off_ = 0;
  FILE* dcr_ = nullptr;
  FILE* pages_ = nullptr;
  std::unordered_map<Key, uint64_t, KeyHash> store_;
};

} // namespace vortex
