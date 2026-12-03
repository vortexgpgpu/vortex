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

// Per-launch PC profile (diagnostics only; off unless SIMX_PCPROF=<dir> is set).
//
// For every committed instruction a core counts, per PC: the instruction
// (once, at its last pass), the threads it ran for (every pass), and the cycles
// its warp spent since the warp's previous commit ("warp residence": issue
// waits, operand and memory latency of the instruction that ends them). A
// warp's first commit in a launch counts one cycle, so time before a warp is
// spawned is not counted. Each core owns its table and alone writes it, from
// its own execution domain. At the end of each launch the processor, in host
// context, merges the cores' tables and appends them, with the instruction
// word at each PC (as the core fetched it), to <dir>/pcprof.<pid>.txt:
//   L <launch> <cycles> <entries> <host unix time>
//   <pc> <word> <instrs> <threads> <cycles>      (hex pc/word, decimal counts)
// The word lets an offline tool find which kernel image (ELF) the launch ran,
// as every compute kernel is linked at the same start address.
//
// Profiling changes no simulated behaviour: it only reads commit events.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace vortex {

struct PcProfTable {
  struct Ent {
    uint64_t instrs  = 0;
    uint64_t threads = 0;
    uint64_t cycles  = 0;
    uint32_t word    = 0;     // the instruction word as fetched
  };
  std::unordered_map<uint64_t, Ent> pcs;
  std::vector<uint64_t>             last;   // per-warp cycle of the previous commit (0 = none)

  explicit PcProfTable(uint32_t num_warps) : last(num_warps, 0) {}
};

class PcProf {
public:
  using Table = PcProfTable;
  using Ent   = PcProfTable::Ent;

  static bool enabled() {
    static const bool on = std::getenv("SIMX_PCPROF") != nullptr;
    return on;
  }

  // `code` is the fetched instruction word (the trace's own copy: device memory
  // can lag the caches the core fetched it through, and the next kernel's
  // upload may overwrite it before the launch ends).
  static void commit(Table* t, uint32_t wid, uint64_t pc, uint32_t code, uint32_t nthreads,
                     bool eop, uint64_t now) {
    Ent& e = t->pcs[pc];
    e.word = code;
    e.threads += nthreads;
    if (!eop)
      return;
    uint64_t& last = t->last[wid];
    e.cycles += last ? (now > last ? now - last : 0) : 1;
    last = now;
    e.instrs += 1;
  }

  // Called by the processor at the end of a launch, in host context, with the
  // cores' tables in core order; it merges and empties them.
  static void dump(const std::vector<Table*>& tables, uint64_t launch_cycles) {
    std::unordered_map<uint64_t, Ent> all;
    for (auto* t : tables) {
      for (auto& kv : t->pcs) {
        Ent& e = all[kv.first];
        e.instrs  += kv.second.instrs;
        e.threads += kv.second.threads;
        e.cycles  += kv.second.cycles;
        e.word     = kv.second.word;
      }
      t->pcs.clear();
      for (auto& l : t->last) l = 0;
    }
    const uint64_t idx = launch_index()++;
    if (all.empty())
      return;
    FILE* f = file();
    if (!f)
      return;
    std::fprintf(f, "L %llu %llu %zu %lld\n", (unsigned long long)idx,
                 (unsigned long long)launch_cycles, all.size(), (long long)std::time(nullptr));
    for (auto& kv : all) {
      const uint32_t w = kv.second.word;
      std::fprintf(f, "%llx %08x %llu %llu %llu\n", (unsigned long long)kv.first, w,
                   (unsigned long long)kv.second.instrs,
                   (unsigned long long)kv.second.threads,
                   (unsigned long long)kv.second.cycles);
    }
    std::fflush(f);
  }

private:
  static uint64_t& launch_index() { static uint64_t n = 0; return n; }
  static FILE* file() {
    static FILE* f = [] {
      const char* d = std::getenv("SIMX_PCPROF");
      std::string p = std::string(d && *d ? d : ".") + "/pcprof." +
                      std::to_string((long)getpid()) + ".txt";
      return std::fopen(p.c_str(), "a");
    }();
    return f;
  }
};

} // namespace vortex
