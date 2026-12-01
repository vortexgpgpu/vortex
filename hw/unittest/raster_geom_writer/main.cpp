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

// Test of the geometry front end's record writer and release window
// (VX_raster_geom_writer). Random passes of records go in with random gaps; a
// memory model performs each line write after a random delay, out of order, and
// only then acknowledges it; the walk takes records with random backpressure.
// Checks:
//  - coherence: when the walk takes record r, every line holding a byte of r
//    that the fragment stage reads is final: every write any record of the
//    pass makes to that line has been performed (the release rule);
//  - order and content: records come out in order, pid 0, 1, ..., with their
//    head and bbox; at the end memory holds exactly the read-set words of every
//    rast_prim_t (all words with full_record), every rast_vary_t word, and the
//    pass's counters; no other byte is written.
// Known-bad controls, which must fail the coherence check: a build with
// RELEASE_AHEAD below a line's span (make CONTROL=1), and a memory that
// acknowledges a write as it accepts it and performs it later (-e).
//
//   raster_geom_writer [-p passes] [-s seed] [-e] [-v]

#include "VVX_raster_geom_writer.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using Device = VVX_raster_geom_writer;

namespace {

constexpr int PRIM_WORDS = 55, VARY_WORDS = 14, HEAD_WORDS = 14, LINE = 64;
constexpr uint64_t READ_MASK = (7ull << 11) | (1ull << 14) | (7ull << 17) | (7ull << 20) | (7ull << 23) |
                               (7ull << 26) | (7ull << 29) | (7ull << 35) | (3ull << 38) | (1ull << 53);

struct Rec {
  uint32_t prim[PRIM_WORDS], vary[VARY_WORDS];
  uint64_t bbox;
};

struct Write {
  uint64_t line;
  uint8_t data[LINE];
  uint64_t byteen;
  uint32_t tag;
  uint64_t due;
  int rec; // the record it belongs to (-1: the pass's counters)
};

// The words a record's write covers: (byte address, value).
void record_words(const Rec &r, uint32_t pid, uint64_t pa, uint64_t va, bool full,
                  std::vector<std::pair<uint64_t, uint32_t>> &out) {
  for (int k = 0; k < PRIM_WORDS; ++k) {
    if (full || ((READ_MASK >> k) & 1)) {
      out.push_back({pa + (uint64_t)pid * PRIM_WORDS * 4 + 4 * k, r.prim[k]});
    }
  }
  if (va) {
    for (int k = 0; k < VARY_WORDS; ++k) {
      out.push_back({va + (uint64_t)pid * VARY_WORDS * 4 + 4 * k, r.vary[k]});
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  int passes = 40;
  uint32_t seed = 1;
  bool verbose = false;
  bool early_ack = false; // known-bad memory: acknowledge a write as it is accepted, perform it later
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-p" && i + 1 < argc) {
      passes = std::atoi(argv[++i]);
    } else if (a == "-s" && i + 1 < argc) {
      seed = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
    } else if (a == "-v") {
      verbose = true;
    } else if (a == "-e") {
      early_ack = true;
    }
  }
  Verilated::commandArgs(argc, argv);
  std::mt19937 rng(seed);
  auto rnd = [&](uint32_t n) { return n ? rng() % n : 0u; };

  vl_simulator<Device> sim;
  uint64_t ticks = 0;
  sim->start = 0;
  sim->rec_valid = 0;
  sim->st_ready = 0;
  sim->ack_valid = 0;
  sim->out_ready = 0;
  sim->producer_done = 0;
  ticks = sim.reset(ticks);

  uint64_t errors = 0, coherence_violations = 0, total_records = 0, total_writes = 0, cycles = 0;
  for (int pass = 0; pass < passes; ++pass) {
    const int N = 1 + (int)rnd(pass % 4 == 0 ? 3 : 60);
    const bool full = rnd(5) == 0;
    const uint64_t pa = 0x100000 + 4 * rnd(4096);
    const uint64_t va = rnd(4) == 0 ? 0 : 0x400000 + 4 * rnd(4096);
    const uint64_t ma = 0x800000 + 4 * rnd(64);
    const bool stipple = rnd(2);
    const uint32_t srun = rng();
    std::vector<Rec> recs(N);
    for (auto &r : recs) {
      for (auto &w : r.prim) {
        w = rng();
      }
      for (auto &w : r.vary) {
        w = rng();
      }
      r.bbox = ((uint64_t)rng() << 32) | rng();
    }
    // Which records write each line (for the coherence check).
    std::map<uint64_t, std::set<int>> line_writers;
    std::vector<std::set<uint64_t>> rec_lines(N);
    std::map<uint64_t, uint32_t> expect;
    for (int i = 0; i < N; ++i) {
      std::vector<std::pair<uint64_t, uint32_t>> ws;
      record_words(recs[i], i, pa, va, full, ws);
      for (auto &w : ws) {
        line_writers[w.first / LINE].insert(i);
        rec_lines[i].insert(w.first / LINE);
        expect[w.first] = w.second;
      }
    }
    expect[ma] = (uint32_t)N;
    if (stipple) {
      expect[ma + 12] = srun;
    }

    sim->prim_addr = (uint32_t)pa;
    sim->vary_addr = (uint32_t)va;
    sim->meta_addr = (uint32_t)ma;
    sim->stipple_strip = stipple;
    sim->stipple_run = srun;
    sim->full_record = full;
    sim->start = 1;
    sim->eval();
    ticks = sim.step(ticks, 2);
    sim->start = 0;

    std::map<uint64_t, uint32_t> mem;   // word address -> value
    std::vector<int> outstanding(N, 0); // writes issued, not performed, per record
    std::vector<int> issued(N, 0);
    std::deque<Write> inflight;
    std::deque<Write> landing; // early-ack mode: acknowledged, not yet performed
    auto land = [&](const Write &w) {
      for (int b = 0; b < LINE; b += 4) {
        if ((w.byteen >> b) & 0xf) {
          uint32_t v;
          std::memcpy(&v, w.data + b, 4);
          mem[w.line * LINE + b] = v;
        }
      }
      if (w.rec >= 0) {
        --outstanding[w.rec];
      }
    };
    int fed = 0, popped = 0;
    bool done_sent = false;
    uint64_t pass_cycles = 0;
    while (pass_cycles < 200000) {
      // drive
      const bool offer = fed < N && rnd(4) != 0;
      sim->rec_valid = offer;
      if (fed < N) {
        for (int k = 0; k < PRIM_WORDS; ++k) {
          sim->rec_prim[k] = recs[fed].prim[k];
        }
        for (int k = 0; k < VARY_WORDS; ++k) {
          sim->rec_vary[k] = recs[fed].vary[k];
        }
        sim->rec_bbox = recs[fed].bbox;
      }
      sim->producer_done = (fed == N);
      sim->st_ready = rnd(4) != 0;
      sim->out_ready = rnd(3) != 0;
      // perform the oldest due write (out of order: any due one, picked at random)
      sim->ack_valid = 0;
      int due = -1;
      for (size_t i = 0; i < inflight.size(); ++i) {
        if (inflight[i].due <= pass_cycles && (due < 0 || rnd(2))) {
          due = (int)i;
        }
      }
      Write performed{};
      if (due >= 0) {
        performed = inflight[due];
        inflight.erase(inflight.begin() + due);
        sim->ack_valid = 1;
        sim->ack_tag = performed.tag;
      }
      sim->eval();

      if (due >= 0) { // the write lands in memory as it is acknowledged (early-ack mode: later)
        if (early_ack) {
          performed.due = pass_cycles + 1 + rnd(200);
          landing.push_back(performed);
        } else {
          land(performed);
        }
      }
      for (size_t i = 0; i < landing.size();) {
        if (landing[i].due <= pass_cycles) {
          land(landing[i]);
          landing.erase(landing.begin() + i);
        } else {
          ++i;
        }
      }
      if (offer && sim->rec_ready) {
        ++fed;
      }
      if (sim->st_valid && sim->st_ready) {
        Write w{};
        w.line = sim->st_addr;
        for (int i = 0; i < LINE / 4; ++i) {
          std::memcpy(w.data + 4 * i, &sim->st_data[i], 4);
        }
        w.byteen = sim->st_byteen;
        w.tag = sim->st_tag;
        w.due = early_ack ? pass_cycles + 1 : pass_cycles + 1 + rnd(rnd(8) == 0 ? 200 : 30);
        w.rec = -1;
        const bool meta = (w.tag >> 5) & 1;
        if (!meta) {
          const int slot = (w.tag >> 3) & 3;
          // the record being packed is the newest one of that slot
          int r = -1;
          for (int i = fed - 1; i >= 0; --i) {
            if ((i & 3) == slot) {
              r = i;
              break;
            }
          }
          if (r >= 0) {
            ++outstanding[r];
            ++issued[r];
            w.rec = r;
          }
        }
        inflight.push_back(w);
        ++total_writes;
      }
      if (sim->out_valid && sim->out_ready) {
        const uint32_t pid = sim->out_pid;
        if ((int)pid != popped) {
          if (errors++ < 10) {
            std::printf("pass %d: record %u out of order (expected %d)\n", pass, pid, popped);
          }
        } else {
          bool ok = sim->out_bbox == recs[pid].bbox;
          for (int k = 0; k < HEAD_WORDS; ++k) {
            ok = ok && sim->out_head[k] == recs[pid].prim[k];
          }
          if (!ok && errors++ < 10) {
            std::printf("pass %d: record %u head/bbox mismatch\n", pass, pid);
          }
          // coherence: every line of record pid is final
          for (uint64_t ln : rec_lines[pid]) {
            for (int q : line_writers[ln]) {
              const bool written = q < fed && outstanding[q] == 0 && issued[q] == (int)rec_lines[q].size();
              if (!written) {
                if (coherence_violations++ < 10 || verbose) {
                  std::printf("pass %d: COHERENCE record %u released while line 0x%llx still awaits record %d's write\n",
                              pass, pid, (unsigned long long)(ln * LINE), q);
                }
              }
            }
          }
        }
        ++popped;
      }
      const bool pass_done = sim->pass_done;
      ticks = sim.step(ticks, 2);
      ++cycles;
      ++pass_cycles;
      if (pass_done && inflight.empty()) {
        while (!landing.empty()) {
          land(landing.front());
          landing.pop_front();
        }
        done_sent = true;
        break;
      }
    }
    if (!done_sent) {
      std::printf("pass %d: TIMEOUT (%d of %d records fed, %d taken)\n", pass, fed, N, popped);
      return 1;
    }
    if (popped != N && errors++ < 10) {
      std::printf("pass %d: %d of %d records taken\n", pass, popped, N);
    }
    // memory image
    for (auto &e : expect) {
      auto it = mem.find(e.first);
      if (it == mem.end() || it->second != e.second) {
        if (errors++ < 10) {
          std::printf("pass %d: word 0x%llx expected %08x got %s\n", pass, (unsigned long long)e.first, e.second,
                      it == mem.end() ? "(unwritten)" : "a different value");
        }
      }
    }
    for (auto &m : mem) {
      if (!expect.count(m.first) && errors++ < 10) {
        std::printf("pass %d: stray write to 0x%llx\n", pass, (unsigned long long)m.first);
      }
    }
    total_records += N;
    sim->producer_done = 0;
    sim->rec_valid = 0;
  }
  std::printf("raster_geom_writer: %d passes, %lu records, %lu line writes, %lu cycles\n", passes,
              (unsigned long)total_records, (unsigned long)total_writes, (unsigned long)cycles);
  if (coherence_violations) {
    std::printf("  %lu coherence violations\n", (unsigned long)coherence_violations);
  }
  if (errors || coherence_violations) {
    std::printf("FAILED\n");
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
