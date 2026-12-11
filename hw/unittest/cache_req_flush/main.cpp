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

// What a flush token owes one cache level (VX_cache_req_port), against the
// rule of docs/designs/cache_subsystem.md ("One rule at every level"), for
// every cache role {SHARED_LLC, WRITEBACK} and every fence operation:
//   - a level is above the point of coherence unless it is the shared LLC, and
//     every level is above it for a system-scope token;
//   - above it, an acquire walks, and a release walks a write-back level and
//     only quiesces a write-through one;
//   - an IO token drains at every level.
// Also: the token never reaches the banks, and the pending bit a quiesce
// without a walk loads (pending_owed) leaves out exactly the tokens owing a
// walk. A plain request is no token.

#include "VVX_cache_req_flush_top.h"
#include "vl_simulator.h"

#include <cstdint>
#include <cstdio>

enum { ACQ = 1,
       REL = 2,
       SYS = 4,
       IO = 8 };

static int errors = 0;

static void check(const char *what, int role, int valid, int is_flush, int op, int got, int want) {
  if (got == want)
    return;
  if (errors < 32) {
    printf("MISMATCH %s: SHARED_LLC=%d WRITEBACK=%d valid=%d flush=%d op=%s%s%s%s got %d want %d\n", what,
           role / 2, role % 2, valid, is_flush, (op & ACQ) ? "acq " : "", (op & REL) ? "rel " : "",
           (op & SYS) ? "sys " : "", (op & IO) ? "io" : "", got, want);
  }
  ++errors;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_cache_req_flush_top> sim;
  sim->in_valid = 0;
  sim->is_flush = 0;
  sim->op = 0;
  sim->pending_load = 0;
  sim->pending_owed = 0;
  sim->rsp_take = 0;
  uint64_t ticks = sim.reset(0);

  int walks = 0;
  for (int valid = 0; valid < 2; ++valid) {
    for (int is_flush = 0; is_flush < 2; ++is_flush) {
      for (int op = 0; op < 16; ++op) {
        for (int owed = 0; owed < 2; ++owed) {
          sim->in_valid = valid;
          sim->is_flush = is_flush;
          sim->op = is_flush ? op : 0;
          sim->pending_load = 1;
          sim->pending_owed = owed;
          sim->rsp_take = 0;
          sim->eval();

          const int fop = is_flush ? op : 0;
          const bool acq = fop & ACQ, rel = fop & REL, sys = fop & SYS, io = fop & IO;
          int want_walk[4];
          for (int role = 0; role < 4; ++role) {
            const bool shared_llc = role / 2, writeback = role % 2;
            const bool token = valid && is_flush;
            const bool above = !shared_llc || sys;
            const bool walk = token && above && (acq || (writeback && rel));
            const bool work = token && ((above && (acq || rel)) || io);
            want_walk[role] = walk;
            walks += walk;
            check("flush", role, valid, is_flush, fop, (sim->flush >> role) & 1, token);
            check("flush_walk", role, valid, is_flush, fop, (sim->flush_walk >> role) & 1, walk);
            check("flush_work", role, valid, is_flush, fop, (sim->flush_work >> role) & 1, work);
            if (token) {
              check("flush_op", role, valid, is_flush, fop, (sim->flush_op >> (4 * role)) & 0xf, fop);
              check("bank_valid", role, valid, is_flush, fop, (sim->bank_valid >> role) & 1, 0);
            }
          }

          // load the pending bits, then answer the token
          ticks = sim.step(ticks, 2);
          for (int role = 0; role < 4; ++role) {
            const bool token = valid && is_flush;
            check(owed ? "pending (quiesce)" : "pending", role, valid, is_flush, fop, (sim->pending >> role) & 1,
                  token && !(owed && want_walk[role]));
          }
          sim->pending_load = 0;
          sim->rsp_take = 1;
          ticks = sim.step(ticks, 2);
          for (int role = 0; role < 4; ++role) {
            check("pending (answered)", role, valid, is_flush, fop, (sim->pending >> role) & 1, 0);
          }
        }
      }
    }
  }

  if (walks == 0) {
    printf("FAILED: no token owed a walk\n");
    return 1;
  }
  if (errors != 0) {
    printf("FAILED: %d mismatches\n", errors);
    return 1;
  }
  printf("PASSED!\n");
  return 0;
}
