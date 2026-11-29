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

// VX_cache_init against VX_cache_init_ref (VX_cache_init_eq_top.sv): every
// output compared in every cycle, under phases of many tokens, few tokens
// and plain requests. The run also reports how often the reference answered
// with one token or several left, so a run that never reaches the end of the
// answers does not pass silently.

#include "VVX_cache_init_eq_top.h"
#include "vl_simulator.h"

#include <cstdio>
#include <cstdlib>

#ifndef NR
#define NR 4
#endif

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    size_t cycles = 1000000;
    if (argc > 1) {
        long v = std::strtol(argv[1], nullptr, 10);
        if (v > 0) cycles = static_cast<size_t>(v);
    }
    vl_simulator<VVX_cache_init_eq_top> sim;
    sim->phase = 0;
    uint64_t ticks = sim.reset(0);

    size_t differ = 0, responding = 0, last_one = 0, several = 0, states[8] = {0};
    for (size_t c = 0; c < cycles; ++c) {
        sim->phase = (c / 512) % 3;
        sim->clk = 0;
        sim->eval();
        if (sim->differ) {
            if (differ < 16) printf("DIFFERS cycle %zu (state %d)\n", c, int(sim->state_ref));
            ++differ;
        }
        responding += sim->responding;
        last_one   += sim->responding && sim->npending == 1;
        several    += sim->responding && sim->npending > 1;
        ++states[sim->state_ref & 7];
        ticks = sim.step(ticks, 2);
    }
    for (int i = 0; i < 8; ++i) {
        if (states[i]) printf("state %d: %zu cycles\n", i, states[i]);
    }
    const bool covered = responding && last_one && (NR == 1 || several);
    const bool bad = differ || !covered;
    printf("cache_init_eq NR=%d: cycles=%zu responding=%zu (one left %zu, several %zu) differ=%zu%s\n%s\n",
           NR, cycles, responding, last_one, several, differ, covered ? "" : " NOT COVERED",
           bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
