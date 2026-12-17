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

// VX_ipdom_stack occupancy: a pop whose entry is still on its then-path
// (q_idx == 0) only switches the entry to its else-path, so the stack keeps
// its size and a full stack stays full; the second pop of the entry removes it.
// A clear empties the stack of its warp only.

#include "VVX_ipdom_stack.h"
#include "vl_simulator.h"
#include <iostream>

#define ADDRW ((DEPTH > 1) ? (32 - __builtin_clz(DEPTH - 1)) : 1)

#define CHECK(x)                                                  \
  do {                                                            \
    if (x) {                                                      \
      break;                                                      \
    }                                                             \
    std::cout << "FAILED: " << #x << " (line " << __LINE__ << ")" \
              << std::endl;                                       \
    std::abort();                                                 \
  } while (false)

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

using Device = VVX_ipdom_stack;

static vl_simulator<Device> *sim;

static void idle(uint32_t wid) {
  (*sim)->wid = wid;
  (*sim)->push = 0;
  (*sim)->pop = 0;
  (*sim)->clear = 0;
}

static void cycle() {
  timestamp = sim->step(timestamp, 2);
}

static void push(uint32_t wid, uint32_t value) {
  idle(wid);
  (*sim)->push = 1;
  (*sim)->d_val = value;
  cycle();
  idle(wid);
}

// Pops the entry at rd_ptr and returns its q_idx, as VX_split_join consumes it
// in the pop cycle.
static uint32_t pop(uint32_t wid, uint32_t rd_ptr) {
  idle(wid);
  (*sim)->rd_ptr = rd_ptr;
  (*sim)->pop = 1;
  (*sim)->eval();
  uint32_t q_idx = (*sim)->q_idx;
  cycle();
  idle(wid);
  return q_idx;
}

static uint32_t wr_ptr(uint32_t wid) {
  (*sim)->eval();
  return ((*sim)->wr_ptr >> (wid * ADDRW)) & ((1u << ADDRW) - 1);
}

static uint32_t full(uint32_t wid) {
  idle(wid);
  (*sim)->eval();
  return (*sim)->full;
}

static uint32_t empty(uint32_t wid) {
  idle(wid);
  (*sim)->eval();
  return (*sim)->empty;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  vl_simulator<Device> device;
  sim = &device;
  idle(0);
  (*sim)->rd_ptr = 0;
  timestamp = device.reset(0);

  // Fill warp 0's stack.
  for (uint32_t i = 0; i < DEPTH; ++i) {
    CHECK(full(0) == 0);
    push(0, 0x10 + i);
    CHECK(empty(0) == 0);
  }
  CHECK(full(0) == 1);
  CHECK(full(1) == 0);
  CHECK(empty(1) == 1);

  // Unwind from the top: each entry is popped twice, first to its else-path,
  // then off the stack.
  for (uint32_t top = DEPTH; top-- > 0;) {
    CHECK(pop(0, top) == 0);
    CHECK(full(0) == (top == DEPTH - 1));
    CHECK(empty(0) == 0);
    CHECK(pop(0, top) == 1);
    CHECK(full(0) == 0);
    CHECK(empty(0) == (top == 0));
  }

  // Refill: the stack is usable again after the unwind.
  for (uint32_t i = 0; i < DEPTH; ++i) {
    push(0, 0x20 + i);
  }
  CHECK(full(0) == 1);
  CHECK(pop(0, DEPTH - 1) == 0);
  CHECK(full(0) == 1);

  // Clear warp 0 while its stack is full: it is usable at full depth again and
  // warp 1 keeps its entry.
  push(1, 0x30);
  (*sim)->clear = 1 << 0;
  cycle();
  idle(0);
  CHECK(empty(0) == 1);
  CHECK(full(0) == 0);
  CHECK(empty(1) == 0);
  for (uint32_t i = 0; i < DEPTH; ++i) {
    CHECK(full(0) == 0);
    push(0, 0x40 + i);
  }
  CHECK(full(0) == 1);
  CHECK(pop(1, 0) == 0);
  CHECK(pop(1, 0) == 1);
  CHECK(empty(1) == 1);

  // An idle warp holds its clear while another warp runs (the scheduler clears
  // inactive warps): warp 0 loses its entry, warp 1 keeps its pointer and entries.
  (*sim)->clear = 1 << 0;
  cycle();
  idle(0);
  push(0, 0x50);
  CHECK(wr_ptr(0) == 1);
  idle(1);
  (*sim)->clear = 1 << 0;
  (*sim)->push = 1;
  (*sim)->d_val = 0x60;
  cycle();
  (*sim)->d_val = 0x61;
  cycle();
  (*sim)->push = 0;
  (*sim)->pop = 1;
  (*sim)->rd_ptr = 1;
  (*sim)->eval();
  CHECK((*sim)->q_idx == 0 && (*sim)->q_val == 0x61);
  cycle();
  idle(0);
  CHECK(wr_ptr(0) == 0);
  CHECK(empty(0) == 1);
  CHECK(wr_ptr(1) == 2);
  CHECK(pop(1, 1) == 1);
  idle(1);
  (*sim)->rd_ptr = 0;
  (*sim)->pop = 1;
  (*sim)->eval();
  CHECK((*sim)->q_idx == 0 && (*sim)->q_val == 0x60);
  cycle();
  idle(1);
  CHECK(wr_ptr(1) == 1);

  std::cout << "PASSED!" << std::endl;
  return 0;
}
