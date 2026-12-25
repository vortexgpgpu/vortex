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

#include "common.h"
#include <vx_intrinsics.h>
#include <vx_spawn2.h>

static void check_split_load(kernel_arg_t* __UNIFORM__ arg, uint32_t gid,
                             uint32_t lane, uint32_t lanes) {
  auto src = reinterpret_cast<const volatile uint32_t*>(arg->junk_addr);
  uint32_t diff = src[gid] ^ gid;
  __syncthreads();

  // The first LSU packet misses while the later packets hit the warmed lines.
  const bool cold = lane < lanes / 4;
  const uint32_t stride = gridDim.x * blockDim.x * BAR_TEST_LINE_WORDS;
  uint32_t cold_index = arg->noise_words / 2 + gid * BAR_TEST_LINE_WORDS;
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    const uint32_t index = cold ? cold_index : gid;
    const uint32_t value = src[index];
    __syncthreads();
    diff |= value ^ index;
    cold_index += stride;
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[gid] = diff ? 2u : 0;
}

// Ports of a banked D-cache hold stores behind requests to a stalled bank
// while another LSU block reads the stored words. The bank select is the
// line address modulo the banks (no bank hash, physical = virtual), so in a
// 2 KiB-aligned region of each round the line at offset 0 and every line a
// multiple of 2 KiB further fall in one bank, and the lines at 128 and 256 in
// two others.
// Warps 2 and up miss one cold line of the first bank per lane, more lines
// than its miss station holds, which then refuses requests until its fills
// return. Warp 0 waits, stores to the first bank and then to the second,
// each lane's two stores on its own port, so the second store waits behind
// the first. Warps 0 and 1 then meet at a barrier of their own, and warp 1,
// on the other LSU block, loads the words of the second store. The streaming
// warps have no part in that barrier and none of their reads is on its LSU
// blocks. The lanes of a warp take the same path throughout.
static void check_bank_stall(kernel_arg_t* __UNIFORM__ arg, uint32_t warp, uint32_t lane,
                             uint32_t gid) {
  const uint32_t lanes = blockDim.x / get_num_sub_groups();
  const uint32_t stream_lines = (get_num_sub_groups() - 2) * lanes;
  const uintptr_t round_size = (1 + stream_lines) * 2048u;
  const uintptr_t base = (uintptr_t(arg->buf_addr) + gridDim.x * blockDim.x * 8 + 2047u) & ~uintptr_t(2047);
  const int pair_bar = (1 << 8) + get_local_group_id();
  // a word of each line per group of four lanes, as each D-cache channel
  // takes four lanes; the upper sixteen lanes store to the line at 256
  const uint32_t offset = ((lane / 4) % 4) * 32 + (lane % 4) * 4;
  uint32_t stale = 0;
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    const uintptr_t region = base + r * round_size;
    auto stalled = reinterpret_cast<volatile uint32_t*>(region + offset);
    auto word = reinterpret_cast<volatile uint32_t*>(region + 128u * (1 + lane / 16) + offset);
    const uint32_t expected = (0xa5000000u ^ (r << 8)) + lane;
    __syncthreads();
    if (warp >= 2) {
      const uint32_t line = 1 + (warp - 2) * lanes + lane;
      (void)*reinterpret_cast<volatile uint32_t*>(region + line * 2048u);
    } else {
      if (warp == 0) {
        uint32_t delay = (r % arg->delay_sweep) * arg->delay_step;
        __asm__ volatile(
          "beqz %[n], 2f\n\t"
          "1:\n\t"
          "addi %[n], %[n], -1\n\t"
          "bnez %[n], 1b\n\t"
          "2:\n\t"
          : [n] "+r"(delay) : : "memory");
        *stalled = r;
        *word = expected;
      }
      vx_barrier(pair_bar, 2);
      if (warp == 1) {
        stale += *word != expected;
      }
    }
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[gid] = stale;
}

// Odd CTAs stream unrelated reads while the even CTAs exchange both shared
// and global words.
static void check_stress(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t T = blockDim.x;
  const uint32_t t = threadIdx.x;
  const uint32_t W = get_num_sub_groups();
  const uint32_t warp = get_sub_group_id();
  const uint32_t gid = blockIdx.x * T + t;
  const uint32_t lanes = T / W;

  if (arg->mode == 4) {
    check_split_load(arg, gid, t % lanes, lanes);
    return;
  }

  if (arg->mode == 6) {
    check_bank_stall(arg, warp, t % lanes, gid);
    return;
  }

  if (arg->mode == 7) {
    // Warp w issues on slice w % ISSUE_WIDTH. With four slices, the warps on
    // slices 0 and 1 exchange words across a barrier of their own, partner
    // warp on the other LSU block, while the warps on slices 2 and 3 read cold
    // lines without a pause until the exchange is done. The two halves share
    // no LSU block, so only a barrier that waits for other blocks' requests at
    // the D-cache ports can be held by the reads.
    auto buf = reinterpret_cast<volatile uint32_t *>(arg->buf_addr) + blockIdx.x * T;
    auto done = buf + 2 * lanes;  // a word of warp 2, which does not exchange
    uint32_t stale = 0;
    if (warp & 2) {
      auto src = reinterpret_cast<const volatile uint32_t *>(arg->junk_addr);
      uint32_t i = gid * BAR_TEST_LINE_WORDS;
      uint32_t acc = 0;
      while (*done == 0) {
        for (uint32_t u = 0; u < 8; ++u) {
          acc += src[i % arg->noise_words];
          i += (T + 1) * BAR_TEST_LINE_WORDS;
        }
      }
      stale = (acc == 0xffffffffu) ? 1u : 0u;  // keeps the reads; never true
    } else {
      const uint32_t nw = W / 2;
      for (uint32_t r = 1; r <= arg->rounds; ++r) {
        buf[t] = r;
        vx_barrier(get_local_group_id(), nw);
        stale += (buf[t ^ lanes] != r) ? 1u : 0u;
        vx_barrier(get_local_group_id(), nw);
      }
      if (t == 0) {
        *done = 1;
      }
    }
    reinterpret_cast<uint32_t *>(arg->err_addr)[gid] = stale;
    return;
  }

  if (arg->mode == 5 && !(blockIdx.x & 1)) {
    // Put a second store behind the first on one port. The reader uses
    // the other LSU block and has no stores of its own to drain.
    auto buf = reinterpret_cast<volatile uint32_t *>(arg->buf_addr) + blockIdx.x * T;
    uint32_t stale = 0;
    for (uint32_t r = 0; r < arg->rounds; ++r) {
      const uint32_t expected = 0x5a000000u ^ r;
      if (warp == 0) {
        buf[t + lanes] = r;
        buf[t] = expected;
      }
      __syncthreads();
      if (warp == 1) {
        stale += buf[t - lanes] != expected;
      }
      __syncthreads();
    }
    reinterpret_cast<uint32_t *>(arg->err_addr)[gid] = stale;
    return;
  }

  if (blockIdx.x & 1) {
    // Leave the reader port clear while the writer competes for the shared bank.
    if (arg->mode == 5 && (warp & 1)) {
      return;
    }
    auto src = reinterpret_cast<const volatile uint32_t*>(arg->junk_addr);
    uint32_t acc = 0;
    uint32_t i = gid * BAR_TEST_LINE_WORDS;
    for (uint32_t n = 0; n < arg->noise_loads; ++n) {
      acc += src[i % arg->noise_words];
      i += (T + 1) * BAR_TEST_LINE_WORDS;
    }
    reinterpret_cast<uint32_t*>(arg->err_addr)[gid] = acc;
    return;
  }

  auto smem = reinterpret_cast<volatile uint32_t*>(__local_mem());
  auto gmem = reinterpret_cast<volatile uint32_t*>(arg->buf_addr) + blockIdx.x * T;
  uint32_t err = 0;
  for (uint32_t r = 0; r < arg->rounds; ++r) {
    uint32_t delay = ((r + warp) % arg->delay_sweep) * arg->delay_step;
    __asm__ volatile(
      "beqz %[n], 2f\n\t"
      "1:\n\t"
      "addi %[n], %[n], -1\n\t"
      "bnez %[n], 1b\n\t"
      "2:\n\t"
      : [n] "+r"(delay) : : "memory");
    const uint32_t v = (r << 24) ^ (blockIdx.x << 12) ^ t;
    smem[t] = v;
    gmem[t] = ~v;
    __syncthreads();
    const uint32_t o = (t + lanes * (1 + r % (W - 1))) % T;
    const uint32_t w = (r << 24) ^ (blockIdx.x << 12) ^ o;
    if (smem[o] != w) {
      err |= 1u;
    }
    if (gmem[o] != ~w) {
      err |= 2u;
    }
    __syncthreads();
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[gid] = err;
}

// Every round each thread stores its round number, the CTA meets at a barrier,
// and each thread loads the word its lane stored in the neighbouring warp. Warp
// w issues on slice w % ISSUE_WIDTH, so with two LSU blocks that warp is on the
// other one. A load that sees an older round read past a store the barrier
// should have ordered before it.
// Stores to other lines ahead of the exchange (junk) keep the memory path busy
// when the barrier is reached.
// Mode 1 is the barrier exchange with the backlog on one side: only the even
// warps (one LSU block) store ahead of the exchange, 1 KiB apart from their
// exchange line so every store queues for the same data-cache bank, while the
// odd warps that read their words after the barrier find their own port idle.
// Mode 2 is a gather in workgroup memory with stores waiting at the local
// memory's inputs. The first half of the CTA meets at a barrier of its own:
// every lane of a warp stores the warp's word, which takes the local memory a
// pass per lane, so the stores reaching the barrier together wait for the one
// write engine, and after the barrier the first lanes of warp 0 read the word
// of every warp of the half. Meanwhile the other half keeps reading workgroup
// memory, so the read engine is busy when a store waits: the barrier must not
// let warp 0's read be taken ahead of a store still waiting at an input.
// The arrivals each warp of mode 2 makes at its barrier, the last one
// blocking: a barrier counts arrivals, not warps.
#ifndef BAR_VIS_ARRIVALS
#define BAR_VIS_ARRIVALS 1
#endif

static void meet(uint32_t nw) {
  for (uint32_t i = 1; i < BAR_VIS_ARRIVALS; ++i)
    vx_barrier_arrive(get_local_group_id(), BAR_VIS_ARRIVALS * nw);
  vx_barrier(get_local_group_id(), BAR_VIS_ARRIVALS * nw);
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  if (arg->mode >= 3) {
    check_stress(arg);
    return;
  }
  if (arg->mode == 2) {
    const uint32_t tid = threadIdx.x, T = blockDim.x, W = (uint32_t)vx_num_threads();
    const uint32_t warp = tid / W, NW = T / W / 2;
    auto buf = reinterpret_cast<volatile uint32_t*>(__local_mem());
    volatile uint32_t* done = buf + NW;
    volatile uint32_t* noise = buf + 2 * NW;   // T words
    uint32_t stale = 0;
    if (warp < NW) {
      for (uint32_t r = 1; r <= arg->rounds; ++r) {
        buf[warp] = r + warp;
        meet(NW);
        if (tid < NW)
          stale += (buf[tid] != r + tid) ? 1u : 0u;
        meet(NW);
      }
      if (tid == 0)
        *done = arg->rounds;
    } else {
      uint32_t sink = 0;
      while (*done != arg->rounds) {
        for (uint32_t u = 0; u < 8; ++u)
          sink += noise[(tid + u * W) % T];
      }
      stale = (sink == 0xffffffffu) ? 1u : 0u;  // keeps the reads; never true
    }
    reinterpret_cast<uint32_t*>(arg->err_addr)[blockIdx.x * T + tid] = stale;
    return;
  }
  const uint32_t tid = threadIdx.x, T = blockDim.x;
  uint32_t* buf = arg->shared ? reinterpret_cast<uint32_t*>(__local_mem())
                              : reinterpret_cast<uint32_t*>(arg->buf_addr) + blockIdx.x * 2 * T;
  const uint32_t W = (uint32_t)vx_num_threads();
  const uint32_t peer = tid ^ W;
  const bool writer = ((tid / W) & 1u) == 0;
  auto junk = reinterpret_cast<volatile uint32_t*>(arg->junk_addr);
  uint32_t stale = 0;
  for (uint32_t r = 1; r <= arg->rounds; ++r) {
    if (arg->mode == 1) {
      if (writer) {
        // Past every CTA's exchange words, in whole KiB.
        const uintptr_t past = (gridDim.x * 2 * T * 4 + 1023u) & ~uintptr_t(1023);
        const uintptr_t line = reinterpret_cast<uintptr_t>(&buf[tid]) & ~uintptr_t(63);
        for (uint32_t j = 0; j < arg->junk; ++j) {
          *reinterpret_cast<volatile uint32_t*>(line + past + 1024u * j) = r + j;
        }
      }
    } else {
      for (uint32_t j = 0; j < arg->junk; ++j) {
        junk[((blockIdx.x * T + tid) * arg->junk + j) * 16u] = r + j;
      }
    }
    buf[tid] = r;
    __syncthreads();
    stale += (buf[peer] != r) ? 1u : 0u;
    __syncthreads();
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[blockIdx.x * T + tid] = stale;
}
