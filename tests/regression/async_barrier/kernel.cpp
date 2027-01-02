#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <stdint.h>
#include <math.h>
#include "common.h"

#ifdef VX_CFG_EXT_DXA_ENABLE
#include <vx_dxa.h>
#if VX_CFG_TCU_UMMA_ENABLED
#include <vx_umma.h>
#endif

// DXA descriptor slot (programmed by host).
constexpr uint32_t kDescSrc = 0;
#endif

static inline uint32_t xor_0_to_n(uint32_t n) {
  switch (n & 3) {
  case 0: return n;
  case 1: return 1;
  case 2: return n + 1;
  default: return 0;
  }
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto A_ptr = reinterpret_cast<TYPE*>(arg->A_addr);
  auto B_ptr = reinterpret_cast<TYPE*>(arg->B_addr);
  auto C_ptr = reinterpret_cast<TYPE*>(arg->C_addr);

  // Lay out local memory: local_A0, local_B0, then local_u32 (for fingerprint)
  auto lmem      = reinterpret_cast<TYPE*>(__local_mem());
  auto local_A0  = lmem;
  auto local_B0  = local_A0 + blockDim.x * blockDim.y;
  auto local_u32 = reinterpret_cast<uint32_t*>(local_B0 + blockDim.x * blockDim.y);

  size_t size      = arg->size;
  size_t tile_size = arg->tile_size;

  size_t g_row = blockIdx.x * blockDim.x + threadIdx.x;
  size_t g_col = blockIdx.y * blockDim.y + threadIdx.y;

  auto l_row = threadIdx.x;
  auto l_col = threadIdx.y;

  TYPE sum(0);
  TYPE local_acc(0);

  vortex::barrier bar1(1), bar2(2);

  uint32_t token_compute;

  for (size_t k = 0; k < size; k += tile_size) {
    if (k > 0) {
      bar1.wait(token_compute);
    }
    local_A0[l_row * tile_size + l_col] = A_ptr[g_row * size + (k + l_col)];
    local_B0[l_row * tile_size + l_col] = B_ptr[(k + l_row) * size + g_col];

    uint32_t token_load = bar1.arrive();

    TYPE my_val   = local_A0[l_row * tile_size + l_col];
    TYPE my_val_b = local_B0[l_row * tile_size + l_col];

    for (size_t iter = 0; iter < tile_size; ++iter) {
      my_val   = sqrt(my_val   * my_val   + 0.01f);
      my_val_b = sqrt(my_val_b * my_val_b + 0.01f);
    }
    local_acc += my_val + my_val_b;

    bar1.wait(token_load);

    for (size_t j = 0; j < tile_size; ++j) {
      sum += local_A0[l_row * tile_size + j] * local_B0[j * tile_size + l_col];
    }
    token_compute = bar1.arrive();
  }

  // Barrier-2 correctness check
  auto threads_per_block = blockDim.x * blockDim.y;
  auto l_tid = threadIdx.y * blockDim.x + threadIdx.x;
  local_u32[l_tid] = l_tid;
  bar2.arrive_and_wait();

  if (0 == l_tid) {
    uint32_t fingerprint = 0;
    for (uint32_t i = 0; i < threads_per_block; ++i) {
      fingerprint ^= local_u32[i];
    }
    local_u32[threads_per_block] = fingerprint;
  }

  bar2.arrive_and_wait();
  uint32_t expected_fp = xor_0_to_n(threads_per_block - 1);
  if (local_u32[threads_per_block] != expected_fp) {
    sum += TYPE(1);
  }

#ifdef VX_CFG_EXT_DXA_ENABLE
  // Barrier-3: an expect_tx transfer that completes before any warp arrives
  // must not complete a generation on its own. Warp 0 copies this block's
  // slice of A into local_A0 (free since the last bar2) and waits until it
  // lands; only then do the warps arrive. Their arrival must still see the
  // phase the previous generation left, and the tile must hold the slice.
  {
    vortex::barrier bar3(3);
    uint32_t phase_prev = bar3.arrive();
    bar3.wait(phase_prev);

    uint32_t slice = (blockIdx.y * gridDim.x + blockIdx.x) * threads_per_block;
    if (get_sub_group_id() == 0) {
      bar3.expect_tx(1);
      vx_dxa_issue_1d_wg(kDescSrc, bar3.id(), local_A0, slice);
      volatile TYPE* tile = local_A0;
      for (uint32_t i = 0; i < threads_per_block; ++i) {
        while (tile[i] != A_ptr[slice + i]) {}
      }
      // let the completion event reach the barrier after the data
      for (volatile uint32_t i = 0; i < 64; ++i) {}
    }
    bar2.arrive_and_wait();

    uint32_t phase = bar3.arrive();
    bar3.wait(phase);
    if (phase != (phase_prev ^ 1) || local_A0[l_tid] != A_ptr[slice + l_tid]) {
      sum += TYPE(1);
    }
  }
  // Barrier-4: warp 0's arrive.expect_tx is one of every warp's arrivals,
  // the last one in round 0 and the first in round 1. Either way the
  // generation completes once, with the copy.
  {
    vortex::barrier bar4(4);
    uint32_t phase_prev = bar4.arrive();
    bar4.wait(phase_prev);
#if VX_CFG_TCU_UMMA_ENABLED
    // The commit marker arrives once in addition to all the warps.
    const uint32_t participants = get_num_sub_groups() + 1;
    bar4 = vortex::barrier(4, participants);
#endif

    uint32_t slice = (blockIdx.y * gridDim.x + blockIdx.x) * threads_per_block;
    bool is_copier = (get_sub_group_id() == 0);
    for (uint32_t round = 0; round < 2; ++round) {
      TYPE* tile = (round == 0) ? local_A0 : local_B0;
      bool is_early = (is_copier == (round == 1));
      uint32_t phase = 0;
      // a generation that completed before its copy would leave this value
      tile[l_tid] = TYPE(-1);
      bar2.arrive_and_wait();
      for (uint32_t turn = 0; turn < 2; ++turn) {
        if (is_early == (turn == 0)) {
          if (is_copier) {
            phase = bar4.arrive_expect_tx(1);
            // the other warps, released early, would read the tile first
            for (volatile uint32_t i = 0; i < 64; ++i) {}
            vx_dxa_issue_1d_wg(kDescSrc, bar4.id(), tile, slice);
          } else {
            phase = bar4.arrive();
          }
        }
        if (turn == 0) {
#if VX_CFG_TCU_UMMA_ENABLED
          if (is_copier)
            vortex::umma::commit(bar4.id(), participants);
#endif
          bar2.arrive_and_wait();
        }
      }
      bar4.wait(phase);
      if (phase != (phase_prev ^ 1 ^ round) || tile[l_tid] != A_ptr[slice + l_tid]) {
        sum += TYPE(1);
      }
    }
  }
#endif

  C_ptr[g_row * size + g_col] = sum + local_acc - local_acc;
}
