#include <vx_spawn2.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

#include "common.h"

// SGEMM staged by DXA through a ring of two shared-memory stages, as a TMA
// pipeline is: a stage's full barrier completes on the copying warp's one
// arrival and the stage's two copies; its empty barrier on every warp's
// arrival, which does not block. Only the copying warp waits on empty, before
// it restages the buffer.

// DXA descriptor slots (programmed by host in main.cpp).
constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;

// shA: [tile_size x chunk_k], row-major; shB: [chunk_k x tile_size], row-major.
static inline void gemm_accumulate(TYPE& sum, const TYPE* shA, const TYPE* shB, size_t tile_size,
                                   size_t chunk_k, size_t l_row, size_t l_col) {
  const TYPE* a_row = &shA[l_row * chunk_k];
  for (size_t k = 0; k < chunk_k; ++k) {
    sum += a_row[k] * shB[k * tile_size + l_col];
  }
}

// Stages one buffer: registers its two copies on the full barrier, arrives, and
// issues them.
static inline void stage_tiles(vortex::barrier& full, TYPE* shA, TYPE* shB, uint32_t k,
                               uint32_t row_base, uint32_t col_base) {
#ifdef VX_CFG_BAR_ARRIVE_TX_ENABLE
  full.arrive_expect_tx(2);
#else
  full.expect_tx(2);
  full.arrive();
#endif
  vx_dxa_issue_2d_wg(kDescA, full.id(), shA, k, row_base);
  vx_dxa_issue_2d_wg(kDescB, full.id(), shB, col_base, k);
}

__kernel void kernel_main(kernel_arg_t* arg) {
  auto C = reinterpret_cast<TYPE*>(arg->C_addr);

  const size_t size      = arg->size;
  const size_t tile_size = arg->tile_size;
  const size_t chunk_k   = arg->chunk_k;

  const size_t row_base = blockIdx.x * tile_size;
  const size_t col_base = blockIdx.y * tile_size;
  const size_t l_row    = threadIdx.x;
  const size_t l_col    = threadIdx.y;

  TYPE sum(0);

  const size_t tile_elems  = tile_size * chunk_k;
  const size_t stage_elems = 2 * tile_elems;
  auto shmem = reinterpret_cast<TYPE*>(__local_mem());
  TYPE* shA[2] = { shmem, shmem + stage_elems };
  TYPE* shB[2] = { shmem + tile_elems, shmem + stage_elems + tile_elems };

  // Sub-group rank is stable across CTA recycling; global warp_id is not.
  const bool is_dxa_warp = (get_sub_group_id() == 0);
  const uint32_t num_warps = get_num_sub_groups();
  vortex::barrier full[2]  = { vortex::barrier(0, 1), vortex::barrier(1, 1) };
  vortex::barrier empty[2] = { vortex::barrier(2, num_warps), vortex::barrier(3, num_warps) };

  // A barrier keeps its phase from the CTA that last used its slot: one
  // all-warp round per barrier gives every warp the phase it starts from.
  uint32_t full_phase[2], empty_phase[2];
  for (uint32_t s = 0; s < 2; ++s) {
    full_phase[s]  = vx_barrier_arrive(full[s].id(), num_warps);
    empty_phase[s] = empty[s].arrive();
  }
  for (uint32_t s = 0; s < 2; ++s) {
    full[s].wait(full_phase[s]);
    empty[s].wait(empty_phase[s]);
    full_phase[s]  ^= 1u;
    empty_phase[s] ^= 1u;
  }

  const uint32_t num_chunks = size / chunk_k;
  if (is_dxa_warp) {
    for (uint32_t i = 0; i < 2 && i < num_chunks; ++i) {
      stage_tiles(full[i], shA[i], shB[i], i * chunk_k, row_base, col_base);
    }
  }

  for (uint32_t i = 0; i < num_chunks; ++i) {
    const uint32_t s   = i & 1u;
    const uint32_t gen = (i >> 1) & 1u;
    full[s].wait(full_phase[s] ^ gen);
    gemm_accumulate(sum, shA[s], shB[s], tile_size, chunk_k, l_row, l_col);
    empty[s].arrive();
    if (is_dxa_warp && (i + 2 < num_chunks)) {
      empty[s].wait(empty_phase[s] ^ gen);
      stage_tiles(full[s], shA[s], shB[s], (i + 2) * chunk_k, row_base, col_base);
    }
  }

  C[(row_base + l_row) * size + (col_base + l_col)] = sum;
}
