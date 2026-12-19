#include <vx_spawn2.h>
#include <vx_intrinsics.h>

#include "common.h"

#ifdef VX_CFG_EXT_DXA_ENABLE
#include <vx_dxa.h>
#include <vx_barrier.h>

// DXA descriptor slot (programmed by host).
constexpr uint32_t kDescSrc = 0;
#endif

// Element coords of tile `tile`'s origin: the flat tile index decomposed over
// the per-dimension grids, innermost first.
static void tile_coords(const kernel_arg_t *arg, uint32_t tile, uint32_t *coords) {
  uint32_t rem = tile;
  for (uint32_t d = 0; d < arg->ndim; ++d) {
    uint32_t grid_d = arg->grids[d];
    coords[d] = (rem % grid_d) * arg->tiles[d];
    rem /= grid_d;
  }
}

// Row-major index in the array of element `e` of the tile at `coords`.
static uint32_t global_index(const kernel_arg_t *arg, const uint32_t *coords, uint32_t e) {
  uint32_t gidx = 0, stride = 1, rem = e;
  for (uint32_t d = 0; d < arg->ndim; ++d) {
    gidx += (coords[d] + rem % arg->tiles[d]) * stride;
    rem /= arg->tiles[d];
    stride *= arg->sizes[d];
  }
  return gidx;
}

#ifdef VX_CFG_EXT_DXA_ENABLE
static void dxa_issue(uint32_t ndim, uint32_t bar_id, TYPE *tile, const uint32_t *coords) {
  switch (ndim) {
  case 1:
    vx_dxa_issue_1d_wg(kDescSrc, bar_id, tile, coords[0]);
    break;
  case 2:
    vx_dxa_issue_2d_wg(kDescSrc, bar_id, tile, coords[0], coords[1]);
    break;
  case 3:
    vx_dxa_issue_3d_wg(kDescSrc, bar_id, tile, coords[0], coords[1], coords[2]);
    break;
  case 4:
    vx_dxa_issue_4d_wg(kDescSrc, bar_id, tile, coords[0], coords[1], coords[2], coords[3]);
    break;
  case 5:
    vx_dxa_issue_5d_wg(kDescSrc, bar_id, tile, coords[0], coords[1], coords[2], coords[3], coords[4]);
    break;
  }
}
#endif

// -1: one tile per CTA, one thread per element. The tile is staged in shared
// memory (by the DXA, or by the LSU without it) and copied to dst for the host
// to check.
__kernel void kernel_main(kernel_arg_t* arg) {
  const uint32_t ndim = arg->ndim;
  uint32_t num_elems = 1;
  for (uint32_t d = 0; d < ndim; ++d) {
    num_elems *= arg->tiles[d];
  }

  uint32_t coords[DXA_MAX_DIMS] = {};
  tile_coords(arg, blockIdx.x, coords);

  auto shmem = reinterpret_cast<TYPE*>(__local_mem());
  const uint32_t tid = threadIdx.x;

#ifdef VX_CFG_EXT_DXA_ENABLE
  vortex::barrier bar(0);
  const bool is_dxa_warp = (get_sub_group_id() == 0);
  if (is_dxa_warp) {
    bar.expect_tx(1);  // Pre-register 1 pending DXA transaction
    dxa_issue(ndim, bar.id(), shmem, coords);
  }
  bar.arrive_and_wait();
#else
  auto src = reinterpret_cast<const TYPE*>(arg->src_addr);
  if (tid < num_elems) {
    shmem[tid] = src[global_index(arg, coords, tid)];
  }
  __syncthreads();
#endif

  if (tid < num_elems) {
    auto dst = reinterpret_cast<TYPE *>(arg->dst_addr);
    dst[global_index(arg, coords, tid)] = shmem[tid];
  }
}

#ifdef VX_CFG_EXT_DXA_ENABLE
// -m: the tile is copied twice, from the whole first warp and from its last
// thread alone. On an ALU narrower than the warp the second issue's descriptor
// WGATHER leaves every lower ALU packet unwritten. Both tiles go to dst for the
// host to check.
__kernel void masked_k(kernel_arg_t *arg) {
  const uint32_t ndim = arg->ndim;
  uint32_t num_elems = 1;
  for (uint32_t d = 0; d < ndim; ++d) {
    num_elems *= arg->tiles[d];
  }

  uint32_t coords[DXA_MAX_DIMS] = {};
  tile_coords(arg, blockIdx.x, coords);

  auto shmem = reinterpret_cast<TYPE *>(__local_mem());
  auto tile2 = shmem + num_elems;
  const uint32_t tid = threadIdx.x;
  const uint32_t nt = vx_num_threads();
  const uint32_t last_lane = ((num_elems < nt) ? num_elems : nt) - 1;

  vortex::barrier bar(0);
  const bool is_dxa_warp = (get_sub_group_id() == 0);
  if (is_dxa_warp) {
    bar.expect_tx(1);
    dxa_issue(ndim, bar.id(), shmem, coords);
  }
  bar.arrive_and_wait();
  if (is_dxa_warp) {
    bar.expect_tx(1);
    if (tid == last_lane) {
      dxa_issue(ndim, bar.id(), tile2, coords);
    }
  }
  bar.arrive_and_wait();

  if (tid < num_elems) {
    uint32_t total = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
      total *= arg->sizes[d];
    }
    const uint32_t gidx = global_index(arg, coords, tid);
    auto dst = reinterpret_cast<TYPE *>(arg->dst_addr);
    dst[gidx] = shmem[tid];
    dst[total + gidx] = tile2[tid];
  }
}

// The benchmark: a persistent one-warp CTA streams its share of the transfers
// through `buffers` shared-memory tiles, one barrier each, so that as many
// transfers are in flight. Each landed tile is checked before its buffer is
// refilled: every thread folds its share of the tile's checked words (one per
// sample_stride elements, at a slot that rotates with the sample and the
// transfer) into a position-weighted sum, sum += word * (2 * i + 1) over the
// CTA's sample sequence i, which the host recomputes. Any one wrong word
// changes the sum. The rank is a template parameter, so the loop keeps the
// tile origin in registers and issues with no call: a warp's instructions per
// tile, not the DXA, would otherwise set the rate.
template <uint32_t N>
static void bench_run(const kernel_arg_t *arg) {
  uint32_t num_elems = 1;
  uint32_t tile[N], size[N];
  for (uint32_t d = 0; d < N; ++d) {
    tile[d] = arg->tiles[d];
    size[d] = arg->sizes[d];
    num_elems *= tile[d];
  }
  const uint32_t nbuf = arg->buffers;
  const uint32_t stride = arg->sample_stride;  // a power of two
  const uint32_t nsamp = (num_elems + stride - 1) / stride;
  const uint32_t per = (arg->transfers + gridDim.x - 1) / gridDim.x;
  const uint32_t x0 = blockIdx.x * per;
  const uint32_t x1 = (x0 + per < arg->transfers) ? x0 + per : arg->transfers;

  auto shmem = reinterpret_cast<TYPE *>(__local_mem());
  const uint32_t tid = threadIdx.x;
  const uint32_t nt = blockDim.x;

  // The next transfer's tile origin, stepped through the grid in order and
  // back to the first tile past the last. Buffer b fills on barrier b.
  uint32_t c[DXA_MAX_DIMS] = {};
  tile_coords(arg, x0 % arg->num_tiles, c);
  const uint32_t bar0 = vortex::barrier(0, 1).id();
  const uint32_t buf_bytes = num_elems * sizeof(TYPE);
  auto issue = [&](uint32_t bar_id, TYPE *dst) {
    vx_barrier_expect_tx(bar_id, 1);
    if constexpr (N == 1) {
      vx_dxa_issue_1d_wg(kDescSrc, bar_id, dst, c[0]);
    } else if constexpr (N == 2) {
      vx_dxa_issue_2d_wg(kDescSrc, bar_id, dst, c[0], c[1]);
    } else if constexpr (N == 3) {
      vx_dxa_issue_3d_wg(kDescSrc, bar_id, dst, c[0], c[1], c[2]);
    } else if constexpr (N == 4) {
      vx_dxa_issue_4d_wg(kDescSrc, bar_id, dst, c[0], c[1], c[2], c[3]);
    } else {
      vx_dxa_issue_5d_wg(kDescSrc, bar_id, dst, c[0], c[1], c[2], c[3], c[4]);
    }
    // branch-free: a uniform condition still costs a split and a join
    uint32_t carry = 1;
    for (uint32_t d = 0; d < N; ++d) {
      c[d] += carry ? tile[d] : 0;
      const uint32_t wrap = (c[d] >= size[d]);
      c[d] = wrap ? 0 : c[d];
      carry &= wrap;
    }
  };

  const uint32_t t0 = csr_read(VX_CSR_MCYCLE);
  for (uint32_t b = 0; b < nbuf && x0 + b < x1; ++b) {
    issue(bar0 + (b << 8), shmem + b * num_elems);
  }
  uint32_t sum = 0;
  uint32_t b = 0;
  uint32_t bar_id = bar0;
  auto buf = reinterpret_cast<char *>(shmem);
  for (uint32_t x = x0; x < x1; ++x) {
    vx_barrier(bar_id, 1);
    auto words = reinterpret_cast<const uint32_t *>(buf);
    const uint32_t i0 = (x - x0) * nsamp;
    for (uint32_t k = tid; k < nsamp; k += nt) {
      uint32_t e = k * stride + ((x + k) & (stride - 1));
      if (e >= num_elems) {
        e = k * stride;
      }
      sum += words[e] * (2 * (i0 + k) + 1);
    }
    // the sum above consumed the words, so the buffer is free to refill
    if (x + nbuf < x1) {
      issue(bar_id, reinterpret_cast<TYPE *>(buf));
    }
    if (++b == nbuf) {
      b = 0;
      bar_id = bar0;
      buf = reinterpret_cast<char *>(shmem);
    } else {
      bar_id += 1 << 8;
      buf += buf_bytes;
    }
  }
  const uint32_t t1 = csr_read(VX_CSR_MCYCLE);

  reinterpret_cast<uint32_t *>(arg->dst_addr)[blockIdx.x * nt + tid] = sum;
  if (tid == 0) {
    auto stats = reinterpret_cast<uint32_t *>(arg->stats_addr);
    if (blockIdx.x == 0) {
      stats[0] = VX_CFG_NUM_DXA_CORES;
      stats[1] = VX_CFG_DXA_CONTEXTS;
    }
    stats[BENCH_HDR_WORDS + blockIdx.x * BENCH_CTA_WORDS] = t1 - t0;
  }
}

__kernel void bench_k(kernel_arg_t *arg) {
  switch (arg->ndim) {
  case 1: bench_run<1>(arg); break;
  case 2: bench_run<2>(arg); break;
  case 3: bench_run<3>(arg); break;
  case 4: bench_run<4>(arg); break;
  default: bench_run<5>(arg); break;
  }
}
#endif
