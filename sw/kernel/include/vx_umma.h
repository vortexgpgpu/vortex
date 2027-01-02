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

#ifndef __VX_UMMA_H__
#define __VX_UMMA_H__

#include <stdint.h>
#include <tensor_cfg.h>
#include <vx_intrinsics.h>
#include <vx_tensor.h>

// Tensor memory (CUSTOM0, funct7 = 5) and tcgen05-style async tensor ops
// (funct7 = 6).
//
// TMEM is one per-core array of lanes x 32-bit columns, addressed
// {lane [31:16], column [15:0]}. A lane is an M row of an MMA: TCU block b
// computes lanes [b*M, (b+1)*M), M being the WGMMA tile M. A column is an N
// element.

namespace vortex {
namespace tmem {

// Columns of a fragment row (the WGMMA tile's TC_N): TMEM is stored
// fragment-major, so D, metadata and A-from-TMEM columns and tmem.ld/st column
// addresses are multiples of it.
inline constexpr uint32_t frag_cols() {
  uint32_t lg = 0;
  while ((1u << (lg + 1)) <= VX_CFG_NUM_THREADS) {
    ++lg;
  }
  return 1u << (lg / 2);
}

// TMEM lanes of a TCU block: the WGMMA tile M.
inline constexpr uint32_t block_lanes() {
  uint32_t lg = 0;
  while ((1u << (lg + 1)) <= VX_CFG_NUM_THREADS) {
    ++lg;
  }
  return 2u << ((lg + 1) / 2);
}

// The calling warp's first TMEM lane. A warp's tmem.ld/st reach only the
// lanes of the TCU block selected by its hardware warp ID.
inline uint32_t warp_lane() {
  return (vx_warp_id() % VX_CFG_NUM_TCU_BLOCKS) * block_lanes();
}

// A's TMEM column, for an MMA that reads A from TMEM: a lane is an M row, the
// step's fedpK K-packed words.
struct tmem_col {
  uint32_t value;
};

// tmem.ld/st register layouts (funct3 bit 2).
enum : uint32_t {
  LANE_PER_THREAD = 0,
  FRAGMENT = 4,
};

inline constexpr uint32_t make_taddr(uint32_t lane, uint32_t col) {
  return (lane << 16) | col;
}

// Round to an allocation size. Return zero on integer overflow.
inline constexpr uint32_t alloc_cols(uint32_t cols) {
  if (cols > (1u << 31)) {
    return 0;
  }
  uint32_t n = 32;
  while (n < cols) {
    n <<= 1;
  }
  return n;
}

// tmem.alloc: the first of `ncols` TMEM columns (a power of two from 32 to
// VX_CFG_TCU_TMEM_COLS), owned by the CTA; waits until they are free. For
// guaranteed progress, allocate the rounded CTA budget once. Mixed sizes
// can fragment TMEM and block a later free behind a second waiting request.
// Wait for all uses to complete and call dealloc() before CTA exit.
// Only thread 0 receives the column (other threads' values are undefined) and
// must publish it to the other warps before they use it.
inline uint32_t alloc(uint32_t ncols) {
  return __builtin_riscv_vx_tmem_alloc(ncols);
}

// tmem.dealloc: frees the CTA's columns. Their MMAs must have completed
// (tc.commit and a barrier wait).
inline void dealloc(uint32_t col, uint32_t ncols) {
  __builtin_riscv_vx_tmem_dealloc(col, ncols);
}

// TMEM -> a group of NR registers the compiler allocates (any aligned group,
// in any window). taddr's lane is warp_lane() and its column a
// multiple of frag_cols().
// LANE_PER_THREAD: thread t gets lane + t % M, register r column
//   + r * (NT / M) + t / M.
// FRAGMENT: register r is the C/D fragment of M step r % 2 and columns
//   + (r / 2) * TC_N: thread t gets lane + (r % 2) * TC_M + t / TC_N, column
//   + (r / 2) * TC_N + t % TC_N, the layout of the WGMMA accumulator registers
//   (so the WGMMA context's store_matrix_sync stores it).
template <uint32_t Shape = LANE_PER_THREAD, typename Frag>
inline __attribute__((always_inline)) void load(Frag &frag, uint32_t taddr) {
  static_assert(Frag::NR == 8 || Frag::NR == 16 || Frag::NR == 32, "unsupported fragment size");
  constexpr int kFragment = (Shape == FRAGMENT) ? 1 : 0;
  if constexpr (Frag::NR == 8) {
    tensor::detail::from_reg_group<8>(frag.data, __builtin_riscv_vx_tmem_ld_8(taddr, kFragment));
  } else if constexpr (Frag::NR == 16) {
    tensor::detail::from_reg_group<16>(frag.data, __builtin_riscv_vx_tmem_ld_16(taddr, kFragment));
  } else {
    tensor::detail::from_reg_group<32>(frag.data, __builtin_riscv_vx_tmem_ld_32(taddr, kFragment));
  }
}

// Where register r of thread t sits in a tmem.ld/st layout: TMEM lane
// taddr's lane + row, column taddr's column + col.
struct lane_coord {
  uint32_t row;
  uint32_t col;
};

// The lane -> (row, col) map of the layouts above, for code that moves a
// fragment between TMEM and memory by hand.
template <uint32_t Shape = LANE_PER_THREAD>
inline constexpr lane_coord lane_coords(uint32_t r, uint32_t t) {
  constexpr uint32_t M = block_lanes();
  constexpr uint32_t N = frag_cols();
  if constexpr (Shape == FRAGMENT) {
    return {(r % 2) * (M / 2) + t / N, (r / 2) * N + t % N};
  } else {
    return {t % M, r * (VX_CFG_NUM_THREADS / M) + t / M};
  }
}

// A group of NR registers -> TMEM, in the layout of load().
template <uint32_t Shape = LANE_PER_THREAD, typename Frag>
inline __attribute__((always_inline)) void store(uint32_t taddr, const Frag &frag) {
  static_assert(Frag::NR == 8 || Frag::NR == 16 || Frag::NR == 32, "unsupported fragment size");
  constexpr int kFragment = (Shape == FRAGMENT) ? 1 : 0;
  if constexpr (Frag::NR == 8) {
    __builtin_riscv_vx_tmem_st_8(taddr, tensor::detail::to_reg_group<8>(frag.data), kFragment);
  } else if constexpr (Frag::NR == 16) {
    __builtin_riscv_vx_tmem_st_16(taddr, tensor::detail::to_reg_group<16>(frag.data), kFragment);
  } else {
    __builtin_riscv_vx_tmem_st_32(taddr, tensor::detail::to_reg_group<32>(frag.data), kFragment);
  }
}

// Stores are posted, so a warp waits for its own to land
// before a barrier hands their columns to a job.
inline void wait_st() {
  vx_wsync();
}

} // namespace tmem

namespace tensor {

// tc.mma instruction descriptor: one K step of D (n_frag fragments of TC_N
// columns from column d_col) = A . B (+ D unless acc_init), IType inputs
// (fp32 out, int32 for integer inputs).
// sparse: A is 2:4 compressed and side_col is the first TMEM column of the
// step's metadata: a lane holds, from bit 0, the 2:4 selects for the
// step's lower then upper TC_K words.
// MX IType: side_col is the first TMEM column of the step's scales,
// tensor::mx_max_fedp_sf(fedpK) per A row and B column, laid out as in
// the tensor memory layout (A: lane = row, byte s at column side + s/4;
// B: a dense byte stream over M step 1 of the blocks from group side/TC_N + 1).
struct idesc_t {
  uint32_t value;
};

template <typename IType>
inline constexpr idesc_t make_idesc(uint32_t n_frag, uint32_t d_col, bool acc_init,
                                    bool sparse = false, uint32_t side_col = 0) {
  // Fragment alignment frees bit 0 for column bit 9 in large TMEM builds.
  if constexpr (VX_CFG_TCU_TMEM_COLS > 512) {
    side_col = (side_col & 0x1fe) | ((side_col >> 9) & 1);
  }
  return {(IType::id & 0x1f) | ((sparse ? 1u : 0u) << 5) | ((acc_init ? 1u : 0u) << 7) | (((n_frag - 1) & 0x7f) << 8) | (((d_col / tmem::frag_cols()) & 0xff) << 15) | ((side_col & 0x1ff) << 23)};
}

// Shared-memory byte offset of a pointer, as the descriptors expect.
inline uint32_t smem_offset(const void *ptr) {
  size_t lmem_base = csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr) - lmem_base);
}

// Shared-memory matrix descriptor (tensor::smem_matrix_desc) from a byte
// offset and the leading bytes (row stride; nonzero: A is row-major, B K-major). The
// offset form keeps the LMEM base read out of a K loop; vx_make_smem_desc
// builds one from a pointer. swizzled marks a dense operand stored in the
// swizzled layout (vx_make_smem_desc's, VX_CFG_TCU_SWIZZLE_ENABLE); one K step
// is one slice of each row, so any slice below the stride may start it.
inline constexpr tensor::smem_matrix_desc smem_desc(uint32_t offset, uint32_t leading_bytes, bool swizzled = false) {
  return {tensor::smem_desc_pack(offset, leading_bytes, swizzled)};
}

} // namespace tensor

namespace umma {

// tc.mma: one K step D (+)= A . B, issued asynchronously by a single
// thread (thread 0, which must be active). A is in shared memory or, with a
// tmem::tmem_col, in TMEM; B is in shared memory. A core's tc.mma, tc.cp and
// tc.commit run in issue order.
inline void mma(tensor::idesc_t idesc, tensor::smem_matrix_desc a, tensor::smem_matrix_desc b) {
  __builtin_riscv_vx_tc_mma(idesc.value, a.value, b.value);
}

inline void mma(tensor::idesc_t idesc, tmem::tmem_col a, tensor::smem_matrix_desc b) {
  __builtin_riscv_vx_tc_mma(idesc.value | (1u << 6), a.value, b.value);
}

// tc.commit: arrive on barrier `bar`, as one of its `count` participants,
// once the core's earlier tc.mma and tc.cp ops have completed.
inline void commit(uint32_t bar, uint32_t count) {
  __builtin_riscv_vx_tc_commit(bar, count);
}

// tc.cp: copy columns [col, col + cols) of every TMEM lane from `src`
// in shared memory, pre-packed in TMEM's storage order: column group by
// column group (tmem::frag_cols() columns), TCU block by block, M step by M step,
// NT words each, word i * tmem::frag_cols() + j holding lane m * TC_M + i of the
// block, column j of the group. col and cols are multiples of tmem::frag_cols();
// src and the copy are whole LMEM bank rows. In order with tc.mma.
inline void cp(uint32_t col, const void *src, uint32_t cols) {
  uint32_t w = (col & 0xffff) | (cols << 16);
  __builtin_riscv_vx_tc_cp(w, tensor::smem_offset(src));
}

} // namespace umma
} // namespace vortex

#endif // __VX_UMMA_H__
