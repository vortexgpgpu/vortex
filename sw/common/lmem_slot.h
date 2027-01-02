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

// The pitch of the equal per-CTA LMEM slots the CTA dispatcher partitions LMEM
// into. VX_CFG_* come from the includer: VX_config.h in SimX, the resolved -D
// flags in the runtime (VX_config.h is private to hardware and the simulators).

#pragma once

#include "tensor_cfg.h"
#include <stdint.h>

namespace vortex {

// Bytes of one LMEM bank row, what an LMEM DMA agent moves per access.
inline constexpr uint32_t lmem_bank_row_bytes() {
  return VX_CFG_LMEM_NUM_BANKS * (VX_CFG_XLEN / 8);
}

#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
// The swizzled shared-memory layout (tensor_cfg.h smem_swizzle) of this
// configuration: a WGMMA K-slice, and the slices side by side in a bank row.
inline constexpr uint32_t lmem_swizzle_slice_bytes() {
  return tensor::wgmma_config_t<VX_CFG_NUM_THREADS, tensor::fp32, tensor::fp32>::fedpK * 4;
}
#endif

// 1 without the swizzle, or where it permutes nothing.
inline constexpr uint32_t lmem_swizzle_columns() {
#ifdef VX_CFG_TCU_SWIZZLE_ENABLE
  return tensor::smem_swizzle_columns(lmem_swizzle_slice_bytes(), lmem_bank_row_bytes(), VX_CFG_XLEN / 8);
#else
  return 1;
#endif
}

// Alignment of every CTA's LMEM slot, and so of its __local_mem() base. An
// LMEM DMA agent (DXA, the WGMMA tile buffers) moves whole bank rows: a
// block-major WGMMA operand must start one, and DXA multicast steps receivers
// by whole rows. The swizzle's permutation repeats every swizzle-columns bank
// rows, so every slot starts its period.
inline constexpr uint32_t lmem_slot_align() {
  constexpr bool has_dma = VX_CFG_EXT_DXA_ENABLED || VX_CFG_TCU_WGMMA_ENABLED;
  constexpr uint32_t step = lmem_bank_row_bytes() * lmem_swizzle_columns();
  return (has_dma && step > VX_CFG_MEM_BLOCK_SIZE) ? step : VX_CFG_MEM_BLOCK_SIZE;
}

static_assert((lmem_slot_align() & (lmem_slot_align() - 1)) == 0,
              "the LMEM slot alignment must be a power of two");

inline constexpr uint32_t lmem_slot_pitch(uint32_t lmem_size) {
  return (lmem_size + lmem_slot_align() - 1u) & ~(lmem_slot_align() - 1u);
}

} // namespace vortex
