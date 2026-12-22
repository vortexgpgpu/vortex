// SPARSE=1: a 2:4 sparse A, pruned and compressed to K/2, and its metadata
// packed per WMMA row tile and k-tile for the warps' TCU_LD loads.
#pragma once

#include <tensor_cfg.h>
#include <tensor_sp.h>
#include <vector>

namespace sgemm_sp {

namespace vt = vortex::tensor;
using cfg = sgemm_tile::cfg;

// elements per stored unit: two for the 4-bit types
constexpr uint32_t kElemsPerUnit = (vt::ITYPE::bits < 8) ? (8 / vt::ITYPE::bits) : 1;

// The 2:4 masks, one per group of four A elements, in the metadata SRAM's
// layout: per (row tile, k-tile) num_meta_loads loads of NUM_THREADS words.
// K counts stored units.
inline void pack_metadata(std::vector<uint32_t> &meta, const std::vector<uint8_t> &masks, uint32_t M, uint32_t K) {
  constexpr uint32_t meta_row_w = cfg::tcK * 2 * cfg::rtl_i_ratio;
  constexpr uint32_t half_k_steps = cfg::k_steps / 2;
  constexpr uint32_t depth = cfg::m_steps * half_k_steps;
  constexpr uint32_t cols_per_load = (VX_CFG_NUM_THREADS >= depth) ? (VX_CFG_NUM_THREADS / depth) : 1;
  constexpr uint32_t banks_per_store = (VX_CFG_NUM_THREADS < depth) ? VX_CFG_NUM_THREADS : depth;
  constexpr uint32_t stores_per_col = (depth + VX_CFG_NUM_THREADS - 1) / VX_CFG_NUM_THREADS;
  constexpr uint32_t per_k_tile_words = cfg::num_meta_loads * VX_CFG_NUM_THREADS;
  const uint32_t logical_tileK = cfg::tileK * kElemsPerUnit;
  const uint32_t groups_per_row = K * kElemsPerUnit / 4;
  const uint32_t elements_per_step = logical_tileK / half_k_steps;
  const uint32_t num_tile_rows = M / cfg::tileM;
  const uint32_t num_k_tiles = K / cfg::tileK;

  meta.assign(num_tile_rows * num_k_tiles * per_k_tile_words, 0);
  for (uint32_t tr = 0; tr < num_tile_rows; ++tr) {
    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
      const uint32_t section_base = (tr * num_k_tiles + kt) * per_k_tile_words;
      for (uint32_t sm = 0; sm < cfg::m_steps; ++sm) {
        for (uint32_t sk = 0; sk < half_k_steps; ++sk) {
          const uint32_t sram_row = sm * half_k_steps + sk;
          for (uint32_t i = 0; i < cfg::tcM; ++i) {
            const uint32_t row = tr * cfg::tileM + sm * cfg::tcM + i;
            const uint32_t k_start = kt * logical_tileK + sk * elements_per_step;
            // a flat element loop covers both whole groups and, at tf32
            // (rtl_i_ratio 1), steps shorter than a group
            for (uint32_t e = 0; e < elements_per_step; ++e) {
              const uint32_t element = k_start + e;
              const uint8_t mask = masks[row * groups_per_row + element / 4];
              if (mask & (1u << (element % 4))) {
                const uint32_t k_reg = e / (2 * cfg::rtl_i_ratio);
                const uint32_t pos = e % (2 * cfg::rtl_i_ratio);
                const uint32_t meta_bit = pos < cfg::rtl_i_ratio
                    ? k_reg * cfg::rtl_i_ratio + pos
                    : (cfg::tcK + k_reg) * cfg::rtl_i_ratio + pos - cfg::rtl_i_ratio;
                const uint32_t block_bit = i * meta_row_w + meta_bit;
                const uint32_t store_in_col = sram_row / banks_per_store;
                const uint32_t thread_in_store = sram_row % banks_per_store;
                const uint32_t flat_store = (block_bit / 32) * stores_per_col + store_in_col;
                const uint32_t load_idx = flat_store / cols_per_load;
                const uint32_t store_in_load = flat_store % cols_per_load;
                const uint32_t meta_idx = load_idx * VX_CFG_NUM_THREADS + store_in_load * banks_per_store
                                        + thread_in_store;
                meta[section_base + meta_idx] |= 1u << (block_bit % 32);
              }
            }
          }
        }
      }
    }
  }
}

// Prune A (M x K stored units) to 2:4 in place, the reference's operand;
// compress it to A_sp (M x K/2), keep its 2:4 masks and pack its metadata.
template <typename T>
inline bool prepare(T *A, std::vector<T> &A_sp, std::vector<uint32_t> &meta, std::vector<uint8_t> &masks,
                    uint32_t M, uint32_t K) {
  if (!vt::prune_2to4_matrix<vt::ITYPE>(A, M, K)) {
    return false;
  }
  A_sp.assign(M * (K / 2), 0);
  if (!vt::compress_2to4_matrix<vt::ITYPE>(A_sp.data(), A, masks, M, K)) {
    return false;
  }
  pack_metadata(meta, masks, M, K);
  return true;
}

} // namespace sgemm_sp
