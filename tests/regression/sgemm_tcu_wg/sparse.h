// SPARSE=1: a 2:4 sparse A, pruned and compressed to K/2, and its metadata
// packed per WGMMA row tile and k-tile for the consumers' TCU_LD loads.
#pragma once

#include <tensor_cfg.h>
#include <tensor_sp.h>
#include <vector>

namespace sgemm_sp {

namespace vt = vortex::tensor;
using cfg = sgemm_wg_tile::cfg;

constexpr uint32_t kRtlIRatio = 32 / vt::ITYPE::bits;
constexpr uint32_t kTcK = cfg::tcK;
constexpr uint32_t kTcM = cfg::tcM;
constexpr uint32_t kMSteps = cfg::m_steps;
constexpr uint32_t kHalfKSteps = cfg::sparse_k_steps;
constexpr uint32_t kMetaRowBits = kTcK * 2 * kRtlIRatio;
// One TCU_LD covers NUM_THREADS words: the word at offset T lands in metadata
// SRAM cell (bank T % PWD, column T / PWD). The SRAM is sized on the WMMA
// configuration, so the pack follows its bank layout whatever WGMMA's own
// m_steps and k_steps.
constexpr uint32_t kWordsPerTile = VX_CFG_NUM_THREADS;
using kcfg = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
constexpr uint32_t kPwdWmma = kcfg::m_steps * (kcfg::k_steps / 2);
constexpr uint32_t kRtlHalfKWmma = kcfg::k_steps / 2;
// dense elements one sparse step covers
constexpr uint32_t kDensePerSpStep = kTcK * kRtlIRatio * 2;

// The 2:4 masks, one per group of four A elements, as TCU_LD words. WGMMA
// uses the SRAM banks sm * RTL_HALF_K_wmma (+ sk); the rest stay zero.
inline void pack_metadata(std::vector<uint32_t> &meta, const std::vector<uint8_t> &masks, uint32_t M, uint32_t K) {
  const uint32_t num_tile_rows = M / cfg::xtileM;
  const uint32_t num_k_tiles = K / cfg::tileK;
  const uint32_t groups_per_row = K / 4;
  meta.assign(num_tile_rows * num_k_tiles * kWordsPerTile, 0);
  for (uint32_t tr = 0; tr < num_tile_rows; ++tr) {
    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
      const uint32_t tile_base = (tr * num_k_tiles + kt) * kWordsPerTile;
      for (uint32_t sm = 0; sm < kMSteps; ++sm) {
        for (uint32_t sk = 0; sk < kHalfKSteps; ++sk) {
          const uint32_t sram_bank = sm * kRtlHalfKWmma + sk;
          const uint32_t k_elem_start = kt * cfg::tileK + sk * kDensePerSpStep;
          for (uint32_t i = 0; i < kTcM; ++i) {
            const uint32_t row = tr * cfg::xtileM + sm * kTcM + i;
            for (uint32_t g = 0; g < kDensePerSpStep / 4; ++g) {
              const uint8_t mask = masks[row * groups_per_row + k_elem_start / 4 + g];
              for (uint32_t p = 0; p < 4; ++p) {
                if (mask & (1 << p)) {
                  const uint32_t elt = g * 4 + p;
                  const uint32_t k_reg = elt / (2 * kRtlIRatio);
                  const uint32_t pos_in_k = elt % (2 * kRtlIRatio);
                  const uint32_t meta_bit = (pos_in_k < kRtlIRatio) ? k_reg * kRtlIRatio + pos_in_k
                                                                    : (kTcK + k_reg) * kRtlIRatio + (pos_in_k - kRtlIRatio);
                  const uint32_t block_bit = i * kMetaRowBits + meta_bit;
                  const uint32_t lane = sram_bank + (block_bit / 32) * kPwdWmma;
                  meta[tile_base + lane] |= 1u << (block_bit % 32);
                }
              }
            }
          }
        }
      }
    }
  }
}

// Prune A (M x K) to 2:4 in place, the reference's operand; compress it to
// A_sp (M x K/2) and pack its metadata.
template <typename T>
inline bool prepare(std::vector<T> &A, std::vector<T> &A_sp, std::vector<uint32_t> &meta, uint32_t M, uint32_t K) {
  if (!vt::prune_2to4_matrix<vt::ITYPE>(A.data(), M, K)) {
    return false;
  }
  A_sp.assign(M * (K / 2), 0);
  std::vector<uint8_t> masks;
  if (!vt::compress_2to4_matrix<vt::ITYPE>(A_sp.data(), A.data(), masks, M, K)) {
    return false;
  }
  pack_metadata(meta, masks, M, K);
  return true;
}

} // namespace sgemm_sp
