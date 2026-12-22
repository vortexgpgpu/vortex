// MX inputs (mxfp8, mxbf8, mxfp4, nvfp4, lnsf4): quantization with block
// scales, the scales packed per WGMMA tile and k-tile for the consumers'
// metadata loads, and the dequantized reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <rvfloats.h>
#include <tensor_mx.h>
#include <type_traits>
#include <vector>

namespace sgemm_mx {

namespace vt = vortex::tensor;
using cfg = sgemm_wg_tile::cfg;
using itype_t = typename vt::ITYPE::dtype;

// elements per stored byte: two for the 4-bit formats
constexpr uint32_t kElemsPerByte = (vt::ITYPE::bits < 8) ? (8 / vt::ITYPE::bits) : 1;
// nvfp4 and lnsf4 carry a per-tensor scale besides the block scales
constexpr bool kTensorScale = std::is_same<vt::ITYPE, vt::nvfp4>::value || std::is_same<vt::ITYPE, vt::lnsf4>::value;
constexpr uint32_t kScalePack = 4;

// elements per block scale; 1 for a format without
template <typename IT>
constexpr uint32_t block_elems() {
  if constexpr (vt::mx_scale_format(IT::id)) {
    return IT::ele_block;
  } else {
    return 1;
  }
}

inline uint8_t read_nibble(const uint8_t *ptr, uint32_t offset) {
  uint8_t value = ptr[offset / 2];
  return (offset & 1) ? (value >> 4) : (value & 0x0f);
}

inline uint32_t pack4(const std::vector<uint8_t> &scales, uint32_t start) {
  uint32_t word = 0;
  for (uint32_t i = 0; i < kScalePack; ++i) {
    if ((start + i) < scales.size()) {
      word |= static_cast<uint32_t>(scales[start + i]) << (8 * i);
    }
  }
  return word;
}

// One NUM_THREADS-word load per (WGMMA row tile, k-tile): the tile's rows'
// scales, row by row, four to a word. `scale(r, kb)` is row r's kb-th block.
template <typename IT, typename Scale>
inline void pack_metadata(std::vector<uint32_t> &packed, uint32_t tiles, uint32_t tile_rows,
                          uint32_t K_logical, Scale scale) {
  const uint32_t logical_tileK = cfg::tileK * kElemsPerByte;
  const uint32_t num_k_tiles = K_logical / logical_tileK;
  const uint32_t tile_blocks = std::max(1u, (logical_tileK + IT::ele_block - 1) / IT::ele_block);
  packed.assign(tiles * num_k_tiles * VX_CFG_NUM_THREADS, 0);
  for (uint32_t t = 0; t < tiles; ++t) {
    for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
      std::vector<uint8_t> tile_scales;
      const uint32_t first_block = (kt * logical_tileK) / IT::ele_block;
      for (uint32_t r = 0; r < tile_rows; ++r) {
        for (uint32_t kb = 0; kb < tile_blocks; ++kb) {
          tile_scales.push_back(scale(t * tile_rows + r, first_block + kb));
        }
      }
      if (tile_scales.size() > size_t(kScalePack) * VX_CFG_NUM_THREADS) {
        // One load per (row tile, k-tile) carries NUM_THREADS words of scales.
        printf("Error: %zu MX scales per tile exceed the %u a scale load carries\n", tile_scales.size(),
               kScalePack * VX_CFG_NUM_THREADS);
        exit(-1);
      }
      const uint32_t base = (t * num_k_tiles + kt) * VX_CFG_NUM_THREADS;
      for (uint32_t w = 0; w < VX_CFG_NUM_THREADS && (w * kScalePack) < tile_scales.size(); ++w) {
        packed[base + w] = pack4(tile_scales, w * kScalePack);
      }
    }
  }
}

template <typename IT>
inline float dequantize(const itype_t *data, const std::vector<uint8_t> &scales, uint32_t offset,
                        uint32_t scale_index, float tensor_scale) {
  uint8_t sf = scales[scale_index];
  switch (IT::id) {
  case vt::mxfp8::id:
    return vortex::bit_cast<float>(rv_mxfp8tof_s(data[offset], sf, 0, nullptr));
  case vt::mxbf8::id:
    return vortex::bit_cast<float>(rv_mxbf8tof_s(data[offset], sf, 0, nullptr));
  case vt::mxfp4::id:
    return vortex::bit_cast<float>(rv_mxfp4tof_s(read_nibble(reinterpret_cast<const uint8_t *>(data), offset), sf, 0, nullptr));
  case vt::nvfp4::id:
    return vortex::bit_cast<float>(rv_nvfp4tof_s(read_nibble(reinterpret_cast<const uint8_t *>(data), offset), sf, 0, nullptr)) * tensor_scale;
  case vt::lnsf4::id:
    return vortex::bit_cast<float>(rv_lnsf4tof_s(read_nibble(reinterpret_cast<const uint8_t *>(data), offset), sf, 0, nullptr)) * tensor_scale;
  default:
    std::abort();
  }
}

// Largest relative error of the LNS8 antilog table the build uses,
// round(2^(k/8) * 2^AL) / 2^AL with AL = VX_CFG_TCU_LNSF4_ANTILOG_BITS. It
// scales each block sum once, so an LNSF4 output may differ from the exact
// product by this fraction of the sum of its terms' magnitudes.
inline double lns8_antilog_error() {
  constexpr int al = VX_CFG_TCU_LNSF4_ANTILOG_BITS;
  double worst = 0.0;
  for (int k = 0; k < 8; ++k) {
    double exact = std::exp2(k / 8.0) * (1 << al);
    worst = std::max(worst, std::abs(std::round(exact) / exact - 1.0));
  }
  return worst;
}

// The quantized operands: A M x K row-major, B N x K (K-contiguous), K in
// stored bytes; their block scales packed for the metadata loads.
struct operands_t {
  std::vector<itype_t> A, B;
  std::vector<uint8_t> scale_a, scale_b;
  std::vector<uint32_t> meta_a, meta_b;
  float tensor_scale_a = 1.0f, tensor_scale_b = 1.0f;
};

template <typename IT>
// tiny_block: the first K block of A and B scaled by 2^-70, so its products
// underflow fp32.
inline bool prepare(operands_t &op, uint32_t M, uint32_t N, uint32_t K_logical, bool tiny_block = false) {
  std::vector<float> A_dense(M * K_logical), B_dense(K_logical * N);
  for (auto &v : A_dense) {
    v = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
  }
  for (auto &v : B_dense) {
    v = (static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f;
  }
  if (tiny_block) {
    for (uint32_t k = 0; k < IT::ele_block; ++k) {
      for (uint32_t m = 0; m < M; ++m) {
        A_dense[m * K_logical + k] *= 0x1p-70f;
      }
      for (uint32_t n = 0; n < N; ++n) {
        B_dense[k * N + n] *= 0x1p-70f;
      }
    }
  }
  const uint32_t K_storage = K_logical / kElemsPerByte;
  op.A.assign(M * K_storage, 0);
  op.B.assign(N * K_storage, 0);
  bool ok;
  if constexpr (kTensorScale) {
    ok = vt::quantize_mx_a_rowmajor<IT>(reinterpret_cast<uint8_t *>(op.A.data()), op.scale_a,
                                               op.tensor_scale_a, A_dense.data(), M, K_logical)
      && vt::quantize_mx_b_colmajor<IT>(reinterpret_cast<uint8_t *>(op.B.data()), op.scale_b,
                                               op.tensor_scale_b, B_dense.data(), K_logical, N);
  } else {
    ok = vt::quantize_mx_a_rowmajor<IT>(op.A.data(), op.scale_a, A_dense.data(), M, K_logical)
      && vt::quantize_mx_b_colmajor<IT>(op.B.data(), op.scale_b, B_dense.data(), K_logical, N);
  }
  if (!ok) {
    return false;
  }
  const uint32_t scale_blocks_k = K_logical / IT::ele_block;
  pack_metadata<IT>(op.meta_a, M / cfg::xtileM, cfg::xtileM, K_logical,
                [&](uint32_t m, uint32_t kb) { return op.scale_a[m * scale_blocks_k + kb]; });
  pack_metadata<IT>(op.meta_b, N / cfg::xtileN, cfg::xtileN, K_logical,
                [&](uint32_t n, uint32_t kb) { return op.scale_b[kb * N + n]; });
  return true;
}

// The dequantized product, and the sum of its terms' magnitudes.
template <typename IT, typename OT>
inline void matmul_cpu(OT *C, float *C_abs, const operands_t &op, uint32_t M, uint32_t N, uint32_t K_logical) {
  const uint32_t scale_blocks_k = K_logical / IT::ele_block;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float sum = 0.0f, abs_sum = 0.0f;
      for (uint32_t k = 0; k < K_logical; ++k) {
        const uint32_t kb = k / IT::ele_block;
        const float a = dequantize<IT>(op.A.data(), op.scale_a, m * K_logical + k, m * scale_blocks_k + kb, op.tensor_scale_a);
        const float b = dequantize<IT>(op.B.data(), op.scale_b, n * K_logical + k, kb * N + n, op.tensor_scale_b);
        sum += a * b;
        abs_sum += std::abs(a * b);
      }
      C[m * N + n] = OT(sum);
      C_abs[m * N + n] = abs_sum;
    }
  }
}

// A relative bound: the 4-bit formats keep fewer bits.
template <typename IT>
inline bool compare(float actual, float expected, float abs_sum, int index, int errors, int max_errors) {
  constexpr bool kFp4 = IT::bits < 8;
  const float rel_tol = kFp4 ? 0.25f : 0.05f;
  float tol = std::max(1.0e-3f, std::abs(expected) * rel_tol);
  if constexpr (std::is_same<IT, vt::lnsf4>::value) {
    tol += float(lns8_antilog_error()) * abs_sum;
  }
  const float diff = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || !std::isfinite(diff) || diff > tol) {
    if (errors < max_errors) {
      printf("*** error: [%d] expected=%f, actual=%f, diff=%f, tol=%f\n", index, expected, actual, diff, tol);
    }
    return false;
  }
  return true;
}

} // namespace sgemm_mx
