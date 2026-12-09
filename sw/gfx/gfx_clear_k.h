#pragma once

// Masked texel fill — device kernel entry. Device-only (pulls vx_spawn2.h).

#include <gfx_frontend_abi.h> // clear_arg_t
#include <vx_spawn2.h>

// Masked, sub-word or tiled texels: a run of `run` texels along a row per
// work item, in segments that end at the next tile edge.
static __attribute__((noinline)) void clear_any(const clear_arg_t *__UNIFORM__ arg) {
  // The fields the loops use, read once: the stores below could alias the
  // argument block, which would otherwise reload them after every store.
  const clear_arg_t &a = *arg;
  const uint32_t w = a.w, tb = a.texel_bytes;
  const uint32_t row_pitch = a.row_pitch, slice_pitch = a.slice_pitch;
  const gfx_sparse_box_t tiles = a.dst_tiles;
  const uintptr_t base = static_cast<uintptr_t>(a.dst_addr);
  const auto *vb = reinterpret_cast<const uint8_t *>(a.value);
  const auto *mb = reinterpret_cast<const uint8_t *>(a.mask);

  // A texel of whole words starts word-aligned: the span starts at texel 0 and
  // the row and slice pitches are word multiples.
  const bool words = (tb & 3u) == 0;
  const uint32_t nwords = tb / 4u;
  const bool one_word = words && nwords == 1 && a.mask[0] == 0xffffffffu;
  const uint32_t v0 = a.value[0];

  // Within a segment the address steps a texel at a time.
  const uint32_t run = a.run;
  const uint32_t runs = (w + run - 1u) / run;
  const uint32_t rh = runs * a.h, n = rh * a.d;
  const uint32_t tw = tiles.shape ? 1u << GFX_SPARSE_LW(tiles.shape) : 0u;
  const uint32_t step = tiles.shape ? GFX_SPARSE_BPP(tiles.shape) : tb;

  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t gstride = gridDim.x * blockDim.x;
  for (uint32_t i = gid; i < n; i += gstride) {
    const uint32_t z = i / rh, r = i % rh, y = r / runs, x0 = (r % runs) * run;
    const uint32_t x1 = (x0 + run < w) ? x0 + run : w;
    for (uint32_t x = x0; x < x1;) {
      uint32_t len = x1 - x;
      if (tw) {
        const uint32_t edge = tw - ((tiles.x + x) & (tw - 1u));
        len = edge < len ? edge : len;
      }
      uintptr_t addr = base + static_cast<uintptr_t>(gfx_sparse_box_off(
                                  &tiles, tb, row_pitch, slice_pitch, x, y, z));
      if (one_word) {
        for (uint32_t k = 0; k < len; ++k, addr += step) {
          *reinterpret_cast<uint32_t *>(addr) = v0;
        }
      } else if (words) {
        for (uint32_t k = 0; k < len; ++k, addr += step) {
          auto *t = reinterpret_cast<uint32_t *>(addr);
          for (uint32_t j = 0; j < nwords; ++j) {
            const uint32_t m = a.mask[j], v = a.value[j];
            t[j] = (m == 0xffffffffu) ? v : ((t[j] & ~m) | (v & m));
          }
        }
      } else {
        for (uint32_t k = 0; k < len; ++k, addr += step) {
          auto *t = reinterpret_cast<uint8_t *>(addr);
          for (uint32_t j = 0; j < tb; ++j) {
            t[j] = (uint8_t)((t[j] & ~mb[j]) | (vb[j] & mb[j]));
          }
        }
      }
      x += len;
    }
  }
}

__kernel void clear_k(clear_arg_t *__UNIFORM__ arg) {
  if (arg->texel_bytes != 4u || arg->mask[0] != 0xffffffffu || arg->dst_tiles.shape) {
    clear_any(arg);
    return;
  }
  // A whole-word fill of a linear span. A work item fills `run` texels of a
  // row; the host sizes `run` so the launch fills the device. The lanes of a
  // warp interleave the texels of their consecutive items, so that their
  // stores at each step are to consecutive texels: lane l of a group of m
  // lanes takes texels l, l + m, l + 2m, ... of the group's m * run.
  const uint32_t w = arg->w, run = arg->run, v0 = arg->value[0];
  const uint32_t row_pitch = arg->row_pitch, slice_pitch = arg->slice_pitch;
  const uintptr_t base = static_cast<uintptr_t>(arg->dst_addr);
  const uint32_t runs = (w + run - 1u) / run;
  const uint32_t rh = runs * arg->h, n = rh * arg->d;
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t gstride = gridDim.x * blockDim.x;
  const uint32_t lanes = static_cast<uint32_t>(vx_num_threads()); // a power of two
  for (uint32_t i = gid; i < n; i += gstride) {
    const uint32_t z = i / rh, r = i - z * rh, y = r / runs, ri = r - y * runs;
    auto *row = reinterpret_cast<uint32_t *>(
        base + static_cast<uintptr_t>((uint64_t)z * slice_pitch + (uint64_t)y * row_pitch));
    if (run == 1u) {
      row[ri] = v0;
      continue;
    }
    const uint32_t g0 = ri & ~(lanes - 1u);
    const uint32_t m = (runs - g0 < lanes) ? runs - g0 : lanes;
    uint32_t x = g0 * run + (ri & (lanes - 1u));
    for (uint32_t k = 0; k < run && x < w; ++k, x += m) {
      row[x] = v0;
    }
  }
}
