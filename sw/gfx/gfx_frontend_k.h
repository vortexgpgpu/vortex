#pragma once

// gfx_v2 fused setup -> binning front end — device kernel stages.
//
// Defines the kernel entries that produce the buffers RASTER reads: setup_k
// (clip + triangle setup -> dense primbuf + bbox + P; setup_ia_k for a draw
// with an input assembly) and binning_k (bin-sort over the dense tile grid ->
// tilebuf). Include from a test's kernel.cpp; the
// test adds its own fragment/consumer kernel. Device-only (pulls vx_spawn2.h).

#include <gfx_frontend_abi.h> // pipe_arg_t, PIPE_STAGE_*, PIPE_PRIM_*, setup types
#include <gfx_prim_setup.h>   // gfx_pipe per-primitive setup (shared with the SimX model)
#include <gfx_setup.h>        // gfx_setup::{clip_near, setup_triangle}
#include <vx_spawn2.h>

// Coarse bin granularity the front end bins at (= VX_CFG_RASTER_BIN_LOG_SIZE,
// supplied as a -D in the kernel build; fallback for standalone include).
#ifndef VX_CFG_RASTER_BIN_LOG_SIZE
#define VX_CFG_RASTER_BIN_LOG_SIZE 7
#endif
#ifndef PIPE_BIN_LOG
#define PIPE_BIN_LOG   VX_CFG_RASTER_BIN_LOG_SIZE
#endif
// setup_triangle bounds its edges over the bins this binning emits.
static_assert(PIPE_BIN_LOG == SETUP_RASTER_BIN_LOG, "setup edge bound and binning disagree on the bin size");

namespace gfx_pipe {

static inline void pipe_bin_range(const setup_bbox_t& p, int& bL, int& bR, int& bT, int& bB) {
  bL = p.bbL >> PIPE_BIN_LOG; bR = (p.bbR - 1) >> PIPE_BIN_LOG;
  bT = p.bbT >> PIPE_BIN_LOG; bB = (p.bbB - 1) >> PIPE_BIN_LOG;
}

// The per-primitive fetch helpers (gfx_prim_setup.h, shared with the SimX model
// of the fixed-function front end) read device memory through plain pointers.
struct pipe_dev_mem {
  template <typename T>
  using ptr = const T *;
  template <typename T>
  static inline __attribute__((always_inline)) const T *cast(uint64_t a) {
    return reinterpret_cast<const T *>(a);
  }
  template <typename T, typename U>
  static inline __attribute__((always_inline)) const T *recast(const U *p) {
    return reinterpret_cast<const T *>(p);
  }
  template <typename T>
  static inline __attribute__((always_inline)) const T *null() {
    return nullptr;
  }
  template <typename T>
  static inline __attribute__((always_inline)) bool nonnull(const T *p) {
    return p != nullptr;
  }
  template <typename T>
  static inline __attribute__((always_inline)) const T *at(const T *p, size_t i) {
    return p + i;
  }
  static inline __attribute__((always_inline)) uint32_t count(uint64_t a) {
    return *reinterpret_cast<const volatile uint32_t *>(a);
  }
  static inline __attribute__((always_inline)) const setup_vp_slot_t *vp_slot(const pipe_arg_t *arg,
                                                                              uint32_t i) {
    return reinterpret_cast<const setup_vp_slot_t *>(arg->vp_table_addr) + i;
  }
};
typedef pipe_draw_counts_t<pipe_dev_mem> pipe_draw_counts;

static inline pipe_draw_counts pipe_arg_counts(const pipe_arg_t *arg) {
  return pipe_arg_counts(pipe_dev_mem(), arg);
}
static inline pipe_draw_counts pipe_counts(const pipe_arg_t *arg) {
  return pipe_counts(pipe_dev_mem(), arg);
}
static inline pipe_prim_ref pipe_prim_records(const pipe_arg_t *arg, const pipe_draw_counts &c,
                                              uint32_t t) {
  return pipe_prim_records(pipe_dev_mem(), arg, c, t);
}
static inline uint32_t pipe_prim_count(const pipe_arg_t *arg) {
  return pipe_prim_count(pipe_dev_mem(), arg);
}
#define PIPE_SCAN_HEAD 0x80000000u
static inline bool pipe_strip_head(const pipe_arg_t *arg, const pipe_draw_counts &c, uint32_t i) {
  return pipe_strip_head(pipe_dev_mem(), arg, c, i);
}
static inline float pipe_load_prim(const pipe_arg_t *arg, uint32_t t, const pipe_prim_ref &ref,
                                   setup_vertex_t v[3]) {
  return pipe_load_prim(pipe_dev_mem(), arg, t, ref, v);
}
static inline bool pipe_cull_distance(const pipe_arg_t *arg, const pipe_prim_ref &ref) {
  return pipe_cull_distance(pipe_dev_mem(), arg, ref);
}
static inline pipe_prim_view pipe_prim_viewport(const pipe_arg_t *arg, const pipe_prim_ref &ref,
                                                const setup_viewport_t *vp) {
  return pipe_prim_viewport(pipe_dev_mem(), arg, ref, vp);
}

// ---- setup front end: clip + setup -> dense primbuf + bbox + P (meta[0]) ----

// Clip + setup of pass primitive t into the records EMIT scatters: pr/bb and,
// with vr, its varying source. Returns how many records it made.
static inline __attribute__((always_inline)) uint32_t
pipe_emit_prim(const pipe_arg_t *arg, const pipe_draw_counts &counts, uint32_t t, float start,
               int W, int H, const setup_viewport_t *vpp, bool coverage_only,
               rast_prim_t *pr, setup_bbox_t *bb, rast_vary_t *vr) {
  setup_vertex_t v[3];
  const pipe_prim_ref ref = pipe_prim_records(arg, counts, arg->prim_base + t);
  const float psize = pipe_load_prim(arg, arg->prim_base + t, ref, v);
  const pipe_prim_view view = pipe_prim_viewport(arg, ref, vpp);
  uint32_t kept = 0;
  if (!pipe_cull_distance(arg, ref)) {
    kept = pipe_prim_setup(v, ref, psize, start, W, H, arg, view.vp, coverage_only, pr, bb, vr);
    kept = pipe_prim_scissor(pr, bb, kept, view);
    if (vr) {
      vr->vp_layer = RAST_VARY_VP_LAYER(view.index, view.layer);
      vr->prim_id = ref.id;
    }
  }
  return kept;
}

// The setup stages, for a draw with an input assembly or without one: without,
// the arguments' counts are exact and nothing reads the record.
template <bool kIa>
static inline __attribute__((always_inline)) void pipe_setup_stages(pipe_arg_t *__UNIFORM__ arg,
                                                                    uint32_t stage) {
  auto keep      = reinterpret_cast<uint32_t*>(arg->keep_addr);
  auto offset    = reinterpret_cast<uint32_t*>(arg->offset_addr);
  auto tsum      = reinterpret_cast<uint32_t*>(arg->tsum_addr);
  auto stipple = reinterpret_cast<uint32_t *>(arg->stipple_addr);
  auto prim      = reinterpret_cast<rast_prim_t*>(arg->prim_addr);
  auto bbox      = reinterpret_cast<setup_bbox_t*>(arg->bbox_addr);
  auto meta      = reinterpret_cast<uint32_t*>(arg->meta_addr);
  auto vary = reinterpret_cast<rast_vary_t *>(arg->vary_addr);
  // A draw fed from VS records takes its barycentrics from rast_vary_t, so its
  // primitive record carries coverage edges and depth only.
  const bool coverage_only = (arg->vsrec_addr != 0);

  const uint32_t ntri = pipe_prim_count(arg);
  const pipe_draw_counts counts = kIa ? pipe_counts(arg) : pipe_arg_counts(arg);
  const int      W = (int)arg->width;
  const int      H = (int)arg->height;
  const uint32_t tid = threadIdx.x;
  const uint32_t T   = blockDim.x;

  // App viewport transform, or the default full-framebuffer y-down mapping when
  // unset (all four zero — what the standalone setup tests, which zero-init the
  // arg block, feed). Passing &vp / nullptr selects the branch inside setup.
  setup_viewport_t vp;
  const bool have_vp = (arg->vp_sx != 0.0f) || (arg->vp_tx != 0.0f)
                    || (arg->vp_sy != 0.0f) || (arg->vp_ty != 0.0f)
                    || (arg->vp_halfz != 0u);
  vp.sx = arg->vp_sx; vp.tx = arg->vp_tx;
  vp.sy = arg->vp_sy; vp.ty = arg->vp_ty;
  vp.minz  = arg->vp_minz; vp.maxz = arg->vp_maxz;
  vp.halfz = arg->vp_halfz;
  const setup_viewport_t* vpp = have_vp ? &vp : nullptr;

  switch (stage) {

  case PIPE_STAGE_SETUP: {
    // Count survivors only. The dense scatter (EMIT) recomputes clip+setup and
    // writes each rast_prim_t straight to its compacted slot, so the 120-byte
    // record is never staged to a scratch buffer and read back — clip+setup is
    // a pure function of the (unchanged) input vertices, so the count here and
    // the per-triangle output in EMIT match exactly. Halves primbuf write
    // traffic and removes the slot_prim/slot_bbox scratch entirely.
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;
    for (size_t t = gid; t < ntri; t += gstride) {
      if (kIa && arg->prim_base + t >= counts.prims) {
        keep[t] = 0;
        if (arg->stipple_strip) {
          stipple[t] = 0;
        }
        continue;
      }
      setup_vertex_t v[3];
      rast_prim_t pr[SETUP_MAX_SUB];
      setup_bbox_t bb[SETUP_MAX_SUB];
      const pipe_prim_ref ref = pipe_prim_records(arg, counts, arg->prim_base + t);
      const float psize = pipe_load_prim(arg, arg->prim_base + t, ref, v);
      const pipe_prim_view view = pipe_prim_viewport(arg, ref, vpp);
      uint32_t kept = 0;
      if (!pipe_cull_distance(arg, ref)) {
        kept = pipe_prim_setup(v, ref, psize, 0.0f, W, H, arg, view.vp, coverage_only, pr, bb,
                               nullptr);
        kept = pipe_prim_scissor(pr, bb, kept, view);
      }
      keep[t] = kept;
      if (arg->stipple_strip) {
        stipple[t] = pipe_stipple_steps(v[0], v[1], W, H, arg, view.vp);
      }
    }
  } break;

  case PIPE_STAGE_SCAN: {
    uint32_t chunk = (ntri + T - 1) / T;
    uint32_t lo = pipe_umin(tid * chunk, ntri), hi = pipe_umin(lo + chunk, ntri);
    { uint32_t s = 0; for (uint32_t i = lo; i < hi; ++i) s += keep[i]; tsum[tid] = s; }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0;
      for (uint32_t t = 0; t < T; ++t) { uint32_t v = tsum[t]; tsum[t] = acc; acc += v; }
      meta[0] = acc; offset[ntri] = acc;
    }
    __syncthreads();
    { uint32_t acc = tsum[tid]; for (uint32_t i = lo; i < hi; ++i) { offset[i] = acc; acc += keep[i]; } }
    if (arg->stipple_strip) {
      // Each segment's steps become the counter it starts at, in place: a scan
      // segmented at the strip's run heads. A chunk's partial carries in bit 31
      // whether it holds a head, which stops the carry from earlier chunks. A
      // pass after the draw's first starts from the counter the previous pass
      // left in meta[3], and leaves its own there for the next.
      __syncthreads();
      {
        uint32_t s = 0, h = 0;
        for (uint32_t i = lo; i < hi; ++i) {
          if (pipe_strip_head(arg, counts, arg->prim_base + i)) {
            s = 0;
            h = PIPE_SCAN_HEAD;
          }
          s += stipple[i];
        }
        tsum[tid] = s | h;
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = arg->prim_base ? meta[3] : 0;
        for (uint32_t t = 0; t < T; ++t) {
          const uint32_t v = tsum[t];
          tsum[t] = acc;
          acc = (v & PIPE_SCAN_HEAD) ? (v & ~PIPE_SCAN_HEAD) : acc + v;
        }
        meta[3] = acc;
      }
      __syncthreads();
      {
        uint32_t acc = tsum[tid];
        for (uint32_t i = lo; i < hi; ++i) {
          if (pipe_strip_head(arg, counts, arg->prim_base + i)) {
            acc = 0;
          }
          const uint32_t v = stipple[i];
          stipple[i] = acc;
          acc += v;
        }
      }
    }
  } break;

  case PIPE_STAGE_EMIT: {
    // Recompute clip+setup and scatter directly into the dense primbuf at the
    // scanned offset — no round-trip through a per-triangle scratch slot. kept
    // here equals keep[t] from SETUP (same pure function, same inputs).
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;
    for (size_t t = gid; t < ntri; t += gstride) {
      if (kIa && arg->prim_base + t >= counts.prims) {
        continue;
      }
      rast_prim_t pr[SETUP_MAX_SUB];
      setup_bbox_t bb[SETUP_MAX_SUB];
      rast_vary_t vr;
      const float start = arg->stipple_strip ? (float)stipple[t] : 0.0f;
      const uint32_t kept = pipe_emit_prim(arg, counts, (uint32_t)t, start, W, H, vpp,
                                           coverage_only, pr, bb, vary ? &vr : nullptr);
      size_t w = offset[t];
      for (uint32_t s = 0; s < kept; ++s) {
        pipe_copy(prim[w], pr[s]);
        pipe_copy(bbox[w], bb[s]);
        if (vary) {
          pipe_copy(vary[w], vr);
        }
        ++w;
      }
    }
  } break;
  }
}

// ---- binning back end: bin-sort dense bbox[] (P=meta[0]) -> dense tilebuf ----
static inline __attribute__((always_inline)) void pipe_binning_stages(pipe_arg_t *__UNIFORM__ arg,
                                                                      uint32_t stage) {
  auto bbox      = reinterpret_cast<setup_bbox_t*>(arg->bbox_addr);
  auto bcount    = reinterpret_cast<uint32_t*>(arg->bcount_addr);
  auto boffset   = reinterpret_cast<uint32_t*>(arg->boffset_addr);
  auto keys      = reinterpret_cast<uint32_t*>(arg->keys_addr);
  auto btsum     = reinterpret_cast<uint32_t*>(arg->btsum_addr);
  auto thist     = reinterpret_cast<uint32_t*>(arg->thist_addr);
  auto bincount  = reinterpret_cast<uint32_t*>(arg->bincount_addr);
  auto binbase   = reinterpret_cast<uint32_t*>(arg->binbase_addr);
  auto tilebuf   = reinterpret_cast<uint8_t*>(arg->tilebuf_addr);
  auto meta      = reinterpret_cast<uint32_t*>(arg->meta_addr);

  const uint32_t tid = threadIdx.x;
  const uint32_t T   = blockDim.x;
  const uint32_t B   = arg->num_bins;     // dense tile grid sized to the render target

  switch (stage) {

  case PIPE_STAGE_BCOUNT: {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;
    uint32_t P = meta[0];
    for (size_t i = gid; i < P; i += gstride) {
      int bL, bR, bT, bB; pipe_bin_range(bbox[i], bL, bR, bT, bB);
      bcount[i] = (uint32_t)((bR - bL + 1) * (bB - bT + 1));
    }
  } break;

  case PIPE_STAGE_BSCAN: {
    uint32_t P = meta[0];
    uint32_t chunk = (P + T - 1) / T;
    uint32_t lo = pipe_umin(tid * chunk, P), hi = pipe_umin(lo + chunk, P);
    { uint32_t s = 0; for (uint32_t i = lo; i < hi; ++i) s += bcount[i]; btsum[tid] = s; }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0;
      for (uint32_t t = 0; t < T; ++t) { uint32_t v = btsum[t]; btsum[t] = acc; acc += v; }
      meta[1] = acc; boffset[P] = acc;
    }
    __syncthreads();
    { uint32_t acc = btsum[tid]; for (uint32_t i = lo; i < hi; ++i) { boffset[i] = acc; acc += bcount[i]; } }
  } break;

  case PIPE_STAGE_BEMIT: {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;
    uint32_t P = meta[0];
    for (size_t i = gid; i < P; i += gstride) {
      int bL, bR, bT, bB; pipe_bin_range(bbox[i], bL, bR, bT, bB);
      size_t w = boffset[i];
      for (int by = bT; by <= bB; ++by)
        for (int bx = bL; bx <= bR; ++bx)
          keys[w++] = ((uint32_t)(by * arg->bin_cols + bx) << PIPE_PRIM_BITS) | i;
    }
  } break;

  case PIPE_STAGE_BHIST: {
    uint32_t lo = blockIdx.x * arg->bin_stripe, hi = pipe_umin(lo + arg->bin_stripe, B);
    uint32_t K = meta[1];
    uint32_t kchunk = (K + T - 1) / T;
    uint32_t klo = pipe_umin(tid * kchunk, K), khi = pipe_umin(klo + kchunk, K);
    for (uint32_t b = lo; b < hi; ++b) thist[(size_t)tid * B + b] = 0;
    __syncthreads();
    for (uint32_t k = klo; k < khi; ++k) { uint32_t b = keys[k] >> PIPE_PRIM_BITS; if (b >= lo && b < hi) thist[(size_t)tid * B + b]++; }
    __syncthreads();
    for (uint32_t b = lo + tid; b < hi; b += T) { uint32_t s = 0; for (uint32_t t = 0; t < T; ++t) s += thist[(size_t)t * B + b]; bincount[b] = s; }
  } break;

  case PIPE_STAGE_BBASE: {
    // Dense bin grid: one rast_bin_header_t per bin (empty bins get
    // pids_count=0 and RASTER skips them), so the bin count is B =
    // bin_cols*bin_rows. pids_offset is the absolute index into the sorted_pids
    // array that follows the header block. Cooperative exclusive
    // prefix-scan of bincount[] across the CTA's T threads (mirrors BSCAN),
    // replacing the single-lane O(B) loop so a large bin grid parallelises.
    uint32_t chunk = (B + T - 1) / T;
    uint32_t lo = pipe_umin(tid * chunk, B), hi = pipe_umin(lo + chunk, B);
    { uint32_t s = 0; for (uint32_t b = lo; b < hi; ++b) s += bincount[b]; btsum[tid] = s; }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0;
      for (uint32_t t = 0; t < T; ++t) { uint32_t v = btsum[t]; btsum[t] = acc; acc += v; }
    }
    __syncthreads();
    auto hdr = reinterpret_cast<rast_bin_header_t*>(tilebuf);
    uint32_t nb_local = 0;
    { uint32_t acc = btsum[tid];
      for (uint32_t b = lo; b < hi; ++b) {
        hdr[b].bin_x       = (uint16_t)(b % arg->bin_cols);
        hdr[b].bin_y       = (uint16_t)(b / arg->bin_cols);
        hdr[b].pids_offset = acc;
        hdr[b].pids_count  = bincount[b];
        binbase[b]         = acc;
        if (bincount[b]) ++nb_local;
        acc += bincount[b];
      }
    }
    __syncthreads();
    btsum[tid] = nb_local;   // offsets consumed; reuse btsum for the nb reduction
    __syncthreads();
    if (tid == 0) {
      uint32_t nb = 0;
      for (uint32_t t = 0; t < T; ++t) nb += btsum[t];
      meta[2] = nb;  // non-empty bin count (informational)
    }
  } break;

  case PIPE_STAGE_BSCATTER: {
    uint32_t lo = blockIdx.x * arg->bin_stripe, hi = pipe_umin(lo + arg->bin_stripe, B);
    uint32_t K = meta[1];
    auto pids = reinterpret_cast<uint32_t*>(tilebuf + B * sizeof(rast_bin_header_t));
    uint32_t kchunk = (K + T - 1) / T;
    uint32_t klo = pipe_umin(tid * kchunk, K), khi = pipe_umin(klo + kchunk, K);
    for (uint32_t b = lo + tid; b < hi; b += T) { uint32_t run = binbase[b]; for (uint32_t t = 0; t < T; ++t) { uint32_t c = thist[(size_t)t * B + b]; thist[(size_t)t * B + b] = run; run += c; } }
    __syncthreads();
    for (uint32_t k = klo; k < khi; ++k) {
      uint32_t key = keys[k], b = key >> PIPE_PRIM_BITS;
      if (b >= lo && b < hi) pids[thist[(size_t)tid * B + b]++] = key & PIPE_PRIM_MASK;
    }
  } break;
  }
}

// A pass whose primitives fit one CTA, with no stipple counter threaded
// between them, sets each primitive up once: a thread keeps the records it
// made over the survivor scan and scatters them to the offset the scan gave,
// where SETUP + EMIT would run clip + setup twice to keep them out of memory.
// The records, the scan and the scatter are the stages', so the buffers it
// leaves are theirs.
template <bool kIa>
static inline __attribute__((always_inline)) void pipe_setup_once(pipe_arg_t *__UNIFORM__ arg) {
  auto keep = reinterpret_cast<uint32_t *>(arg->keep_addr);
  auto offset = reinterpret_cast<uint32_t *>(arg->offset_addr);
  auto prim = reinterpret_cast<rast_prim_t *>(arg->prim_addr);
  auto bbox = reinterpret_cast<setup_bbox_t *>(arg->bbox_addr);
  auto vary = reinterpret_cast<rast_vary_t *>(arg->vary_addr);
  const bool coverage_only = (arg->vsrec_addr != 0);
  const uint32_t ntri = pipe_prim_count(arg);
  const pipe_draw_counts counts = kIa ? pipe_counts(arg) : pipe_arg_counts(arg);
  const int W = (int)arg->width;
  const int H = (int)arg->height;
  const uint32_t t = threadIdx.x;

  setup_viewport_t vp;
  const bool have_vp = (arg->vp_sx != 0.0f) || (arg->vp_tx != 0.0f) || (arg->vp_sy != 0.0f) || (arg->vp_ty != 0.0f) || (arg->vp_halfz != 0u);
  vp.sx = arg->vp_sx;
  vp.tx = arg->vp_tx;
  vp.sy = arg->vp_sy;
  vp.ty = arg->vp_ty;
  vp.minz = arg->vp_minz;
  vp.maxz = arg->vp_maxz;
  vp.halfz = arg->vp_halfz;
  const setup_viewport_t *vpp = have_vp ? &vp : nullptr;

  // Storage the setup fills: a record is built whole in its slot before it
  // counts, so the slots need no construction of their own.
  alignas(rast_prim_t) uint8_t pr_bytes[SETUP_MAX_SUB * sizeof(rast_prim_t)];
  rast_prim_t *pr = reinterpret_cast<rast_prim_t *>(pr_bytes);
  setup_bbox_t bb[SETUP_MAX_SUB];
  rast_vary_t vr;
  uint32_t kept = 0;
  if (t < ntri) {
    if (!(kIa && arg->prim_base + t >= counts.prims)) {
      kept = pipe_emit_prim(arg, counts, t, 0.0f, W, H, vpp, coverage_only, pr, bb,
                            vary ? &vr : nullptr);
    }
    keep[t] = kept;
  }
  __syncthreads();
  pipe_setup_stages<kIa>(arg, PIPE_STAGE_SCAN);
  __syncthreads();
  if (t < ntri) {
    size_t w = offset[t];
    for (uint32_t s = 0; s < kept; ++s) {
      pipe_copy(prim[w], pr[s]);
      pipe_copy(bbox[w], bb[s]);
      if (vary) {
        pipe_copy(vary[w], vr);
      }
      ++w;
    }
  }
}

// Binning onto a grid of one bin, after the setup stages: when every kept
// primitive's bin range is that bin, the bin-sort leaves one header listing
// the primitives in order, its key count P and one non-empty bin, which this
// writes directly in place of stages 3-8. Otherwise it returns false, having
// written nothing the stages read, and they run. A thread of the CTA flags a
// primitive outside the bin in meta[1] (cleared before setup, and the stages'
// key count once they run), so every thread takes the same branch.
static inline __attribute__((always_inline)) bool pipe_bin_single(pipe_arg_t *__UNIFORM__ arg) {
  if (arg->num_bins != 1u) {
    return false;
  }
  auto bbox = reinterpret_cast<const setup_bbox_t *>(arg->bbox_addr);
  auto meta = reinterpret_cast<uint32_t *>(arg->meta_addr);
  const uint32_t tid = threadIdx.x;
  const uint32_t T = blockDim.x;
  const uint32_t P = meta[0];
  for (uint32_t i = tid; i < P; i += T) {
    int bL, bR, bT, bB;
    pipe_bin_range(bbox[i], bL, bR, bT, bB);
    if ((bL | bR | bT | bB) != 0) {
      meta[1] = 1u;
    }
  }
  __syncthreads();
  if (meta[1] != 0u) {
    return false;
  }
  auto tilebuf = reinterpret_cast<uint8_t *>(arg->tilebuf_addr);
  auto pids = reinterpret_cast<uint32_t *>(tilebuf + sizeof(rast_bin_header_t));
  for (uint32_t i = tid; i < P; i += T) {
    pids[i] = i & PIPE_PRIM_MASK;
  }
  // The key count takes the flag's word once every thread has read it.
  __syncthreads();
  if (tid == 0) {
    auto hdr = reinterpret_cast<rast_bin_header_t *>(tilebuf);
    hdr[0].bin_x = 0;
    hdr[0].bin_y = 0;
    hdr[0].pids_offset = 0;
    hdr[0].pids_count = P;
    meta[1] = P;
    meta[2] = P ? 1u : 0u;
  }
  return true;
}

// The whole front end of one pass -- stages 0-8 -- in one CTA, a barrier
// where the per-stage launches drain. Launched as a grid of one (so
// pipe_arg_t::bin_stripe must be num_bins); the stages are the per-stage
// kernels' own, so it leaves what their nine launches would.
template <bool kIa>
static inline __attribute__((always_inline)) void pipe_frontend_fused(pipe_arg_t *__UNIFORM__ arg) {
  if (arg->num_bins == 1u && threadIdx.x == 0) {
    reinterpret_cast<uint32_t *>(arg->meta_addr)[1] = 0u; // pipe_bin_single's flag
  }
  if (pipe_prim_count(arg) <= blockDim.x && !arg->stipple_strip) {
    pipe_setup_once<kIa>(arg);
  } else {
    pipe_setup_stages<kIa>(arg, PIPE_STAGE_SETUP);
    __syncthreads();
    pipe_setup_stages<kIa>(arg, PIPE_STAGE_SCAN);
    __syncthreads();
    pipe_setup_stages<kIa>(arg, PIPE_STAGE_EMIT);
  }
  __syncthreads();
  if (pipe_bin_single(arg)) {
    return;
  }
  pipe_binning_stages(arg, PIPE_STAGE_BCOUNT);
  __syncthreads();
  pipe_binning_stages(arg, PIPE_STAGE_BSCAN);
  __syncthreads();
  pipe_binning_stages(arg, PIPE_STAGE_BEMIT);
  __syncthreads();
  pipe_binning_stages(arg, PIPE_STAGE_BHIST);
  __syncthreads();
  pipe_binning_stages(arg, PIPE_STAGE_BBASE);
  __syncthreads();
  pipe_binning_stages(arg, PIPE_STAGE_BSCATTER);
}

} // namespace gfx_pipe

__kernel void setup_k(pipe_arg_t *__UNIFORM__ arg) {
  gfx_pipe::pipe_setup_stages<false>(arg, arg->stage);
}

// setup_k for a draw with an input assembly (pipe_arg_t::ia_addr).
__kernel void setup_ia_k(pipe_arg_t *__UNIFORM__ arg) {
  gfx_pipe::pipe_setup_stages<true>(arg, arg->stage);
}

__kernel void binning_k(pipe_arg_t *__UNIFORM__ arg) {
  gfx_pipe::pipe_binning_stages(arg, arg->stage);
}

// setup_k + binning_k fused: one launch for a pass's nine stages.
__kernel void frontend_k(pipe_arg_t *__UNIFORM__ arg) {
  gfx_pipe::pipe_frontend_fused<false>(arg);
}

// frontend_k for a draw with an input assembly.
__kernel void frontend_ia_k(pipe_arg_t *__UNIFORM__ arg) {
  gfx_pipe::pipe_frontend_fused<true>(arg);
}
