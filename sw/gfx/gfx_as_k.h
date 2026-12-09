#pragma once

// Acceleration-structure encode: the as_k kernel entry (see pipe_as_arg_t).
// Turns the common build's binary IR into the RTU's CW-BVH4 scene in place, so
// the structure's own memory is what the RTU walks. Device-only (pulls
// vx_spawn2.h).
//
// One CTA collapses the binary tree top down, a level at a time: each wide node
// takes its binary node's children and keeps opening the largest internal one
// until it has four. A level's wide nodes are numbered by a scan over the CTA,
// so the layout is a function of the IR alone.

#include <gfx_frontend_abi.h>
#include <rtu_cfg.h>
#include <vx_spawn2.h>

namespace gfx_as {

// The common build's IR (mesa vk_bvh.h); the driver asserts these layouts.
constexpr uint32_t kIrHdrActive = 24;   // vk_ir_header.active_leaf_count
constexpr uint32_t kIrHdrInternal = 28; // vk_ir_header.ir_internal_node_count
constexpr uint32_t kIrBoxBytes = 36;    // vk_ir_box_node
constexpr uint32_t kIrBoxChildren = 24;
constexpr uint32_t kIrTriBytes = 72; // vk_ir_triangle_node
constexpr uint32_t kIrTriCoords = 24;
constexpr uint32_t kIrTriId = 60;
constexpr uint32_t kIrTriGeom = 68;
constexpr uint32_t kIrAabbBytes = 32; // vk_ir_aabb_node
constexpr uint32_t kIrAabbPrim = 24;
constexpr uint32_t kIrAabbGeom = 28;
constexpr uint32_t kIrInstBytes = 96; // vk_ir_instance_node
constexpr uint32_t kIrInvalid = 0xffffffffu;

// lavapipe's structure (lvp_acceleration_structure.h).
constexpr uint32_t kLvpInstBytes = 120; // lvp_bvh_instance_node
constexpr uint32_t kLvpInstCustom = 8;
constexpr uint32_t kLvpInstSbt = 12;
constexpr uint32_t kLvpInstWto = 16;
constexpr uint32_t kLvpInstId = 68;
constexpr uint32_t kGeometryOpaque = 1u << 31;
constexpr uint32_t kInstForceOpaque = 1u << 31;
constexpr uint32_t kInstNoForceNotOpq = 1u << 30;
constexpr uint32_t kInstCullDisable = 1u << 29;
constexpr uint32_t kInstFlipFacing = 1u << 28;

inline uint32_t ld32(const uint8_t *p) {
  return *reinterpret_cast<const uint32_t *>(p);
}
inline uint64_t ld64(const uint8_t *p) {
  return *reinterpret_cast<const uint64_t *>(p);
}
inline void st32(uint8_t *p, uint32_t v) {
  *reinterpret_cast<uint32_t *>(p) = v;
}
inline void stf(uint8_t *p, float v) {
  *reinterpret_cast<float *>(p) = v;
}

inline float bits_f(uint32_t u) {
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
inline uint32_t f_bits(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  return u;
}

// 2^e for a normal exponent.
inline float pow2(int e) {
  return bits_f(uint32_t(e + 127) << 23);
}

inline float fmin2(float a, float b) {
  return a < b ? a : b;
}
inline float fmax2(float a, float b) {
  return a > b ? a : b;
}

// The smallest exponent whose 255 steps from the node minimum reach its maximum,
// as the RTU decodes them (origin + q * 2^e, in fp32).
inline int choose_exp(float mn, float mx) {
  const float ext = mx - mn;
  if (!(ext > 0.f)) {
    return -126;
  }
  const uint32_t b = f_bits(ext / 255.f);
  int e = int((b >> 23) & 0xffu) - 127;
  if (e < -126) {
    e = -126;
  } else if (b & 0x7fffffu) {
    ++e;
  }
  while (e < 127 && mn + 255.f * pow2(e) < mx) {
    ++e;
  }
  return e;
}

// A conservative corner: the decoded box contains [lo, hi].
inline uint32_t quant(float v, float origin, int e, bool hi) {
  const float step = pow2(e);
  const float t = (v - origin) / step;
  int q = hi ? int(__builtin_ceilf(t)) : int(__builtin_floorf(t));
  if (q < 0) {
    q = 0;
  }
  if (q > 255) {
    q = 255;
  }
  while (hi && q < 255 && origin + float(q) * step < v) {
    ++q;
  }
  while (!hi && q > 0 && origin + float(q) * step > v) {
    --q;
  }
  return uint32_t(q);
}

inline float half_area(const float *b) {
  const float dx = b[3] - b[0], dy = b[4] - b[1], dz = b[5] - b[2];
  return dx * dy + dy * dz + dz * dx;
}

// The RTU's instance flags from lavapipe's packed sbt_offset_and_flags.
inline uint32_t inst_flags(uint32_t sf) {
  uint32_t f = 0;
  if (sf & kInstCullDisable) {
    f |= RTU_INST_FLAG_TRI_CULL_DIS;
  }
  if (sf & kInstFlipFacing) {
    f |= RTU_INST_FLAG_TRI_FLIP;
  }
  if (sf & kInstForceOpaque) {
    f |= RTU_INST_FLAG_FORCE_OPAQUE;
  }
  if (!(sf & kInstNoForceNotOpq)) {
    f |= RTU_INST_FLAG_FORCE_NO_OPQ;
  }
  return f;
}

// The CTA's exclusive scan of one value per thread; *total is the sum.
inline uint32_t cta_exclusive(uint32_t *scratch, uint32_t tid, uint32_t T, uint32_t v,
                              uint32_t *total) {
  uint32_t *a = scratch;
  uint32_t *b = scratch + T;
  a[tid] = v;
  vx_fence();
  __syncthreads();
  for (uint32_t d = 1; d < T; d <<= 1) {
    b[tid] = a[tid] + (tid >= d ? a[tid - d] : 0u);
    vx_fence();
    __syncthreads();
    uint32_t *t = a;
    a = b;
    b = t;
  }
  const uint32_t incl = a[tid];
  *total = a[T - 1];
  __syncthreads();
  return incl - v;
}

struct Encoder {
  const pipe_as_arg_t *arg;
  const uint8_t *ir;   // the IR
  const uint8_t *blas; // a TLAS's per-slot BLAS scene addresses
  uint8_t *lvp;        // the structure
  uint8_t *scene;      // its RTU scene
  uint32_t ir_leaf_bytes;
  uint32_t leaves_end; // IR offset where the box nodes start
  uint32_t leaf_stride;
  uint32_t leaves_off;

  const uint8_t *box(uint32_t index) const {
    return ir + leaves_end + index * kIrBoxBytes;
  }

  // An IR child: a leaf slot or a box node, and its bounds.
  bool is_leaf(uint32_t id) const {
    return (id & ~3u) < leaves_end;
  }
  const float *bounds(uint32_t id) const {
    return reinterpret_cast<const float *>(ir + (id & ~3u));
  }

  // A TLAS instance record names its BLAS's scene by the address the driver
  // resolved for the slot; an instance without one keeps a zero cull mask.
  void write_instance(uint32_t slot, uint8_t *rec) const {
    const uint8_t *node = lvp + arg->lvp_leaves + slot * kLvpInstBytes;
    const uint64_t blas_scene = ld64(blas + 8 * slot);
    for (uint32_t k = 0; k < 12; ++k) {
      st32(rec + 4 * k, ld32(node + kLvpInstWto + 4 * k));
    }
    const uint32_t cm = ld32(node + kLvpInstCustom);
    const uint32_t mask = blas_scene ? (cm >> 24) : 0u;
    const uint32_t cull = mask | (inst_flags(ld32(node + kLvpInstSbt)) << RTU_INST_FLAGS_SHIFT) | (uint32_t(blas_scene >> 32) << RTU_INST_BLAS_HI_SHIFT);
    st32(rec + RTU_BVH_INSTANCE_BLAS_OFF, uint32_t(blas_scene));
    st32(rec + RTU_BVH_INSTANCE_CUSTOM_OFF, cm & 0xffffffu);
    st32(rec + RTU_BVH_INSTANCE_ID_OFF, ld32(node + kLvpInstId));
    st32(rec + RTU_BVH_INSTANCE_CULL_OFF, cull);
    // The instance table: lavapipe's node, for gl_InstanceID's builtins.
    uint8_t *entry = scene - (ld32(node + kLvpInstId) + 1u) * PIPE_AS_INST_ENTRY_BYTES;
    for (uint32_t k = 0; k < kLvpInstBytes / 4; ++k) {
      st32(entry + 4 * k, ld32(node + 4 * k));
    }
  }

  // The leaf for IR leaf slot `slot`; returns its scene offset.
  uint32_t write_leaf(uint32_t slot) const {
    const uint32_t off = leaves_off + slot * leaf_stride;
    uint8_t *p = scene + off;
    const uint8_t *n = ir + slot * ir_leaf_bytes;
    switch (arg->geometry) {
    case PIPE_AS_GEOM_TRIANGLES: {
      const uint32_t geom = ld32(n + kIrTriGeom);
      st32(p + 0, RTU_BVH_KIND_LEAF_TRI | (1u << RTU_BVH_COUNT_SHIFT));
      st32(p + 4, geom);
      st32(p + 8, 0);
      st32(p + 12, ld32(n + kIrTriId));
      for (uint32_t k = 0; k < 9; ++k) {
        st32(p + RTU_BVH_LEAF_HDR_BYTES + 4 * k, ld32(n + kIrTriCoords + 4 * k));
      }
      st32(p + RTU_BVH_LEAF_HDR_BYTES + 36, (geom & kGeometryOpaque) ? RTU_BVH_FLAG_OPAQUE : 0u);
    } break;
    case PIPE_AS_GEOM_AABBS: {
      const uint32_t geom = ld32(n + kIrAabbGeom);
      st32(p + 0, RTU_BVH_KIND_LEAF_PROC | (1u << RTU_BVH_COUNT_SHIFT));
      st32(p + 4, geom);
      st32(p + 8, RTU_BVH_FLAG_PROCEDURAL | ((geom & kGeometryOpaque) ? RTU_BVH_FLAG_OPAQUE : 0u));
      st32(p + 12, ld32(n + kIrAabbPrim));
      for (uint32_t k = 0; k < 6; ++k) {
        st32(p + RTU_BVH_LEAF_HDR_BYTES + 4 * k, ld32(n + 4 * k));
      }
    } break;
    default: {
      st32(p + 0, RTU_BVH_KIND_LEAF_INST | (1u << RTU_BVH_COUNT_SHIFT));
      st32(p + 4, 0);
      st32(p + 8, 0);
      st32(p + 12, 0);
      write_instance(slot, p + RTU_BVH_LEAF_HDR_BYTES);
    } break;
    }
    return off;
  }

  // Open box node `b` into at most four children; returns their count.
  uint32_t gather(uint32_t b, uint32_t *kids) const {
    uint32_t n = 0;
    for (uint32_t c = 0; c < 2; ++c) {
      const uint32_t id = ld32(box(b) + kIrBoxChildren + 4 * c);
      if (id != kIrInvalid) {
        kids[n++] = id;
      }
    }
    while (n < 4) {
      int best = -1;
      float best_area = -1.f;
      for (uint32_t i = 0; i < n; ++i) {
        if (is_leaf(kids[i])) {
          continue;
        }
        const float a = half_area(bounds(kids[i]));
        if (a > best_area) {
          best_area = a;
          best = int(i);
        }
      }
      if (best < 0) {
        break;
      }
      const uint8_t *bn = ir + (kids[best] & ~3u);
      uint32_t sub[2], m = 0;
      for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t id = ld32(bn + kIrBoxChildren + 4 * c);
        if (id != kIrInvalid) {
          sub[m++] = id;
        }
      }
      for (uint32_t i = uint32_t(best); i + 1 < n; ++i) {
        kids[i] = kids[i + 1];
      }
      --n;
      for (uint32_t i = 0; i < m; ++i) {
        kids[n++] = sub[i];
      }
    }
    return n;
  }

  // The wide node over `kids`; internal children take the offsets `next`.
  void write_node(uint32_t off, const uint32_t *kids, uint32_t n, uint32_t next) const {
    uint8_t *p = scene + off;
    float mn[3] = {3.4e38f, 3.4e38f, 3.4e38f}, mx[3] = {-3.4e38f, -3.4e38f, -3.4e38f};
    for (uint32_t i = 0; i < n; ++i) {
      const float *bb = bounds(kids[i]);
      for (uint32_t a = 0; a < 3; ++a) {
        mn[a] = fmin2(mn[a], bb[a]);
        mx[a] = fmax2(mx[a], bb[3 + a]);
      }
    }
    int e[3] = {-126, -126, -126};
    if (n) {
      for (uint32_t a = 0; a < 3; ++a) {
        e[a] = choose_exp(mn[a], mx[a]);
      }
    } else {
      mn[0] = mn[1] = mn[2] = 0.f;
    }
    st32(p, RTU_BVH_KIND_INTERNAL | (n << RTU_BVH_COUNT_SHIFT));
    for (uint32_t a = 0; a < 3; ++a) {
      stf(p + RTU_BVH_NODE_ORIGIN_OFF + 4 * a, mn[a]);
    }
    st32(p + RTU_BVH_NODE_EXP_OFF, (uint32_t(uint8_t(int8_t(e[0])))) | (uint32_t(uint8_t(int8_t(e[1]))) << 8) | (uint32_t(uint8_t(int8_t(e[2]))) << 16));
    uint8_t q[24] = {};
    for (uint32_t i = 0; i < 4; ++i) {
      uint32_t cw = RTU_BVH_CHILD_EMPTY;
      if (i < n) {
        const float *bb = bounds(kids[i]);
        for (uint32_t a = 0; a < 3; ++a) {
          q[3 * i + a] = uint8_t(quant(bb[a], mn[a], e[a], false));
          q[12 + 3 * i + a] = uint8_t(quant(bb[3 + a], mn[a], e[a], true));
        }
        if (is_leaf(kids[i])) {
          cw = write_leaf((kids[i] & ~3u) / ir_leaf_bytes) | RTU_BVH_CHILD_LEAF_FLAG;
        } else {
          cw = next;
          next += PIPE_AS_NODE_BYTES;
        }
      }
      st32(p + RTU_BVH_NODE_CHILD_OFF + 4 * i, cw);
    }
    for (uint32_t k = 0; k < 6; ++k) {
      uint32_t w = uint32_t(q[4 * k]) | (uint32_t(q[4 * k + 1]) << 8) | (uint32_t(q[4 * k + 2]) << 16) | (uint32_t(q[4 * k + 3]) << 24);
      st32(p + RTU_BVH_NODE_CHILD_OFF + 16 + 4 * k, w);
    }
  }
};

} // namespace gfx_as

__kernel void as_k(pipe_as_arg_t *__UNIFORM__ arg) {
  using namespace gfx_as;
  const uint32_t tid = threadIdx.x, T = blockDim.x;

  Encoder enc;
  enc.arg = arg;
  enc.lvp = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(arg->dst_addr));
  enc.blas = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(arg->blas_addr));
  enc.scene = enc.lvp + arg->scene_off;
  enc.leaf_stride = PIPE_AS_LEAF_STRIDE(arg->geometry);
  enc.leaves_off = pipe_as_leaves_off(arg->leaf_count);

  // Every leaf slot, an instance's included, whether or not the tree references it.
  if (arg->op == PIPE_AS_RELINK) {
    for (uint32_t i = tid; i < arg->leaf_count; i += T) {
      uint8_t *p = enc.scene + enc.leaves_off + i * enc.leaf_stride;
      if ((ld32(p) & 0xffu) == RTU_BVH_KIND_LEAF_INST) {
        enc.write_instance(i, p + RTU_BVH_LEAF_HDR_BYTES);
      }
    }
    return;
  }

  enc.ir = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(arg->ir_addr));
  const uint8_t *irh = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(arg->ir_header_addr));
  enc.ir_leaf_bytes = arg->geometry == PIPE_AS_GEOM_TRIANGLES ? kIrTriBytes
                      : arg->geometry == PIPE_AS_GEOM_AABBS   ? kIrAabbBytes
                                                              : kIrInstBytes;
  enc.leaves_end = arg->leaf_count * enc.ir_leaf_bytes;
  const uint32_t active = ld32(irh + kIrHdrActive);
  const uint32_t internal = ld32(irh + kIrHdrInternal);
  const uint32_t region = pipe_as_scene_bytes(arg->geometry, arg->leaf_count);

  if (tid == 0) {
    const bool empty = active == 0 || internal == 0;
    st32(enc.scene + 0, empty ? 0u : RTU_BVH_BLAS_ROOT_OFF);
    st32(enc.scene + 4, empty ? uint32_t(RTU_SCENE_KIND_TRI_LIST) : uint32_t(RTU_SCENE_KIND_BVH4));
    st32(enc.scene + 8, empty ? 0u : region);
    st32(enc.scene + 12, empty ? 0u : active);
  }
  for (uint32_t i = tid; i < arg->leaf_count; i += T) {
    st32(enc.scene + enc.leaves_off + i * enc.leaf_stride, 0u);
  }
  if (active == 0 || internal == 0) {
    return;
  }

  // Level by level: `cur` holds the level's box nodes, whose wide nodes sit at
  // consecutive offsets from `base`; their internal children go to `nxt`.
  uint32_t *cur = reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(arg->scratch_addr));
  uint32_t *nxt = cur + arg->leaf_count + 2u;
  uint32_t *scan = nxt + arg->leaf_count + 2u;
  if (tid == 0) {
    cur[0] = internal - 1u;
  }
  vx_fence();
  __syncthreads();
  uint32_t n = 1, base = pipe_as_nodes_off();
  while (n) {
    const uint32_t level_end = base + n * PIPE_AS_NODE_BYTES;
    uint32_t pushed = 0;
    for (uint32_t c0 = 0; c0 < n; c0 += T) {
      const uint32_t i = c0 + tid;
      uint32_t kids[4], nk = 0, ni = 0;
      if (i < n) {
        nk = enc.gather(cur[i], kids);
        for (uint32_t k = 0; k < nk; ++k) {
          ni += enc.is_leaf(kids[k]) ? 0u : 1u;
        }
      }
      uint32_t total;
      const uint32_t at = pushed + cta_exclusive(scan, tid, T, ni, &total);
      if (i < n) {
        enc.write_node(base + i * PIPE_AS_NODE_BYTES, kids, nk,
                       level_end + at * PIPE_AS_NODE_BYTES);
        uint32_t s = at;
        for (uint32_t k = 0; k < nk; ++k) {
          if (!enc.is_leaf(kids[k])) {
            nxt[s++] = ((kids[k] & ~3u) - enc.leaves_end) / kIrBoxBytes;
          }
        }
      }
      pushed += total;
    }
    vx_fence();
    __syncthreads();
    uint32_t *t = cur;
    cur = nxt;
    nxt = t;
    base = level_end;
    n = pushed;
  }
  vx_fence();
}
