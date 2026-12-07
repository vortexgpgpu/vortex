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
//
// vortex::raytrace — RTU host library. The host-side
// responsibilities for the RTU are two: transcoding an acceleration structure
// into the CW-BVH<W> byte layout the RTU walks (build_bvh_scene), and
// programming the per-dispatch VX_DCR_RTU_* block (config_t / program). Both
// live here so the runtime owns the scene format and dispatch config while the
// kernel sees only the per-ray ISA (sw/kernel/include/vx_raytrace.h).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <rtu_cfg.h>     // shared host/device CW-BVH format constants
#include <VX_types.h>    // VX_DCR_RTU_*
#include <vortex.h>      // vx_device_h, vx_dcr_write

namespace vortex {
namespace raytrace {

namespace detail {

// VX_DCR_RTU_CONFIG bit layout: scene_kind [3:0] | bvh_width [7:4] |
// cull_defaults [15:8]. Local packing offsets for this host-only helper.
static constexpr uint32_t RTU_CFG_SCENE_KIND_LSB = 0;
static constexpr uint32_t RTU_CFG_BVH_WIDTH_LSB  = 4;
static constexpr uint32_t RTU_CFG_CULL_LSB       = 8;

// Pack the VX_DCR_RTU_CONFIG word (scene_kind / bvh_width / cull defaults).
inline uint32_t pack_config(uint32_t scene_kind, uint32_t bvh_width,
                            uint32_t cull_defaults) {
  return (scene_kind    << RTU_CFG_SCENE_KIND_LSB)
       | (bvh_width     << RTU_CFG_BVH_WIDTH_LSB)
       | (cull_defaults << RTU_CFG_CULL_LSB);
}

// ── CW-BVH<W> builder ───────────────────────────────────────────────────
//
// Builds a real spatial hierarchy (internal nodes) over the host triangle
// list via top-down binned-SAH partitioning, then serializes it as the
// CW-BVH<W> byte layout the device walker consumes. The valuable,
// HW-faithful part is the internal-node tree + quantized child AABBs: the
// walker box-tests each child, descends nearest-first, and prunes whole
// sub-trees — exactly the cost the RTU is built to amortize.
//
// Leaves hold ONE triangle. The leaf format reports gl_PrimitiveID as
// `prim_base + within_leaf_index`, so a multi-triangle leaf can only preserve
// Vulkan primitive IDs when its triangles are a contiguous ascending run of
// source indices — which spatial SAH partitioning does not produce. One tri
// per leaf sets prim_base to the source index directly, so the reported
// primitive ID is always exact. Multi-tri leaf clustering (denser trees,
// fewer leaf fetches) needs a per-leaf primitive-ID remap field — a format
// extension — and is the documented follow-up.
class BvhBuilder {
public:
  BvhBuilder(const host_tri_t* tris, uint32_t geom, uint32_t width,
             std::vector<uint8_t>& out)
      : tris_(tris), geom_(geom), W_(width), out_(out) {}

  // Returns the byte offset of the root node, or UINT32_MAX on overflow.
  uint32_t build(uint32_t tri_count) {
    boxes_.resize(tri_count);
    std::vector<uint32_t> idx(tri_count);
    for (uint32_t i = 0; i < tri_count; ++i) {
      idx[i] = i;
      compute_box(i);
    }
    NodeRef root = build_node(idx);
    return overflow_ ? UINT32_MAX : root.offset;
  }

private:
  struct TriBox { float mn[3], mx[3], c[3]; };
  struct NodeRef { uint32_t offset; float mn[3], mx[3]; bool is_leaf; };

  void compute_box(uint32_t ti) {
    const host_tri_t& s = tris_[ti];
    const float* v[3] = { s.v0, s.v1, s.v2 };
    TriBox& b = boxes_[ti];
    for (int a = 0; a < 3; ++a) {
      b.mn[a] = std::min(v[0][a], std::min(v[1][a], v[2][a]));
      b.mx[a] = std::max(v[0][a], std::max(v[1][a], v[2][a]));
      b.c[a]  = (b.mn[a] + b.mx[a]) * 0.5f;
    }
  }

  static float half_area(const float mn[3], const float mx[3]) {
    float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
    if (dx < 0) dx = 0;
    if (dy < 0) dy = 0;
    if (dz < 0) dz = 0;
    return dx * dy + dy * dz + dz * dx;
  }

  // Append a single-triangle leaf (16 B header + 40 B triangle).
  NodeRef emit_leaf(uint32_t ti) {
    uint32_t off = (uint32_t)out_.size();
    uint8_t buf[RTU_BVH_LEAF_HDR_BYTES + RTU_BVH_TRI_STRIDE] = {0};
    uint32_t kind = RTU_BVH_KIND_LEAF_TRI | (1u << RTU_BVH_COUNT_SHIFT);
    std::memcpy(buf + 0,  &kind, 4);
    std::memcpy(buf + 4,  &geom_, 4);
    // flags(+8) = 0; prim_base(+12) = source index → exact gl_PrimitiveID.
    std::memcpy(buf + 12, &ti, 4);
    const host_tri_t& s = tris_[ti];
    float verts[9] = { s.v0[0], s.v0[1], s.v0[2],
                       s.v1[0], s.v1[1], s.v1[2],
                       s.v2[0], s.v2[1], s.v2[2] };
    std::memcpy(buf + RTU_BVH_LEAF_HDR_BYTES, verts, sizeof(verts));
    std::memcpy(buf + RTU_BVH_LEAF_HDR_BYTES + 36, &s.flags, 4);
    out_.insert(out_.end(), buf, buf + sizeof(buf));

    NodeRef r; r.offset = off; r.is_leaf = true;
    for (int a = 0; a < 3; ++a) { r.mn[a] = boxes_[ti].mn[a]; r.mx[a] = boxes_[ti].mx[a]; }
    return r;
  }

  // Append an internal node over up to W children, quantizing each child AABB
  // about a common origin (= node min) and per-axis exponent. Quantization is
  // CONSERVATIVE: min rounds down, max rounds up, so the walker's reconstructed
  // child box always contains the true child box (never culls a real hit).
  NodeRef emit_internal(const NodeRef* ch, uint32_t n) {
    float mn[3] = { ch[0].mn[0], ch[0].mn[1], ch[0].mn[2] };
    float mx[3] = { ch[0].mx[0], ch[0].mx[1], ch[0].mx[2] };
    for (uint32_t i = 1; i < n; ++i)
      for (int a = 0; a < 3; ++a) {
        mn[a] = std::min(mn[a], ch[i].mn[a]);
        mx[a] = std::max(mx[a], ch[i].mx[a]);
      }

    int8_t ex[3];
    float  step[3];
    for (int a = 0; a < 3; ++a) {
      float ext = mx[a] - mn[a];
      int e = 0;
      if (ext > 0.f) {
        // smallest e with 2^e >= ext/255 → ceil(ext/2^e) <= 255 (fits uint8).
        std::frexp(ext / 255.0f, &e);
        if (e < -127) e = -127;
        if (e >  127) e =  127;
      }
      ex[a]   = (int8_t)e;
      step[a] = std::ldexp(1.0f, e);
    }

    uint32_t node_bytes = (W_ == 6) ? RTU_BVH_NODE6_BYTES : RTU_BVH_NODE4_BYTES;
    uint32_t off = (uint32_t)out_.size();
    std::vector<uint8_t> buf(node_bytes, 0);
    uint32_t kind = RTU_BVH_KIND_INTERNAL | (n << RTU_BVH_COUNT_SHIFT);
    std::memcpy(buf.data() + 0, &kind, 4);
    std::memcpy(buf.data() + RTU_BVH_NODE_ORIGIN_OFF, mn, 12);
    std::memcpy(buf.data() + RTU_BVH_NODE_EXP_OFF, ex, 3);

    uint32_t child_off = RTU_BVH_NODE_CHILD_OFF;
    uint32_t qmin_off  = child_off + 4 * W_;
    uint32_t qmax_off  = qmin_off  + 3 * W_;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t co = ch[i].offset
                  | (ch[i].is_leaf ? RTU_BVH_CHILD_LEAF_FLAG : 0u);
      std::memcpy(buf.data() + child_off + 4 * i, &co, 4);
      for (int a = 0; a < 3; ++a) {
        int qmn = (int)std::floor((ch[i].mn[a] - mn[a]) / step[a]);
        int qmx = (int)std::ceil ((ch[i].mx[a] - mn[a]) / step[a]);
        if (qmn < 0)     qmn = 0;
        if (qmn > 255)   qmn = 255;
        if (qmx < qmn)   qmx = qmn;
        if (qmx > 255)   qmx = 255;
        buf[qmin_off + 3 * i + a] = (uint8_t)qmn;
        buf[qmax_off + 3 * i + a] = (uint8_t)qmx;
      }
    }
    out_.insert(out_.end(), buf.begin(), buf.end());

    NodeRef r; r.offset = off; r.is_leaf = false;
    for (int a = 0; a < 3; ++a) { r.mn[a] = mn[a]; r.mx[a] = mx[a]; }
    return r;
  }

  // Binned-SAH binary partition of `in` (size >= 2) into A, B (both non-empty).
  // Falls back to an index median when centroids coincide or SAH degenerates,
  // so the recursion always makes progress toward single-triangle leaves.
  void split2(const std::vector<uint32_t>& in,
              std::vector<uint32_t>& A, std::vector<uint32_t>& B) {
    float cmn[3] = { boxes_[in[0]].c[0], boxes_[in[0]].c[1], boxes_[in[0]].c[2] };
    float cmx[3] = { cmn[0], cmn[1], cmn[2] };
    for (uint32_t ti : in)
      for (int a = 0; a < 3; ++a) {
        cmn[a] = std::min(cmn[a], boxes_[ti].c[a]);
        cmx[a] = std::max(cmx[a], boxes_[ti].c[a]);
      }
    int axis = 0;
    float ext = cmx[0] - cmn[0];
    for (int a = 1; a < 3; ++a)
      if (cmx[a] - cmn[a] > ext) { ext = cmx[a] - cmn[a]; axis = a; }

    if (ext <= 0.f) { median_split(in, A, B); return; }

    constexpr int NB = 12;
    struct Bin { int count; float mn[3], mx[3]; };
    Bin bins[NB];
    for (int b = 0; b < NB; ++b) {
      bins[b].count = 0;
      for (int a = 0; a < 3; ++a) { bins[b].mn[a] = 1e30f; bins[b].mx[a] = -1e30f; }
    }
    float k = NB * (1.f - 1e-5f) / ext;
    auto bin_of = [&](uint32_t ti) {
      int b = (int)(k * (boxes_[ti].c[axis] - cmn[axis]));
      return b < 0 ? 0 : (b >= NB ? NB - 1 : b);
    };
    for (uint32_t ti : in) {
      Bin& bn = bins[bin_of(ti)];
      ++bn.count;
      for (int a = 0; a < 3; ++a) {
        bn.mn[a] = std::min(bn.mn[a], boxes_[ti].mn[a]);
        bn.mx[a] = std::max(bn.mx[a], boxes_[ti].mx[a]);
      }
    }

    // Sweep split planes 1..NB-1; SAH cost = Al*Nl + Ar*Nr.
    float l_area[NB], r_area[NB];
    int   l_cnt[NB],  r_cnt[NB];
    {
      float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
      int cnt = 0;
      for (int b = 0; b < NB; ++b) {
        if (bins[b].count) {
          cnt += bins[b].count;
          for (int a = 0; a < 3; ++a) {
            mn[a] = std::min(mn[a], bins[b].mn[a]);
            mx[a] = std::max(mx[a], bins[b].mx[a]);
          }
        }
        l_cnt[b] = cnt; l_area[b] = cnt ? half_area(mn, mx) : 0.f;
      }
    }
    {
      float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
      int cnt = 0;
      for (int b = NB - 1; b >= 0; --b) {
        if (bins[b].count) {
          cnt += bins[b].count;
          for (int a = 0; a < 3; ++a) {
            mn[a] = std::min(mn[a], bins[b].mn[a]);
            mx[a] = std::max(mx[a], bins[b].mx[a]);
          }
        }
        r_cnt[b] = cnt; r_area[b] = cnt ? half_area(mn, mx) : 0.f;
      }
    }
    int   best_plane = -1;
    float best_cost  = 1e30f;
    for (int p = 1; p < NB; ++p) {
      if (l_cnt[p - 1] == 0 || r_cnt[p] == 0) continue;
      float cost = l_area[p - 1] * l_cnt[p - 1] + r_area[p] * r_cnt[p];
      if (cost < best_cost) { best_cost = cost; best_plane = p; }
    }
    if (best_plane < 0) { median_split(in, A, B); return; }

    for (uint32_t ti : in)
      (bin_of(ti) < best_plane ? A : B).push_back(ti);
    if (A.empty() || B.empty()) { A.clear(); B.clear(); median_split(in, A, B); }
  }

  // Split `in` at its index median (sorted ascending) — always progresses.
  void median_split(const std::vector<uint32_t>& in,
                    std::vector<uint32_t>& A, std::vector<uint32_t>& B) {
    std::vector<uint32_t> s(in);
    std::sort(s.begin(), s.end());
    size_t half = s.size() / 2;
    A.assign(s.begin(), s.begin() + half);
    B.assign(s.begin() + half, s.end());
  }

  // Recursive top-down build. A leaf for a single triangle; otherwise split
  // into up to W groups (repeated binary SAH on the largest group) and emit
  // one internal node over their roots.
  NodeRef build_node(const std::vector<uint32_t>& idx) {
    if (overflow_ || out_.size() > RTU_BVH_MAX_SCENE_BYTES) {
      overflow_ = true;
      return emit_leaf(idx[0]);  // bail safely; caller checks overflow_
    }
    if (idx.size() == 1)
      return emit_leaf(idx[0]);

    std::vector<std::vector<uint32_t>> groups;
    groups.push_back(idx);
    // Repeatedly split the largest splittable (size >= 2) group until we have W.
    while (groups.size() < W_) {
      int pick = -1; size_t best = 1;
      for (size_t g = 0; g < groups.size(); ++g)
        if (groups[g].size() > best) { best = groups[g].size(); pick = (int)g; }
      if (pick < 0) break;  // every group is a single triangle
      std::vector<uint32_t> a, b;
      split2(groups[pick], a, b);
      groups[pick] = std::move(a);
      groups.push_back(std::move(b));
    }

    NodeRef ch[6] = {};
    uint32_t n = 0;
    for (auto& g : groups)
      if (!g.empty()) ch[n++] = build_node(g);
    return emit_internal(ch, n);
  }

  const host_tri_t*    tris_;
  uint32_t             geom_;
  uint32_t             W_;
  std::vector<uint8_t>& out_;
  std::vector<TriBox>  boxes_;
  bool                 overflow_ = false;
};

// The world->object matrix an instance record carries: the inverse of the
// host's object->world 3x4 affine, in double, rounded once.
inline void world_to_object(const float otw[12], float wto[12]) {
  const double a = otw[0], b = otw[1], c = otw[2];
  const double d = otw[4], e = otw[5], f = otw[6];
  const double g = otw[8], h = otw[9], k = otw[10];
  const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
  const double inv = (det != 0.0) ? 1.0 / det : 0.0;
  const double r[9] = { (e * k - f * h) * inv, (c * h - b * k) * inv, (b * f - c * e) * inv,
                        (f * g - d * k) * inv, (a * k - c * g) * inv, (c * d - a * f) * inv,
                        (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv };
  for (int i = 0; i < 3; ++i) {
    double t = 0.0;
    for (int j = 0; j < 3; ++j) {
      wto[i * 4 + j] = float(r[i * 3 + j]);
      t -= r[i * 3 + j] * double(otw[j * 4 + 3]);
    }
    wto[i * 4 + 3] = float(t);
  }
}

} // namespace detail

// ── Host-side scene preparation ─────────────────────────────────────────
//
// Transcode a host acceleration structure into the CW-BVH<W> byte layout the
// RTU walks. W = 4 (scene_kind=BVH4) or 6 (scene_kind=BVH6). Emits the same
// bytes the device walker consumes, so the host builder
// and the device share one format. A single triangle yields a one-leaf scene
// (root IS the leaf); two or more triangles build a real binned-SAH internal-
// node hierarchy with quantized child AABBs (detail::BvhBuilder). The root sits
// at RTU_BVH_BLAS_ROOT_OFF, so the scene can also serve as a BLAS an instance
// names by address. Returns false for empty input or a scene that exceeds the
// walker's pre-fetch budget.
namespace detail {

template <uint32_t W>
inline bool build_blas_image(const host_bvh_t &src, std::vector<uint8_t> &out) {
  static_assert(W == 4 || W == 6, "CW-BVH width must be 4 or 6");
  if (src.tri_count == 0 || src.tris == nullptr)
    return false;
  const uint32_t scene_kind = (W == 6) ? RTU_SCENE_KIND_BVH6 : RTU_SCENE_KIND_BVH4;
  const uint32_t root_slot = (W == 6) ? RTU_BVH_NODE6_BYTES : RTU_BVH_NODE4_BYTES;

  // Header, then the root's slot; the rest is appended in post-order (children
  // before parents), so the root is built last and moved into its slot. Nothing
  // but the header refers to the root.
  out.assign(RTU_BVH_BLAS_ROOT_OFF + root_slot, 0);
  BvhBuilder builder(src.tris, src.geometry_index, W, out);
  uint32_t built = builder.build(src.tri_count);
  if (built == UINT32_MAX) { // exceeded RTU_BVH_MAX_SCENE_BYTES
    out.clear();
    return false;
  }
  std::memmove(out.data() + RTU_BVH_BLAS_ROOT_OFF, out.data() + built, out.size() - built);
  out.resize(built);

  uint32_t hdr[4] = {RTU_BVH_BLAS_ROOT_OFF, scene_kind,
                     (uint32_t)out.size(), src.tri_count};
  std::memcpy(out.data(), hdr, sizeof(hdr));
  return true;
}

} // namespace detail

template <uint32_t W>
inline bool build_bvh_scene(const host_bvh_t &src,
                            std::vector<uint8_t> &out_scene,
                            uint64_t &out_root_offset) {
  if (!detail::build_blas_image<W>(src, out_scene)) {
    return false;
  }
  out_root_offset = RTU_BVH_BLAS_ROOT_OFF;
  return true;
}

// ── Host TLAS (two-level) builder ───────────────────────────────────────
//
// Transcode a two-level acceleration structure into the CW-BVH<W> byte layout:
// a root LEAF_INST leaf holding one instance record per instance, each naming
// a per-geometry BLAS built by detail::build_blas_image. The walker descends
// the LEAF_INST leaf, applies each instance's inverse transform, and traverses
// the named BLAS in object space. Distinct BLAS geometries are emitted once,
// RTU_BVH_BLAS_ALIGN aligned after the TLAS, and may be shared by several
// instances. A record names its BLAS by device address, which is not known
// until the image has a buffer: until relocate_tlas_scene() it holds the BLAS's
// offset in the image. Returns false on empty input or pre-fetch-budget
// overflow.
template <uint32_t W>
inline bool build_tlas_scene(const host_tlas_t& src,
                             std::vector<uint8_t>& out_scene,
                             uint64_t& out_root_offset) {
  static_assert(W == 4 || W == 6, "CW-BVH width must be 4 or 6");
  if (src.instance_count == 0 || src.instances == nullptr
      || src.blas_count == 0 || src.blases == nullptr)
    return false;

  const uint32_t scene_kind = (W == 6) ? RTU_SCENE_KIND_BVH6 : RTU_SCENE_KIND_BVH4;

  // Layout: [16 B scene header][LEAF_INST leaf: 16 B header + N*64 B instances]
  //         [BLAS images...]. The instance leaf is the root (offset 16).
  const uint32_t root_off = RTU_BVH_SCENE_HDR_BYTES;
  const uint32_t insts_off = root_off + RTU_BVH_LEAF_HDR_BYTES;
  const uint32_t tlas_end = insts_off + src.instance_count * RTU_BVH_INSTANCE_STRIDE;

  out_scene.assign(tlas_end, 0);

  uint32_t hdr0[4] = { root_off, scene_kind, 0, src.instance_count };
  std::memcpy(out_scene.data(), hdr0, sizeof(hdr0));

  uint32_t kind = RTU_BVH_KIND_LEAF_INST
                | (src.instance_count << RTU_BVH_COUNT_SHIFT);
  std::memcpy(out_scene.data() + root_off, &kind, 4);

  // Each distinct BLAS once, at its own aligned offset.
  std::vector<uint32_t> blas_off(src.blas_count, UINT32_MAX);
  for (uint32_t b = 0; b < src.blas_count; ++b) {
    std::vector<uint8_t> img;
    if (!detail::build_blas_image<W>(src.blases[b], img)) {
      out_scene.clear();
      return false;
    }
    const uint32_t off = (uint32_t)((out_scene.size() + RTU_BVH_BLAS_ALIGN - 1) & ~(size_t)(RTU_BVH_BLAS_ALIGN - 1));
    out_scene.resize(off, 0);
    out_scene.insert(out_scene.end(), img.begin(), img.end());
    blas_off[b] = off;
  }

  for (uint32_t i = 0; i < src.instance_count; ++i) {
    const host_instance_t& in = src.instances[i];
    if (in.blas_index >= src.blas_count) { out_scene.clear(); return false; }
    uint8_t* rec = out_scene.data() + insts_off + i * RTU_BVH_INSTANCE_STRIDE;
    float wto[12];
    detail::world_to_object(in.xform, wto);
    std::memcpy(rec, wto, sizeof(wto));
    uint32_t boff = blas_off[in.blas_index];
    uint32_t cid   = in.custom_id;
    uint32_t iid   = in.instance_id;
    // cull_mask low byte + instance flags in bits 15..8.
    uint32_t cull  = uint32_t(in.cull_mask)
                   | (uint32_t(in.flags) << RTU_INST_FLAGS_SHIFT);
    std::memcpy(rec + RTU_BVH_INSTANCE_BLAS_OFF, &boff, 4);
    std::memcpy(rec + RTU_BVH_INSTANCE_CUSTOM_OFF, &cid, 4);
    std::memcpy(rec + RTU_BVH_INSTANCE_ID_OFF, &iid, 4);
    std::memcpy(rec + RTU_BVH_INSTANCE_CULL_OFF, &cull, 4);
  }

  // scene_bytes covers the TLAS; each BLAS carries its own.
  std::memcpy(out_scene.data() + 8, &tlas_end, 4);
  if (out_scene.size() > RTU_BVH_MAX_SCENE_BYTES) {
    out_scene.clear();
    return false;
  }

  out_root_offset = root_off;
  return true;
}

// Set an instance record's BLAS address.
inline void set_instance_blas(uint8_t *rec, uint64_t addr) {
  uint32_t lo = (uint32_t)addr, cull = 0;
  std::memcpy(&cull, rec + RTU_BVH_INSTANCE_CULL_OFF, 4);
  cull = (cull & ((1u << RTU_INST_BLAS_HI_SHIFT) - 1u)) | ((uint32_t)(addr >> 32) << RTU_INST_BLAS_HI_SHIFT);
  std::memcpy(rec + RTU_BVH_INSTANCE_BLAS_OFF, &lo, 4);
  std::memcpy(rec + RTU_BVH_INSTANCE_CULL_OFF, &cull, 4);
}

// Bind a build_tlas_scene() image to the device address `base` it is uploaded
// to: every record's BLAS offset becomes the BLAS's address.
inline void relocate_tlas_scene(std::vector<uint8_t> &scene, uint64_t base) {
  uint32_t count = 0;
  std::memcpy(&count, scene.data() + 12, 4);
  uint8_t *recs = scene.data() + RTU_BVH_SCENE_HDR_BYTES + RTU_BVH_LEAF_HDR_BYTES;
  for (uint32_t i = 0; i < count; ++i) {
    uint8_t *rec = recs + i * RTU_BVH_INSTANCE_STRIDE;
    uint32_t off = 0;
    std::memcpy(&off, rec + RTU_BVH_INSTANCE_BLAS_OFF, 4);
    set_instance_blas(rec, base + off);
  }
}

// ── Flat-walker scene (RTU_BVH_WIDTH = 0) ───────────────────────────────
//
// The flat walker reads a TLAS: a 16 B header (word0 = instance count, word1 =
// RTU_SCENE_KIND_TLAS), 64 B instance records (a 3x4 row-major world-to-object
// transform, then the BLAS's scene offset @48, the custom index @52 and the
// cull mask with the instance flags above it @56), and each instance's BLAS:
// a triangle list (16 B header, word0 = triangle count, then 40 B triangle
// records). wrap_flat_scene turns a plain triangle list into that scene: one
// instance with the identity transform and cull mask 0xff, its BLAS on the
// next 64 B boundary, so the triangles keep their offsets within a line.
inline void wrap_flat_scene(std::vector<uint8_t> &scene) {
  constexpr uint32_t kHdrBytes = 16, kBlasOff = 128;
  constexpr uint32_t kInstBlasOff = 48;
  std::vector<uint8_t> out(kBlasOff + scene.size(), 0);
  const uint32_t hdr[4] = {1u, RTU_SCENE_KIND_TLAS, 0u, 0u};
  std::memcpy(out.data(), hdr, sizeof(hdr));
  const float xform[12] = {1.f, 0.f, 0.f, 0.f,
                           0.f, 1.f, 0.f, 0.f,
                           0.f, 0.f, 1.f, 0.f};
  std::memcpy(out.data() + kHdrBytes, xform, sizeof(xform));
  const uint32_t tail[3] = {kBlasOff, 0u, 0xffu};  // BLAS offset, custom, cull
  std::memcpy(out.data() + kHdrBytes + kInstBlasOff, tail, sizeof(tail));
  std::memcpy(out.data() + kBlasOff, scene.data(), scene.size());
  scene.swap(out);
}

// ── Per-dispatch configuration (programs VX_DCR_RTU_* once per launch) ──

struct config_t {
  uint32_t scene_kind     = RTU_SCENE_KIND_BVH4;
  uint32_t bvh_width      = 4;
  uint32_t cull_defaults  = 0;
  uint64_t callback_entry = 0;  // mtvec dispatcher PC
  uint32_t reform_thresh  = 0;  // reformation threshold
};

// Write the config to the VX_DCR_RTU_* block. Call before vx_start. Returns the
// first non-zero vx_dcr_write status, or 0 on success.
inline int program(vx_device_h dev, const config_t& cfg) {
  int ret;
#define VX_RTU__W(reg, val) do { ret = vx_dcr_write(dev, (reg), (val)); if (ret) return ret; } while (0)
  VX_RTU__W(VX_DCR_RTU_CONFIG,
            detail::pack_config(cfg.scene_kind, cfg.bvh_width, cfg.cull_defaults));
  VX_RTU__W(VX_DCR_RTU_CB_ENTRY_LO, (uint32_t)(cfg.callback_entry & 0xffffffffu));
  VX_RTU__W(VX_DCR_RTU_CB_ENTRY_HI, (uint32_t)(cfg.callback_entry >> 32));
  VX_RTU__W(VX_DCR_RTU_REFORM_THRESH, cfg.reform_thresh);
#undef VX_RTU__W
  return 0;
}

} // namespace raytrace
} // namespace vortex
