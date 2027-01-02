//!/bin/bash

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

`ifndef VX_OM_PKG_VH
`define VX_OM_PKG_VH

`include "VX_om_define.vh"

package VX_om_pkg;

// OM field widths and depth/stencil masks, derived from the VX_types value
// leaves — RTL-owned sizing, not part of the HW<->SW contract header.
localparam OM_DEPTH_FUNC_BITS = `CLOG2(`VX_OM_DEPTH_FUNC_NOTEQUAL + 1);
localparam OM_STENCIL_OP_BITS = `CLOG2(`VX_OM_STENCIL_OP_DECR_WRAP + 1);
localparam OM_BLEND_MODE_BITS = `CLOG2(`VX_OM_BLEND_MODE_LOGICOP + 1);
localparam OM_BLEND_FUNC_BITS = `CLOG2(`VX_OM_BLEND_FUNC_ALPHA_SAT + 1);
localparam OM_LOGIC_OP_BITS   = `CLOG2(`VX_OM_LOGIC_OP_SET + 1);
// Colour formats the merger stores (the narrow ones it packs and unpacks).
localparam OM_CFMT_BITS       = `CLOG2(`VX_OM_COLOR_FORMAT_A1R5G5B5 + 1);
localparam OM_PITCH_BITS      = `VX_OM_PITCH_BITS;
localparam OM_DEPTH_MASK      = (1 << `VX_OM_DEPTH_BITS) - 1;
// Width of an aperture shift amount (xbits/ybits hold a log2 dimension).
localparam OM_APERTURE_BITS_W = `CLOG2(`VX_OM_DIM_BITS + 1);
localparam OM_STENCIL_MASK    = (1 << `VX_OM_STENCIL_BITS) - 1;
// Index of the colour attachment a fragment targets.
localparam OM_RT_IDX_BITS     = `CLOG2(`VX_OM_MAX_RT);
// Samples of a multisampled pixel, each in its own image of an attachment, a
// sample stride (in words) after the previous one.
localparam OM_MSAA_SAMPLES    = 4;
localparam OM_SAMPLE_STRIDE_BITS = 30;
// The draw's early-Z mode (VX_OM_EARLYZ_*).
localparam OM_EARLYZ_MODE_BITS = 2;

typedef struct packed {
    logic [31:0] argb;
} om_color_t;

// Per-attachment state. A pass has several colour attachments and one
// depth/stencil attachment, so only these fields multiply; everything in
// om_dcrs_t below is shared and stays single.
typedef struct packed {
    logic [`OM_ADDR_BITS-1:0]           cbuf_addr;
    logic [OM_PITCH_BITS-1:0]           cbuf_pitch;
    logic [OM_SAMPLE_STRIDE_BITS-1:0]   cbuf_sample_stride;
    logic [3:0]                         cbuf_writemask;
    logic [OM_CFMT_BITS-1:0]            cbuf_format;

    logic                               blend_enable;
    logic [OM_BLEND_MODE_BITS-1:0]      blend_mode_rgb;
    logic [OM_BLEND_MODE_BITS-1:0]      blend_mode_a;
    logic [OM_BLEND_FUNC_BITS-1:0]      blend_src_rgb;
    logic [OM_BLEND_FUNC_BITS-1:0]      blend_src_a;
    logic [OM_BLEND_FUNC_BITS-1:0]      blend_dst_rgb;
    logic [OM_BLEND_FUNC_BITS-1:0]      blend_dst_a;
    om_color_t                          blend_const;

    logic [OM_LOGIC_OP_BITS-1:0]        logic_op;
} om_rt_dcrs_t;

// Shared state. This struct is broadcast from the OM core to every ingress in
// the cluster, so it carries only what an ingress or the depth/stencil stage
// needs -- the per-attachment block above travels separately.
typedef struct packed {
    logic [`OM_ADDR_BITS-1:0]           zbuf_addr;
    logic [OM_PITCH_BITS-1:0]           zbuf_pitch;
    logic [OM_SAMPLE_STRIDE_BITS-1:0]   zbuf_sample_stride;

    logic                               depth_enable;
    logic [OM_DEPTH_FUNC_BITS-1:0]      depth_func;
    logic                               depth_writemask;
    // D32F: the depth word holds the float, compared as its ordered key, with
    // no stencil; a colour+depth pair carries face and attachment in its
    // address. D32F_S8 adds the stencil in the next word of an 8-byte texel.
    logic                               depth_float;
    logic                               depth_stencil_word;
    // D16: a 2-byte texel holding the key's top 16 bits, read back widened by
    // replicating its high byte; no stencil.
    logic                               depth_d16;
    // S8: a 1-byte texel holding the stencil alone.
    logic                               depth_s8;

    logic [1:0]                         stencil_enable;
    logic [1:0][OM_DEPTH_FUNC_BITS-1:0] stencil_func;
    logic [1:0][OM_STENCIL_OP_BITS-1:0] stencil_zpass;
    logic [1:0][OM_STENCIL_OP_BITS-1:0] stencil_zfail;
    logic [1:0][OM_STENCIL_OP_BITS-1:0] stencil_fail;
    logic [1:0][`VX_OM_STENCIL_BITS-1:0] stencil_ref;
    logic [1:0][`VX_OM_STENCIL_BITS-1:0] stencil_mask;
    logic [1:0][`VX_OM_STENCIL_BITS-1:0] stencil_writemask;

    // Fragment-export aperture (see VX_types.toml [dcr_om]). Shift-only encoding,
    // so the ingress decodes an offset into (face, y, x) by bit-slicing rather
    // than dividing.
    logic [OM_APERTURE_BITS_W-1:0]      aperture_xbits;
    logic [OM_APERTURE_BITS_W-1:0]      aperture_ybits;
    logic [1:0]                         aperture_record_shift;  // 2 = one word, 3 = colour+depth
    logic                               aperture_depth_only;    // disambiguates the one-word modes

    // OM_MSAA_SAMPLES per pixel: a fragment names one sample k and travels the
    // merger as column x*4 + k.
    logic                               msaa;
} om_dcrs_t;

endpackage

`endif // VX_OM_PKG_VH
