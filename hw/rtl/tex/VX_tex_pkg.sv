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

`ifndef VX_TEX_PKG_VH
`define VX_TEX_PKG_VH

`include "VX_tex_define.vh"

package VX_tex_pkg;

// TEX_STAGE_BITS is owned by VX_gpu_pkg (it sizes the core op-args stage field);
// the tex CSR struct below reuses it. TEX_NUM_LEVELS is owned there too, since
// it sizes the unit's memory port count.
import VX_gpu_pkg::TEX_STAGE_BITS;
import VX_gpu_pkg::TEX_NUM_LEVELS;

// TEX field widths, derived locally from the VX_types value leaves rather than
// exported as generated contract macros.
localparam TEX_LOD_BITS    = `CLOG2(`VX_TEX_LOD_MAX + 1);
// The whole lod operand: the level (an integer, or under mip-linear fixed point
// with the blend weight in the low VX_TEX_LOD_FRAC_BITS), then the gather
// fields, the lane's filter overrides and its array layer.
localparam TEX_ARG_BITS    = `VX_TEX_ARG_LAYER_SHIFT + `VX_TEX_ARG_LAYER_BITS;
localparam TEX_FILTER_BITS = `CLOG2(`VX_TEX_FILTER_MIP_LINEAR + 1);   // mag/min + mip bit
// The formats the unit reads: the FF colour formats keep their VX_TEX_FORMAT_*
// codes, and the depth formats a vx_tex_cmp compares take the three above them
// (VX_tex_dcr maps the register's value), so the code stays four bits wide.
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
// With the TEX format extension the code is the register's own (VX_TEX_FORMAT_*,
// seven bits): the formats it adds keep their numbers, and so do the depth ones.
localparam TEX_FORMAT_BITS = 7;
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D16  = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_D16);
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D32F = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_D32F);
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D24  = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_D24);
// VX_DCR_TEX_LAYOUT as the unit keeps it: CANONICAL, ALIGN_Y, ALIGN_X, ROW_ALIGN.
localparam TEX_LAYOUT_BITS = 3 + `VX_TEX_LAYOUT_ROW_ALIGN_BITS;
typedef struct packed {
    logic                                       canonical;
    logic                                       align_y;
    logic                                       align_x;
    logic [`VX_TEX_LAYOUT_ROW_ALIGN_BITS-1:0]   row_align;
} tex_layout_t;
`else
localparam TEX_FORMAT_BITS = 4;
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D16  = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_FF_MAX + 1);
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D32F = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_FF_MAX + 2);
localparam logic [TEX_FORMAT_BITS-1:0] TEX_FMT_D24  = TEX_FORMAT_BITS'(`VX_TEX_FORMAT_FF_MAX + 3);
`endif
localparam TEX_CMP_BITS    = `VX_TEX_FILTER_COMPARE_BITS;
localparam TEX_WRAP_BITS   = `CLOG2(`VX_TEX_WRAP_MIRROR_CLAMP + 1);
localparam TEX_DIM_W       = `VX_TEX_DIM_BITS + 1;                // mip-0 texels, up to 2^DIM_BITS

// vx_tex_cmp's reference as VX_tex_compare reads it, prepared one register
// ahead of the texels (tex_cmp_ref_prep): the reference clamped to [0, 1] as a
// 0.48 fixed-point fraction (fx), its f32 key in the total order (key), the key
// a border tap compares against (bkey: as given under D32F, else clamped, a NaN
// taken as 0), and the clamp and NaN flags.
typedef struct packed {
    logic [47:0] fx;
    logic [31:0] key;
    logic [31:0] bkey;
    logic        le0;
    logic        ge1;
    logic        nan;
    logic        bnan;
} tex_cmp_ref_t;

function automatic tex_cmp_ref_t tex_cmp_ref_prep(input logic [31:0] ref_bits, input logic f32);
    tex_cmp_ref_t o;
    logic [7:0]   e;
    logic [22:0]  m;
    logic [23:0]  sig;
    o   = '0;
    e   = ref_bits[30:23];
    m   = ref_bits[22:0];
    o.nan = (e == 8'hff) && (m != '0);
    o.le0 = ref_bits[31] || (ref_bits[30:0] == '0) || o.nan;
    // ref >= 1 exactly when e >= 127 (1.0's mantissa is zero)
    o.ge1 = ~o.le0 && (e[7] || (&e[6:0]));
    // ref = sig * 2^(max(e, 1) - 150), so its 0.48 fraction is sig * 2^(e - 102):
    // bits [149:102] of sig << e. fx is read only when 0 < ref < 1 (e <= 126),
    // and a denormal's (e = 0) is 0 either way.
    sig  = {(e != '0), m};
    o.fx = 48'((151'(sig) << e[6:0]) >> 102);
    // an f32's key in the total order, -0 and +0 both taking +0's
    o.key  = (ref_bits[30:0] == '0) ? 32'h80000000
           : (ref_bits[31] ? ~ref_bits : {1'b1, ref_bits[30:0]});
    o.bkey = f32 ? o.key : (o.le0 ? 32'h80000000 : (o.ge1 ? 32'hBF800000 : o.key));
    o.bnan = f32 && o.nan;
    return o;
endfunction

// a tap's two compares (VX_tex_compare): as floats (lt_f/eq_f/gt_f, all clear
// when unordered) and as a unorm (lt_u/eq_u; greater when neither), and which
// one the tap takes
typedef struct packed {
    logic use_f;
    logic lt_f;
    logic eq_f;
    logic gt_f;
    logic lt_u;
    logic eq_u;
} tex_cmp_raw_t;

// the tap's relation {gt, eq, lt}
function automatic logic [2:0] tex_cmp_rel(input tex_cmp_raw_t r);
    logic use_f;
`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=10: every tap takes the unorm
    // compare, a D32F texel and a border tap too
    use_f = r.use_f && (`VX_DBG_TEX_OPT_BAD != 10);
`else
    use_f = r.use_f;
`endif
    return use_f ? {r.gt_f, r.eq_f, r.lt_f} : {~r.lt_u && ~r.eq_u, r.eq_u, r.lt_u};
endfunction

// a relation tested against VX_OM_DEPTH_FUNC_*; an unordered tap passes only
// ALWAYS and NOTEQUAL
function automatic logic tex_cmp_pass(input logic [TEX_CMP_BITS-1:0] func, input logic [2:0] rel);
    logic p;
    case (func)
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_NEVER):    p = 1'b0;
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_LESS):     p = rel[0];
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_EQUAL):    p = rel[1];
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_LEQUAL):   p = rel[0] || rel[1];
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_GREATER):  p = rel[2];
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_NOTEQUAL): p = ~rel[1];
        TEX_CMP_BITS'(`VX_OM_DEPTH_FUNC_GEQUAL):   p = rel[2] || rel[1];
        default:                                   p = 1'b1;   // ALWAYS
    endcase
    return p;
endfunction

typedef struct packed {
    logic [(`VX_TEX_LOD_MAX+1)-1:0][`TEX_MIPOFF_BITS-1:0] mipoff;
    logic [1:0][TEX_DIM_W-1:0]     dims;
    logic [1:0][TEX_WRAP_BITS-1:0] wraps;
    logic [`TEX_ADDR_BITS-1:0]     baseaddr;
    logic [TEX_FORMAT_BITS-1:0]    format;
    logic [TEX_FILTER_BITS-1:0]    filter;
    // Weighted average, or the min/max of the nonzero-weight taps.
    logic [1:0]                    reduction;
    // vx_tex_cmp's compare function (VX_OM_DEPTH_FUNC_*).
    logic [TEX_CMP_BITS-1:0]       compare;
    // Colour a tap outside [0,1) returns on an axis that wraps to a border; for
    // a vx_tex_cmp, the border tap's depth as an f32.
    logic [31:0]                   border;
    // Bytes between array layers; a lane's layer field steps its base by it.
    logic [31:0]                   layer_stride;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // The canonical layout (VX_DCR_TEX_LAYOUT).
    tex_layout_t                   layout;
`endif
} tex_dcrs_t;

typedef struct packed {
    logic [TEX_STAGE_BITS-1:0] stage;
} tex_csrs_t;

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
// The narrow uncompressed formats the unit decodes to A8R8G8B8.
function automatic logic tex_fmt_narrow_raw(input logic [TEX_FORMAT_BITS-1:0] f);
    case (f)
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BGRA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BGRX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B5G6R5_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R5G6B5_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R5G5B5A1_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B5G5R5A1_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A1B5G5R5_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A1R5G5B5_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A4R4G4B4_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A4B4G4R4_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_B4G4R4A4_PACK16),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A8_UNORM): return 1'b1;
    default: return 1'b0;
    endcase
endfunction

// A block-compressed format: a texel is one of the 16 of a 4x4 block.
function automatic logic tex_fmt_block(input logic [TEX_FORMAT_BITS-1:0] f);
    return (f >= TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1)) && (f <= TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7_SRGB));
endfunction

// A wide format: its taps are two halves, its samples take the wide filter
// (gfx_tex TEX_FMT_CLASS_WIDE2/WIDE4).
function automatic logic tex_fmt_wide(input logic [TEX_FORMAT_BITS-1:0] f);
    case (f)
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R16F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG16F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC4SN),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC5SN),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R8SN),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RG8SN),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA16F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R11G11B10F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGB9E5),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6UF),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6SF),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8A8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1A_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC2_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC3_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA8SN): return 1'b1;
    default: return 1'b0;
    endcase
endfunction

// A four-channel wide format: a sample takes two ops, (R,G) then the PAIR op
// (B,A) (gfx_tex TEX_FMT_CLASS_WIDE4).
function automatic logic tex_fmt_wide4(input logic [TEX_FORMAT_BITS-1:0] f);
    case (f)
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA16F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_R11G11B10F),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGB9E5),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6UF),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6SF),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGB8A8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRA8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SRGBX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_SBGRX8),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC1A_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC2_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC3_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7_SRGB),
    TEX_FORMAT_BITS'(`VX_TEX_FORMAT_RGBA8SN): return 1'b1;
    default: return 1'b0;
    endcase
endfunction

// A format the unit reads with the extension (VX_tex_dcr keeps it; any other
// decodes as A8R8G8B8): the narrow uncompressed formats, BC1-BC5 and the wide
// formats; BC6H and BC7 with VX_CFG_TEX_FMT_BPTC.
function automatic logic tex_fmt_supported(input logic [TEX_FORMAT_BITS-1:0] f);
`ifdef VX_CFG_TEX_FMT_BPTC_ENABLE
    return tex_fmt_narrow_raw(f) || tex_fmt_block(f) || tex_fmt_wide(f);
`else
    return (tex_fmt_narrow_raw(f) || tex_fmt_block(f) || tex_fmt_wide(f))
        && (f != TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6UF)) && (f != TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC6SF))
        && (f != TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7)) && (f != TEX_FORMAT_BITS'(`VX_TEX_FORMAT_BC7_SRGB));
`endif
endfunction

`include "VX_tex_fmt_fns.vh"
`endif

// VX_DCR_TEX_FORMAT's write decode, for a descriptor's FORMAT word: the depth
// formats map to their codes, and a format the unit does not read decodes as
// A8R8G8B8. (VX_tex_dcr keeps its own copy inline: as a function call there,
// Beacon maps the DCR write one level deeper.)
function automatic logic [TEX_FORMAT_BITS-1:0] tex_format_clamp(input logic [31:0] v);
    case (v)
    `VX_TEX_FORMAT_D16:  return TEX_FMT_D16;
    `VX_TEX_FORMAT_D32F: return TEX_FMT_D32F;
    `VX_TEX_FORMAT_D24:  return TEX_FMT_D24;
    default: return ((v <= `VX_TEX_FORMAT_FF_MAX)
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                  || ((v < 32'(2 ** TEX_FORMAT_BITS)) && tex_fmt_supported(v[TEX_FORMAT_BITS-1:0]))
                `endif
                  ) ? v[TEX_FORMAT_BITS-1:0] : TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A8R8G8B8);
    endcase
endfunction

`ifdef EXT_TEX_DESC_ENABLE
// A descriptor slot's stage state: the tex_dcrs_t fields a descriptor loads, and
// its base's low 6 bits, which the layer-offset term adds (ADDR keeps base >> 6
// and the level offsets stay raw). On FPGA the level offsets sit in
// VX_tex_desc's per-lane banks instead.
typedef struct packed {
`ifdef ASIC
    logic [(`VX_TEX_LOD_MAX+1)-1:0][`TEX_MIPOFF_BITS-1:0] mipoff;
`endif
    logic [1:0][TEX_DIM_W-1:0]     dims;
    logic [1:0][TEX_WRAP_BITS-1:0] wraps;
    logic [`TEX_ADDR_BITS-1:0]     baseaddr;
    logic [5:0]                    base_lo;
    logic [TEX_FORMAT_BITS-1:0]    format;
    logic [TEX_FILTER_BITS-1:0]    filter;
    logic [1:0]                    reduction;
    logic [31:0]                   border;
    tex_layout_t                   layout;
} tex_desc_slot_t;

// The slot as the core's stage-state select sees it: LAYER_STRIDE carries
// base & 63 (the layer operand of a descriptor head is 1), no compare.
function automatic tex_dcrs_t tex_desc_slot_dcrs(input tex_desc_slot_t s);
    tex_dcrs_t d;
    d = '0;
`ifdef ASIC
    d.mipoff       = s.mipoff;
`endif
    d.dims         = s.dims;
    d.wraps        = s.wraps;
    d.baseaddr     = s.baseaddr;
    d.format       = s.format;
    d.filter       = s.filter;
    d.reduction    = s.reduction;
    d.border       = s.border;
    d.layer_stride = 32'(s.base_lo);
    d.layout       = s.layout;
    return d;
endfunction
`endif

endpackage

`endif // VX_TEX_PKG_VH
