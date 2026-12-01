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

`include "VX_tex_define.vh"

module VX_tex_core import VX_gpu_pkg::*; import VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1,
    parameter TAG_WIDTH = 1
) (
    `SCOPE_IO_DECL

    input wire  clk,
    input wire  reset,

    // PERF
`ifdef PERF_ENABLE
    VX_tex_perf_if.master   perf_tex_if,
`endif

    VX_mem_bus_if.master    cache_bus_if [TCACHE_NUM_REQS],

    VX_dcr_bus_if.slave     dcr_bus_if,

`ifdef EXT_TEX_DESC_ENABLE
    // the tcache flush (level-held): empties the descriptor slots
    input wire              desc_flush,
`endif

    VX_tex_bus_if.slave     tex_bus_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam BLEND_FRAC_W = (TEX_NUM_LEVELS * 2 * NUM_LANES * `TEX_BLEND_FRAC);
    localparam LODFRAC_W = (NUM_LANES * `VX_TEX_LOD_FRAC_BITS);
    localparam BORDER_W = (TEX_NUM_LEVELS * 4 * NUM_LANES);
    localparam FLIP_W   = (NUM_LANES * 2);
    // Per lane: gather enable and the component it returns.
    localparam GATHER_W = (NUM_LANES * 3);
    // The stage's reduction rides with the gather fields to the sampler.
    localparam RED_W = 2;
    // vx_tex_cmp: its flag, compare function and the slot holding its per-lane
    // references (one slot per request the unit can have in flight; the
    // references stay in the slot, off the request path).
    localparam REF_SLOTS = `VX_CFG_TEX_REQ_QUEUE_SIZE;
    localparam SLOT_W = `LOG2UP(REF_SLOTS);
    localparam CMP_W = 1 + TEX_CMP_BITS + SLOT_W;
    localparam W_ADDR_BITS = `TEX_ADDR_BITS + 6;
    // The pass replay: a mip-linear sample runs as two passes of the one
    // bilinear datapath, a pair sharing an id until the sampler has blended
    // its second pass; each pass carries {mip-linear, its level, the pair id}.
    localparam PAIRS = `TEX_TRI_PAIRS;
    localparam PAIRW = `LOG2UP(PAIRS);
    localparam XT_W  = 2 + PAIRW;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    localparam LAYOUT_W = TEX_LAYOUT_BITS + NUM_LANES * `VX_TEX_ARG_LAYER_BITS;
    // each lane's channel pair (VX_TEX_ARG_PAIR) rides above the tag to the
    // decoder slot
    localparam PAIR_W = NUM_LANES;
    // The pair buffer (TEX_PAIR_BUF): PB_E entries of a four-channel sample's
    // operands and its filtered B,A. A first op runs one more pass for B,A
    // (its lanes' PAIR bits set), which carries {first op, entry, generation}
    // (PB_W) to the sampler and returns its result to the entry.
    localparam PAIRBUF = `TEX_PAIR_BUF;
    localparam PB_E    = `TEX_PAIR_ENTRIES;
    localparam PB_IW   = `LOG2UP(PB_E);
    localparam PB_GW   = 2;
    localparam PB_W    = 1 + PB_IW + PB_GW;
`else
    localparam LAYOUT_W = 0;
    localparam PAIR_W = 0;
    localparam PB_W   = 0;
`endif
    localparam TAPW   = 32;
    localparam INFO_W = PAIR_W + PB_W + XT_W + TAG_WIDTH + CMP_W + RED_W + GATHER_W + TEX_FORMAT_BITS + 32;
    // the part of it in the info field to the sampler; the pairs and each
    // lane's tap filter ride above it (WIDE_W), for the wide filter
    localparam INFO_S_W = INFO_W - PAIR_W;
    localparam WIDE_W = 2 * PAIR_W;

    // DCRs

    wire [NUM_LANES-1:0][1:0][TEX_LOD_BITS-1:0]     sel_miplevel, pipe_miplevel;
    wire [NUM_LANES-1:0][TEX_LOD_BITS-1:0]          sel_mipbase;
    wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] sel_mipoff, pipe_mipoff;
    tex_dcrs_t tex_dcrs, dcr_dcrs;
`ifndef ASIC
    // On FPGA the mip offsets come from VX_tex_dcr's table copies.
    `UNUSED_VAR (tex_dcrs.mipoff)
    wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] dcr_mipoff;
`endif

    VX_tex_dcr #(
        .INSTANCE_ID (`SFORMATF(("%s-dcr", INSTANCE_ID))),
        .NUM_STAGES  (`VX_TEX_STAGE_COUNT),
        .NUM_LANES   (NUM_LANES)
    ) tex_dcr (
        .clk        (clk),
        .reset      (reset),
        .dcr_bus_if (dcr_bus_if),
        .stage      (tex_bus_if.req_data.stage),
        .tex_dcrs   (dcr_dcrs),
        .mip_level  (sel_mipbase),
    `ifdef ASIC
        `UNUSED_PIN (mip_off)
    `else
        .mip_off    (dcr_mipoff)
    `endif
    );

    // Descriptor mode: a head naming a descriptor resolves in VX_tex_desc (one
    // compare cycle, or a fill), then enters with its slot's stage state in
    // place of a DCR stage's; a DCR-stage head enters as before.
`ifdef EXT_TEX_DESC_ENABLE
    localparam DSLOT_W = `LOG2UP(`TEX_DESC_SLOTS);
    wire req_desc = tex_bus_if.req_data.desc;
    wire desc_resolved, desc_fin;
    wire [DSLOT_W-1:0] desc_slot;
    tex_desc_slot_t desc_state;
    wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] desc_mipoff;
    // a descriptor head waits until it is resolved
    wire d_ok = ~req_desc || desc_resolved;
    assign tex_dcrs = req_desc ? tex_desc_slot_dcrs(desc_state) : dcr_dcrs;
`ifndef ASIC
    assign sel_mipoff = req_desc ? desc_mipoff : dcr_mipoff;
`else
    `UNUSED_VAR (desc_mipoff)
`endif
`else
    // read only by the TEX_FMT layer select and the pair buffer's key
    wire req_desc = 1'b0;
    `UNUSED_VAR (req_desc)
    wire d_ok = 1'b1;
    assign tex_dcrs = dcr_dcrs;
`ifndef ASIC
    assign sel_mipoff = dcr_mipoff;
`endif
`endif

    // Texture stage select

    wire                                        req_valid;
    wire [NUM_LANES-1:0]                        req_mask, pipe_mask;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0]   req_filter, sel_filter;
    wire [TEX_FORMAT_BITS-1:0]                 req_format;
    wire [RED_W-1:0]                            req_reduction;
    wire [1:0][TEX_WRAP_BITS-1:0]              req_wraps;
    wire [1:0][TEX_DIM_W-1:0]               req_dims;
    // sel_baseaddr / pipe_loff: a lane's layer offset (layer * LAYER_STRIDE, 0
    // under the canonical layout), taken at the input; the texture's base is
    // added behind the pipe register, so the input's product and that sum
    // are not one path (ASAP7: 33 levels from the request port)
    wire [NUM_LANES-1:0][W_ADDR_BITS-1:0]       req_baseaddr, sel_baseaddr, pipe_loff;
    wire [NUM_LANES-1:0][`VX_TEX_ARG_LAYER_BITS-1:0] sel_lmul;
    wire [NUM_LANES-1:0][W_ADDR_BITS-1:0]       sel_loff0;
    wire [`TEX_ADDR_BITS-1:0]                   pipe_base;
    wire [NUM_LANES-1:0][2:0]                   req_gather, sel_gather;
    wire [31:0]                                 req_bordercolor;
    wire [1:0][NUM_LANES-1:0][31:0]             req_coords;
    // the levels a pass reads (one), and both levels a sample may read
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][TEX_LOD_BITS-1:0] req_miplevel;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][`TEX_MIPOFF_BITS-1:0] req_mipoff;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] req_lodfrac, sel_lodfrac;
    wire [TAG_WIDTH-1:0]                        req_tag;
    wire [XT_W-1:0]                             req_xt;
    wire [CMP_W-1:0]                            req_cmpinfo;
    wire                                        req_ready;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    tex_layout_t                                req_layout;
    wire [NUM_LANES-1:0][`VX_TEX_ARG_LAYER_BITS-1:0] req_layer, sel_layer;
    wire [NUM_LANES-1:0]                        req_pair, sel_pair, pipe_pair;
    wire [PB_W-1:0]                             req_pb, sel_pb, pipe_pb;
`endif

    // vx_tex_cmp: the reference rides in the lod lane, so the lod fields come
    // from above the coordinates, which are sign-extended from their top bit.
    wire req_cmp = tex_bus_if.req_data.cmp;
    wire [1:0][NUM_LANES-1:0][31:0] sel_coords;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cmp_coords
        for (genvar k = 0; k < 2; ++k) begin : g_k
            wire [31:0] c = tex_bus_if.req_data.coords[k][i];
            assign sel_coords[k][i] = req_cmp ? 32'($signed(c[`VX_TEX_CMP_COORD_BITS-1:0])) : c;
        end
    end

    // Both levels a sample can read are selected here and ride the pipe
    // register, whose pass replay issues one per pass. A lane may carry its own
    // filter -- the shader's min/mag decision and whether it blends levels --
    // and its array layer in the operand's upper fields; otherwise the stage's
    // FILTER applies and the layer is 0.
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mip_sel
        wire [31:0] cu = tex_bus_if.req_data.coords[0][i];
        wire [31:0] cv = tex_bus_if.req_data.coords[1][i];
        wire [TEX_ARG_BITS-1:0] arg_cmp =
              TEX_ARG_BITS'(cv[`VX_TEX_CMP_V_LEVEL_SHIFT +: TEX_LOD_BITS])
            | (TEX_ARG_BITS'(cv[`VX_TEX_CMP_V_LANE_FILTER]) << `VX_TEX_ARG_LANE_FILTER)
            | (TEX_ARG_BITS'(cv[`VX_TEX_CMP_V_BILINEAR]) << `VX_TEX_ARG_BILINEAR)
            | (TEX_ARG_BITS'(cu[`VX_TEX_CMP_U_LAYER_SHIFT +: `VX_TEX_CMP_LAYER_BITS]) << `VX_TEX_ARG_LAYER_SHIFT);
        `UNUSED_VAR (cu[`VX_TEX_CMP_U_LAYER_SHIFT-1:0])
        `UNUSED_VAR (cv[`VX_TEX_CMP_V_LEVEL_SHIFT-1:0])
        wire [TEX_ARG_BITS-1:0] arg = req_cmp ? arg_cmp : tex_bus_if.req_data.lod[i];
        // A gather reads the bilinear footprint of one level, whatever the filter.
        wire gather = arg[`VX_TEX_ARG_GATHER];
        assign sel_gather[i] = {gather, arg[`VX_TEX_ARG_GATHER_COMP +: 2]};
        // A compare samples one level; the shader blends two for MIP_LINEAR.
        wire [TEX_FILTER_BITS-1:0] lane_filter = gather ? TEX_FILTER_BITS'(`VX_TEX_FILTER_BILINEAR)
                             : arg[`VX_TEX_ARG_LANE_FILTER]
                             ? {arg[`VX_TEX_ARG_MIP_LINEAR], arg[`VX_TEX_ARG_BILINEAR]}
                             : tex_dcrs.filter;
        assign sel_filter[i] = {lane_filter[TEX_FILTER_BITS-1] & ~req_cmp, lane_filter[TEX_FILTER_BITS-2:0]};
        wire mip_linear = sel_filter[i][TEX_FILTER_BITS-1];
    `ifdef VX_DBG_TEX_LAYER_FAULT
        // Known-bad control for CI negative cases (never synthesized): every
        // sample reads layer 0, as a sampler that drops the layer field would.
        wire [`VX_TEX_ARG_LAYER_BITS-1:0] layer = '0;
        `UNUSED_VAR (arg[`VX_TEX_ARG_LAYER_SHIFT +: `VX_TEX_ARG_LAYER_BITS])
    `else
        wire [`VX_TEX_ARG_LAYER_BITS-1:0] layer = arg[`VX_TEX_ARG_LAYER_SHIFT +: `VX_TEX_ARG_LAYER_BITS];
    `endif
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        // Under the canonical layout a layer spans the level's own rows, so
        // VX_tex_addr adds its offset per level (sel_layer); otherwise
        // LAYER_STRIDE steps the base as before.
        // (the multiplier's layer operand under TEX_XCUTS: 0 under the
        // canonical layout; otherwise the product is taken here, as before)
        // A descriptor slot's LAYER_STRIDE is its base & 63 and its layer
        // operand 1, so the same product (XCUT_IN) or arm adds the base's low
        // bits that ADDR (base >> 6) drops.
        assign sel_lmul[i]  = req_desc ? `VX_TEX_ARG_LAYER_BITS'(1)
                            : (tex_dcrs.layout.canonical ? '0 : layer);
        assign sel_loff0[i] = req_desc ? W_ADDR_BITS'(tex_dcrs.layer_stride[5:0])
                            : tex_dcrs.layout.canonical ? W_ADDR_BITS'(0)
                            : W_ADDR_BITS'(layer * W_ADDR_BITS'(tex_dcrs.layer_stride));
        assign sel_layer[i] = tex_dcrs.layout.canonical ? layer : '0;
    `else
        assign sel_lmul[i]  = layer;
        assign sel_loff0[i] = W_ADDR_BITS'(layer * W_ADDR_BITS'(tex_dcrs.layer_stride));
    `endif
        `UNUSED_VAR (arg[`VX_TEX_ARG_LANE_FILTER-1:`VX_TEX_ARG_GATHER+1])
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        assign sel_pair[i] = arg[`VX_TEX_ARG_PAIR];
    `else
        `UNUSED_VAR (arg[`VX_TEX_ARG_LAYER_SHIFT-1:`VX_TEX_ARG_MIP_LINEAR+1])
    `endif
        // The lod operand names an integer level, except under mip-linear where
        // it is fixed-point: the level in the high bits and the weight between
        // it and the next above in the low ones. A caller that never asks for a
        // blend therefore never has to know about the fractional form.
        wire [TEX_LOD_BITS-1:0] level_lo = mip_linear
            ? arg[`VX_TEX_LOD_FRAC_BITS +: TEX_LOD_BITS]
            : arg[TEX_LOD_BITS-1:0];
        // The top of the chain has no level above it, so the upper set repeats
        // the lower one and the weight then blends a value with itself. The
        // increment is as wide as the table index, so left alone it would wrap
        // to entry zero and blend the smallest level with the largest.
        wire at_top = (level_lo == TEX_LOD_BITS'(`VX_TEX_LOD_MAX));
    `ifdef EXT_TEX_DESC_ENABLE
        // the DCR mip table is addressed from the DCR stage alone, as without
        // descriptor mode (a descriptor head's offsets come from VX_tex_desc,
        // read a cycle earlier), so its path gains no select
        wire [TEX_FILTER_BITS-1:0] dcr_lane_filter = gather ? TEX_FILTER_BITS'(`VX_TEX_FILTER_BILINEAR)
                             : arg[`VX_TEX_ARG_LANE_FILTER]
                             ? {arg[`VX_TEX_ARG_MIP_LINEAR], arg[`VX_TEX_ARG_BILINEAR]}
                             : dcr_dcrs.filter;
        wire dcr_mip_linear = dcr_lane_filter[TEX_FILTER_BITS-1] & ~req_cmp;
        assign sel_mipbase[i] = dcr_mip_linear ? arg[`VX_TEX_LOD_FRAC_BITS +: TEX_LOD_BITS]
                                               : arg[TEX_LOD_BITS-1:0];
    `else
        assign sel_mipbase[i] = level_lo;
    `endif
        assign sel_miplevel[i][0] = level_lo;
        assign sel_miplevel[i][1] = at_top ? level_lo : (level_lo + TEX_LOD_BITS'(1));
    `ifdef ASIC
        assign sel_mipoff[i][0] = tex_dcrs.mipoff[sel_miplevel[i][0]];
        assign sel_mipoff[i][1] = tex_dcrs.mipoff[sel_miplevel[i][1]];
    `endif
        assign sel_lodfrac[i] = mip_linear ? arg[0 +: `VX_TEX_LOD_FRAC_BITS]
                                           : `VX_TEX_LOD_FRAC_BITS'(0);
    end

    // A compare's references wait in a slot until its taps reach the sampler,
    // which reads them there. A compare is held while every slot is taken.
    wire [SLOT_W-1:0] ref_waddr, ref_raddr;
    wire [NUM_LANES-1:0][31:0] ref_rdata;
    wire ref_full, ref_release;
    wire in_valid, in_ready;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // the pair buffer: a PAIR op matching a finished first op is answered
    // from it (pb_hit), one matching a first op still in flight waits (pb_wait)
    wire pb_hit, pb_wait, pb_byp_ready;
    assign in_valid = tex_bus_if.req_valid && d_ok && ~(req_cmp && ref_full) && ~pb_hit && ~pb_wait;
    assign tex_bus_if.req_ready = d_ok && (pb_hit ? pb_byp_ready : (in_ready && ~(req_cmp && ref_full) && ~pb_wait));
`else
    assign in_valid = tex_bus_if.req_valid && d_ok && ~(req_cmp && ref_full);
    assign tex_bus_if.req_ready = d_ok && in_ready && ~(req_cmp && ref_full);
`endif
    wire ref_acquire = in_valid && in_ready && req_cmp;

    // TEX_XCUTS (FPGA only): each lane's reference is stored with its 0.48
    // fraction (tex_cmp_ref_prep's fx, format independent), so the sampler's
    // input does not shift it behind the slot read
    localparam REFFX_W = `TEX_XCUT_FX ? 48 : 0;
    wire [NUM_LANES-1:0][47:0] ref_wfx, ref_rfx;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ref_fx
        tex_cmp_ref_t p;
        assign p = tex_cmp_ref_prep(tex_bus_if.req_data.lod[i], 1'b0);
        assign ref_wfx[i] = p.fx;
        `UNUSED_VAR ({p.key, p.bkey, p.le0, p.ge1, p.nan, p.bnan})
    end
    wire [NUM_LANES-1:0][31:0] ref_rraw;
    if (`TEX_XCUT_FX) begin : g_ref_x
        wire [NUM_LANES-1:0][31+REFFX_W:0] ref_rd;
        VX_index_buffer #(
            .DATAW (NUM_LANES * (32 + REFFX_W)),
            .SIZE  (REF_SLOTS)
        ) ref_store (
            .clk          (clk),
            .reset        (reset),
            .acquire_en   (ref_acquire),
            .write_addr   (ref_waddr),
            .write_data   ({ref_wfx, tex_bus_if.req_data.lod}),
            .read_data    (ref_rd),
            .read_addr    (ref_raddr),
            .release_en   (ref_release),
            .full         (ref_full),
            `UNUSED_PIN (empty)
        );
        assign {ref_rfx, ref_rraw} = ref_rd;
    end else begin : g_ref_n
        VX_index_buffer #(
            .DATAW (NUM_LANES * 32),
            .SIZE  (REF_SLOTS)
        ) ref_store (
            .clk          (clk),
            .reset        (reset),
            .acquire_en   (ref_acquire),
            .write_addr   (ref_waddr),
            .write_data   (tex_bus_if.req_data.lod),
            .read_data    (ref_rraw),
            .read_addr    (ref_raddr),
            .release_en   (ref_release),
            .full         (ref_full),
            `UNUSED_PIN (empty)
        );
        assign ref_rfx = '0;
        `UNUSED_VAR (ref_wfx)
    end
    assign ref_rdata = ref_rraw;

    // a sample blends two levels when an active lane has a level fraction
    wire [NUM_LANES-1:0] sel_tri_l;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_tri
        assign sel_tri_l[i] = tex_bus_if.req_data.mask[i] && (sel_lodfrac[i] != '0);
    end
    wire sel_tri = (| sel_tri_l);

    wire pipe_valid, pipe_ready, pipe_tri;

    // the pipe register's fields around the layer offset
    localparam PR_LO_W = 32 + NUM_LANES * (2 * 32 + `VX_TEX_LOD_FRAC_BITS + 2 * (TEX_LOD_BITS + `TEX_MIPOFF_BITS)) + TAG_WIDTH;
    localparam PR_HI_W = 1 + LAYOUT_W + PAIR_W + PB_W + NUM_LANES  + CMP_W + RED_W + TEX_FORMAT_BITS + 2 * TEX_WRAP_BITS + 2 * TEX_DIM_W + `TEX_ADDR_BITS + GATHER_W + NUM_LANES * TEX_FILTER_BITS;
    localparam LMUL_W  = NUM_LANES * `VX_TEX_ARG_LAYER_BITS + W_ADDR_BITS;
    wire [PR_HI_W-1:0] sel_hi = {sel_tri,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                     tex_dcrs.layout, sel_layer, sel_pair, sel_pb,
                `endif
                     tex_bus_if.req_data.mask, sel_filter, sel_gather, {req_cmp, tex_dcrs.compare, ref_waddr}, tex_dcrs.reduction, tex_dcrs.format, tex_dcrs.wraps, tex_dcrs.dims, tex_dcrs.baseaddr};
    wire [PR_LO_W-1:0] sel_lo = {tex_dcrs.border, sel_coords, sel_miplevel, sel_mipoff, sel_lodfrac, tex_bus_if.req_data.tag};

    wire pr_valid, pr_ready;
    wire [PR_HI_W-1:0] pr_hi;
    wire [PR_LO_W-1:0] pr_lo;
    wire [NUM_LANES-1:0][`VX_TEX_ARG_LAYER_BITS-1:0] pr_lmul;
    wire [W_ADDR_BITS-1:0] pr_stride;
    wire [W_ADDR_BITS-1:0] sel_stride = W_ADDR_BITS'(tex_dcrs.layer_stride);
    if (`TEX_XCUT_IN) begin : g_xin
        // FPGA-only cut (TEX_XCUTS): the request is registered once ahead of
        // the layer offset's multiply (U55C: the LAYER_STRIDE DCR's stage
        // select -> the multiplier -> pipe_reg, -0.047 ns); the multiplier then
        // starts from registers. One cycle on every request, same throughput.
        VX_elastic_buffer #(
            .DATAW   (PR_HI_W + PR_LO_W + LMUL_W),
            .SIZE    (`TEX_XCUT_IN1 ? 1 : 2),
            .OUT_REG (1)
        ) xin_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (in_valid),
            .ready_in  (in_ready),
            .data_in   ({sel_hi, sel_lo, sel_lmul, sel_stride}),
            .data_out  ({pr_hi,  pr_lo,  pr_lmul,  pr_stride}),
            .valid_out (pr_valid),
            .ready_out (pr_ready)
        );
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_loff
            assign sel_baseaddr[i] = W_ADDR_BITS'(pr_lmul[i] * pr_stride);
        end
        `UNUSED_VAR (sel_loff0)
    end else begin : g_no_xin
        assign {pr_valid, pr_hi, pr_lo} = {in_valid, sel_hi, sel_lo};
        assign in_ready = pr_ready;
        assign sel_baseaddr = sel_loff0;
        assign {pr_lmul, pr_stride} = '0;
        `UNUSED_VAR ({sel_lmul, sel_stride, pr_lmul, pr_stride})
    end

    VX_elastic_buffer #(
        .DATAW   (PR_HI_W + NUM_LANES * W_ADDR_BITS + PR_LO_W),
        .OUT_REG (1)
    ) pipe_reg (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (pr_valid),
        .ready_in  (pr_ready),
        .data_in   ({pr_hi, sel_baseaddr, pr_lo}),
        .data_out  ({pipe_tri,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                     req_layout, req_layer, pipe_pair, pipe_pb,
                `endif
                     pipe_mask, req_filter, req_gather, req_cmpinfo, req_reduction, req_format, req_wraps, req_dims, pipe_base, pipe_loff, req_bordercolor, req_coords, pipe_miplevel, pipe_mipoff, req_lodfrac, req_tag}),
        .valid_out (pipe_valid),
        .ready_out (pipe_ready)
    );

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_req_base
        assign req_baseaddr[i] = {pipe_base, 6'b0} + pipe_loff[i];
    end

    // ---- the pass replay -----------------------------------------------------
    // The pipe register holds a request for each of its passes: level 0, then
    // under mip-linear level 1 (only the lanes with a level fraction: the
    // others take level 0's value), then for a pair-buffer first op the same
    // again with every lane's PAIR bit set (B,A). A level-0 pass of a
    // mip-linear sample takes a free pair id, its level-1 pass the same one;
    // the sampler frees it once it has blended the pair.
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire pipe_ba = PAIRBUF && pipe_pb[PB_W-1];
`else
    wire pipe_ba = 1'b0;
`endif
    reg pass_lv, pass_ba;
    reg [PAIRW-1:0] pair_r;
    reg [PAIRS-1:0] pair_free;
    wire samp_rel_valid;
    wire [PAIRW-1:0] samp_rel_id;
    wire [PAIRW-1:0] free_id;
    wire free_any;
    VX_priority_encoder #(
        .N (PAIRS)
    ) pair_enc (
        .data_in   (pair_free),
        .index_out (free_id),
        `UNUSED_PIN (onehot_out),
        .valid_out (free_any)
    );
    wire pass_alloc = pipe_tri && ~pass_lv;
    wire pass_last  = (~pipe_tri || pass_lv) && (~pipe_ba || pass_ba);
    wire pair_ok    = ~pass_alloc || free_any;
    assign req_valid  = pipe_valid && pair_ok;
    assign pipe_ready = req_ready && pair_ok && pass_last;
    wire pass_fire  = req_valid && req_ready;
    wire [PAIRW-1:0] cur_pair = pass_lv ? pair_r : free_id;

    always @(posedge clk) begin
        if (reset) begin
            pass_lv   <= 1'b0;
            pass_ba   <= 1'b0;
            pair_free <= '1;
        end else begin
            if (pass_fire) begin
                if (pass_last) begin
                    pass_lv <= 1'b0;
                    pass_ba <= 1'b0;
                end else if (pipe_tri && ~pass_lv) begin
                    pass_lv <= 1'b1;
                end else begin
                    pass_lv <= 1'b0;
                    pass_ba <= 1'b1;
                end
            end
            if (samp_rel_valid) begin
                pair_free[samp_rel_id] <= 1'b1;
            end
            if (pass_fire && pass_alloc) begin
                pair_free[free_id] <= 1'b0;
            end
        end
        if (pass_fire && pass_alloc) begin
            pair_r <= free_id;
        end
    end

    // The level a pass fetches: level 0 first. VX_DBG_TEX_L1_FIRST (a stress
    // knob, results unchanged) runs a mip-linear sample's level-1 pass first,
    // so every pair reaches the sampler level 1 first.
`ifdef VX_DBG_TEX_L1_FIRST
    wire emit_lv = pipe_tri ? ~pass_lv : 1'b0;
`else
    wire emit_lv = pass_lv;
`endif
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_pass
        assign req_miplevel[i][0] = emit_lv ? pipe_miplevel[i][1] : pipe_miplevel[i][0];
        assign req_mipoff[i][0]   = emit_lv ? pipe_mipoff[i][1]   : pipe_mipoff[i][0];
        assign req_mask[i] = pipe_mask[i] && (~emit_lv || (req_lodfrac[i] != '0));
    end
    assign req_xt = {pipe_tri, emit_lv, cur_pair};
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=4: the B,A pass keeps the lanes'
    // own pair (it filters R,G again)
    wire ba_pair = pass_ba && (`VX_DBG_TEX_OPT_BAD != 4);
`else
    wire ba_pair = pass_ba;
`endif
    assign req_pair = ba_pair ? '1 : pipe_pair;
    assign req_pb   = pass_ba ? pipe_pb : '0;
`endif

    // address generation

    wire mem_req_valid;
    wire [NUM_LANES-1:0] mem_req_mask;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] mem_req_filter;
    wire [`TEX_LGSTRIDE_BITS-1:0] mem_req_lgstride;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][`TEX_BLEND_FRAC-1:0] mem_req_blends;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] mem_req_lodfrac;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0] mem_req_border;
    wire [NUM_LANES-1:0][1:0] mem_req_flip;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // A block tap's texel, for the decoder at the tcache response.
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] mem_req_sub;
`endif
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][31:0] mem_req_addr;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] mem_req_baseaddr;
    wire [INFO_W-1:0] mem_req_info;
    wire mem_req_ready;

    // The border colour rides the request rather than being read at the
    // sampler, for the same reason the format does: the state a sample merges
    // under is the state it was issued under.
    VX_tex_addr #(
        .INSTANCE_ID (`SFORMATF(("%s-addr", INSTANCE_ID))),
        .REQ_TAGW    (INFO_W),
        .NUM_LANES   (NUM_LANES)
    ) tex_addr (
        .clk        (clk),
        .reset      (reset),

        // inputs
        .req_valid  (req_valid),
        .req_mask   (req_mask),
        .req_coords (req_coords),
        .req_format (req_format),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_layout (req_layout),
        .req_layer  (req_layer),
    `endif
        .req_filter (req_filter),
        .req_wraps  (req_wraps),
        .req_baseaddr(req_baseaddr),
        .req_miplevel(req_miplevel),
        .req_mipoff (req_mipoff),
        .req_lodfrac(req_lodfrac),
        .req_dims   (req_dims),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_tag    ({req_pair, req_pb, req_xt, req_tag, req_cmpinfo, req_reduction, req_gather, req_format, req_bordercolor}),
    `else
        .req_tag    ({req_xt, req_tag, req_cmpinfo, req_reduction, req_gather, req_format, req_bordercolor}),
    `endif
        .req_ready  (req_ready),

        // outputs
        .rsp_valid  (mem_req_valid),
        .rsp_mask   (mem_req_mask),
        .rsp_filter (mem_req_filter),
        .rsp_lgstride(mem_req_lgstride),
        .rsp_baseaddr(mem_req_baseaddr),
        .rsp_addr   (mem_req_addr),
        .rsp_blends (mem_req_blends),
        .rsp_border (mem_req_border),
        .rsp_flip   (mem_req_flip),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .rsp_sub    (mem_req_sub),
    `endif
        .rsp_lodfrac(mem_req_lodfrac),
        .rsp_tag    (mem_req_info),
        .rsp_ready  (mem_req_ready)
    );

    // A tap whose blend weight is zero cannot change the result, so it is not
    // fetched: the high-u taps when alpha is 0, the high-v taps when beta is 0.
    // (A lane with no level fraction is masked off its sample's upper-level
    // pass.) A gather returns all four taps, so none of its taps is skipped.
    wire [NUM_LANES-1:0][2:0] mem_req_gather = mem_req_info[(TEX_FORMAT_BITS + 32) +: GATHER_W];
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0] mem_req_skip_u, mem_req_skip_v;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_skip
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            assign mem_req_skip_u[i][k] = (mem_req_blends[i][k][0] == '0) && ~mem_req_gather[i][2];
            assign mem_req_skip_v[i][k] = (mem_req_blends[i][k][1] == '0) && ~mem_req_gather[i][2];
        end
    end

    // retrieve texel values from memory

    wire mem_rsp_valid;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][TAPW-1:0] mem_rsp_data;
    wire [(WIDE_W + FLIP_W + INFO_S_W + BLEND_FRAC_W + BORDER_W + LODFRAC_W)-1:0] mem_rsp_info;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_LANES-1:0] mem_req_bilinear;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_req_bilinear
        assign mem_req_bilinear[i] = mem_req_filter[i][0];
    end
`endif
    wire mem_rsp_ready;

    // VX_tex_mem's tcache port; under descriptor mode the D stage's fill word
    // reads share cache_bus_if[0] with it, ahead of it, and the top bit of the
    // tag id routes a response to the fill
    VX_mem_bus_if #(
        .DATA_SIZE (TCACHE_WORD_SIZE),
        .TAG_WIDTH (TEX_MEM_CACHE_TAG_WIDTH)
    ) tmem_bus_if[TCACHE_NUM_REQS]();

`ifdef EXT_TEX_DESC_ENABLE
    `STATIC_ASSERT (TCACHE_NUM_REQS == 1, ("descriptor fills use the one tcache port"))
    `STATIC_ASSERT (TEX_MEM_ID_BITS >= 3, ("a fill tag carries its 3-bit word index"))
    wire fill_req_valid, fill_req_ready, fill_rsp_valid;
    wire [TCACHE_ADDR_WIDTH-1:0] fill_req_addr;
    wire [2:0] fill_req_k;

    VX_tex_desc #(
        .INSTANCE_ID (`SFORMATF(("%s-desc", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES),
        .SLOTS       (`TEX_DESC_SLOTS)
    ) tex_desc (
        .clk            (clk),
        .reset          (reset),
        .flush          (desc_flush),
        .head_valid     (tex_bus_if.req_valid && req_desc),
        .head_handle    (tex_bus_if.req_data.handle),
        .head_lod       (tex_bus_if.req_data.lod),
        .head_fire      (tex_bus_if.req_valid && tex_bus_if.req_ready && req_desc),
        .resolved       (desc_resolved),
        .slot           (desc_slot),
        .slot_state     (desc_state),
        .mip_off        (desc_mipoff),
        .fin            (desc_fin),
        .fill_req_valid (fill_req_valid),
        .fill_req_addr  (fill_req_addr),
        .fill_req_k     (fill_req_k),
        .fill_req_ready (fill_req_ready),
        .fill_rsp_valid (fill_rsp_valid),
        .fill_rsp_k     (cache_bus_if[0].rsp_data.tag.value[2:0]),
        .fill_rsp_data  (cache_bus_if[0].rsp_data.data)
    );

    // request: the fill word first (a registered output, so VX_tex_mem's
    // ready is one AND on an early signal)
    assign cache_bus_if[0].req_valid        = fill_req_valid || tmem_bus_if[0].req_valid;
    assign cache_bus_if[0].req_data.rw     = ~fill_req_valid && tmem_bus_if[0].req_data.rw;
    assign cache_bus_if[0].req_data.addr   = fill_req_valid ? fill_req_addr : tmem_bus_if[0].req_data.addr;
    assign cache_bus_if[0].req_data.data   = tmem_bus_if[0].req_data.data;
    assign cache_bus_if[0].req_data.byteen = fill_req_valid ? '1 : tmem_bus_if[0].req_data.byteen;
    assign cache_bus_if[0].req_data.attr   = fill_req_valid ? '0 : tmem_bus_if[0].req_data.attr;
    assign cache_bus_if[0].req_data.tag.uuid  = fill_req_valid ? '0 : tmem_bus_if[0].req_data.tag.uuid;
    assign cache_bus_if[0].req_data.tag.value = fill_req_valid ? {1'b1, TEX_MEM_ID_BITS'(fill_req_k)}
                                                               : {1'b0, tmem_bus_if[0].req_data.tag.value};
    assign tmem_bus_if[0].req_ready = cache_bus_if[0].req_ready && ~fill_req_valid;
    assign fill_req_ready = cache_bus_if[0].req_ready;

    // response: a fill word to the D stage's aligner (always ready)
    wire rsp_fill = cache_bus_if[0].rsp_data.tag.value[TCACHE_TAG_ID_BITS-1];
    assign fill_rsp_valid = cache_bus_if[0].rsp_valid && rsp_fill;
    assign tmem_bus_if[0].rsp_valid = cache_bus_if[0].rsp_valid && ~rsp_fill;
    assign tmem_bus_if[0].rsp_data.data = cache_bus_if[0].rsp_data.data;
    assign tmem_bus_if[0].rsp_data.tag.uuid  = cache_bus_if[0].rsp_data.tag.uuid;
    assign tmem_bus_if[0].rsp_data.tag.value = cache_bus_if[0].rsp_data.tag.value[TEX_MEM_ID_BITS-1:0];
    assign cache_bus_if[0].rsp_ready = rsp_fill || tmem_bus_if[0].rsp_ready;
`else
    for (genvar i = 0; i < TCACHE_NUM_REQS; ++i) begin : g_tmem_bus
        VX_mem_bus_connect tmem_bus_connect (
            .bus_in_if  (tmem_bus_if[i]),
            .bus_out_if (cache_bus_if[i])
        );
    end
`endif

    VX_tex_mem #(
        .INSTANCE_ID (`SFORMATF(("%s-mem", INSTANCE_ID))),
        .REQ_TAGW    (WIDE_W + FLIP_W + INFO_S_W + BLEND_FRAC_W + BORDER_W + LODFRAC_W),
        .NUM_LANES   (NUM_LANES),
        .TAPW        (TAPW)
    ) tex_mem (
        .clk       (clk),
        .reset     (reset),

        // memory interface
        .cache_bus_if (tmem_bus_if),

        // inputs
        .req_valid (mem_req_valid),
        .req_mask  (mem_req_mask),
        .req_filter(mem_req_filter),
        .req_skip_u(mem_req_skip_u),
        .req_skip_v(mem_req_skip_v),
        .req_lgstride(mem_req_lgstride),
        .req_baseaddr(mem_req_baseaddr),
        .req_addr  (mem_req_addr),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_tag   ({mem_req_info[INFO_W-1 -: PAIR_W], mem_req_bilinear, mem_req_flip, mem_req_info[INFO_S_W-1:0], mem_req_blends, mem_req_border, mem_req_lodfrac}),
    `else
        .req_tag   ({mem_req_flip, mem_req_info[INFO_S_W-1:0], mem_req_blends, mem_req_border, mem_req_lodfrac}),
    `endif
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_format(mem_req_info[32 +: TEX_FORMAT_BITS]),
        .req_sub   (mem_req_sub),
        .req_pair  (mem_req_info[INFO_W-1 -: PAIR_W]),
    `endif
        .req_ready (mem_req_ready),

        // outputs
        .rsp_valid (mem_rsp_valid),
        .rsp_data  (mem_rsp_data),
        .rsp_tag   (mem_rsp_info),
        .rsp_ready (mem_rsp_ready)
    );

    // apply sampler

    wire sampler_rsp_valid;
    wire [NUM_LANES-1:0][31:0] sampler_rsp_data;
    wire [TAG_WIDTH-1:0] sampler_rsp_info;
    wire sampler_rsp_ready;
    wire samp_out_valid, samp_out_ready;   // the sampler's own output handshake

    // VX_DBG_TEX_RSP_THROTTLE (a stress knob, results unchanged): the sampler's
    // output is accepted only on a pseudo-random eighth of the cycles, so its
    // stall paths (hold RAM read, bypass, level blend, wide filter) run under
    // backpressure during mip-linear and wide passes.
`ifdef VX_DBG_TEX_RSP_THROTTLE
    reg [15:0] thr_lfsr;
    always @(posedge clk) begin
        if (reset) begin
            thr_lfsr <= 16'hACE1;
        end else begin
            thr_lfsr <= {thr_lfsr[14:0], thr_lfsr[15] ^ thr_lfsr[13] ^ thr_lfsr[12] ^ thr_lfsr[10]};
        end
    end
    wire thr_open = (thr_lfsr[2:0] == 3'b000);
    assign sampler_rsp_valid = samp_out_valid && thr_open;
    assign samp_out_ready    = sampler_rsp_ready && thr_open;
`else
    assign sampler_rsp_valid = samp_out_valid;
    assign samp_out_ready    = sampler_rsp_ready;
`endif
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [PB_W-1:0] sampler_rsp_pb;
`endif

    localparam XT_OFF = LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32 + TEX_FORMAT_BITS + GATHER_W + RED_W + CMP_W + TAG_WIDTH;
    wire [LODFRAC_W-1:0] mem_rsp_lodfrac = mem_rsp_info[0 +: LODFRAC_W];
    wire [NUM_LANES-1:0][3:0] mem_rsp_border = mem_rsp_info[LODFRAC_W +: BORDER_W];
    wire [NUM_LANES-1:0][1:0][`TEX_BLEND_FRAC-1:0] mem_rsp_blends = mem_rsp_info[(LODFRAC_W + BORDER_W) +: BLEND_FRAC_W];
    wire [31:0] mem_rsp_bordercolor = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W) +: 32];
    wire [TEX_FORMAT_BITS-1:0] mem_rsp_format = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32) +: TEX_FORMAT_BITS];
    wire [GATHER_W-1:0] mem_rsp_gather = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32 + TEX_FORMAT_BITS) +: GATHER_W];
    wire [RED_W-1:0] mem_rsp_reduction = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32 + TEX_FORMAT_BITS + GATHER_W) +: RED_W];
    wire [CMP_W-1:0] mem_rsp_cmpinfo = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32 + TEX_FORMAT_BITS + GATHER_W + RED_W) +: CMP_W];
    wire [TAG_WIDTH-1:0] mem_rsp_tag = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + 32 + TEX_FORMAT_BITS + GATHER_W + RED_W + CMP_W) +: TAG_WIDTH];
    wire [XT_W-1:0] mem_rsp_xt = mem_rsp_info[XT_OFF +: XT_W];
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [PB_W-1:0] mem_rsp_pb = mem_rsp_info[(XT_OFF + XT_W) +: PB_W];
`endif
    wire [FLIP_W-1:0] mem_rsp_flip = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + INFO_S_W) +: FLIP_W];
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_LANES-1:0] mem_rsp_bilinear = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + INFO_S_W + FLIP_W) +: NUM_LANES];
    wire [NUM_LANES-1:0] mem_rsp_pair = mem_rsp_info[(LODFRAC_W + BORDER_W + BLEND_FRAC_W + INFO_S_W + FLIP_W + NUM_LANES) +: NUM_LANES];
`endif
    wire [NUM_LANES-1:0][3:0][TAPW-1:0] mem_rsp_taps;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_taps
        assign mem_rsp_taps[i] = mem_rsp_data[i][0];
    end

    wire mem_rsp_cmp = mem_rsp_cmpinfo[CMP_W-1];
    wire [TEX_CMP_BITS-1:0] mem_rsp_compare = mem_rsp_cmpinfo[SLOT_W +: TEX_CMP_BITS];
    assign ref_raddr = mem_rsp_cmpinfo[0 +: SLOT_W];
    assign ref_release = mem_rsp_valid && mem_rsp_ready && mem_rsp_cmp;

    VX_tex_sampler #(
        .INSTANCE_ID  (`SFORMATF(("%s-sampler", INSTANCE_ID))),
        .REQ_TAGW     (TAG_WIDTH + PB_W),
        .NUM_LANES    (NUM_LANES),
        .FILTER_LANES (`TEX_FILTER_LANES),
        .PAIRS        (PAIRS)
    ) tex_sampler (
        .clk        (clk),
        .reset      (reset),

        // inputs
        .req_valid       (mem_rsp_valid),
        .req_data        (mem_rsp_taps),
        .req_blends      (mem_rsp_blends),
        .req_border      (mem_rsp_border),
        .req_bordercolor (mem_rsp_bordercolor),
        .req_lodfrac     (mem_rsp_lodfrac),
        .req_format      (mem_rsp_format),
        .req_gather      (mem_rsp_gather),
        .req_flip        (mem_rsp_flip),
        .req_reduction   (mem_rsp_reduction),
        .req_cmp         (mem_rsp_cmp),
        .req_compare     (mem_rsp_compare),
        .req_ref         (ref_rdata),
        .req_reffx       (ref_rfx),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_tag         ({mem_rsp_pb, mem_rsp_tag}),
    `else
        .req_tag         (mem_rsp_tag),
    `endif
        .req_tri         (mem_rsp_xt[PAIRW + 1]),
        .req_level       (mem_rsp_xt[PAIRW]),
        .req_pair_id     (mem_rsp_xt[0 +: PAIRW]),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .req_pair        (mem_rsp_pair),
        .req_bilinear    (mem_rsp_bilinear),
    `endif
        .req_ready       (mem_rsp_ready),

        // outputs
        .rsp_valid       (samp_out_valid),
        .rsp_data        (sampler_rsp_data),
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        .rsp_tag         ({sampler_rsp_pb, sampler_rsp_info}),
    `else
        .rsp_tag         (sampler_rsp_info),
    `endif
        .rsp_ready       (samp_out_ready),
        .rel_valid       (samp_rel_valid),
        .rel_id          (samp_rel_id)
    );

    wire rsp_buf_valid, rsp_buf_ready;
    wire [NUM_LANES-1:0][31:0] rsp_buf_data;
    wire [TAG_WIDTH-1:0] rsp_buf_tag;

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // ---- the pair buffer ---------------------------------------------------
    // PB_E entries, each a four-channel wide sample's first op: its stage, lane
    // mask and operands (the lod with VX_TEX_ARG_PAIR clear), and once its B,A
    // pass leaves the sampler, its filtered B,A. An entry is taken round robin
    // when a first op enters; any DCR write empties them all. A PAIR op of the
    // same operands (every active lane's PAIR bit set) is answered from a
    // finished entry with no fetch, decode or filter, waits for one in flight,
    // and otherwise runs as usual.
    if (PAIRBUF) begin : g_pairbuf
        reg [PB_E-1:0]                  pb_valid, pb_done;
        reg [PB_E-1:0][PB_GW-1:0]       pb_gen;
        // the entry's stage, or {1, slot} for a descriptor head (cleared when a
        // slot is refilled, as by a DCR write)
    `ifdef EXT_TEX_DESC_ENABLE
        localparam PB_KEY_W = 1 + `MAX(TEX_STAGE_BITS, DSLOT_W);
        wire [PB_KEY_W-1:0] pb_key_in = req_desc ? {1'b1, (PB_KEY_W-1)'(desc_slot)}
                                                 : {1'b0, (PB_KEY_W-1)'(tex_bus_if.req_data.stage)};
        wire pb_clear = desc_fin;
    `else
        localparam PB_KEY_W = TEX_STAGE_BITS;
        wire [PB_KEY_W-1:0] pb_key_in = tex_bus_if.req_data.stage;
        wire pb_clear = 1'b0;
    `endif
        reg [PB_E-1:0][PB_KEY_W-1:0] pb_stage;
        wire req_valid_d = tex_bus_if.req_valid && d_ok;
        reg [PB_E-1:0][NUM_LANES-1:0]   pb_mask;
        // the operands are matched in every entry at once, so they stay in
        // registers; the B,A values are read one entry at a time (LUTRAM)
        reg [PB_E-1:0][NUM_LANES-1:0][2*32+TEX_ARG_BITS-1:0] pb_ops;
        reg [PB_IW-1:0]                 pb_ptr;

        wire [NUM_LANES-1:0] lanes = tex_bus_if.req_data.mask;
        wire fmt4 = tex_fmt_wide4(tex_dcrs.format) && ~req_cmp;
        wire is_first = fmt4 && ((sel_pair & lanes) == '0);
        wire is_pair  = fmt4 && ((sel_pair & lanes) == lanes);

        // the operands an entry is matched on
        wire [NUM_LANES-1:0][2*32+TEX_ARG_BITS-1:0] ops;
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_ops
            assign ops[i] = {tex_bus_if.req_data.coords[1][i], tex_bus_if.req_data.coords[0][i],
                             tex_bus_if.req_data.lod[i] & ~(TEX_ARG_BITS'(1) << `VX_TEX_ARG_PAIR)};
        end
        wire [PB_E-1:0] match;
        for (genvar e = 0; e < PB_E; ++e) begin : g_match
            wire [NUM_LANES-1:0] lane_eq;
            for (genvar i = 0; i < NUM_LANES; ++i) begin : g_i
                assign lane_eq[i] = ~lanes[i] || (pb_ops[e][i] == ops[i]);
            end
            assign match[e] = pb_valid[e] && (pb_stage[e] == pb_key_in)
                           && (pb_mask[e] == lanes) && (& lane_eq);
        end
        wire [PB_E-1:0] hits = match & pb_done;
        assign pb_hit  = req_valid_d && is_pair && (| hits);
        assign pb_wait = req_valid_d && is_pair && (| (match & ~pb_done)) && ~(| hits);

        wire [PB_IW-1:0] hit_idx;
        VX_onehot_encoder #(
            .N (PB_E)
        ) hit_enc (
            .data_in  (hits),
            .data_out (hit_idx),
            `UNUSED_PIN (valid_out)
        );

        assign sel_pb = {is_first, pb_ptr, pb_gen[pb_ptr] + PB_GW'(1)};

        // the bypass response
        reg byp_valid;
        wire [NUM_LANES-1:0][31:0] byp_data;
        reg [TAG_WIDTH-1:0] byp_tag;
        assign pb_byp_ready = ~byp_valid;
        // a B,A pass's result goes to its entry, never to the response
        wire samp_ba = sampler_rsp_pb[PB_W-1];
        wire samp_out = sampler_rsp_valid && ~samp_ba;
        wire byp_fire = byp_valid && ~samp_out && rsp_buf_ready;

        wire first_in = in_valid && in_ready && is_first;
        wire dcr_write = dcr_bus_if.req_valid && dcr_bus_if.req_data.rw;
        wire done_in = sampler_rsp_valid && samp_ba;
        wire [PB_IW-1:0] done_idx = sampler_rsp_pb[PB_GW +: PB_IW];
        wire [PB_GW-1:0] done_gen = sampler_rsp_pb[0 +: PB_GW];

        always @(posedge clk) begin
            if (reset) begin
                pb_valid  <= '0;
                pb_done   <= '0;
                pb_gen    <= '0;
                pb_ptr    <= '0;
                byp_valid <= 1'b0;
            end else begin
                if (done_in && (pb_gen[done_idx] == done_gen)) begin
                    pb_done[done_idx] <= 1'b1;
                end
                if (first_in) begin
                    pb_valid[pb_ptr] <= 1'b1;
                    pb_done[pb_ptr]  <= 1'b0;
                    pb_gen[pb_ptr]   <= pb_gen[pb_ptr] + PB_GW'(1);
                    pb_ptr <= (pb_ptr == PB_IW'(PB_E - 1)) ? '0 : (pb_ptr + PB_IW'(1));
                end
                if (dcr_write || pb_clear) begin
                    pb_valid <= '0;
                end
                if (pb_hit && ~byp_valid) begin
                    byp_valid <= 1'b1;
                end else if (byp_fire) begin
                    byp_valid <= 1'b0;
                end
            end
            if (first_in) begin
                pb_stage[pb_ptr] <= pb_key_in;
                pb_mask[pb_ptr]  <= lanes;
                pb_ops[pb_ptr]   <= ops;
            end
            if (pb_hit && ~byp_valid) begin
                byp_tag  <= tex_bus_if.req_data.tag;
            end
        end

        // the entries' B,A: written when the first op's B,A pass leaves the
        // sampler, read (registered, read-first) into the bypass response on a hit
        VX_dp_ram #(
            .DATAW    (NUM_LANES * 32),
            .SIZE     (PB_E),
            .OUT_REG  (1),
            .LUTRAM   (1),
            .RDW_MODE ("R")
        ) pb_ba_ram (
            .clk   (clk),
            .reset (reset),
            .read  (pb_hit && ~byp_valid),
            .write (done_in && (pb_gen[done_idx] == done_gen)),
            .wren  (1'b1),
            .waddr (done_idx),
            .wdata (sampler_rsp_data),
            .raddr (hit_idx),
            .rdata (byp_data)
        );

        assign rsp_buf_valid     = samp_out || byp_valid;
        assign rsp_buf_data      = samp_out ? sampler_rsp_data : byp_data;
        assign rsp_buf_tag       = samp_out ? sampler_rsp_info : byp_tag;
        assign sampler_rsp_ready = samp_ba || rsp_buf_ready;
    end else begin : g_no_pairbuf
    `ifdef EXT_TEX_DESC_ENABLE
        `UNUSED_VAR ({desc_fin, desc_slot})
    `endif
        assign pb_hit  = 1'b0;
        assign pb_wait = 1'b0;
        assign pb_byp_ready = 1'b0;
        assign sel_pb  = '0;
        `UNUSED_VAR (sampler_rsp_pb)
        assign rsp_buf_valid     = sampler_rsp_valid;
        assign rsp_buf_data      = sampler_rsp_data;
        assign rsp_buf_tag       = sampler_rsp_info;
        assign sampler_rsp_ready = rsp_buf_ready;
    end
`else
    assign rsp_buf_valid     = sampler_rsp_valid;
    assign rsp_buf_data      = sampler_rsp_data;
    assign rsp_buf_tag       = sampler_rsp_info;
    assign sampler_rsp_ready = rsp_buf_ready;
`endif

    VX_elastic_buffer #(
        .DATAW   (NUM_LANES * 32 + TAG_WIDTH),
        .SIZE    (2),
        .OUT_REG (2) // external bus should be registered
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rsp_buf_valid),
        .ready_in  (rsp_buf_ready),
        .data_in   ({rsp_buf_data, rsp_buf_tag}),
        .data_out  ({tex_bus_if.rsp_data.texels, tex_bus_if.rsp_data.tag}),
        .valid_out (tex_bus_if.rsp_valid),
        .ready_out (tex_bus_if.rsp_ready)
    );

`ifdef SCOPE
    `SCOPE_IO_SWITCH (1);
`ifdef DBG_SCOPE_TEX
    wire cache_bus_req_fire_0 = cache_bus_if[0].req_valid && cache_bus_if[0].req_ready;
    wire cache_bus_rsp_fire_0 = cache_bus_if[0].rsp_valid && cache_bus_if[0].rsp_ready;
    wire [TCACHE_TAG_WIDTH-UUID_WIDTH-1:0] cache_bus_req_tag  = cache_bus_if[0].req_data.tag[TCACHE_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] cache_bus_req_uuid = cache_bus_if[0].req_data.tag[TCACHE_TAG_WIDTH-1 -: UUID_WIDTH];
    wire [TCACHE_TAG_WIDTH-UUID_WIDTH-1:0] cache_bus_rsp_tag  = cache_bus_if[0].rsp_data.tag[TCACHE_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] cache_bus_rsp_uuid = cache_bus_if[0].rsp_data.tag[TCACHE_TAG_WIDTH-1 -: UUID_WIDTH];
    wire [TEX_REQ_ARB1_TAG_WIDTH-UUID_WIDTH-1:0] tex_bus_req_tag = tex_bus_if.req_data.tag[TEX_REQ_ARB1_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] tex_bus_req_uuid = tex_bus_if.req_data.tag[TEX_REQ_ARB1_TAG_WIDTH-1 -: UUID_WIDTH];
    wire [TEX_REQ_ARB1_TAG_WIDTH-UUID_WIDTH-1:0] tex_bus_rsp_tag = tex_bus_if.rsp_data.tag[TEX_REQ_ARB1_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] tex_bus_rsp_uuid = tex_bus_if.rsp_data.tag[TEX_REQ_ARB1_TAG_WIDTH-1 -: UUID_WIDTH];
    wire tex_bus_req_fire = tex_bus_if.req_valid && tex_bus_if.req_ready;
    wire tex_bus_rsp_fire = tex_bus_if.rsp_valid && tex_bus_if.rsp_ready;
    `NEG_EDGE (reset_negedge, reset);
    `SCOPE_TAP_EX (0, 5, 8, 5, (
            TCACHE_ADDR_WIDTH + 1 + TCACHE_TAG_WIDTH +
            (TCACHE_WORD_SIZE * 8) + TCACHE_TAG_WIDTH +
            VX_DCR_ADDR_WIDTH + VX_DCR_DATA_WIDTH +
            1 * (1 + 2 * 32 + TEX_ARG_BITS) + TEX_STAGE_BITS + TAG_WIDTH +
            1 * 32 + TAG_WIDTH +
            `TEX_ADDR_BITS + `TEX_MIPOFF_BITS + 2 * TEX_DIM_W
        ), {
            cache_bus_if[0].req_valid,
            cache_bus_if[0].req_ready,
            cache_bus_if[0].rsp_valid,
            cache_bus_if[0].rsp_ready,
            tex_bus_if.req_valid,
            tex_bus_if.req_ready,
            tex_bus_if.rsp_valid,
            tex_bus_if.rsp_ready
        }, {
            cache_bus_req_fire_0,
            cache_bus_rsp_fire_0,
            dcr_bus_if.write_valid,
            tex_bus_req_fire,
            tex_bus_rsp_fire
        },{
            cache_bus_if[0].req_data.addr,
            cache_bus_if[0].req_data.rw,
            cache_bus_req_tag,
            cache_bus_req_uuid,
            cache_bus_if[0].rsp_data.data,
            cache_bus_rsp_tag,
            cache_bus_rsp_uuid,
            dcr_bus_if.write_addr,
            dcr_bus_if.write_data,
            tex_bus_if.req_data.mask[0],
            tex_bus_if.req_data.coords[0][0],
            tex_bus_if.req_data.coords[1][0],
            tex_bus_if.req_data.lod[0],
            tex_bus_if.req_data.stage,
            tex_bus_req_tag,
            tex_bus_req_uuid,
            tex_bus_if.rsp_data.texels[0],
            tex_bus_rsp_tag,
            tex_bus_rsp_uuid,
            tex_dcrs.baseaddr,
            tex_dcrs.mipoff[0],
            tex_dcrs.dims[0],
            tex_dcrs.dims[1]
        },
        reset_negedge, 1'b0, 4096
    );
`else
    `SCOPE_IO_UNUSED(0)
`endif
`endif
`ifdef CHIPSCOPE
    ila_tex ila_tex_inst (
        .clk    (clk),
        .probe0 ({cache_bus_if[0].rsp_data.data, cache_bus_if[0].rsp_data.tag, cache_bus_if[0].rsp_ready, cache_bus_if[0].rsp_valid, cache_bus_if[0].req_data.tag, cache_bus_if[0].req_data.addr, cache_bus_if[0].req_data.rw, cache_bus_if[0].req_valid, cache_bus_if[0].req_ready}),
        .probe1 ({dcr_bus_if.write_valid, dcr_bus_if.write_addr, dcr_bus_if.write_data}),
        .probe2 ({tex_bus_if.req_valid, tex_bus_if.req_data, tex_bus_if.req_ready}),
        .probe3 ({tex_bus_if.rsp_valid, tex_bus_if.rsp_data, tex_bus_if.rsp_ready})
    );
`endif

`ifdef PERF_ENABLE
    wire [`CLOG2(TCACHE_NUM_REQS+1)-1:0] perf_mem_req_per_cycle;
    wire [`CLOG2(TCACHE_NUM_REQS+1)-1:0] perf_mem_rsp_per_cycle;
    wire [`CLOG2(TCACHE_NUM_REQS+1)+1-1:0] perf_pending_reads_cycle;

    wire [TCACHE_NUM_REQS-1:0] perf_mem_req_fire;
    for (genvar i = 0; i < TCACHE_NUM_REQS; ++i) begin : g_perf_mem_req_fire
        assign perf_mem_req_fire[i] = cache_bus_if[i].req_valid && cache_bus_if[i].req_ready;
    end

    wire [TCACHE_NUM_REQS-1:0] perf_mem_rsp_fire;
    for (genvar i = 0; i < TCACHE_NUM_REQS; ++i) begin : g_perf_mem_rsp_fire
        assign perf_mem_rsp_fire[i] = cache_bus_if[i].rsp_valid && cache_bus_if[i].rsp_ready;
    end

    `POP_COUNT(perf_mem_req_per_cycle, perf_mem_req_fire);
    `POP_COUNT(perf_mem_rsp_per_cycle, perf_mem_rsp_fire);

    reg [PERF_CTR_BITS-1:0] perf_pending_reads;
    assign perf_pending_reads_cycle = perf_mem_req_per_cycle - perf_mem_rsp_per_cycle;

    always @(posedge clk) begin
        if (reset) begin
            perf_pending_reads <= '0;
        end else begin
            perf_pending_reads <= $signed(perf_pending_reads) + PERF_CTR_BITS'($signed(perf_pending_reads_cycle));
        end
    end

    wire perf_stall_cycle = tex_bus_if.req_valid & ~tex_bus_if.req_ready;

    reg [PERF_CTR_BITS-1:0] perf_mem_reads;
    reg [PERF_CTR_BITS-1:0] perf_mem_latency;
    reg [PERF_CTR_BITS-1:0] perf_stall_cycles;

    always @(posedge clk) begin
        if (reset) begin
            perf_mem_reads    <= '0;
            perf_mem_latency  <= '0;
            perf_stall_cycles <= '0;
        end else begin
            perf_mem_reads    <= perf_mem_reads + PERF_CTR_BITS'(perf_mem_req_per_cycle);
            perf_mem_latency  <= perf_mem_latency + PERF_CTR_BITS'(perf_pending_reads);
            perf_stall_cycles <= perf_stall_cycles + PERF_CTR_BITS'(perf_stall_cycle);
        end
    end

    assign perf_tex_if.mem_reads    = perf_mem_reads;
    assign perf_tex_if.mem_latency  = perf_mem_latency;
    assign perf_tex_if.stall_cycles = perf_stall_cycles;
`endif

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (tex_bus_if.req_valid && tex_bus_if.req_ready) begin
            `TRACE(1, ("%d: %s-req: valid=%b, stage=%0d, lod=0x%0h, u=",
                    $time, INSTANCE_ID, tex_bus_if.req_data.mask, tex_bus_if.req_data.stage, tex_bus_if.req_data.lod))
            `TRACE_ARRAY1D(1, "0x%0h", tex_bus_if.req_data.coords[0], NUM_LANES)
            `TRACE(1, (", v="))
            `TRACE_ARRAY1D(1, "0x%0h", tex_bus_if.req_data.coords[1], NUM_LANES)
            `TRACE(1, (", tag=0x%0h (#%0d)\n", tex_bus_if.req_data.tag, tex_bus_if.req_data.tag[TAG_WIDTH-1 -: UUID_WIDTH]))
        end
        if (tex_bus_if.rsp_valid && tex_bus_if.rsp_ready) begin
            `TRACE(1, ("%d: %s-rsp: texels=", $time, INSTANCE_ID))
            `TRACE_ARRAY1D(1, "0x%0h", tex_bus_if.rsp_data.texels, NUM_LANES)
            `TRACE(1, (", tag=0x%0h (#%0d)\n", tex_bus_if.rsp_data.tag, tex_bus_if.rsp_data.tag[TAG_WIDTH-1 -: UUID_WIDTH]))
        end
    end
`endif

endmodule
