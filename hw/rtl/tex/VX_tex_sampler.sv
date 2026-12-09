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

// The sampler filters one pass: one level of a request's lanes, FILTER_LANES
// (W) lanes a cycle. A pass holds the input for NUM_LANES / W cycles, one lane
// group each, and its groups leave in order and assemble into the response.
//
// A mip-linear sample (VX_tex_core's pass replay) comes as two passes of the
// same pair id, one per level, in either order: the first to reach the level
// stage writes its lanes' level values into the hold RAM and leaves no
// response; the second reads them back and blends the two levels (the level
// lerp, or the level min/max of a reduction), then frees the pair id. A lane
// with no level fraction was not fetched on the upper level's pass, and takes
// its lower level's value whichever pass carries it. The wide filter does the
// same with its level words (VX_tex_wide).
//
// Gather lanes and min/max/compare results ride the 8-bit lerp pipeline with
// zero weights, which pass a byte through bit for bit: a gather lane's bytes
// enter as corner 0, a min/max or compare result joins at the V lerp.
module VX_tex_sampler import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter REQ_TAGW = 1,
    parameter NUM_LANES = 1,
    // lanes filtered per cycle
    parameter FILTER_LANES = NUM_LANES,
    // mip-linear pairs in flight
    parameter PAIRS = 16,
    parameter PAIRW = `LOG2UP(PAIRS)
) (
    input wire clk,
    input wire reset,

    // inputs
    input wire                          req_valid,
    input wire [TEX_FORMAT_BITS-1:0]   req_format,
    // Per lane: gather enable, and the component (0..3 = R,G,B,A) it returns.
    input wire [NUM_LANES-1:0][2:0]     req_gather,
    // Per lane and axis (bit 0 = u, bit 1 = v): the taps of that axis came back
    // reflected by a mirrored-repeat fold (VX_tex_addr).
    input wire [NUM_LANES-1:0][1:0]     req_flip,
    // VX_TEX_REDUCTION_*: the weighted average, or the min/max of the taps.
    input wire [1:0]                    req_reduction,
    // vx_tex_cmp: compare the taps against each lane's f32 reference with
    // `req_compare` and return the filtered result as an f32.
    input wire                          req_cmp,
    input wire [TEX_CMP_BITS-1:0]       req_compare,
    input wire [NUM_LANES-1:0][31:0]    req_ref,
    // TEX_XCUTS: the reference's 0.48 fraction, prepared when it was stored
    // (tex_cmp_ref_prep's fx; unused otherwise)
    input wire [NUM_LANES-1:0][47:0]    req_reffx,
    input wire [NUM_LANES-1:0][1:0][`TEX_BLEND_FRAC-1:0] req_blends,
    input wire [NUM_LANES-1:0][3:0]     req_border,
    input wire [31:0]                   req_bordercolor,
    input wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] req_lodfrac,
    input wire [NUM_LANES-1:0][3:0][31:0] req_data,
    input wire [REQ_TAGW-1:0]           req_tag,
    // the pass: part of a mip-linear pair, its level (1: the upper one), the pair
    input wire                          req_tri,
    input wire                          req_level,
    input wire [PAIRW-1:0]              req_pair_id,
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // TEX format extension: each lane's channel pair and tap filter (bilinear),
    // for the wide filter
    input wire [NUM_LANES-1:0]          req_pair,
    input wire [NUM_LANES-1:0]          req_bilinear,
`endif
    output wire                         req_ready,

    // ouputs
    output wire                         rsp_valid,
    output wire [NUM_LANES-1:0][31:0]   rsp_data,
    output wire [REQ_TAGW-1:0]          rsp_tag,
    input wire                          rsp_ready,

    // a pair's second pass has read the hold: its id is free again
    output wire                         rel_valid,
    output wire [PAIRW-1:0]             rel_id
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam LODFRAC_W = `VX_TEX_LOD_FRAC_BITS;
    localparam LERP_LAT  = 3;
    localparam W   = (FILTER_LANES < NUM_LANES) ? FILTER_LANES : NUM_LANES;
    localparam P   = NUM_LANES / W;
    localparam PW  = `LOG2UP(P);
    `STATIC_ASSERT ((NUM_LANES % W) == 0, ("invalid parameter"))
    `STATIC_ASSERT (TEX_NUM_LEVELS == 1, ("the sampler filters one level per pass"))

    // the pass and group riding the narrow pipeline beside the request's tag:
    // {tag, reduction min, tri, level, pair id, group, last group}
    localparam TG_W = REQ_TAGW + 1 + 1 + 1 + PAIRW + PW + 1;

    wire stall_out;

    // the pairs whose first pass has reached the level stage
    reg  [PAIRS-1:0] arrived;
    wire             n_arr_we, w_arr_we, w_clr_we;
    wire [PAIRW-1:0] w_clr_id;
    wire [PAIRW-1:0] n_arr_id, w_arr_id;
    wire             n_arr_val, w_arr_val;

    // ---- the 8-bit path: one lane group a cycle ---------------------------

    wire n_req_valid;
    wire n_rsp_valid;
    wire [NUM_LANES-1:0][31:0] n_rsp_data;
    wire [REQ_TAGW-1:0] n_rsp_tag;

    reg  [PW-1:0] grp;
    wire grp_last = (grp == PW'(P - 1));

    // the group's lanes (stage A: selected, the compare reference prepared)
    wire [W-1:0][3:0][31:0]                 gs_data;
    wire [W-1:0][1:0][`TEX_BLEND_FRAC-1:0]  gs_blends;
    wire [W-1:0][3:0]                       gs_border;
    wire [W-1:0][LODFRAC_W-1:0]             gs_lodfrac;
    wire [W-1:0][2:0]                       gs_gather;
    wire [W-1:0][1:0]                       gs_flip;
    wire [W-1:0][31:0]                      gs_ref;
    wire [W-1:0][47:0]                      gs_reffx;
    // a P:1 select of whole groups: only the group varies, not the lane in it
    wire [PW-1:0] gsel;
`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=5: the groups read their lanes one
    // group off
    assign gsel = (`VX_DBG_TEX_OPT_BAD == 5 && P > 1) ? (grp + PW'(1)) : grp;
`else
    assign gsel = grp;
`endif
    wire [P-1:0][W-1:0][3:0][31:0]                req_data_g    = req_data;
    wire [P-1:0][W-1:0][1:0][`TEX_BLEND_FRAC-1:0] req_blends_g  = req_blends;
    wire [P-1:0][W-1:0][3:0]                      req_border_g  = req_border;
    wire [P-1:0][W-1:0][LODFRAC_W-1:0]            req_lodfrac_g = req_lodfrac;
    wire [P-1:0][W-1:0][2:0]                      req_gather_g  = req_gather;
    wire [P-1:0][W-1:0][1:0]                      req_flip_g    = req_flip;
    wire [P-1:0][W-1:0][31:0]                     req_ref_g     = req_ref;
    wire [P-1:0][W-1:0][47:0]                     req_reffx_g   = req_reffx;
    if (P > 1) begin : g_grp
        assign gs_data    = req_data_g[gsel];
        assign gs_blends  = req_blends_g[gsel];
        assign gs_border  = req_border_g[gsel];
        assign gs_lodfrac = req_lodfrac_g[gsel];
        assign gs_gather  = req_gather_g[gsel];
        assign gs_flip    = req_flip_g[gsel];
        assign gs_ref     = req_ref_g[gsel];
        assign gs_reffx   = req_reffx_g[gsel];
    end else begin : g_one
        assign gs_data    = req_data_g[0];
        assign gs_blends  = req_blends_g[0];
        assign gs_border  = req_border_g[0];
        assign gs_lodfrac = req_lodfrac_g[0];
        assign gs_gather  = req_gather_g[0];
        assign gs_flip    = req_flip_g[0];
        assign gs_ref     = req_ref_g[0];
        assign gs_reffx   = req_reffx_g[0];
        `UNUSED_VAR (gsel)
    end

    tex_cmp_ref_t [W-1:0] gs_refp;
    for (genvar j = 0; j < W; ++j) begin : g_refp
        tex_cmp_ref_t refp;
        assign refp = tex_cmp_ref_prep(gs_ref[j], (req_format == TEX_FMT_D32F));
        if (`TEX_XCUT_FX) begin : g_xfx
            // FPGA-only (TEX_XCUTS): the fraction's shifter is off the response
            // -> ref slot read -> pipe_rega path (U55C -0.024 ns); fx does not
            // depend on the format, so the prepared value is the same
            assign gs_refp[j] = {gs_reffx[j], refp.key, refp.bkey, refp.le0, refp.ge1, refp.nan, refp.bnan};
            `UNUSED_VAR (refp.fx)
        end else begin : g_nfx
            assign gs_refp[j] = refp;
            `UNUSED_VAR (gs_reffx[j])
        end
    end

    wire reduce_min_in = (req_reduction == 2'(`VX_TEX_REDUCTION_MIN));
    wire [TG_W-1:0] tg_in = {req_tag, reduce_min_in, req_tri, req_level, req_pair_id, grp, grp_last};

    // Stage A register: the group's lanes and the request's fields leave the
    // sampler's input here, so the response register's fan-out, the lane-group
    // select, the reference slot's read and the reference's preparation take
    // one cycle, the compare and the tap selects the next (ASAP7: 51 levels from
    // the response register to pipe_reg0 before; U55C's worst path).
    wire valid_a, cmp_a;
    wire [TG_W-1:0] tg_a;
    wire [TEX_FORMAT_BITS-1:0] format_a;
    wire [TEX_CMP_BITS-1:0] compare_a;
    wire [31:0] bordercolor_a;
    wire [1:0] reduction_a;
    wire [W-1:0][3:0][31:0]                 gl_data;
    wire [W-1:0][1:0][`TEX_BLEND_FRAC-1:0]  gl_blends;
    wire [W-1:0][3:0]                       gl_border;
    wire [W-1:0][LODFRAC_W-1:0]             gl_lodfrac;
    wire [W-1:0][2:0]                       gl_gather;
    wire [W-1:0][1:0]                       gl_flip;
    tex_cmp_ref_t [W-1:0]                   gl_refp;
    VX_pipe_register #(
        .DATAW  (1 + TG_W + 1 + TEX_FORMAT_BITS + TEX_CMP_BITS + 32 + 2 + W * (4 * 32 + 2 * `TEX_BLEND_FRAC + 4 + LODFRAC_W + 3 + 2 + $bits(tex_cmp_ref_t))),
        .RESETW (1)
    ) pipe_rega (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({n_req_valid, tg_in, req_cmp, req_format, req_compare, req_bordercolor, req_reduction, gs_data, gs_blends, gs_border, gs_lodfrac, gs_gather, gs_flip, gs_refp}),
        .data_out ({valid_a,     tg_a,  cmp_a,   format_a,   compare_a,   bordercolor_a,   reduction_a,   gl_data, gl_blends, gl_border, gl_lodfrac, gl_gather, gl_flip, gl_refp})
    );

    tex_cmp_raw_t [W-1:0][3:0] cmp_raw;
    for (genvar i = 0; i < W; ++i) begin : g_compare
        VX_tex_compare #(
            .NUM_TAPS (4)
        ) tex_compare (
            .format       (format_a),
            .ref_p        (gl_refp[i]),
            .texels       (gl_data[i]),
            .border       (gl_border[i]),
            .border_depth (bordercolor_a),
            .raw          (cmp_raw[i])
        );
    end

    // FPGA-only cut (TEX_XCUTS): the compare's relations and the stage's fields
    // registered before the border/compare select and the gather (U55C: 13
    // endpoints pipe_rega -> compare -> select -> pipe_reg0 at -0.045 ns).
    // Every side field of the narrow path rides these registers, so the pass
    // and its pair state stay together; the pipeline is one cycle longer. The
    // compares' outcomes are registered, their select and the function test
    // follow (ahead of the register they took the key compare to 16 levels).
    wire valid_b, cmp_b;
    wire [TEX_CMP_BITS-1:0] compare_b;
    wire [TG_W-1:0] tg_b;
    wire [TEX_FORMAT_BITS-1:0] format_b;
    wire [31:0] bordercolor_b;
    wire [1:0] reduction_b;
    wire [W-1:0][3:0][31:0]                 gb_data;
    wire [W-1:0][1:0][`TEX_BLEND_FRAC-1:0]  gb_blends;
    wire [W-1:0][3:0]                       gb_border;
    wire [W-1:0][LODFRAC_W-1:0]             gb_lodfrac;
    wire [W-1:0][2:0]                       gb_gather;
    wire [W-1:0][1:0]                       gb_flip;
    tex_cmp_raw_t [W-1:0][3:0]              cmp_raw_b;
    if (`TEX_XCUT_SB) begin : g_xcut_b
        VX_pipe_register #(
            .DATAW  (1 + TG_W + 1 + TEX_FORMAT_BITS + TEX_CMP_BITS + 32 + 2 + W * (4 * 32 + 2 * `TEX_BLEND_FRAC + 4 + LODFRAC_W + 3 + 2 + 4 * $bits(tex_cmp_raw_t))),
            .RESETW (1)
        ) pipe_regb (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_out),
            .data_in  ({valid_a, tg_a, cmp_a, format_a, compare_a, bordercolor_a, reduction_a, gl_data, gl_blends, gl_border, gl_lodfrac, gl_gather, gl_flip, cmp_raw}),
            .data_out ({valid_b, tg_b, cmp_b, format_b, compare_b, bordercolor_b, reduction_b, gb_data, gb_blends, gb_border, gb_lodfrac, gb_gather, gb_flip, cmp_raw_b})
        );
    end else begin : g_no_xcut_b
        assign {valid_b, tg_b, cmp_b, format_b, compare_b, bordercolor_b, reduction_b, gb_data, gb_blends, gb_border, gb_lodfrac, gb_gather, gb_flip, cmp_raw_b}
             = {valid_a, tg_a, cmp_a, format_a, compare_a, bordercolor_a, reduction_a, gl_data, gl_blends, gl_border, gl_lodfrac, gl_gather, gl_flip, cmp_raw};
    end

    wire [W-1:0][3:0] cmp_pass_b;
    for (genvar i = 0; i < W; ++i) begin : g_cmp_pass
        for (genvar j = 0; j < 4; ++j) begin : g_j
            assign cmp_pass_b[i][j] = tex_cmp_pass(compare_b, tex_cmp_rel(cmp_raw_b[i][j]));
        end
    end

    wire [W-1:0][3:0][31:0] fmt_texels, sel_texels;
    for (genvar i = 0; i < W; ++i) begin : g_fmt_texels
        for (genvar j = 0; j < 4; ++j) begin : g_j
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            // TEX format extension: the decoder at the tcache response
            // expanded every colour format already; a depth texel sampled
            // without a compare takes the base unit's expand (its byte as alpha).
            wire is_depth = (format_b == TEX_FMT_D16) || (format_b == TEX_FMT_D24)
                         || (format_b == TEX_FMT_D32F);
            assign fmt_texels[i][j] = is_depth ? {gb_data[i][j][7:0], 24'hffffff} : gb_data[i][j];
        `else
            VX_tex_format tex_format (
                .format    (format_b),
                .texel_in  (gb_data[i][j]),
                .texel_out (fmt_texels[i][j])
            );
        `endif
            // A tap that left the texture takes the border colour instead of
            // what its address returned (after the decode: the border colour is
            // in the sampler's working format already). A compare's taps carry
            // their 0/1 results instead, which the blends below do not read.
            assign sel_texels[i][j] = cmp_b ? 32'(cmp_pass_b[i][j])
                                    : gb_border[i][j] ? bordercolor_b
                                                     : fmt_texels[i][j];
        end
    end

    // textureGather: the chosen channel of the four decoded taps, as bytes in
    // GL gather order -- taps (u-,v+), (u+,v+), (u+,v-), (u-,v-), each tap index
    // taken through the lane's mirror flip so a reflected axis still returns
    // its lower texel first. It enters the lerps as corner 0 with zero weights.
    wire [W-1:0][31:0] gather_texel;
    wire [W-1:0]       gather_en;
    for (genvar i = 0; i < W; ++i) begin : g_gather
        wire [1:0] comp = gb_gather[i][1:0];
        wire [4:0] shift = (comp == 2'd0) ? 5'd16 : (comp == 2'd1) ? 5'd8 : (comp == 2'd2) ? 5'd0 : 5'd24;
        wire [1:0] f = gb_flip[i];
        assign gather_texel[i] = {8'(sel_texels[i][2'd0 ^ f] >> shift), 8'(sel_texels[i][2'd1 ^ f] >> shift),
                                  8'(sel_texels[i][2'd3 ^ f] >> shift), 8'(sel_texels[i][2'd2 ^ f] >> shift)};
        assign gather_en[i] = gb_gather[i][2];
    end

    wire [W-1:0][3:0][31:0] sel_texels_p0;
    wire [W-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends_p0;
    wire [W-1:0][LODFRAC_W-1:0] lodfrac_p0;
    wire [W-1:0] two;   // the lane blends two levels
    wire [W-1:0][15:0] uv_p0, uv_s0;
    for (genvar i = 0; i < W; ++i) begin : g_side_in
        for (genvar j = 0; j < 4; ++j) begin : g_j
            assign sel_texels_p0[i][j] = (gather_en[i] && j == 0) ? gather_texel[i] : sel_texels[i][j];
        end
    `ifdef VX_DBG_TEX_SHARE_BAD
        // known-bad control VX_DBG_TEX_SHARE_BAD=1: a gather lane keeps its u
        // weight, so its bytes are blended instead of passed
        if (`VX_DBG_TEX_SHARE_BAD == 1) begin : g_bad1
            assign blends_p0[i] = gather_en[i] ? {`TEX_BLEND_FRAC'(0), gb_blends[i][0]} : gb_blends[i];
        end else begin : g_good
            assign blends_p0[i] = gather_en[i] ? '0 : gb_blends[i];
        end
    `else
        assign blends_p0[i] = gather_en[i] ? '0 : gb_blends[i];
    `endif
        assign lodfrac_p0[i] = gather_en[i] ? '0 : gb_lodfrac[i];
        // a compare's bilinear weights come from u * v (cmp_q below)
        assign uv_p0[i] = 16'(blends_p0[i][0]) * 16'(blends_p0[i][1]);
        assign two[i] = (lodfrac_p0[i] != '0);
    end

    wire reduce_en_a  = (reduction_b != 2'(`VX_TEX_REDUCTION_AVG));

    wire valid_s0;
    wire [TG_W-1:0] tg_s0, tg_s1, tg_s1b, tg_s2, tg_out;
    wire reduce_en_s0, cmp_s0;
    wire [W-1:0] gather_s0, two_s0, two_s1, two_s1b, two_s2;
    wire [W-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends_s0;
    wire [W-1:0][LODFRAC_W-1:0] lodfrac_s0, lodfrac_s1, lodfrac_s1b, lodfrac_s2;
    wire [W-1:0][3:0][31:0] texels_s0;

    VX_pipe_register #(
        .DATAW  (1 + TG_W + 2 + 2 * W + W * (16 + LODFRAC_W + 2 * `TEX_BLEND_FRAC + 4 * 32)),
        .RESETW (1)
    ) pipe_reg0 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({valid_b,  tg_b,  reduce_en_a,  cmp_b,   gather_en, two,    uv_p0, blends_p0, lodfrac_p0, sel_texels_p0}),
        .data_out ({valid_s0,    tg_s0, reduce_en_s0, cmp_s0,  gather_s0, two_s0, uv_s0, blends_s0, lodfrac_s0, texels_s0})
    );
    wire reduce_min_s0 = tg_s0[3 + PW + PAIRW];

    // A compare's result: its taps' 0/1 values blended by the weights, in Q16
    // (65536 is 1, exact with 8-bit weights), as an f32. The two taps of each
    // row are summed here, the rows after the side path's first register, the
    // conversion to an f32 after its second.
    wire [W-1:0][16:0] cmp_qa, cmp_qb;
    `STATIC_ASSERT(`TEX_BLEND_FRAC == 8, ("the compare result assumes 8-bit blend weights"))
    for (genvar i = 0; i < W; ++i) begin : g_cmp_q
        // the taps' weights (256 - u)(256 - v), u(256 - v), (256 - u)v, uv from
        // u * v (registered) by shifts and adds, then the passing taps' sum
        wire [16:0] uu  = {1'b0, blends_s0[i][0], 8'd0};
        wire [16:0] vv  = {1'b0, blends_s0[i][1], 8'd0};
        wire [16:0] w3  = 17'(uv_s0[i]);
        wire [16:0] w1  = uu - w3;
        wire [16:0] w2  = vv - w3;
        wire [16:0] w0  = 17'h10000 - uu - vv + w3;
        wire [3:0] p;
        for (genvar j = 0; j < 4; ++j) begin : g_p
            assign p[j] = texels_s0[i][j][0];
        end
        // each at most 65536, as is their sum
        assign cmp_qa[i] = (p[0] ? w0 : 17'd0) + (p[1] ? w1 : 17'd0);
        assign cmp_qb[i] = (p[2] ? w2 : 17'd0) + (p[3] ? w3 : 17'd0);
    end

    // Min/max reduction: per channel, over the taps whose blend weight is not
    // zero -- tap 0 always, tap 1 with a u weight, tap 2 with a v weight, tap 3
    // with both. The two levels' values meet at the level stage.
    function automatic [31:0] reduce4x8(input [31:0] a, input [31:0] b, input is_min);
        for (integer c = 0; c < 4; ++c) begin
            reduce4x8[c*8 +: 8] = ((a[c*8 +: 8] < b[c*8 +: 8]) == is_min) ? a[c*8 +: 8] : b[c*8 +: 8];
        end
    endfunction

    wire [W-1:0][31:0] level_texel;
    for (genvar i = 0; i < W; ++i) begin : g_reduce
        wire has_u = (blends_s0[i][0] != '0);
        wire has_v = (blends_s0[i][1] != '0);
        wire [31:0] t01 = has_u ? reduce4x8(texels_s0[i][0], texels_s0[i][1], reduce_min_s0) : texels_s0[i][0];
        wire [31:0] t23 = has_u ? reduce4x8(texels_s0[i][2], texels_s0[i][3], reduce_min_s0) : texels_s0[i][2];
        assign level_texel[i] = has_v ? reduce4x8(t01, t23, reduce_min_s0) : t01;
    end

    // a min/max or compare lane's result (not a gather's) joins the V lerp
    // three cycles on, with the V and level weights zero: the first of the
    // three registers holds the reduction and the compare's row sums, the
    // second the Q16 sum, the f32 conversion runs between it and the third
    wire [W-1:0] side_v_s0, side_v_sa, side_v_s1;
    wire [W-1:0][31:0] side_val_s1;
    for (genvar i = 0; i < W; ++i) begin : g_side_v
        assign side_v_s0[i] = (reduce_en_s0 || cmp_s0) && ~gather_s0[i];
    end
    `STATIC_ASSERT (LERP_LAT >= 3, ("the side path takes three registers"))
    wire cmp_sa, cmp_sb;
    wire [W-1:0] side_v_sb;
    wire [W-1:0][16:0] cmp_qa_sa, cmp_qb_sa, cmp_q_sa, cmp_q_sb;
    wire [W-1:0][31:0] level_texel_sa, level_texel_sb;
    VX_pipe_register #(
        .DATAW  (1 + W * (1 + 2 * 17 + 32)),
        .RESETW (0)
    ) side_rega (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({cmp_s0, side_v_s0, cmp_qa,    cmp_qb,    level_texel}),
        .data_out ({cmp_sa, side_v_sa, cmp_qa_sa, cmp_qb_sa, level_texel_sa})
    );
    for (genvar i = 0; i < W; ++i) begin : g_cmp_sum
        assign cmp_q_sa[i] = cmp_qa_sa[i] + cmp_qb_sa[i];
    end
    VX_pipe_register #(
        .DATAW  (1 + W * (1 + 17 + 32)),
        .RESETW (0)
    ) side_regb (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({cmp_sa, side_v_sa, cmp_q_sa, level_texel_sa}),
        .data_out ({cmp_sb, side_v_sb, cmp_q_sb, level_texel_sb})
    );
    wire [W-1:0][31:0] reduced_texel;
    for (genvar i = 0; i < W; ++i) begin : g_cmp_result
        wire [16:0] q = cmp_q_sb[i];
        reg [31:0] result_w;
        always @(*) begin
            result_w = '0;
            if (q[16]) begin
                result_w = 32'h3f800000;
            end else begin
                for (integer k = 0; k < 16; ++k) begin
                    if (q[k]) begin
                        // q / 2^16 = 1.m * 2^(k - 16)
                        result_w = {1'b0, 8'(111 + k), 23'(24'(q[15:0]) << (23 - k))};
                    end
                end
            end
        end
        assign reduced_texel[i] = cmp_sb ? result_w : level_texel_sb[i];
    end
    VX_shift_register #(
        .DATAW  (W * 33),
        .DEPTH  (LERP_LAT - 2),
        .RESETW (0)
    ) side_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({side_v_sb, reduced_texel}),
        .data_out ({side_v_s1, side_val_s1})
    );

    wire [W-1:0][31:0] texel_ul, texel_uh, texel_lod, filtered;
    for (genvar i = 0; i < W; ++i) begin : g_tex_lerp_U
        for (genvar j = 0; j < 4; ++j) begin : g_j
            VX_tex_lerp #(
                .LATENCY (LERP_LAT)
            ) tex_lerp_ul (
                .clk  (clk),
                .reset(reset),
                .enable(~stall_out),
                .in1  (texels_s0[i][0][j*8 +: 8]),
                .in2  (texels_s0[i][1][j*8 +: 8]),
                .frac (blends_s0[i][0]),
                .out  (texel_ul[i][j*8 +: 8])
            );
            VX_tex_lerp #(
                .LATENCY (LERP_LAT)
            ) tex_lerp_uh (
                .clk  (clk),
                .reset(reset),
                .enable(~stall_out),
                .in1  (texels_s0[i][2][j*8 +: 8]),
                .in2  (texels_s0[i][3][j*8 +: 8]),
                .frac (blends_s0[i][0]),
                .out  (texel_uh[i][j*8 +: 8])
            );
        end
    end

    wire [W-1:0][`TEX_BLEND_FRAC-1:0] blend_v_s0, blend_v_s1;
    wire [W-1:0][LODFRAC_W-1:0] lodfrac_s0_v;
    for (genvar i = 0; i < W; ++i) begin : g_blend_v
    `ifdef VX_DBG_TEX_SHARE_BAD
        // known-bad control VX_DBG_TEX_SHARE_BAD=2: a min/max or compare lane
        // keeps its v weight at the shared V lerp
        assign blend_v_s0[i] = (side_v_s0[i] && `VX_DBG_TEX_SHARE_BAD != 2) ? '0 : blends_s0[i][1];
    `else
        assign blend_v_s0[i] = side_v_s0[i] ? '0 : blends_s0[i][1];
    `endif
        assign lodfrac_s0_v[i] = side_v_s0[i] ? '0 : lodfrac_s0[i];
    end

    wire valid_s1, valid_s1b, valid_s2;
    VX_shift_register #(
        .DATAW  (1 + TG_W + W + W * (LODFRAC_W + `TEX_BLEND_FRAC)),
        .DEPTH  (LERP_LAT),
        .RESETW (1)
    ) shift_reg1 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({valid_s0, tg_s0, two_s0, blend_v_s0, lodfrac_s0_v}),
        .data_out ({valid_s1, tg_s1, two_s1, blend_v_s1, lodfrac_s1})
    );

    for (genvar i = 0; i < W; ++i) begin : g_tex_lerp_V
        for (genvar j = 0; j < 4; ++j) begin : g_j
            VX_tex_lerp #(
                .LATENCY (LERP_LAT)
            ) tex_lerp_v (
                .clk  (clk),
                .reset(reset),
                .enable(~stall_out),
                .in1  (side_v_s1[i] ? side_val_s1[i][j*8 +: 8] : texel_ul[i][j*8 +: 8]),
                .in2  (texel_uh[i][j*8 +: 8]),
                .frac (blend_v_s1[i]),
                .out  (texel_lod[i][j*8 +: 8])
            );
        end
    end

    // split so the hold RAM's registered read is addressed one cycle ahead
    VX_shift_register #(
        .DATAW  (1 + TG_W + W + W * LODFRAC_W),
        .DEPTH  (LERP_LAT - 1),
        .RESETW (1)
    ) shift_reg2a (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({valid_s1,  tg_s1,  two_s1,  lodfrac_s1}),
        .data_out ({valid_s1b, tg_s1b, two_s1b, lodfrac_s1b})
    );
    VX_pipe_register #(
        .DATAW  (1 + TG_W + W + W * LODFRAC_W),
        .RESETW (1)
    ) shift_reg2b (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({valid_s1b, tg_s1b, two_s1b, lodfrac_s1b}),
        .data_out ({valid_s2,  tg_s2,  two_s2,  lodfrac_s2})
    );

    // ---- the narrow hold: the level stage ----
    wire           last_s2   = tg_s2[0];
    wire [PW-1:0]  grp_s2    = tg_s2[1 +: PW];
    wire [PAIRW-1:0] id_s2   = tg_s2[1 + PW +: PAIRW];
    wire           level_s2  = tg_s2[1 + PW + PAIRW];
    wire           tri_s2    = tg_s2[2 + PW + PAIRW];
    wire           rmin_s2   = tg_s2[3 + PW + PAIRW];
    wire [PW-1:0]  grp_s1b   = tg_s1b[1 +: PW];
    wire [PAIRW-1:0] id_s1b  = tg_s1b[1 + PW +: PAIRW];
    `UNUSED_VAR (tg_s1b[0])
    `UNUSED_VAR (tg_s1b[TG_W-1:1 + PW + PAIRW])

    localparam HSIZE = PAIRS * P;
    localparam HAW   = `LOG2UP(HSIZE);
    wire [HAW-1:0] h_raddr, h_waddr;
`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=7: every pair takes entry 0 of the
    // hold RAM and of the arrived bits (each still released by its own id), so
    // pairs open at the same time alias (fails only when passes of two pairs
    // interleave at the sampler)
    wire [PAIRW-1:0] hid_s2  = (`VX_DBG_TEX_OPT_BAD == 7) ? '0 : id_s2;
    wire [PAIRW-1:0] hid_s1b = (`VX_DBG_TEX_OPT_BAD == 7) ? '0 : id_s1b;
`else
    wire [PAIRW-1:0] hid_s2  = id_s2;
    wire [PAIRW-1:0] hid_s1b = id_s1b;
`endif
    if (P > 1) begin : g_haddr
        assign h_raddr = HAW'({hid_s1b, grp_s1b});
        assign h_waddr = HAW'({hid_s2, grp_s2});
    end else begin : g_haddr1
        assign h_raddr = HAW'(hid_s1b);
        assign h_waddr = HAW'(hid_s2);
        `UNUSED_VAR ({grp_s1b, grp_s2})
    end
    wire first_s2  = ~arrived[hid_s2];
    wire hold_go   = ~stall_out && valid_s2 && tri_s2;
    wire h_wren    = hold_go && first_s2;
    wire second_s2 = tri_s2 && ~first_s2;
    wire [W-1:0][31:0] h_rdata, h_held;

    VX_dp_ram #(
        .DATAW    (W * 32),
        .SIZE     (HSIZE),
        .OUT_REG  (1),
        // FPGA-only (TEX_XCUTS): distributed RAM with a fabric output register;
        // the block RAM's clock-to-out bounded the level lerps' pre-adders and
        // the group assembly (U55C -0.013 / -0.003 ns). 64 x 128 bits at NT16.
        .LUTRAM   (`TEX_XCUT_HL ? 1 : 0),
        .RDW_MODE ("R")
    ) hold_ram (
        .clk   (clk),
        .reset (reset),
        .read  (~stall_out),
        .write (h_wren),
        .wren  (1'b1),
        .waddr (h_waddr),
        .wdata (texel_lod),
        .raddr (h_raddr),
        .rdata (h_rdata)
    );
    // a pass right behind its pair's same group (one group per pass) reads
    // before the write lands
    reg h_byp;
    reg [W-1:0][31:0] h_bdata;
`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=9: the bypass register loads while
    // the output stalls (fails only under response backpressure)
    wire h_byp_en = ~stall_out || (`VX_DBG_TEX_OPT_BAD == 9);
`else
    wire h_byp_en = ~stall_out;
`endif
    always @(posedge clk) begin
        if (h_byp_en) begin
            h_byp   <= h_wren && (h_waddr == h_raddr);
            h_bdata <= texel_lod;
        end
    end
    assign h_held = h_byp ? h_bdata : h_rdata;

    assign n_arr_we  = hold_go && last_s2;
    assign n_arr_id  = hid_s2;
    assign n_arr_val = first_s2;
    wire n_rel = hold_go && last_s2 && ~first_s2;

    wire [W-1:0][31:0] lv_in1, lv_in2;
    for (genvar i = 0; i < W; ++i) begin : g_level
    `ifdef VX_DBG_TEX_OPT_BAD
        // known-bad control VX_DBG_TEX_OPT_BAD=1: the held level and this
        // pass's level swapped
        wire held_lo = (`VX_DBG_TEX_OPT_BAD == 1) ? ~level_s2 : level_s2;
    `else
        wire held_lo = level_s2;
    `endif
        wire [31:0] l_lo = (second_s2 && held_lo) ? h_held[i] : texel_lod[i];
    `ifdef VX_DBG_TEX_OPT_BAD
        // known-bad control VX_DBG_TEX_OPT_BAD=8: a second pass of level 0
        // (its pair's level-1 pass came first) ignores the held level 1 (fails
        // only when level 1 arrives first, e.g. under VX_DBG_TEX_L1_FIRST)
        wire [31:0] l_hi = (second_s2 && ~held_lo && (`VX_DBG_TEX_OPT_BAD != 8)) ? h_held[i] : texel_lod[i];
    `else
        wire [31:0] l_hi = (second_s2 && ~held_lo) ? h_held[i] : texel_lod[i];
    `endif
    `ifdef VX_DBG_TEX_OPT_BAD
        // known-bad control VX_DBG_TEX_OPT_BAD=2: the level min/max ignores
        // the held level
        wire red2 = second_s2 && two_s2[i] && (`VX_DBG_TEX_OPT_BAD != 2);
    `else
        wire red2 = second_s2 && two_s2[i];
    `endif
        // a min/max lane's level weight is zero here (it rides as a side
        // lane): its two levels meet in the min/max, then pass through
    `ifdef VX_DBG_TEX_OPT_BAD
        // known-bad control VX_DBG_TEX_OPT_BAD=6: a lane with no level fraction
        // takes the second pass's value, whichever level that pass read
        wire [31:0] l_one = (`VX_DBG_TEX_OPT_BAD == 6 && ~two_s2[i]) ? texel_lod[i] : l_lo;
    `else
        wire [31:0] l_one = l_lo;
    `endif
        assign lv_in1[i] = red2 && (lodfrac_s2[i] == '0) ? reduce4x8(h_held[i], texel_lod[i], rmin_s2) : l_one;
        assign lv_in2[i] = l_hi;
    end

    // Blend the two levels. The level weight truncates rather than rounds,
    // the form the software sampler blends levels in; a sample that moves
    // between the two paths then keeps the same value.
    for (genvar i = 0; i < W; ++i) begin : g_tex_lerp_LOD
        for (genvar j = 0; j < 4; ++j) begin : g_j
            VX_tex_lerp #(
                .LATENCY (LERP_LAT),
                .ROUND   (0)
            ) tex_lerp_lod (
                .clk  (clk),
                .reset(reset),
                .enable(~stall_out),
                .in1  (lv_in1[i][j*8 +: 8]),
                .in2  (lv_in2[i][j*8 +: 8]),
                .frac (lodfrac_s2[i]),
                .out  (filtered[i][j*8 +: 8])
            );
        end
    end

    // the first pass of a pair leaves nothing
    wire valid_out, drop_out;
    VX_shift_register #(
        .DATAW  (1 + 1 + TG_W),
        .DEPTH  (LERP_LAT),
        .RESETW (1)
    ) shift_reg3 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_out),
        .data_in  ({valid_s2,  tri_s2 && first_s2, tg_s2}),
        .data_out ({valid_out, drop_out,           tg_out})
    );

    // assemble the groups
    wire          last_out = tg_out[0];
    wire [PW-1:0] grp_out  = tg_out[1 +: PW];
    assign n_rsp_tag = tg_out[TG_W-1 -: REQ_TAGW];
    `UNUSED_VAR (tg_out[TG_W-REQ_TAGW-1:1 + PW])
    assign n_rsp_valid = valid_out && last_out && ~drop_out;
`ifdef VX_DBG_TEX_RSP_FREEZE
    // stress knob (with VX_DBG_TEX_RSP_THROTTLE; results unchanged): a cycle the
    // output is not accepted freezes the 8-bit pipeline even when it holds no
    // response, so every stage, the hold RAM read and its bypass among them,
    // sees stalls at any phase of a pair (with the output's own stall alone, the
    // cycle after a bypass load almost never stalls: the stage behind it holds
    // the pair's dropped first pass)
    assign stall_out   = ~rsp_ready;
`else
    assign stall_out   = n_rsp_valid && ~rsp_ready;
`endif
    if (P > 1) begin : g_asm
        reg [P-2:0][W-1:0][31:0] asm_data;
        always @(posedge clk) begin
            if (valid_out && ~last_out && ~drop_out && ~stall_out) begin
                asm_data[grp_out] <= filtered;
            end
        end
        assign n_rsp_data = {filtered, asm_data};
    end else begin : g_asm1
        assign n_rsp_data = filtered;
        `UNUSED_VAR (grp_out)
    end

    always @(posedge clk) begin
        if (reset) begin
            grp <= '0;
        end else if (n_req_valid && ~stall_out) begin
            grp <= grp_last ? '0 : (grp + PW'(1));
        end
    end

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // ---- the wide formats: the shared wide filter --------------------------
    // A wide pass takes the sampler's input while its lanes enter the wide
    // filter, WSLOTS lanes a cycle (max(1, lanes / 8) lane slots, the one unit
    // every request shares), WGROUPS cycles; the next pass, wide or narrow, may
    // follow at once. Up to two wide passes are in the filter or waiting to
    // leave, each owning an output slot its groups' results assemble in; they
    // leave in order, behind the 8-bit pipeline's responses.
    // The first pass of a mip-linear pair to reach the wide filter writes its
    // level words to the wide hold RAM as they come out and leaves no response;
    // the second reads them as it reaches the blend (VX_tex_wide's step 4a), so
    // it may follow the first directly once WGROUPS >= the filter's tail
    // (otherwise it waits WMINSEP cycles after the first started).

    localparam WSLOTS  = (NUM_LANES >= 8) ? (NUM_LANES / 8) : 1;
    localparam WGROUPS = NUM_LANES / WSLOTS;
    localparam WG_W    = `LOG2UP(WGROUPS);
    localparam LVL_W   = 2 * 29;
    `STATIC_ASSERT ((NUM_LANES % WSLOTS) == 0, ("invalid parameter"))
    localparam WSTAGES = `TEX_WIDE_STAGES;
    localparam [8:0] WCUTS = (WSTAGES == 5) ? 9'b001010101 : (WSTAGES == 6) ? 9'b001010111
                           : (WSTAGES == 7) ? 9'b001110111 : (WSTAGES == 8) ? 9'b011110111
                           : (WSTAGES == 9) ? 9'b011111111 : 9'b111111111;
    // registers to the one after step 3b (where the held words are taken)
    localparam WL3 = 32'(WCUTS[0]) + 32'(WCUTS[8]) + 32'(WCUTS[1]) + 32'(WCUTS[2]) + 32'(WCUTS[3]) + 32'(WCUTS[4]);
    // a pair's second pass starts at least this many cycles after its first:
    // the first's group g leaves (and is written) at start + g + WSTAGES, the
    // second's is read at its start + g + WL3 - 1, and must come strictly later
    localparam WMINSEP = WSTAGES - WL3 + 2;
    localparam WC_W = `LOG2UP(WMINSEP + 1);

    wire req_wide = tex_fmt_wide(req_format);

    // the border colour as halves R, G, B, A (each byte / 255)
    wire [3:0][15:0] border_h;
    assign border_h[0] = tex_unorm8_half(req_bordercolor[23:16]);
    assign border_h[1] = tex_unorm8_half(req_bordercolor[15:8]);
    assign border_h[2] = tex_unorm8_half(req_bordercolor[7:0]);
    assign border_h[3] = tex_unorm8_half(req_bordercolor[31:24]);

    // the pair index of the wide path's hold RAM and arrived bits; under the
    // known-bad control VX_DBG_TEX_OPT_BAD=7 every pair takes entry 0 (each is
    // still released by its own id): a pair's first pass starting while the
    // previous pair's second pass holds a slot then reads as a second pass
    function automatic [PAIRW-1:0] wid_a(input [PAIRW-1:0] id);
    `ifdef VX_DBG_TEX_OPT_BAD
        wid_a = (`VX_DBG_TEX_OPT_BAD == 7) ? '0 : id;
    `else
        wid_a = id;
    `endif
    endfunction

    // the two output slots
    reg [1:0]                 ws_busy, ws_done, ws_tri, ws_first, ws_level;
    reg [1:0][PAIRW-1:0]      ws_id;
    reg [1:0][REQ_TAGW-1:0]   ws_tag;
    reg [1:0][WG_W:0]         ws_cnt;     // groups out
    reg [1:0][WC_W-1:0]       ws_age;     // cycles since the pass started (saturating)
    reg [1:0][NUM_LANES-1:0][31:0] ws_data;
    reg                       ws_alloc;
    // the head: the oldest busy slot (slots start alternately, so with both
    // busy the next to allocate is the older). A register advanced on the
    // head's own events lost the order when the other slot's first pass
    // dropped while the head's response waited at the output: the head then
    // moved onto a free slot and the next response was never offered (rtlsim
    // hang under response backpressure, VX_DBG_TEX_RSP_THROTTLE).
    wire                      ws_head = ws_busy[ws_alloc] ? ws_alloc : ~ws_alloc;

    reg            wissue;    // a pass's groups entering
    reg [WG_W-1:0] wgrp;
    reg            wslot;     // its output slot
    wire wlast = wissue && (wgrp == WG_W'(WGROUPS - 1));

    // a new wide pass: a free slot, and its pair's first pass far enough ahead
    wire [1:0] same_id;
    for (genvar k = 0; k < 2; ++k) begin : g_same
        assign same_id[k] = ws_busy[k] && ws_tri[k] && (wid_a(ws_id[k]) == wid_a(req_pair_id));
    end
    wire w_wait = (same_id[0] && (ws_age[0] < WC_W'(WMINSEP)))
               || (same_id[1] && (ws_age[1] < WC_W'(WMINSEP)));
    wire w_start = req_valid && req_wide && ~wissue && ~ws_busy[ws_alloc] && ~w_wait;
    // the first of its pair to reach the filter: none ahead in a slot, none held
    wire w_first = ~(arrived[wid_a(req_pair_id)] || (| same_id));

    // the group's lanes, border taps replaced by the border's halves
    wire [WG_W-1:0] cgrp = w_start ? '0 : wgrp;
    wire [WSLOTS-1:0][3:0][31:0] wtaps;
    wire [WSLOTS-1:0][1:0][`TEX_BLEND_FRAC-1:0] wblends;
    wire [WSLOTS-1:0][LODFRAC_W-1:0] wlodfrac;
    wire [WSLOTS-1:0] wbilinear;
    // (the lanes of group 0 and of wgrp are both selected, and w_start picks
    // one after: the select by cgrp sat behind the start decision)
    for (genvar s = 0; s < WSLOTS; ++s) begin : g_wslot
        wire [`LOG2UP(NUM_LANES)-1:0] lane_g = `LOG2UP(NUM_LANES)'(wgrp * WSLOTS + s);
        wire [`LOG2UP(NUM_LANES)-1:0] lane_0 = `LOG2UP(NUM_LANES)'(s);
        for (genvar j = 0; j < 4; ++j) begin : g_j
            wire [31:0] tap_g = req_border[lane_g][j]
                              ? (req_pair[lane_g] ? {border_h[3], border_h[2]} : {border_h[1], border_h[0]})
                              : req_data[lane_g][j];
            wire [31:0] tap_0 = req_border[lane_0][j]
                              ? (req_pair[lane_0] ? {border_h[3], border_h[2]} : {border_h[1], border_h[0]})
                              : req_data[lane_0][j];
            assign wtaps[s][j] = w_start ? tap_0 : tap_g;
        end
        assign wblends[s]   = w_start ? req_blends[lane_0]   : req_blends[lane_g];
        assign wlodfrac[s]  = w_start ? req_lodfrac[lane_0]  : req_lodfrac[lane_g];
        assign wbilinear[s] = w_start ? req_bilinear[lane_0] : req_bilinear[lane_g];
    end
    wire w_in = w_start || wissue;
    wire w_slot_in = w_start ? ws_alloc : wslot;
    wire w_second_in = ws_tri[w_slot_in] && ~ws_first[w_slot_in];
    wire w_tri_in    = w_start ? req_tri : ws_tri[w_slot_in];
    wire w_first_in  = w_start ? w_first : ws_first[w_slot_in];
    wire w_level_in  = w_start ? req_level : ws_level[w_slot_in];
    `UNUSED_VAR (w_second_in)

`ifdef VX_DBG_TEX_OPT_BAD
    // known-bad control VX_DBG_TEX_OPT_BAD=3: the wide blend takes the held
    // level for this pass's
    wire wlevel_q = (`VX_DBG_TEX_OPT_BAD == 3) ? ~w_level_in : w_level_in;
`else
    wire wlevel_q = w_level_in;
`endif

    // the wide hold: PAIRS x WGROUPS entries of WSLOTS level words
    wire [WSLOTS-1:0][LVL_W-1:0] wheld, wlvl;
    wire wres_valid, w3_valid;
    wire [WG_W-1:0] wres_grp, w3_grp;
    wire wres_slot, w3_slot;
    wire [WSLOTS-1:0][31:0] wres;
    localparam WHSIZE = PAIRS * WGROUPS;
    localparam WHAW   = `LOG2UP(WHSIZE);
    wire [WHAW-1:0] wh_raddr, wh_waddr;
    if (WGROUPS > 1) begin : g_whaddr
        assign wh_raddr = WHAW'({wid_a(ws_id[w3_slot]), w3_grp});
        assign wh_waddr = WHAW'({wid_a(ws_id[wres_slot]), wres_grp});
    end else begin : g_whaddr1
        assign wh_raddr = WHAW'(wid_a(ws_id[w3_slot]));
        assign wh_waddr = WHAW'(wid_a(ws_id[wres_slot]));
        `UNUSED_VAR ({w3_grp, wres_grp})
    end
    wire w_drop_res = ws_tri[wres_slot] && ws_first[wres_slot];
    VX_dp_ram #(
        .DATAW    (WSLOTS * LVL_W),
        .SIZE     (WHSIZE),
        .OUT_REG  (1),
        .RDW_MODE ("R")
    ) whold_ram (
        .clk   (clk),
        .reset (reset),
        .read  (w3_valid),
        .write (wres_valid && w_drop_res),
        .wren  (1'b1),
        .waddr (wh_waddr),
        .wdata (wlvl),
        .raddr (wh_raddr),
        .rdata (wheld)
    );

    // The wide filter's input register: the group's lanes leave the sampler's
    // input here, so the start decision and the lane-group select take one
    // cycle and the wide filter's step 1 the next (ASAP7: 52 levels from the
    // response register to the wide filter's first register before). Every
    // pass's groups shift by the same cycle, so WMINSEP and the hold RAM's
    // read/write order are unchanged.
    wire w_in_r, w_slot_in_r, wlevel_r, wsecond_r;
    wire [WG_W-1:0] cgrp_r;
    wire [WSLOTS-1:0][3:0][31:0] wtaps_r;
    wire [WSLOTS-1:0][1:0][`TEX_BLEND_FRAC-1:0] wblends_r;
    wire [WSLOTS-1:0][LODFRAC_W-1:0] wlodfrac_r;
    wire [WSLOTS-1:0] wbilinear_r;
    VX_pipe_register #(
        .DATAW  (1 + WG_W + 1 + 1 + 1 + WSLOTS * (4 * 32 + 2 * `TEX_BLEND_FRAC + LODFRAC_W + 1)),
        .RESETW (1)
    ) wide_in_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({w_in,   cgrp,   w_slot_in,   wlevel_q, w_tri_in && ~w_first_in, wtaps,   wblends,   wlodfrac,   wbilinear}),
        .data_out ({w_in_r, cgrp_r, w_slot_in_r, wlevel_r, wsecond_r,              wtaps_r, wblends_r, wlodfrac_r, wbilinear_r})
    );

    VX_tex_wide #(
        .NUM_SLOTS (WSLOTS),
        .NCH       (2),
        .SIDE_W    (1 + WG_W + 1),
        .STAGES    (WSTAGES)
    ) tex_wide (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .side_in  ({w_in_r, cgrp_r, w_slot_in_r}),
        .taps     (wtaps_r),
        .blends   (wblends_r),
        .lodfrac  (wlodfrac_r),
        .bilinear (wbilinear_r),
        .level    ({WSLOTS{wlevel_r}}),
        .second   ({WSLOTS{wsecond_r}}),
        .held     (wheld),
        .side_3b  ({w3_valid, w3_grp, w3_slot}),
        .side_out ({wres_valid, wres_grp, wres_slot}),
        .result   (wres),
        .lvl_out  (wlvl)
    );

    // a slot's last group out: a first pass frees it (its pair now held), a
    // response waits at the head; responses leave behind the 8-bit pipeline's
    wire w_complete = wres_valid && (ws_cnt[wres_slot] == (WG_W+1)'(WGROUPS - 1));
    wire w_drop_fin = w_complete && w_drop_res;
    wire wout_valid = ws_busy[ws_head] && ws_done[ws_head];
    // (not in a cycle the 8-bit pipeline frees a pair id: one release a cycle;
    // while no narrow response is out the output does not stall, so n_rel is
    // n_rel_q then, and the offer does not depend on rsp_ready)
    wire n_rel_q    = valid_s2 && tri_s2 && last_s2 && ~first_s2;
    wire wout_offer = wout_valid && ~n_rel_q;
    wire wout_fire  = wout_offer && ~n_rsp_valid && rsp_ready;
    wire [NUM_LANES-1:0][31:0] wresult = ws_data[ws_head];
    wire [REQ_TAGW-1:0] wtag = ws_tag[ws_head];

    always @(posedge clk) begin
        if (reset) begin
            wissue   <= 1'b0;
            wgrp     <= '0;
            ws_busy  <= '0;
            ws_done  <= '0;
            ws_alloc <= 1'b0;
        end else begin
            if (w_start) begin
                wissue <= (WGROUPS > 1);
                wgrp   <= WG_W'(1);
                wslot  <= ws_alloc;
                ws_alloc <= ~ws_alloc;
                ws_busy[ws_alloc]  <= 1'b1;
                ws_done[ws_alloc]  <= 1'b0;
                ws_cnt[ws_alloc]   <= '0;
                ws_age[ws_alloc]   <= '0;
                ws_tri[ws_alloc]   <= req_tri;
                ws_first[ws_alloc] <= w_first;
                ws_level[ws_alloc] <= req_level;
                ws_id[ws_alloc]    <= req_pair_id;
                ws_tag[ws_alloc]   <= req_tag;
            end else if (wissue) begin
                wgrp <= wgrp + WG_W'(1);
                if (wlast) begin
                    wissue <= 1'b0;
                end
            end
            for (integer k = 0; k < 2; ++k) begin
                if (ws_busy[k] && ~(w_start && ws_alloc == 1'(k)) && ws_age[k] != WC_W'(WMINSEP)) begin
                    ws_age[k] <= ws_age[k] + WC_W'(1);
                end
            end
            if (wres_valid) begin
                ws_cnt[wres_slot] <= ws_cnt[wres_slot] + (WG_W+1)'(1);
                if (w_complete) begin
                    if (w_drop_res) begin
                        ws_busy[wres_slot] <= 1'b0;
                    end else begin
                        ws_done[wres_slot] <= 1'b1;
                    end
                end
            end
            if (wout_fire) begin
                ws_busy[ws_head] <= 1'b0;
            end
        end
        if (wres_valid) begin
            for (integer s = 0; s < WSLOTS; ++s) begin
                ws_data[wres_slot][32'(wres_grp) * WSLOTS + s] <= wres[s];
            end
        end
    end

    // the wide pairs' held marks: set when a first pass leaves, cleared when
    // its second one's response does
    assign w_arr_we  = w_drop_fin;
    assign w_arr_id  = wid_a(ws_id[wres_slot]);
    assign w_arr_val = 1'b1;
    wire w_rel = wout_fire && ws_tri[ws_head];
    assign w_clr_we = w_rel;
    assign w_clr_id = wid_a(ws_id[ws_head]);

    assign n_req_valid = req_valid && ~wissue && ~req_wide;
    assign req_ready   = (~wissue && ~req_wide && ~stall_out && grp_last) || wlast || (w_start && (WGROUPS == 1));
    // a wide result is offered only when it can leave this cycle (wout_offer):
    // offering it while a narrow release holds the release port let the
    // consumer take it without wout_fire, so it was delivered twice
    assign rsp_valid   = n_rsp_valid || wout_offer;
    assign rsp_data    = n_rsp_valid ? n_rsp_data : wresult;
    assign rsp_tag     = n_rsp_valid ? n_rsp_tag : wtag;
    assign rel_valid   = n_rel || w_rel;
    assign rel_id      = n_rel ? id_s2 : ws_id[ws_head];
    // (one pair's two passes take the same path: their format is the same)
`else
    assign w_arr_we  = 1'b0;
    assign w_arr_id  = '0;
    assign w_arr_val = 1'b0;
    assign w_clr_we  = 1'b0;
    assign w_clr_id  = '0;
    assign n_req_valid = req_valid;
    assign rsp_valid   = n_rsp_valid;
    assign rsp_data    = n_rsp_data;
    assign rsp_tag     = n_rsp_tag;
    assign rel_valid   = n_rel;
    assign rel_id      = id_s2;
    // can accept new request?
    assign req_ready = ~stall_out && grp_last;
`endif

`ifdef VX_DBG_TEX_PAIR_STATS
    // coverage (simulation): a pair's first pass of level 1 (its level-1 pass
    // came first) and a first pass arriving while another pair is open (pairs
    // interleave); printed on the 1st..16th and then every 256th event
    reg [31:0] st_l1first, st_ilv;
    wire st_first = valid_s2 && tri_s2 && first_s2 && last_s2 && ~stall_out;
    wire [PAIRS-1:0] st_others = arrived & ~(PAIRS'(1) << id_s2);
    always @(posedge clk) begin
        if (reset) begin
            st_l1first <= '0;
            st_ilv     <= '0;
        end else if (st_first) begin
            if (level_s2) begin
                st_l1first <= st_l1first + 1;
                if (st_l1first < 16 || st_l1first[7:0] == 0) begin
                    $display("%t: %s TEXPAIR l1first=%0d", $time, INSTANCE_ID, st_l1first + 1);
                end
            end
            if (| st_others) begin
                st_ilv <= st_ilv + 1;
                if (st_ilv < 16 || st_ilv[7:0] == 0) begin
                    $display("%t: %s TEXPAIR interleave=%0d", $time, INSTANCE_ID, st_ilv + 1);
                end
            end
        end
    end
`endif

    always @(posedge clk) begin
        if (reset) begin
            arrived <= '0;
        end else begin
            if (n_arr_we) begin
                arrived[n_arr_id] <= n_arr_val;
            end
            if (w_arr_we) begin
                arrived[w_arr_id] <= w_arr_val;
            end
            if (w_clr_we) begin
                arrived[w_clr_id] <= 1'b0;
            end
        end
    end

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (req_valid && req_ready) begin
            `TRACE(2, ("%d: %s-sampler-req: format=%0d, tri=%b, level=%0d, pair=%0d, data=", $time, INSTANCE_ID, req_format, req_tri, req_level, req_pair_id))
            `TRACE_ARRAY2D(2, "0x%0h", req_data, 4, NUM_LANES)
            `TRACE(2, (", lodfrac="))
            `TRACE_ARRAY1D(2, "0x%0h", req_lodfrac, NUM_LANES)
            `TRACE(2, (" (#%0d)\n", req_tag[REQ_TAGW-1 -: UUID_WIDTH]))
        end
        if (rsp_valid && rsp_ready) begin
            `TRACE(2, ("%d: %s-sampler-rsp: data=", $time, INSTANCE_ID))
            `TRACE_ARRAY1D(2, "0x%0h", rsp_data, NUM_LANES)
            `TRACE(2, (" (#%0d)\n", rsp_tag[REQ_TAGW-1 -: UUID_WIDTH]))
        end
    end
`endif

endmodule
