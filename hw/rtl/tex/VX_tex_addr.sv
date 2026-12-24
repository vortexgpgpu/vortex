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

// Texel addressing in texel space, for any texture size. Each axis's
// coordinate is folded by its wrap in normalized space -- repeat and mirror
// into [0,1), clamp, border and mirror-clamp into [-1,2) -- then scaled by the
// level's dimension, with bilinear moving it half a texel down. The two taps
// are floor(x) and floor(x)+1, each wrapped back into [0,dim) as an integer,
// and the fraction of x is the weight of the second.
module VX_tex_addr import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter REQ_TAGW    = 1,
    parameter NUM_LANES   = 1,
    parameter W_ADDR_BITS = `TEX_ADDR_BITS + 6
) (
    input wire clk,
    input wire reset,

    // inputs

    input wire                          req_valid,
    input wire [NUM_LANES-1:0]          req_mask,
    input wire [1:0][NUM_LANES-1:0][`VX_TEX_FXD_BITS-1:0] req_coords,
    input wire [TEX_FORMAT_BITS-1:0]   req_format,
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    input tex_layout_t                  req_layout,
    // Under the canonical layout, each lane's array layer (0 otherwise).
    input wire [NUM_LANES-1:0][`VX_TEX_ARG_LAYER_BITS-1:0] req_layer,
`endif
    input wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] req_filter,
    input wire [1:0][TEX_WRAP_BITS-1:0] req_wraps,
    input wire [NUM_LANES-1:0][W_ADDR_BITS-1:0] req_baseaddr,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][TEX_LOD_BITS-1:0] req_miplevel,
    input wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][`TEX_MIPOFF_BITS-1:0] req_mipoff,
    input wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] req_lodfrac,
    input wire [1:0][TEX_DIM_W-1:0]     req_dims,
    input wire [REQ_TAGW-1:0]           req_tag,
    output wire                         req_ready,

    // outputs

    output wire                         rsp_valid,
    output wire [NUM_LANES-1:0]         rsp_mask,
    output wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] rsp_filter,
    output wire [`TEX_LGSTRIDE_BITS-1:0] rsp_lgstride,
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] rsp_baseaddr,
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][31:0] rsp_addr,
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][`TEX_BLEND_FRAC-1:0] rsp_blends,
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0] rsp_border,
    // Per lane and axis (bit 0 = u, bit 1 = v): a mirrored-repeat fold reflected
    // the coordinate, so tap i ^ flip is the one at footprint position i.
    output wire [NUM_LANES-1:0][1:0]    rsp_flip,
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // A block format's tap: its texel within the 4x4 block at rsp_addr, (y & 3) * 4 + (x & 3).
    output wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] rsp_sub,
`endif
    output wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] rsp_lodfrac,
    output wire [REQ_TAGW-1:0]          rsp_tag,
    input wire                          rsp_ready
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // A folded coordinate is signed and spans [-1,2).
    localparam FOLD_W  = `TEX_FXD_FRAC + 2;
    localparam PROD_W  = FOLD_W + TEX_DIM_W + 1;
    // Texel-space position with TEX_BLEND_FRAC fraction bits.
    localparam X_W     = PROD_W - (`TEX_FXD_FRAC - `TEX_BLEND_FRAC);
    localparam IDX_W   = X_W - `TEX_BLEND_FRAC;
    localparam TEXEL_W = `VX_TEX_DIM_BITS;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // A canonical pitch is a row of units rounded up to 2^ROW_ALIGN bytes.
    localparam PITCH_W = TEX_DIM_W + `TEX_LGSTRIDE_MAX + 1;
    localparam WP_W    = PITCH_W;           // stage 1 carries the pitch
    // The pitch is ceil(w / 2^Q) << R (pitch_shifts): Q is at most 2 plus the
    // row alignment, R at most the row alignment or 2 plus the stride.
    localparam RA_W    = `VX_TEX_LAYOUT_ROW_ALIGN_BITS;
    localparam PQ_W    = RA_W + 1;
    localparam PM_W    = 2 + (1 << RA_W);  // 2^Q - 1
    localparam PR_W    = RA_W;
    localparam PSH_W   = PQ_W + PR_W + PM_W;
    localparam LAYER_W = `VX_TEX_ARG_LAYER_BITS;
    localparam LAY_W   = TEX_LAYOUT_BITS + 1 + NUM_LANES * LAYER_W;
    localparam SUB_W   = TEX_NUM_LEVELS * 4 * 4;
    // layer * rows of a level (rows below 2^TEX_DIM_W)
    localparam LR_W    = LAYER_W + TEX_DIM_W;
    localparam SUB1_W  = SUB_W + TEX_NUM_LEVELS * LR_W;
    `STATIC_ASSERT (`TEX_LGSTRIDE_MAX + 2 < (1 << RA_W), ("invalid parameter"))
`else
    localparam PSH_W   = 0;
    localparam PITCH_W = TEX_DIM_W + `TEX_LGSTRIDE_MAX;
    localparam WP_W    = TEX_DIM_W;         // stage 1 carries the level width
    localparam LAY_W   = 0;
    localparam SUB_W   = 0;
    localparam SUB1_W  = 0;
`endif

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // Lanes per canonical layer-offset product: a quad (LOFF_GROUP), at most
    // the request's lanes; a group's lanes that differ in layer (or, off layer
    // 0, in level) take one extra stage-1 cycle per further (layer, level) pair.
    localparam LOFF_GROUP = 4;
    localparam LOFF_G = (LOFF_GROUP > NUM_LANES) ? NUM_LANES : LOFF_GROUP;
    localparam LOFF_NG = NUM_LANES / LOFF_G;
    `STATIC_ASSERT ((NUM_LANES % LOFF_G) == 0, ("invalid parameter"))
`endif
    wire hold_s1;   // stage 1 iterates a group's further layer offsets
    wire last_s1;   // stage 2 holds a request's last pass
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] base_out, base_q;
    wire [NUM_LANES-1:0][TEX_LOD_BITS-1:0] lvl_in;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lvl_in
        assign lvl_in[i] = req_miplevel[i][0];
    end

    localparam signed [FOLD_W-1:0] FOLD_MIN = -FOLD_W'(`TEX_FXD_ONE);
    localparam signed [FOLD_W-1:0] FOLD_MAX = FOLD_W'(2 * `TEX_FXD_ONE - 1);

    wire stall_out;
    // its copies, one per register group: the stall enables every register
    // of the unit, so one net would span all of them
    `PRESERVE_NET wire stall_f  = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_0  = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_1  = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_1b = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_1c = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_g  = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_gr = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_b  = rsp_valid && ~rsp_ready;
    `PRESERVE_NET wire stall_2  = rsp_valid && ~rsp_ready;
    `UNUSED_VAR ({stall_g, stall_gr, stall_b}) // used by the grouped base path only

    // stage 0: fold the coordinates, scale the dimensions to each level

    wire [`TEX_LGSTRIDE_BITS-1:0] log_stride;

    VX_tex_stride tex_stride (
        .format     (req_format),
        .log_stride (log_stride)
    );

    wire [NUM_LANES-1:0][1:0][FOLD_W-1:0] folded;
    wire [NUM_LANES-1:0][1:0] flip;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][TEX_DIM_W-1:0] level_dim;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] mip_addr;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_fold
        for (genvar j = 0; j < 2; ++j) begin : g_j
            wire [`VX_TEX_FXD_BITS-1:0] c = req_coords[j][i];
            wire [`TEX_FXD_FRAC-1:0] frac = c[`TEX_FXD_FRAC-1:0];
            reg [FOLD_W-1:0] f;
            always @(*) begin
                case (req_wraps[j])
                    `VX_TEX_WRAP_REPEAT: f = FOLD_W'(frac);
                    `VX_TEX_WRAP_MIRROR: f = FOLD_W'(frac ^ {`TEX_FXD_FRAC{c[`TEX_FXD_FRAC]}});
                    default: begin
                        if ($signed(c) < $signed(`VX_TEX_FXD_BITS'(FOLD_MIN))) begin
                            f = FOLD_MIN;
                        end else if ($signed(c) > $signed(`VX_TEX_FXD_BITS'(FOLD_MAX))) begin
                            f = FOLD_MAX;
                        end else begin
                            f = c[FOLD_W-1:0];
                        end
                    end
                endcase
            end
            assign folded[i][j] = f;
            assign flip[i][j] = (req_wraps[j] == `VX_TEX_WRAP_MIRROR) && c[`TEX_FXD_FRAC];
        end
    end

    // A level past the end of the chain is one texel wide, which is what the
    // offset table, saturating on its last entry, addresses.
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_level_dim
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            for (genvar j = 0; j < 2; ++j) begin : g_j
                wire [TEX_DIM_W-1:0] d = req_dims[j] >> req_miplevel[i][k];
                assign level_dim[i][k][j] = (d != 0) ? d : TEX_DIM_W'(1);
            end
            assign mip_addr[i][k] = req_baseaddr[i] + W_ADDR_BITS'(req_mipoff[i][k]);
        end
    end

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire blk = tex_fmt_block(req_format);

    // The row pitch in bytes is the packed chain's w << stride, or under the
    // canonical layout the row of units (texels, rounded to 4 under ALIGN_X,
    // or 4x4 blocks) rounded up to 2^ROW_ALIGN. Both are ceil(w / 2^Q) << R:
    // the unit row is ceil(w / 2^q0) << t (t = its shift plus the stride), and
    // rounding it up to 2^A is that row itself when A <= t, else
    // ceil(w / 2^(q0 + A - t)) << A. Q, R and 2^Q - 1 are the request's, taken
    // here; stage 0 takes the quotient and stage 1 the shift, so the pitch
    // costs neither stage an add behind a shift.
    wire [PQ_W-1:0] pitch_q;
    wire [PR_W-1:0] pitch_r;
    wire [PM_W-1:0] pitch_m;
    wire [1:0]      pitch_q0 = (blk || req_layout.align_x) ? 2'd2 : 2'd0;
    wire [PR_W-1:0] pitch_t  = PR_W'(log_stride) + ((req_layout.align_x && ~blk) ? PR_W'(2) : PR_W'(0));
    wire [PR_W-1:0] pitch_ra = req_layout.row_align;
    wire            pitch_pad = (pitch_ra > pitch_t);
    assign pitch_q = ~req_layout.canonical ? PQ_W'(0)
                   : pitch_pad ? (PQ_W'(pitch_q0) + PQ_W'(pitch_ra - pitch_t)) : PQ_W'(pitch_q0);
    assign pitch_r = ~req_layout.canonical ? PR_W'(log_stride) : (pitch_pad ? pitch_ra : pitch_t);
    for (genvar b = 0; b < PM_W; ++b) begin : g_pitch_m
        assign pitch_m[b] = (PQ_W'(b) < pitch_q);
    end
`endif

    // Stage F register: the folded coordinates, the levels' dimensions and
    // mip addresses, ahead of the product (ASAP7: fold + level shift + product
    // was 44 levels to pipe_reg0). It holds with pipe_reg0 while stage 1
    // iterates a group's layer offsets.
    wire                 valid_f;
    wire [NUM_LANES-1:0] mask_f;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] filter_f;
    wire [1:0][TEX_WRAP_BITS-1:0] wraps_f;
    wire [`TEX_LGSTRIDE_BITS-1:0] log_stride_f;
    wire [NUM_LANES-1:0][1:0][FOLD_W-1:0] folded_f;
    wire [NUM_LANES-1:0][1:0] flip_f;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][TEX_DIM_W-1:0] level_dim_f;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] mip_addr_f;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] lodfrac_f;
    wire [NUM_LANES-1:0][TEX_LOD_BITS-1:0] lvl_f;
    wire [REQ_TAGW-1:0] req_tag_f;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    tex_layout_t layout_f;
    wire         blk_f;
    wire [NUM_LANES-1:0][LAYER_W-1:0] layer_f;
    wire [PQ_W-1:0] pitch_q_f;
    wire [PR_W-1:0] pitch_r_f;
    wire [PM_W-1:0] pitch_m_f;
`endif
    VX_pipe_register #(
        .DATAW  (LAY_W + PSH_W + 1 + NUM_LANES + 2 * TEX_WRAP_BITS + `TEX_LGSTRIDE_BITS + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + `VX_TEX_LOD_FRAC_BITS + TEX_LOD_BITS + 2 + 2 * FOLD_W + TEX_NUM_LEVELS * (2 * TEX_DIM_W + W_ADDR_BITS))),
        .RESETW (1)
    ) pipe_regf (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_f && ~hold_s1),
        .data_in  ({req_valid,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    req_layout, blk, req_layer, pitch_q, pitch_r, pitch_m,
                `endif
                    req_mask, req_filter, req_wraps, log_stride,   req_tag,   folded,   flip,   level_dim,   mip_addr,   req_lodfrac, lvl_in}),
        .data_out ({valid_f,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    layout_f,   blk_f, layer_f,   pitch_q_f, pitch_r_f, pitch_m_f,
                `endif
                    mask_f,   filter_f,   wraps_f,   log_stride_f, req_tag_f, folded_f, flip_f, level_dim_f, mip_addr_f, lodfrac_f,   lvl_f})
    );

    // The texel-space positions: the folded coordinate times the level's
    // dimension, alone in stage 0 so the product's output is registered
    // (MREG/PREG on an FPGA). Bilinear's half texel is taken in stage 1: a
    // full-width subtract behind the product was 34 ASAP7 stages to pipe_reg0.
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][X_W-1:0] xpos;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_xpos
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            for (genvar j = 0; j < 2; ++j) begin : g_j
                wire signed [PROD_W-1:0] prod = $signed(folded_f[i][j]) * $signed({1'b0, level_dim_f[i][k][j]});
                assign xpos[i][k][j] = X_W'(prod >>> (`TEX_FXD_FRAC - `TEX_BLEND_FRAC));
                `UNUSED_VAR (prod)
            end
        end
    end

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // The rows of the level a layer spans: texels, rounded to 4 under
    // ALIGN_Y, or 4x4 blocks.
    function automatic logic [TEX_DIM_W-1:0] level_rows(input logic [TEX_DIM_W-1:0] h, input logic b, input logic ay);
        logic [TEX_DIM_W:0] h4;
        h4 = (TEX_DIM_W+1)'(h) + (TEX_DIM_W+1)'(3);
        return TEX_DIM_W'(b ? (h4 >> 2) : ay ? (h4 & ~(TEX_DIM_W+1)'(3)) : (TEX_DIM_W+1)'(h));
    endfunction

    // Beside the product: the pitch's quotient ceil(w / 2^Q), at most w, and
    // the layer's rows.
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][TEX_DIM_W-1:0] pitch_u, rows_f;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_pitch_u
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            wire [PM_W:0] wm = (PM_W+1)'(level_dim_f[i][k][0]) + (PM_W+1)'(pitch_m_f);
            wire [PM_W:0] u  = wm >> pitch_q_f;
            assign pitch_u[i][k] = TEX_DIM_W'(u);
            assign rows_f[i][k]  = level_rows(level_dim_f[i][k][1], blk_f, layout_f.align_y);
            `UNUSED_VAR (u)
        end
    end
`endif

    wire                 valid_s0;
    wire [NUM_LANES-1:0] mask_s0;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] filter_s0;
    wire [1:0][TEX_WRAP_BITS-1:0] wraps_s0;
    wire [`TEX_LGSTRIDE_BITS-1:0] log_stride_s0;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][X_W-1:0] xpos_s0;
    wire [NUM_LANES-1:0][1:0] flip_s0, flip_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][TEX_DIM_W-1:0] level_dim_s0;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] mip_addr_s0;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] lodfrac_s0;
    wire [REQ_TAGW-1:0] req_tag_s0;

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    tex_layout_t layout_s0;
    wire         blk_s0;
    wire [NUM_LANES-1:0][LAYER_W-1:0] layer_s0;
    wire [PR_W-1:0] pitch_r_s0;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][TEX_DIM_W-1:0] pitch_u_s0, rows_s0;
    `UNUSED_VAR (layout_s0)
    localparam PU_W = PR_W + 2 * NUM_LANES * TEX_NUM_LEVELS * TEX_DIM_W;
`else
    localparam PU_W = 0;
`endif

    VX_pipe_register #(
        .DATAW  (LAY_W + PU_W + 1 + NUM_LANES + 2 * TEX_WRAP_BITS + `TEX_LGSTRIDE_BITS + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + `VX_TEX_LOD_FRAC_BITS + 2 + TEX_NUM_LEVELS * (2 * X_W + 2 * TEX_DIM_W + W_ADDR_BITS))),
        .RESETW (1)
    ) pipe_reg0 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_0 && ~hold_s1),
        .data_in  ({valid_f,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    layout_f,   blk_f, layer_f,  pitch_r_f,  pitch_u,    rows_f,
                `endif
                    mask_f,   filter_f,   wraps_f,   log_stride_f,  req_tag_f,  xpos,    flip_f,  level_dim_f,  mip_addr_f,  lodfrac_f}),
        .data_out ({valid_s0,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    layout_s0, blk_s0, layer_s0, pitch_r_s0, pitch_u_s0, rows_s0,
                `endif
                    mask_s0,  filter_s0,  wraps_s0,  log_stride_s0, req_tag_s0, xpos_s0, flip_s0, level_dim_s0, mip_addr_s0, lodfrac_s0})
    );

    // stage 1: pick the two taps of each axis and wrap them

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][1:0][TEXEL_W-1:0] texel;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][1:0] texel_border;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0] border_mask;
    // The unit a tap's address counts: its texel, or for a block format its
    // 4x4 block (the row-1 rule below then runs on block rows).
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][1:0][TEXEL_W-1:0] texel_q;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] sub;

    // A block format quarters every lane's taps: each lane reads its own copy
    // of stage 0's blk, so no single flop fans out across the unit.
    `PRESERVE_NET logic [NUM_LANES-1:0] blk_l;
    always_ff @(posedge clk) begin
        if (~stall_0 && ~hold_s1) begin
            blk_l <= {NUM_LANES{blk_f}};
        end
    end
    `RUNTIME_ASSERT(~valid_s0 || (blk_l == {NUM_LANES{blk_s0}}),
        ("%t: *** %s: a lane's blk copy differs from stage 0's", $time, INSTANCE_ID))
    `UNUSED_VAR (blk_s0)
`endif

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_taps
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            for (genvar j = 0; j < 2; ++j) begin : g_j
                // Bilinear's half texel down, x - ONE/2: the blend's top bit
                // flips, and the index borrows when that bit was clear; the
                // borrow selects between the tap increments, so no subtract.
                wire [X_W-1:0] xp = xpos_s0[i][k][j];
                wire half = filter_s0[i][0];
                wire borrow = half && ~xp[`TEX_BLEND_FRAC-1];
                wire signed [IDX_W-1:0] p0 = $signed(xp[X_W-1:`TEX_BLEND_FRAC]);
                wire signed [IDX_W-1:0] pm = p0 - IDX_W'(1);
                wire signed [IDX_W-1:0] pp = p0 + IDX_W'(1);
                wire [`TEX_BLEND_FRAC-1:0] x = {xp[`TEX_BLEND_FRAC-1] ^ half, xp[`TEX_BLEND_FRAC-2:0]};
                wire signed [IDX_W-1:0] dim = $signed(IDX_W'(level_dim_s0[i][k][j]));

                for (genvar t = 0; t < 2; ++t) begin : g_t
                    wire signed [IDX_W-1:0] it = (t == 0) ? (borrow ? pm : p0) : (borrow ? p0 : pp);
                    wire below = (it < 0);
                    wire above = (it >= dim);
                    // Mirrored about 0 a tap below -dim lands past the edge.
                    wire far_below = (it < -dim);
                    reg [IDX_W-1:0] wrapped;
                    always @(*) begin
                        if (~below && ~above) begin
                            wrapped = it;
                        end else if (wraps_s0[j] == `VX_TEX_WRAP_REPEAT) begin
                            wrapped = below ? (it + dim) : (it - dim);
                        end else if (wraps_s0[j] == `VX_TEX_WRAP_MIRROR_CLAMP && below) begin
                            wrapped = far_below ? (dim - IDX_W'(1)) : ~it;
                        end else begin
                            wrapped = below ? IDX_W'(0) : (dim - IDX_W'(1));
                        end
                    end
                    assign texel[i][k][j][t] = TEXEL_W'(wrapped);
                    assign texel_border[i][k][j][t] = (wraps_s0[j] == `VX_TEX_WRAP_BORDER) && (below || above);
                    `UNUSED_VAR (wrapped)
                end

                assign blends[i][k][j] = half ? x : `TEX_BLEND_FRAC'(0);
            end

            // Tap order is the one the addresses below are built in:
            // 0=(u0,v0) 1=(u1,v0) 2=(u0,v1) 3=(u1,v1). Under POINT only tap 0
            // is consumed.
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            for (genvar j = 0; j < 2; ++j) begin : g_q
                for (genvar t = 0; t < 2; ++t) begin : g_t
                    assign texel_q[i][k][j][t] = blk_l[i] ? (texel[i][k][j][t] >> 2) : texel[i][k][j][t];
                end
            end
            for (genvar t = 0; t < 4; ++t) begin : g_sub
                assign sub[i][k][t] = {texel[i][k][1][t / 2][1:0], texel[i][k][0][t % 2][1:0]};
            end
        `else
            assign texel_q[i][k] = texel[i][k];
        `endif

            assign border_mask[i][k][0] = texel_border[i][k][0][0] || texel_border[i][k][1][0];
            assign border_mask[i][k][1] = texel_border[i][k][0][1] || texel_border[i][k][1][0];
            assign border_mask[i][k][2] = texel_border[i][k][0][0] || texel_border[i][k][1][1];
            assign border_mask[i][k][3] = texel_border[i][k][0][1] || texel_border[i][k][1][1];

        end
    end

    wire                 valid_s1;
    wire [NUM_LANES-1:0] mask_s1;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] filter_s1;
    wire [`TEX_LGSTRIDE_BITS-1:0] log_stride_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][1:0][TEXEL_W-1:0] texel_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][WP_W-1:0] width_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0] border_mask_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] mip_addr_s1;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] lodfrac_s1;
    wire [REQ_TAGW-1:0] req_tag_s1;

    // The level's width, or under the extension its row pitch in bytes.
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][WP_W-1:0] width_s0;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_width
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            assign width_s0[i][k] = PITCH_W'(pitch_u_s0[i][k]) << pitch_r_s0;
        `else
            assign width_s0[i][k] = level_dim_s0[i][k][0];
        `endif
        end
    end

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] sub_s1;
    // The layer's first row under the canonical layout: layer * rows; stage 2
    // scales it by the pitch into the level's base.
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][LR_W-1:0] lrow, lrow_s1;
    if (LOFF_G == 1) begin : g_lrow_lane
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lrow
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                wire [TEX_DIM_W-1:0] rows = rows_s0[i][k];
                assign lrow[i][k] = LR_W'(layer_s0[i] * rows);
            end
        end
    end else begin : g_lrow_none
        assign lrow = '0;   // the groups' products below
    end
`endif

    VX_pipe_register #(
        .DATAW  (NUM_LANES * SUB1_W + 1 + NUM_LANES + `TEX_LGSTRIDE_BITS + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + `VX_TEX_LOD_FRAC_BITS + 2 + TEX_NUM_LEVELS * (4 * TEXEL_W + WP_W + 2 * `TEX_BLEND_FRAC + 4 + W_ADDR_BITS))),
        .RESETW (1)
    ) pipe_reg1 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_1),
        .data_in  ({valid_s0,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    sub, lrow,
                `endif
                    mask_s0, filter_s0, log_stride_s0, req_tag_s0, texel_q,  width_s0, blends,    border_mask,    flip_s0, mip_addr_s0, lodfrac_s0}),
        .data_out ({valid_s1,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    sub_s1, lrow_s1,
                `endif
                    mask_s1, filter_s1, log_stride_s1, req_tag_s1, texel_s1, width_s1, blends_s1, border_mask_s1, flip_s1, mip_addr_s1, lodfrac_s1})
    );

    // stage 2: byte offsets of the four taps, over three registers (ASAP7:
    // the row product and the tap sums were 41 levels in one): 2a the first
    // row's product, 2b the second row, 2c the four sums. The group bases'
    // two products take the same three cycles beside them (g_base_group).

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][31:0] row0_a, col0_a, col1_a, pitch_a;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][2:0] r1_a;

    // The stride shifts every lane's taps: each lane reads its own copy of
    // stage 1's log_stride, so no single flop fans out across the unit.
    `PRESERVE_NET logic [NUM_LANES-1:0][`TEX_LGSTRIDE_BITS-1:0] log_stride_l;
    always_ff @(posedge clk) begin
        if (~stall_1) begin
            log_stride_l <= {NUM_LANES{log_stride_s0}};
        end
    end
    `RUNTIME_ASSERT(~valid_s1 || (log_stride_l == {NUM_LANES{log_stride_s1}}),
        ("%t: *** %s: a lane's log_stride copy differs from stage 1's", $time, INSTANCE_ID))

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_addr_a
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            wire [PITCH_W-1:0] pitch = width_s1[i][k];
        `else
            wire [PITCH_W-1:0] pitch = PITCH_W'(width_s1[i][k]) << log_stride_l[i];
        `endif
            // The second row is the first one plus a pitch, the first one again
            // (an edge clamped both taps onto it), row 0 (repeat wrapped it), or
            // the first one less a pitch (mirror-clamp below 0 runs the rows
            // downward), so it needs no multiplier of its own. The rule reads
            // the registered taps: its compares stay off stage 1's wrap path.
            assign r1_a[i][k][0] = (texel_s1[i][k][1][1] == TEXEL_W'(0));
            assign r1_a[i][k][1] = (texel_s1[i][k][1][1] == texel_s1[i][k][1][0]);
            assign r1_a[i][k][2] = (texel_s1[i][k][1][1] + TEXEL_W'(1) == texel_s1[i][k][1][0]);
            assign row0_a[i][k]  = 32'(texel_s1[i][k][1][0]) * 32'(pitch);
            assign pitch_a[i][k] = 32'(pitch);
            assign col0_a[i][k]  = 32'(texel_s1[i][k][0][0]) << log_stride_l[i];
            assign col1_a[i][k]  = 32'(texel_s1[i][k][0][1]) << log_stride_l[i];
        end
    end

    // what stage 2 passes on beside the offsets
    localparam S2_W = NUM_LANES * SUB_W + NUM_LANES + `TEX_LGSTRIDE_BITS + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + `VX_TEX_LOD_FRAC_BITS + 2 + TEX_NUM_LEVELS * (4 + W_ADDR_BITS + 2 * `TEX_BLEND_FRAC));
    wire [S2_W-1:0] s2_a, s2_b, s2_c;
    wire valid_b, last_b, valid_c, last_c;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] base_s1;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] base_c;
    assign s2_a = {
            `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                sub_s1,
            `endif
                mask_s1, filter_s1, log_stride_s1, base_s1, blends_s1, border_mask_s1, flip_s1, lodfrac_s1, req_tag_s1};

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][31:0] row0_b, col0_b, col1_b, pitch_b;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][2:0] r1_b;
    VX_pipe_register #(
        .DATAW  (2 + S2_W + NUM_LANES * TEX_NUM_LEVELS * (4 * 32 + 3)),
        .RESETW (1)
    ) pipe_reg1b (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_1b),
        .data_in  ({valid_s1, last_s1, s2_a, row0_a, col0_a, col1_a, pitch_a, r1_a}),
        .data_out ({valid_b,  last_b,  s2_b, row0_b, col0_b, col1_b, pitch_b, r1_b})
    );

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][31:0] row1_b;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_addr_b
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            assign row1_b[i][k] = r1_b[i][k][0] ? 32'(0)
                                : r1_b[i][k][1] ? row0_b[i][k]
                                : r1_b[i][k][2] ? (row0_b[i][k] - pitch_b[i][k])
                                : (row0_b[i][k] + pitch_b[i][k]);
        end
    end

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][31:0] row0_c, row1_c, col0_c, col1_c;
    VX_pipe_register #(
        .DATAW  (2 + S2_W + NUM_LANES * TEX_NUM_LEVELS * (4 * 32)),
        .RESETW (1)
    ) pipe_reg1c (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_1c),
        .data_in  ({valid_b, last_b, s2_b, row0_b, row1_b, col0_b, col1_b}),
        .data_out ({valid_c, last_c, s2_c, row0_c, row1_c, col0_c, col1_c})
    );

    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][31:0] addr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_addr
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            assign addr[i][k][0] = row0_c[i][k] + col0_c[i][k];
            assign addr[i][k][1] = row0_c[i][k] + col1_c[i][k];
            assign addr[i][k][2] = row1_c[i][k] + col0_c[i][k];
            assign addr[i][k][3] = row1_c[i][k] + col1_c[i][k];
        end
    end

    wire [NUM_LANES-1:0] mask_c;
    wire [NUM_LANES-1:0][TEX_FILTER_BITS-1:0] filter_c;
    wire [`TEX_LGSTRIDE_BITS-1:0] log_stride_c;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][1:0][`TEX_BLEND_FRAC-1:0] blends_c;
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0] border_mask_c;
    wire [NUM_LANES-1:0][1:0] flip_c;
    wire [NUM_LANES-1:0][`VX_TEX_LOD_FRAC_BITS-1:0] lodfrac_c;
    wire [REQ_TAGW-1:0] req_tag_c;
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][3:0][3:0] sub_c;
`endif
    assign {
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            sub_c,
        `endif
            mask_c, filter_c, log_stride_c, base_c, blends_c, border_mask_c, flip_c, lodfrac_c, req_tag_c} = s2_c;

    // The level's base: under the canonical layout plus the lane's layer offset.
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    if (LOFF_G == 1) begin : g_base_lane
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_base
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                wire [31:0] loff = 32'(lrow_s1[i][k]) * 32'(width_s1[i][k]);
                assign base_s1[i][k] = mip_addr_s1[i][k] + W_ADDR_BITS'(loff);
                `UNUSED_VAR (loff)
            end
        end
        assign hold_s1  = 1'b0;
        assign last_s1  = 1'b1;
        assign base_out = base_q;
        `UNUSED_VAR (lvl_f)
    end else begin : g_base_group
        `UNUSED_VAR (lrow_s1)
        // Stage 1, per group: the leader (the lowest lane still pending) gives
        // the group's layer * rows and its level's pitch; the pending lanes of
        // the leader's layer -- and level, unless the layer is 0, whose offset
        // is 0 at every level -- take the product in stage 2. A group with
        // lanes left holds stage 1 for another pass; stage 2 writes the passed
        // lanes' bases into the output register and the request leaves with
        // its last pass.
        wire [NUM_LANES-1:0][TEX_LOD_BITS-1:0] lvl_s0;
        VX_pipe_register #(
            .DATAW  (NUM_LANES * TEX_LOD_BITS),
            .RESETW (0)
        ) lvl_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_g && ~hold_s1),
            .data_in  (lvl_f),
            .data_out (lvl_s0)
        );
        // Each group's lane pairs that share a pass (the same layer, and the
        // same level unless the layer is 0), formed on the stage-F fields: a
        // group needs another pass exactly when two of its pending lanes do
        // not, which takes neither the leader encode nor the compares.
        wire [LOFF_NG-1:0][LOFF_G-1:0][LOFF_G-1:0] peer_f, peer_s0;
        for (genvar g = 0; g < LOFF_NG; ++g) begin : g_peer
            for (genvar j = 0; j < LOFF_G; ++j) begin : g_j
                for (genvar k = 0; k < LOFF_G; ++k) begin : g_k
                    localparam LJ = g * LOFF_G + j;
                    localparam LK = g * LOFF_G + k;
                    if (k > j) begin : g_pair
                    `ifdef VX_DBG_TEX_SHARE_BAD
                        assign peer_f[g][j][k] = (layer_f[LJ] == layer_f[LK])
                            && ((layer_f[LJ] == '0) || (lvl_f[LJ] == lvl_f[LK]) || (`VX_DBG_TEX_SHARE_BAD == 4));
                    `else
                        assign peer_f[g][j][k] = (layer_f[LJ] == layer_f[LK])
                            && ((layer_f[LJ] == '0) || (lvl_f[LJ] == lvl_f[LK]));
                    `endif
                    end else begin : g_none
                        assign peer_f[g][j][k] = 1'b1;
                    end
                end
            end
        end
        VX_pipe_register #(
            .DATAW  (LOFF_NG * LOFF_G * LOFF_G),
            .RESETW (0)
        ) peer_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_g && ~hold_s1),
            .data_in  (peer_f),
            .data_out (peer_s0)
        );
        reg              iter_r;
        reg [NUM_LANES-1:0] pend_r;
        wire spent;     // TEX_XCUTS: stage 0's request issued its last pass
        wire [NUM_LANES-1:0] pend = spent ? '0 : (iter_r ? pend_r : mask_s0);
        wire [NUM_LANES-1:0] pass;
        wire [LOFF_NG-1:0][LAYER_W-1:0] g_layer;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][TEX_DIM_W-1:0] g_rows;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][WP_W-1:0] g_pitch;
        wire [LOFF_NG-1:0] g_split;
        for (genvar g = 0; g < LOFF_NG; ++g) begin : g_grp
            wire [LOFF_G-1:0] gp = pend[g * LOFF_G +: LOFF_G];
            wire [LOFF_G-1:0][LOFF_G-1:0] split;
            for (genvar j = 0; j < LOFF_G; ++j) begin : g_split_j
                for (genvar k = 0; k < LOFF_G; ++k) begin : g_split_k
                    assign split[j][k] = gp[j] && gp[k] && ~peer_s0[g][j][k];
                end
            end
            assign g_split[g] = (| split);
            wire [`LOG2UP(LOFF_G)-1:0] li;
            VX_priority_encoder #(
                .N (LOFF_G)
            ) lead_enc (
                .data_in   (gp),
                .index_out (li),
                `UNUSED_PIN (onehot_out),
                `UNUSED_PIN (valid_out)
            );
            wire [`LOG2UP(NUM_LANES)-1:0] ld = `LOG2UP(NUM_LANES)'(g * LOFF_G) + `LOG2UP(NUM_LANES)'(li);
            wire [LAYER_W-1:0] l_layer = layer_s0[ld];
            wire [TEX_LOD_BITS-1:0] l_lvl = lvl_s0[ld];
            assign g_layer[g] = l_layer;
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                assign g_rows[g][k]  = rows_s0[ld][k];
                assign g_pitch[g][k] = width_s0[ld][k];
            end
            for (genvar j = 0; j < LOFF_G; ++j) begin : g_j
                localparam L = g * LOFF_G + j;
            `ifdef VX_DBG_TEX_SHARE_BAD
                // known-bad control VX_DBG_TEX_SHARE_BAD=4: a lane of the
                // leader's layer takes its offset whatever its level
                assign pass[L] = gp[j] && (layer_s0[L] == l_layer)
                              && ((l_layer == '0) || (lvl_s0[L] == l_lvl) || (`VX_DBG_TEX_SHARE_BAD == 4));
            `else
                assign pass[L] = gp[j] && (layer_s0[L] == l_layer)
                              && ((l_layer == '0) || (lvl_s0[L] == l_lvl));
            `endif
            end
        end
        // pass is an equivalence (the leader's class), so a lane is left
        // exactly when two pending lanes differ
        wire more = valid_s0 && (| g_split);
        `RUNTIME_ASSERT(more == (valid_s0 && ((pend & ~pass) != '0)), ("%t: *** %s pass split mismatch", $time, INSTANCE_ID))
        if (`TEX_XCUT_ADDR_MEM) begin : g_hold_reg
            // FPGA: the hold is a register, so the input's ready (which
            // enables every input register up to tex_core's request buffer,
            // ~4.8K flops on the U55C) does not sit behind the leader
            // encode and the layer/level compares. A request entering stage 0
            // holds by its first pass's `more`, computed on its stage-F
            // fields by the same leader logic; while it iterates the hold
            // follows `more`. After its last pass stage 0 spends one cycle
            // (no lanes, no last flag) before it loads: one cycle per
            // request whose group needs more than one pass.
            wire [NUM_LANES-1:0] pass_f;
            for (genvar g = 0; g < LOFF_NG; ++g) begin : g_grp_f
                wire [LOFF_G-1:0] gp = mask_f[g * LOFF_G +: LOFF_G];
                wire [`LOG2UP(LOFF_G)-1:0] li;
                VX_priority_encoder #(
                    .N (LOFF_G)
                ) lead_enc (
                    .data_in   (gp),
                    .index_out (li),
                    `UNUSED_PIN (onehot_out),
                    `UNUSED_PIN (valid_out)
                );
                wire [`LOG2UP(NUM_LANES)-1:0] ld = `LOG2UP(NUM_LANES)'(g * LOFF_G) + `LOG2UP(NUM_LANES)'(li);
                wire [LAYER_W-1:0] l_layer = layer_f[ld];
                wire [TEX_LOD_BITS-1:0] l_lvl = lvl_f[ld];
                for (genvar j = 0; j < LOFF_G; ++j) begin : g_j
                    localparam L = g * LOFF_G + j;
                `ifdef VX_DBG_TEX_SHARE_BAD
                    assign pass_f[L] = gp[j] && (layer_f[L] == l_layer)
                                    && ((l_layer == '0) || (lvl_f[L] == l_lvl) || (`VX_DBG_TEX_SHARE_BAD == 4));
                `else
                    assign pass_f[L] = gp[j] && (layer_f[L] == l_layer)
                                    && ((l_layer == '0) || (lvl_f[L] == l_lvl));
                `endif
                end
            end
            wire more_f = valid_f && ((mask_f & ~pass_f) != '0);
            reg hold_r, spent_r;
            always @(posedge clk) begin
                if (reset) begin
                    hold_r  <= 1'b0;
                    spent_r <= 1'b0;
                end else if (~stall_g) begin
                    if (hold_r) begin
                        hold_r  <= more;
                        spent_r <= ~more;
                    end else begin
                        hold_r  <= more_f;     // stage 0 loads stage F
                        spent_r <= 1'b0;
                    end
                end
            end
            assign hold_s1 = hold_r;
            assign spent   = spent_r;
        end else begin : g_hold_comb
            assign hold_s1 = more;
            assign spent   = 1'b0;
        end
        always @(posedge clk) begin
            if (reset) begin
                iter_r <= 1'b0;
            end else if (~stall_g) begin
                iter_r <= more;
            end
            if (~stall_g) begin
                pend_r <= pend & ~pass;
            end
        end

        // stage 1 -> 2: the pass's products' operands, its lanes, its last flag
        wire [LOFF_NG-1:0][LAYER_W-1:0] g_layer_s1;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][TEX_DIM_W-1:0] g_rows_s1;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][WP_W-1:0] g_pitch_s1;
        wire [NUM_LANES-1:0] pass_s1;
        VX_pipe_register #(
            .DATAW  (1 + NUM_LANES + LOFF_NG * (LAYER_W + TEX_NUM_LEVELS * (TEX_DIM_W + WP_W))),
            .RESETW (1)
        ) grp_reg (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_gr),
            .data_in  ({valid_s0 && ~more && ~spent, pass, g_layer, g_rows,  g_pitch}),
            .data_out ({last_s1,           pass_s1, g_layer_s1, g_rows_s1, g_pitch_s1})
        );
        // stage 2, beside the address path's three registers: 2a layer * rows,
        // 2b times the pitch, 2c plus the level's address into the output
        // register, which keeps each lane's base from the pass that resolved it
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][LR_W-1:0] g_lrow_b;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][WP_W-1:0] g_pitch_b;
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][LR_W-1:0] g_lrow_a;
        for (genvar g = 0; g < LOFF_NG; ++g) begin : g_lrow_ag
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                assign g_lrow_a[g][k] = LR_W'(g_layer_s1[g] * g_rows_s1[g][k]);
            end
        end
        wire [NUM_LANES-1:0] pass_b, pass_c;
        VX_pipe_register #(
            .DATAW  (NUM_LANES + LOFF_NG * TEX_NUM_LEVELS * (LR_W + WP_W)),
            .RESETW (0)
        ) grp_regb (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_gr),
            .data_in  ({pass_s1, g_lrow_a, g_pitch_s1}),
            .data_out ({pass_b,  g_lrow_b, g_pitch_b})
        );
        wire [LOFF_NG-1:0][TEX_NUM_LEVELS-1:0][31:0] g_loff_b, g_loff_c;
        for (genvar g = 0; g < LOFF_NG; ++g) begin : g_loff_bg
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                assign g_loff_b[g][k] = 32'(g_lrow_b[g][k]) * 32'(g_pitch_b[g][k]);
            end
        end
        VX_pipe_register #(
            .DATAW  (NUM_LANES + LOFF_NG * TEX_NUM_LEVELS * 32),
            .RESETW (0)
        ) grp_regc (
            .clk      (clk),
            .reset    (reset),
            .enable   (~stall_gr),
            .data_in  ({pass_b, g_loff_b}),
            .data_out ({pass_c, g_loff_c})
        );
        reg [NUM_LANES-1:0][TEX_NUM_LEVELS-1:0][W_ADDR_BITS-1:0] base_r;
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_base
            for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
                // the address path carries the level's address as its base
                wire [W_ADDR_BITS-1:0] b = base_c[i][k] + W_ADDR_BITS'(g_loff_c[i / LOFF_G][k]);
                always @(posedge clk) begin
                    if (~stall_b && valid_c && pass_c[i]) begin
                        base_r[i][k] <= b;
                    end
                end
            end
        end
        assign base_s1 = mip_addr_s1;
        assign base_out = base_r;
        `UNUSED_VAR (base_q)
    end
`else
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_base
        for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_k
            assign base_s1[i][k] = mip_addr_s1[i][k];
        end
    end
    assign hold_s1  = 1'b0;
    assign last_s1  = 1'b1;
    assign base_out = base_q;
    `UNUSED_VAR (lvl_f)
`endif

    assign stall_out = rsp_valid && ~rsp_ready;
    assign rsp_baseaddr = base_out;

    VX_pipe_register #(
        .DATAW  (NUM_LANES * SUB_W + 1 + NUM_LANES + `TEX_LGSTRIDE_BITS + REQ_TAGW + NUM_LANES * (TEX_FILTER_BITS + `VX_TEX_LOD_FRAC_BITS + 2 + TEX_NUM_LEVELS * (4 + W_ADDR_BITS + 4 * 32 + 2 * `TEX_BLEND_FRAC))),
        .RESETW (1)
    ) pipe_reg2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall_2),
        .data_in  ({valid_c && last_c,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    sub_c,
                `endif
                    mask_c,  filter_c,  log_stride_c,  base_c,  addr, blends_c,  border_mask_c,  flip_c,  lodfrac_c,  req_tag_c}),
        .data_out ({rsp_valid,
                `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                    rsp_sub,
                `endif
                    rsp_mask, rsp_filter, rsp_lgstride,  base_q,       rsp_addr, rsp_blends, rsp_border,     rsp_flip, rsp_lodfrac, rsp_tag})
    );

    assign req_ready = ~stall_out && ~hold_s1;

`ifdef DBG_TRACE_TEX
    // The trace macros reach two dimensions, so each level's taps are viewed
    // separately rather than as one three-dimensional dump.
    wire [NUM_LANES-1:0][3:0][31:0] trace_addr [TEX_NUM_LEVELS];
    for (genvar k = 0; k < TEX_NUM_LEVELS; ++k) begin : g_trace_addr
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_i
            assign trace_addr[k][i] = rsp_addr[i][k];
        end
    end

    always @(posedge clk) begin
        if (req_valid && ~stall_out) begin
            `TRACE(2, ("%d: *** %s-addr: mip_addr=", $time, INSTANCE_ID))
            `TRACE_ARRAY2D(2, "0x%0h", mip_addr, TEX_NUM_LEVELS, NUM_LANES)
            `TRACE(2, (", req_dims="))
            `TRACE_ARRAY1D(2, "%0d", req_dims, 2)
            `TRACE(2, (", lodfrac="))
            `TRACE_ARRAY1D(2, "0x%0h", req_lodfrac, NUM_LANES)
            `TRACE(2, ("\n"))
        end

        if (rsp_valid && rsp_ready) begin
            `TRACE(2, ("%d: %s-addr: valid=%b, req_filter=0x%0h, lgstride=%0d, addr=", $time, INSTANCE_ID, rsp_mask, rsp_filter, rsp_lgstride))
            `TRACE_ARRAY2D(2, "0x%0h", trace_addr[0], 4, NUM_LANES)
            `TRACE(2, (" (#%0d)\n", rsp_tag[REQ_TAGW-1 -: UUID_WIDTH]))
        end
    end
`endif

endmodule
