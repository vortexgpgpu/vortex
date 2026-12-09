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

`include "VX_om_define.vh"

module VX_om_blend import VX_om_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 4,
    parameter TAG_WIDTH = 1
) (
    input wire  clk,
    input wire  reset,

    // DCRs. The attachment index selects the state at each stage rather than
    // resolving it once: a fragment can be several stages deep while the one
    // behind it targets a different attachment.
    input om_rt_dcrs_t rt_dcrs [`VX_OM_MAX_RT],

    // Handshake
    input wire                  valid_in,
    input wire [OM_RT_IDX_BITS-1:0] rt_in,
    input wire [TAG_WIDTH-1:0]  tag_in,
    output wire                 ready_in,

    output wire                 valid_out,
    output wire [TAG_WIDTH-1:0] tag_out,
    input wire                  ready_out,

    // Input values
    input om_color_t [NUM_LANES-1:0] src_color,
    input om_color_t [NUM_LANES-1:0] dst_color,

    // Output values
    output om_color_t [NUM_LANES-1:0] color_out
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam LATENCY = 3;

    wire stall = ~ready_out && valid_out;

    assign ready_in = ~stall;

    wire [OM_RT_IDX_BITS-1:0] rt_s1, rt_s2;

    // VX_DBG_OM_BLEND_FAULT: known-bad control for CI negative cases (never
    // synthesized). Every blend equation, logic op included, computes ADD, so
    // only a test of the other equations can tell it from a working merger.
    function automatic om_rt_dcrs_t blend_dcrs(input om_rt_dcrs_t d);
        blend_dcrs = d;
    `ifdef VX_DBG_OM_BLEND_FAULT
        blend_dcrs.blend_mode_rgb = OM_BLEND_MODE_BITS'(`VX_OM_BLEND_MODE_ADD);
        blend_dcrs.blend_mode_a   = OM_BLEND_MODE_BITS'(`VX_OM_BLEND_MODE_ADD);
    `endif
    endfunction

    om_rt_dcrs_t dcrs_in, dcrs_s1, dcrs_s2;
    assign dcrs_in = rt_dcrs[rt_in];
    assign dcrs_s1 = blend_dcrs(rt_dcrs[rt_s1]);
    assign dcrs_s2 = blend_dcrs(rt_dcrs[rt_s2]);
    `UNUSED_VAR ({dcrs_in, dcrs_s1, dcrs_s2})

    om_color_t [NUM_LANES-1:0]  src_factor;
    om_color_t [NUM_LANES-1:0]  dst_factor;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_blend_func_src
        VX_om_blend_func blend_func_src (
            .func_rgb   (dcrs_in.blend_src_rgb),
            .func_a     (dcrs_in.blend_src_a),
            .src_color  (src_color[i]),
            .dst_color  (dst_color[i]),
            .cst_color  (dcrs_in.blend_const),
            .factor_out (src_factor[i])
        );
    end

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_blend_func_dst
        VX_om_blend_func blend_func_dst (
            .func_rgb   (dcrs_in.blend_dst_rgb),
            .func_a     (dcrs_in.blend_dst_a),
            .src_color  (src_color[i]),
            .dst_color  (dst_color[i]),
            .cst_color  (dcrs_in.blend_const),
            .factor_out (dst_factor[i])
        );
    end

    wire                 valid_s1, valid_s2;
    wire [TAG_WIDTH-1:0] tag_s1, tag_s2;

    om_color_t [NUM_LANES-1:0] src_color_s1;
    om_color_t [NUM_LANES-1:0] dst_color_s1;
    om_color_t [NUM_LANES-1:0] src_factor_s1;
    om_color_t [NUM_LANES-1:0] dst_factor_s1;

    VX_pipe_register #(
        .DATAW  (1 + TAG_WIDTH + OM_RT_IDX_BITS + 32 * 4 * NUM_LANES),
        .DEPTH  (2),
        .RESETW (1)
    ) pipe_reg1 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall),
        .data_in  ({valid_in, tag_in, rt_in, src_color,    dst_color,    src_factor,    dst_factor}),
        .data_out ({valid_s1, tag_s1, rt_s1, src_color_s1, dst_color_s1, src_factor_s1, dst_factor_s1})
    );

    om_color_t [NUM_LANES-1:0] mult_add_color_s2;
    om_color_t [NUM_LANES-1:0] min_color_s2;
    om_color_t [NUM_LANES-1:0] max_color_s2;
    om_color_t [NUM_LANES-1:0] logic_op_color_s2;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_blend_multadd
        VX_om_blend_multadd #(
            .LATENCY (LATENCY)
        ) blend_multadd (
            .clk        (clk),
            .reset      (reset),
            .enable     (~stall),
            .mode_rgb   (dcrs_s1.blend_mode_rgb),
            .mode_a     (dcrs_s1.blend_mode_a),
            .src_color  (src_color_s1[i]),
            .dst_color  (dst_color_s1[i]),
            .src_factor (src_factor_s1[i]),
            .dst_factor (dst_factor_s1[i]),
            .color_out  (mult_add_color_s2[i])
        );
    end

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_blend_minmax
        VX_om_blend_minmax #(
            .LATENCY (LATENCY)
        ) blend_minmax (
            .clk        (clk),
            .reset      (reset),
            .enable     (~stall),
            .src_color  (src_color_s1[i]),
            .dst_color  (dst_color_s1[i]),
            .min_out    (min_color_s2[i]),
            .max_out    (max_color_s2[i])
        );
    end

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_logic_op
        VX_om_logic_op #(
            .LATENCY (LATENCY)
        ) logic_op (
            .clk        (clk),
            .reset      (reset),
            .enable     (~stall),
            .op         (dcrs_s1.logic_op),
            .src_color  (src_color_s1[i]),
            .dst_color  (dst_color_s1[i]),
            .color_out  (logic_op_color_s2[i])
        );
    end

    VX_shift_register #(
        .DATAW  (1 + TAG_WIDTH + OM_RT_IDX_BITS),
        .DEPTH  (LATENCY)
    ) shift_reg2 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall),
        .data_in  ({valid_s1, tag_s1, rt_s1}),
        .data_out ({valid_s2, tag_s2, rt_s2})
    );

    om_color_t [NUM_LANES-1:0] color_out_s2;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_blending
        always @(*) begin
            // RGB Component
            case (dcrs_s2.blend_mode_rgb)
                `VX_OM_BLEND_MODE_ADD,
                `VX_OM_BLEND_MODE_SUB,
                `VX_OM_BLEND_MODE_REV_SUB: begin
                    color_out_s2[i].argb[23:16] = mult_add_color_s2[i].argb[23:16];
                    color_out_s2[i].argb[15:8] = mult_add_color_s2[i].argb[15:8];
                    color_out_s2[i].argb[7:0] = mult_add_color_s2[i].argb[7:0];
                    end
                `VX_OM_BLEND_MODE_MIN: begin
                    color_out_s2[i].argb[23:16] = min_color_s2[i].argb[23:16];
                    color_out_s2[i].argb[15:8] = min_color_s2[i].argb[15:8];
                    color_out_s2[i].argb[7:0] = min_color_s2[i].argb[7:0];
                    end
                `VX_OM_BLEND_MODE_MAX: begin
                    color_out_s2[i].argb[23:16] = max_color_s2[i].argb[23:16];
                    color_out_s2[i].argb[15:8] = max_color_s2[i].argb[15:8];
                    color_out_s2[i].argb[7:0] = max_color_s2[i].argb[7:0];
                    end
                `VX_OM_BLEND_MODE_LOGICOP: begin
                    color_out_s2[i].argb[23:16] = logic_op_color_s2[i].argb[23:16];
                    color_out_s2[i].argb[15:8] = logic_op_color_s2[i].argb[15:8];
                    color_out_s2[i].argb[7:0] = logic_op_color_s2[i].argb[7:0];
                    end
                default: begin
                    color_out_s2[i].argb[23:16] = 'x;
                    color_out_s2[i].argb[15:8] = 'x;
                    color_out_s2[i].argb[7:0] = 'x;
                    end
            endcase
            // Alpha Component
            case (dcrs_s2.blend_mode_a)
                `VX_OM_BLEND_MODE_ADD,
                `VX_OM_BLEND_MODE_SUB,
                `VX_OM_BLEND_MODE_REV_SUB: begin
                    color_out_s2[i].argb[31:24] = mult_add_color_s2[i].argb[31:24];
                    end
                `VX_OM_BLEND_MODE_MIN: begin
                    color_out_s2[i].argb[31:24] = min_color_s2[i].argb[31:24];
                    end
                `VX_OM_BLEND_MODE_MAX: begin
                    color_out_s2[i].argb[31:24] = max_color_s2[i].argb[31:24];
                    end
                `VX_OM_BLEND_MODE_LOGICOP: begin
                    color_out_s2[i].argb[31:24] = logic_op_color_s2[i].argb[31:24];
                    end
                default: begin
                    color_out_s2[i].argb[31:24] = 'x;
                    end
            endcase
        end
    end

    VX_pipe_register #(
        .DATAW  (1 + TAG_WIDTH + 32 * NUM_LANES),
        .RESETW (1)
    ) pipe_reg3 (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall),
        .data_in  ({valid_s2,  tag_s2,  color_out_s2}),
        .data_out ({valid_out, tag_out, color_out})
    );

endmodule
