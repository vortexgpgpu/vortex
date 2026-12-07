// Copyright © 2019-2026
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

`include "VX_raster_define.vh"

// Small-primitive cull of the geometry front end (VX_CFG_GEOM_SMALL_CULL): a record whose rectangle -- its own
// intersected with the draw's -- is empty is dropped, and one of at most four
// pixels is dropped when the walk would cover none of its samples. The test is the walk's own: each edge
// evaluated in wrapping 32-bit arithmetic at the pixel centre, the top-left rule,
// and under MSAA the 4x sample offsets (VX_raster_pkg::raster_sample_offset).
//
// One record at a time (the engine makes one every II cycles, up to three per
// primitive): it is taken (C_IDLE), the edges at pixel (l, t) are made by a
// Wallace tree over a x l + b x t + c, registered as sum and carry, then added
// (C_MUL, two cycles, with the four sample offsets of each edge), the pixels of
// a small rectangle are tested one every two cycles in raster order (C_PIX
// registers the test, C_TST acts on it), each a step from the last (up to
// four), and a kept record is offered (C_OUT). Every
// decision is registered: in_ready is the idle state, so nothing upstream waits
// on the test.
module VX_raster_geom_cull import VX_gpu_pkg::*, VX_raster_pkg::*; #(
    parameter DATAW = 1
) (
    input  wire clk,
    input  wire reset,

    input  wire             enable,       // VX_CFG_GEOM_SMALL_CULL
    input  wire             msaa,
    input  wire [15:0]      sc_left,      // the draw's rectangle (RASTER's DCR scissor)
    input  wire [15:0]      sc_right,
    input  wire [15:0]      sc_top,
    input  wire [15:0]      sc_bottom,

    input  wire             in_valid,
    output wire             in_ready,
    input  wire [31:0]      in_scissor_x,
    input  wire [31:0]      in_scissor_y,
    input  wire [2:0][2:0][31:0] in_edges,
    input  wire [DATAW-1:0] in_data,

    output wire             out_valid,
    input  wire             out_ready,
    output wire [DATAW-1:0] out_data,
    output wire             culled,       // a record dropped this cycle
    output wire             busy          // a record is held
);
    typedef enum logic [2:0] { C_IDLE, C_MUL, C_ADD, C_PIX, C_TST, C_OUT } cstate_t;
    cstate_t st;

    // ── C_IDLE: the rectangle ─────────────────────────────────────────
    wire [15:0] l = (in_scissor_x[15:0]  > sc_left)  ? in_scissor_x[15:0]  : sc_left;
    wire [15:0] r = (in_scissor_x[31:16] < sc_right) ? in_scissor_x[31:16] : sc_right;
    wire [15:0] t = (in_scissor_y[15:0]  > sc_top)   ? in_scissor_y[15:0]  : sc_top;
    wire [15:0] b = (in_scissor_y[31:16] < sc_bottom)? in_scissor_y[31:16] : sc_bottom;
    wire empty = (r <= l) || (b <= t);
    wire [16:0] rw = 17'(r) - 17'(l), rh = 17'(b) - 17'(t);
    // rw x rh <= 4 for rw, rh >= 1: a 1 x n or n x 1 strip of up to four, or 2 x 2
    wire rw1 = (rw == 17'd1), rh1 = (rh == 17'd1);
    wire is_small = ~empty && ((rw1 && rh <= 17'd4) || (rh1 && rw <= 17'd4) || (rw == 17'd2 && rh == 17'd2));

    logic             c_keep, c_cov;
    logic [1:0]       c_w, c_h, c_i, c_j;      // rectangle size - 1; the pixel tested
    logic [15:0]      c_l, c_t;
    logic [2:0][1:0][31:0] c_ab;               // edge gradients
    logic [2:0][31:0] c_c;                     // edge constants
    logic [2:0]       c_tl;                    // top-left rule per edge
    logic [2:0][31:0] c_s, c_k;                // a x l + b x t + c as sum and carry
    logic [2:0][31:0] c_e, c_row;              // the tested pixel's edges; its row's first pixel's
    logic [2:0][3:0][31:0] c_off;              // sample offsets
    logic [DATAW-1:0] c_data;

    // a x l + b x t + c (wrapping): 16 + 16 shifted rows and c, reduced to sum and carry
    for (genvar k = 0; k < 3; ++k) begin : g_e0
        wire [32:0][31:0] rows;
        for (genvar i = 0; i < 16; ++i) begin : g_rows
            assign rows[i]      = c_l[i] ? (c_ab[k][0] << i) : '0;
            assign rows[16 + i] = c_t[i] ? (c_ab[k][1] << i) : '0;
        end
        assign rows[32] = c_c[k];
        wire [31:0] ts, tc;
        VX_raster_geom_csa #(
            .N (33),
            .W (32)
        ) tree (
            .rows  (rows),
            .sum   (ts),
            .carry (tc)
        );
        // The offsets as one vector per edge: a loop writing c_off[k][q] from
        // this per-edge process leaves CIRCT a multiply-driven signal
        // (llhd.sig) that the Beacon/logic_gate front end cannot map.
        wire [3:0][31:0] offs;
        for (genvar q = 0; q < 4; ++q) begin : g_off
            assign offs[q] = (q < RASTER_SAMPLES) ? raster_sample_offset(c_ab[k][0], c_ab[k][1], 2'(q)) : '0;
        end
        always_ff @(posedge clk) begin
            if (st == C_MUL) begin
                c_s[k]   <= ts;
                c_k[k]   <= tc;
                c_off[k] <= offs;
            end
        end
    end

    // ── C_PIX: one pixel's (and its samples') coverage ────────────────
`ifdef VX_DBG_GEOM_SMALL_CULL_1X
    // known-bad control: the pixel centre stands for every sample under MSAA
    wire msaa_eff = 1'b0;
    `UNUSED_VAR (msaa)
`else
    wire msaa_eff = msaa;
`endif
    logic px_in;
    always_comb begin
        logic c_in, s_any;
        c_in  = 1'b1;
        s_any = 1'b0;
        for (integer k = 0; k < 3; ++k) begin
            c_in = c_in && (c_tl[k] ? ($signed(c_e[k]) >= 0) : ($signed(c_e[k]) > 0));
        end
        for (integer q = 0; q < RASTER_SAMPLES; ++q) begin
            logic e_in;
            e_in = 1'b1;
            for (integer k = 0; k < 3; ++k) begin
                logic [31:0] es;
                es = c_e[k] + c_off[k][q];
                e_in = e_in && (c_tl[k] ? ($signed(es) >= 0) : ($signed(es) > 0));
            end
            s_any = s_any || e_in;
        end
        px_in = msaa_eff ? s_any : c_in;
    end
    wire last_col = (c_i == c_w);
    wire last_px  = last_col && (c_j == c_h);
    // the pixel's coverage is registered (C_PIX) and acted on in C_TST: the
    // edge adds and sign tests stay off the FSM's and c_e's enables (U55C
    // c_e -> c_e CE -0.26 ns unit, -0.66 ns with RASTER)
    logic px_r;

    always_ff @(posedge clk) begin
        if (reset) begin
            st <= C_IDLE;
        end else begin
            case (st)
            C_IDLE: if (in_valid) begin
                c_w <= 2'(rw - 17'd1);
                c_h <= 2'(rh - 17'd1);
                c_l <= l; c_t <= t;
                for (integer k = 0; k < 3; ++k) begin
                    c_ab[k][0] <= in_edges[k][0];
                    c_ab[k][1] <= in_edges[k][1];
                    c_c[k]     <= in_edges[k][2];
                    c_tl[k]    <= ($signed(in_edges[k][0]) > 0) || (in_edges[k][0] == 0 && $signed(in_edges[k][1]) > 0);
                end
                c_data <= in_data;
                // the cull off, an empty or a large rectangle: decided now
                if (~enable || empty || ~is_small) begin
                    c_keep <= ~enable || ~empty;
                    st <= C_OUT;
                end else begin
                    st <= C_MUL;
                end
            end
            C_MUL: st <= C_ADD;
            C_ADD: begin
                for (integer k = 0; k < 3; ++k) begin
                    c_e[k]   <= c_s[k] + c_k[k];
                    c_row[k] <= c_s[k] + c_k[k];
                end
                c_i <= '0; c_j <= '0; c_cov <= 1'b0;
                st <= C_PIX;
            end
            C_PIX: begin
                px_r <= px_in;
                st   <= C_TST;
            end
            C_TST: begin
                if (px_r || last_px) begin
                    c_keep <= px_r || c_cov;
                    st <= C_OUT;
                end else begin
                    st <= C_PIX;
                    c_cov <= c_cov || px_r;
                    for (integer k = 0; k < 3; ++k) begin
                        if (last_col) begin
                            c_e[k]   <= c_row[k] + c_ab[k][1];
                            c_row[k] <= c_row[k] + c_ab[k][1];
                        end else begin
                            c_e[k]   <= c_e[k] + c_ab[k][0];
                        end
                    end
                    if (last_col) begin c_i <= '0; c_j <= c_j + 2'd1; end
                    else begin
                        c_i <= c_i + 2'd1;
                    end
                end
            end
            C_OUT: if (~c_keep || out_ready) st <= C_IDLE;
            default: st <= C_IDLE;
            endcase
        end
    end

    assign in_ready  = (st == C_IDLE);
    assign out_valid = (st == C_OUT) && c_keep;
    assign out_data  = c_data;
    assign culled    = (st == C_OUT) && ~c_keep;
    assign busy      = (st != C_IDLE);

endmodule
