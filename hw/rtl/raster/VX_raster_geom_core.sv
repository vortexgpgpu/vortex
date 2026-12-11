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

`include "VX_fpu_define.vh"

// The geometry front end's primitive datapath: one fetched primitive in, its
// records out: the primitive set-up and scissor of the software pipeline.
//
//   VX_raster_geom_prep   (II = 64) clip / line / point / polygon -> up to 3 setup jobs
//   sequencer             the strip's stipple run; issues each job in turn
//   VX_raster_geom_setup  (II = 64) one triangle per job -> kept?, head, depth planes, bbox
//   assembler             a kept job's record: setup's words and the primitive's own
//                         (point, stipple, smooth planes, facing), with its varying record
//
// The engines keep order and have fixed latencies, so what a primitive needs
// later (its viewport and scissor, at job issue; its record words, at setup's
// output) waits in order in side FIFOs.
module VX_raster_geom_core import VX_gpu_pkg::*; #(
    parameter USE_DSP  = 0
) (
    input  wire clk,
    input  wire reset,

    // draw-wide (constant over a pass)
    input  wire [15:0]      width,
    input  wire [15:0]      height,
    input  wire [1:0]       prim_type,
    input  wire [1:0]       cull_mode,
    input  wire             front_neg,
    input  wire             bias_en,
    input  wire             bias_float,
    input  wire [31:0]      bias_constant,
    input  wire [31:0]      bias_slope,
    input  wire [31:0]      bias_clamp,
    input  wire [1:0]       line_mode,
    input  wire [31:0]      line_width,
    input  wire [1:0]       poly_front,
    input  wire [1:0]       poly_back,
    input  wire             provoke_last,
    input  wire             near_clip_off,
    input  wire             stipple_strip,
    input  wire             start,          // a new pass: the stipple run restarts from stipple_run0
    input  wire [31:0]      stipple_run0,
    output wire [31:0]      stipple_run,    // for the pass's counters

    // one primitive
    input  wire             in_valid,
    output wire             in_ready,
    input  wire [2:0][3:0][31:0] in_pos,    // v0..v2 clip-space x, y, z, w
    input  wire [2:0][31:0] in_rec,         // VS record indices
    input  wire [1:0]       in_sub,         // a polygon's edge/vertex
    input  wire [31:0]      in_psize,
    input  wire             in_vp_en,
    input  wire             in_vp_halfz,
    input  wire [5:0][31:0] in_vp,          // sx, tx, sy, ty, minz, maxz
    input  wire [31:0]      in_scissor_x,
    input  wire [31:0]      in_scissor_y,
    input  wire [31:0]      in_vp_layer,    // rast_vary_t::vp_layer
    input  wire [31:0]      in_prim_id,     // rast_vary_t::prim_id
    input  wire             in_head,        // a stippled strip's run starts here
    input  wire             in_skip,        // past what the input assembly made: no records, no run
    input  wire             in_drop,        // cull distance: no records (the run still advances)

    // records
    output wire             rec_valid,
    input  wire             rec_ready,
    output wire [54:0][31:0] rec_prim,      // rast_prim_t: head and read set; the rest 0
    output wire [13:0][31:0] rec_vary,      // rast_vary_t
    output wire [3:0][15:0] rec_bbox,       // bbL, bbR, bbT, bbB
    output wire             busy
);
    // ── per-primitive side FIFO: what the sequencer and setup need after prep ──
    localparam SIDE_W = 2 + 6*32 + 2*32 + 2*32 + 3;
    localparam SIDE_DEPTH = 8;    // the primitives prep holds (latency / II), and one more
    wire side_push, side_pop, side_empty, side_full;
    wire        s_vp_en, s_vp_halfz;
    wire [5:0][31:0] s_vp;
    wire [31:0] s_scx, s_scy, s_vp_layer, s_prim_id;
    wire        s_head, s_skip, s_drop;

    wire prep_in_ready, prep_out_valid, prep_out_ready;
    assign in_ready  = prep_in_ready && ~side_full;
    wire prep_in_valid = in_valid && ~side_full;
    assign side_push = in_valid && in_ready;

    VX_fifo_queue #(
        .DATAW (SIDE_W),
        .DEPTH (SIDE_DEPTH)
    ) side_fifo (
        .clk      (clk),
        .reset    (reset),
        .push     (side_push),
        .pop      (side_pop),
        .data_in  ({in_vp_en, in_vp_halfz, in_vp, in_scissor_x, in_scissor_y, in_vp_layer, in_prim_id, in_head, in_skip, in_drop}),
        .data_out ({s_vp_en, s_vp_halfz, s_vp, s_scx, s_scy, s_vp_layer, s_prim_id, s_head, s_skip, s_drop}),
        .empty    (side_empty),
        `UNUSED_PIN (alm_empty),
        .full     (side_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // ── prep ──────────────────────────────────────────────────────────
    wire [2:0] p_job_valid;
    wire [2:0][2:0][3:0][31:0] p_job;
    wire p_quad, p_facing, p_as_line, p_stipple_poly;
    wire [31:0] p_zbias, p_stipple_x, p_stipple_y, p_stipple_t, p_stipple_poly_start, p_strip_steps;
    wire [2:0][31:0] p_point, p_across, p_along, p_smooth, p_vrec;
    wire [2:0][2:0][31:0] p_bary;

    VX_raster_geom_prep #(
        .USE_DSP (USE_DSP)
    ) prep (
        .clk   (clk),
        .reset (reset),
        .in_valid (prep_in_valid),
        .in_ready (prep_in_ready),
        .in_v0_x (in_pos[0][0]),
        .in_v0_y (in_pos[0][1]),
        .in_v0_z (in_pos[0][2]),
        .in_v0_w (in_pos[0][3]),
        .in_v1_x (in_pos[1][0]),
        .in_v1_y (in_pos[1][1]),
        .in_v1_z (in_pos[1][2]),
        .in_v1_w (in_pos[1][3]),
        .in_v2_x (in_pos[2][0]),
        .in_v2_y (in_pos[2][1]),
        .in_v2_z (in_pos[2][2]),
        .in_v2_w (in_pos[2][3]),
        .in_rec0 ({1'b0, in_rec[0]}),
        .in_rec1 ({1'b0, in_rec[1]}),
        .in_rec2 ({1'b0, in_rec[2]}),
        .in_prim_type ({1'b0, prim_type}),
        .in_sub       ({1'b0, in_sub}),
        .in_poly_front ({1'b0, poly_front}),
        .in_poly_back  ({1'b0, poly_back}),
        .in_provoke_last (provoke_last),
        .in_cull_mode    ({1'b0, cull_mode}),
        .in_front_neg    (front_neg),
        .in_bias_en       (bias_en),
        .in_bias_float    (bias_float),
        .in_bias_constant (bias_constant),
        .in_bias_slope (bias_slope),
        .in_bias_clamp (bias_clamp),
        .in_line_mode  ({1'b0, line_mode}),
        .in_line_width (line_width),
        .in_psize      (in_psize),
        .in_near_clip_off (near_clip_off),
        .in_vp_en    (in_vp_en),
        .in_vp_halfz (in_vp_halfz),
        .in_vp_sx (in_vp[0]),
        .in_vp_tx (in_vp[1]),
        .in_vp_sy (in_vp[2]),
        .in_vp_ty (in_vp[3]),
        .in_vp_minz (in_vp[4]),
        .in_vp_maxz (in_vp[5]),
        .in_width  ({1'b0, width}),
        .in_height ({1'b0, height}),
        .out_valid (prep_out_valid),
        .out_ready (prep_out_ready),
        .out_job0_valid (p_job_valid[0]),
        .out_job0_v0_x (p_job[0][0][0]),
        .out_job0_v0_y (p_job[0][0][1]),
        .out_job0_v0_z (p_job[0][0][2]),
        .out_job0_v0_w (p_job[0][0][3]),
        .out_job0_v1_x (p_job[0][1][0]),
        .out_job0_v1_y (p_job[0][1][1]),
        .out_job0_v1_z (p_job[0][1][2]),
        .out_job0_v1_w (p_job[0][1][3]),
        .out_job0_v2_x (p_job[0][2][0]),
        .out_job0_v2_y (p_job[0][2][1]),
        .out_job0_v2_z (p_job[0][2][2]),
        .out_job0_v2_w (p_job[0][2][3]),
        .out_job1_valid (p_job_valid[1]),
        .out_job1_v0_x (p_job[1][0][0]),
        .out_job1_v0_y (p_job[1][0][1]),
        .out_job1_v0_z (p_job[1][0][2]),
        .out_job1_v0_w (p_job[1][0][3]),
        .out_job1_v1_x (p_job[1][1][0]),
        .out_job1_v1_y (p_job[1][1][1]),
        .out_job1_v1_z (p_job[1][1][2]),
        .out_job1_v1_w (p_job[1][1][3]),
        .out_job1_v2_x (p_job[1][2][0]),
        .out_job1_v2_y (p_job[1][2][1]),
        .out_job1_v2_z (p_job[1][2][2]),
        .out_job1_v2_w (p_job[1][2][3]),
        .out_job2_valid (p_job_valid[2]),
        .out_job2_v0_x (p_job[2][0][0]),
        .out_job2_v0_y (p_job[2][0][1]),
        .out_job2_v0_z (p_job[2][0][2]),
        .out_job2_v0_w (p_job[2][0][3]),
        .out_job2_v1_x (p_job[2][1][0]),
        .out_job2_v1_y (p_job[2][1][1]),
        .out_job2_v1_z (p_job[2][1][2]),
        .out_job2_v1_w (p_job[2][1][3]),
        .out_job2_v2_x (p_job[2][2][0]),
        .out_job2_v2_y (p_job[2][2][1]),
        .out_job2_v2_z (p_job[2][2][2]),
        .out_job2_v2_w (p_job[2][2][3]),
        .out_quad   (p_quad),
        .out_zbias  (p_zbias),
        .out_facing (p_facing),
        .out_point_x (p_point[0]),
        .out_point_y (p_point[1]),
        .out_point_z (p_point[2]),
        .out_across_x (p_across[0]),
        .out_across_y (p_across[1]),
        .out_across_z (p_across[2]),
        .out_along_x (p_along[0]),
        .out_along_y (p_along[1]),
        .out_along_z (p_along[2]),
        .out_smooth_x (p_smooth[0]),
        .out_smooth_y (p_smooth[1]),
        .out_smooth_z (p_smooth[2]),
        .out_stipple_x (p_stipple_x),
        .out_stipple_y (p_stipple_y),
        .out_stipple_t (p_stipple_t),
        .out_as_line      (p_as_line),
        .out_stipple_poly (p_stipple_poly),
        .out_stipple_poly_start (p_stipple_poly_start),
        .out_strip_steps        (p_strip_steps),
        .out_bary0_0 (p_bary[0][0]),
        .out_bary0_1 (p_bary[0][1]),
        .out_bary0_2 (p_bary[0][2]),
        .out_bary1_0 (p_bary[1][0]),
        .out_bary1_1 (p_bary[1][1]),
        .out_bary1_2 (p_bary[1][2]),
        .out_bary2_0 (p_bary[2][0]),
        .out_bary2_1 (p_bary[2][1]),
        .out_bary2_2 (p_bary[2][2]),
        .out_vrec0 (p_vrec[0]),
        .out_vrec1 (p_vrec[1]),
        .out_vrec2 (p_vrec[2])
    );

    // ── sequencer ─────────────────────────────────────────────────────
    // S_IDLE: take prep's primitive. S_STIP: the stipple constant start - t
    // (start: the polygon's, or the strip's run as a float), 1 + FCVT + FMA cycles.
    // S_JOB: issue the valid jobs in order.
    localparam STIP_CYCLES = 6 + 8 + 2;
    typedef enum logic [1:0] { S_IDLE, S_STIP, S_JOB } seq_state_t;
    seq_state_t state;
    logic [4:0] stip_cnt;
    logic [1:0] job_idx;
    logic [2:0] q_job_valid;
    logic [2:0][2:0][3:0][31:0] q_job;
    logic q_quad, q_facing, q_as_line, q_stipple_poly;
    logic [31:0] q_zbias, q_stipple_x, q_stipple_y, q_stipple_t, q_stipple_poly_start, q_sc;
    logic [2:0][31:0] q_point, q_across, q_along, q_smooth, q_vrec;
    logic [2:0][2:0][31:0] q_bary;
    logic q_vp_en, q_vp_halfz;
    logic [5:0][31:0] q_vp;
    logic [31:0] q_scx, q_scy, q_vp_layer, q_prim_id;
    logic [31:0] run_r, start_int;

    assign prep_out_ready = (state == S_IDLE);
    assign side_pop = prep_out_valid && prep_out_ready;
    `UNUSED_VAR (side_empty)

    // the strip's run: a head restarts it; a primitive starts at it; a line not skipped advances it
    wire [31:0] head_run = s_head ? 32'd0 : run_r;

    // start as a float: FCVT (uint32 -> float), then FMA start - t
    wire [`VX_CFG_XLEN-1:0] cvt_r;
    wire [31:0] stip_start_f = q_stipple_poly ? q_stipple_poly_start : (stipple_strip ? cvt_r[31:0] : 32'h0);
    wire [31:0] sc_r;
    `UNUSED_VAR (cvt_r)
    VX_fcvt_unit #(
        .LATENCY (6),
        .FLEN    (32),
        .OUT_REG (1)
    ) stip_cvt (
        .clk    (clk),
        .reset  (reset),
        .enable (1'b1),
        .mask   (1'b1),
        .frm    (INST_FRM_RNE),
        .is_itof   (1'b1),
        .is_ftoi   (1'b0),
        .is_f2f    (1'b0),
        .is_signed (1'b0),
        .src_fmt (INST_FMT_S),
        .dst_fmt (INST_FMT_S),
        .dataa   (`VX_CFG_XLEN'(start_int)),
        .result  (cvt_r),
        `UNUSED_PIN (fflags)
    );
    VX_fma_unit_rtl #(
        .LATENCY  (8),
        .MAN_BITS (23),
        .EXP_BITS (8),
        .USE_DSP  (USE_DSP)
    ) stip_sub (
        .clk     (clk),
        .reset   (reset),
        .enable  (1'b1),
        .mask    (1'b1),
        .op_type (INST_FPU_ADD),
        .op_mod  (1'b1),
        .frm     (INST_FRM_RNE),
        .dataa   (stip_start_f),
        .datab   (q_stipple_t),
        .datac   (32'h0),
        .result  (sc_r),
        `UNUSED_PIN (fflags)
    );

    wire setup_in_ready, setup_out_valid, setup_out_ready;
    wire job_fifo_full, ctx_fifo_full;
    wire cur_valid = q_job_valid[job_idx];
    wire later_valid = (job_idx == 2'd0) ? (q_job_valid[1] || q_job_valid[2]) :
                       (job_idx == 2'd1) ? q_job_valid[2] : 1'b0;
    wire issue = (state == S_JOB) && cur_valid && setup_in_ready && ~job_fifo_full && ~ctx_fifo_full;
    wire first_issue = issue && ~(|(q_job_valid & ((3'b1 << job_idx) - 3'b1)));   // no valid job before this one

    // The primitive's values load in every S_IDLE cycle, a take or not: S_STIP
    // and S_JOB read them only after S_IDLE's last cycle, which is the take, and
    // start returns the sequencer to S_IDLE, whose take overwrites them again.
    // Their clock enable is the S_IDLE bit alone, in preserved copies, one per
    // group of at most ~400 registers, each loaded with the sequencer's next
    // state: no LUT and no single flop drives all ~2.3k of them.
    localparam NUM_LD = 6;
    wire next_idle = reset || start
                  || ((state == S_IDLE) && ~prep_out_valid)
                  || ((state == S_JOB) && (~cur_valid || issue) && ((job_idx == 2'd2) || ~later_valid));
    `PRESERVE_NET logic [NUM_LD-1:0] ld_r;
    always_ff @(posedge clk) begin
        ld_r <= {NUM_LD{next_idle}};
    end
    `RUNTIME_ASSERT(reset || (ld_r == {NUM_LD{state == S_IDLE}}),
        ("%t: geometry sequencer load enable copy differs from S_IDLE", $time))

    always_ff @(posedge clk) begin
        if (ld_r[0]) begin
            q_job[0] <= p_job[0];
        end
        if (ld_r[1]) begin
            q_job[1] <= p_job[1];
        end
        if (ld_r[2]) begin
            q_job[2] <= p_job[2];
        end
        if (ld_r[3]) begin
            q_vrec <= p_vrec; q_bary <= p_bary;
        end
        if (ld_r[4]) begin
            q_point <= p_point; q_across <= p_across; q_along <= p_along; q_smooth <= p_smooth;
        end
        if (ld_r[5]) begin
            q_quad <= p_quad; q_facing <= p_facing; q_as_line <= p_as_line; q_zbias <= p_zbias;
            q_stipple_x <= p_stipple_x; q_stipple_y <= p_stipple_y; q_stipple_t <= p_stipple_t;
            q_stipple_poly <= p_stipple_poly; q_stipple_poly_start <= p_stipple_poly_start;
            q_vp_en <= s_vp_en; q_vp_halfz <= s_vp_halfz; q_vp <= s_vp;
            q_scx <= s_scx; q_scy <= s_scy; q_vp_layer <= s_vp_layer; q_prim_id <= s_prim_id;
        end
    end

    always_ff @(posedge clk) begin
        if (reset || start) begin
            state  <= S_IDLE;
            run_r  <= stipple_run0;
        end else begin
            case (state)
            S_IDLE: if (prep_out_valid) begin
                state <= S_STIP;
                stip_cnt <= '0;
                // no records for a primitive past the assembly or culled by distance
                q_job_valid <= (s_skip || s_drop) ? 3'b0 : p_job_valid;
                start_int <= head_run;
                if (stipple_strip && ~s_skip) begin
                    run_r <= head_run + p_strip_steps;
                end else begin
                    run_r <= head_run;
                end
            end
            S_STIP: begin
                stip_cnt <= stip_cnt + 5'd1;
                if (stip_cnt == 5'(STIP_CYCLES - 1)) begin
                    q_sc <= q_as_line ? sc_r : 32'h0;
                    state <= S_JOB;
                    job_idx <= 2'd0;
                end
            end
            S_JOB: begin
                if (~cur_valid || issue) begin
                    if (job_idx == 2'd2 || ~later_valid) begin
                        state <= S_IDLE;
                    end else begin
                        job_idx <= job_idx + 2'd1;
                    end
                end
            end
            default:;
            endcase
        end
    end
    assign stipple_run = run_r;

    // ── setup ─────────────────────────────────────────────────────────
    wire [2:0][3:0][31:0] jv = q_job[job_idx];
    wire o_kept, o_facing;
    wire [31:0] o_bbL, o_bbR, o_bbT, o_bbB;
    wire [2:0][2:0][31:0] o_edge;
    wire [31:0] o_z_a, o_z_b, o_z_c, o_zbias_q, o_zf_a, o_zf_b, o_zf_c, o_zo_x, o_zo_y;

    VX_raster_geom_setup #(
        .USE_DSP (USE_DSP)
    ) setup (
        .clk   (clk),
        .reset (reset),
        .in_valid (issue),
        .in_ready (setup_in_ready),
        .in_v0_x (jv[0][0]),
        .in_v0_y (jv[0][1]),
        .in_v0_z (jv[0][2]),
        .in_v0_w (jv[0][3]),
        .in_v1_x (jv[1][0]),
        .in_v1_y (jv[1][1]),
        .in_v1_z (jv[1][2]),
        .in_v1_w (jv[1][3]),
        .in_v2_x (jv[2][0]),
        .in_v2_y (jv[2][1]),
        .in_v2_z (jv[2][2]),
        .in_v2_w (jv[2][3]),
        .in_vp_en    (q_vp_en),
        .in_vp_halfz (q_vp_halfz),
        .in_vp_sx (q_vp[0]),
        .in_vp_tx (q_vp[1]),
        .in_vp_sy (q_vp[2]),
        .in_vp_ty (q_vp[3]),
        .in_vp_minz (q_vp[4]),
        .in_vp_maxz (q_vp[5]),
        .in_width  ({1'b0, width}),
        .in_height ({1'b0, height}),
        // a line's or point's quad: cull none, front positive, no bias, the primitive's zbias
        .in_cull_mode (q_quad ? 3'd0 : {1'b0, cull_mode}),
        .in_front_neg (q_quad ? 1'b0 : front_neg),
        .in_bias_en    (q_quad ? 1'b0 : bias_en),
        .in_bias_float (bias_float),
        .in_bias_constant (bias_constant),
        .in_bias_slope    (bias_slope),
        .in_bias_clamp    (bias_clamp),
        .in_zbias (q_quad ? q_zbias : 32'h0),
        .in_scissor_x ({1'b0, q_scx}),
        .in_scissor_y ({1'b0, q_scy}),
        .out_valid (setup_out_valid),
        .out_ready (setup_out_ready),
        .out_kept   (o_kept),
        .out_facing (o_facing),
        .out_bbL (o_bbL),
        .out_bbR (o_bbR),
        .out_bbT (o_bbT),
        .out_bbB (o_bbB),
        .out_edge0_x (o_edge[0][0]),
        .out_edge0_y (o_edge[0][1]),
        .out_edge0_z (o_edge[0][2]),
        .out_edge1_x (o_edge[1][0]),
        .out_edge1_y (o_edge[1][1]),
        .out_edge1_z (o_edge[1][2]),
        .out_edge2_x (o_edge[2][0]),
        .out_edge2_y (o_edge[2][1]),
        .out_edge2_z (o_edge[2][2]),
        .out_z_a     (o_z_a),
        .out_z_b     (o_z_b),
        .out_z_c     (o_z_c),
        .out_zbias_q (o_zbias_q),
        .out_zf_a (o_zf_a),
        .out_zf_b (o_zf_b),
        .out_zf_c (o_zf_c),
        .out_zo_x (o_zo_x),
        .out_zo_y (o_zo_y)
    );

    // ── in-order side FIFOs: per job (last of its primitive), per primitive (its words) ──
    localparam JOB_DEPTH = 8;     // the jobs setup holds (latency / II), and two more
    localparam CTX_W = 2 + 15*32 + 9*32 + 3*32 + 2*32;
    wire job_last_out, job_empty, ctx_empty;
    wire job_pop = setup_out_valid && setup_out_ready;
    wire job_is_last = issue && ~later_valid;
    VX_fifo_queue #(
        .DATAW (1),
        .DEPTH (JOB_DEPTH)
    ) job_fifo (
        .clk   (clk),
        .reset (reset),
        .push (issue),
        .pop  (job_pop),
        .data_in  (job_is_last),
        .data_out (job_last_out),
        .empty (job_empty), `UNUSED_PIN (alm_empty), .full (job_fifo_full), `UNUSED_PIN (alm_full), `UNUSED_PIN (size)
    );

    wire c_quad, c_facing;
    wire [2:0][31:0] c_point, c_across, c_along, c_smooth, c_vrec;
    wire [31:0] c_stx, c_sty, c_sc, c_vp_layer, c_prim_id;
    wire [2:0][2:0][31:0] c_bary;
    VX_fifo_queue #(
        .DATAW (CTX_W),
        .DEPTH (JOB_DEPTH)
    ) ctx_fifo (
        .clk   (clk),
        .reset (reset),
        .push (first_issue),
        .pop  (job_pop && job_last_out),
        .data_in ({q_quad, q_facing, q_point, q_across, q_along, q_smooth, q_stipple_x, q_stipple_y, q_sc,
                   q_bary, q_vrec, q_vp_layer, q_prim_id}),
        .data_out ({c_quad, c_facing, c_point, c_across, c_along, c_smooth, c_stx, c_sty, c_sc,
                    c_bary, c_vrec, c_vp_layer, c_prim_id}),
        .empty (ctx_empty), `UNUSED_PIN (alm_empty), .full (ctx_fifo_full), `UNUSED_PIN (alm_full), `UNUSED_PIN (size)
    );
    `UNUSED_VAR ({job_empty, ctx_empty})

    // ── record assembly ───────────────────────────────────────────────
    assign rec_valid = setup_out_valid && o_kept;
    assign setup_out_ready = ~o_kept || rec_ready;

    logic [54:0][31:0] prim_w;
    always_comb begin
        prim_w = '0;
        prim_w[0] = {o_bbR[15:0], o_bbL[15:0]};          // scissor_x = RAST_SCISSOR_PACK(bbL, bbR)
        prim_w[1] = {o_bbB[15:0], o_bbT[15:0]};
        for (integer i = 0; i < 3; ++i) begin
            for (integer c = 0; c < 3; ++c) begin
                prim_w[2 + 3*i + c] = o_edge[i][c];
            end
        end
        prim_w[11] = o_z_a; prim_w[12] = o_z_b; prim_w[13] = o_z_c;   // attribs.z
        prim_w[14] = o_zbias_q;                                       // SETUP_PRIM_DEPTH_BIAS
        for (integer c = 0; c < 3; ++c) begin
            prim_w[17 + c] = c_point[c];                              // SETUP_PRIM_POINT_PLANE
            prim_w[23 + c] = c_across[c];                             // SETUP_PRIM_SMOOTH_ACROSS
            prim_w[26 + c] = c_along[c];                              // SETUP_PRIM_SMOOTH_ALONG
            prim_w[29 + c] = c_smooth[c];                             // SETUP_PRIM_SMOOTH_SIZE
        end
        prim_w[20] = c_stx; prim_w[21] = c_sty; prim_w[22] = c_sc;    // SETUP_PRIM_STIPPLE_PLANE
        prim_w[35] = o_zf_a; prim_w[36] = o_zf_b; prim_w[37] = o_zf_c; // SETUP_PRIM_ZFLOAT_PLANE
        prim_w[38] = o_zo_x; prim_w[39] = o_zo_y;                     // SETUP_PRIM_ZFLOAT_ORIGIN
        prim_w[53] = {31'b0, c_quad ? c_facing : o_facing};           // facing
    end
    assign rec_prim = prim_w;
    assign rec_vary = {c_prim_id, c_vp_layer, c_vrec[2], c_vrec[1], c_vrec[0],
                       c_bary[2][2], c_bary[2][1], c_bary[2][0], c_bary[1][2], c_bary[1][1], c_bary[1][0],
                       c_bary[0][2], c_bary[0][1], c_bary[0][0]};
    assign rec_bbox = {o_bbB[15:0], o_bbT[15:0], o_bbR[15:0], o_bbL[15:0]};
    `UNUSED_VAR ({o_bbL[31:16], o_bbR[31:16], o_bbT[31:16], o_bbB[31:16]})

    assign busy = (state != S_IDLE) || ~side_empty || ~job_empty;

endmodule
