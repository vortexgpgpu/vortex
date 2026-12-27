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

`include "VX_platform.vh"

`TRACING_OFF
module VX_stream_arb #(
    parameter NUM_INPUTS    = 1,
    parameter NUM_OUTPUTS   = 1,
    parameter DATAW         = 1,
    parameter STICKY        = 0,   // hold the grant until its request is deasserted
    parameter `STRING ARBITER = "R",
    parameter MAX_FANOUT    = `MAX_FANOUT,
    parameter OUT_BUF       = 0,
    parameter NUM_REQS      = (NUM_INPUTS > NUM_OUTPUTS) ? `CDIV(NUM_INPUTS, NUM_OUTPUTS) : `CDIV(NUM_OUTPUTS, NUM_INPUTS),
    parameter SEL_COUNT     = `MIN(NUM_INPUTS, NUM_OUTPUTS),
    parameter LOG_NUM_REQS  = `CLOG2(NUM_REQS),
    parameter NUM_REQS_W    = `UP(LOG_NUM_REQS),
    parameter HOLD_STALL    = 0,
    // More inputs than outputs, two or more outputs: one row of NUM_OUTPUTS
    // inputs is granted per cycle, and the turn passes in any cycle some output
    // is ready, whether or not it takes a request, so an input can wait without
    // bound. FAIR_EPOCH = T > 0 bounds it: an epoch ends every T cycles, and the
    // rows that held a request for an output from the epoch's start to its end
    // without being taken become owed; while any row is owed the output takes
    // owed rows only, round-robin. An input then waits at most 2T cycles and
    // then rows - 1 of its output's transfers. Inputs must hold a stalled
    // request. Over 1.5x MAX_FANOUT rows the arbiter stays a tree of slices,
    // without the bound.
    parameter FAIR_EPOCH    = 0
) (
    input  wire clk,
    input  wire reset,

    input  wire [NUM_INPUTS-1:0]             valid_in,
    input  wire [NUM_INPUTS-1:0][DATAW-1:0]  data_in,
    output wire [NUM_INPUTS-1:0]             ready_in,

    output wire [NUM_OUTPUTS-1:0]            valid_out,
    output wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out,
    input  wire [NUM_OUTPUTS-1:0]            ready_out,

    output wire [SEL_COUNT-1:0][NUM_REQS_W-1:0] sel_out
);
    if (NUM_INPUTS > NUM_OUTPUTS) begin : g_input_select

        // This direction's ratio of inputs to outputs: NUM_REQS here. The
        // loops of a branch use their own direction's ratio, as tools that
        // elaborate a branch not taken (slang builds every iteration of its
        // loops) would otherwise build NUM_REQS x NUM_INPUTS blocks there for
        // the other direction (1M for a 1025-input arbiter).
        localparam REQS = `CDIV(NUM_INPUTS, NUM_OUTPUTS);

        // #Inputs > #Outputs

        if (FAIR_EPOCH != 0 && NUM_OUTPUTS > 1
         && !(MAX_FANOUT != 0 && (REQS > (MAX_FANOUT + MAX_FANOUT /2)))) begin : g_fair_epoch

            localparam EPOCH_W = `UP(`CLOG2(FAIR_EPOCH));

            reg [EPOCH_W-1:0] epoch_cnt;
            wire epoch_end = (epoch_cnt == EPOCH_W'(FAIR_EPOCH - 1));
            always @(posedge clk) begin
                if (reset || epoch_end) begin
                    epoch_cnt <= '0;
                end else begin
                    epoch_cnt <= epoch_cnt + EPOCH_W'(1);
                end
            end

            wire [REQS-1:0]         arb_requests;
            wire                    arb_valid;
            wire [NUM_REQS_W-1:0]   arb_index;
            wire [REQS-1:0]         arb_onehot;
            wire                    arb_ready;

            for (genvar r = 0; r < REQS; ++r) begin : g_requests
                wire [NUM_OUTPUTS-1:0] requests;
                for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_o
                    localparam i = r * NUM_OUTPUTS + o;
                    if (i < NUM_INPUTS) begin : g_req_valid
                        assign requests[o] = valid_in[i];
                    end else begin : g_req_pad
                        assign requests[o] = 1'b0;
                    end
                end
                assign arb_requests[r] = (| requests);
            end

            VX_generic_arbiter #(
                .NUM_REQS (REQS),
                .TYPE     (ARBITER),
                .STICKY   (STICKY)
            ) arbiter (
                .clk          (clk),
                .reset        (reset),
                .requests     (arb_requests),
                .grant_valid  (arb_valid),
                .grant_index  (arb_index),
                .grant_onehot (arb_onehot),
                .grant_ready  (arb_ready)
            );

            `UNUSED_VAR (arb_valid)

            wire [NUM_OUTPUTS-1:0] valid_out_w;
            wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out_w;
            wire [NUM_OUTPUTS-1:0][NUM_REQS_W-1:0] sel_out_w;
            wire [NUM_OUTPUTS-1:0][REQS-1:0] sel_onehot_w;
            wire [NUM_OUTPUTS-1:0] ready_out_w;

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_outputs
                wire [REQS-1:0] valid_in_w;
                wire [REQS-1:0][DATAW-1:0] data_in_w;
                for (genvar r = 0; r < REQS; ++r) begin : g_r
                    localparam i = r * NUM_OUTPUTS + o;
                    if (i < NUM_INPUTS) begin : g_valid
                        assign valid_in_w[r] = valid_in[i];
                        assign data_in_w[r]  = data_in[i];
                    end else begin : g_padding
                        assign valid_in_w[r] = 0;
                        assign data_in_w[r]  = '0;
                    end
                end

                // rows waiting since the epoch began, and rows owed a turn
                reg  [REQS-1:0]       waiting_r, owed_r;
                wire [REQS-1:0]       owed_requests = owed_r & valid_in_w;
                wire                  owed_valid;
                wire [NUM_REQS_W-1:0] owed_index;
                wire [REQS-1:0]       owed_onehot;

                VX_generic_arbiter #(
                    .NUM_REQS (REQS),
                    .TYPE     ("R")
                ) owed_arb (
                    .clk          (clk),
                    .reset        (reset),
                    .requests     (owed_requests),
                    .grant_valid  (owed_valid),
                    .grant_index  (owed_index),
                    .grant_onehot (owed_onehot),
                    .grant_ready  (ready_out_w[o])
                );

                assign sel_onehot_w[o] = owed_valid ? owed_onehot : arb_onehot;
                assign sel_out_w[o]    = owed_valid ? owed_index : arb_index;
                assign valid_out_w[o]  = (| (valid_in_w & sel_onehot_w[o]));
                assign data_out_w[o]   = data_in_w[sel_out_w[o]];

                wire fire = valid_out_w[o] && ready_out_w[o];
                wire [REQS-1:0] taken     = fire ? sel_onehot_w[o] : '0;
                wire [REQS-1:0] waiting_n = waiting_r & ~taken;

                always @(posedge clk) begin
                    if (reset) begin
                        waiting_r <= '0;
                        owed_r    <= '0;
                    end else begin
                        owed_r    <= (owed_r & ~taken) | (epoch_end ? waiting_n : '0);
                        waiting_r <= epoch_end ? (valid_in_w & ~taken) : waiting_n;
                    end
                end
            end

            for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_ready_in
                localparam o = i % NUM_OUTPUTS;
                localparam r = i / NUM_OUTPUTS;
                assign ready_in[i] = ready_out_w[o] && sel_onehot_w[o][r];
                `ASSERT_STALL_HOLD(valid_in[i], ready_in[i], data_in[i])
            end

            assign arb_ready = (| ready_out_w);

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_out_buf
                VX_elastic_buffer #(
                    .DATAW   (LOG_NUM_REQS + DATAW),
                    .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
                    .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
                    .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
                ) out_buf (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (valid_out_w[o]),
                    .ready_in  (ready_out_w[o]),
                    .data_in   ({sel_out_w[o], data_out_w[o]}),
                    .data_out  ({sel_out[o], data_out[o]}),
                    .valid_out (valid_out[o]),
                    .ready_out (ready_out[o])
                );
            end

        end else if (MAX_FANOUT != 0 && (REQS > (MAX_FANOUT + MAX_FANOUT /2))) begin : g_fanout

            localparam NUM_SLICES    = `CDIV(REQS, MAX_FANOUT);
            localparam LOG_NUM_REQS2 = `CLOG2(MAX_FANOUT);
            localparam LOG_NUM_REQS3 = `CLOG2(NUM_SLICES);
            localparam DATAW2 = DATAW + LOG_NUM_REQS2;
            localparam SLICE_STRIDE  = MAX_FANOUT * NUM_OUTPUTS;
            // a last slice with fewer inputs than outputs feeds only the outputs of its inputs
            localparam LAST_OUTPUTS  = `MIN(NUM_INPUTS - (NUM_SLICES - 1) * SLICE_STRIDE, NUM_OUTPUTS);
            localparam JOIN_INPUTS   = (NUM_SLICES - 1) * NUM_OUTPUTS + LAST_OUTPUTS;

            wire [JOIN_INPUTS-1:0] valid_tmp;
            wire [JOIN_INPUTS-1:0][DATAW2-1:0] data_tmp;
            wire [JOIN_INPUTS-1:0] ready_tmp;

            for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slice_arbs

                localparam SLICE_BEGIN = s * SLICE_STRIDE;
                localparam SLICE_END   = `MIN(SLICE_BEGIN + SLICE_STRIDE, NUM_INPUTS);
                localparam SLICE_SIZE  = SLICE_END - SLICE_BEGIN;
                localparam SLICE_OUTPUTS = `MIN(SLICE_SIZE, NUM_OUTPUTS);
                localparam SLICE_SEL_W = `UP(`CLOG2(`CDIV(SLICE_SIZE, SLICE_OUTPUTS)));

                wire [SLICE_OUTPUTS-1:0][DATAW-1:0] data_tmp_u;
                wire [SLICE_OUTPUTS-1:0][SLICE_SEL_W-1:0] sel_tmp_u;

                VX_stream_arb #(
                    .NUM_INPUTS  (SLICE_SIZE),
                    .NUM_OUTPUTS (SLICE_OUTPUTS),
                    .DATAW       (DATAW),
                    .ARBITER     (ARBITER),
                    .STICKY      (STICKY),
                    .MAX_FANOUT  (MAX_FANOUT),
                    .OUT_BUF     (3)
                ) fanout_slice_arb (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (valid_in[SLICE_END-1: SLICE_BEGIN]),
                    .data_in   (data_in[SLICE_END-1: SLICE_BEGIN]),
                    .ready_in  (ready_in[SLICE_END-1: SLICE_BEGIN]),
                    .valid_out (valid_tmp[s * NUM_OUTPUTS +: SLICE_OUTPUTS]),
                    .data_out  (data_tmp_u),
                    .ready_out (ready_tmp[s * NUM_OUTPUTS +: SLICE_OUTPUTS]),
                    .sel_out   (sel_tmp_u)
                );

                for (genvar o = 0; o < SLICE_OUTPUTS; ++o) begin : g_data_tmp
                    assign data_tmp[s * NUM_OUTPUTS + o] = {data_tmp_u[o], LOG_NUM_REQS2'(sel_tmp_u[o])};
                end
            end

            wire [NUM_OUTPUTS-1:0][DATAW2-1:0] data_out_u;
            wire [NUM_OUTPUTS-1:0][LOG_NUM_REQS3-1:0] sel_out_u;

            VX_stream_arb #(
                .NUM_INPUTS  (JOIN_INPUTS),
                .NUM_OUTPUTS (NUM_OUTPUTS),
                .DATAW       (DATAW2),
                .ARBITER     (ARBITER),
                .STICKY      (STICKY),
                .MAX_FANOUT  (MAX_FANOUT),
                .HOLD_STALL  (HOLD_STALL),
                .OUT_BUF     (OUT_BUF)
            ) fanout_join_arb (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (valid_tmp),
                .ready_in  (ready_tmp),
                .data_in   (data_tmp),
                .data_out  (data_out_u),
                .sel_out   (sel_out_u),
                .valid_out (valid_out),
                .ready_out (ready_out)
            );

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_data_out
                assign sel_out[o]  = {sel_out_u[o], data_out_u[o][LOG_NUM_REQS2-1:0]};
                assign data_out[o] = data_out_u[o][DATAW2-1:LOG_NUM_REQS2];
            end

        end else begin : g_arbiter

            wire [REQS-1:0]         arb_requests;
            wire                    arb_valid;
            wire [NUM_REQS_W-1:0]   arb_index;
            wire [REQS-1:0]         arb_onehot;
            wire                    arb_ready;

            for (genvar r = 0; r < REQS; ++r) begin : g_requests
                wire [NUM_OUTPUTS-1:0] requests;
                for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_o
                    localparam i = r * NUM_OUTPUTS + o;
                    if (i < NUM_INPUTS) begin : g_req_valid
                        assign requests[o] = valid_in[i];
                    end else begin : g_req_pad
                        assign requests[o] = 1'b0;
                    end
                end
                assign arb_requests[r] = (| requests);
            end

            wire [REQS-1:0] eligible;
            if (HOLD_STALL != 0 && NUM_OUTPUTS == 1 && OUT_BUF == 0) begin : g_stall_lock
                // STICKY tracks accepted grants, not the first stalled offer.
                reg [REQS-1:0] held_r;
                always @(posedge clk) begin
                    if (reset || arb_ready || !arb_valid) begin
                        held_r <= '0;
                    end else begin
                        held_r <= arb_onehot;
                    end
                end
                assign eligible = arb_requests & ((|held_r) ? held_r : '1);
            end else begin : g_no_stall_lock
                assign eligible = arb_requests;
            end

            VX_generic_arbiter #(
                .NUM_REQS (REQS),
                .TYPE     (ARBITER),
                .STICKY   (STICKY)
            ) arbiter (
                .clk          (clk),
                .reset        (reset),
                .requests     (eligible),
                .grant_valid  (arb_valid),
                .grant_index  (arb_index),
                .grant_onehot (arb_onehot),
                .grant_ready  (arb_ready)
            );

            wire [NUM_OUTPUTS-1:0] valid_out_w;
            wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out_w;
            wire [NUM_OUTPUTS-1:0] ready_out_w;

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_data_out_w
                wire [REQS-1:0] valid_in_w;
                wire [REQS-1:0][DATAW-1:0] data_in_w;
                for (genvar r = 0; r < REQS; ++r) begin : g_r
                    localparam i = r * NUM_OUTPUTS + o;
                    if (i < NUM_INPUTS) begin : g_valid
                        assign valid_in_w[r] = valid_in[i];
                        assign data_in_w[r]  = data_in[i];
                    end else begin : g_padding
                        assign valid_in_w[r] = 0;
                        assign data_in_w[r]  = '0;
                    end
                end
                assign valid_out_w[o] = (NUM_OUTPUTS == 1) ? arb_valid : (| (valid_in_w & arb_onehot));
                assign data_out_w[o]  = data_in_w[arb_index];
            end

            for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_ready_in
                localparam o = i % NUM_OUTPUTS;
                localparam r = i / NUM_OUTPUTS;
                assign ready_in[i] = ready_out_w[o] && arb_onehot[r];
            end

            assign arb_ready = (| ready_out_w);

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_out_buf
                VX_elastic_buffer #(
                    .DATAW   (LOG_NUM_REQS + DATAW),
                    .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
                    .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
                    .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
                ) out_buf (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (valid_out_w[o]),
                    .ready_in  (ready_out_w[o]),
                    .data_in   ({arb_index, data_out_w[o]}),
                    .data_out  ({sel_out[o], data_out[o]}),
                    .valid_out (valid_out[o]),
                    .ready_out (ready_out[o])
                );
            end
        end

    end else if (NUM_INPUTS < NUM_OUTPUTS) begin : g_output_select

        // This direction's ratio of outputs to inputs, NUM_REQS here (see g_input_select).
        localparam REQS = `CDIV(NUM_OUTPUTS, NUM_INPUTS);

        // #Inputs < #Outputs

        if (MAX_FANOUT != 0 && (REQS > (MAX_FANOUT + MAX_FANOUT /2))) begin : g_fanout

            localparam NUM_SLICES    = `CDIV(REQS, MAX_FANOUT);
            localparam LOG_NUM_REQS2 = `CLOG2(MAX_FANOUT);
            localparam LOG_NUM_REQS3 = `CLOG2(NUM_SLICES);
            localparam SLICE_STRIDE  = MAX_FANOUT * NUM_INPUTS;
            // a last slice with fewer outputs than inputs takes only the inputs of its outputs
            localparam LAST_INPUTS   = `MIN(NUM_OUTPUTS - (NUM_SLICES - 1) * SLICE_STRIDE, NUM_INPUTS);
            localparam FORK_OUTPUTS  = (NUM_SLICES - 1) * NUM_INPUTS + LAST_INPUTS;

            wire [FORK_OUTPUTS-1:0] valid_tmp;
            wire [FORK_OUTPUTS-1:0][DATAW-1:0] data_tmp;
            wire [FORK_OUTPUTS-1:0] ready_tmp;
            wire [NUM_INPUTS-1:0][LOG_NUM_REQS3-1:0] sel_tmp;

            VX_stream_arb #(
                .NUM_INPUTS  (NUM_INPUTS),
                .NUM_OUTPUTS (FORK_OUTPUTS),
                .DATAW       (DATAW),
                .ARBITER     (ARBITER),
                .STICKY      (STICKY),
                .MAX_FANOUT  (MAX_FANOUT),
                .OUT_BUF     (3)
            ) fanout_fork_arb (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (valid_in),
                .ready_in  (ready_in),
                .data_in   (data_in),
                .data_out  (data_tmp),
                .valid_out (valid_tmp),
                .ready_out (ready_tmp),
                .sel_out   (sel_tmp)
            );

            wire [NUM_SLICES-1:0][NUM_INPUTS-1:0][LOG_NUM_REQS2-1:0] sel_out_w;

            for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slice_arbs

                localparam SLICE_BEGIN = s * SLICE_STRIDE;
                localparam SLICE_END   = `MIN(SLICE_BEGIN + SLICE_STRIDE, NUM_OUTPUTS);
                localparam SLICE_SIZE  = SLICE_END - SLICE_BEGIN;
                localparam SLICE_INPUTS= `MIN(SLICE_SIZE, NUM_INPUTS);
                localparam SLICE_SEL_W = `UP(`CLOG2(`CDIV(SLICE_SIZE, SLICE_INPUTS)));

                wire [SLICE_INPUTS-1:0][SLICE_SEL_W-1:0] sel_out_u;

                VX_stream_arb #(
                    .NUM_INPUTS  (SLICE_INPUTS),
                    .NUM_OUTPUTS (SLICE_SIZE),
                    .DATAW       (DATAW),
                    .ARBITER     (ARBITER),
                    .STICKY      (STICKY),
                    .MAX_FANOUT  (MAX_FANOUT),
                    .OUT_BUF     (OUT_BUF)
                ) fanout_slice_arb (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (valid_tmp[s * NUM_INPUTS +: SLICE_INPUTS]),
                    .ready_in  (ready_tmp[s * NUM_INPUTS +: SLICE_INPUTS]),
                    .data_in   (data_tmp[s * NUM_INPUTS +: SLICE_INPUTS]),
                    .data_out  (data_out[SLICE_END-1: SLICE_BEGIN]),
                    .valid_out (valid_out[SLICE_END-1: SLICE_BEGIN]),
                    .ready_out (ready_out[SLICE_END-1: SLICE_BEGIN]),
                    .sel_out   (sel_out_u)
                );

                // inputs past a narrow last slice are never forked to it
                for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_sel_out_w
                    if (i < SLICE_INPUTS) begin : g_sel
                        assign sel_out_w[s][i] = LOG_NUM_REQS2'(sel_out_u[i]);
                    end else begin : g_pad
                        assign sel_out_w[s][i] = '0;
                    end
                end
            end

            for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_sel_out
                assign sel_out[i] = {sel_tmp[i], sel_out_w[sel_tmp[i]][i]};
            end

        end else begin : g_arbiter

            wire [REQS-1:0]         arb_requests;
            wire                    arb_valid;
            wire [NUM_REQS_W-1:0]   arb_index;
            wire [REQS-1:0]         arb_onehot;
            wire                    arb_ready;

            for (genvar r = 0; r < REQS; ++r) begin : g_requests
                wire [NUM_INPUTS-1:0] requests;
                for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_i
                    localparam o = r * NUM_INPUTS + i;
                    if (o < NUM_OUTPUTS) begin : g_req_ready
                        assign requests[i] = ready_out[o];
                    end else begin : g_req_pad
                        assign requests[i] = 1'b0;
                    end
                end
                assign arb_requests[r] = (| requests);
            end

            VX_generic_arbiter #(
                .NUM_REQS (REQS),
                .TYPE     (ARBITER),
                .STICKY   (STICKY)
            ) arbiter (
                .clk          (clk),
                .reset        (reset),
                .requests     (arb_requests),
                .grant_valid  (arb_valid),
                .grant_index  (arb_index),
                .grant_onehot (arb_onehot),
                .grant_ready  (arb_ready)
            );

            wire [NUM_OUTPUTS-1:0] valid_out_w;
            wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out_w;
            wire [NUM_OUTPUTS-1:0] ready_out_w;

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_data_out_w
                localparam i = o % NUM_INPUTS;
                localparam r = o / NUM_INPUTS;
                assign valid_out_w[o] = valid_in[i] && arb_onehot[r];
                assign data_out_w[o]  = data_in[i];
            end

            for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_ready_in
                wire [REQS-1:0] ready_out_s;
                for (genvar r = 0; r < REQS; ++r) begin : g_r
                    localparam o = r * NUM_INPUTS + i;
                    if (o < NUM_OUTPUTS) begin : g_ready
                        assign ready_out_s[r] = ready_out_w[o];
                    end else begin : g_padding
                        assign ready_out_s[r] = 1'b0;
                    end
                end
                assign ready_in[i] = (NUM_INPUTS == 1) ? arb_valid : (| (ready_out_s & arb_onehot));
            end

            assign arb_ready = (| valid_in);

            for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_out_buf
                VX_elastic_buffer #(
                    .DATAW   (DATAW),
                    .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
                    .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
                    .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
                ) out_buf (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (valid_out_w[o]),
                    .ready_in  (ready_out_w[o]),
                    .data_in   (data_out_w[o]),
                    .data_out  (data_out[o]),
                    .valid_out (valid_out[o]),
                    .ready_out (ready_out[o])
                );
            end

            for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_sel_out
                assign sel_out[i] = arb_index;
            end
        end

    end else begin : g_passthru

        // #Inputs == #Outputs

        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_out_buf
            VX_elastic_buffer #(
                .DATAW   (DATAW),
                .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
                .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
                .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
            ) out_buf (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (valid_in[o]),
                .ready_in  (ready_in[o]),
                .data_in   (data_in[o]),
                .data_out  (data_out[o]),
                .valid_out (valid_out[o]),
                .ready_out (ready_out[o])
            );
            assign sel_out[o] = NUM_REQS_W'(0);
        end
    end

endmodule
`TRACING_ON
