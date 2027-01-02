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

`include "VX_define.vh"

// A ready setup slot can sit behind an active transfer. Prefer a worker
// without one when selecting among the sampled free slots, and rotate among
// the workers equally loaded.
//
// Throughput: with VX_CFG_DXA_PREFER_IDLE the pick is registered, and a pick
// equal to the worker offered a request is dropped for a cycle, so the
// dispatcher takes at most one request every two cycles. The descriptor
// fetch presents one every two cycles at most.

module VX_dxa_dispatch import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter NUM_INPUTS  = 1,
    parameter NUM_OUTPUTS = 1,
    parameter BUFFERED    = 0
) (
    input wire clk,
    input wire reset,
    VX_dxa_worker_req_if.slave  req_in  [NUM_INPUTS],
    input wire [NUM_OUTPUTS-1:0] prefer,
    VX_dxa_worker_req_if.master req_out [NUM_OUTPUTS]
);

    localparam DATAW = $bits(dxa_req_data_t) + $bits(dxa_desc_t);

    wire [NUM_INPUTS-1:0]              valid_in;
    wire [NUM_INPUTS-1:0][DATAW-1:0]   data_in;
    wire [NUM_INPUTS-1:0]              ready_in;
    wire [NUM_OUTPUTS-1:0]             valid_out;
    wire [NUM_OUTPUTS-1:0][DATAW-1:0]  data_out;
    wire [NUM_OUTPUTS-1:0]             ready_raw;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_inputs
        assign valid_in[i]     = req_in[i].valid;
        assign data_in[i]      = {req_in[i].req_data, req_in[i].desc_data};
        assign req_in[i].ready = ready_in[i];
    end

    for (genvar i = 0; i < NUM_OUTPUTS; ++i) begin : g_outputs
        assign req_out[i].valid = valid_out[i];
        assign {req_out[i].req_data, req_out[i].desc_data} = data_out[i];
        `ASSERT_STALL_HOLD(valid_out[i], ready_raw[i], data_out[i])
        assign ready_raw[i] = req_out[i].ready;
    end

    if (`VX_CFG_DXA_PREFER_IDLE != 0) begin : g_prefer
        wire arb_valid, arb_ready, req_valid, req_ready;
        wire [DATAW-1:0] arb_data, req_data;
        VX_stream_arb #(
            .NUM_INPUTS (NUM_INPUTS),
            .DATAW      (DATAW),
            .ARBITER    ("R"),
            .HOLD_STALL (1)
        ) input_arb (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (valid_in),
            .data_in   (data_in),
            .ready_in  (ready_in),
            .valid_out (arb_valid),
            .data_out  (arb_data),
            .ready_out (arb_ready),
            `UNUSED_PIN (sel_out)
        );

        VX_elastic_buffer #(
            .DATAW (DATAW),
            .SIZE  (BUFFERED)
        ) fifo_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (arb_valid),
            .data_in   (arb_data),
            .ready_in  (arb_ready),
            .valid_out (req_valid),
            .data_out  (req_data),
            .ready_out (req_ready)
        );

        // Setup accepts only one job before going busy. Do not count the
        // slot consumed on this edge in the next availability snapshot.
        //
        // The worker a request goes to is picked a cycle ahead, from
        // registered levels only, and held in picked_r: the least loaded (an
        // idle worker, else one whose transfer is running), equally loaded
        // workers taking turns from the last one that took a request. A pick
        // that is the worker offered a request this cycle is dropped for a
        // cycle (the next snapshot no longer counts that slot); the
        // descriptor fetch presents a request every other cycle at most, so
        // the gap costs nothing. Picked from the slots free two cycles back
        // and not offered since, the worker is always ready when offered.
        reg [NUM_OUTPUTS-1:0] available_r, prefer_r, held_r, picked_r, upper_r;
        wire [NUM_OUTPUTS-1:0] preferred = available_r & prefer_r;
        wire [NUM_OUTPUTS-1:0] pool = (|preferred) ? preferred : available_r;
        wire [NUM_OUTPUTS-1:0] pool_upper = pool & upper_r;
        wire [NUM_OUTPUTS-1:0] first_upper, first_any;
        VX_priority_encoder #(
            .N (NUM_OUTPUTS)
        ) upper_sel (
            .data_in    (pool_upper),
            .onehot_out (first_upper),
            `UNUSED_PIN (index_out),
            `UNUSED_PIN (valid_out)
        );
        VX_priority_encoder #(
            .N (NUM_OUTPUTS)
        ) any_sel (
            .data_in    (pool),
            .onehot_out (first_any),
            `UNUSED_PIN (index_out),
            `UNUSED_PIN (valid_out)
        );
        wire [NUM_OUTPUTS-1:0] pick_next = (|pool_upper) ? first_upper : first_any;

        wire [NUM_OUTPUTS-1:0] selected = (|held_r) ? held_r : picked_r;
        assign valid_out = {NUM_OUTPUTS{req_valid}} & selected;
        assign data_out = {NUM_OUTPUTS{req_data}};
        assign req_ready = |(selected & ready_raw);
        wire pick_taken = req_valid && ~(|held_r) && (|(picked_r & ready_raw));

        always @(posedge clk) begin
            if (reset) begin
                available_r <= '1;
                prefer_r    <= '1;
                held_r      <= '0;
                picked_r    <= '0;
                upper_r     <= '0; // as if the last worker took the last request
            end else begin
                available_r <= ready_raw & ~valid_out;
                prefer_r    <= prefer;
                held_r      <= valid_out & ~ready_raw;
                picked_r    <= pick_next & ~valid_out;
                if (pick_taken) begin
                    // the workers above the one that took it
                    upper_r <= ~(picked_r | (picked_r - NUM_OUTPUTS'(1)));
                end
            end
        end

        // The pick comes from slots free two cycles back and not offered
        // since, and a slot goes busy only by taking a request.
        `RUNTIME_ASSERT(~(|(valid_out & ~ready_raw)),
            ("%t: dispatcher offered a request to a busy setup slot", $time))
    end else begin : g_first_ready
        `UNUSED_VAR (prefer)
        VX_stream_dispatch #(
            .NUM_INPUTS  (NUM_INPUTS),
            .NUM_OUTPUTS (NUM_OUTPUTS),
            .DATAW       (DATAW),
            .ARBITER     ("R"),
            .BUFFERED    (BUFFERED)
        ) dispatch (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (valid_in),
            .data_in   (data_in),
            .ready_in  (ready_in),
            .valid_out (valid_out),
            .data_out  (data_out),
            .ready_out (ready_raw)
        );
    end

endmodule
