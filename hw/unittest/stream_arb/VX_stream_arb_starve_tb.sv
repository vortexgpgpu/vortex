// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_platform.vh"

// Always-valid inputs onto two outputs, one row of two inputs per output turn:
// output 0 is always ready, so the row grant moves every cycle, and output 1
// is ready in the cycles whose bit of READY (cycle mod PERIOD) is set. Each
// input may wait at most 2 * EPOCH + NUM_REQS * PERIOD cycles: two epochs, then
// its turn among the owed rows of an output ready once a PERIOD. A row grant
// alone (FAIR_EPOCH 0) passes over one input of output 1 without end under
// these patterns.
module VX_stream_arb_starve_tb #(
    parameter NUM_INPUTS = 4,
    parameter PERIOD     = 2,
    parameter READY      = 1,
    parameter EPOCH      = 4,
    parameter FAIR_EPOCH = EPOCH
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        drain,
    output wire        idle,
    output wire [31:0] delivered,
    output wire [31:0] errors
);
    localparam NUM_OUTPUTS = 2;
    localparam NUM_REQS    = NUM_INPUTS / NUM_OUTPUTS;
    localparam DATAW       = 3;
    localparam BOUND       = 2 * EPOCH + NUM_REQS * PERIOD;

    reg  [31:0] cycle;

    // an input holds its request until taken, and stops once taken in a drain
    reg  [NUM_INPUTS-1:0]             done_r;
    wire [NUM_INPUTS-1:0]             valid_in = ~done_r;
    wire [NUM_INPUTS-1:0][DATAW-1:0]  data_in;
    wire [NUM_INPUTS-1:0]             ready_in;
    wire [NUM_OUTPUTS-1:0]            valid_out;
    wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out;
    wire [NUM_OUTPUTS-1:0]            ready_out;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_data_in
        assign data_in[i] = DATAW'(i);
    end

    wire [31:0] phase = cycle % PERIOD;
    assign ready_out[0] = 1'b1;
    assign ready_out[1] = 1'(READY >> phase);

    VX_stream_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (NUM_OUTPUTS),
        .DATAW       (DATAW),
        .ARBITER     ("R"),
        .FAIR_EPOCH  (FAIR_EPOCH),
        .OUT_BUF     (0)
    ) dut (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (valid_in),
        .data_in   (data_in),
        .ready_in  (ready_in),
        .valid_out (valid_out),
        .data_out  (data_out),
        .ready_out (ready_out),
        `UNUSED_PIN (sel_out)
    );
    `UNUSED_VAR (data_out)
    `UNUSED_VAR (valid_out)

    // cycles an input has held a request without being taken
    reg [NUM_INPUTS-1:0][31:0] waited, recv_cnt;
    reg [31:0] errors_r;

    always @(posedge clk) begin
        if (reset) begin
            cycle    <= '0;
            done_r   <= '0;
            waited   <= '0;
            recv_cnt <= '0;
            errors_r <= '0;
        end else begin
            cycle <= cycle + 1;
            for (integer i = 0; i < NUM_INPUTS; ++i) begin
                if (valid_in[i] && ready_in[i]) begin
                    done_r[i]   <= drain;
                    waited[i]   <= '0;
                    recv_cnt[i] <= recv_cnt[i] + 1;
                end else if (valid_in[i]) begin
                    waited[i] <= waited[i] + 1;
                    if (waited[i] == BOUND) begin
                        errors_r <= errors_r + 1;
                        $display("cycle %0d: stream_arb %0dx2 (fair epoch %0d, ready %0d of %0d): input %0d waited %0d cycles",
                                 cycle, NUM_INPUTS, FAIR_EPOCH, READY, PERIOD, i, BOUND + 1);
                    end
                end
            end
        end
    end

    logic [31:0] delivered_w;
    logic idle_w;

    always_comb begin
        delivered_w = '0;
        idle_w = drain && (& done_r);
        for (integer i = 0; i < NUM_INPUTS; ++i) begin
            delivered_w = delivered_w + recv_cnt[i];
        end
    end

    assign idle      = idle_w;
    assign delivered = delivered_w;
    assign errors    = errors_r;

endmodule
