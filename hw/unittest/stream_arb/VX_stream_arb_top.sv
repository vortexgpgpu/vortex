// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_platform.vh"

// VX_stream_arb shapes under test, each in its own self-checking harness.
// Over 1.5x MAX_FANOUT requests an arbiter becomes a tree of slices; the
// shapes cover full slices, a last slice of one input or output, one smaller
// than the other side, one not a whole number of rows, and a join that is a
// tree itself. The last four shapes set FAIR_EPOCH 4: three with up to 12 rows
// take the bound, and 27 inputs on 2 outputs (14 rows) stays a tree; eight
// more harnesses check that no input waits more than 2 * 4 + rows * period
// cycles behind an output that is ready in some cycles of each period.
module VX_stream_arb_top #(
    parameter NUM_CFGS = 25,
    parameter NUM_STARVE = 8
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        drain,
    output wire        idle,
    output wire [NUM_CFGS+NUM_STARVE-1:0] busy,
    output wire [31:0] delivered,
    output wire [31:0] errors
);
    //                                            input select                                    | output select              | flat        | fair epoch
    localparam int CFG_NI [NUM_CFGS] = '{64, 17, 65, 13, 19, 34, 36, 40, 26, 27, 129, 200,          1,  4,  2,  1,  4,         5, 8, 3, 1,   34, 24, 5, 27};
    localparam int CFG_NO [NUM_CFGS] = '{ 1,  1,  1,  1,  1,  4,  4,  4,  2,  2,   1,   1,         17, 34, 27, 64, 32,         2, 8, 5, 1,    4,  2, 2,  2};
    localparam int CFG_MF [NUM_CFGS] = '{ 8,  8,  8,  8,  8,  4,  4,  4,  4,  4,   8,   4,          8,  4,  4,  8,  8,         8, 8, 8, 8,    8,  8, 8,  4};
    localparam int CFG_FE [NUM_CFGS] = '{ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,          0,  0,  0,  0,  0,         0, 0, 0, 0,    4,  4, 4,  4};
    // two rows, output 1 ready every other cycle; three rows (r, r2, r3),
    // output 1 ready one or two cycles of three
    localparam int STV_NI [NUM_STARVE] = '{4, 4, 6, 6, 6, 6, 6, 6};
    localparam int STV_PD [NUM_STARVE] = '{2, 2, 3, 3, 3, 3, 3, 3};
    localparam int STV_RD [NUM_STARVE] = '{1, 2, 1, 2, 4, 3, 5, 6};
`ifdef STREAM_ARB_ROW_GRANT
    localparam STARVE_EPOCH = 0;   // shows the starvation the harnesses catch
`else
    localparam STARVE_EPOCH = 4;
`endif

    wire [NUM_CFGS+NUM_STARVE-1:0]       idle_w;
    wire [NUM_CFGS+NUM_STARVE-1:0][31:0] delivered_w;
    wire [NUM_CFGS+NUM_STARVE-1:0][31:0] errors_w;

    for (genvar c = 0; c < NUM_CFGS; ++c) begin : g_cfgs
        VX_stream_arb_tb #(
            .NUM_INPUTS  (CFG_NI[c]),
            .NUM_OUTPUTS (CFG_NO[c]),
            .MAX_FANOUT  (CFG_MF[c]),
            .FAIR_EPOCH  (CFG_FE[c]),
            .SEED        (c + 1)
        ) tb (
            .clk       (clk),
            .reset     (reset),
            .drain     (drain),
            .idle      (idle_w[c]),
            .delivered (delivered_w[c]),
            .errors    (errors_w[c])
        );
    end

    for (genvar p = 0; p < NUM_STARVE; ++p) begin : g_starve
        VX_stream_arb_starve_tb #(
            .NUM_INPUTS (STV_NI[p]),
            .PERIOD     (STV_PD[p]),
            .READY      (STV_RD[p]),
            .FAIR_EPOCH (STARVE_EPOCH)
        ) tb (
            .clk       (clk),
            .reset     (reset),
            .drain     (drain),
            .idle      (idle_w[NUM_CFGS + p]),
            .delivered (delivered_w[NUM_CFGS + p]),
            .errors    (errors_w[NUM_CFGS + p])
        );
    end

    logic [31:0] delivered_s, errors_s;

    always_comb begin
        delivered_s = '0;
        errors_s    = '0;
        for (integer c = 0; c < NUM_CFGS + NUM_STARVE; ++c) begin
            delivered_s = delivered_s + delivered_w[c];
            errors_s    = errors_s + errors_w[c];
        end
    end

    assign idle      = (& idle_w);
    assign busy      = ~idle_w;
    assign delivered = delivered_s;
    assign errors    = errors_s;

endmodule
