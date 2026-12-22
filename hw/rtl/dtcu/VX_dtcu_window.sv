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

// DTCU request window: the operand lines (A, B, C) that are requested and not
// yet written into the engine's buffers.
//
// An entry is allocated when its line request is handed to the memory port
// arbiter, and its number travels in the request tag. Every entry owns a
// 64-byte line buffer, so a response is always taken in the cycle it arrives:
// the engine never stalls the response path it shares with other requesters.
// An arrived line then waits for its writer, the operand writer for A and B
// lines and the accumulator writer for C lines, each served in arrival order.
// The entry is free again once the writer has written the last word.
//
// The line buffers are registers, not a RAM: with two memory ports two lines
// can arrive in one cycle, and the two writers read different entries at the
// same time. Entries are told apart by their number only; two entries may hold
// the same line address (two streams of one kick that share a line).

module VX_dtcu_window import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter HAS_D_PORT = 1 // C lines return on a second response port
) (
    input wire clk,
    input wire reset,

    // line offered by the address generator
    input  wire                    ag_valid,
    output wire                    ag_ready,
    input  wire [DTCU_LINE_AW-1:0] ag_line,
    input  dtcu_lmeta_t            ag_meta,

    // hold all issues
    input wire                     ld_gate,

    // line read request to the memory port arbiter
    output wire                    lr_valid,
    input  wire                    lr_ready,
    output wire [DTCU_LINE_AW-1:0] lr_line,
    output wire [DTCU_TAG_W-1:0]   lr_tag,

    // line responses: read port
    input wire                       lrsp0_valid,
    input wire [DTCU_SLOT_BITS-1:0]  lrsp0_slot,
    input wire [DTCU_LINE_DATAW-1:0] lrsp0_data,

    // line responses: D port
    input wire                       lrsp1_valid,
    input wire [DTCU_SLOT_BITS-1:0]  lrsp1_slot,
    input wire [DTCU_LINE_DATAW-1:0] lrsp1_data,

    // oldest arrived A or B line, to the operand writer
    output wire                       opl_valid,
    output dtcu_lmeta_t               opl_meta,
    output wire [DTCU_LINE_DATAW-1:0] opl_data,
    input  wire                       opl_done, // its last word is written in this cycle

    // oldest arrived C line, to the accumulator writer
    output wire                       acl_valid,
    output dtcu_lmeta_t               acl_meta,
    output wire [DTCU_LINE_DATAW-1:0] acl_data,
    input  wire                       acl_done,

    // status
    output wire win_empty,   // no entry in use
    output wire op_below_cap // fewer than DTCU_FILL_OP_CAP entries hold A or B lines
);
    localparam NUM_SLOTS = DTCU_WINDOW;
    localparam SLOT_W    = DTCU_SLOT_BITS;
    localparam CNT_W     = SLOT_W + 1;

    `STATIC_ASSERT (NUM_SLOTS == (1 << SLOT_W), ("the slot field of the tag must cover the window"))

    reg [NUM_SLOTS-1:0]       busy_r; // entry in use
    dtcu_lmeta_t              meta_r [NUM_SLOTS];
    reg [DTCU_LINE_DATAW-1:0] line_r [NUM_SLOTS];

    ///////////////////////////////////////////////////////////////////////////
    // Allocation: the lowest free entry

    wire [SLOT_W-1:0] free_slot;
    wire              have_free;

    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) free_sel (
        .data_in   (~busy_r),
        .index_out (free_slot),
        .valid_out (have_free),
        `UNUSED_PIN (onehot_out)
    );

    wire issue_en = have_free && ~ld_gate;

    assign lr_valid = ag_valid && issue_en;
    assign ag_ready = lr_ready && issue_en;
    assign lr_line  = ag_line;
    assign lr_tag   = {ag_meta.kind, free_slot};

    wire alloc    = ag_valid && ag_ready;
    wire alloc_op = alloc && (ag_meta.kind != DTCU_KIND_BITS'(DTCU_KIND_C));

    `RUNTIME_ASSERT (~alloc || (ag_meta.kind != DTCU_KIND_BITS'(DTCU_KIND_X)),
        ("%t: window: line request without an operand kind", $time))

    ///////////////////////////////////////////////////////////////////////////
    // Arrival: the line goes into its entry's buffer and the entry number into
    // the queue of its writer. A queue gets at most one line per cycle: with
    // two ports the read port returns only A and B lines and the D port only
    // C lines.

    wire              opq_push, acq_push;
    wire [SLOT_W-1:0] acq_din;

    if (HAS_D_PORT != 0) begin : g_d_port
        assign opq_push = lrsp0_valid;
        assign acq_push = lrsp1_valid;
        assign acq_din  = lrsp1_slot;
    end else begin : g_no_d_port
        wire rsp0_is_c = (meta_r[lrsp0_slot].kind == DTCU_KIND_BITS'(DTCU_KIND_C));
        assign opq_push = lrsp0_valid && ~rsp0_is_c;
        assign acq_push = lrsp0_valid && rsp0_is_c;
        assign acq_din  = lrsp0_slot;
        `UNUSED_VAR ({lrsp1_valid, lrsp1_slot, lrsp1_data})
    end

    always @(posedge clk) begin
        if (alloc) begin
            meta_r[free_slot] <= ag_meta;
        end
        if (lrsp0_valid) begin
            line_r[lrsp0_slot] <= lrsp0_data;
        end
        if ((HAS_D_PORT != 0) && lrsp1_valid) begin
            line_r[lrsp1_slot] <= lrsp1_data;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Writer queues: entry numbers in arrival order

    wire [SLOT_W-1:0] opq_slot, acq_slot;
    wire              opq_empty, acq_empty;

    VX_fifo_queue #(
        .DATAW  (SLOT_W),
        .DEPTH  (NUM_SLOTS),
        .LUTRAM (1)
    ) op_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (opq_push),
        .pop      (opl_done),
        .data_in  (lrsp0_slot),
        .data_out (opq_slot),
        .empty    (opq_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    VX_fifo_queue #(
        .DATAW  (SLOT_W),
        .DEPTH  (NUM_SLOTS),
        .LUTRAM (1)
    ) acc_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (acq_push),
        .pop      (acl_done),
        .data_in  (acq_din),
        .data_out (acq_slot),
        .empty    (acq_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign opl_valid = ~opq_empty;
    assign opl_meta  = meta_r[opq_slot];
    assign opl_data  = line_r[opq_slot];

    assign acl_valid = ~acq_empty;
    assign acl_meta  = meta_r[acq_slot];
    assign acl_data  = line_r[acq_slot];

    `RUNTIME_ASSERT (~opl_done || opl_valid, ("%t: window: operand line done without a line", $time))
    `RUNTIME_ASSERT (~acl_done || acl_valid, ("%t: window: accumulator line done without a line", $time))

    wire [NUM_SLOTS-1:0] free_mask = (opl_done ? (NUM_SLOTS'(1) << opq_slot) : '0)
                                   | (acl_done ? (NUM_SLOTS'(1) << acq_slot) : '0);

`ifdef SIMULATION
    // A response must belong to an entry that still waits for its line, and
    // with two ports it must come on the port of its kind.
    reg [NUM_SLOTS-1:0] arrived_r; // the entry's line is in its buffer

    wire [NUM_SLOTS-1:0] rsp0_mask = lrsp0_valid ? (NUM_SLOTS'(1) << lrsp0_slot) : '0;
    wire [NUM_SLOTS-1:0] rsp1_mask = ((HAS_D_PORT != 0) && lrsp1_valid) ? (NUM_SLOTS'(1) << lrsp1_slot) : '0;

    always @(posedge clk) begin
        if (reset) begin
            arrived_r <= '0;
        end else begin
            arrived_r <= (arrived_r | rsp0_mask | rsp1_mask) & ~free_mask;
        end
    end

    `RUNTIME_ASSERT (~lrsp0_valid || (busy_r[lrsp0_slot] && ~arrived_r[lrsp0_slot]),
        ("%t: window: read port response for entry %0d, which waits for no line", $time, lrsp0_slot))

    if (HAS_D_PORT != 0) begin : g_d_port_check
        `RUNTIME_ASSERT (~lrsp1_valid || (busy_r[lrsp1_slot] && ~arrived_r[lrsp1_slot]),
            ("%t: window: D port response for entry %0d, which waits for no line", $time, lrsp1_slot))
        `RUNTIME_ASSERT (~lrsp0_valid || (meta_r[lrsp0_slot].kind != DTCU_KIND_BITS'(DTCU_KIND_C)),
            ("%t: window: C line on the read port (entry %0d)", $time, lrsp0_slot))
        `RUNTIME_ASSERT (~lrsp1_valid || (meta_r[lrsp1_slot].kind == DTCU_KIND_BITS'(DTCU_KIND_C)),
            ("%t: window: A or B line on the D port (entry %0d)", $time, lrsp1_slot))
    end
`endif

    ///////////////////////////////////////////////////////////////////////////
    // Occupancy. An entry freed at a clock edge can be allocated again in the
    // next cycle. The two status outputs are registered: they describe the
    // window after all transfers of the previous cycle.

    wire [NUM_SLOTS-1:0] alloc_mask = alloc ? (NUM_SLOTS'(1) << free_slot) : '0;
    wire [NUM_SLOTS-1:0] busy_n     = (busy_r | alloc_mask) & ~free_mask;

    reg [CNT_W-1:0] op_cnt_r; // entries that hold A or B lines
    wire [CNT_W-1:0] op_cnt_n = op_cnt_r + CNT_W'(alloc_op) - CNT_W'(opl_done);

    reg win_empty_r;
    reg op_below_cap_r;

    always @(posedge clk) begin
        if (reset) begin
            busy_r         <= '0;
            op_cnt_r       <= '0;
            win_empty_r    <= 1;
            op_below_cap_r <= 1;
        end else begin
            busy_r         <= busy_n;
            op_cnt_r       <= op_cnt_n;
            win_empty_r    <= (busy_n == '0);
            op_below_cap_r <= (op_cnt_n < CNT_W'(DTCU_FILL_OP_CAP));
        end
    end

    assign win_empty    = win_empty_r;
    assign op_below_cap = op_below_cap_r;

endmodule
