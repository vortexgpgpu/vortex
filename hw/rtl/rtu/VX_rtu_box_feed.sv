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

// Node-wide box feed. The pass that dispatches an internal node hands the
// whole node (its child boxes and the ray terms) to the feed lane, and the
// context parks on its collection; a procedural leaf's box is a one-box job.
// The lane drives its box PE, one child per cycle, so a node's results all
// come back in child order. A job enters the lane's queue, and the lane takes
// the head the cycle after, as it frees.
//
// The children's far bound is taken in two halves (rtu_prune_a, rtu_prune_b):
// the first off the queue's head as the lane takes it, the second into the PE.
// Its inputs ride a queue of their own whose head is a register (OUT_REG), so
// rtu_prune_a starts at a flip-flop rather than behind the head's read mux.
module VX_rtu_box_feed import VX_rtu_pkg::*; #(
    parameter DEPTH    = 4,
    parameter COLL_IDW = 4,
    parameter NODE_W   = RTU_NODE_W
) (
    input  wire                         clk,
    input  wire                         reset,

    // a job: a node's children, or one raw (procedural) box
    input  wire                         push,
    input  wire [COLL_IDW-1:0]          push_coll,
    input  wire [RTU_CHILD_BITS-1:0]    push_last,     // index of the last box
    input  wire                         push_raw,
    input  rtu_node_t                   push_node,
    input  wire [2:0][31:0]             push_raw_min,
    input  wire [2:0][31:0]             push_raw_max,
    input  wire [2:0][31:0]             push_ro,
    input  wire [2:0][31:0]             push_inv_d,
    input  wire [31:0]                  push_t_min,
    // the far bound's inputs (see rtu_prune_a); pb_raw takes best as it is
    input  wire                         push_pb_raw,
    input  wire [31:0]                  push_yld_t,
    input  wire [31:0]                  push_best_t,
    input  wire [8:0]                   push_box_s,
    // the queue is full: a push must wait
    output wire                         full,

    // the box feed
    output wire                         feed_valid,
    output wire [COLL_IDW-1:0]          feed_coll,
    output wire [31:0]                  feed_child_off,
    output wire                         feed_raw,
    output wire [2:0][31:0]             feed_origin,
    output wire [2:0][7:0]              feed_exp,
    output wire [2:0][7:0]              feed_qmin,
    output wire [2:0][7:0]              feed_qmax,
    output wire [2:0][31:0]             feed_raw_min,
    output wire [2:0][31:0]             feed_raw_max,
    output wire [2:0][31:0]             feed_ro,
    output wire [2:0][31:0]             feed_inv_d,
    output wire [31:0]                  feed_t_min,
    output wire [31:0]                  feed_t_max
);
    localparam IDXW = `LOG2UP(NODE_W);

    typedef struct packed {
        logic [COLL_IDW-1:0]       coll;
        logic [RTU_CHILD_BITS-1:0] last;
        logic                      raw;
        rtu_node_t                 node;
        logic [2:0][31:0]          raw_min;
        logic [2:0][31:0]          raw_max;
        logic [2:0][31:0]          ro;
        logic [2:0][31:0]          inv_d;
        logic [31:0]               t_min;
    } job_t;

    // the far bound's inputs
    typedef struct packed {
        logic                      raw;
        logic [31:0]               yld_t;
        logic [31:0]               best_t;
        logic [8:0]                box_s;
    } pb_in_t;

    job_t push_job;
    assign push_job.coll    = push_coll;
    assign push_job.last    = push_last;
    assign push_job.raw     = push_raw;
    assign push_job.node    = push_node;
    assign push_job.raw_min = push_raw_min;
    assign push_job.raw_max = push_raw_max;
    assign push_job.ro      = push_ro;
    assign push_job.inv_d   = push_inv_d;
    assign push_job.t_min   = push_t_min;

    pb_in_t push_pb;
    assign push_pb.raw    = push_pb_raw;
    assign push_pb.yld_t  = push_yld_t;
    assign push_pb.best_t = push_best_t;
    assign push_pb.box_s  = push_box_s;

    reg              busy;
    reg [IDXW-1:0]   idx;
    job_t            job;
    rtu_pb_a_t       pb_a;

    // the lane frees as it feeds its last box
    wire ends   = busy && (RTU_CHILD_BITS'(idx) == job.last);
    wire free_n = ~busy || ends;

    wire  q_empty, q_full;
    job_t q_dout;
    wire  take_q = free_n && ~q_empty;
    VX_fifo_queue #(
        .DATAW  ($bits(job_t)),
        .DEPTH  (DEPTH),
        .LUTRAM (1)
    ) queue (
        .clk      (clk),
        .reset    (reset),
        .push     (push),
        .pop      (take_q),
        .data_in  (push_job),
        .data_out (q_dout),
        .empty    (q_empty),
        .full     (q_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    `RUNTIME_ASSERT(~(push && q_full), ("%t: rtu box feed queue overflow", $time))

    // pushed and taken with the job, so its head is always the job's
    pb_in_t q_pb;
    VX_fifo_queue #(
        .DATAW   ($bits(pb_in_t)),
        .DEPTH   (DEPTH),
        .OUT_REG (1),
        .LUTRAM  (1)
    ) pb_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (push),
        .pop      (take_q),
        .data_in  (push_pb),
        .data_out (q_pb),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    assign full = q_full;

    always_ff @(posedge clk) begin
        if (reset) begin
            busy <= 1'b0;
        end else if (take_q) begin
            busy <= 1'b1;
        end else if (ends) begin
            busy <= 1'b0;
        end
        if (take_q) begin
            job  <= q_dout;
            idx  <= '0;
            pb_a <= rtu_prune_a(q_pb.raw, q_pb.yld_t, q_pb.best_t, q_pb.box_s);
        end else if (busy) begin
            idx <= idx + IDXW'(1);
        end
    end

    assign feed_valid     = busy;
    assign feed_coll      = job.coll;
    assign feed_raw       = job.raw;
    assign feed_child_off = job.raw ? 32'd0 : job.node.child_off[idx];
    assign feed_origin    = job.node.origin;
    assign feed_exp       = job.node.exp;
    assign feed_qmin      = job.node.qmin[idx];
    assign feed_qmax      = job.node.qmax[idx];
    assign feed_raw_min   = job.raw_min;
    assign feed_raw_max   = job.raw_max;
    assign feed_ro        = job.ro;
    assign feed_inv_d     = job.inv_d;
    assign feed_t_min     = job.t_min;
    assign feed_t_max     = rtu_prune_b(pb_a);
    `UNUSED_VAR (job.node.n_children)

endmodule
