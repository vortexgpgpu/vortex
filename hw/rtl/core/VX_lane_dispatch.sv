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

module VX_lane_dispatch import VX_gpu_pkg::*; #(
    parameter BLOCK_SIZE = 1,
    parameter NUM_LANES  = 1,
    parameter OUT_BUF    = 0,
    // dispatch ports served, starting at issue slice port_base
    parameter NUM_PORTS  = `VX_CFG_ISSUE_WIDTH,
    // SHFL: a lane's rs1 is read from the source lane its rs2 names
    parameter SHFL       = 0
) (
    input  wire             clk,
    input  wire             reset,

    input  wire [ISSUE_ISW_W-1:0] port_base,

    // inputs
    VX_dispatch_if.slave    dispatch_if [NUM_PORTS],

    // outputs
    VX_execute_if.master    execute_if [BLOCK_SIZE]
);
    `STATIC_ASSERT (`IS_DIVISBLE(NUM_PORTS, BLOCK_SIZE), ("invalid parameter"))
    `STATIC_ASSERT (`IS_DIVISBLE(`VX_CFG_SIMD_WIDTH, NUM_LANES), ("invalid parameter"))
    // a batched dispatch derives the issue slot from the batch index alone
    `STATIC_ASSERT ((NUM_PORTS == `VX_CFG_ISSUE_WIDTH) || (BLOCK_SIZE == NUM_PORTS), ("invalid parameter"))

    typedef execute_if[0].data_t pe_execute_t;
    localparam IN_DATAW     = $bits(dispatch_t);
    localparam OUT_DATAW    = $bits(pe_execute_t);

    localparam BLOCK_SIZE_W = `LOG2UP(BLOCK_SIZE);
    localparam NUM_PACKETS  = `VX_CFG_SIMD_WIDTH / NUM_LANES;
    localparam LPID_BITS    = `CLOG2(NUM_PACKETS);
    localparam LPID_WIDTH   = `UP(LPID_BITS);
    localparam GPID_BITS    = `CLOG2(`VX_CFG_NUM_THREADS / NUM_LANES);
    localparam GPID_WIDTH   = `UP(GPID_BITS);
    localparam BATCH_COUNT  = NUM_PORTS / BLOCK_SIZE;
    localparam BATCH_COUNT_W= `LOG2UP(BATCH_COUNT);
    localparam ISSUE_W      = `LOG2UP(NUM_PORTS);

    localparam DATA_IN_TMASK_OFF = IN_DATAW - (UUID_WIDTH + ISSUE_WIS_W + NCTA_WIDTH + SIMD_IDX_W + `VX_CFG_SIMD_WIDTH);
    localparam DATA_IN_OPDS_OFF = 1 + 1;
    // the instruction's fields between its thread mask and its operands
    localparam OPS_W = DATA_IN_TMASK_OFF - (DATA_IN_OPDS_OFF + NUM_SRC_OPDS * `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN);

    typedef struct packed {
        logic [2:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] rsdata;
        logic [NUM_LANES-1:0] tmask;
    } packet_t;

    wire [NUM_PORTS-1:0] dispatch_valid;
    wire [NUM_PORTS-1:0][IN_DATAW-1:0] dispatch_data;
    wire [NUM_PORTS-1:0] dispatch_ready;

    for (genvar i = 0; i < NUM_PORTS; ++i) begin : g_dispatch_data
        assign dispatch_valid[i] = dispatch_if[i].valid;
        assign dispatch_data[i] = dispatch_if[i].data;
        assign dispatch_if[i].ready = dispatch_ready[i];
    end

    wire [BLOCK_SIZE-1:0][NUM_LANES-1:0] block_tmask;
    wire [BLOCK_SIZE-1:0][2:0][NUM_LANES-1:0][`VX_CFG_XLEN-1:0] block_rsdata;
    wire [BLOCK_SIZE-1:0][LPID_WIDTH-1:0] block_pid;
    wire [BLOCK_SIZE-1:0] block_sop;
    wire [BLOCK_SIZE-1:0] block_eop;
    wire [BLOCK_SIZE-1:0] block_done;
    // the block's instruction leaves its dispatch queue
    wire [BLOCK_SIZE-1:0] block_release;

    wire batch_done = (& block_done);

    // An instruction reaches a block as one dispatch per SIMD slice (sop..eop),
    // and they must arrive back to back: the LSU tracks one open instruction
    // per block. The batch may move to another issue slot only once none of
    // its blocks is inside an instruction.
    wire [BLOCK_SIZE-1:0] block_fire_last;
    wire [BLOCK_SIZE-1:0] block_dispatch_eop;
    wire batch_open;
    if ((BATCH_COUNT != 1) && (SIMD_COUNT != 1)) begin : g_batch_lock
        reg [BLOCK_SIZE-1:0] open_r;
        wire [BLOCK_SIZE-1:0] open_n;
        for (genvar i = 0; i < BLOCK_SIZE; ++i) begin : g_open_n
            assign open_n[i] = block_fire_last[i] ? ~block_dispatch_eop[i] : open_r[i];
        end
        always @(posedge clk) begin
            if (reset) begin
                open_r <= '0;
            end else begin
                open_r <= open_n;
            end
        end
        assign batch_open = (| open_n);
    end else begin : g_no_batch_lock
        assign batch_open = 1'b0;
        `UNUSED_VAR ({block_fire_last, block_dispatch_eop})
    end
    wire batch_switch = batch_done && ~batch_open;

    // batch select logic

    logic [BATCH_COUNT_W-1:0] batch_idx;

    if (BATCH_COUNT != 1) begin : g_batch_idx
        wire [BATCH_COUNT_W-1:0] batch_idx_n;
        wire [BATCH_COUNT-1:0] valid_batches;
        for (genvar i = 0; i < BATCH_COUNT; ++i) begin : g_valid_batches
            assign valid_batches[i] = | dispatch_valid[i * BLOCK_SIZE +: BLOCK_SIZE];
        end

        wire batch_valid_n;

        // Round-robin from the last granted batch: no issue slice is favored,
        // so a warp's dispatch latency does not depend on its slice.
        VX_generic_arbiter #(
            .NUM_REQS    (BATCH_COUNT),
            .TYPE        ("R")
        ) batch_sel (
            .clk          (clk),
            .reset        (reset),
            .requests     (valid_batches),
            .grant_index  (batch_idx_n),
            `UNUSED_PIN (grant_onehot),
            .grant_valid  (batch_valid_n),
            .grant_ready  (batch_switch)
        );

        // the arbiter's state: the last granted batch
        always @(posedge clk) begin
            if (reset) begin
                batch_idx <= BATCH_COUNT_W'(BATCH_COUNT-1);
            end else if (batch_switch && batch_valid_n) begin
                batch_idx <= batch_idx_n;
            end
        end
    end else begin : g_batch_idx_0
        assign batch_idx = 0;
        `UNUSED_VAR (batch_switch)
    end

    if (BATCH_COUNT != 1) begin : g_no_port_base
        `UNUSED_VAR (port_base)
    end

    wire [BLOCK_SIZE-1:0][ISSUE_W-1:0] issue_indices;
    for (genvar block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin : g_issue_indices
        assign issue_indices[block_idx] = ISSUE_W'(batch_idx * BLOCK_SIZE) + ISSUE_W'(block_idx);
    end

    for (genvar block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin : g_blocks

        wire [ISSUE_W-1:0] issue_idx = issue_indices[block_idx];
        wire [ISSUE_WIS_W-1:0] dispatch_wis    = dispatch_data[issue_idx][DATA_IN_TMASK_OFF + `VX_CFG_SIMD_WIDTH + SIMD_IDX_W + NCTA_WIDTH +: ISSUE_WIS_W];
        wire [NCTA_WIDTH-1:0]  dispatch_cta_id = dispatch_data[issue_idx][DATA_IN_TMASK_OFF + `VX_CFG_SIMD_WIDTH + SIMD_IDX_W +: NCTA_WIDTH];
        wire [SIMD_IDX_W-1:0]  dispatch_sid    = dispatch_data[issue_idx][DATA_IN_TMASK_OFF + `VX_CFG_SIMD_WIDTH +: SIMD_IDX_W];
        wire dispatch_sop = dispatch_data[issue_idx][1];
        wire dispatch_eop = dispatch_data[issue_idx][0];
        assign block_dispatch_eop[block_idx] = dispatch_eop;

        wire [`VX_CFG_SIMD_WIDTH-1:0] dispatch_tmask;
        wire [2:0][`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0] dispatch_rsdata;

        assign dispatch_tmask = dispatch_data[issue_idx][DATA_IN_TMASK_OFF +: `VX_CFG_SIMD_WIDTH];
        assign dispatch_rsdata[0] = dispatch_data[issue_idx][DATA_IN_OPDS_OFF + 2 * `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN +: `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN];
        assign dispatch_rsdata[1] = dispatch_data[issue_idx][DATA_IN_OPDS_OFF + 1 * `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN +: `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN];
        assign dispatch_rsdata[2] = dispatch_data[issue_idx][DATA_IN_OPDS_OFF + 0 * `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN +: `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN];

        wire [ISSUE_ISW_W-1:0] isw;
        if (BATCH_COUNT != 1) begin : g_isw_batch
            if (BLOCK_SIZE != 1) begin : g_block
                assign isw = {batch_idx, BLOCK_SIZE_W'(block_idx)};
            end else begin : g_no_block
                assign isw = batch_idx;
            end
        end else begin : g_isw
            assign isw = port_base + ISSUE_ISW_W'(block_idx);
        end

        wire [NW_WIDTH-1:0] dispatch_wid = wis_to_wid(dispatch_wis, isw);
        wire [OPS_W-1:0]    dispatch_ops = dispatch_data[issue_idx][DATA_IN_TMASK_OFF-1 : (DATA_IN_OPDS_OFF + NUM_SRC_OPDS * `VX_CFG_SIMD_WIDTH * `VX_CFG_XLEN)];

        // the header the block's output carries: the dispatch input's, or the
        // copy registered with the packet
        wire [UUID_WIDTH-1:0] hdr_uuid;
        wire [NW_WIDTH-1:0]   hdr_wid;
        wire [NCTA_WIDTH-1:0] hdr_cta_id;
        wire [SIMD_IDX_W-1:0] hdr_sid;
        wire                  hdr_sop, hdr_eop;
        wire [OPS_W-1:0]      hdr_ops;

        wire valid_p, ready_p;

        if (`VX_CFG_SIMD_WIDTH != NUM_LANES) begin : g_partial_simd

            packet_t [NUM_PACKETS-1:0] packets;

            for (genvar i = 0; i < NUM_PACKETS; ++i) begin : g_per_packet_data
                for (genvar j = 0; j < NUM_LANES; ++j) begin : g_j
                    localparam k = i * NUM_LANES + j;
                    assign packets[i].tmask[j]   = dispatch_tmask[k];
                    assign packets[i].rsdata[0][j] = dispatch_rsdata[0][k];
                    assign packets[i].rsdata[1][j] = dispatch_rsdata[1][k];
                    assign packets[i].rsdata[2][j] = dispatch_rsdata[2][k];
                end
            end

            wire [LPID_WIDTH-1:0] start_p;
            wire is_first_p, is_last_p;
            packet_t block_packet;

            wire fire_p = valid_p && ready_p;

            wire iter_valid, iter_next;
            wire [LPID_WIDTH-1:0] iter_pid;
            wire iter_first, iter_last;
            packet_t iter_data, iter_packet;

            VX_nz_iterator #(
                .DATAW   ($bits(packet_t)),
                .KEYW    (NUM_LANES),
                .N       (NUM_PACKETS),
                .OUT_REG (0)
            ) packet_iter (
                .clk     (clk),
                .reset   (reset),
                .valid_in(dispatch_valid[issue_idx]),
                .data_in (packets),
                .next    (iter_next),
                .valid_out(iter_valid),
                .data_out(iter_data),
                .pid     (iter_pid),
                .sop     (iter_first),
                .eop     (iter_last)
            );

            if (SHFL != 0) begin : g_shfl
                // the dispatch input holds the warp until its last packet, so
                // every packet reaches all of its lanes
                dispatch_t dispatch_head;
                assign dispatch_head = dispatch_data[issue_idx];
                `UNUSED_VAR (dispatch_head)
                wire is_shfl = inst_is_shfl(INST_ALU_BITS'(dispatch_head.op_type), dispatch_head.op_args.alu.xtype);
                for (genvar j = 0; j < NUM_LANES; ++j) begin : g_j
                    wire [`CLOG2(`VX_CFG_SIMD_WIDTH)-1:0] src_lane = iter_data.rsdata[1][j][`CLOG2(`VX_CFG_SIMD_WIDTH)-1:0];
                    assign iter_packet.rsdata[0][j] = is_shfl ? dispatch_rsdata[0][src_lane] : iter_data.rsdata[0][j];
                end
                assign iter_packet.rsdata[2:1] = iter_data.rsdata[2:1];
                assign iter_packet.tmask = iter_data.tmask;
            end else begin : g_no_shfl
                assign iter_packet = iter_data;
            end

            if (lane_dispatch_out_reg(NUM_LANES)) begin : g_out_reg
                // The output register follows the iterator and holds the
                // packet with its instruction's header, so the instruction
                // leaves the dispatch queue as its last packet enters the
                // register, and the next instruction's first packet follows
                // it without a gap.
                // Whether the next take of the queue head is its last is
                // registered at the take before, so the queue pops from
                // registers. A single-packet instruction, whose first take is
                // also its last, leaves the queue the cycle after it.
                // The head's packets with an active lane, counted, against the
                // packets taken so far (the iterator takes them in order).
                localparam CNT_W = `CLOG2(NUM_PACKETS + 2);
                reg [CNT_W-1:0] taken_r, taken_p1_r, taken_p2_r, live_r;
                reg last_r, pend_r;

                reg [CNT_W-1:0] live_cnt;
                always @(*) begin
                    live_cnt = '0;
                    for (integer i = 0; i < NUM_PACKETS; ++i) begin
                        live_cnt = live_cnt + CNT_W'(| packets[i].tmask);
                    end
                end
                // The first take compares the count with 1 and 2 only: a tree
                // of counts saturated at 3, with no adder, gives both, and
                // the full count is registered for the takes after it.
                wire [1:0] sat_cnt [2*NUM_PACKETS-1];
                for (genvar i = 0; i < NUM_PACKETS; ++i) begin : g_sat_leaf
                    assign sat_cnt[NUM_PACKETS-1+i] = {1'b0, (| packets[i].tmask)};
                end
                for (genvar i = 0; i < NUM_PACKETS-1; ++i) begin : g_sat_node
                    wire [1:0] a = sat_cnt[2*i+1];
                    wire [1:0] b = sat_cnt[2*i+2];
                    wire ge2 = a[1] | b[1] | (a[0] & b[0]);
                    wire ge3 = (a[1] & (a[0] | b[0] | b[1])) | (b[1] & (b[0] | a[0]));
                    wire eq1 = (a[0] ^ b[0]) & ~a[1] & ~b[1];
                    assign sat_cnt[i] = {ge2, ge3 | eq1};
                end
                wire first     = (taken_r == '0);
                wire left_none = (sat_cnt[0] <= 2'd1); // used at the first take only
                wire left_one  = first ? (sat_cnt[0] == 2'd2) : (live_r == taken_p2_r);

                wire head_valid = dispatch_valid[issue_idx] && ~pend_r;
                wire out_enable = ~valid_p || ready_p;
                wire take_p = head_valid && out_enable;
                wire pop_p  = pend_r || (take_p && ~first && last_r);

                always @(posedge clk) begin
                    if (reset) begin
                        taken_r    <= '0;
                        taken_p1_r <= CNT_W'(1);
                        taken_p2_r <= CNT_W'(2);
                        last_r     <= 1'b0;
                        pend_r     <= 1'b0;
                        live_r     <= '0;
                    end else begin
                        pend_r <= take_p && first && left_none;
                        if (take_p && first) begin
                            live_r <= live_cnt;
                        end
                        if (take_p) begin
                            if (first ? left_none : last_r) begin
                                taken_r    <= '0;
                                taken_p1_r <= CNT_W'(1);
                                taken_p2_r <= CNT_W'(2);
                            end else begin
                                taken_r    <= taken_p1_r;
                                taken_p1_r <= taken_p2_r;
                                taken_p2_r <= taken_p2_r + CNT_W'(1);
                                last_r     <= left_one;
                            end
                        end
                    end
                end

                // the take the counters call the head's last is the iterator's
                // last packet
                `RUNTIME_ASSERT(~take_p || ((first ? left_none : last_r) == iter_last),
                    ("%t: *** lane dispatch: packet count and iterator disagree on the last packet: block=%0d", $time, block_idx))

                VX_pipe_register #(
                    .DATAW  (1 + $bits(packet_t) + LPID_WIDTH + 1 + 1 + UUID_WIDTH + NW_WIDTH + NCTA_WIDTH + SIMD_IDX_W + 1 + 1 + OPS_W),
                    .RESETW (1),
                    .DEPTH  (1)
                ) out_reg (
                    .clk      (clk),
                    .reset    (reset),
                    .enable   (out_enable),
                    .data_in  ({head_valid, iter_packet, iter_pid, iter_first, iter_last,
                                dispatch_data[issue_idx][IN_DATAW-1 -: UUID_WIDTH], dispatch_wid, dispatch_cta_id, dispatch_sid, dispatch_sop, dispatch_eop, dispatch_ops}),
                    .data_out ({valid_p, block_packet, start_p, is_first_p, is_last_p,
                                hdr_uuid, hdr_wid, hdr_cta_id, hdr_sid, hdr_sop, hdr_eop, hdr_ops})
                );

                assign iter_next = take_p;
                assign block_release[block_idx]   = pop_p;
                assign block_done[block_idx]      = pop_p || ~dispatch_valid[issue_idx];
                assign block_fire_last[block_idx] = pop_p;
                `UNUSED_VAR ({iter_valid, fire_p})
            end else begin : g_out
                assign iter_next    = fire_p;
                assign valid_p      = iter_valid;
                assign block_packet = iter_packet;
                assign start_p      = iter_pid;
                assign is_first_p   = iter_first;
                assign is_last_p    = iter_last;

                assign hdr_uuid   = dispatch_data[issue_idx][IN_DATAW-1 -: UUID_WIDTH];
                assign hdr_wid    = dispatch_wid;
                assign hdr_cta_id = dispatch_cta_id;
                assign hdr_sid    = dispatch_sid;
                assign hdr_sop    = dispatch_sop;
                assign hdr_eop    = dispatch_eop;
                assign hdr_ops    = dispatch_ops;

                assign block_release[block_idx]   = valid_p && ready_p && is_last_p;
                assign block_done[block_idx]      = (fire_p && is_last_p) || ~dispatch_valid[issue_idx];
                assign block_fire_last[block_idx] = fire_p && is_last_p;
            end

            assign block_tmask[block_idx] = block_packet.tmask;
            assign block_rsdata[block_idx] = block_packet.rsdata;
            assign block_pid[block_idx]   = start_p;
            assign block_sop[block_idx]   = is_first_p;
            assign block_eop[block_idx]   = is_last_p;
        end else begin : g_full_simd
            assign valid_p = dispatch_valid[issue_idx];
            assign block_tmask[block_idx] = dispatch_tmask;
            assign block_rsdata[block_idx] = dispatch_rsdata;
            assign block_pid[block_idx]   = 0;
            assign block_sop[block_idx]   = 1;
            assign block_eop[block_idx]   = 1;
            assign block_done[block_idx]  = ready_p || ~valid_p;
            assign block_fire_last[block_idx] = valid_p && ready_p;

            assign hdr_uuid   = dispatch_data[issue_idx][IN_DATAW-1 -: UUID_WIDTH];
            assign hdr_wid    = dispatch_wid;
            assign hdr_cta_id = dispatch_cta_id;
            assign hdr_sid    = dispatch_sid;
            assign hdr_sop    = dispatch_sop;
            assign hdr_eop    = dispatch_eop;
            assign hdr_ops    = dispatch_ops;
            assign block_release[block_idx] = valid_p && ready_p;
        end

        wire [GPID_WIDTH-1:0] warp_pid = GPID_WIDTH'(block_pid[block_idx]) + GPID_WIDTH'(hdr_sid * NUM_PACKETS);

        wire warp_sop = block_sop[block_idx] && hdr_sop;
        wire warp_eop = block_eop[block_idx] && hdr_eop;

        VX_elastic_buffer #(
            .DATAW   (OUT_DATAW),
            .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
            .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
        ) buf_out (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (valid_p),
            .ready_in  (ready_p),
            .data_in   ({
                hdr_uuid,
                hdr_wid,
                hdr_cta_id,
                block_tmask[block_idx],
                warp_pid,
                warp_sop,
                warp_eop,
                hdr_ops,
                block_rsdata[block_idx][0],
                block_rsdata[block_idx][1],
                block_rsdata[block_idx][2]
            }),
            .data_out  (execute_if[block_idx].data),
            .valid_out (execute_if[block_idx].valid),
            .ready_out (execute_if[block_idx].ready)
        );
    end

    // release the dispatch interface when all packets are sent
    reg [NUM_PORTS-1:0] ready_in;
    always @(*) begin
        ready_in = 0;
        for (integer block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin
            ready_in[issue_indices[block_idx]] = block_release[block_idx];
        end
    end
    assign dispatch_ready = ready_in;

`ifdef SIMULATION
    // The packet-contiguity contract: a block emits an instruction's packets,
    // sop through eop, back to back.
    for (genvar block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin : g_contiguity_check
        wire out_fire = execute_if[block_idx].valid && execute_if[block_idx].ready;
        wire [UUID_WIDTH-1:0] out_uuid = execute_if[block_idx].data.header.uuid;
        wire [NW_WIDTH-1:0] out_wid = execute_if[block_idx].data.header.wid;
        wire out_sop = execute_if[block_idx].data.header.sop;
        wire out_eop = execute_if[block_idx].data.header.eop;
        reg open_r;
        reg [UUID_WIDTH-1:0] uuid_r;
        reg [NW_WIDTH-1:0] wid_r;
        always @(posedge clk) begin
            if (reset) begin
                open_r <= 1'b0;
            end else if (out_fire) begin
                open_r <= ~out_eop;
                uuid_r <= out_uuid;
                wid_r  <= out_wid;
            end
        end
        `RUNTIME_ASSERT(~out_fire || (out_sop ? ~open_r : (open_r && (out_uuid == uuid_r) && (out_wid == wid_r))),
            ("broken packet contiguity: sop=%b, wid=%0d, open=%b, open_wid=%0d (#%0d, open #%0d)",
                out_sop, out_wid, open_r, wid_r, out_uuid, uuid_r))
    end
`endif

endmodule
