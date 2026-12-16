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

`ifdef VX_CFG_TCU_ASYNC_ENABLE

// Async WGMMA warpgroup turn gate, observing every block's input (the TCU
// blocks' VX_tcu_ctl inputs).
//
// Turn: a warpgroup whose warps have all accepted their WG_ARRIVE at their
// blocks is granted the turn, ping-pong: the owner CTA's warpgroups first,
// round-robin, else any CTA's, round-robin on their own arbiter (the owner's
// grants do not move it, so every warpgroup of the other CTAs gets its fill
// turns); a CTA granted 2 turns in a row while the owner had none ready
// becomes the owner (the first grant sets it). The grant
// releases its warps (VX_tcu_ctl) and, with streaming tile buffers, starts
// their fetch of the batch's first A and B tiles from the WG_ARRIVE
// descriptors. The turn ends once every block has
// accepted the first uop of the turn's commit WGMMA, or a WG_COMMIT of the
// turn's warp: that WGMMA's uops are locked in its slot, so every block sees
// all of the turn's uops before any uop of the next turn.
//
// Groups: a warpgroup's group is read once every block has accepted its
// closing op (the last uop of a commit WGMMA, or a WG_COMMIT); the blocks
// accept a warp's ops in order, and an accepted WGMMA uop has read its tile
// operands. rd_done pulses per warpgroup as its oldest unread group is read.
//
// Contract: the warps of a warpgroup run one CTA (asserted at WG_ARRIVE).
//
// Forward progress (V-FP-1): a grant waits only on arrivals and on the
// current turn's commit WGMMA, whose warps are already released; a block
// accepts a turn's uops without waiting on later turns. Ping-pong passes a
// fully arrived warpgroup over only for the owner CTA's fully arrived
// warpgroups, whose turns end without it. Stress: 2 CTAs x 2 warpgroups,
// sgemm_tcu_wg_async PERSIST.
module VX_tcu_turn import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter         BLOCK_SIZE  = `VX_CFG_NUM_TCU_BLOCKS
) (
    input wire clk,
    input wire reset,

    VX_execute_if.monitor               exec_if [BLOCK_SIZE],
    // a WGMMA uop is taken with its block's tile-buffer ready (VX_tcu_wgmma)
    input wire [BLOCK_SIZE-1:0]         tbuf_ready,
`ifdef TCU_SP_STREAM_ENABLE
    // the metadata pointer of the warp each block presents (VX_tcu_wgmma)
    input wire [BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0] meta_ptr,
`endif

    output tcu_turn_t                   turn
`ifdef VX_CFG_TCU_STREAM_ENABLE
  , output tcu_prefetch_t [BLOCK_SIZE-1:0] prefetch
`endif
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT (BLOCK_SIZE == `VX_CFG_ISSUE_WIDTH, ("a TCU block per issue slice"))

    localparam G      = TCU_ASYNC_WGS;
    localparam LEAD_W = 4;

    // -----------------------------------------------------------------------
    // Per-block observation
    // -----------------------------------------------------------------------
    wire [BLOCK_SIZE-1:0]                  fire_b;
    wire [BLOCK_SIZE-1:0][ISSUE_WIS_W-1:0] wg_b;
    wire [BLOCK_SIZE-1:0]                  arrive_b;   // WG_ARRIVE accepted
    wire [BLOCK_SIZE-1:0]                  close_b;    // the warp's group closed
    wire [BLOCK_SIZE-1:0]                  turn_end_b; // the turn's batch is all here
    wire [BLOCK_SIZE-1:0]                  first_b;    // first uop of an async WGMMA
    wire [BLOCK_SIZE-1:0]                  sync_mma_b; // a WMMA or sync WGMMA uop
`ifdef VX_CFG_TCU_STREAM_ENABLE
    wire [BLOCK_SIZE-1:0][31:0]            desc_a_b;
    wire [BLOCK_SIZE-1:0][31:0]            desc_b_b;
`endif
    wire [BLOCK_SIZE-1:0][NCTA_WIDTH-1:0]  cta_b;

    reg                   turn_valid_r;
    reg [ISSUE_WIS_W-1:0] turn_wg_r;
    reg [BLOCK_SIZE-1:0]  ended_r;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_obs
        wire [INST_OP_BITS-1:0] op = exec_if[b].data.op_type;
        wire is_async  = tcu_op_is_async(op);
        wire is_commit = (op == INST_OP_BITS'(INST_TCU_WG_COMMIT));
        wire commit    = is_async && op[INST_TCU_ASYNC_COMMIT_BIT];
        wire is_wgmma  = is_async || (op == INST_OP_BITS'(INST_TCU_WGMMA))
                      `ifdef VX_CFG_TCU_SPARSE_ENABLE
                       || (op == INST_OP_BITS'(INST_TCU_WGMMA_SP))
                      `endif
                       ;
        assign fire_b[b]     = exec_if[b].valid && exec_if[b].ready && (~is_wgmma || tbuf_ready[b]);
    `ifdef VX_CFG_TCU_STREAM_ENABLE
        assign desc_a_b[b]   = exec_if[b].data.rs1_data[0][31:0];
        assign desc_b_b[b]   = exec_if[b].data.rs2_data[0][31:0];
    `endif
        assign cta_b[b]      = exec_if[b].data.header.cta_id;
        assign wg_b[b]       = wid_to_wis(exec_if[b].data.header.wid);
        assign arrive_b[b]   = fire_b[b] && (op == INST_OP_BITS'(INST_TCU_WG_ARRIVE));
        assign close_b[b]    = fire_b[b] && (is_commit || (commit && exec_if[b].data.op_args.tcu.is_last_uop));
        assign first_b[b]    = fire_b[b] && is_async && exec_if[b].data.op_args.tcu.is_first_uop;
        assign turn_end_b[b] = fire_b[b] && turn_valid_r && (wg_b[b] == turn_wg_r)
                            && (is_commit || (commit && exec_if[b].data.op_args.tcu.is_first_uop));
        assign sync_mma_b[b] = fire_b[b] && ((op == INST_OP_BITS'(INST_TCU_WMMA))
                                          || (op == INST_OP_BITS'(INST_TCU_WGMMA))
                                        `ifdef VX_CFG_TCU_SPARSE_ENABLE
                                          || (op == INST_OP_BITS'(INST_TCU_WMMA_SP))
                                          || (op == INST_OP_BITS'(INST_TCU_WGMMA_SP))
                                        `endif
                                           );
    end

    // -----------------------------------------------------------------------
    // Arrivals: per warpgroup, a bit per block and the batch's descriptors.
    // -----------------------------------------------------------------------
    reg [G-1:0][BLOCK_SIZE-1:0]        arrived_r;
`ifdef VX_CFG_TCU_STREAM_ENABLE
    reg [G-1:0][BLOCK_SIZE-1:0][31:0]  desc_a_r;
    reg [G-1:0][31:0]                  desc_b_r;
`endif
`ifdef TCU_SP_STREAM_ENABLE
    reg [G-1:0][BLOCK_SIZE-1:0][TCU_SMEM_DESC_OFF_BITS-1:0] meta_r;
`endif
    reg [G-1:0][NCTA_WIDTH-1:0]        cta_r;

    wire [G-1:0] full_arrived;
    for (genvar g = 0; g < G; ++g) begin : g_full
        assign full_arrived[g] = &arrived_r[g];
    end

    wire [ISSUE_WIS_W-1:0] grant_idx;
    wire [G-1:0]           grant_onehot;
    wire                   grant_valid;

    // Ping-pong turn policy over the fully arrived warpgroups.
    reg                   owner_valid_r;
    reg [NCTA_WIDTH-1:0]  owner_r;
    reg                   owner_miss_r; // the last grant went past the owner
    wire [G-1:0] ready_wg = full_arrived & {G{~turn_valid_r}};
    wire [G-1:0] owner_wg;
    for (genvar g = 0; g < G; ++g) begin : g_owner
        assign owner_wg[g] = ready_wg[g] && owner_valid_r && (cta_r[g] == owner_r);
    end
    wire owner_hit = (| owner_wg);

    // The owner CTA's grants and the other CTAs' fills each go round-robin
    // on their own arbiter.
    wire [ISSUE_WIS_W-1:0] own_idx,    fill_idx;
    wire [G-1:0]           own_onehot, fill_onehot;
    wire                   own_valid,  fill_valid;

    // OR-tree priority masks: the same grants as the carry chains, in log
    // depth over the warpgroups.
    VX_rr_arbiter #(
        .NUM_REQS (G),
        .OR_TREE  (1)
    ) own_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (owner_wg),
        .grant_index  (own_idx),
        .grant_onehot (own_onehot),
        .grant_valid  (own_valid),
        .grant_ready  (1'b1)
    );

    VX_rr_arbiter #(
        .NUM_REQS (G),
        .OR_TREE  (1)
    ) fill_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (ready_wg),
        .grant_index  (fill_idx),
        .grant_onehot (fill_onehot),
        .grant_valid  (fill_valid),
        .grant_ready  (~owner_hit)
    );

    assign grant_idx    = owner_hit ? own_idx : fill_idx;
    assign grant_onehot = owner_hit ? own_onehot : fill_onehot;
    // a turn is granted whenever a warpgroup is ready; the owner's are among
    // the ready ones
    assign grant_valid  = fill_valid;
    `UNUSED_VAR (own_valid)

    wire [BLOCK_SIZE-1:0] ended_n = ended_r | turn_end_b;

    reg                   grant_r;
    reg [ISSUE_WIS_W-1:0] grant_wg_r;

    always @(posedge clk) begin
        if (reset) begin
            owner_valid_r <= 1'b0;
            owner_miss_r  <= 1'b0;
        end else if (grant_valid) begin
            if (owner_hit) begin
                owner_miss_r <= 1'b0;
            end else if (~owner_valid_r || owner_miss_r) begin
                owner_valid_r <= 1'b1;
                owner_miss_r  <= 1'b0;
            end else begin
                owner_miss_r  <= 1'b1;
            end
        end
        if (grant_valid && ~owner_hit && (~owner_valid_r || owner_miss_r)) begin
            owner_r <= cta_r[grant_idx];
        end
    end

    // A block's WG_ARRIVE sets its bit in its warpgroup's row; the grant clears
    // the granted row. Set wins over clear.
    wire [G-1:0][BLOCK_SIZE-1:0] arrive_set;
    wire [G-1:0][BLOCK_SIZE-1:0] arrive_clr;
    for (genvar g = 0; g < G; ++g) begin : g_arrive
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_blk
            assign arrive_set[g][b] = arrive_b[b] && (wg_b[b] == ISSUE_WIS_W'(g));
        end
        assign arrive_clr[g] = {BLOCK_SIZE{grant_valid && grant_onehot[g]}};
    end

    always @(posedge clk) begin
        if (reset) begin
            arrived_r    <= '0;
            turn_valid_r <= 1'b0;
            ended_r      <= '0;
            grant_r      <= 1'b0;
        end else begin
            arrived_r <= arrive_set | (arrived_r & ~arrive_clr);
            if (grant_valid) begin
                turn_valid_r <= 1'b1;
                ended_r      <= '0;
            end else if (turn_valid_r) begin
                if (&ended_n) begin
                    turn_valid_r <= 1'b0;
                end
                ended_r <= ended_n;
            end
            grant_r <= grant_valid;
        end
        if (grant_valid) begin
            turn_wg_r <= grant_idx;
        end
        grant_wg_r <= grant_idx;
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            if (arrive_b[b]) begin
            `ifdef VX_CFG_TCU_STREAM_ENABLE
                desc_a_r[wg_b[b]][b] <= desc_a_b[b];
                desc_b_r[wg_b[b]]    <= desc_b_b[b];
            `endif
            `ifdef TCU_SP_STREAM_ENABLE
                meta_r[wg_b[b]][b]   <= meta_ptr[b];
            `endif
                cta_r[wg_b[b]]       <= cta_b[b];
            end
        end
    end

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // -----------------------------------------------------------------------
    // Prefetch: each block's streaming tile buffers fetch the turn's first
    // tiles until the block takes the turn's first async uop.
    // -----------------------------------------------------------------------
    reg [BLOCK_SIZE-1:0] pf_valid_r;
    always @(posedge clk) begin
        if (reset) begin
            pf_valid_r <= '0;
        end else begin
            pf_valid_r <= grant_valid ? '1 : (pf_valid_r & ~(first_b | turn_end_b));
        end
    end
    // The turn epoch of the streaming tile buffers: grants so far.
    reg [TCU_STREAM_TE_W-1:0] te_r;
    always @(posedge clk) begin
        if (reset) begin
            te_r <= '0;
        end else if (grant_valid) begin
            te_r <= te_r + TCU_STREAM_TE_W'(1);
        end
    end
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_pf
        assign prefetch[b].te     = te_r;
        assign prefetch[b].valid  = pf_valid_r[b];
        assign prefetch[b].desc_a = desc_a_r[turn_wg_r][b];
        assign prefetch[b].desc_b = desc_b_r[turn_wg_r];
    `ifdef TCU_SP_STREAM_ENABLE
        assign prefetch[b].meta   = meta_r[turn_wg_r][b];
    `endif
    end
`endif

    // -----------------------------------------------------------------------
    // Groups read at every block: per warpgroup and block, the closes the
    // block is ahead of the slowest block.
    // -----------------------------------------------------------------------
    wire [G-1:0] rd_done;
    for (genvar g = 0; g < G; ++g) begin : g_lead
        reg [BLOCK_SIZE-1:0][LEAD_W-1:0] lead_r;
        reg                              rd_done_r;
        assign rd_done[g] = rd_done_r;
        wire [BLOCK_SIZE-1:0] inc;
        wire [BLOCK_SIZE-1:0] pos;
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_b
            assign inc[b] = close_b[b] && (wg_b[b] == ISSUE_WIS_W'(g));
            assign pos[b] = (lead_r[b] != '0) || inc[b];
            `RUNTIME_ASSERT (~(inc[b] && (lead_r[b] == {LEAD_W{1'b1}})),
                ("%t: *** %s: block %0d is too many groups ahead for warpgroup %0d", $time, INSTANCE_ID, b, g))
        end
        wire all_read = &pos;
        // The step up and down are formed from the register alone; the late
        // inc and all_read only pick.
        wire [BLOCK_SIZE-1:0][LEAD_W-1:0] lead_up, lead_dn;
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_step
            assign lead_up[b] = lead_r[b] + LEAD_W'(1);
            assign lead_dn[b] = lead_r[b] - LEAD_W'(1);
        end
        always @(posedge clk) begin
            if (reset) begin
                lead_r    <= '0;
                rd_done_r <= 1'b0;
            end else begin
                for (int b = 0; b < BLOCK_SIZE; ++b) begin
                    if (inc[b] != all_read) begin
                        lead_r[b] <= inc[b] ? lead_up[b] : lead_dn[b];
                    end
                end
                rd_done_r <= all_read;
            end
        end
    end

    assign turn.grant    = grant_r;
    assign turn.grant_wg = grant_wg_r;
    assign turn.rd_done  = rd_done;

    // -----------------------------------------------------------------------
    // Order invariant checks
    // -----------------------------------------------------------------------
    `RUNTIME_ASSERT (~(grant_valid && ~full_arrived[grant_idx]),
        ("%t: *** %s: turn granted to warpgroup %0d before all its warps arrived", $time, INSTANCE_ID, grant_idx))

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_asserts
        // every async WGMMA starts inside its warpgroup's turn, before the
        // turn's end at this block
        `RUNTIME_ASSERT (~(first_b[b] && ~(turn_valid_r && (wg_b[b] == turn_wg_r) && ~ended_r[b])),
            ("%t: *** %s: async WGMMA of wid=%0d outside its warpgroup's turn (#%0d)", $time, INSTANCE_ID,
                exec_if[b].data.header.wid, exec_if[b].data.header.uuid))
        // no WMMA or sync WGMMA while a turn is open
        `RUNTIME_ASSERT (~(sync_mma_b[b] && turn_valid_r),
            ("%t: *** %s: WMMA or sync WGMMA of wid=%0d during an async turn (#%0d)", $time, INSTANCE_ID,
                exec_if[b].data.header.wid, exec_if[b].data.header.uuid))
        `RUNTIME_ASSERT (~(arrive_b[b] && arrived_r[wg_b[b]][b]),
            ("%t: *** %s: second WG_ARRIVE of wid=%0d before its turn (#%0d)", $time, INSTANCE_ID,
                exec_if[b].data.header.wid, exec_if[b].data.header.uuid))
        // a warpgroup's warps run one CTA
        `RUNTIME_ASSERT (~(arrive_b[b] && (|arrived_r[wg_b[b]]) && (cta_r[wg_b[b]] != cta_b[b])),
            ("%t: *** %s: WG_ARRIVE of wid=%0d from CTA slot %0d joins warpgroup %0d of CTA slot %0d (#%0d)",
                $time, INSTANCE_ID, exec_if[b].data.header.wid, cta_b[b], wg_b[b], cta_r[wg_b[b]],
                exec_if[b].data.header.uuid))
    end

endmodule

`endif // VX_CFG_TCU_ASYNC_ENABLE
