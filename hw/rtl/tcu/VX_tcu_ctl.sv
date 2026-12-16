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

// Async WGMMA front end of one TCU block.
//
// WG_COMMIT, WG_WAIT and WG_ARRIVE retire here, through a one-entry result
// register ahead of the block's results; every other op passes to the block,
// an async WGMMA uop as INST_TCU_WGMMA:
//   - a group uop (VX_tcu_uops) of fragments r to rd = r + s - 1 (s up to 3)
//     enters the block once per fragment, in order: fragment r with C(r) from
//     rs1, then r+1 with C(r+1) from rs2, writing r and r+1 with
//     sop = eop = 0, which the scoreboard and the commit count ignore, then
//     rd with C(rd) from rs3 and the uop's eop. The group's other fragments
//     thus commit before rd, whose scoreboard entry orders every later reader
//     of any of them (every reader's group is the same fragments);
//   - a ZC uop of step k0 reads C as zero.
// WG_WAIT and WG_ARRIVE hold their warp
// in a per-warp register here, never at the block input (V-FP-3), and release
// it through a registered pulse:
//   - WG_ARRIVE at its warpgroup's turn grant (VX_tcu_turn);
//   - WG_WAIT N once at most N of the warp's committed groups are incomplete.
//     A group is complete when every block has accepted its uops, so the tile
//     buffers have read all its operands (VX_tcu_turn's rd_done), and all its
//     results have committed.
//
// A WG_COMMIT, or the last uop of an async WGMMA with the commit flag, closes
// the warp's open group. Per warp the block counts the register-writing ops it
// accepts and their last results at the commit handshake (commit_valid; the
// register write follows at a fixed cycle); a group's marker is the accepted
// count at its close, and its results have committed once the committed count
// reaches the marker (a warp's results commit in the order the block accepts
// its ops).
//
// Forward progress (V-FP-1):
//   - a parked warp is released by the grant, which waits only on other warps'
//     arrivals and the current turn's uops, or by its groups completing, which
//     needs only the blocks' inputs and result paths: neither waits on the
//     parked warp;
//   - a closing op waits at the input while its warp has TCU_ASYNC_GROUPS
//     groups with results in flight; the oldest one's results drain to commit
//     without the input. Stress: DISPATCH_QUEUE_SIZE=2, WAITN=0.
module VX_tcu_ctl import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire                  clk,
    input wire                  reset,

    // the block serves the warps with wid_to_isw(wid) == block_idx
    input wire [ISSUE_ISW_W-1:0] block_idx,
    input tcu_turn_t            turn,

    VX_execute_if.slave         execute_in_if,
    VX_execute_if.master        execute_out_if,
    // execute_in_if.ready for a control op, which does not wait on the block
    output wire                 ctl_in_ready,
    // the input op is an async WGMMA uop that closes a group and must wait
    // (close_hold of an op that is not a control op)
    output wire                 async_hold,

    VX_result_if.slave          result_in_if,
    VX_result_if.master         result_out_if,

    // a last result of this block's ops committed
    input wire                  commit_valid,
    input wire [NW_WIDTH-1:0]   commit_wid,

    output wire                 unlock_valid,
    output wire [NW_WIDTH-1:0]  unlock_wid
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam L     = TCU_ASYNC_WGS;
    localparam D     = TCU_ASYNC_GROUPS;
    localparam DW    = `CLOG2(D);
    localparam PW    = `CLOG2(D + 1);
    localparam CNT_W = 8;   // a warp has far fewer than 2^(CNT_W-1) ops in the block
    localparam RD_W  = 4;
    `STATIC_ASSERT ((1 << DW) == D, ("TCU_ASYNC_GROUPS must be a power of two"))

    typedef result_out_if.header_t header_t;

    wire [INST_OP_BITS-1:0] op_type = execute_in_if.data.op_type;
    wire is_commit_op = (op_type == INST_OP_BITS'(INST_TCU_WG_COMMIT));
    wire is_wait_op   = (op_type == INST_OP_BITS'(INST_TCU_WG_WAIT));
    wire is_arrive_op = (op_type == INST_OP_BITS'(INST_TCU_WG_ARRIVE));
    wire is_ctl       = is_commit_op || is_wait_op || is_arrive_op;
    wire is_async     = tcu_op_is_async(op_type);
    wire [ISSUE_WIS_W-1:0] in_l = wid_to_wis(execute_in_if.data.header.wid);

    // Groups (tcu_async_group_size) and ZC. A group uop's steps are its first
    // fragment's; fragment first + phase_r goes to the block next, registered
    // past the first so that no adder sits on the tile-buffer request.
    wire [5:0] grp_first = 6'({execute_in_if.data.op_args.tcu.step_n, execute_in_if.data.op_args.tcu.step_m[0]});
    wire [1:0] grp_size  = is_async ? tcu_async_group_size(grp_first, tcu_async_nrc(execute_in_if.data.op_args.tcu.cd_nregs))
                                    : 2'd1;
    reg  [1:0] phase_r;  // the group's fragments that have entered the block
    reg  [5:0] frag_r;   // the fragment after the last one that entered
    wire [5:0] grp_frag  = (phase_r == 2'd0) ? grp_first : frag_r;
    wire [1:0] grp_left  = grp_size - phase_r - 2'd1; // fragments after this one
    wire       grp_part  = is_async && (grp_left != 2'd0);
    wire zero_c  = tcu_op_async_zc(op_type)
                && (execute_in_if.data.op_args.tcu.step_k == '0);

    // the op closes its warp's open group
    wire closes = is_commit_op
               || (is_async && op_type[INST_TCU_ASYNC_COMMIT_BIT] && execute_in_if.data.op_args.tcu.is_last_uop);

    // Per-warp group state
    reg [L-1:0][CNT_W-1:0]        acc_r;      // register-writing ops accepted
    reg [L-1:0][CNT_W-1:0]        res_r;      // their last results committed
    reg [L-1:0][D-1:0][CNT_W-1:0] marker_r;   // accepted count at each group's close
    reg [L-1:0][DW-1:0]           ncl_r;      // next marker slot
    reg [L-1:0][PW-1:0]           res_pend_r; // closed groups with results in flight
    reg [L-1:0]                   res_full_r; // res_pend_r == D
    reg [L-1:0][RD_W-1:0]         rd_pend_r;  // closed groups not yet read at every block
    reg [L-1:0]                   wait_r;     // WG_WAIT parked
    reg [L-1:0][DW-1:0]           wait_n_r;
    reg [L-1:0]                   arrive_r;   // WG_ARRIVE parked
    reg [L-1:0]                   rel_r;      // release pending

    wire close_hold = closes && res_full_r[in_l];
    assign async_hold = is_async && op_type[INST_TCU_ASYNC_COMMIT_BIT]
                     && execute_in_if.data.op_args.tcu.is_last_uop && res_full_r[in_l];

    // Control-op result register
    reg      ctl_valid_r;
    header_t ctl_header_r;

    wire ctl_out_fire = ctl_valid_r && result_out_if.ready;
    wire ctl_ready    = ~ctl_valid_r || ctl_out_fire;

    assign execute_out_if.valid = execute_in_if.valid && ~is_ctl && ~close_hold;
    always_comb begin
        execute_out_if.data = execute_in_if.data;
        if (is_async) begin
            execute_out_if.data.op_type = INST_OP_BITS'(INST_TCU_WGMMA);
        `ifdef TCU_SP_STREAM_ENABLE
            if (execute_in_if.data.op_args.tcu.fmt_d[INST_TCU_ASYNC_SP_FMT_BIT]) begin
                execute_out_if.data.op_type = INST_OP_BITS'(INST_TCU_WGMMA_SP);
            end
        `endif
            execute_out_if.data.op_args.tcu.step_m = 4'(grp_frag[0]);
            execute_out_if.data.op_args.tcu.step_n = 4'(grp_frag[5:1]);
        end
        if (grp_part) begin
            execute_out_if.data.op_args.tcu.is_last_uop = 1'b0;
            execute_out_if.data.rs3_data   = (phase_r == 2'd0) ? execute_in_if.data.rs1_data : execute_in_if.data.rs2_data;
            execute_out_if.data.header.rd  = execute_in_if.data.header.rd - NUM_REGS_BITS'(grp_left);
            execute_out_if.data.header.sop = 1'b0;
            execute_out_if.data.header.eop = 1'b0;
        end
        if (zero_c) begin
            execute_out_if.data.rs3_data = '0;
        end
    end
    assign execute_in_if.ready = ~close_hold && (is_ctl ? ctl_ready : (execute_out_if.ready && ~grp_part));
    assign ctl_in_ready = ~close_hold && ctl_ready;

    wire in_fire    = execute_in_if.valid && execute_in_if.ready;
    wire ctl_fire   = in_fire && is_ctl;
    wire op_fire    = in_fire && ~is_ctl && execute_in_if.data.header.wb;
    wire close_fire = in_fire && closes;

    wire res_fire = commit_valid;
    wire [ISSUE_WIS_W-1:0] res_l = wid_to_wis(commit_wid);

    // Warp release: one registered pulse per cycle, round-robin over the
    // pending warps.
    wire [ISSUE_WIS_W-1:0] rel_idx;
    wire [L-1:0]           rel_onehot;
    wire                   rel_valid;

    VX_generic_arbiter #(
        .NUM_REQS (L),
        .TYPE     ("R")
    ) rel_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (rel_r),
        .grant_index  (rel_idx),
        .grant_onehot (rel_onehot),
        .grant_valid  (rel_valid),
        .grant_ready  (1'b1)
    );

    reg                unlock_valid_r;
    reg [NW_WIDTH-1:0] unlock_wid_r;

    wire [L-1:0] old_done;
    wire [L-1:0] wait_ok;
    wire [L-1:0] grant_l;
    // The group counters' next values are computed from registers only; the
    // input handshake just selects one.
    wire [L-1:0][PW-1:0]   res_pend_n;
    wire [L-1:0][RD_W-1:0] rd_pend_n;
    for (genvar l = 0; l < L; ++l) begin : g_done
        wire [DW-1:0]    old_idx  = ncl_r[l] - DW'(res_pend_r[l]);
        wire [CNT_W-1:0] in_block = acc_r[l] - res_r[l];
        wire [CNT_W-1:0] since    = acc_r[l] - marker_r[l][old_idx];
        assign old_done[l] = (res_pend_r[l] != '0) && (in_block <= since);
        assign res_pend_n[l] = res_pend_r[l] - PW'(old_done[l]);
        assign rd_pend_n[l]  = rd_pend_r[l] - RD_W'(turn.rd_done[l]);
        assign wait_ok[l]  = wait_r[l]
                          && (rd_pend_r[l] <= RD_W'(wait_n_r[l]))
                          && (res_pend_r[l] <= PW'(wait_n_r[l]));
        assign grant_l[l]  = turn.grant && (turn.grant_wg == ISSUE_WIS_W'(l));
    end

    always @(posedge clk) begin
        if (reset) begin
            acc_r          <= '0;
            res_r          <= '0;
            ncl_r          <= '0;
            res_pend_r     <= '0;
            res_full_r     <= '0;
            rd_pend_r      <= '0;
            wait_r         <= '0;
            arrive_r       <= '0;
            rel_r          <= '0;
            ctl_valid_r    <= 1'b0;
            unlock_valid_r <= 1'b0;
            phase_r        <= '0;
        end else begin
            if (in_fire) begin
                phase_r <= '0;
            end else if (execute_out_if.valid && execute_out_if.ready && grp_part) begin
                phase_r <= phase_r + 2'd1;
            end
            for (int l = 0; l < L; ++l) begin
                if (op_fire && (in_l == ISSUE_WIS_W'(l))) begin
                    acc_r[l] <= acc_r[l] + CNT_W'(1);
                end
                if (res_fire && (res_l == ISSUE_WIS_W'(l))) begin
                    res_r[l] <= res_r[l] + CNT_W'(1);
                end
                if (close_fire && (in_l == ISSUE_WIS_W'(l))) begin
                    ncl_r[l] <= ncl_r[l] + DW'(1);
                end
                if (close_fire && (in_l == ISSUE_WIS_W'(l))) begin
                    res_pend_r[l] <= res_pend_n[l] + PW'(1);
                    res_full_r[l] <= (res_pend_n[l] == PW'(D - 1));
                    rd_pend_r[l]  <= rd_pend_n[l] + RD_W'(1);
                end else begin
                    res_pend_r[l] <= res_pend_n[l];
                    res_full_r[l] <= (res_pend_n[l] == PW'(D));
                    rd_pend_r[l]  <= rd_pend_n[l];
                end
                if (ctl_fire && is_wait_op && (in_l == ISSUE_WIS_W'(l))) begin
                    wait_r[l] <= 1'b1;
                end else if (wait_ok[l]) begin
                    wait_r[l] <= 1'b0;
                end
                if (ctl_fire && is_arrive_op && (in_l == ISSUE_WIS_W'(l))) begin
                    arrive_r[l] <= 1'b1;
                end else if (grant_l[l]) begin
                    arrive_r[l] <= 1'b0;
                end
                if (wait_ok[l] || grant_l[l]) begin
                    rel_r[l] <= 1'b1;
                end else if (rel_valid && rel_onehot[l]) begin
                    rel_r[l] <= 1'b0;
                end
            end
            if (ctl_fire) begin
                ctl_valid_r <= 1'b1;
            end else if (ctl_out_fire) begin
                ctl_valid_r <= 1'b0;
            end
            unlock_valid_r <= rel_valid;
        end
        if (execute_out_if.valid && execute_out_if.ready && grp_part) begin
            frag_r <= grp_frag + 6'd1;
        end
        for (int l = 0; l < L; ++l) begin
            if (close_fire && (in_l == ISSUE_WIS_W'(l))) begin
                // the accepted count including this op (close_fire is an
                // in_fire, so it counts if it writes a register)
                marker_r[l][ncl_r[l]] <= acc_r[l] + CNT_W'(~is_ctl && execute_in_if.data.header.wb);
            end
            if (ctl_fire && is_wait_op && (in_l == ISSUE_WIS_W'(l))) begin
                wait_n_r[l] <= (execute_in_if.data.op_args.tcu.fmt_d >= 5'(D)) ? DW'(D - 1)
                                                                              : DW'(execute_in_if.data.op_args.tcu.fmt_d);
            end
        end
        if (ctl_fire) begin
            ctl_header_r <= execute_in_if.data.header;
        end
        unlock_wid_r <= wis_to_wid(rel_idx, block_idx);
    end

    // A control op's result writes nothing; it retires the op.
    assign result_out_if.valid = ctl_valid_r || result_in_if.valid;
    always_comb begin
        if (ctl_valid_r) begin
            result_out_if.data        = '0;
            result_out_if.data.header = ctl_header_r;
        end else begin
            result_out_if.data = result_in_if.data;
        end
    end
    assign result_in_if.ready = result_out_if.ready && ~ctl_valid_r;

    assign unlock_valid = unlock_valid_r;
    assign unlock_wid   = unlock_wid_r;

    // Contract and progress checks
    `RUNTIME_ASSERT (~(ctl_fire && execute_in_if.data.header.wb),
        ("%t: *** %s: an async WGMMA control op writes a register (#%0d)", $time, INSTANCE_ID, execute_in_if.data.header.uuid))
    `RUNTIME_ASSERT (~(in_fire && (wait_r[in_l] || arrive_r[in_l] || rel_r[in_l])),
        ("%t: *** %s: wid=%0d issued while held by WG_WAIT or WG_ARRIVE (#%0d)", $time, INSTANCE_ID,
            execute_in_if.data.header.wid, execute_in_if.data.header.uuid))
    `RUNTIME_ASSERT (~(turn.grant && ~arrive_r[turn.grant_wg]),
        ("%t: *** %s: turn granted to warpgroup %0d with no WG_ARRIVE parked here", $time, INSTANCE_ID, turn.grant_wg))
    `RUNTIME_ASSERT (~(execute_in_if.valid && is_async && (grp_size == 2'd0)),
        ("%t: *** %s: async WGMMA uop with no fragment (#%0d)", $time, INSTANCE_ID, execute_in_if.data.header.uuid))
    `RUNTIME_ASSERT (~(execute_in_if.valid && is_async && execute_in_if.data.header.wb
                     && (execute_in_if.data.header.rd != make_reg_num(REG_TYPE_F, RV_REGS_BITS'(TCU_WG_RC) + RV_REGS_BITS'(grp_first) + RV_REGS_BITS'(grp_size) - RV_REGS_BITS'(1)))),
        ("%t: *** %s: an async WGMMA uop's rd is not its group's last fragment (#%0d)", $time, INSTANCE_ID, execute_in_if.data.header.uuid))
    `RUNTIME_ASSERT (~(execute_in_if.valid && (grp_size != 2'd1) && execute_in_if.data.op_args.tcu.is_first_uop),
        ("%t: *** %s: a WGMMA's first uop in a group (#%0d)", $time, INSTANCE_ID, execute_in_if.data.header.uuid))
    `RUNTIME_ASSERT (~(res_fire && (acc_r[res_l] == res_r[res_l])),
        ("%t: *** %s: result committed for wid=%0d with no op in flight", $time, INSTANCE_ID, commit_wid))
    for (genvar l = 0; l < L; ++l) begin : g_asserts
        `RUNTIME_ASSERT (~(turn.rd_done[l] && (rd_pend_r[l] == '0)),
            ("%t: *** %s: warpgroup %0d group read at every block before it closed here", $time, INSTANCE_ID, l))
        `RUNTIME_ASSERT (~(close_fire && (in_l == ISSUE_WIS_W'(l)) && (rd_pend_r[l] == {RD_W{1'b1}})),
            ("%t: *** %s: warpgroup %0d has too many groups unread at other blocks", $time, INSTANCE_ID, l))
    end

endmodule

`endif // VX_CFG_TCU_ASYNC_ENABLE
