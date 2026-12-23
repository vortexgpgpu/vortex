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

module VX_wctl_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1
) (
    input wire              clk,
    input wire              reset,

    // Inputs
    VX_execute_if.slave     execute_if,

    // Outputs
    VX_warp_ctl_if.master   warp_ctl_if,
    VX_warp_shared_if.master warp_shared_if,
    VX_result_if.master     result_if
);

    typedef result_if.header_t header_t;

    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT(`VX_CFG_NUM_THREADS <= `VX_CFG_XLEN, ("a thread mask must fit a register: NUM_THREADS=%0d", `VX_CFG_NUM_THREADS))
    localparam PID_BITS   = `CLOG2(`VX_CFG_NUM_THREADS / NUM_LANES);
    localparam WCTL_WIDTH = $bits(tmc_t) + $bits(split_t) + $bits(join_t);

    `UNUSED_VAR (execute_if.data.rs3_data)

    tmc_t       tmc;
    wspawn_t    wspawn;
    split_t     split;
    join_t      sjoin;
    barrier_t   bar;

    wire is_wspawn = (execute_if.data.op_type == INST_SFU_WSPAWN);
    wire is_tmc    = (execute_if.data.op_type == INST_SFU_TMC);
    wire is_pred   = (execute_if.data.op_type == INST_SFU_PRED);
    wire is_split  = (execute_if.data.op_type == INST_SFU_SPLIT);
    wire is_join   = (execute_if.data.op_type == INST_SFU_JOIN);
    wire is_bar    = (execute_if.data.op_type == INST_SFU_BAR);
    wire is_wsync  = (execute_if.data.op_type == INST_SFU_WSYNC);
`ifdef VX_CFG_EXT_RASTER_ENABLE
    wire is_forder = (execute_if.data.op_type == INST_SFU_RASTER);
`else
    wire is_forder = 1'b0;
`endif
    wire forder_release = is_forder && execute_if.data.op_args.wctl.is_cond_neg;

    wire wctl_valid;
    wire tmc_valid, split_valid, sjoin_valid, wsync_valid;

    // The last active lane's operands, and whether their thread masks are
    // empty (reduced per lane, ahead of the select), are picked by the mask's
    // own select tree rather than by an encoded lane index driving a wide mux.
    wire [NUM_LANES-1:0][2*`VX_CFG_XLEN+1:0] lane_scalars;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_scalars
        assign lane_scalars[i] = {(| execute_if.data.rs1_data[i][`VX_CFG_NUM_THREADS-1:0]),
                                  (| execute_if.data.rs2_data[i][`VX_CFG_NUM_THREADS-1:0]),
                                  execute_if.data.rs1_data[i],
                                  execute_if.data.rs2_data[i]};
    end

    wire rs1_tmask_nz, rs2_tmask_nz;
    wire [`VX_CFG_XLEN-1:0] rs1_data, rs2_data;
    VX_find_first #(
        .N       (NUM_LANES),
        .DATAW   (2*`VX_CFG_XLEN+2),
        .REVERSE (1)
    ) last_lane_sel (
        .valid_in   (execute_if.data.header.tmask),
        .data_in    (lane_scalars),
        .data_out   ({rs1_tmask_nz, rs2_tmask_nz, rs1_data, rs2_data}),
        `UNUSED_PIN (valid_out)
    );
    `UNUSED_VAR (rs1_data)

    wire not_pred = execute_if.data.op_args.wctl.is_cond_neg;

    wire [NUM_LANES-1:0] taken;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_taken
        assign taken[i] = (execute_if.data.rs1_data[i][0] ^ not_pred);
    end

    logic [`VX_CFG_NUM_THREADS-1:0] then_tmask;
    logic [`VX_CFG_NUM_THREADS-1:0] else_tmask;

    if (PID_BITS != 0) begin : g_pid
        reg [SFU_BLOCK_WARPS-1:0][2*`VX_CFG_NUM_THREADS-1:0] tmask_table;

        wire [SFU_BLOCK_NW_W-1:0] tmask_lid = wid_to_sfu_local(execute_if.data.header.wid);
        wire [2*`VX_CFG_NUM_THREADS-1:0] tmask_r = tmask_table[tmask_lid];

        always @(*) begin
            {else_tmask, then_tmask} = execute_if.data.header.sop ? '0 : tmask_r;
            then_tmask[execute_if.data.header.pid * NUM_LANES +: NUM_LANES] = taken & execute_if.data.header.tmask;
            else_tmask[execute_if.data.header.pid * NUM_LANES +: NUM_LANES] = ~taken & execute_if.data.header.tmask;
        end

        always @(posedge clk) begin
            if (execute_if.valid) begin
                tmask_table[tmask_lid] <= {else_tmask, then_tmask};
            end
        end
    end else begin : g_no_pid
        assign then_tmask = taken & execute_if.data.header.tmask;
        assign else_tmask = ~taken & execute_if.data.header.tmask;
    end

    wire has_then = (then_tmask != 0);
    wire has_else = (else_tmask != 0);

    // tmc / pred

    wire [`VX_CFG_NUM_THREADS-1:0] pred_mask = has_then ? then_tmask : rs2_data[`VX_CFG_NUM_THREADS-1:0];
    assign tmc.tmask = is_pred ? pred_mask : rs1_data[`VX_CFG_NUM_THREADS-1:0];

    // split

    wire [`CLOG2(`VX_CFG_NUM_THREADS+1)-1:0] then_tmask_cnt, else_tmask_cnt;
    `POP_COUNT(then_tmask_cnt, then_tmask);
    `POP_COUNT(else_tmask_cnt, else_tmask);
    wire then_first = (then_tmask_cnt <= else_tmask_cnt);
    wire [`VX_CFG_NUM_THREADS-1:0] taken_tmask = then_first ? then_tmask : else_tmask;
    wire [`VX_CFG_NUM_THREADS-1:0] ntaken_tmask = then_first ? else_tmask : then_tmask;

    assign split_valid      = wctl_valid && is_split;
    assign split.is_dvg     = has_then && has_else;
    assign split.then_tmask = taken_tmask;
    assign split.else_tmask = ntaken_tmask;
    assign split.next_pc    = execute_if.data.header.PC + from_fullPC(`VX_CFG_XLEN'(4));

    // join

    assign sjoin_valid      = wctl_valid && is_join;
    assign sjoin.tmask      = then_tmask | else_tmask;
    assign sjoin.stack_ptr  = rs1_data[DV_STACK_SIZEW-1:0];

    // barrier

    wire [BAR_ADDR_W-1:0] wctl_bar_addr;
    `CONCAT(wctl_bar_addr, rs1_data[NW_BITS-1:0], rs1_data[BAR_ID_SHIFT +: NB_BITS], NW_BITS, NB_BITS)

    // expect_tx variant of barrier_arrive: rs2[31]=1 flags pre-registration
    // of pending transaction events. Routed through the existing event path
    // (is_event + phase=1) so VX_bar_unit's increment branch handles it.
    wire is_tx_expect   = is_bar
                       && execute_if.data.op_args.wctl.is_bar_arrive
                       && rs2_data[31];

    assign bar.id       = rs1_data[BAR_ID_SHIFT +: NB_BITS];
    assign bar.is_event = is_tx_expect;
    assign bar.is_sync  = execute_if.data.op_args.wctl.is_sync_bar;
    assign bar.is_global= rs1_data[31];
`ifdef VX_BAR_ARRIVE_TX_ENABLE
    // an expect_tx with rs2[30] also arrives, after adding its transactions;
    // rs2[29:16] is the barrier's arrival count (arrive.expect_tx)
    localparam ARRIVE_TX_SHIFT = 16;
    `STATIC_ASSERT(BAR_SIZE_W <= ARRIVE_TX_SHIFT && BAR_LOCAL_W <= 14, ("arrive.expect_tx fields overlap"))
    wire is_tx_arrive   = is_tx_expect && rs2_data[30];
    assign bar.is_arrive= (execute_if.data.op_args.wctl.is_bar_arrive && ~rs2_data[31]) || execute_if.data.op_args.wctl.is_sync_bar
                       || is_tx_arrive;
    assign bar.arrive_m1 = rs2_data[ARRIVE_TX_SHIFT +: BAR_LOCAL_W] - BAR_LOCAL_W'(1);
`else
    // expect_tx is not a normal arrival (it does not advance arrive_count)
    assign bar.is_arrive= (execute_if.data.op_args.wctl.is_bar_arrive && ~rs2_data[31]) || execute_if.data.op_args.wctl.is_sync_bar;
`endif
    // expect_tx → phase=1 (attach/increment)
    assign bar.phase    = is_tx_expect ? 1'b1 : rs2_data[0];
    // For expect_tx: size_m1 carries (count - 1); for normal arrive: (num_warps - 1).
    // bar_unit will + 1 when consuming on the event path so the actual increment is `count`.
    assign bar.size_m1  = rs2_data[BAR_SIZE_W-1:0] - BAR_SIZE_W'(1);

    // wspawn

    wire wspawn_clamp = (| rs1_data[`VX_CFG_XLEN-1:NW_BITS+1]);
    wire [`VX_CFG_NUM_WARPS-1:0] wspawn_wmask;
    for (genvar i = 0; i < `VX_CFG_NUM_WARPS; ++i) begin : g_wspawn_wmask
        assign wspawn_wmask[i] = (wspawn_clamp || ((NW_BITS+1)'(i) < rs1_data[NW_BITS:0])) && (i != execute_if.data.header.wid);
    end
    assign wspawn.wmask = wspawn_wmask;
    assign wspawn.pc    = from_fullPC(rs2_data);

    // Scheduler response setup

    assign warp_ctl_if.dvstack_wid = execute_if.data.header.wid;

    // WSYNC: hold execute until this warp's pipeline is drained (alm_empty=1
    // means only WSYNC itself is pending — all prior instructions committed).
    wire pending_alm_empty = warp_ctl_if.warp_pending_alm_empty[wid_to_sfu_local(execute_if.data.header.wid)];
    wire wsync_drain = execute_if.valid && is_wsync && !pending_alm_empty;

    // BAR (vx_barrier or vx_barrier_arrive) is a workgroup-scope memory barrier
    // too: the warp's earlier instructions must have reached the LSU, and every
    // request ahead of the barrier must have left the LSU blocks for the L1,
    // or reached LMEM. TCU reads and DXA writes reach LMEM around the LSU
    // queue, so with them (or row engines) lsu_store_empty also waits for the
    // last pass of each earlier local write.
    // FRAG_RELEASE hands the pixel to the next fragment, so the merge it closes
    // must have drained the same way, local writes included: the next
    // fragment's warp is another warp, and the TCU or DXA could read them.
    // Only the LSU blocks that serve the warp hold its requests: the block of
    // its issue slot, and block 0 when the TCU blocks share that block's port.
    // Another block's requests are other warps' and order nothing of this
    // warp's; waiting on them would hold this SFU block's queue, and the warps
    // of the issue slot behind it, while other slots keep their blocks busy.
    // The warp's own blocks release the hold: their requests wait only on
    // memory, never on an SFU op queued behind the barrier.
    localparam LSU_BLOCK_BITS = `CLOG2(`VX_CFG_NUM_LSU_BLOCKS);
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] warp_lsu_blocks;
    if (LSU_BLOCK_BITS != 0) begin : g_warp_lsu_blocks
        wire [LSU_BLOCK_BITS-1:0] lsu_block = execute_if.data.header.wid[LSU_BLOCK_BITS-1:0];
        for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_block
        `ifdef TCU_META_ENABLE
            localparam TCU_SHARED = (i == 0) && (`VX_CFG_NUM_LSU_BLOCKS != `VX_CFG_NUM_TCU_BLOCKS);
        `else
            localparam TCU_SHARED = 0;
        `endif
            assign warp_lsu_blocks[i] = (lsu_block == LSU_BLOCK_BITS'(i)) || TCU_SHARED;
        end
    end else begin : g_warp_lsu_block
        assign warp_lsu_blocks = 1'b1;
    end
    // Arrive does not stall its warp. Only a blocking barrier can leave
    // other warps' reads in flight once all requests have been accepted.
    wire scoped_bar = (`VX_CFG_BAR_DRAIN_SCOPE != 0) && is_bar && !execute_if.data.op_args.wctl.is_bar_arrive;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] sched_drained = scoped_bar ? warp_ctl_if.lsu_sched_sent
                                                               : warp_ctl_if.lsu_sched_empty;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] mmu_drained;
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_mmu_drained
        assign mmu_drained[i] = (& warp_ctl_if.mmu_empty[2 * i +: 2]);
    end
    wire mem_drained = pending_alm_empty
                    && (& (sched_drained | ~warp_lsu_blocks))
                    && (& (warp_ctl_if.lsu_store_empty | ~warp_lsu_blocks))
                    && (& (mmu_drained | ~warp_lsu_blocks));
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // WG_WAIT orders nothing of its own warp's, so the warp's WGMMAs stay in flight.
    wire is_bar_drain = is_bar && ~execute_if.data.op_args.wctl.no_drain;
`else
    wire is_bar_drain = is_bar;
`endif
    wire bar_drain = execute_if.valid && (is_bar_drain || forder_release) && !mem_drained;

    // Barriers, wspawn, warp retirement and the merge-order ops are core-wide
    // requests to the shared unit. Only a barrier arrive writes a result, the
    // barrier phase, so it alone completes once the unit has served it; every
    // other request is posted, completing as it is accepted, and the warp
    // resumes through its unlock path.
    wire bar_rsp_valid = is_bar && execute_if.data.op_args.wctl.is_bar_arrive;
    // tmc.tmask == 0; a predicate mask with active then-lanes is never empty
    wire is_exit   = (is_tmc && ~rs1_tmask_nz) || (is_pred && ~has_then && ~rs2_tmask_nz);
    wire is_shared = execute_if.data.header.eop && (is_bar || is_wspawn || is_exit || is_forder);
    wire sh_posted = is_shared && ~bar_rsp_valid;

    // Ready is decided from the opcode: whether a tmc/pred exits depends on its
    // operand mask, so every tmc/pred waits for room for a posted request.
    wire may_share = execute_if.data.header.eop && (is_bar || is_wspawn || is_tmc || is_pred || is_forder);
    wire may_post  = may_share && ~bar_rsp_valid;

    // an exit is retired by the shared unit, which deactivates the warp itself
    assign tmc_valid = wctl_valid && (is_tmc || is_pred) && !is_shared;

    localparam SH_IDLE = 2'd0, SH_WAIT = 2'd1, SH_DONE = 2'd2;
    reg [1:0] sh_state;
    reg       sh_phase;

    warp_shared_req_t sh_req;
`ifdef VX_CFG_EXT_RASTER_ENABLE
    assign sh_req.kind     = is_bar    ? WSH_BAR :
                             is_wspawn ? WSH_WSPAWN :
                             is_forder ? (forder_release ? WSH_FRELEASE : WSH_FWAIT) :
                                         WSH_EXIT;
`else
    assign sh_req.kind     = is_bar    ? WSH_BAR :
                             is_wspawn ? WSH_WSPAWN :
                                         WSH_EXIT;
`endif
    assign sh_req.has_rsp  = ~sh_posted;
    assign sh_req.wid      = execute_if.data.header.wid;
    assign sh_req.bar      = bar;
    assign sh_req.bar_addr = wctl_bar_addr;
    assign sh_req.wspawn   = wspawn;
    assign sh_req.mscratch = warp_ctl_if.mscratch;

    // A sole requester reaches the shared unit directly and is answered in the
    // cycle it asks; with several, requests are registered toward the unit's
    // arbiter and answered two cycles later.
    localparam SH_DIRECT = (`VX_CFG_NUM_SFU_BLOCKS == 1);

    wire rsp_buf_ready;
    // a posted or directly answered request is sent only in the cycle its instruction completes
    wire sh_req_valid = execute_if.valid && is_shared && (sh_state == SH_IDLE) && !bar_drain
                     && ((!sh_posted && !SH_DIRECT) || rsp_buf_ready);
    wire sh_req_ready;

    if (SH_DIRECT) begin : g_sh_direct
        assign warp_shared_if.req_valid = sh_req_valid;
        assign warp_shared_if.req_data  = sh_req;
        assign sh_req_ready = warp_shared_if.req_ready;
    end else begin : g_sh_buf
        VX_elastic_buffer #(
            .DATAW   ($bits(warp_shared_req_t)),
            .SIZE    (2),
            .OUT_REG (1)
        ) sh_req_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (sh_req_valid),
            .ready_in  (sh_req_ready),
            .data_in   (sh_req),
            .data_out  (warp_shared_if.req_data),
            .valid_out (warp_shared_if.req_valid),
            .ready_out (warp_shared_if.req_ready)
        );
    end

    wire sh_req_fire = sh_req_valid && sh_req_ready;
    wire sh_can_req  = (sh_state == SH_IDLE) && !bar_drain && sh_req_ready;
    // a direct request is answered in the cycle it is sent, so it never waits
    wire sh_ok = ~may_share || (sh_state == SH_DONE)
              || (!SH_DIRECT && (sh_state == SH_WAIT) && warp_shared_if.rsp_valid)
              || (sh_can_req && (may_post || SH_DIRECT));
    wire exec_ok = rsp_buf_ready && !wsync_drain && sh_ok && (may_share || !bar_drain);
    assign execute_if.ready = exec_ok;

    wire execute_fire = execute_if.valid && execute_if.ready;
    assign wctl_valid = execute_fire && execute_if.data.header.eop;

`ifdef SIMULATION
    // A local arrival count - 1 is kept in BAR_SIZE_W bits, an arrive.expect_tx's
    // in BAR_LOCAL_W bits: a larger count would complete the generation early
    // here and never in SimX. The count is of arrivals, not warps: a warp may
    // arrive more than once. A global barrier's participants are the device's
    // cores, each arriving once, so a larger count never completes.
    wire bar_arrive_fire = wctl_valid && is_bar && bar.is_arrive;
    wire [31:0] bar_count = rs2_data[31:0];
`ifdef VX_BAR_ARRIVE_TX_ENABLE
    wire [31:0] tx_arrivals = 32'(rs2_data[ARRIVE_TX_SHIFT +: 14]);
    `RUNTIME_ASSERT (~(bar_arrive_fire && is_tx_arrive)
                  || (tx_arrivals >= 32'd1 && tx_arrivals <= (32'd1 << BAR_LOCAL_W)),
        ("%t: %s: arrive.expect_tx arrival count %0d out of range", $time, INSTANCE_ID, tx_arrivals))
    wire bar_plain_arrive = bar_arrive_fire && ~is_tx_arrive;
`else
    wire bar_plain_arrive = bar_arrive_fire;
`endif
    `RUNTIME_ASSERT (~(bar_plain_arrive && ~bar.is_global)
                  || (bar_count >= 32'd1 && bar_count <= (32'd1 << BAR_SIZE_W)),
        ("%t: %s: barrier arrival count %0d out of range", $time, INSTANCE_ID, bar_count))
    `RUNTIME_ASSERT (~(bar_plain_arrive && bar.is_global)
                  || (bar_count >= 32'd1 && bar_count <= 32'(`VX_CFG_NUM_CORES * `VX_CFG_NUM_CLUSTERS)),
        ("%t: %s: global barrier arrival count %0d out of range", $time, INSTANCE_ID, bar_count))
`endif

    always @(posedge clk) begin
        if (reset) begin
            sh_state <= SH_IDLE;
        end else begin
            case (sh_state)
                SH_IDLE: begin
                    if (sh_req_fire && !sh_posted && !execute_fire) begin
                        sh_state <= warp_shared_if.rsp_valid ? SH_DONE : SH_WAIT;
                    end
                end
                SH_WAIT: begin
                    if (warp_shared_if.rsp_valid) begin
                        sh_state <= execute_fire ? SH_IDLE : SH_DONE;
                    end
                end
                default: begin
                    if (execute_fire) begin
                        sh_state <= SH_IDLE;
                    end
                end
            endcase
        end
        if (warp_shared_if.rsp_valid) begin
            sh_phase <= warp_shared_if.rsp_phase;
        end
    end

    // A barrier arrival waits only for its own drain, not for the barrier; a
    // release resumes once the merge it closes has drained. A FRAG_WAIT resumes
    // when the scheduler admits it to the merge.
    assign wsync_valid = wctl_valid && (is_wsync
                                     || (is_bar && execute_if.data.op_args.wctl.is_bar_arrive)
                                     || forder_release);

    VX_pipe_register #(
        .DATAW (4 + NW_WIDTH + WCTL_WIDTH),
        .RESETW (1)
    ) wctl_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({
            tmc_valid,
            split_valid,
            sjoin_valid,
            wsync_valid,
            execute_if.data.header.wid,
            tmc,
            split,
            sjoin
        }),
        .data_out ({
            warp_ctl_if.tmc_valid,
            warp_ctl_if.split_valid,
            warp_ctl_if.sjoin_valid,
            warp_ctl_if.wsync_valid,
            warp_ctl_if.wid,
            warp_ctl_if.tmc,
            warp_ctl_if.split,
            warp_ctl_if.sjoin
        })
    );

    // Send result

    wire rsp_phase = warp_shared_if.rsp_valid ? warp_shared_if.rsp_phase : sh_phase;
    wire [DV_STACK_SIZEW-1:0] dvstack_ptr_r;
    wire bar_rsp_valid_r;
    wire bar_phase_r;

    VX_elastic_buffer #(
        .DATAW ($bits(header_t) + DV_STACK_SIZEW + 1 + 1),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (execute_if.valid && exec_ok),
        .ready_in  (rsp_buf_ready),
        .data_in   ({execute_if.data.header, warp_ctl_if.dvstack_ptr, rsp_phase, bar_rsp_valid}),
        .data_out  ({result_if.data.header,  dvstack_ptr_r,           bar_phase_r, bar_rsp_valid_r}),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );

    // Result data
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_result_if
        assign result_if.data.data[i] = bar_rsp_valid_r ? `VX_CFG_XLEN'(bar_phase_r) : `VX_CFG_XLEN'(dvstack_ptr_r);
    end

endmodule
