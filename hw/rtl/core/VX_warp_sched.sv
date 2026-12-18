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

// The warp scheduler of one frontend slice: the state of the slice's warps
// (wid = {wfs, slice_id}), its warp selection and a fetch request to the
// slice's fetch unit, which names warps by wfs. FU block port q carries the
// traffic of the local warps with wfs mod PORTS == q, addressed by core-wide wid;
// core-wide events arrive through sched_if already localized.
module VX_warp_sched import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,
    input wire [FETCH_FSW_W-1:0] slice_id,

    VX_slice_sched_if.slave sched_if,

    // ALU ports
    input sched_branch_t [FETCH_ALU_PORTS-1:0] branch,

    // SFU ports
    input sched_wctl_t [FETCH_SFU_PORTS-1:0] wctl,
    input wire [FETCH_SFU_PORTS-1:0][NW_WIDTH-1:0] dvstack_wid,
    output wire [FETCH_SFU_PORTS-1:0][DV_STACK_SIZEW-1:0] dvstack_ptr,
    output wire [FETCH_SFU_PORTS-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] dvstack_mscratch,
    input wire [FETCH_SFU_PORTS-1:0][NW_WIDTH-1:0] csr_rd_wid,
    output wire sched_csr_rd_t [FETCH_SFU_PORTS-1:0] csr_rd,
    input sched_csr_wr_t [FETCH_SFU_PORTS-1:0] csr_wr,
`ifdef VX_SCHED_UNLOCK_ENABLE
    input wire [FETCH_SFU_PORTS-1:0] sched_unlock_valid,
    input wire [FETCH_SFU_PORTS-1:0][NW_WIDTH-1:0] sched_unlock_wid,
`endif

    // per-warp pipeline events, indexed by wfs
    VX_decode_sched_if.slave decode_sched_if,
    input wire [PER_FETCH_WARPS-1:0] issued,
    input wire [PER_FETCH_WARPS-1:0] committed,
    input wire [PER_FETCH_WARPS-1:0] ibuf_pop,
    output wire [PER_FETCH_WARPS-1:0] pending_alm_empty,

    // fetch request
    VX_schedule_if.master   schedule_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam SW      = PER_FETCH_WARPS;
    localparam LW      = FETCH_WFS_W;
    localparam NPA     = FETCH_ALU_PORTS;
    localparam NPS     = FETCH_SFU_PORTS;
    localparam NPS_BITS = `CLOG2(NPS);
    localparam PSW     = SW / NPS;           // warps per SFU port
    localparam KW      = `LOG2UP(PSW);
    localparam IFL_W   = $clog2(FETCH_INFLIGHT + 1);

    `STATIC_ASSERT((FETCH_INFLIGHT >= 1) && `IS_POW2(FETCH_INFLIGHT), ("invalid parameter: VX_CFG_FETCH_INFLIGHT must be a power of two"))
`ifdef VX_CFG_EXT_C_ENABLE
    `STATIC_ASSERT(`VX_CFG_FETCH_REQ_BUF != 0, ("RVC requires the scheduler request buffer"))
    `STATIC_ASSERT(!FETCH_AHEAD, ("invalid parameter: VX_CFG_FETCH_INFLIGHT > 1 fetches 4-byte words ahead, which compressed instructions break"))
`endif

    `UNUSED_VAR (schedule_if.ibuf_pop)

    // wfs -> SFU port-local index
    function automatic logic [KW-1:0] wfs_to_k(input logic [LW-1:0] wfs);
        wfs_to_k = KW'(wfs >> NPS_BITS);
    endfunction

    wire [LW-1:0] dec_lid = decode_sched_if.wid[LW-1:0];
    if (NW_WIDTH > LW) begin : g_dec_wid_unused
        `UNUSED_VAR (decode_sched_if.wid[NW_WIDTH-1:LW])
    end

    wire [NPA-1:0][LW-1:0] br_lid;
    for (genvar q = 0; q < NPA; ++q) begin : g_br_lid
        assign br_lid[q] = wid_to_wfs(branch[q].wid);
        `UNUSED_VAR (wid_to_fsw(branch[q].wid))
    end

    wire [NPS-1:0][LW-1:0] ctl_lid, csr_rd_lid, csr_wr_lid;
`ifdef VX_SCHED_UNLOCK_ENABLE
    wire [NPS-1:0][LW-1:0] unlock_lid;
`endif

    // split/join, one stack per SFU port over the port's warps
    wire [NPS-1:0]                join_valid;
    wire [NPS-1:0]                join_is_dvg;
    wire [NPS-1:0]                join_is_else;
    wire [NPS-1:0][KW-1:0]        join_k;
    wire [NPS-1:0][`VX_CFG_NUM_THREADS-1:0] join_tmask;
    wire [NPS-1:0][PC_BITS-1:0]   join_pc;

    for (genvar q = 0; q < NPS; ++q) begin : g_sfu_ports
        assign ctl_lid[q]    = wid_to_wfs(wctl[q].wid);
        assign csr_rd_lid[q] = wid_to_wfs(csr_rd_wid[q]);
        assign csr_wr_lid[q] = wid_to_wfs(csr_wr[q].wid);
        `UNUSED_VAR ({wid_to_fsw(wctl[q].wid), wid_to_fsw(csr_rd_wid[q]), wid_to_fsw(csr_wr[q].wid), wid_to_fsw(dvstack_wid[q])})
    `ifdef VX_SCHED_UNLOCK_ENABLE
        assign unlock_lid[q] = wid_to_wfs(sched_unlock_wid[q]);
        `UNUSED_VAR (wid_to_fsw(sched_unlock_wid[q]))
    `endif

        VX_split_join #(
            .INSTANCE_ID ((NPS > 1) ? `SFORMATF(("%s-splitjoin%0d", INSTANCE_ID, q)) : `SFORMATF(("%s-splitjoin", INSTANCE_ID))),
            .NUM_WARPS   (PSW),
            .WID_W       (KW),
            .OUT_REG     (1)
        ) split_join (
            .clk         (clk),
            .reset       (reset),
            .split_valid (wctl[q].split_valid),
            .sjoin_valid (wctl[q].sjoin_valid),
            .wid         (wfs_to_k(ctl_lid[q])),
            .split       (wctl[q].split),
            .sjoin       (wctl[q].sjoin),
            .join_valid  (join_valid[q]),
            .join_is_dvg (join_is_dvg[q]),
            .join_is_else(join_is_else[q]),
            .join_wid    (join_k[q]),
            .join_tmask  (join_tmask[q]),
            .join_pc     (join_pc[q]),
            .stack_wid   (wfs_to_k(wid_to_wfs(dvstack_wid[q]))),
            .stack_ptr   (dvstack_ptr[q])
        );
    end

    wire [SW-1:0] active_warps, stalled_warps;
    wire [SW-1:0][`VX_CFG_NUM_THREADS-1:0] thread_masks;
    wire [SW-1:0][PC_BITS-1:0] warp_pcs;
    wire [SW-1:0] ibuf_full;
    wire [SW-1:0] pending_empty;
    wire [SW-1:0] cand_onehot;
    wire          cand_valid;
    wire          sched_fire;

    // fetch ahead, per warp: no fetch in flight; one more may be picked ahead
    wire [SW-1:0] fetch_idle, fetch_ahead_ok;
    wire fetch_spec_t [SW-1:0] fetch_specs;

    wire [SW-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] mscratch;
    wire [SW-1:0][`VX_CFG_XLEN-1:0] mstatus, mepc;
    wire [SW-1:0][TRAP_CAUSE_BITS-1:0] mcause;

    for (genvar l = 0; l < SW; ++l) begin : g_warps
        localparam [LW-1:0] LID = LW'(l);
        localparam QA = l % NPA;
        localparam QS = l % NPS;
        localparam [KW-1:0] K = KW'(l / NPS);

        if (FETCH_AHEAD) begin : g_fetch_ahead
            // Fetches between pick and decode, the position of the next one in
            // its run, the run, the warp's stream, and whether fetches of an
            // older stream may still be in flight: the stream id is one bit,
            // so a squashed warp is picked again only once they have all left.
            reg [IFL_W-1:0]        inflight_r;
            reg [FETCH_SEQ_W-1:0]  seq_r;
            reg                    run_r;
            reg [FETCH_STRM_W-1:0] strm_r;
            reg                    drain_r;

            wire fetch_pick   = sched_fire && cand_onehot[l];
            wire fetch_leave  = decode_sched_if.valid && (dec_lid == LID);
            wire fetch_squash = fetch_leave && decode_sched_if.squash;

            always @(posedge clk) begin
                if (reset) begin
                    inflight_r <= '0;
                    seq_r      <= '0;
                    run_r      <= 1'b0;
                    strm_r     <= '0;
                    drain_r    <= 1'b0;
                end else begin
                    inflight_r <= inflight_r + IFL_W'(fetch_pick) - IFL_W'(fetch_leave);
                    if (fetch_pick) begin
                        seq_r   <= fetch_idle[l] ? FETCH_SEQ_W'(1) : (seq_r + FETCH_SEQ_W'(1));
                        run_r   <= run_r ^ fetch_idle[l];
                        drain_r <= 1'b0;
                    end
                    if (fetch_squash) begin
                        strm_r  <= strm_r + FETCH_STRM_W'(1);
                        drain_r <= 1'b1;
                    end
                end
            end

        `ifdef VX_CFG_VM_ENABLE
            // A fetch ahead stays in the page of the fetch before it: one that is
            // later dropped must not take a translation fault, which the MMU
            // reports and never answers.
            wire page_ok = (warp_pcs[l][`VX_VM_PAGE_LOG2_SIZE-(`VX_CFG_XLEN-PC_BITS)-1:0] != '0);
        `else
            wire page_ok = 1'b1;
        `endif

            assign fetch_idle[l]     = (inflight_r == '0);
            assign fetch_ahead_ok[l] = ~drain_r && (inflight_r != IFL_W'(FETCH_INFLIGHT)) && page_ok;
            assign fetch_specs[l]    = '{seq: fetch_idle[l] ? FETCH_SEQ_W'(0) : seq_r, strm: strm_r,
                                         run: run_r ^ fetch_idle[l], first: fetch_idle[l]};

            `RUNTIME_ASSERT(~fetch_leave || (inflight_r != '0),
                ("%t: %s fetch left with none in flight, wid=%0d", $time, INSTANCE_ID, wfs_to_wid(LID, slice_id)))
        end else begin : g_fetch_single
            assign fetch_idle[l]     = 1'b1;
            assign fetch_ahead_ok[l] = 1'b0;
            assign fetch_specs[l]    = '0;
        end

        VX_warp_sched_ctx #(
            .INSTANCE_ID (INSTANCE_ID)
        ) warp_ctx (
            .clk               (clk),
            .reset             (reset),
            .lid               (LID),
            .slice_id          (slice_id),
            .cta_hit           (sched_if.cta_fire && (sched_if.cta_lid == LID)),
            .cta_init          (sched_if.cta_init),
            .cta_PC            (sched_if.cta_PC),
            .cta_tmask         (sched_if.cta_tmask),
            .cta_param         (sched_if.cta_param),
            .wspawn_apply      (sched_if.wspawn_apply),
            .wspawn_sel        (sched_if.wspawn_wmask[l]),
            .wspawn_src_hit    (sched_if.wspawn_src && (sched_if.wspawn_src_lid == LID)),
            .wspawn_pc         (sched_if.wspawn_pc),
            .wspawn_mscratch   (sched_if.wspawn_mscratch),
            .bar_unlock_valid  (sched_if.bar_unlock_valid),
            .bar_unlock_sel    (sched_if.bar_unlock_mask[l]),
            .retire_hit        (sched_if.retire_valid && (sched_if.retire_lid == LID)),
            .mtvec             (sched_if.mtvec),
            .dec_hit           (decode_sched_if.valid && (dec_lid == LID)),
            .dec_drop          (decode_sched_if.drop),
            .dec_squash        (decode_sched_if.squash),
            .dec_PC            (decode_sched_if.PC),
            .dec_unlock        (decode_sched_if.unlock),
            .dec_group_next    (decode_sched_if.group_next),
            .dec_fs_dirty      (decode_sched_if.fs_dirty),
        `ifdef VX_CFG_EXT_C_ENABLE
            .dec_is_rvc        (decode_sched_if.is_rvc),
        `endif
            .branch            (branch[QA]),
            .br_hit            (branch[QA].valid && (br_lid[QA] == LID)),
            .wctl              (wctl[QS]),
            .ctl_hit           (ctl_lid[QS] == LID),
            .csr_wr            (csr_wr[QS]),
            .csr_wr_hit        (csr_wr_lid[QS] == LID),
        `ifdef VX_SCHED_UNLOCK_ENABLE
            .unlock_hit        (sched_unlock_valid[QS] && (unlock_lid[QS] == LID)),
        `endif
            .join_hit          (join_valid[QS] && (join_k[QS] == K)),
            .join_is_dvg       (join_is_dvg[QS]),
            .join_is_else      (join_is_else[QS]),
            .join_tmask        (join_tmask[QS]),
            .join_pc           (join_pc[QS]),
            .sched_fire        (sched_fire),
            .sched_sel         (cand_onehot[l]),
            .ibuf_pop          (ibuf_pop[l]),
            .issued            (issued[l]),
            .committed         (committed[l]),
            .active            (active_warps[l]),
            .stalled           (stalled_warps[l]),
            .tmask             (thread_masks[l]),
            .pc                (warp_pcs[l]),
            .ibuf_full         (ibuf_full[l]),
            .pending_empty     (pending_empty[l]),
            .pending_alm_empty (pending_alm_empty[l]),
            .mscratch          (mscratch[l]),
            .mstatus           (mstatus[l]),
            .mepc              (mepc[l]),
            .mcause            (mcause[l]),
            .fs_off            (decode_sched_if.fs_off[l]),
            .ibuf_room         (decode_sched_if.ibuf_room[l])
        );
    end

    // the slice's lowest ready warp
    wire [SW-1:0] ready_warps     = active_warps & ~stalled_warps;
    wire [SW-1:0] preferred_warps = ready_warps & ~ibuf_full;
`ifndef L1_ENABLE
    // without L1, the icache must never stall: it shares the bus with dcache responses
    wire [SW-1:0] full_warps     = preferred_warps;
    wire [SW-1:0] schedule_warps = preferred_warps;
    `UNUSED_VAR (sched_if.slice_ibuf_full)
`else
    // With fetch ahead, reserve a slot for every pick so an arriving
    // instruction cannot block other responses in the slice.
    wire [SW-1:0] full_warps     = FETCH_AHEAD ? preferred_warps : ready_warps;
    wire [SW-1:0] schedule_warps = (& sched_if.slice_ibuf_full) ? full_warps : preferred_warps;
`endif

    // With fetch ahead a warp with a fetch in flight is not picked again, unless
    // it is the only runnable warp of the slice, has room in its window and its
    // buffer, and no squash to drain. With other warps runnable they fill its
    // gaps, and the fetches it would drop at its next branch would take icache
    // bandwidth from them.
    wire [SW-1:0] pick_warps, pick_room_warps, pick_full_warps;
    if (FETCH_AHEAD) begin : g_pick_ahead
        wire one_ready = ((ready_warps & (ready_warps - SW'(1))) == '0);
        wire [SW-1:0] ahead_warps = preferred_warps & fetch_ahead_ok & {SW{one_ready}};
        assign pick_room_warps = (preferred_warps & fetch_idle) | ahead_warps;
        assign pick_full_warps = (full_warps & fetch_idle) | ahead_warps;
        assign pick_warps      = (schedule_warps & fetch_idle) | ahead_warps;
    end else begin : g_pick_single
        assign pick_room_warps = preferred_warps;
        assign pick_full_warps = full_warps;
        assign pick_warps      = schedule_warps;
        `UNUSED_VAR ({fetch_idle, fetch_ahead_ok})
        `UNUSED_VAR ({decode_sched_if.drop, decode_sched_if.squash, decode_sched_if.PC})
    end

    wire [`UP(FETCH_WFS_BITS)-1:0] cand_index;
    VX_priority_encoder #(
        .N (SW)
    ) wid_select (
        .data_in   (pick_warps),
        .index_out (cand_index),
        .valid_out (cand_valid),
        .onehot_out(cand_onehot)
    );
    wire [LW-1:0] cand_lid = LW'(cand_index);

    // CTA CSRs and CTA ids, one store per SFU port over the port's warps
    wire [NPS-1:0][NCTA_WIDTH-1:0] port_cta_id;

    for (genvar q = 0; q < NPS; ++q) begin : g_csr_cta
        wire [LW-1:0] warp_waddr = sched_if.warp_waddr;
        wire [LW-1:0] id_waddr   = sched_if.id_waddr;

        VX_csr_cta #(
            .NUM_WARPS (PSW)
        ) csr_cta (
            .clk          (clk),
            .reset        (reset),
            .warp_write   (sched_if.warp_write && ((32'(warp_waddr) % NPS) == q)),
            .warp_waddr   (wfs_to_k(warp_waddr)),
            .warp_wdata   (sched_if.warp_wdata),
            .id_write     (sched_if.id_write && ((32'(id_waddr) % NPS) == q)),
            .id_waddr     (wfs_to_k(id_waddr)),
            .id_wdata     (sched_if.id_wdata),
            .rd_lid       (wfs_to_k(csr_rd_lid[q])),
            .rd_cta_rank  (csr_rd[q].cta_rank),
            .rd_lane      (csr_rd[q].cta_lane),
            .sched_lid    (wfs_to_k(cand_lid)),
            .sched_cta_id (port_cta_id[q])
        );

        assign csr_rd[q].thread_mask = thread_masks[csr_rd_lid[q]];
        assign csr_rd[q].mscratch    = mscratch[csr_rd_lid[q]];
        assign csr_rd[q].mstatus     = mstatus[csr_rd_lid[q]];
        assign csr_rd[q].mepc        = mepc[csr_rd_lid[q]];
        assign csr_rd[q].mcause      = `VX_CFG_XLEN'(mcause[csr_rd_lid[q]]);

        assign dvstack_mscratch[q]   = mscratch[wid_to_wfs(dvstack_wid[q])];
    end

    wire [NCTA_WIDTH-1:0] cand_cta_id = port_cta_id[32'(cand_lid) % NPS];

    wire sched_ready;
    assign sched_fire = cand_valid && sched_ready;

    wire [UUID_WIDTH-1:0] sched_uuid;
`ifdef UUID_ENABLE
    VX_uuid_gen #(
        .NUM_WARPS (SW)
    ) uuid_gen (
        .clk     (clk),
        .reset   (reset),
        .core_id (core_id),
        .incr    (sched_fire),
        .wid     (wfs_to_wid(cand_lid, slice_id)),
        .extra   (decode_sched_if.valid && decode_sched_if.group_next),
        .extra_lid (dec_lid),
        .uuid    (sched_uuid)
    );
`else
    assign sched_uuid = '0;
    `UNUSED_VAR (core_id)
`endif

    localparam SCHED_DATAW = `VX_CFG_NUM_THREADS + PC_BITS + NW_WIDTH + NCTA_WIDTH + UUID_WIDTH;
    localparam SPEC_DATAW  = FETCH_AHEAD ? $bits(fetch_spec_t) : 0;

    wire [SCHED_DATAW+SPEC_DATAW-1:0] sched_data_in, sched_data_out;
    wire [SCHED_DATAW-1:0] cand_data = {thread_masks[cand_lid], warp_pcs[cand_lid], NW_WIDTH'(cand_lid), cand_cta_id, sched_uuid};
    if (FETCH_AHEAD) begin : g_sched_spec
        assign sched_data_in    = {fetch_specs[cand_lid], cand_data};
        assign schedule_if.spec = sched_data_out[SCHED_DATAW +: SPEC_DATAW];
    end else begin : g_sched_nospec
        assign sched_data_in    = cand_data;
        assign schedule_if.spec = '0;
        `UNUSED_VAR (fetch_specs)
    end
    assign {schedule_if.data.tmask, schedule_if.data.PC, schedule_if.data.wid, schedule_if.data.cta_id, schedule_if.data.uuid} = sched_data_out[SCHED_DATAW-1:0];

    if (`VX_CFG_FETCH_REQ_BUF != 0) begin : g_registered
        VX_elastic_buffer #(
            .DATAW   (SCHED_DATAW + SPEC_DATAW),
            .SIZE    (2),
            .OUT_REG (1)
        ) sched_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (cand_valid),
            .ready_in  (sched_ready),
            .data_in   (sched_data_in),
            .data_out  (sched_data_out),
            .valid_out (schedule_if.valid),
            .ready_out (schedule_if.ready)
        );
    end else begin : g_bypass
        // A stalled pick must survive a higher-priority warp waking up.
        VX_bypass_buffer #(
            .DATAW (SCHED_DATAW + SPEC_DATAW)
        ) sched_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (cand_valid),
            .ready_in  (sched_ready),
            .data_in   (sched_data_in),
            .data_out  (sched_data_out),
            .valid_out (schedule_if.valid),
            .ready_out (schedule_if.ready)
        );
    end

    `ASSERT_STALL_HOLD(schedule_if.valid, schedule_if.ready, sched_data_out)

    wire schedule_if_fire = schedule_if.valid && schedule_if.ready;

    // status
    assign sched_if.active        = active_warps;
    assign sched_if.stalled       = stalled_warps;
    assign sched_if.ibuf_full     = (& ibuf_full);
    assign sched_if.pending_empty = pending_empty;

    // performance events
    for (genvar q = 0; q < NPA; ++q) begin : g_branch_valid
        assign sched_if.branch_valid[q] = branch[q].valid;
    end
    for (genvar q = 0; q < NPS; ++q) begin : g_divergence
        assign sched_if.divergence[q] = wctl[q].split_valid && wctl[q].split.is_dvg;
    end
    assign sched_if.sched_valid_room = (| pick_room_warps);
    assign sched_if.sched_valid_full = (| pick_full_warps);
    assign sched_if.sched_fire    = schedule_if_fire;
    assign sched_if.sched_tmask   = schedule_if.data.tmask;

`ifdef EXT_SCHED_TIMEOUT_DUMP
    always @(posedge clk) begin
        if (sched_if.timeout_dump) begin
            for (integer l = 0; l < SW; ++l) begin
                $display("    wid=%0d stalled=%0d pc=0x%0h tmask=%b",
                         wfs_to_wid(LW'(l), slice_id), stalled_warps[l], to_fullPC(warp_pcs[l]), thread_masks[l]);
            end
        end
    end
`endif

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        if (sched_fire) begin
            `TRACE(1, ("%t: %s dispatch: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b (#%0d)\n", $time, INSTANCE_ID,
                wfs_to_wid(cand_lid, slice_id), cand_cta_id, to_fullPC(warp_pcs[cand_lid]), thread_masks[cand_lid], sched_uuid))
        end
    end
`endif

endmodule
