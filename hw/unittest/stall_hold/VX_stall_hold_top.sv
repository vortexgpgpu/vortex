// Copyright © 2019-2026
// Licensed under the Apache License, Version 2.0.

`include "VX_define.vh"

module VX_stall_hold_top import VX_gpu_pkg::*; (
    input wire clk,
    input wire reset,
    input wire [1:0] mode,
    input wire [1:0] requests,
    input wire ready,
    input wire [1:0] workers,
    output wire [1:0] selected,
    output wire [1:0] offered
);
    VX_slice_sched_if sched();
    VX_decode_sched_if dec();
    VX_schedule_if fetch();
    assign sched.cta_fire = (mode == 0) && (^requests);
    assign sched.cta_lid = FETCH_WFS_W'(requests[1]);
    assign sched.cta_PC = PC_BITS'(requests);
    assign sched.cta_tmask = '1;
    assign sched.cta_param = '0;
    assign sched.cta_init = 0;
    assign sched.warp_write = 0;
    assign sched.warp_waddr = '0;
    assign sched.warp_wdata = '0;
    assign sched.id_write = sched.cta_fire;
    assign sched.id_waddr = sched.cta_lid;
    assign sched.id_wdata = '0;
    assign sched.wspawn_apply = 0;
    assign sched.wspawn_wmask = '0;
    assign sched.wspawn_pc = '0;
    assign sched.wspawn_src = 0;
    assign sched.wspawn_src_lid = '0;
    assign sched.wspawn_mscratch = '0;
    assign sched.bar_unlock_valid = 0;
    assign sched.bar_unlock_mask = '0;
    assign sched.retire_valid = 0;
    assign sched.retire_lid = '0;
    assign sched.slice_ibuf_full = '0;
    assign sched.mtvec = '0;
    assign dec.valid = (mode == 0) && (&requests);
    assign dec.unlock = dec.valid;
    assign dec.group_next = 0;
    assign dec.wid = '0;
    assign dec.fs_dirty = 0;
    assign dec.drop = 0;
    assign dec.squash = 0;
    assign dec.PC = '0;
    assign fetch.ready = ready;
    assign fetch.ibuf_pop = '0;

    VX_warp_sched scheduler (
        .clk(clk),
        .reset(reset),
        .core_id('0),
        .slice_id('0),
        .sched_if(sched),
        .branch('0),
        .wctl('0),
        .dvstack_wid('0),
        `UNUSED_PIN(dvstack_ptr),
        `UNUSED_PIN(dvstack_mscratch),
        .csr_rd_wid('0),
        `UNUSED_PIN(csr_rd),
        .csr_wr('0),
    `ifdef VX_SCHED_UNLOCK_ENABLE
        .sched_unlock_valid('0),
        .sched_unlock_wid('0),
    `endif
        .decode_sched_if(dec),
        .issued('0),
        .committed('0),
        .ibuf_pop('0),
        `UNUSED_PIN(pending_alm_empty),
        .schedule_if(fetch)
    );

    VX_writeback_if wb();
    VX_scoreboard_if sb();
    VX_operands_if opc();
    assign wb.valid = 0;
    assign wb.data = '0;
    assign sb.valid = (mode == 1) && (|requests);
    always_comb begin
        sb.data = '0;
        sb.data.wis = ISSUE_WIS_W'(requests[1]);
        sb.data.tmask = '1;
    end
    assign opc.ready = ready;
    VX_operands collectors (
        .clk(clk),
        .reset(reset),
        .writeback_if(wb),
        .scoreboard_if(sb),
        .operands_if(opc)
    );

    VX_mem_bus_if #(.TAG_WIDTH(UUID_WIDTH+1)) src[2]();
    VX_mem_bus_if #(.TAG_WIDTH(UUID_WIDTH+2)) dst[1]();
    for (genvar i = 0; i < 2; ++i) begin : g_src
        assign src[i].req_valid = (mode == 2) && requests[i];
        assign src[i].req_data = '0;
        assign src[i].rsp_ready = 1;
    end
    assign dst[0].req_ready = ready;
    assign dst[0].rsp_valid = 0;
    assign dst[0].rsp_data = '0;
    VX_mem_bus_arb #(
        .NUM_INPUTS(2),
        .TAG_WIDTH(UUID_WIDTH+1),
        .REQ_HOLD_STALL(1),
        .ARBITER("P")
    ) socket_arb (
        .clk(clk),
        .reset(reset),
        .bus_in_if(src),
        .bus_out_if(dst)
    );

    VX_dxa_worker_req_if launch[1]();
    VX_dxa_worker_req_if worker[2]();
    assign launch[0].valid = (mode == 3) && requests[0];
    assign launch[0].req_data = '0;
    assign launch[0].desc_data = '0;
    for (genvar i = 0; i < 2; ++i) begin : g_dst
        assign worker[i].ready = workers[i];
        assign selected[i] = worker[i].valid;
    end
    VX_dxa_dispatch #(
        .NUM_OUTPUTS(2)
    ) dispatch (
        .clk(clk),
        .reset(reset),
        .req_in(launch),
        .prefer(2'b10),
        .req_out(worker)
    );

    assign offered = (mode == 0) ? {fetch.valid, fetch.data.wid[0]}
                   : (mode == 1) ? {opc.valid, opc.data.wis[0]}
                   : {dst[0].req_valid, dst[0].req_data.tag.value[0]};
endmodule
