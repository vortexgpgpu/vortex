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

// One TCU block: the MMA datapath, the TCU_LD unit that fills its metadata
// RAM, and the WGMMA A buffer, filled through the core's LMEM port. The WGMMA
// B operand comes from the core-wide B buffer (VX_tcu_shared). With async
// WGMMA the block sits behind its front end (VX_tcu_ctl).
module VX_tcu_block import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter `STRING BLOCK_STR   = "",
    // with TCU_ASYNC: buffer the input in the block's own FIFO (the lane
    // dispatch in front passes ops straight through)
    parameter         IN_FIFO     = 0
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // MMA execute handshake observed by the core-wide WGMMA state
    VX_execute_if.tap       exec_if,
    input wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   bbuf_rs2_data,
    input wire              bbuf_ready,
    input wire              cta_conflict,
    // the A buffer's LMEM fill
    VX_mem_bus_if.master    abuf_lmem_if,
`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] abuf_stalls,
    output wire [PERF_CTR_BITS-1:0] abuf_lmem_reads,
`endif
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // the turn gate, the tile buffers' ready with the gang check and the
    // streaming A operand, from the core-wide state; this block's A-operand
    // ready and descriptor to it
    input tcu_shared_rsp_t  shared_rsp,
    output tcu_block_rsp_t  block_rsp,
`endif
`endif

`ifdef TCU_META_ENABLE
    // TCU_LD memory client of an LSU scheduler
    VX_lsu_sched_if.master  tcu_mem_if,
`endif

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // the block serves the warps with wid_to_isw(wid) == block_idx
    input wire [ISSUE_ISW_W-1:0] block_idx,
    // warp releases, registered
    output wire             unlock_valid,
    output wire [NW_WIDTH-1:0] unlock_wid,
    // a last result of this block's ops committed
    input wire              commit_valid,
    input wire [NW_WIDTH-1:0] commit_wid,
`endif

    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if
);
    `STATIC_ASSERT (`VX_CFG_NUM_TCU_BLOCKS == `VX_CFG_ISSUE_WIDTH, ("must be full issue execution"));
    `STATIC_ASSERT (`VX_CFG_NUM_TCU_LANES == `VX_CFG_NUM_THREADS, ("must be full warp execution"));

    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) core_execute_if();

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) core_result_if();

    // the ops past the async WGMMA front end
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) mma_execute_if();

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) mma_result_if();

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) in_execute_if();

    if (IN_FIFO != 0) begin : g_in_fifo
        // The block's input FIFO, two entries, as the lane-dispatch buffer it
        // replaces. An entry keeps the low 32 bits of each operand lane, all
        // the TCU reads, and rs1's lane 0 whole: TCU_LD's address.
        localparam NUM_LANES = `VX_CFG_NUM_TCU_LANES;
        localparam OPD_BITS  = NUM_LANES * `VX_CFG_XLEN;
        localparam HDR_BITS  = execute_data_bits(NUM_LANES) - 3 * OPD_BITS;
        localparam LANE32_BITS = NUM_LANES * 32;
        localparam RS1_HI_BITS = `UP(`VX_CFG_XLEN - 32);
        localparam IQ_DATAW  = HDR_BITS + 3 * LANE32_BITS + RS1_HI_BITS;

        wire [execute_data_bits(NUM_LANES)-1:0] iq_flat_in = execute_if.data;
        wire [HDR_BITS-1:0] iq_hdr_in = iq_flat_in[execute_data_bits(NUM_LANES)-1 -: HDR_BITS];
        wire [2:0][NUM_LANES-1:0][31:0] iq_opd_in;
        wire [RS1_HI_BITS-1:0] iq_rs1_hi_in;
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_iq_in
            assign iq_opd_in[0][l] = execute_if.data.rs1_data[l][31:0];
            assign iq_opd_in[1][l] = execute_if.data.rs2_data[l][31:0];
            assign iq_opd_in[2][l] = execute_if.data.rs3_data[l][31:0];
        end
`ifdef VX_CFG_XLEN_64
        assign iq_rs1_hi_in = execute_if.data.rs1_data[0][`VX_CFG_XLEN-1:32];
`else
        assign iq_rs1_hi_in = '0;
`endif

        wire [HDR_BITS-1:0] iq_hdr_out;
        wire [2:0][NUM_LANES-1:0][31:0] iq_opd_out;
        wire [RS1_HI_BITS-1:0] iq_rs1_hi_out;

        VX_elastic_buffer #(
            .DATAW   (IQ_DATAW),
            .SIZE    (2),
            .OUT_REG (1)
        ) iq (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (execute_if.valid),
            .ready_in  (execute_if.ready),
            .data_in   ({iq_hdr_in, iq_opd_in, iq_rs1_hi_in}),
            .data_out  ({iq_hdr_out, iq_opd_out, iq_rs1_hi_out}),
            .valid_out (in_execute_if.valid),
            .ready_out (in_execute_if.ready)
        );

        // The output is built as one flat word (header, then rs1, rs2 and rs3
        // lanes, as execute_t packs them) and assigned whole.
        wire [execute_data_bits(NUM_LANES)-1:0] iq_flat_out;
        assign iq_flat_out[execute_data_bits(NUM_LANES)-1 -: HDR_BITS] = iq_hdr_out;
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_iq_out
        `ifdef VX_CFG_XLEN_64
            if (l == 0) begin : g_rs1_whole
                assign iq_flat_out[2*OPD_BITS + l*`VX_CFG_XLEN +: `VX_CFG_XLEN] = {iq_rs1_hi_out, iq_opd_out[0][l]};
            end else begin : g_rs1_low
                assign iq_flat_out[2*OPD_BITS + l*`VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(iq_opd_out[0][l]);
            end
        `else
            assign iq_flat_out[2*OPD_BITS + l*`VX_CFG_XLEN +: `VX_CFG_XLEN] = iq_opd_out[0][l];
        `endif
            assign iq_flat_out[OPD_BITS + l*`VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(iq_opd_out[1][l]);
            assign iq_flat_out[l*`VX_CFG_XLEN +: `VX_CFG_XLEN] = `VX_CFG_XLEN'(iq_opd_out[2][l]);
        end
        assign in_execute_if.data = iq_flat_out;
`ifndef VX_CFG_XLEN_64
        `UNUSED_VAR (iq_rs1_hi_out)
`endif
    end else begin : g_no_in_fifo
        assign in_execute_if.valid = execute_if.valid;
        assign in_execute_if.data  = execute_if.data;
        assign execute_if.ready    = in_execute_if.ready;
    end

    wire ctl_in_ready;
    wire ctl_async_hold;

    VX_tcu_ctl #(
        .INSTANCE_ID (`SFORMATF(("%s-ctl%s", INSTANCE_ID, BLOCK_STR)))
    ) tcu_ctl (
        .clk            (clk),
        .reset          (reset),
        .block_idx      (block_idx),
        .turn           (shared_rsp.turn),
        .execute_in_if  (in_execute_if),
        .execute_out_if (mma_execute_if),
        .ctl_in_ready   (ctl_in_ready),
        .async_hold     (ctl_async_hold),
        .result_in_if   (mma_result_if),
        .result_out_if  (result_if),
        .commit_valid   (commit_valid),
        .commit_wid     (commit_wid),
        .unlock_valid   (unlock_valid),
        .unlock_wid     (unlock_wid)
    );
`else
    `UNUSED_PARAM (IN_FIFO)
    assign mma_execute_if.valid = execute_if.valid;
    assign mma_execute_if.data  = execute_if.data;
    assign execute_if.ready     = mma_execute_if.ready;

    assign result_if.valid      = mma_result_if.valid;
    assign result_if.data       = mma_result_if.data;
    assign mma_result_if.ready  = result_if.ready;
`endif

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // the core's ready with the tile buffers' ready left out
    wire core_admit_ok;
`endif

`ifdef TCU_META_ENABLE
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) agu_execute_if();

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) agu_result_if();

    wire                    meta_wr_en;
    wire [NW_WIDTH-1:0]     meta_wr_wid;
    wire [4:0]              meta_wr_idx;
    wire [TCU_BLOCK_CAP-1:0] meta_wr_mask;
    wire [TCU_BLOCK_CAP-1:0][31:0] meta_wr_data;

    VX_tcu_agu #(
        .INSTANCE_ID (`SFORMATF(("%s-agu%s", INSTANCE_ID, BLOCK_STR)))
    ) agu (
        .clk          (clk),
        .reset        (reset),
        .ld_if        (agu_execute_if),
        .client_if    (tcu_mem_if),
        .meta_wr_en   (meta_wr_en),
        .meta_wr_wid  (meta_wr_wid),
        .meta_wr_idx  (meta_wr_idx),
        .meta_wr_mask (meta_wr_mask),
        .meta_wr_data (meta_wr_data),
        .result_if    (agu_result_if)
    );

    // TCU_LD goes to the AGU, every MMA op to the core
    wire is_tcu_ld = (mma_execute_if.data.op_type == INST_TCU_LD);

    assign agu_execute_if.valid  = mma_execute_if.valid && is_tcu_ld;
    assign agu_execute_if.data   = mma_execute_if.data;
    assign core_execute_if.valid = mma_execute_if.valid && !is_tcu_ld;
    assign core_execute_if.data  = mma_execute_if.data;
    assign mma_execute_if.ready  = is_tcu_ld ? agu_execute_if.ready : core_execute_if.ready;
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    wire mma_admit_ok = is_tcu_ld ? agu_execute_if.ready : core_admit_ok;
`endif

    // AGU wins same-cycle conflicts; the core stalls and retries next cycle.
    assign mma_result_if.valid   = agu_result_if.valid || core_result_if.valid;
    assign mma_result_if.data    = agu_result_if.valid ? agu_result_if.data : core_result_if.data;
    assign agu_result_if.ready   = mma_result_if.ready;
    assign core_result_if.ready  = mma_result_if.ready && !agu_result_if.valid;

    // A TCU_LD writes its response fragments straight into the metadata RAM,
    // which an MMA reads while it is presented to the core. That is safe only
    // if no MMA of the loading warp that reads the region being loaded is
    // presented while the load is in flight: an older one has left the
    // in-order execute stream before the TCU_LD enters the AGU, and a younger
    // one waits at issue on the scoreboard until the TCU_LD retires.
`ifndef SYNTHESIS
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire mma_reads_sp = (mma_execute_if.data.op_type == INST_TCU_WMMA_SP)
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                     || (mma_execute_if.data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                     ;
`else
    wire mma_reads_sp = 1'b0;
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    wire mma_reads_mx = tcu_fmt_is_mx(mma_execute_if.data.op_args.tcu.fmt_s);
`else
    wire mma_reads_mx = 1'b0;
`endif
    // ~agu_execute_if.ready: the AGU holds a TCU_LD, so its wid and slot are registered
    wire mma_reads_ld_region = meta_wr_idx[4] ? mma_reads_mx : mma_reads_sp;
    `RUNTIME_ASSERT(~(core_execute_if.valid && ~agu_execute_if.ready
                   && (mma_execute_if.data.header.wid == meta_wr_wid) && mma_reads_ld_region),
        ("%t: *** %s MMA reads metadata a TCU_LD is loading: wid=%0d, slot=%0d, op_type=%0d (#%0d)",
            $time, INSTANCE_ID, meta_wr_wid, meta_wr_idx, mma_execute_if.data.op_type, mma_execute_if.data.header.uuid))
`endif
`else
    assign core_execute_if.valid = mma_execute_if.valid;
    assign core_execute_if.data  = mma_execute_if.data;
    assign mma_execute_if.ready  = core_execute_if.ready;
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    wire mma_admit_ok = core_admit_ok;
`endif

    assign mma_result_if.valid   = core_result_if.valid;
    assign mma_result_if.data    = core_result_if.data;
    assign core_result_if.ready  = mma_result_if.ready;
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // The tile buffers and the turn gate see the control ops as they leave
    // the input FIFO and every other op as VX_tcu_ctl passes it on, each pair
    // half on its own, under its async op type. A WGMMA uop held at the input
    // (VX_tcu_ctl's close hold) is presented but not ready, so its tiles are
    // fetched while it waits. The ready leaves out the tile buffers' ready,
    // which VX_tcu_shared applies with the gang check: an op is taken when the
    // tap is valid and ready and, for a WGMMA uop, its tbuf_ready is set.
    wire in_is_ctl = (in_execute_if.data.op_type == INST_OP_BITS'(INST_TCU_WG_COMMIT))
                  || (in_execute_if.data.op_type == INST_OP_BITS'(INST_TCU_WG_WAIT))
                  || (in_execute_if.data.op_type == INST_OP_BITS'(INST_TCU_WG_ARRIVE));
    assign exec_if.valid = in_execute_if.valid;
    assign exec_if.ready = in_is_ctl ? ctl_in_ready : (mma_admit_ok && ~ctl_async_hold);
    // VX_tcu_ctl passes a control op's data through unchanged.
    always_comb begin
        exec_if.data = mma_execute_if.data;
        exec_if.data.op_type = in_execute_if.data.op_type;
    end
`else
    assign exec_if.valid = core_execute_if.valid;
    assign exec_if.ready = core_execute_if.ready;
    assign exec_if.data  = core_execute_if.data;
`endif

    // The A buffer holds the k-stripe of A that the block's WGMMA compute
    // uops read from shared memory. A setup uop latches the descriptor; a
    // first compute uop with no setup carries it live. It follows the
    // observed interface (exec_if): the core's, or with async WGMMA the one
    // that presents a uop held at the block input, so that its tiles are
    // fetched while it waits.
    localparam ABUF_BANK_ADDR_WIDTH = `VX_CFG_LMEM_LOG_SIZE
                                    - $clog2(`VX_CFG_XLEN / 8)
                                    - $clog2(`VX_CFG_LMEM_NUM_BANKS);

    wire is_wgmma = (exec_if.data.op_type == INST_TCU_WGMMA)
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (exec_if.data.op_type == INST_TCU_WGMMA_SP)
                `endif
                `ifdef VX_CFG_TCU_ASYNC_ENABLE
                 || tcu_op_is_async(exec_if.data.op_type)
                `endif
                 ;
    wire is_setup_uop = is_wgmma && !exec_if.data.header.wb;
    wire needs_setup =
        `ifdef VX_CFG_TCU_FEDP2K
            is_wgmma && !exec_if.data.op_args.tcu.a_from_smem
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            && (exec_if.data.op_type != INST_TCU_WGMMA_SP)
        `endif
        `else
            1'b0
        `endif
            ;
`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // a WGMMA uop is taken with the tile buffers' ready (VX_tcu_wgmma)
    wire exec_fire     = exec_if.valid && exec_if.ready && (~is_wgmma || shared_rsp.tbuf_ready);
    // a step form takes the descriptor the previous async WGMMA stepped on
    wire is_step       = tcu_op_is_step(exec_if.data.op_type);
    wire desc_adv      = exec_fire && is_wgmma && exec_if.data.op_args.tcu.is_last_uop
                      && tcu_op_is_async(exec_if.data.op_type);
`else
    wire exec_fire     = exec_if.valid && exec_if.ready;
    wire is_step       = 1'b0;
`endif
    wire use_live_desc = is_wgmma && exec_if.data.op_args.tcu.is_first_uop && !needs_setup && !is_step;

    reg [`VX_CFG_XLEN-1:0] desc_a_r;
    always @(posedge clk) begin
        if (reset) begin
            desc_a_r <= '0;
        end else if (exec_fire && (is_setup_uop || use_live_desc)
                  && exec_if.data.op_args.tcu.a_from_smem) begin
            desc_a_r <= exec_if.data.rs1_data[0];
        end
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        else if (desc_adv && !(is_setup_uop || use_live_desc)) begin
            desc_a_r <= tcu_desc_step(desc_a_r, 1'b0, exec_if.data.op_args.tcu.cd_nregs);
        end
    `endif
    end

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire abuf_is_sparse = (exec_if.data.op_type == INST_TCU_WGMMA_SP);
`else
    wire abuf_is_sparse = 1'b0;
`endif

    wire [`VX_CFG_XLEN-1:0] req_desc_a = use_live_desc ? exec_if.data.rs1_data[0] : desc_a_r;

`ifdef VX_CFG_TCU_STREAM_ENABLE
    // A uop whose A operand streams takes it from the streaming A buffer
    // (VX_tcu_tbuf); its descriptor check comes ahead of the live/latched
    // select, so the streaming buffers' use does not wait for it.
    wire sa_use = shared_rsp.sa_use;
    assign block_rsp.desc_a = req_desc_a;
    assign block_rsp.sa_ok  = use_live_desc ? tcu_stream_ok(exec_if.data.rs1_data[0][31:0])
                                            : tcu_stream_ok(desc_a_r[31:0]);
`else
    wire sa_use = 1'b0;
`endif

    wire abuf_ready;
    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] abuf_rs1_data;

    VX_tcu_abuf #(
        .INSTANCE_ID    (`SFORMATF(("%s-abuf%s", INSTANCE_ID, BLOCK_STR))),
        .NUM_BANKS      (`VX_CFG_LMEM_NUM_BANKS),
        .BANK_ADDR_WIDTH(ABUF_BANK_ADDR_WIDTH)
    ) abuf (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .abuf_stalls    (abuf_stalls),
        .lmem_reads     (abuf_lmem_reads),
    `endif
        .req_wid        (exec_if.data.header.wid),
        .req_valid      (exec_if.valid && is_wgmma && !is_setup_uop && !cta_conflict && !sa_use),
        .req_setup      (exec_fire && is_setup_uop),
        .req_step_m     (exec_if.data.op_args.tcu.step_m),
        .req_step_n     (exec_if.data.op_args.tcu.step_n),
        .req_step_k     (exec_if.data.op_args.tcu.step_k),
        .req_desc_a     (req_desc_a),
        .req_a_is_smem  (exec_if.data.op_args.tcu.a_from_smem),
        .req_is_sparse  (abuf_is_sparse),
        .req_uuid       (exec_if.data.header.uuid),
        .tcu_lmem_if    (abuf_lmem_if),
        .abuf_ready     (abuf_ready),
        .abuf_rs1_data  (abuf_rs1_data)
    );

`ifdef VX_CFG_TCU_ASYNC_ENABLE
    // The A operand: the A buffer's, or the streaming A buffer's. The tile
    // buffers' ready, with the gang check, comes back from VX_tcu_wgmma.
`ifdef VX_CFG_TCU_STREAM_ENABLE
    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data =
        sa_use ? shared_rsp.sa_rs1_data : abuf_rs1_data;
    assign block_rsp.a_ready = sa_use ? shared_rsp.sa_ready : abuf_ready;
`else
    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data = abuf_rs1_data;
    assign block_rsp.a_ready = abuf_ready;
`endif
    wire tbuf_ready = shared_rsp.tbuf_ready;
    `UNUSED_VAR (bbuf_ready)
`else
    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data = abuf_rs1_data;
    // a setup uop reads no operand
    wire tbuf_ready = is_setup_uop || (abuf_ready && bbuf_ready && !cta_conflict);
`endif
`endif

    VX_tcu_core #(
        .INSTANCE_ID (`SFORMATF(("%s-fused%s", INSTANCE_ID, BLOCK_STR)))
    ) tcu_core (
    `ifdef SCOPE
        .scope_reset   (scope_reset),
        .scope_bus_in  (scope_bus_in),
        .scope_bus_out (scope_bus_out),
    `endif
        .clk        (clk),
        .reset      (reset),
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .tbuf_rs1_data (tbuf_rs1_data),
        .tbuf_rs2_data (bbuf_rs2_data),
        .tbuf_ready    (tbuf_ready),
    `endif
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .admit_ok      (core_admit_ok),
        .admit_park    (tcu_op_is_async(in_execute_if.data.op_type)),
    `endif
    `ifdef TCU_META_ENABLE
        .ext_meta_wr_en   (meta_wr_en),
        .ext_meta_wr_wid  (meta_wr_wid),
        .ext_meta_wr_idx  (meta_wr_idx),
        .ext_meta_wr_mask (meta_wr_mask),
        .ext_meta_wr_data (meta_wr_data),
    `endif
        .execute_if (core_execute_if),
        .result_if  (core_result_if)
    );

endmodule
