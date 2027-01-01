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
// B operand comes from the core-wide B buffer (VX_tcu_shared).
module VX_tcu_block import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter `STRING BLOCK_STR   = ""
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
`ifdef TCU_WARP_WGMMA_ENABLE
    // WG_COMMIT arrivals for the core's barrier unit
    VX_txbar_bus_if.master  txbar_bus_if,
`endif
`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] abuf_stalls,
    output wire [PERF_CTR_BITS-1:0] abuf_lmem_reads,
`endif
`endif

`ifdef TCU_META_ENABLE
    // TCU_LD memory client of an LSU scheduler
    VX_lsu_sched_if.master  tcu_mem_if,
`endif

`ifdef VX_CFG_TCU_UMMA_ENABLE
    // the block's TMEM and tc ops, and the tensor-op MMA steps its core runs
    VX_tcu_job_if.block     job_if,
`endif

`ifdef TCU_WARP_WGMMA_ENABLE
    // each FEDP array row's copy of execute_if's op_type and op_args
    input wire [TCU_PE_M-1:0][TCU_PE_CTRL_W-1:0] pe_ctrl,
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

`ifndef VX_CFG_TCU_UMMA_ENABLE
    // TCU_LD goes to the AGU, every MMA op to the core
    wire is_tcu_ld = (execute_if.data.op_type == INST_TCU_LD);

    assign agu_execute_if.valid  = execute_if.valid && is_tcu_ld;
    assign agu_execute_if.data   = execute_if.data;
    assign core_execute_if.valid = execute_if.valid && !is_tcu_ld;
    assign core_execute_if.data  = execute_if.data;
    assign execute_if.ready      = is_tcu_ld ? agu_execute_if.ready : core_execute_if.ready;

    // AGU wins same-cycle conflicts; the core stalls and retries next cycle.
    assign result_if.valid       = agu_result_if.valid || core_result_if.valid;
    assign result_if.data        = agu_result_if.valid ? agu_result_if.data : core_result_if.data;
    assign agu_result_if.ready   = result_if.ready;
    assign core_result_if.ready  = result_if.ready && !agu_result_if.valid;
    wire warp_mma_presented = core_execute_if.valid;
`endif

    // A TCU_LD writes its response fragments straight into the metadata RAM,
    // which an MMA reads while it is presented to the core. That is safe only
    // if no MMA of the loading warp that reads the region being loaded is
    // presented while the load is in flight: an older one has left the
    // in-order execute stream before the TCU_LD enters the AGU, and a younger
    // one waits at issue on the scoreboard until the TCU_LD retires.
`ifndef SYNTHESIS
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire mma_reads_sp = (execute_if.data.op_type == INST_TCU_WMMA_SP)
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                     || (execute_if.data.op_type == INST_TCU_WGMMA_SP)
                    `endif
                     ;
`else
    wire mma_reads_sp = 1'b0;
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    wire mma_reads_mx = tcu_fmt_is_mx(execute_if.data.op_args.tcu.fmt_s);
`else
    wire mma_reads_mx = 1'b0;
`endif
    // ~agu_execute_if.ready: the AGU holds a TCU_LD, so its wid and slot are registered
    wire mma_reads_ld_region = meta_wr_idx[4] ? mma_reads_mx : mma_reads_sp;
    `RUNTIME_ASSERT(~(warp_mma_presented && ~agu_execute_if.ready
                   && (execute_if.data.header.wid == meta_wr_wid) && mma_reads_ld_region),
        ("%t: *** %s MMA reads metadata a TCU_LD is loading: wid=%0d, slot=%0d, op_type=%0d (#%0d)",
            $time, INSTANCE_ID, meta_wr_wid, meta_wr_idx, execute_if.data.op_type, execute_if.data.header.uuid))
`endif
`elsif VX_CFG_TCU_UMMA_ENABLE
`else
    assign core_execute_if.valid = execute_if.valid;
    assign core_execute_if.data  = execute_if.data;
    assign execute_if.ready      = core_execute_if.ready;

    assign result_if.valid       = core_result_if.valid;
    assign result_if.data        = core_result_if.data;
    assign core_result_if.ready  = result_if.ready;
`endif

`ifdef VX_CFG_TCU_UMMA_ENABLE
    `STATIC_ASSERT ($bits(tcu_execute_t) == $bits(execute_if.data), ("tcu_execute_t disagrees with VX_execute_if"))
    `STATIC_ASSERT ($bits(tcu_result_t) == $bits(result_if.data), ("tcu_result_t disagrees with VX_result_if"))

    // TCU_LD goes to the AGU, TMEM and tc ops to the UMMA engine, every warp
    // MMA op to the core.
    wire [INST_OP_BITS-1:0] op_type = execute_if.data.op_type;
`ifdef TCU_META_ENABLE
    wire is_tcu_ld = (op_type == INST_TCU_LD);
`else
    wire is_tcu_ld = 1'b0;
`endif
    wire is_tj_op = (op_type == INST_OP_BITS'(INST_TCU_TMEM_LD))
                 || (op_type == INST_OP_BITS'(INST_TCU_TMEM_ST))
                 || (op_type == INST_OP_BITS'(INST_TCU_TC_CP))
                 || (op_type == INST_OP_BITS'(INST_TCU_TMEM_ALLOC))
                 || (op_type == INST_OP_BITS'(INST_TCU_TMEM_DEALLOC))
                 || (op_type == INST_OP_BITS'(INST_TCU_TC_MMA))
                 || (op_type == INST_OP_BITS'(INST_TCU_TC_COMMIT));
`ifdef VX_CFG_TCU_WMMA_ENABLE
    wire warp_core_valid = execute_if.valid && !is_tcu_ld && !is_tj_op;
`else
    wire warp_core_valid = 1'b0;
`endif

    // Tensor-op MMA steps take the core ahead of warp MMAs. A step is
    // presented until this block's core takes it.
    assign job_if.op_valid       = execute_if.valid && is_tj_op;
    assign job_if.op_data        = execute_if.data;
    assign core_execute_if.valid = job_if.job_valid || warp_core_valid;
    // A new tensor step cannot preempt an offer the core has already seen.
`ifdef VX_CFG_TCU_WMMA_ENABLE
    reg hold_warp;
    wire step = job_if.job_valid && !hold_warp;
    always @(posedge clk) begin
        if (reset) begin
            hold_warp <= 1'b0;
        end else begin
            hold_warp <= warp_core_valid && !step && !core_execute_if.ready;
        end
    end
    assign job_if.core_ready = core_execute_if.ready && !hold_warp;
`else
    wire step = 1'b1;
    assign job_if.core_ready = core_execute_if.ready;
`endif
    assign core_execute_if.data = step ? job_if.job_data : execute_if.data;
    wire warp_core_ready = core_execute_if.ready && !step;
    `RUNTIME_ASSERT (~(warp_core_valid && (op_type == INST_OP_BITS'(INST_TCU_WGMMA)
                    `ifdef VX_CFG_TCU_SPARSE_ENABLE
                        || op_type == INST_OP_BITS'(INST_TCU_WGMMA_SP)
                    `endif
                    )), ("%t: %s: WGMMA is not supported with tensor memory", $time, INSTANCE_ID))
`ifdef TCU_META_ENABLE
    assign agu_execute_if.valid = execute_if.valid && is_tcu_ld;
    assign agu_execute_if.data  = execute_if.data;
    wire agu_ready = agu_execute_if.ready;
`else
    wire agu_ready = 1'b0;
`endif
    assign execute_if.ready = is_tcu_ld ? agu_ready
                            : is_tj_op  ? job_if.op_ready
                            : warp_core_ready;
    // the warp's own MMA is presented (not a tensor-op step)
    wire warp_mma_presented = warp_core_valid && !step;
    `UNUSED_VAR (warp_mma_presented)

    // Results: the AGU, then the tensor memory, then the core. A tensor-op
    // MMA step's result goes back to the tensor memory, in issue order.
`ifdef TCU_META_ENABLE
    wire a_valid = agu_result_if.valid;
    wire [$bits(result_if.data)-1:0] a_data = agu_result_if.data;

`else
    wire a_valid = 1'b0;
    wire [$bits(result_if.data)-1:0] a_data = 'x;
`endif
    wire t_valid = job_if.rsp_valid;
    // Hold the selected source until the consumer accepts the transfer.
    localparam [1:0] SRC_CORE = 0, SRC_UMMA = 1, SRC_AGU = 2;
    reg [1:0] held_src;
    reg hold_result;
    wire [1:0] src = hold_result ? held_src
                   : a_valid ? SRC_AGU : t_valid ? SRC_UMMA : SRC_CORE;
    always @(posedge clk) begin
        if (reset) begin
            hold_result <= 1'b0;
            held_src <= SRC_CORE;
        end else begin
            hold_result <= result_if.valid && !result_if.ready;
            held_src <= src;
        end
    end
`ifdef TCU_META_ENABLE
    assign agu_result_if.ready = result_if.ready && src == SRC_AGU;
`endif
    assign job_if.rsp_ready = result_if.ready && src == SRC_UMMA;

`ifdef VX_CFG_TCU_WMMA_ENABLE
    // The core's results in issue order: a step's goes to the tensor memory,
    // a warp MMA's to the warp.
    wire is_job_head, order_empty, order_full;
    wire core_in_fire  = core_execute_if.valid && core_execute_if.ready;
    wire core_out_fire = core_result_if.valid && core_result_if.ready;
    VX_fifo_queue #(
        .DATAW  (1),
        .DEPTH  (TCU_CORE_ADMIT_DEPTH),
        .LUTRAM (1)
    ) order_q (
        .clk     (clk),
        .reset   (reset),
        .push    (core_in_fire),
        .pop     (core_out_fire),
        .data_in (step),
        .data_out(is_job_head),
        .empty   (order_empty),
        `UNUSED_PIN (alm_empty),
        .full    (order_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    `UNUSED_VAR (order_empty)
    `RUNTIME_ASSERT (~(core_in_fire && order_full), ("%t: %s: tcu order queue overflow", $time, INSTANCE_ID))
    assign job_if.jres_valid = core_result_if.valid && is_job_head;
    for (genvar t = 0; t < `VX_CFG_NUM_THREADS; ++t) begin : g_jres
        assign job_if.jres_data[t] = core_result_if.data.data[t][31:0];
    end
    wire c_valid = core_result_if.valid && !is_job_head;
    assign core_result_if.ready = is_job_head || (result_if.ready && src == SRC_CORE);
`else
    // Every core result is a tensor-op step's, written back to tensor memory.
    assign job_if.jres_valid = core_result_if.valid;
    for (genvar t = 0; t < `VX_CFG_NUM_THREADS; ++t) begin : g_jres
        assign job_if.jres_data[t] = core_result_if.data.data[t][31:0];
    end
    wire c_valid = 1'b0;
    assign core_result_if.ready = 1'b1;
`endif
    assign result_if.valid = src == SRC_AGU ? a_valid
                           : src == SRC_UMMA ? t_valid : c_valid;
    assign result_if.data  = src == SRC_AGU ? a_data
                           : src == SRC_UMMA ? job_if.rsp_data
                           : core_result_if.data;
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    assign exec_if.valid = core_execute_if.valid;
    assign exec_if.ready = core_execute_if.ready;
    assign exec_if.data  = core_execute_if.data;

    // The A buffer holds the k-stripe of A that the block's WGMMA compute
    // uops read from shared memory. A setup uop latches the descriptor; a
    // first compute uop with no setup carries it live.
    localparam ABUF_BANK_ADDR_WIDTH = `VX_CFG_LMEM_LOG_SIZE
                                    - $clog2(`VX_CFG_XLEN / 8)
                                    - $clog2(`VX_CFG_LMEM_NUM_BANKS);

`ifdef VX_CFG_TCU_UMMA_ENABLE
    tcu_tbuf_req_t req;
    assign req = job_if.tbuf_req;
    `UNUSED_VAR (req)
`else
    wire is_wgmma = (core_execute_if.data.op_type == INST_TCU_WGMMA)
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (core_execute_if.data.op_type == INST_TCU_WGMMA_SP)
                `endif
                 ;
    wire is_setup_uop = is_wgmma && !core_execute_if.data.header.wb;
    // a dense uop with A in registers takes the B descriptor in a setup uop
    // under FEDP2K and with packed registers (XLEN 64), as VX_tcu_uops
    wire needs_setup = (1'(TCU_FEDP2K_EN) || 1'(MTX_PACKED))
            && is_wgmma && !core_execute_if.data.op_args.tcu.a_from_smem
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            && (core_execute_if.data.op_type != INST_TCU_WGMMA_SP)
        `endif
            ;
    wire setup_fire; // the core takes a setup micro-op
    wire use_live_desc = is_wgmma && core_execute_if.data.op_args.tcu.is_first_uop && !needs_setup;

    reg [`VX_CFG_XLEN-1:0] desc_a_r;
    always @(posedge clk) begin
        if (reset) begin
            desc_a_r <= '0;
        end else if (core_execute_if.valid && (is_setup_uop || use_live_desc)
                  && core_execute_if.data.op_args.tcu.a_from_smem) begin
            desc_a_r <= core_execute_if.data.rs1_data[0];
        end
    end

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire abuf_is_sparse = (core_execute_if.data.op_type == INST_TCU_WGMMA_SP);
`else
    wire abuf_is_sparse = 1'b0;
`endif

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
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        .req_wid        (req.wid),
        .req_valid      (req.valid),
        .req_setup      (req.setup_fire),
        .req_step_m     (req.step_m),
        .req_step_n     (req.step_n),
        .req_step_k     (req.step_k),
        .req_desc_a     (req.desc_a),
        .req_a_is_smem  (req.a_is_smem),
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        .req_is_sparse_in (req.is_sparse),
    `else
        .req_is_sparse_in (1'b0),
    `endif
        .req_uuid       (req.uuid),
        .a_fill_valid   (job_if.a_fill_valid),
        .a_fill_idx     (job_if.a_fill_idx),
        .a_fill_data    (job_if.a_fill_data),
    `else
        .req_wid        (core_execute_if.data.header.wid),
        .req_valid      (core_execute_if.valid && is_wgmma && !is_setup_uop && !cta_conflict),
        .req_setup      (setup_fire),
        .req_step_m     (core_execute_if.data.op_args.tcu.step_m),
        .req_step_n     (core_execute_if.data.op_args.tcu.step_n),
        .req_step_k     (core_execute_if.data.op_args.tcu.step_k),
        .req_desc_a     (use_live_desc ? core_execute_if.data.rs1_data[0] : desc_a_r),
        .req_a_is_smem  (core_execute_if.data.op_args.tcu.a_from_smem),
        .req_is_sparse_in (abuf_is_sparse),
        .req_uuid       (core_execute_if.data.header.uuid),
    `endif
        .tcu_lmem_if    (abuf_lmem_if),
        .abuf_ready     (abuf_ready),
        .abuf_rs1_data  (abuf_rs1_data)
    );

`ifdef VX_CFG_TCU_UMMA_ENABLE
    wire tbuf_ready = abuf_ready && bbuf_ready;
    `UNUSED_VAR (cta_conflict)
`else
    // a setup uop reads no operand
    wire tbuf_ready = is_setup_uop || (abuf_ready && bbuf_ready && !cta_conflict);
`endif
`endif

`ifdef TCU_WARP_WGMMA_ENABLE
    wire commit_ready, commit_fire;

    VX_tcu_wg_bar #(
        .INSTANCE_ID (`SFORMATF(("%s-wg_bar%s", INSTANCE_ID, BLOCK_STR)))
    ) wg_bar (
        .clk          (clk),
        .reset        (reset),
        .execute_if   (core_execute_if),
        .commit_fire  (commit_fire),
        .commit_ready (commit_ready),
        .txbar_bus_if (txbar_bus_if)
    );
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
        .tbuf_rs1_data (abuf_rs1_data),
        .tbuf_rs2_data (bbuf_rs2_data),
        .tbuf_ready    (tbuf_ready),
    `ifdef TCU_WARP_WGMMA_ENABLE
        .commit_ready  (commit_ready),
        .commit_fire   (commit_fire),
        .setup_fire    (setup_fire),
    `endif
    `endif
    `ifdef TCU_META_ENABLE
        .ext_meta_wr_en   (meta_wr_en),
        .ext_meta_wr_wid  (meta_wr_wid),
        .ext_meta_wr_idx  (meta_wr_idx),
        .ext_meta_wr_mask (meta_wr_mask),
        .ext_meta_wr_data (meta_wr_data),
    `endif
    `ifdef TCU_WARP_WGMMA_ENABLE
        .pe_ctrl          (pe_ctrl),
    `endif
    `ifdef VX_CFG_TCU_UMMA_ENABLE
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        .job_meta         (job_if.job_meta),
        .job_meta_hi      (job_if.job_meta_hi),
    `endif
    `ifdef VX_CFG_TCU_MX_ENABLE
        .job_sf           (job_if.job_sf),
    `endif
    `endif
        .execute_if (core_execute_if),
        .result_if  (core_result_if)
    );

endmodule
