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
`ifdef VX_CFG_TCU_ASYNC_ENABLE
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
    `RUNTIME_ASSERT(~(core_execute_if.valid && ~agu_execute_if.ready
                   && (execute_if.data.header.wid == meta_wr_wid) && mma_reads_ld_region),
        ("%t: *** %s MMA reads metadata a TCU_LD is loading: wid=%0d, slot=%0d, op_type=%0d (#%0d)",
            $time, INSTANCE_ID, meta_wr_wid, meta_wr_idx, execute_if.data.op_type, execute_if.data.header.uuid))
`endif
`else
    assign core_execute_if.valid = execute_if.valid;
    assign core_execute_if.data  = execute_if.data;
    assign execute_if.ready      = core_execute_if.ready;

    assign result_if.valid       = core_result_if.valid;
    assign result_if.data        = core_result_if.data;
    assign core_result_if.ready  = result_if.ready;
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

    wire is_wgmma = (core_execute_if.data.op_type == INST_TCU_WGMMA)
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (core_execute_if.data.op_type == INST_TCU_WGMMA_SP)
                `endif
                 ;
    wire is_setup_uop = is_wgmma && !core_execute_if.data.header.wb;
    wire needs_setup =
        `ifdef VX_CFG_TCU_FEDP2K
            is_wgmma && !core_execute_if.data.op_args.tcu.a_from_smem
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            && (core_execute_if.data.op_type != INST_TCU_WGMMA_SP)
        `endif
        `else
            1'b0
        `endif
            ;
    wire exec_fire     = core_execute_if.valid && core_execute_if.ready;
    wire use_live_desc = is_wgmma && core_execute_if.data.op_args.tcu.is_first_uop && !needs_setup;

    reg [`VX_CFG_XLEN-1:0] desc_a_r;
    always @(posedge clk) begin
        if (reset) begin
            desc_a_r <= '0;
        end else if (exec_fire && (is_setup_uop || use_live_desc)
                  && core_execute_if.data.op_args.tcu.a_from_smem) begin
            desc_a_r <= core_execute_if.data.rs1_data[0];
        end
    end

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire abuf_is_sparse = (core_execute_if.data.op_type == INST_TCU_WGMMA_SP);
`else
    wire abuf_is_sparse = 1'b0;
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
        .req_wid        (core_execute_if.data.header.wid),
        .req_valid      (core_execute_if.valid && is_wgmma && !is_setup_uop && !cta_conflict),
        .req_setup      (exec_fire && is_setup_uop),
        .req_step_m     (core_execute_if.data.op_args.tcu.step_m),
        .req_step_n     (core_execute_if.data.op_args.tcu.step_n),
        .req_step_k     (core_execute_if.data.op_args.tcu.step_k),
        .req_desc_a     (use_live_desc ? core_execute_if.data.rs1_data[0] : desc_a_r),
        .req_a_is_smem  (core_execute_if.data.op_args.tcu.a_from_smem),
        .req_is_sparse  (abuf_is_sparse),
        .req_uuid       (core_execute_if.data.header.uuid),
        .tcu_lmem_if    (abuf_lmem_if),
        .abuf_ready     (abuf_ready),
        .abuf_rs1_data  (abuf_rs1_data)
    );

    // a setup uop reads no operand
    wire tbuf_ready = is_setup_uop || (abuf_ready && bbuf_ready && !cta_conflict);
`endif

`ifdef VX_CFG_TCU_ASYNC_ENABLE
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
    `endif
    `ifdef VX_CFG_TCU_ASYNC_ENABLE
        .commit_ready  (commit_ready),
        .commit_fire   (commit_fire),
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
