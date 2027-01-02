`include "VX_define.vh"

// The UMMA engine alone, one TCU block per issue slot. Block 0's port carries
// the scalar ops a few control inputs select; every block's port carries its
// tmem.st.
module VX_tcu_umma_top import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter BLOCK_SIZE = `VX_CFG_NUM_TCU_BLOCKS
) (
    input wire clk,
    input wire reset,
    input wire [7:0] alloc_cols,
    input wire [7:0] free_cols,
    input wire [7:0] free_base,
    output wire response,
    output wire [31:0] column,
    input wire mma,
    input wire copy,
    input wire [BLOCK_SIZE-1:0] stores,
    input wire [BLOCK_SIZE-1:0] results,
    input wire cp_response,
    output wire cp_request,
    output wire cp_accept,
    output wire [BLOCK_SIZE-1:0] ready,
    output wire [BLOCK_SIZE-1:0] jobs
`ifndef SYNTHESIS
    ,
    // Debug tap for the test bench: the run engine's load strobe
    output wire load
`endif
);
    VX_txbar_bus_if bar();
    assign bar.ready = 1'b1;
    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * (`VX_CFG_XLEN / 8)),
        .TAG_WIDTH  (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (`VX_CFG_LMEM_LOG_SIZE - $clog2(`VX_CFG_XLEN / 8) - $clog2(`VX_CFG_LMEM_NUM_BANKS))
    ) cp();
    assign cp.req_ready = 1'b1;
    assign cp_request = cp.req_valid;
    assign cp.rsp_valid = cp_response;
    assign cp.rsp_data = '0;
    assign cp_accept = cp.rsp_ready && cp.rsp_valid;
    `UNUSED_VAR (cp.req_data)
    `UNUSED_VAR (bar.valid)
    `UNUSED_VAR (bar.data)

    tcu_execute_t ops [BLOCK_SIZE];
    always_comb begin
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            ops[b] = '0;
            ops[b].header.tmask = '1;
            ops[b].header.wid = NW_WIDTH'(b);
            ops[b].op_type = INST_OP_BITS'(INST_TCU_TMEM_ST);
            ops[b].rs1_data[0] = `VX_CFG_XLEN'((b * TCU_WG_TILE_M << 16) | 32);
        end
        if (alloc_cols != 0) begin
            ops[0].op_type = INST_OP_BITS'(INST_TCU_TMEM_ALLOC);
            ops[0].rs1_data[0] = `VX_CFG_XLEN'(alloc_cols);
        end else if (free_cols != 0) begin
            ops[0].op_type = INST_OP_BITS'(INST_TCU_TMEM_DEALLOC);
            ops[0].rs1_data[0] = `VX_CFG_XLEN'(free_base);
            ops[0].rs2_data[0] = `VX_CFG_XLEN'(free_cols);
        end else if (mma) begin
            ops[0].op_type = INST_OP_BITS'(INST_TCU_TC_MMA);
            // Nine N fragments, zero accumulator, nonzero shared strides.
            ops[0].rs1_data[0] = 'h882;
            ops[0].rs2_data[0] = 16 << TCU_SMEM_DESC_OFF_BITS;
            ops[0].rs3_data[0] = 16 << TCU_SMEM_DESC_OFF_BITS;
        end else if (copy) begin
            ops[0].op_type = INST_OP_BITS'(INST_TCU_TC_CP);
            ops[0].rs1_data[0] = `VX_CFG_XLEN'(TCU_TC_N) << 16;
        end
    end

    wire [BLOCK_SIZE-1:0] rsp_valid;
    tcu_result_t rsp_data [BLOCK_SIZE];
    assign response = rsp_valid[0];
    assign column = rsp_data[0].data[0][31:0];
    `UNUSED_VAR (rsp_valid)
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_rsp
        `UNUSED_VAR (rsp_data[b])
    end

    VX_tcu_umma #(
        .BLOCK_SIZE (BLOCK_SIZE)
    ) dut (
        .clk(clk),
        .reset(reset),
        .op_valid(stores | BLOCK_SIZE'(mma || copy || (alloc_cols != 0) || (free_cols != 0))),
        .op_data(ops),
        .op_ready(ready),
        .rsp_valid(rsp_valid),
        .rsp_data(rsp_data),
        .rsp_ready('1),
        .job_valid(jobs),
        `UNUSED_PIN (job_data),
        .core_ready('1),
        `UNUSED_PIN (tbuf_req),
        `UNUSED_PIN (a_fill_valid),
        `UNUSED_PIN (a_fill_idx),
        `UNUSED_PIN (a_fill_data),
        .jres_valid(results),
        .jres_data('0),
        .cta_bcast('0),
        .tcu_bar_if(bar),
        .cp_lmem_if(cp)
    );
    // Simulation only: CIRCT cannot lower a reference into the DUT.
`ifndef SYNTHESIS
    assign load = dut.load;
`endif
endmodule
