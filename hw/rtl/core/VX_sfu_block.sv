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

`ifdef VX_CFG_EXT_F_ENABLE
`include "VX_fpu_define.vh"
`endif

// One SFU block: the PEs serving the warps with wid mod NUM_SFU_BLOCKS == block_idx.
module VX_sfu_block import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,
    input wire [SFU_BLOCK_W-1:0]   block_idx,

    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if,

`ifdef VX_CFG_EXT_F_ENABLE
    output wire [NW_WIDTH-1:0] fcsr_wid,
    input wire [INST_FRM_BITS+`FP_FLAGS_BITS-1:0]  fcsr_rd_data,
    output wire [2:0]       fcsr_wr_sel,
    output wire [INST_FRM_BITS+`FP_FLAGS_BITS-1:0] fcsr_wr_data,
`endif

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if.master dxa_req_bus_if,
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if.master    tex_bus_if,
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if.master    rtu_bus_if,
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_sched_unlock_if.master sched_unlock_if,
`endif

    VX_sched_csr_if.slave   sched_csr_if,
    VX_warp_shared_if.master warp_shared_if,
    VX_warp_ctl_if.master   warp_ctl_if,

    // CTA dispatch's context writes
    input cta_bcast_t       cta_bcast
);
    localparam NUM_LANES    = `VX_CFG_NUM_SFU_LANES;
`ifndef VX_CFG_EXT_RTU_ENABLE
    `UNUSED_VAR (block_idx)
`endif
    localparam PE_COUNT     = 2 + `VX_CFG_EXT_DXA_ENABLED + `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_OM_ENABLED + `VX_CFG_EXT_RASTER_ENABLED + `VX_CFG_EXT_RTU_ENABLED + `VX_CFG_EXT_TFU_ENABLED;
    localparam PE_SEL_BITS  = `CLOG2(PE_COUNT);
    localparam PE_IDX_WCTL  = 0;
    localparam PE_IDX_CSRS  = 1;
`ifdef VX_CFG_EXT_DXA_ENABLE
    localparam PE_IDX_DXA   = 2;
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    localparam PE_IDX_TEX   = 2 + `VX_CFG_EXT_DXA_ENABLED;
`endif
`ifdef VX_CFG_EXT_OM_ENABLE
    localparam PE_IDX_OM    = 2 + `VX_CFG_EXT_DXA_ENABLED + `VX_CFG_EXT_TEX_ENABLED;
`endif
`ifdef VX_CFG_EXT_RASTER_ENABLE
    localparam PE_IDX_RASTER = 2 + `VX_CFG_EXT_DXA_ENABLED + `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_OM_ENABLED;
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    localparam PE_IDX_RTUW  = 2 + `VX_CFG_EXT_DXA_ENABLED + `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_OM_ENABLED + `VX_CFG_EXT_RASTER_ENABLED;
`endif
`ifdef VX_CFG_EXT_TFU_ENABLE
    localparam PE_IDX_TFU   = 2 + `VX_CFG_EXT_DXA_ENABLED + `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_OM_ENABLED + `VX_CFG_EXT_RASTER_ENABLED + `VX_CFG_EXT_RTU_ENABLED;
`endif

    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES)
    ) pe_execute_if[PE_COUNT]();

    VX_result_if#(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES)
    ) pe_result_if[PE_COUNT]();

    reg [PE_SEL_BITS-1:0] pe_select;
    always @(*) begin
        pe_select = PE_SEL_BITS'(PE_IDX_WCTL);
        if (inst_sfu_is_csr(execute_if.data.op_type)) begin
            pe_select = PE_SEL_BITS'(PE_IDX_CSRS);
        end
    `ifdef VX_CFG_EXT_DXA_ENABLE
        if (execute_if.data.op_type == INST_SFU_DXA) begin
            pe_select = PE_SEL_BITS'(PE_IDX_DXA);
        end
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        if (execute_if.data.op_type == INST_SFU_TEX) begin
            pe_select = PE_SEL_BITS'(PE_IDX_TEX);
        end
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        if (execute_if.data.op_type == INST_SFU_OM) begin
            pe_select = PE_SEL_BITS'(PE_IDX_OM);
        end
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        if (execute_if.data.op_type == INST_SFU_RTUW) begin
            pe_select = PE_SEL_BITS'(PE_IDX_RTUW);
        end
    `endif
    `ifdef VX_CFG_EXT_TFU_ENABLE
        if (execute_if.data.op_type == INST_SFU_TFU) begin
            pe_select = PE_SEL_BITS'(PE_IDX_TFU);
        end
    `endif
    end

    VX_pe_switch #(
        .PE_COUNT   (PE_COUNT),
        .ARBITER    ("R"),
        .REQ_OUT_BUF(0),
        .RSP_OUT_BUF(3)
    ) pe_switch (
        .clk            (clk),
        .reset          (reset),
        .pe_sel         (pe_select),
        .execute_in_if  (execute_if),
        .result_out_if  (result_if),
        .execute_out_if (pe_execute_if),
        .result_in_if   (pe_result_if)
    );

    // The warp-shared port: the warp-control unit's requests, and with
    // DXA_COMPACT the posted barrier requests of the DXA copy forms 3 and 4,
    // the two taking turns (round robin); only the former has responses.
    VX_warp_shared_if wctl_shared_if();
    VX_warp_shared_if dxa_bar_shared_if();
    if (`VX_CFG_EXT_DXA_ENABLED && (`VX_CFG_DXA_COMPACT != 0)) begin : g_sh_mux
        reg  last_dxa_r;
        wire both    = wctl_shared_if.req_valid && dxa_bar_shared_if.req_valid;
        wire grant_d = dxa_bar_shared_if.req_valid && (~wctl_shared_if.req_valid || ~last_dxa_r);
        assign warp_shared_if.req_valid = wctl_shared_if.req_valid || dxa_bar_shared_if.req_valid;
        assign warp_shared_if.req_data  = grant_d ? dxa_bar_shared_if.req_data : wctl_shared_if.req_data;
        assign wctl_shared_if.req_ready    = warp_shared_if.req_ready && ~grant_d;
        assign dxa_bar_shared_if.req_ready = warp_shared_if.req_ready && grant_d;
        assign wctl_shared_if.rsp_valid    = warp_shared_if.rsp_valid;
        assign wctl_shared_if.rsp_phase    = warp_shared_if.rsp_phase;
        assign dxa_bar_shared_if.rsp_valid = 1'b0;
        assign dxa_bar_shared_if.rsp_phase = 1'b0;
        always @(posedge clk) begin
            if (reset) begin
                last_dxa_r <= 1'b0;
            end else if (both && warp_shared_if.req_ready) begin
                last_dxa_r <= grant_d;
            end
        end
    end else begin : g_sh_wctl
        assign warp_shared_if.req_valid = wctl_shared_if.req_valid;
        assign warp_shared_if.req_data  = wctl_shared_if.req_data;
        assign wctl_shared_if.req_ready = warp_shared_if.req_ready;
        assign wctl_shared_if.rsp_valid = warp_shared_if.rsp_valid;
        assign wctl_shared_if.rsp_phase = warp_shared_if.rsp_phase;
        assign dxa_bar_shared_if.req_ready = 1'b0;
        assign dxa_bar_shared_if.rsp_valid = 1'b0;
        assign dxa_bar_shared_if.rsp_phase = 1'b0;
        `UNUSED_VAR (dxa_bar_shared_if.req_valid)
        `UNUSED_VAR (dxa_bar_shared_if.req_data)
    end

    VX_wctl_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-wctl", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES)
    ) wctl_unit (
        .clk            (clk),
        .reset          (reset),
        .execute_if     (pe_execute_if[PE_IDX_WCTL]),
        .warp_shared_if (wctl_shared_if),
        .warp_ctl_if    (warp_ctl_if),
        .result_if      (pe_result_if[PE_IDX_WCTL])
    );

    // The block's copy of the CTA contexts, read at the CSR request's CTA and
    // valid a cycle later.
    cta_ctx_t cta_ctx;

    VX_dp_ram #(
        .DATAW     ($bits(cta_ctx_t)),
        .SIZE      (NUM_CTA_MAX),
        .RDW_MODE  ("R"),
        .OUT_REG   (1)
    ) cta_ctx_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (cta_bcast.ctx_write),
        .wren  (1'b1),
        .waddr (cta_bcast.ctx_waddr),
        .wdata (cta_bcast.ctx_wdata),
        .raddr (pe_execute_if[PE_IDX_CSRS].data.header.cta_id),
        .rdata (cta_ctx)
    );

`ifdef VX_CFG_EXT_TEX_ENABLE
    // VX_CSR_TEX_DESC, one entry per warp this block serves (wid mod
    // NUM_SFU_BLOCKS == block_idx), at local index wid / NUM_SFU_BLOCKS: the
    // ceiling of NUM_WARPS / NUM_SFU_BLOCKS entries, any warp count. One read
    // port, at the block input's wid, serves the CSR unit and the TEX unit: the
    // PE switch has no input buffer, so at most one of them holds the input.
    // Undefined until written (no reset).
    localparam TD_SIZE = `CDIV(`VX_CFG_NUM_WARPS, `VX_CFG_NUM_SFU_BLOCKS);
    localparam TD_AW   = `LOG2UP(TD_SIZE);
`ifdef VX_DBG_TEX_DESC_BAD_WIDX
    // known-bad control: the local index one bit short (as SFU_BLOCK_NW_W is
    // when the block count does not divide the warp count): warps alias
    localparam TD_IW   = (TD_AW > 1) ? (TD_AW - 1) : 1;
`else
    localparam TD_IW   = TD_AW;
`endif
    wire [NW_WIDTH-1:0] td_wid = execute_if.data.header.wid;
    wire [NW_WIDTH-1:0] td_lidx = td_wid >> SFU_BLOCK_BITS;
    wire [TD_AW-1:0] td_addr = TD_AW'(td_lidx[TD_IW-1:0]);
    `UNUSED_VAR (td_lidx)
    wire [`VX_CFG_XLEN-1:0] tex_desc_rd_data, tex_desc_wr_data;
    wire tex_desc_wr_valid;
    VX_dp_ram #(
        .DATAW   (`VX_CFG_XLEN),
        .SIZE    (TD_SIZE),
        .OUT_REG (0),
        .LUTRAM  (1)
    ) tex_desc_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (tex_desc_wr_valid),
        .wren  (1'b1),
        .waddr (td_addr),
        .wdata (tex_desc_wr_data),
        .raddr (td_addr),
        .rdata (tex_desc_rd_data)
    );
`ifdef VX_DBG_TEX_DESC_LATE_LATCH
    // known-bad control: a copy of the store read at the TEX request buffer's
    // output (VX_tex_unit), so a request samples a later trip's handle
    wire [NW_WIDTH-1:0] td_late_wid;
    wire [NW_WIDTH-1:0] td_late_lidx = td_late_wid >> SFU_BLOCK_BITS;
    wire [`VX_CFG_XLEN-1:0] tex_desc_late;
    `UNUSED_VAR (td_late_lidx)
    VX_dp_ram #(
        .DATAW   (`VX_CFG_XLEN),
        .SIZE    (TD_SIZE),
        .OUT_REG (0),
        .LUTRAM  (1)
    ) tex_desc_late_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (tex_desc_wr_valid),
        .wren  (1'b1),
        .waddr (td_addr),
        .wdata (tex_desc_wr_data),
        .raddr (TD_AW'(td_late_lidx[TD_IW-1:0])),
        .rdata (tex_desc_late)
    );
`endif
`endif

    VX_csr_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-csr", INSTANCE_ID))),
        .NUM_LANES (NUM_LANES)
    ) csr_unit (
        .clk            (clk),
        .reset          (reset),
        .core_id        (core_id),
        .execute_if     (pe_execute_if[PE_IDX_CSRS]),
    `ifdef VX_CFG_EXT_F_ENABLE
        .fcsr_wid       (fcsr_wid),
        .fcsr_rd_data   (fcsr_rd_data),
        .fcsr_wr_sel    (fcsr_wr_sel),
        .fcsr_wr_data   (fcsr_wr_data),
    `endif
        .sched_csr_if   (sched_csr_if),
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_desc_rd_data  (tex_desc_rd_data),
        .tex_desc_wr_valid (tex_desc_wr_valid),
        .tex_desc_wr_data  (tex_desc_wr_data),
    `endif
        .cta_ctx        (cta_ctx),
        .result_if      (pe_result_if[PE_IDX_CSRS])
    );

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-dxa", INSTANCE_ID)))
    ) dxa_unit (
        .clk        (clk),
        .reset      (reset),
        .core_id    (core_id),
        .execute_if (pe_execute_if[PE_IDX_DXA]),
        .result_if  (pe_result_if[PE_IDX_DXA]),
        .dxa_req_bus_if (dxa_req_bus_if),
        .bar_shared_if  (dxa_bar_shared_if)
    );
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-tex", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES)
    ) tex_unit (
        .clk        (clk),
        .reset      (reset),
        .execute_if (pe_execute_if[PE_IDX_TEX]),
        .result_if  (pe_result_if[PE_IDX_TEX]),
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_desc   (tex_desc_rd_data),
    `ifdef VX_DBG_TEX_DESC_LATE_LATCH
        .late_wid      (td_late_wid),
        .tex_desc_late (tex_desc_late),
    `endif
    `endif
        .tex_bus_if (tex_bus_if)
    );
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
    // A fragment leaves the shader as a store to the OM aperture through the LSU,
    // so the SFU services no OM op; the PE slot is kept for index stability.
    assign pe_execute_if[PE_IDX_OM].ready = 1'b1;
    assign pe_result_if[PE_IDX_OM].valid  = 1'b0;
    assign pe_result_if[PE_IDX_OM].data   = '0;
    `UNUSED_VAR (pe_execute_if[PE_IDX_OM].valid)
    `UNUSED_VAR (pe_execute_if[PE_IDX_OM].data)
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // The fragment payload reaches the warp at launch, so the SFU services no
    // raster op; the PE slot is kept for index stability.
    assign pe_execute_if[PE_IDX_RASTER].ready = 1'b1;
    assign pe_result_if[PE_IDX_RASTER].valid  = 1'b0;
    assign pe_result_if[PE_IDX_RASTER].data   = '0;
    `UNUSED_VAR (pe_execute_if[PE_IDX_RASTER].valid)
    `UNUSED_VAR (pe_execute_if[PE_IDX_RASTER].data)
    `UNUSED_VAR (pe_result_if[PE_IDX_RASTER].ready)
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_unit #(
        .INSTANCE_ID   (`SFORMATF(("%s-rtuw", INSTANCE_ID))),
        .RTU_TAG_WIDTH (RTU_REQ_TAG_WIDTH),
        .NUM_LANES     (NUM_LANES)
    ) rtu_unit (
        .clk        (clk),
        .reset      (reset),
        .block_idx  (block_idx),
        .execute_if (pe_execute_if[PE_IDX_RTUW]),
        .result_if  (pe_result_if[PE_IDX_RTUW]),
        .rtu_bus_if (rtu_bus_if),
        .sched_unlock_if (sched_unlock_if),
        .active_warps (sched_csr_if.active_warps)
    );
`endif

`ifdef VX_CFG_EXT_TFU_ENABLE
    VX_tfu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-tfu", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES)
    ) tfu_unit (
        .clk        (clk),
        .reset      (reset),
        .execute_if (pe_execute_if[PE_IDX_TFU]),
        .result_if  (pe_result_if[PE_IDX_TFU])
    );
`endif

endmodule
