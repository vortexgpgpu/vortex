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

module VX_mem_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    output lmem_perf_t      lmem_perf,
`endif

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_mem_bus_if.slave     dxa_lmem_bus_if,
    VX_txbar_bus_if.master  dxa_txbar_bus_if,
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // TCU LMEM read port
    VX_mem_bus_if.slave     tcu_lmem_if,
`endif

    // the LSU blocks' memory paths
`ifdef VX_CFG_LMEM_ENABLE
    VX_lsu_mem_if.slave     lmem_if [`VX_CFG_NUM_LSU_BLOCKS],
`endif
    VX_mem_bus_if.slave     lsu_dcache_bus_if [DCACHE_NUM_REQS],

    VX_dcr_flush_if.slave   dcr_flush_if,
    input fence_op_t        flush_op,
    VX_mem_bus_if.master    dcache_bus_if [DCACHE_NUM_REQS],

    // a flush lane holds a request at the D-cache port
    output wire             busy
);
`ifndef VX_CFG_LMEM_ENABLE
    `UNUSED_SPARAM (INSTANCE_ID)
`endif
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    `STATIC_ASSERT(`VX_CFG_LMEM_ENABLED, ("TCU_WGMMA_ENABLE requires LMEM_ENABLE"))
    `STATIC_ASSERT(`VX_CFG_LMEM_LOG_SIZE <= VX_tcu_pkg::TCU_SMEM_DESC_OFF_BITS,
                   ("LMEM exceeds the smem descriptor offset field"))
`endif

`ifdef VX_CFG_LMEM_ENABLE

    `STATIC_ASSERT(`IS_DIVISBLE(`VX_CFG_LMEM_SIZE, `VX_CFG_MEM_BLOCK_SIZE * `VX_CFG_LMEM_NUM_BANKS),
                   ("LMEM_SIZE=%0d is not a whole number of block rows across the banks", `VX_CFG_LMEM_SIZE))
    // VX_lmem_unit sizes its addresses from the capacity, the window decode
    // from LMEM_LOG_SIZE; both must agree.
    `STATIC_ASSERT((`VX_CFG_LMEM_SIZE <= (1 << `VX_CFG_LMEM_LOG_SIZE)) && (2 * `VX_CFG_LMEM_SIZE > (1 << `VX_CFG_LMEM_LOG_SIZE)),
                   ("LMEM_LOG_SIZE=%0d must be clog2(LMEM_SIZE=%0d)", `VX_CFG_LMEM_LOG_SIZE, `VX_CFG_LMEM_SIZE))
    // The window ends at the next alignment boundary above its base, so the
    // base's alignment bounds the capacity.
    `STATIC_ASSERT(0 == (`VX_MEM_LMEM_BASE_ADDR % (1 << `VX_CFG_LMEM_LOG_SIZE)),
                   ("LMEM exceeds its address window: LMEM_LOG_SIZE=%0d", `VX_CFG_LMEM_LOG_SIZE))

    localparam LMEM_ADDR_WIDTH = `VX_CFG_LMEM_LOG_SIZE - `CLOG2(LSU_MEM_WORD_SIZE);

    // DMA arbiter: merge DXA writes and/or TCU reads onto single DMA port.

    VX_mem_bus_if #(
        .DATA_SIZE   (LMEM_DMA_DATA_SIZE),
        .TAG_WIDTH   (LMEM_DMA_TAG_WIDTH),
        .ATTR_WIDTH  (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH  (LMEM_DMA_ADDR_WIDTH)
    ) lmem_dma_if();

    localparam LMEM_DMA_IN_TAG_W = LMEM_DMA_IN_TAG_MAX;

    if (LMEM_DMA_INPUTS > 0) begin : g_lmem_dma

        VX_mem_bus_if #(
            .DATA_SIZE   (LMEM_DMA_DATA_SIZE),
            .TAG_WIDTH   (LMEM_DMA_IN_TAG_W),
            .ATTR_WIDTH  (LMEM_DMA_ATTR_W),
            .ADDR_WIDTH  (LMEM_DMA_ADDR_WIDTH)
        ) dma_arb_in_if[LMEM_DMA_INPUTS]();

        VX_mem_bus_if #(
            .DATA_SIZE   (LMEM_DMA_DATA_SIZE),
            .TAG_WIDTH   (LMEM_DMA_TAG_WIDTH),
            .ATTR_WIDTH  (LMEM_DMA_ATTR_W),
            .ADDR_WIDTH  (LMEM_DMA_ADDR_WIDTH)
        ) dma_arb_out_if[1]();

        // Wire DXA and/or TCU into the arbiter input array.
    `ifdef VX_CFG_EXT_DXA_ENABLE
        // DXA issues LMEM-relative word addresses directly (issuer_lmem_base + intra,
        // with multicast replay adding r×smem_stride per beat), so no per-slot
        // address translation is needed here.
        VX_mem_bus_connect dma_arb_in_lmem_dma_dxa_idx_connect (
            .bus_in_if  (dxa_lmem_bus_if),
            .bus_out_if (dma_arb_in_if[LMEM_DMA_DXA_IDX])
        );
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        VX_mem_bus_connect dma_arb_in_lmem_dma_tcu_idx_connect (
            .bus_in_if  (tcu_lmem_if),
            .bus_out_if (dma_arb_in_if[LMEM_DMA_TCU_IDX])
        );
    `endif

        // Round-robin, so a DXA write stream cannot starve the TCU's operand reads.
        VX_mem_bus_arb #(
            .NUM_INPUTS  (LMEM_DMA_INPUTS),
            .NUM_OUTPUTS (1),
            .DATA_SIZE   (LMEM_DMA_DATA_SIZE),
            .TAG_WIDTH   (LMEM_DMA_IN_TAG_W),
            .ATTR_WIDTH  (LMEM_DMA_ATTR_W),
            .ADDR_WIDTH  (LMEM_DMA_ADDR_WIDTH),
            .ARBITER     ("R")
        ) lmem_dma_arb (
            .clk         (clk),
            .reset       (reset),
            .bus_in_if   (dma_arb_in_if),
            .bus_out_if  (dma_arb_out_if)
        );

        VX_mem_bus_connect lmem_dma_connect (
            .bus_in_if  (dma_arb_out_if[0]),
            .bus_out_if (lmem_dma_if)
        );

    `ifdef VX_CFG_EXT_DXA_ENABLE
        wire [`VX_CFG_LMEM_NUM_BANKS-1:0] dxa_bank_wr_fire;
        for (genvar i = 0; i < `VX_CFG_LMEM_NUM_BANKS; ++i) begin : g_dxa_bank_wr_fire
            assign dxa_bank_wr_fire[i] = lmem_dma_if.req_valid
                                      && lmem_dma_if.req_ready
                                      && lmem_dma_if.req_data.rw
                                      && (|lmem_dma_if.req_data.byteen[i*LSU_MEM_WORD_SIZE +: LSU_MEM_WORD_SIZE]);
        end

        VX_dxa_completion #(
            .INSTANCE_ID (`SFORMATF(("%s-lmem-dma-compl_det", INSTANCE_ID))),
            .NUM_BANKS   (`VX_CFG_LMEM_NUM_BANKS),
            .ATTR_WIDTH  (DXA_LMEM_ATTR_W)
        ) dxa_completion_detect (
            .clk           (clk),
            .reset         (reset),
            .bank_wr_fire  (dxa_bank_wr_fire),
            .bank_wr_attr  (DXA_LMEM_ATTR_W'(lmem_dma_if.req_data.attr)),
            .txbar_bus_if  (dxa_txbar_bus_if)
        );

        `ifdef DBG_TRACE_DXA
        always @(posedge clk) begin
            if (dxa_txbar_bus_if.valid && !reset) begin
                `TRACE(2, ("%t: %s-lmem-dma: dxa_txbar valid=1, bar_addr=0x%0h, ready=%b\n",
                    $time, INSTANCE_ID, dxa_txbar_bus_if.data.addr, dxa_txbar_bus_if.ready))
            end
        end
        `endif

    `endif

    end else begin : g_no_lmem_dma

        assign lmem_dma_if.req_valid = 1'b0;
        assign lmem_dma_if.req_data  = '0;
        `UNUSED_VAR (lmem_dma_if.req_ready)

        `UNUSED_VAR (lmem_dma_if.rsp_valid)
        `UNUSED_VAR (lmem_dma_if.rsp_data)
        assign lmem_dma_if.rsp_ready = 1'b0;

    end

    VX_lmem_unit #(
        .INSTANCE_ID   (`SFORMATF(("%s-lmem", INSTANCE_ID))),
        .SIZE          (`VX_CFG_LMEM_SIZE),
        .NUM_BLOCKS    (`VX_CFG_NUM_LSU_BLOCKS),
        .NUM_LANES     (`VX_CFG_NUM_LSU_LANES),
        .NUM_BANKS     (`VX_CFG_LMEM_NUM_BANKS),
        .WORD_SIZE     (LSU_MEM_WORD_SIZE),
        .LANE_SIZE     (LSU_WORD_SIZE),
        .ADDR_WIDTH    (LMEM_ADDR_WIDTH),
        .TAG_WIDTH     (LSU_TAG_WIDTH),
        .DMA_ENABLE    (LMEM_DMA_EN),
        .DMA_TAG_WIDTH (LMEM_DMA_TAG_WIDTH),
        .AMO_ENABLE    (`VX_CFG_EXT_A_ENABLED)
    ) lmem_unit (
        .clk           (clk),
        .reset         (reset),
    `ifdef PERF_ENABLE
        .lmem_perf     (lmem_perf),
    `endif
        .lsu_mem_if    (lmem_if),
        .dma_bus_if    (lmem_dma_if)
    );

`else

`ifdef PERF_ENABLE
    assign lmem_perf = '0;
`endif

`endif

    // A private dcache takes the lanes straight from the adapter, whose drain
    // store_drained already waits for, so one token suffices. Otherwise (a
    // shared dcache, or none) the lanes are buffered independently before the
    // next flush point, so a store on one lane can still be queued when another
    // lane's token arrives: every lane then carries its own token behind its
    // stores, and the flush is done when every lane's is.
    localparam DCACHE_PRIVATE = (`VX_CFG_SOCKET_SIZE == `VX_CFG_NUM_DCACHES);
    localparam FLUSH_LANES = DCACHE_PRIVATE ? 1 : DCACHE_NUM_REQS;
    VX_dcr_flush_if lane_flush_if [FLUSH_LANES] ();
    wire [FLUSH_LANES-1:0] lane_flush_done;
    for (genvar k = 0; k < FLUSH_LANES; ++k) begin : g_lane_flush
        assign lane_flush_if[k].req = dcr_flush_if.req;
        assign lane_flush_done[k] = lane_flush_if[k].done;
    end
    assign dcr_flush_if.done = (& lane_flush_done);

    wire [FLUSH_LANES-1:0] flush_req_valid;
    for (genvar k = 0; k < FLUSH_LANES; ++k) begin : g_flush_req_valid
        assign flush_req_valid[k] = dcache_bus_if[k].req_valid;
    end
    assign busy = (| flush_req_valid);

`ifdef VX_CFG_EXT_AMO64_ENABLE
    `STATIC_ASSERT ((`VX_CFG_NUM_LSU_LANES > 1) && (DCACHE_WORD_SIZE >= 8),
        ("AMO64 needs the dcache coalescer to fuse a wide atomic's two lanes"))
`endif

    // A block's D-cache request carries a clear tag LSB, the flush arbiter's
    // select bit; the block takes the cache response directly and drops the
    // flush token's.
    for (genvar i = 0; i < DCACHE_NUM_REQS; ++i) begin : g_dcache_bus_if
        if (i < FLUSH_LANES) begin : g_flush_lane
            VX_mem_bus_if #(
                .DATA_SIZE (DCACHE_WORD_SIZE),
                .TAG_WIDTH (DCACHE_CORE_TAG_WIDTH)
            ) flush_core_if();

            assign flush_core_if.req_valid       = lsu_dcache_bus_if[i].req_valid;
            assign flush_core_if.req_data.rw     = lsu_dcache_bus_if[i].req_data.rw;
            assign flush_core_if.req_data.addr   = lsu_dcache_bus_if[i].req_data.addr;
            assign flush_core_if.req_data.data   = lsu_dcache_bus_if[i].req_data.data;
            assign flush_core_if.req_data.byteen = lsu_dcache_bus_if[i].req_data.byteen;
            assign flush_core_if.req_data.attr   = lsu_dcache_bus_if[i].req_data.attr;
            assign flush_core_if.req_data.tag    = lsu_dcache_bus_if[i].req_data.tag[DCACHE_TAG_WIDTH-1:1];
            assign lsu_dcache_bus_if[i].req_ready = flush_core_if.req_ready;
            `UNUSED_VAR (lsu_dcache_bus_if[i].req_data.tag[0])

            assign lsu_dcache_bus_if[i].rsp_valid = dcache_bus_if[i].rsp_valid;
            assign lsu_dcache_bus_if[i].rsp_data  = dcache_bus_if[i].rsp_data;
            assign flush_core_if.rsp_ready        = lsu_dcache_bus_if[i].rsp_ready;
            `UNUSED_VAR (flush_core_if.rsp_valid)
            `UNUSED_VAR (flush_core_if.rsp_data)

            VX_dcr_flush #(
                .WORD_SIZE (DCACHE_WORD_SIZE),
                .TAG_WIDTH (DCACHE_CORE_TAG_WIDTH),
                .REQ_OUT_BUF (3) // register core dcache-request boundary; rsp already registered by L1 CORE_OUT_BUF
            ) dcr_flush (
                .clk          (clk),
                .reset        (reset),
                .dcr_flush_if (lane_flush_if[i]),
                .flush_op     (flush_op),
                .core_bus_if  (flush_core_if),
                .cache_bus_if (dcache_bus_if[i])
            );
        end else begin : g_passthru_lane
            // The tag passes unchanged: its clear LSB stands where the flush lane's
            // select bit does, so every lane encodes one request's tag alike and
            // the cache's read merge compares like with like.
            assign dcache_bus_if[i].req_valid       = lsu_dcache_bus_if[i].req_valid;
            assign dcache_bus_if[i].req_data.rw     = lsu_dcache_bus_if[i].req_data.rw;
            assign dcache_bus_if[i].req_data.addr   = lsu_dcache_bus_if[i].req_data.addr;
            assign dcache_bus_if[i].req_data.data   = lsu_dcache_bus_if[i].req_data.data;
            assign dcache_bus_if[i].req_data.byteen = lsu_dcache_bus_if[i].req_data.byteen;
            assign dcache_bus_if[i].req_data.attr   = lsu_dcache_bus_if[i].req_data.attr;
            assign dcache_bus_if[i].req_data.tag    = lsu_dcache_bus_if[i].req_data.tag;
            assign lsu_dcache_bus_if[i].req_ready   = dcache_bus_if[i].req_ready;

            assign lsu_dcache_bus_if[i].rsp_valid     = dcache_bus_if[i].rsp_valid;
            assign lsu_dcache_bus_if[i].rsp_data.data = dcache_bus_if[i].rsp_data.data;
            assign lsu_dcache_bus_if[i].rsp_data.tag  = dcache_bus_if[i].rsp_data.tag;
            assign dcache_bus_if[i].rsp_ready         = lsu_dcache_bus_if[i].rsp_ready;
        end
    end

endmodule
