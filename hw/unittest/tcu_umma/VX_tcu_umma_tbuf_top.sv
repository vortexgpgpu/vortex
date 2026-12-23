`include "VX_define.vh"

// The UMMA engine with the tile buffers its MMA steps read: VX_tcu_shared
// (the engine, the shared B buffer and the LMEM port) and each block's A
// buffer, as VX_core and VX_tcu_block connect them, without the blocks'
// cores. A block takes the presented step when its core admits one and its A
// and B buffers are ready, as VX_tcu_core's ready does for a step, so the
// step's take, and the engine's next load, see the buffers' ready logic.
// Every port is a top-level port, so no operand field is a constant.
module VX_tcu_umma_tbuf_top import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter BLOCK_SIZE = `VX_CFG_NUM_TCU_BLOCKS
) (
    input  wire clk,
    input  wire reset,

    // Each block's TMEM and tc ops, and their responses
    input  wire [BLOCK_SIZE-1:0]                            op_valid,
    input  wire [BLOCK_SIZE-1:0][$bits(tcu_execute_t)-1:0]  op_data,
    output wire [BLOCK_SIZE-1:0]                            op_ready,
    output wire [BLOCK_SIZE-1:0]                            rsp_valid,
    output wire [BLOCK_SIZE-1:0][$bits(tcu_result_t)-1:0]   rsp_data,
    input  wire [BLOCK_SIZE-1:0]                            rsp_ready,

    // The presented MMA step and its A and B operands, per block
    output wire [BLOCK_SIZE-1:0]                            job_valid,
    output wire [BLOCK_SIZE-1:0][$bits(tcu_execute_t)-1:0]  job_data,
    output wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] job_rs1_data,
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   job_rs2_data,
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    output wire [BLOCK_SIZE-1:0][TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta,
    output wire [BLOCK_SIZE-1:0][TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta_hi,
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    output wire [BLOCK_SIZE-1:0][TCU_TC_M+TCU_TC_N-1:0][TCU_MX_MAX_SF-1:0][7:0] job_sf,
`endif
    // The core admits a step; it takes it when its tile buffers are ready
    input  wire [BLOCK_SIZE-1:0]                            core_admit,
    output wire [BLOCK_SIZE-1:0]                            core_ready,

    // Step results from the cores
    input  wire [BLOCK_SIZE-1:0]                            jres_valid,
    input  wire [BLOCK_SIZE-1:0][`VX_CFG_NUM_THREADS-1:0][31:0] jres_data,

    // tc.commit arrivals
    output wire                                             bar_valid,
    output txbar_t                                          bar_data,
    input  wire                                             bar_ready,

    // The tile buffers' LMEM read port
    output wire                                             lmem_req_valid,
    input  wire                                             lmem_req_ready,
    output wire [`VX_CFG_LMEM_LOG_SIZE-`CLOG2(LSU_WORD_SIZE)-`CLOG2(`VX_CFG_LMEM_NUM_BANKS)-1:0] lmem_req_addr,
    output wire [TCU_LMEM_TAG_W-1:0]                        lmem_req_tag,
    input  wire                                             lmem_rsp_valid,
    input  wire [`VX_CFG_LMEM_NUM_BANKS*`VX_CFG_XLEN-1:0]   lmem_rsp_data,
    input  wire [TCU_LMEM_TAG_W-1:0]                        lmem_rsp_tag
);
    localparam BANK_ADDR_W = `VX_CFG_LMEM_LOG_SIZE - `CLOG2(LSU_WORD_SIZE) - `CLOG2(`VX_CFG_LMEM_NUM_BANKS);

    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE),
        .TAG_WIDTH  (TCU_LMEM_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (BANK_ADDR_W)
    ) lmem_if();

    assign lmem_req_valid        = lmem_if.req_valid;
    assign lmem_if.req_ready     = lmem_req_ready;
    assign lmem_req_addr         = lmem_if.req_data.addr;
    assign lmem_req_tag          = lmem_if.req_data.tag;
    assign lmem_if.rsp_valid     = lmem_rsp_valid;
    assign lmem_if.rsp_data.data = lmem_rsp_data;
    assign lmem_if.rsp_data.tag  = lmem_rsp_tag;
    `UNUSED_VAR (lmem_if.req_data.rw)
    `UNUSED_VAR (lmem_if.req_data.data)
    `UNUSED_VAR (lmem_if.req_data.byteen)
    `UNUSED_VAR (lmem_if.req_data.attr)
    `UNUSED_VAR (lmem_if.rsp_ready)

    VX_txbar_bus_if bar_if();
    assign bar_valid    = bar_if.valid;
    assign bar_data     = bar_if.data;
    assign bar_if.ready = bar_ready;

    // The cores' execute handshakes, which only WGMMA builds observe
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) exec_if [BLOCK_SIZE] ();

    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE),
        .TAG_WIDTH  (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (BANK_ADDR_W)
    ) abuf_lmem_if [BLOCK_SIZE] ();

    VX_tcu_job_if job_if [BLOCK_SIZE] ();

    wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] bbuf_rs2_data;
    wire [BLOCK_SIZE-1:0] bbuf_ready;
    wire [BLOCK_SIZE-1:0] cta_conflict;
    `UNUSED_VAR (cta_conflict)
`ifdef PERF_ENABLE
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_stalls;
    wire [BLOCK_SIZE-1:0][PERF_CTR_BITS-1:0] abuf_lmem_reads;
`endif

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_blocks
        assign exec_if[b].valid = 1'b0;
        assign exec_if[b].data  = '0;
        assign exec_if[b].ready = 1'b0;
        `UNUSED_VAR ({exec_if[b].valid, exec_if[b].data, exec_if[b].ready})

        assign job_if[b].op_valid  = op_valid[b];
        assign job_if[b].op_data   = op_data[b];
        assign op_ready[b]         = job_if[b].op_ready;
        assign rsp_valid[b]        = job_if[b].rsp_valid;
        assign rsp_data[b]         = job_if[b].rsp_data;
        assign job_if[b].rsp_ready = rsp_ready[b];
        assign job_valid[b]        = job_if[b].job_valid;
        assign job_data[b]         = job_if[b].job_data;
        assign job_if[b].jres_valid = jres_valid[b];
        assign job_if[b].jres_data  = jres_data[b];
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        assign job_meta[b]    = job_if[b].job_meta;
        assign job_meta_hi[b] = job_if[b].job_meta_hi;
    `endif
    `ifdef VX_CFG_TCU_MX_ENABLE
        assign job_sf[b]      = job_if[b].job_sf;
    `endif

        // The block's A buffer, as VX_tcu_block builds it for UMMA
        tcu_tbuf_req_t req;
        assign req = job_if[b].tbuf_req;
        wire abuf_ready;

        VX_tcu_abuf #(
            .INSTANCE_ID    (`SFORMATF(("umma_tbuf_top-abuf%0d", b))),
            .NUM_BANKS      (`VX_CFG_LMEM_NUM_BANKS),
            .BANK_ADDR_WIDTH(BANK_ADDR_W)
        ) abuf (
            .clk            (clk),
            .reset          (reset),
        `ifdef PERF_ENABLE
            .abuf_stalls    (abuf_stalls[b]),
            .lmem_reads     (abuf_lmem_reads[b]),
        `endif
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
            .a_fill_valid   (job_if[b].a_fill_valid),
            .a_fill_idx     (job_if[b].a_fill_idx),
            .a_fill_data    (job_if[b].a_fill_data),
            .tcu_lmem_if    (abuf_lmem_if[b]),
            .abuf_ready     (abuf_ready),
            .abuf_rs1_data  (job_rs1_data[b])
        );
        `UNUSED_VAR (req)

        assign core_ready[b]        = core_admit[b] && abuf_ready && bbuf_ready[b];
        assign job_if[b].core_ready = core_ready[b];
        assign job_rs2_data[b]      = bbuf_rs2_data[b];
    end

    VX_tcu_shared #(
        .INSTANCE_ID ("umma_tbuf_top"),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) tcu_shared (
    `ifdef PERF_ENABLE
        `UNUSED_PIN (tcu_perf),
    `endif
        .exec_if          (exec_if),
        .bbuf_rs2_data    (bbuf_rs2_data),
        .bbuf_ready       (bbuf_ready),
        .cta_conflict     (cta_conflict),
        .abuf_lmem_if     (abuf_lmem_if),
    `ifdef PERF_ENABLE
        .abuf_stalls      (abuf_stalls),
        .abuf_lmem_reads  (abuf_lmem_reads),
    `endif
        .tcu_lmem_if      (lmem_if),
        .job_if           (job_if),
        .tcu_bar_if       (bar_if),
        .cta_bcast        ('0),
        .clk              (clk),
        .reset            (reset)
    );

endmodule
