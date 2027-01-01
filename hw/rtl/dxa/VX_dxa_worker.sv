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

// DXA worker: purely structural — wire declarations and module
// instantiations. All logic lives in the submodules:
//   setup → addr_gen → gmem_req → smem_wr + watchdog

`include "VX_define.vh"

module VX_dxa_worker import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter GMEM_TAG_WIDTH = SOCKET_MEM_TAG_WIDTH,
    // SMEM write output buffer (`TO_OUT_BUF_*` encoding)
    parameter SMEM_OUT_BUF = 0
) (
    input wire clk,
    input wire reset,
`ifdef PERF_ENABLE
    output dxa_perf_t dxa_perf,
`endif
    VX_dxa_worker_req_if.slave req_if,
    // no transfer is running: a request accepted now starts at once instead
    // of waiting staged behind the running one
    output wire xfer_idle,
    VX_mem_bus_if.master gmem_bus_if,
    VX_mem_bus_if.master smem_bus_if,
    // the shared-memory output holds a head, going or held (DXA_LMEM_ROW)
    output wire          smem_head
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam GMEM_BYTES      = `VX_CFG_L2_WORD_SIZE;
    localparam GMEM_DATAW      = GMEM_BYTES * 8;
    localparam GMEM_OFF_BITS   = `CLOG2(GMEM_BYTES);
    localparam GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - GMEM_OFF_BITS;

    localparam SMEM_BYTES      = DXA_LMEM_WORD_SIZE;
    localparam SMEM_ADDR_WIDTH = DXA_LMEM_ADDR_W;

    localparam SEQ_W = DXA_LINE_CNT_W;
    localparam CTXS  = `VX_CFG_DXA_CONTEXTS;
    localparam CTX_W = `LOG2UP(CTXS);
    // contexts are compared by index, never decoded from a mask of address
    // bits, so any count of at least one works
    `STATIC_ASSERT (CTXS >= 1, ("invalid parameter"))

    // ════════════════════════════════════════════════════════════════════
    // Inter-module wires
    // ════════════════════════════════════════════════════════════════════

    // setup → downstream
    wire                        transfer_active;
    assign xfer_idle = ~transfer_active;
    wire                        pipeline_start;
    dxa_setup_params_t          setup_params;
    wire [CTX_W-1:0]            agu_ctx;
    wire [CTXS-1:0]             ctx_active;
    dxa_ctx_meta_t [CTXS-1:0]   ctx_meta;
    wire [NW_WIDTH-1:0]         active_wid;
    wire                        active_is_multicast;
    wire [`VX_CFG_NUM_WARPS-1:0]       active_cta_mask;
    wire [31:0]                 active_smem_stride;

    // addr_gen → gmem_req
    wire                        ag_valid;
    wire                        ag_ready;
    wire [GMEM_ADDR_WIDTH-1:0]  ag_cl_addr;
    dxa_line_tag_t              ag_tag;
    wire                        ag_oob;
    wire                        ag_last;
    wire [31:0]                 ag_cfill;
    wire                        ag_dest_kmajor;
    wire [15:0]                 ag_per_lane_stride_bytes;
    wire [3:0]                  ag_elem_bytes;
    wire [1:0]                  ag_dest_mode;
    wire [3:0]                  ag_lg_ratio;
    wire [3:0]                  ag_lg_tcN;
    wire [3:0]                  ag_lg_nsteps;
    wire [3:0]                  ag_lg_bkK;
    wire [DXA_SMEM_ADDR_W-1:0]  ag_smem_base;

    // gmem_req → smem_wr (direct-drain channel).
    wire                        sw_valid;
    wire                        sw_ready;
    wire [GMEM_DATAW-1:0]       sw_data;
    wire [DXA_SMEM_ADDR_W-1:0]  sw_smem_byte_addr;
    wire [GMEM_OFF_BITS-1:0]    sw_byte_offset;
    wire [GMEM_OFF_BITS:0]      sw_valid_length;
    wire                        sw_oob;
    wire                        sw_last;
    wire [SEQ_W-1:0]            sw_outstanding;
    wire [CTX_W-1:0]            sw_ctx;
    wire [CTXS-1:0]             ctx_last;
    wire [31:0]                 sw_cfill;

    // smem_wr → gmem_req (line drained)
    wire                        sw_release_en;
    wire [CTX_W-1:0]            sw_release_ctx;

    // smem_wr → setup (completion)
    wire                        transfer_done;
    wire [CTX_W-1:0]            done_ctx;
    wire [31:0]                 wr_done_count;
    wire                        smem_req_fire;

    // gmem_req → watchdog
    wire                        gmem_req_fire;
    wire                        stall_no_slot;

`ifdef PERF_ENABLE
    wire [31:0]                 perf_gmem_reqs;
    wire [31:0]                 perf_gmem_span_cycles;
    wire [31:0]                 perf_lmem_writes;
`endif

    // ════════════════════════════════════════════════════════════════════
    // Stage 1: Setup
    // ════════════════════════════════════════════════════════════════════

    VX_dxa_setup #(
        .CTXS (CTXS)
    ) setup (
        .clk                  (clk),
        .reset                (reset),
        .req_valid            (req_if.valid),
        .req_ready            (req_if.ready),
        .req_data             (req_if.req_data),
        .desc_data            (req_if.desc_data),
        .transfer_done        (transfer_done),
        .done_ctx             (done_ctx),
        .agu_busy             (ag_valid),
        .transfer_active      (transfer_active),
        .pipeline_start       (pipeline_start),
        .setup_params         (setup_params),
        .agu_ctx              (agu_ctx),
        .ctx_active           (ctx_active),
        .ctx_meta             (ctx_meta),
        .active_wid           (active_wid),
        .active_is_multicast  (active_is_multicast),
        .active_cta_mask      (active_cta_mask),
        .active_smem_stride   (active_smem_stride)
    );

    // ════════════════════════════════════════════════════════════════════
    // Stage 2: Address Generator
    // ════════════════════════════════════════════════════════════════════

    VX_dxa_addr_gen #(
        .GMEM_LINE_SIZE  (GMEM_BYTES),
        .GMEM_ADDR_WIDTH (GMEM_ADDR_WIDTH)
    ) addr_gen (
        .clk                  (clk),
        .reset                (reset),
        .start                (pipeline_start),
        .setup_params         (setup_params),
        .out_valid            (ag_valid),
        .out_ready            (ag_ready),
        .out_cl_addr          (ag_cl_addr),
        .out_tag              (ag_tag),
        .out_oob              (ag_oob),
        .out_last             (ag_last),
        .out_cfill            (ag_cfill),
        .out_dest_kmajor      (ag_dest_kmajor),
        .out_per_lane_stride_bytes (ag_per_lane_stride_bytes),
        .out_elem_bytes       (ag_elem_bytes),
        .out_dest_mode        (ag_dest_mode),
        .out_lg_ratio         (ag_lg_ratio),
        .out_lg_tcN           (ag_lg_tcN),
        .out_lg_nsteps        (ag_lg_nsteps),
        .out_lg_bkK           (ag_lg_bkK),
        .out_smem_base        (ag_smem_base)
    );

    // ════════════════════════════════════════════════════════════════════
    // Stage 3: GMEM Request Issuer
    // ════════════════════════════════════════════════════════════════════

    // The request issuer registers its own gmem output (VX_mem_bus_slice), so
    // gmem_bus_if is already a clean flopped producer boundary here.
    VX_dxa_gmem_req #(
        .GMEM_ADDR_WIDTH (GMEM_ADDR_WIDTH),
        .GMEM_TAG_WIDTH  (GMEM_TAG_WIDTH),
        .CL_OFF_BITS     (GMEM_OFF_BITS),
        .SMEM_ADDR_W     (DXA_SMEM_ADDR_W),
        .CTXS            (CTXS)
    ) gmem_req (
        .clk                (clk),
        .reset              (reset),
    `ifdef PERF_ENABLE
        .perf_gmem_reqs       (perf_gmem_reqs),
        .perf_gmem_span_cycles(perf_gmem_span_cycles),
    `endif
        .transfer_active    (transfer_active),
        .transfer_start     (pipeline_start),
        .active_uuid        (ctx_meta[agu_ctx].uuid),
        .ag_valid           (ag_valid),
        .ag_ready           (ag_ready),
        .ag_cl_addr         (ag_cl_addr),
        .ag_tag             (ag_tag),
        .ag_oob             (ag_oob),
        .ag_last            (ag_last),
        .ag_ctx             (agu_ctx),
        .gmem_bus_if        (gmem_bus_if),
        .sw_valid           (sw_valid),
        .sw_ready           (sw_ready),
        .sw_data            (sw_data),
        .sw_smem_byte_addr  (sw_smem_byte_addr),
        .sw_byte_offset     (sw_byte_offset),
        .sw_valid_length    (sw_valid_length),
        .sw_oob             (sw_oob),
        .sw_last            (sw_last),
        .sw_outstanding     (sw_outstanding),
        .sw_ctx             (sw_ctx),
        .ctx_last           (ctx_last),
        .release_en         (sw_release_en),
        .release_ctx        (sw_release_ctx),
        .gmem_req_fire      (gmem_req_fire),
        .stall_no_slot      (stall_no_slot)
    );

    // ════════════════════════════════════════════════════════════════════
    // Stage 4: SMEM Writer (gmem_req drives smem_wr directly via the
    // sw_* channel; smem_wr's two line slots handle out-of-order drain).
    // ════════════════════════════════════════════════════════════════════

    // One transfer at a time: the generator holds its fill value. Several: the
    // line may belong to an older transfer than the generator's.
    if (CTXS == 1) begin : g_ctx1_cfill
        assign sw_cfill = ag_cfill;
    end else begin : g_ctxn_cfill
        assign sw_cfill = ctx_meta[sw_ctx].cfill;
        `UNUSED_VAR (ag_cfill)
    end

    VX_dxa_smem_wr #(
        .CL_SIZE         (GMEM_BYTES),
        .SMEM_WORD_SIZE  (SMEM_BYTES),
        .SMEM_ADDR_WIDTH (SMEM_ADDR_WIDTH),
        .GMEM_DATAW      (GMEM_DATAW),
        .CTXS            (CTXS),
        .OUT_BUF         (SMEM_OUT_BUF)
    ) smem_wr (
        .clk                   (clk),
        .reset                 (reset),
    `ifdef PERF_ENABLE
        .perf_lmem_writes      (perf_lmem_writes),
    `endif
        .transfer_active       (transfer_active),
        .transfer_start        (pipeline_start),
        .cfill                 (sw_cfill),
        .ctx_meta              (ctx_meta),
        .sw_valid              (sw_valid),
        .sw_ready              (sw_ready),
        .sw_data               (sw_data),
        .sw_smem_byte_addr     (sw_smem_byte_addr),
        .sw_byte_offset        (sw_byte_offset),
        .sw_valid_length       (sw_valid_length),
        .sw_oob                (sw_oob),
        .sw_last               (sw_last),
        .sw_outstanding        (sw_outstanding),
        .sw_ctx                (sw_ctx),
        .ctx_last              (ctx_last),
        .release_en            (sw_release_en),
        .release_ctx           (sw_release_ctx),
        .smem_bus_if           (smem_bus_if),
        .smem_head             (smem_head),
        .transfer_done         (transfer_done),
        .done_ctx              (done_ctx),
        .wr_done_count         (wr_done_count),
        .smem_req_fire         (smem_req_fire),
        .is_multicast          (active_is_multicast),
        .cta_mask              (active_cta_mask),
        .smem_stride           (active_smem_stride),
        .dest_kmajor           (ag_dest_kmajor),
        .per_lane_stride_bytes (ag_per_lane_stride_bytes),
        .elem_bytes            (ag_elem_bytes),
        .dest_mode             (ag_dest_mode),
        .lg_ratio              (ag_lg_ratio),
        .lg_tcN                (ag_lg_tcN),
        .lg_nsteps             (ag_lg_nsteps),
        .lg_bkK                (ag_lg_bkK),
        .smem_base             (ag_smem_base)
    );

    // ════════════════════════════════════════════════════════════════════
    // Watchdog
    // ════════════════════════════════════════════════════════════════════

    VX_dxa_watchdog #(
        .INSTANCE_ID (INSTANCE_ID)
    ) watchdog (
        .clk              (clk),
        .reset            (reset),
        .transfer_active  (transfer_active),
        .gmem_req_fire    (gmem_req_fire),
        .gmem_rsp_valid   (sw_valid && sw_ready),  // any CL delivered to smem_wr
        .smem_req_fire    (smem_req_fire),
        .active_core_id   (ctx_meta[agu_ctx].core_id),
        .active_wid       (active_wid),
        .active_bar_addr  (ctx_meta[agu_ctx].bar_addr)
    );

    // ════════════════════════════════════════════════════════════════════
    // Perf counters
    // ════════════════════════════════════════════════════════════════════

`ifdef PERF_ENABLE
    localparam PERF_READS_W = 16;
    reg [PERF_CTR_BITS-1:0] perf_transfers_r;
    reg [PERF_CTR_BITS-1:0] perf_gmem_reads_r;
    reg [PERF_CTR_BITS-1:0] perf_gmem_dedup_r;
    reg [PERF_CTR_BITS-1:0] perf_lmem_writes_r;
    reg [PERF_CTR_BITS-1:0] perf_gmem_lt_r;
    reg [PERF_CTR_BITS-1:0] perf_noslot_r;
    reg [PERF_CTR_BITS-1:0] perf_active_r;
    reg [PERF_CTR_BITS-1:0] perf_port_stalls_r;
    reg [PERF_CTR_BITS-1:0] perf_drain_stalls_r;
    reg [PERF_CTR_BITS-1:0] perf_outstanding_r;
    reg [PERF_READS_W-1:0]  perf_reads_r;    // GMEM reads issued and not yet returned

    wire perf_read_ret = gmem_bus_if.rsp_valid && gmem_bus_if.rsp_ready;

    // This cycle's contribution of each counter. One transfer at a time: its
    // totals, added at completion. Several overlap, so their events are added
    // as they happen, and the latency counts every running transfer.
    wire [31:0] perf_gmem_reads_inc, perf_lmem_writes_inc, perf_gmem_lt_inc;
    if (CTXS == 1) begin : g_ctx1_perf
        assign perf_gmem_reads_inc  = transfer_done ? perf_gmem_reqs : '0;
        assign perf_lmem_writes_inc = transfer_done ? perf_lmem_writes : '0;
        assign perf_gmem_lt_inc     = transfer_done ? perf_gmem_span_cycles : '0;
    end else begin : g_ctxn_perf
        assign perf_gmem_reads_inc  = 32'(gmem_req_fire);
        assign perf_lmem_writes_inc = 32'(smem_req_fire);
        assign perf_gmem_lt_inc     = 32'($countones(ctx_active));
        `UNUSED_VAR (perf_gmem_reqs)
        `UNUSED_VAR (perf_lmem_writes)
        `UNUSED_VAR (perf_gmem_span_cycles)
    end

    always @(posedge clk) begin
        if (reset) begin
            perf_transfers_r   <= '0;
            perf_gmem_reads_r  <= '0;
            perf_gmem_dedup_r  <= '0;
            perf_lmem_writes_r <= '0;
            perf_gmem_lt_r     <= '0;
            perf_noslot_r      <= '0;
            perf_active_r      <= '0;
            perf_port_stalls_r <= '0;
            perf_drain_stalls_r <= '0;
            perf_outstanding_r <= '0;
            perf_reads_r       <= '0;
        end else begin
            if (stall_no_slot) begin
                perf_noslot_r <= perf_noslot_r + PERF_CTR_BITS'(1);
            end
            perf_transfers_r   <= perf_transfers_r + PERF_CTR_BITS'(transfer_done);
            perf_gmem_reads_r  <= perf_gmem_reads_r + PERF_CTR_BITS'(perf_gmem_reads_inc);
            perf_lmem_writes_r <= perf_lmem_writes_r + PERF_CTR_BITS'(perf_lmem_writes_inc);
            perf_gmem_lt_r     <= perf_gmem_lt_r + PERF_CTR_BITS'(perf_gmem_lt_inc);
            perf_active_r      <= perf_active_r + PERF_CTR_BITS'(|ctx_active);
            perf_port_stalls_r <= perf_port_stalls_r + PERF_CTR_BITS'(ag_valid && ~ag_oob && ~ag_ready);
            perf_drain_stalls_r <= perf_drain_stalls_r + PERF_CTR_BITS'(sw_valid && ~sw_ready);
            perf_outstanding_r <= perf_outstanding_r + PERF_CTR_BITS'(perf_reads_r);
            perf_reads_r       <= perf_reads_r + PERF_READS_W'(gmem_req_fire) - PERF_READS_W'(perf_read_ret);
        end
    end
    assign dxa_perf.transfers    = perf_transfers_r;
    assign dxa_perf.gmem_reads   = perf_gmem_reads_r;
    assign dxa_perf.gmem_dedup   = perf_gmem_dedup_r;
    assign dxa_perf.lmem_writes  = perf_lmem_writes_r;
    assign dxa_perf.gmem_latency = perf_gmem_lt_r;
    assign dxa_perf.noslot_stalls = perf_noslot_r;
    assign dxa_perf.active       = perf_active_r;
    assign dxa_perf.port_stalls  = perf_port_stalls_r;
    assign dxa_perf.drain_stalls = perf_drain_stalls_r;
    assign dxa_perf.outstanding  = perf_outstanding_r;
`else
    `UNUSED_VAR (stall_no_slot)
    `UNUSED_VAR (ctx_active)
`endif
`ifndef DBG_TRACE_DXA
    `UNUSED_VAR (wr_done_count)
`endif

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset) begin
            if (pipeline_start) begin
                `TRACE(1, ("%t: %s setup-done: core=%0d, wid=%0d, bar=%0d\n",
                    $time, INSTANCE_ID, ctx_meta[agu_ctx].core_id, active_wid, ctx_meta[agu_ctx].bar_addr))
                $write("DXA_TL,%0d,SETUP_DONE,core=%0d,wid=%0d,bar=%0d\n",
                    $time, ctx_meta[agu_ctx].core_id, active_wid, ctx_meta[agu_ctx].bar_addr);
            end
            if (transfer_active) begin
                if (gmem_req_fire) begin
                    `TRACE(2, ("%t: %s gmem-req-fire\n", $time, INSTANCE_ID))
                end
                if (sw_valid && sw_ready) begin
                    `TRACE(2, ("%t: %s sw-deliver: ctx=%0d, smem=0x%0h, oob=%0d, last=%0d\n",
                        $time, INSTANCE_ID, sw_ctx, sw_smem_byte_addr, sw_oob, sw_last))
                end
                if (smem_req_fire) begin
                    `TRACE(2, ("%t: %s smem-wr-fire: count=%0d\n",
                        $time, INSTANCE_ID, wr_done_count))
                end
            end
            if (transfer_active && transfer_done) begin
                `TRACE(1, ("%t: %s done: core=%0d, bar=%0d, wr_count=%0d\n",
                    $time, INSTANCE_ID, ctx_meta[done_ctx].core_id,
                    ctx_meta[done_ctx].bar_addr, wr_done_count))
                $write("DXA_TL,%0d,XFER_DONE,core=%0d,bar=%0d,wr_count=%0d\n",
                    $time, ctx_meta[done_ctx].core_id, ctx_meta[done_ctx].bar_addr,
                    wr_done_count);
            end
        end
    end
`endif

endmodule
