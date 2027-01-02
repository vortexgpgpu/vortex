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

// DXA GMEM Request Issuer & Response Placement.
//
// Tagless reads: a read's tag carries where its line lands (dxa_line_tag_t:
// the line's LMEM place, and the offset and length of its bytes in the line)
// and its transfer context, so nothing is kept per read and the DXA sets no
// bound on the reads in flight; the memory system's backpressure does.
//
// Out-of-bounds lines read nothing: their tags wait in a two-line queue for a
// cycle with no response.
//
// With several transfer contexts each context counts its lines between issue
// and drain: ctx_last tells that the only line left is the one that completes
// the transfer. With one, the tag's top bit marks the transfer's last line.

`include "VX_define.vh"

module VX_dxa_gmem_req import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(`VX_CFG_L2_WORD_SIZE),
    parameter GMEM_TAG_WIDTH  = SOCKET_MEM_TAG_WIDTH,
    parameter CL_OFF_BITS     = `CLOG2(`VX_CFG_L2_WORD_SIZE),
    parameter SMEM_ADDR_W     = DXA_SMEM_ADDR_W,
    parameter CTXS            = 1,
    localparam CTX_W          = `LOG2UP(CTXS),
    localparam SEQ_W          = DXA_LINE_CNT_W,
    localparam GMEM_BYTES     = 2**CL_OFF_BITS,
    localparam GMEM_DATAW     = GMEM_BYTES * 8
) (
    input  wire                        clk,
    input  wire                        reset,
    input  wire                        transfer_active,
    input  wire                        transfer_start,

    // UUID for GMEM request tagging.
    input  wire [UUID_WIDTH-1:0]       active_uuid,

    // From addr_gen (valid/ready).
    input  wire                        ag_valid,
    output wire                        ag_ready,
    input  wire [GMEM_ADDR_WIDTH-1:0]  ag_cl_addr,
    input  dxa_line_tag_t              ag_tag,
    input  wire                        ag_oob,
    input  wire                        ag_last,
    input  wire [CTX_W-1:0]            ag_ctx,      // transfer context of the line

    // GMEM bus interface (reads only).
    VX_mem_bus_if.master               gmem_bus_if,

    // Line channel to smem_wr.
    output wire                        sw_valid,
    input  wire                        sw_ready,
    output wire [GMEM_DATAW-1:0]       sw_data,
    output wire [SMEM_ADDR_W-1:0]      sw_smem_byte_addr,
    output wire [CL_OFF_BITS-1:0]      sw_byte_offset,
    output wire [CL_OFF_BITS:0]        sw_valid_length,
    output wire                        sw_oob,
    output wire                        sw_last,
    output wire [SEQ_W-1:0]            sw_outstanding,  // lines between issue and drain
    output wire [CTX_W-1:0]            sw_ctx,
    output wire [CTXS-1:0]             ctx_last,    // every line issued, one left in flight

    // A line drained (from smem_wr), and its context.
    input  wire                        release_en,
    input  wire [CTX_W-1:0]            release_ctx,

    // Progress events.
    output wire                        gmem_req_fire,
    output wire                        stall_no_slot

`ifdef PERF_ENABLE
    ,
    output wire [31:0]                 perf_gmem_reqs,
    output wire [31:0]                 perf_gmem_span_cycles
`endif
);
    localparam GMEM_TAG_VALUEW = GMEM_TAG_WIDTH - UUID_WIDTH;
    localparam LINE_TAG_W      = $bits(dxa_line_tag_t);
    localparam TAG_W           = CTX_W + LINE_TAG_W;   // context (or last) over the line's tag
    localparam REQ_W           = GMEM_ADDR_WIDTH + UUID_WIDTH + TAG_W;

    `STATIC_ASSERT(GMEM_TAG_VALUEW >= TAG_W, ("gmem tag too narrow for the line tag"))
    `STATIC_ASSERT(CL_OFF_BITS == DXA_LINE_OFF_W, ("the GMEM line must be the L2 word"))

    // ════════════════════════════════════════════════════════════════════
    // Issue: a read leaves through a registered request buffer; an
    // out-of-bounds line through its queue.
    // ════════════════════════════════════════════════════════════════════
    // With one context the tag's top bit marks the transfer's last line.
    wire [CTX_W-1:0] ag_tag_hi = (CTXS > 1) ? ag_ctx : CTX_W'(ag_last);
    wire [TAG_W-1:0] ag_tag_value = {ag_tag_hi, ag_tag};

    wire req_ready;
    wire oobq_ready;
    wire normal_fire = ag_valid && ~ag_oob && req_ready;
    wire oob_fire    = ag_valid &&  ag_oob && oobq_ready;
    wire accept      = normal_fire || oob_fire;

    assign ag_ready      = accept;
    assign gmem_req_fire = normal_fire;
    assign stall_no_slot = ag_valid && ag_oob && ~oobq_ready;   // out-of-bounds queue full

    // Only the address and the tag vary: a read's data, byte enables and
    // attributes are constants, set past the buffer.
    wire [GMEM_ADDR_WIDTH-1:0] req_addr;
    wire [UUID_WIDTH-1:0]      req_uuid;
    wire [TAG_W-1:0]           req_tag;
    VX_elastic_buffer #(
        .DATAW   (REQ_W),
        .SIZE    (`TO_OUT_BUF_SIZE(3)),
        .OUT_REG (`TO_OUT_BUF_REG(3))
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (ag_valid && ~ag_oob),
        .ready_in  (req_ready),
        .data_in   ({ag_cl_addr, active_uuid, ag_tag_value}),
        .data_out  ({req_addr, req_uuid, req_tag}),
        .valid_out (gmem_bus_if.req_valid),
        .ready_out (gmem_bus_if.req_ready)
    );
    assign gmem_bus_if.req_data.rw        = 1'b0;
    assign gmem_bus_if.req_data.addr      = req_addr;
    assign gmem_bus_if.req_data.data      = '0;
    assign gmem_bus_if.req_data.byteen    = {GMEM_BYTES{1'b1}};
    assign gmem_bus_if.req_data.attr      = '0;
    assign gmem_bus_if.req_data.tag.uuid  = req_uuid;
    assign gmem_bus_if.req_data.tag.value = GMEM_TAG_VALUEW'(req_tag);

    wire             oobq_valid;
    wire             oobq_pop;
    wire [TAG_W-1:0] oobq_tag;
    VX_elastic_buffer #(
        .DATAW (TAG_W),
        .SIZE  (2)
    ) oob_queue (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (ag_valid && ag_oob),
        .ready_in  (oobq_ready),
        .data_in   (ag_tag_value),
        .data_out  (oobq_tag),
        .ready_out (oobq_pop),
        .valid_out (oobq_valid)
    );

    // ════════════════════════════════════════════════════════════════════
    // Response: a read's, else an out-of-bounds line's (a read never waits).
    // ════════════════════════════════════════════════════════════════════
    wire bus_rsp = gmem_bus_if.rsp_valid;
    wire oob_rsp = ~bus_rsp && oobq_valid;
    assign gmem_bus_if.rsp_ready = sw_ready;
    assign oobq_pop = oob_rsp && sw_ready;

    wire [TAG_W-1:0] rsp_tag = bus_rsp ? TAG_W'(gmem_bus_if.rsp_data.tag.value) : oobq_tag;
    if (GMEM_TAG_VALUEW > TAG_W) begin : g_tag_hi_unused
        `UNUSED_VAR (gmem_bus_if.rsp_data.tag.value[GMEM_TAG_VALUEW-1:TAG_W])
    end
    `UNUSED_VAR (gmem_bus_if.rsp_data.tag.uuid)

    dxa_line_tag_t   p_tag;
    wire [CTX_W-1:0] p_hi;
    assign {p_hi, p_tag} = rsp_tag;
    wire [CTX_W-1:0] p_ctx = (CTXS > 1) ? p_hi : '0;

    assign sw_valid          = bus_rsp || oob_rsp;
    assign sw_data           = gmem_bus_if.rsp_data.data;  // don't-care when sw_oob
    assign sw_smem_byte_addr = p_tag.place;
    assign sw_byte_offset    = p_tag.off;
    assign sw_valid_length   = {(p_tag.len == '0), p_tag.len};
    assign sw_oob            = ~bus_rsp;
    assign sw_ctx            = p_ctx;

    // ════════════════════════════════════════════════════════════════════
    // Lines between issue and drain.
    // ════════════════════════════════════════════════════════════════════
    if (CTXS == 1) begin : g_ctx1
        reg [SEQ_W-1:0] outstanding_r;
        always @(posedge clk) begin
            if (reset) begin
                outstanding_r <= '0;
            end else begin
                case ({accept, release_en})
                    2'b10: outstanding_r <= outstanding_r + SEQ_W'(1);
                    2'b01: outstanding_r <= outstanding_r - SEQ_W'(1);
                    default: ;
                endcase
            end
        end
        assign sw_last        = p_hi[0];
        assign sw_outstanding = outstanding_r;
        assign ctx_last       = '0;
        `UNUSED_VAR (release_ctx)
        `UNUSED_VAR (transfer_start)
    end else begin : g_ctxn
        assign sw_last        = 1'b0;
        assign sw_outstanding = '0;

        reg [CTXS-1:0][SEQ_W-1:0] ctx_count_r;
        reg [CTXS-1:0]            ctx_issued_r;
        reg [CTXS-1:0]            ctx_last_r;   // issued and a count of one
        for (genvar c = 0; c < CTXS; ++c) begin : g_count
            wire is_agu_ctx = (ag_ctx == CTX_W'(c));
            wire inc = accept && is_agu_ctx;
            wire dec = release_en && (release_ctx == CTX_W'(c));
            // The count after this cycle is one.
            wire count_one_n = (inc && ~dec) ? (ctx_count_r[c] == SEQ_W'(0))
                             : (dec && ~inc) ? (ctx_count_r[c] == SEQ_W'(2))
                             :                 (ctx_count_r[c] == SEQ_W'(1));
            wire issued_n = (transfer_start && is_agu_ctx) ? 1'b0
                          : (ctx_issued_r[c] || (inc && ag_last));
            always @(posedge clk) begin
                if (reset) begin
                    ctx_count_r[c]  <= '0;
                    ctx_issued_r[c] <= 1'b0;
                    ctx_last_r[c]   <= 1'b0;
                end else begin
                    if (inc && ~dec) begin
                        ctx_count_r[c] <= ctx_count_r[c] + SEQ_W'(1);
                    end else if (dec && ~inc) begin
                        ctx_count_r[c] <= ctx_count_r[c] - SEQ_W'(1);
                    end
                    ctx_issued_r[c] <= issued_n;
                    ctx_last_r[c]   <= issued_n && count_one_n;
                end
            end
        end
        assign ctx_last = ctx_last_r;
        `RUNTIME_ASSERT(~(release_en && (ctx_count_r[release_ctx] == '0)),
            ("%t: release with no line of the context in flight; ctx=%0d", $time, release_ctx))
    end

`ifdef PERF_ENABLE
    reg [31:0] rdp_total_gmem_req_r;
    reg [31:0] rdp_cycle_ctr_r;
    reg [31:0] rdp_first_req_cycle_r;
    reg [31:0] rdp_last_rsp_cycle_r;
    reg        rdp_has_req_r;

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            rdp_total_gmem_req_r  <= '0;
            rdp_cycle_ctr_r       <= '0;
            rdp_first_req_cycle_r <= '0;
            rdp_last_rsp_cycle_r  <= '0;
            rdp_has_req_r         <= 1'b0;
        end else begin
            rdp_cycle_ctr_r <= rdp_cycle_ctr_r + 32'd1;
            if (normal_fire) begin
                rdp_total_gmem_req_r <= rdp_total_gmem_req_r + 32'd1;
                if (!rdp_has_req_r) begin
                    rdp_first_req_cycle_r <= rdp_cycle_ctr_r;
                    rdp_has_req_r <= 1'b1;
                end
            end
            if (release_en) begin
                rdp_last_rsp_cycle_r <= rdp_cycle_ctr_r;
            end
        end
    end

    assign perf_gmem_reqs        = rdp_total_gmem_req_r;
    assign perf_gmem_span_cycles = (rdp_has_req_r && rdp_last_rsp_cycle_r >= rdp_first_req_cycle_r)
                                 ? (rdp_last_rsp_cycle_r - rdp_first_req_cycle_r + 32'd1) : 32'd0;
`endif

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset && transfer_active) begin
            if (normal_fire) begin
                $write("DXA_PIPE,%0d,GMEM_REQ,addr=0x%0h,ctx=%0d,place=0x%0h\n",
                    $time, ag_cl_addr, ag_ctx, ag_tag.place);
            end
            if (oob_fire) begin
                $write("DXA_PIPE,%0d,GMEM_OOB,ctx=%0d,place=0x%0h,last=%0d\n",
                    $time, ag_ctx, ag_tag.place, ag_last);
            end
        end
    end
`endif

    `UNUSED_VAR (transfer_active)

endmodule
