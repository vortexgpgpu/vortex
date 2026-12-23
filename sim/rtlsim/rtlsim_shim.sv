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

module rtlsim_shim import VX_gpu_pkg::*; #(
    parameter MEM_DATA_WIDTH = (`VX_CFG_PLATFORM_MEMORY_DATA_SIZE * 8),
    parameter VX_CFG_MEM_ADDR_WIDTH = `VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH - $clog2(`VX_CFG_PLATFORM_MEMORY_NUM_BANKS),
    parameter MEM_NUM_BANKS  = `VX_CFG_PLATFORM_MEMORY_NUM_BANKS,
    parameter MEM_TAG_WIDTH  = 64
) (
    `SCOPE_IO_DECL

    // Clock
    input  wire                             clk,
    input  wire                             reset,

    // Memory request
    output wire                             mem_req_valid [MEM_NUM_BANKS],
    output wire                             mem_req_rw [MEM_NUM_BANKS],
    output wire [(MEM_DATA_WIDTH/8)-1:0]    mem_req_byteen [MEM_NUM_BANKS],
    output wire [VX_CFG_MEM_ADDR_WIDTH-1:0]        mem_req_addr [MEM_NUM_BANKS],
    output wire [MEM_DATA_WIDTH-1:0]        mem_req_data [MEM_NUM_BANKS],
    output wire [MEM_TAG_WIDTH-1:0]         mem_req_tag [MEM_NUM_BANKS],
    input  wire                             mem_req_ready [MEM_NUM_BANKS],

    // Memory response
    input wire                              mem_rsp_valid [MEM_NUM_BANKS],
    input wire [MEM_DATA_WIDTH-1:0]         mem_rsp_data [MEM_NUM_BANKS],
    input wire [MEM_TAG_WIDTH-1:0]          mem_rsp_tag [MEM_NUM_BANKS],
    output wire                             mem_rsp_ready [MEM_NUM_BANKS],
    output wire                             mem_split_rsp_fire [VX_MEM_PORTS],

    // DCR write/read request
    input  wire                             dcr_req_valid,
    input  wire                             dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0]     dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0]     dcr_req_data,

    // DCR read response
    output wire                             dcr_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0]     dcr_rsp_data,

    // Command-processor DMA into the last-level cache
    input  wire                             cp_mem_req_valid,
    input  wire                             cp_mem_req_rw,
    input  wire                             cp_mem_req_noalloc,
    input  wire [CP_MEM_ADDR_WIDTH-1:0]     cp_mem_req_addr,
    input  wire [CP_MEM_DATA_SIZE*8-1:0]    cp_mem_req_data,
    input  wire [CP_MEM_DATA_SIZE-1:0]      cp_mem_req_byteen,
    input  wire [CP_MEM_TAG_WIDTH-1:0]      cp_mem_req_tag,
    output wire                             cp_mem_req_ready,

    output wire                             cp_mem_rsp_valid,
    output wire [CP_MEM_DATA_SIZE*8-1:0]    cp_mem_rsp_data,
    output wire [CP_MEM_TAG_WIDTH-1:0]      cp_mem_rsp_tag,
    input  wire                             cp_mem_rsp_ready,

    // ctrl/status
    input  wire                             start,
    output wire                             busy
);
    localparam DST_LDATAW = `CLOG2(MEM_DATA_WIDTH);
    localparam SRC_LDATAW = `CLOG2(VX_MEM_DATA_WIDTH);
    localparam SUB_LDATAW = DST_LDATAW - SRC_LDATAW;
    localparam VX_MEM_TAG_A_WIDTH  = VX_MEM_TAG_WIDTH + `MAX(SUB_LDATAW, 0);
    localparam VX_MEM_ADDR_A_WIDTH = VX_MEM_ADDR_WIDTH - SUB_LDATAW;

    wire                            vx_mem_req_valid [VX_MEM_PORTS];
    wire                            vx_mem_req_rw [VX_MEM_PORTS];
    wire [VX_MEM_BYTEEN_WIDTH-1:0]  vx_mem_req_byteen [VX_MEM_PORTS];
    wire [VX_MEM_ADDR_WIDTH-1:0]    vx_mem_req_addr [VX_MEM_PORTS];
    wire [VX_MEM_DATA_WIDTH-1:0]    vx_mem_req_data [VX_MEM_PORTS];
    wire [VX_MEM_TAG_WIDTH-1:0]     vx_mem_req_tag [VX_MEM_PORTS];
    wire                            vx_mem_req_ready [VX_MEM_PORTS];

    wire                            vx_mem_rsp_valid [VX_MEM_PORTS];
    wire [VX_MEM_DATA_WIDTH-1:0]    vx_mem_rsp_data [VX_MEM_PORTS];
    wire [VX_MEM_TAG_WIDTH-1:0]     vx_mem_rsp_tag [VX_MEM_PORTS];
    wire                            vx_mem_rsp_ready [VX_MEM_PORTS];

    wire vx_busy;

    `SCOPE_IO_SWITCH (1);

    Vortex vortex (
        `SCOPE_IO_BIND  (0)

        .clk            (clk),
        .reset          (reset),

        .mem_req_valid  (vx_mem_req_valid),
        .mem_req_rw     (vx_mem_req_rw),
        .mem_req_byteen (vx_mem_req_byteen),
        .mem_req_addr   (vx_mem_req_addr),
        .mem_req_data   (vx_mem_req_data),
        .mem_req_tag    (vx_mem_req_tag),
        .mem_req_ready  (vx_mem_req_ready),

        .mem_rsp_valid  (vx_mem_rsp_valid),
        .mem_rsp_data   (vx_mem_rsp_data),
        .mem_rsp_tag    (vx_mem_rsp_tag),
        .mem_rsp_ready  (vx_mem_rsp_ready),

        .dcr_req_valid  (dcr_req_valid),
        .dcr_req_rw     (dcr_req_rw),
        .dcr_req_addr   (dcr_req_addr),
        .dcr_req_data   (dcr_req_data),

        .dcr_rsp_valid  (dcr_rsp_valid),
        .dcr_rsp_data   (dcr_rsp_data),

        .cp_mem_req_valid   (cp_mem_req_valid),
        .cp_mem_req_rw      (cp_mem_req_rw),
        .cp_mem_req_noalloc (cp_mem_req_noalloc),
        .cp_mem_req_addr    (cp_mem_req_addr),
        .cp_mem_req_data    (cp_mem_req_data),
        .cp_mem_req_byteen  (cp_mem_req_byteen),
        .cp_mem_req_tag     (cp_mem_req_tag),
        .cp_mem_req_ready   (cp_mem_req_ready),
        .cp_mem_rsp_valid   (cp_mem_rsp_valid),
        .cp_mem_rsp_data    (cp_mem_rsp_data),
        .cp_mem_rsp_tag     (cp_mem_rsp_tag),
        .cp_mem_rsp_ready   (cp_mem_rsp_ready),

        .start          (start),
        .busy           (vx_busy)
    );

    wire                            mem_req_valid_a [VX_MEM_PORTS];
    wire                            mem_req_rw_a [VX_MEM_PORTS];
    wire [(MEM_DATA_WIDTH/8)-1:0]   mem_req_byteen_a [VX_MEM_PORTS];
    wire [VX_MEM_ADDR_A_WIDTH-1:0]  mem_req_addr_a [VX_MEM_PORTS];
    wire [MEM_DATA_WIDTH-1:0]       mem_req_data_a [VX_MEM_PORTS];
    wire [VX_MEM_TAG_A_WIDTH-1:0]   mem_req_tag_a [VX_MEM_PORTS];
    wire                            mem_req_ready_a [VX_MEM_PORTS];

    wire                            mem_rsp_valid_a [VX_MEM_PORTS];
    wire [MEM_DATA_WIDTH-1:0]       mem_rsp_data_a [VX_MEM_PORTS];
    wire [VX_MEM_TAG_A_WIDTH-1:0]   mem_rsp_tag_a [VX_MEM_PORTS];
    wire                            mem_rsp_ready_a [VX_MEM_PORTS];

    // Adjust memory data width to match AXI interface
    for (genvar i = 0; i < VX_MEM_PORTS; i++) begin : g_mem_adapter
        wire adapter_req_valid, adapter_req_ready;
        if (SRC_LDATAW > DST_LDATAW) begin : g_split
            // The converter has a single response assembly counter. The next
            // wide read can reuse it after its final beat is consumed.
            reg read_pending;
            wire can_issue = !read_pending || vx_mem_req_rw[i];
            assign adapter_req_valid = vx_mem_req_valid[i] && can_issue;
            assign vx_mem_req_ready[i] = adapter_req_ready && can_issue;
            assign mem_split_rsp_fire[i] = mem_rsp_valid_a[i] && mem_rsp_ready_a[i];
            always @(posedge clk) begin
                if (reset) begin
                    read_pending <= 1'b0;
                end else if (adapter_req_valid && adapter_req_ready && !vx_mem_req_rw[i]) begin
                    read_pending <= 1'b1;
                end else if (vx_mem_rsp_valid[i] && vx_mem_rsp_ready[i]) begin
                    read_pending <= 1'b0;
                end
            end
        end else begin : g_unsplit
            assign adapter_req_valid = vx_mem_req_valid[i];
            assign vx_mem_req_ready[i] = adapter_req_ready;
            assign mem_split_rsp_fire[i] = 1'b0;
        end
        VX_mem_data_adapter #(
            .SRC_DATA_WIDTH (VX_MEM_DATA_WIDTH),
            .DST_DATA_WIDTH (MEM_DATA_WIDTH),
            .SRC_ADDR_WIDTH (VX_MEM_ADDR_WIDTH),
            .DST_ADDR_WIDTH (VX_MEM_ADDR_A_WIDTH),
            .SRC_TAG_WIDTH  (VX_MEM_TAG_WIDTH),
            .DST_TAG_WIDTH  (VX_MEM_TAG_A_WIDTH),
            .REQ_OUT_BUF    (0),
            .RSP_OUT_BUF    (0)
        ) mem_data_adapter (
            .clk                (clk),
            .reset              (reset),

            .mem_req_valid_in   (adapter_req_valid),
            .mem_req_addr_in    (vx_mem_req_addr[i]),
            .mem_req_rw_in      (vx_mem_req_rw[i]),
            .mem_req_byteen_in  (vx_mem_req_byteen[i]),
            .mem_req_data_in    (vx_mem_req_data[i]),
            .mem_req_tag_in     (vx_mem_req_tag[i]),
            .mem_req_ready_in   (adapter_req_ready),

            .mem_rsp_valid_in   (vx_mem_rsp_valid[i]),
            .mem_rsp_data_in    (vx_mem_rsp_data[i]),
            .mem_rsp_tag_in     (vx_mem_rsp_tag[i]),
            .mem_rsp_ready_in   (vx_mem_rsp_ready[i]),

            .mem_req_valid_out  (mem_req_valid_a[i]),
            .mem_req_addr_out   (mem_req_addr_a[i]),
            .mem_req_rw_out     (mem_req_rw_a[i]),
            .mem_req_byteen_out (mem_req_byteen_a[i]),
            .mem_req_data_out   (mem_req_data_a[i]),
            .mem_req_tag_out    (mem_req_tag_a[i]),
            .mem_req_ready_out  (mem_req_ready_a[i]),

            .mem_rsp_valid_out  (mem_rsp_valid_a[i]),
            .mem_rsp_data_out   (mem_rsp_data_a[i]),
            .mem_rsp_tag_out    (mem_rsp_tag_a[i]),
            .mem_rsp_ready_out  (mem_rsp_ready_a[i])
        );
    end

    // A tag wider than MEM_TAG_WIDTH, such as a debug build's with its UUID,
    // turns on the bank adapter's read-tag buffer. A full buffer holds back
    // reads the release build sends, so --debug would change the timing it
    // traces. Its size is not derived from the configuration: a port's reads in
    // flight are bounded only by every cache and engine behind it. The check
    // below stops a run that reaches it instead. It follows the buffer, not the
    // build type: a build whose tag fits has neither.
    localparam TAG_BUFFER_SIZE = 1024;
    localparam TAG_BUFFER_ON = (VX_MEM_TAG_A_WIDTH + (L2_SLICE_BIND ? 0 : `CLOG2(VX_MEM_PORTS))) > MEM_TAG_WIDTH;
    if (TAG_BUFFER_ON) begin : g_tag_buffer_check
        localparam READS_W = `CLOG2(TAG_BUFFER_SIZE + 1);
        for (genvar i = 0; i < VX_MEM_PORTS; ++i) begin : g_i
            reg [READS_W-1:0] reads;
            wire rd_fire  = mem_req_valid_a[i] && mem_req_ready_a[i] && ~mem_req_rw_a[i];
            wire rsp_fire = mem_rsp_valid_a[i] && mem_rsp_ready_a[i];
            always @(posedge clk) begin
                if (reset) begin
                    reads <= '0;
                end else begin
                    reads <= reads + READS_W'(rd_fire) - READS_W'(rsp_fire);
                end
            end
            `RUNTIME_ASSERT(reads < READS_W'(TAG_BUFFER_SIZE), ("%t: memory port %0d has %0d reads in flight, as many as the read-tag buffer holds: --debug changes the timing", $time, i, reads))
        end
    end

    VX_mem_bank_adapter #(
        .DATA_WIDTH     (MEM_DATA_WIDTH),
        .ADDR_WIDTH_IN  (VX_MEM_ADDR_A_WIDTH),
        .ADDR_WIDTH_OUT (VX_CFG_MEM_ADDR_WIDTH),
        .TAG_WIDTH_IN   (VX_MEM_TAG_A_WIDTH),
        .TAG_WIDTH_OUT  (MEM_TAG_WIDTH),
        .NUM_PORTS_IN   (VX_MEM_PORTS),
        .NUM_BANKS_OUT  (MEM_NUM_BANKS),
        .INTERLEAVE     (`VX_CFG_PLATFORM_MEMORY_INTERLEAVE),
        .TAG_BUFFER_SIZE (TAG_BUFFER_SIZE),
        .SLICE_BIND     (L2_SLICE_BIND),
        .SLICE_GRANULE  (L2_SLICE_GRANULE),
        .REQ_OUT_BUF    ((VX_MEM_PORTS > 1) ? 2 : 0),
        .RSP_OUT_BUF    ((VX_MEM_PORTS > 1 || MEM_NUM_BANKS > 1) ? 2 : 0)
    ) mem_bank_adapter (
        .clk                (clk),
        .reset              (reset),

        .mem_req_valid_in   (mem_req_valid_a),
        .mem_req_rw_in      (mem_req_rw_a),
        .mem_req_byteen_in  (mem_req_byteen_a),
        .mem_req_addr_in    (mem_req_addr_a),
        .mem_req_data_in    (mem_req_data_a),
        .mem_req_tag_in     (mem_req_tag_a),
        .mem_req_ready_in   (mem_req_ready_a),

        .mem_rsp_valid_in   (mem_rsp_valid_a),
        .mem_rsp_data_in    (mem_rsp_data_a),
        .mem_rsp_tag_in     (mem_rsp_tag_a),
        .mem_rsp_ready_in   (mem_rsp_ready_a),

        .mem_req_valid_out  (mem_req_valid),
        .mem_req_rw_out     (mem_req_rw),
        .mem_req_byteen_out (mem_req_byteen),
        .mem_req_addr_out   (mem_req_addr),
        .mem_req_data_out   (mem_req_data),
        .mem_req_tag_out    (mem_req_tag),
        .mem_req_ready_out  (mem_req_ready),

        .mem_rsp_valid_out  (mem_rsp_valid),
        .mem_rsp_data_out   (mem_rsp_data),
        .mem_rsp_tag_out    (mem_rsp_tag),
        .mem_rsp_ready_out  (mem_rsp_ready)
    );

    // Memory applies a write once it takes it, so the device stays busy until
    // every write Vortex issued has crossed the bank adapter.
    wire [VX_MEM_PORTS-1:0]  vx_wr_fire;
    wire [MEM_NUM_BANKS-1:0] mem_wr_fire;
    wire                     wr_empty;
    for (genvar i = 0; i < VX_MEM_PORTS; ++i) begin : g_vx_wr_fire
        assign vx_wr_fire[i] = mem_req_valid_a[i] && mem_req_ready_a[i] && mem_req_rw_a[i];
    end
    for (genvar i = 0; i < MEM_NUM_BANKS; ++i) begin : g_mem_wr_fire
        assign mem_wr_fire[i] = mem_req_valid[i] && mem_req_ready[i] && mem_req_rw[i];
    end
    VX_mem_req_pending #(
        .NUM_INPUTS  (VX_MEM_PORTS),
        .NUM_OUTPUTS (MEM_NUM_BANKS)
    ) wr_pending (
        .clk      (clk),
        .reset    (reset),
        .in_fire  (vx_wr_fire),
        .out_fire (mem_wr_fire),
        .empty    (wr_empty)
    );

    assign busy = vx_busy || ~wr_empty;

endmodule
