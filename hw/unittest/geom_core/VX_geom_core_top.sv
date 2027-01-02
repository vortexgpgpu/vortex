// Copyright © 2019-2026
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

`include "VX_raster_define.vh"

// The cluster's geometry front end for synthesis: VX_geom_core with every port
// on a wire, feeding NUM_OUTPUTS raster engines (two by default, so the record
// fork is built).
module VX_geom_core_top import VX_gpu_pkg::*; #(
    parameter NUM_OUTPUTS = 2,
    parameter LINE_SIZE   = `VX_CFG_L2_WORD_SIZE,
    parameter TAG_WIDTH   = UUID_WIDTH + 8,
    parameter ADDR_WIDTH  = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(LINE_SIZE)
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         dcr_write_valid,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] dcr_write_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] dcr_write_data,

    input  wire                         launch_valid,
    input  wire [KMU_CTX_ID_BITS-1:0]   launch_ctx_id,
    output wire                         launch_ready,

    output wire                         mem_req_valid,
    output wire                         mem_req_rw,
    output wire [ADDR_WIDTH-1:0]        mem_req_addr,
    output wire [LINE_SIZE*8-1:0]       mem_req_data,
    output wire [LINE_SIZE-1:0]         mem_req_byteen,
    output wire [MEM_ATTR_WIDTH-1:0]    mem_req_attr,
    output wire [TAG_WIDTH-1:0]         mem_req_tag,
    input  wire                         mem_req_ready,

    input  wire                         mem_rsp_valid,
    input  wire [LINE_SIZE*8-1:0]       mem_rsp_data,
    input  wire [TAG_WIDTH-1:0]         mem_rsp_tag,
    output wire                         mem_rsp_ready,

    output wire [NUM_OUTPUTS-1:0]       rec_valid,
    output wire [NUM_OUTPUTS-1:0][`VX_RASTER_PID_BITS-1:0] rec_pid,
    output wire [NUM_OUTPUTS-1:0][13:0][31:0] rec_head,
    output wire [NUM_OUTPUTS-1:0][3:0][15:0]  rec_bbox,
    input  wire [NUM_OUTPUTS-1:0]       rec_ready,
    output wire [NUM_OUTPUTS-1:0][15:0] rec_bin_cols,
    output wire [NUM_OUTPUTS-1:0]       rec_busy,

    output wire                         busy
);
    VX_dcr_bus_if dcr_bus_if();
    assign dcr_bus_if.req_valid     = dcr_write_valid;
    assign dcr_bus_if.req_data.rw   = 1'b1;
    assign dcr_bus_if.req_data.addr = dcr_write_addr;
    assign dcr_bus_if.req_data.data = dcr_write_data;
    `UNUSED_VAR (dcr_bus_if.rsp_valid)
    `UNUSED_VAR (dcr_bus_if.rsp_data)

    VX_raster_launch_if launch_if();
    assign launch_if.valid  = launch_valid;
    assign launch_if.ctx_id = launch_ctx_id;
    assign launch_ready     = launch_if.ready;

    VX_mem_bus_if #(
        .DATA_SIZE (LINE_SIZE),
        .TAG_WIDTH (TAG_WIDTH)
    ) mem_bus_if();
    assign mem_req_valid  = mem_bus_if.req_valid;
    assign mem_req_rw     = mem_bus_if.req_data.rw;
    assign mem_req_addr   = mem_bus_if.req_data.addr;
    assign mem_req_data   = mem_bus_if.req_data.data;
    assign mem_req_byteen = mem_bus_if.req_data.byteen;
    assign mem_req_attr   = mem_bus_if.req_data.attr;
    assign mem_req_tag    = mem_bus_if.req_data.tag;
    assign mem_bus_if.req_ready = mem_req_ready;
    assign mem_bus_if.rsp_valid     = mem_rsp_valid;
    assign mem_bus_if.rsp_data.data = mem_rsp_data;
    assign mem_bus_if.rsp_data.tag  = mem_rsp_tag;
    assign mem_rsp_ready = mem_bus_if.rsp_ready;

    VX_geom_rec_if rec_if [NUM_OUTPUTS] ();
    for (genvar i = 0; i < NUM_OUTPUTS; ++i) begin : g_rec
        assign rec_valid[i]    = rec_if[i].valid;
        assign rec_pid[i]      = rec_if[i].data.pid;
        assign rec_head[i]     = rec_if[i].data.head;
        assign rec_bbox[i]     = rec_if[i].data.bbox;
        assign rec_if[i].ready = rec_ready[i];
        assign rec_bin_cols[i] = rec_if[i].bin_cols;
        assign rec_busy[i]     = rec_if[i].busy;
    end

    VX_geom_core #(
        .INSTANCE_ID ("geom"),
        .NUM_OUTPUTS (NUM_OUTPUTS),
        .LINE_SIZE   (LINE_SIZE)
    ) geom_core (
        .clk        (clk),
        .reset      (reset),
        .dcr_bus_if (dcr_bus_if),
        .launch_if  (launch_if),
        .mem_bus_if (mem_bus_if),
        .rec_if     (rec_if),
        .busy       (busy)
    );

endmodule
