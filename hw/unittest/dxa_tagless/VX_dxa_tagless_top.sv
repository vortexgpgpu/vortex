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

// DXA copy test top: VX_dxa_core with the copy request as scalar fields, the
// global-memory and LMEM buses as flat ports, and the widths the testbench
// needs as constant outputs.

`include "VX_define.vh"

module VX_dxa_tagless_top import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter GMEM_OUT_PORTS  = `VX_CFG_NUM_DXA_CORES * DXA_LANES,
    parameter GMEM_LINE_SIZE  = `VX_CFG_L1_LINE_SIZE,
    parameter GMEM_TAG_WIDTH  = SOCKET_MEM_TAG_WIDTH,
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(GMEM_LINE_SIZE)
) (
    input  wire clk,
    input  wire reset,

    // widths and field positions
    output wire [7:0]                    p_gmem_tag_w,
    output wire [7:0]                    p_uuid_w,
    output wire [7:0]                    p_gmem_addr_w,
    output wire [7:0]                    p_lmem_addr_w,
    output wire [7:0]                    p_bar_addr_w,
    output wire [7:0]                    p_lmem_hi_w,
    output wire [7:0]                    p_bar_id_shift,
    output wire [7:0]                    p_ports,

    output wire                          busy,

    input  wire                          dcr_req_valid,
    input  wire [VX_DCR_ADDR_WIDTH-1:0]  dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0]  dcr_req_data,

    // copy request
    input  wire                          dxa_req_valid,
    output wire                          dxa_req_ready,
    input  wire [31:0]                   dxa_smem_addr,
    input  wire [31:0]                   dxa_meta,
    input  wire [31:0]                   dxa_coord0,
    input  wire [31:0]                   dxa_coord1,
    input  wire [31:0]                   dxa_coord2,

    // LMEM row writes (one port)
    output wire                          lmem_req_valid,
    output wire [DXA_LMEM_ADDR_W-1:0]    lmem_req_addr,
    output wire [DXA_LMEM_WORD_SIZE*8-1:0] lmem_req_data,
    output wire [DXA_LMEM_WORD_SIZE-1:0] lmem_req_byteen,
    output wire [DXA_LMEM_ATTR_W-1:0]    lmem_req_attr,
    input  wire                          lmem_req_ready,

    // global-memory line reads
    output wire [GMEM_OUT_PORTS-1:0]                       gmem_req_valid,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_ADDR_WIDTH-1:0]  gmem_req_addr,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_TAG_WIDTH-1:0]   gmem_req_tag,
    input  wire [GMEM_OUT_PORTS-1:0]                       gmem_req_ready,
    input  wire [GMEM_OUT_PORTS-1:0]                       gmem_rsp_valid,
    input  wire [GMEM_OUT_PORTS-1:0][GMEM_LINE_SIZE*8-1:0] gmem_rsp_data,
    input  wire [GMEM_OUT_PORTS-1:0][GMEM_TAG_WIDTH-1:0]   gmem_rsp_tag,
    output wire [GMEM_OUT_PORTS-1:0]                       gmem_rsp_ready
);
    `STATIC_ASSERT(`VX_CFG_SOCKET_SIZE == 1, ("the copy test drives one core"))

    assign p_gmem_tag_w   = 8'(GMEM_TAG_WIDTH);
    assign p_gmem_addr_w  = 8'(GMEM_ADDR_WIDTH);
    assign p_uuid_w       = 8'(UUID_WIDTH);
    assign p_lmem_addr_w  = 8'(DXA_LMEM_ADDR_W);
    assign p_bar_addr_w   = 8'(BAR_ADDR_W);
    assign p_lmem_hi_w    = 8'(DXA_LMEM_HI_W);
    assign p_bar_id_shift = 8'(BAR_ID_SHIFT);
    assign p_ports        = 8'(GMEM_OUT_PORTS);

    VX_dcr_bus_if dcr_bus_if();
    assign dcr_bus_if.req_valid     = dcr_req_valid;
    assign dcr_bus_if.req_data.rw   = 1'b1;
    assign dcr_bus_if.req_data.addr = dcr_req_addr;
    assign dcr_bus_if.req_data.data = dcr_req_data;
    `UNUSED_VAR (dcr_bus_if.rsp_valid)
    `UNUSED_VAR (dcr_bus_if.rsp_data)

    dxa_req_data_t req;
    always @(*) begin
        req = '0;
        req.smem_addr = DXA_SMEM_ADDR_W'(dxa_smem_addr);
        req.meta      = dxa_meta;
        req.coords[0] = dxa_coord0;
        req.coords[1] = dxa_coord1;
        req.coords[2] = dxa_coord2;
        req.mc_rank   = dxa_meta[DXA_MC_RANK_LSB +: DXA_MC_RANK_W];
    end
    `UNUSED_VAR (dxa_smem_addr)

    VX_dxa_req_bus_if req_bus_if[1]();
    assign req_bus_if[0].req_valid = dxa_req_valid;
    assign req_bus_if[0].req_data  = req;
    assign dxa_req_ready           = req_bus_if[0].req_ready;

    VX_mem_bus_if #(
        .DATA_SIZE  (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH  (DXA_LMEM_TAG_W),
        .ATTR_WIDTH (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH (DXA_LMEM_ADDR_W)
    ) lmem_bus_if[1]();
    assign lmem_req_valid   = lmem_bus_if[0].req_valid;
    assign lmem_req_addr    = lmem_bus_if[0].req_data.addr;
    assign lmem_req_data    = lmem_bus_if[0].req_data.data;
    assign lmem_req_byteen  = lmem_bus_if[0].req_data.byteen;
    assign lmem_req_attr    = lmem_bus_if[0].req_data.attr;
    assign lmem_bus_if[0].req_ready = lmem_req_ready;
    assign lmem_bus_if[0].rsp_valid = 1'b0;
    assign lmem_bus_if[0].rsp_data  = '0;
    `UNUSED_VAR (lmem_bus_if[0].req_data.rw)
    `UNUSED_VAR (lmem_bus_if[0].req_data.tag)
    `UNUSED_VAR (lmem_bus_if[0].rsp_ready)

    VX_mem_bus_if #(
        .DATA_SIZE (GMEM_LINE_SIZE),
        .TAG_WIDTH (GMEM_TAG_WIDTH)
    ) gmem_bus_if[GMEM_OUT_PORTS]();
    for (genvar i = 0; i < GMEM_OUT_PORTS; ++i) begin : g_gmem
        assign gmem_req_valid[i]            = gmem_bus_if[i].req_valid;
        assign gmem_req_addr[i]             = gmem_bus_if[i].req_data.addr;
        assign gmem_req_tag[i]              = gmem_bus_if[i].req_data.tag;
        assign gmem_bus_if[i].req_ready     = gmem_req_ready[i];
        assign gmem_bus_if[i].rsp_valid     = gmem_rsp_valid[i];
        assign gmem_bus_if[i].rsp_data.data = gmem_rsp_data[i];
        assign gmem_bus_if[i].rsp_data.tag  = gmem_rsp_tag[i];
        assign gmem_rsp_ready[i]            = gmem_bus_if[i].rsp_ready;
        `UNUSED_VAR (gmem_bus_if[i].req_data.rw)
        `UNUSED_VAR (gmem_bus_if[i].req_data.data)
        `UNUSED_VAR (gmem_bus_if[i].req_data.byteen)
        `UNUSED_VAR (gmem_bus_if[i].req_data.attr)
    end

    VX_dxa_core #(
        .INSTANCE_ID    ("dxa"),
        .NUM_REQS       (1),
        .GMEM_OUT_PORTS (GMEM_OUT_PORTS)
    ) dxa_core (
        .clk         (clk),
        .reset       (reset),
    `ifdef PERF_ENABLE
        `UNUSED_PIN (dxa_perf),
    `endif
        .dcr_bus_if  (dcr_bus_if),
        .req_bus_if  (req_bus_if),
        .smem_bus_if (lmem_bus_if),
        .gmem_bus_if (gmem_bus_if),
        .busy        (busy)
    );

endmodule
