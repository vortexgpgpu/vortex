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

`include "VX_tex_define.vh"

// VX_tex_dcr -- the TEX DCRs' shadow: one copy of the state per stage, written
// a field at a time by the DCR bus. Requests never read it: a stage is a pinned
// row of VX_tex_desc's state store, and the D stage copies the shadow into that
// row (the refresh) before the first request after a write samples the stage.
// `wr_valid` names the stage a state write changed; `rd_stage` and `rd_k` are
// the refresh's reads: the stage's row and, on FPGA, its level offsets four at
// a time (levels 4k .. 4k+3), from four small banks (level l in bank l mod 4).
module VX_tex_dcr import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_STAGES = 1
) (
    input wire clk,
    input wire reset,

    VX_dcr_bus_if.slave                 dcr_bus_if,

    // a state write to stage `wr_stage` (a TEX_STAGE write is not one)
    output wire                         wr_valid,
    output wire [TEX_STAGE_BITS-1:0]    wr_stage,

    // the refresh's reads
    input wire [TEX_STAGE_BITS-1:0]     rd_stage,
`ifndef ASIC
    input wire [1:0]                    rd_k,
    output wire [3:0][`TEX_MIPOFF_BITS-1:0] rd_mipoff,
`endif
    output tex_state_t                  rd_state
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT (NUM_STAGES <= (1 << TEX_STAGE_BITS), ("invalid parameter"))
    `STATIC_ASSERT ((1 << TEX_LOD_BITS) == (`VX_TEX_LOD_MAX + 1), ("invalid parameter"))
`ifndef VX_CFG_EXT_TEX_FMT_ENABLE
    `UNUSED_VAR (reset)
`endif

    // Decode write strobe + extract addr/data from the new req-style DCR bus
    wire write_valid                    = dcr_bus_if.req_valid && dcr_bus_if.req_data.rw;
    wire [VX_DCR_ADDR_WIDTH-1:0] write_addr = dcr_bus_if.req_data.addr;
    wire [VX_DCR_DATA_WIDTH-1:0] write_data = dcr_bus_if.req_data.data;
    `UNUSED_VAR (write_data[31])

    // Tie off response side (DCRs are write-only here)
    assign dcr_bus_if.rsp_valid = 1'b0;
    assign dcr_bus_if.rsp_data  = '0;

    wire in_range = (write_addr >= VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_STATE_BEGIN))
                 && (write_addr <  VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_STATE_END));
    wire stage_write = write_valid && (write_addr == VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_STAGE));
    wire state_write = write_valid && in_range && ~stage_write;

    // DCR registers

    reg [TEX_STAGE_BITS-1:0] dcr_stage;
    tex_state_t dcrs [NUM_STAGES-1:0];
    tex_state_t dcrs_n;

    // DCRs write

    always @(*) begin
        dcrs_n = dcrs[dcr_stage];
        if (state_write) begin
            case (write_addr)
                `VX_DCR_TEX_ADDR: begin
                    dcrs_n.baseaddr = write_data[`TEX_ADDR_BITS-1:0];
                end
                `VX_DCR_TEX_FORMAT: begin
                    case (write_data)
                        `VX_TEX_FORMAT_D16:  dcrs_n.format = TEX_FMT_D16;
                        `VX_TEX_FORMAT_D32F: dcrs_n.format = TEX_FMT_D32F;
                        `VX_TEX_FORMAT_D24:  dcrs_n.format = TEX_FMT_D24;
                        default: begin
                            // A format the unit does not read decodes as A8R8G8B8.
                            dcrs_n.format = ((write_data <= `VX_TEX_FORMAT_FF_MAX)
                                        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                                          || ((write_data < 32'(2 ** TEX_FORMAT_BITS))
                                           && tex_fmt_supported(write_data[TEX_FORMAT_BITS-1:0]))
                                        `endif
                                          )
                                          ? write_data[TEX_FORMAT_BITS-1:0]
                                          : TEX_FORMAT_BITS'(`VX_TEX_FORMAT_A8R8G8B8);
                        end
                    endcase
                end
            `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
                `VX_DCR_TEX_LAYOUT: begin
                    dcrs_n.layout.row_align = write_data[0 +: `VX_TEX_LAYOUT_ROW_ALIGN_BITS];
                    dcrs_n.layout.align_x   = (write_data & `VX_TEX_LAYOUT_ALIGN_X) != 0;
                `ifdef VX_DBG_TEX_FMT_BAD
                    // Known-bad control 5: ALIGN_Y ignored.
                    dcrs_n.layout.align_y   = (`VX_DBG_TEX_FMT_BAD != 5) && ((write_data & `VX_TEX_LAYOUT_ALIGN_Y) != 0);
                `else
                    dcrs_n.layout.align_y   = (write_data & `VX_TEX_LAYOUT_ALIGN_Y) != 0;
                `endif
                    dcrs_n.layout.canonical = (write_data & `VX_TEX_LAYOUT_CANONICAL) != 0;
                end
            `endif
                `VX_DCR_TEX_FILTER: begin
                    dcrs_n.filter = write_data[TEX_FILTER_BITS-1:0];
                    dcrs_n.reduction = write_data[`VX_TEX_FILTER_REDUCTION_SHIFT +: 2];
                    dcrs_n.compare = write_data[`VX_TEX_FILTER_COMPARE_SHIFT +: TEX_CMP_BITS];
                end
                `VX_DCR_TEX_WRAP: begin
                    dcrs_n.wraps[0] = write_data[0  +: TEX_WRAP_BITS];
                    dcrs_n.wraps[1] = write_data[16 +: TEX_WRAP_BITS];
                end
                `VX_DCR_TEX_DIM: begin
                    dcrs_n.dims[0] = write_data[0  +: TEX_DIM_W];
                    dcrs_n.dims[1] = write_data[16 +: TEX_DIM_W];
                end
                `VX_DCR_TEX_BORDER: begin
                    dcrs_n.border = write_data;
                end
                `VX_DCR_TEX_LAYER_STRIDE: begin
                    dcrs_n.layer_stride = write_data;
                end
                default: begin
                `ifdef ASIC
                    // ASIC keeps the level offsets in the row (VX_tex_desc's
                    // MIP_IN_ROW form), so in these flops as well
                    for (integer j = 0; j <= `VX_TEX_LOD_MAX; ++j) begin
                        if (write_addr == `VX_DCR_TEX_MIPOFF(VX_DCR_ADDR_WIDTH'(j))) begin
                            dcrs_n.mipoff[j] = write_data[`TEX_MIPOFF_BITS-1:0];
                        end
                    end
                `endif
                end
            endcase
        end
    end

    always @(posedge clk) begin
        if (stage_write) begin
            dcr_stage <= write_data[TEX_STAGE_BITS-1:0];
        end
    end

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // LAYOUT resets to 0 (the packed chain): a driver that never writes it --
    // one unaware of the extension -- keeps the old addressing.
    always @(posedge clk) begin
        if (reset) begin
            for (integer i = 0; i < NUM_STAGES; ++i) begin
                dcrs[i].layout <= '0;
            end
        end else if (state_write) begin
            dcrs[dcr_stage] <= dcrs_n;
        end
    end
`else
    always @(posedge clk) begin
        if (state_write) begin
            dcrs[dcr_stage] <= dcrs_n;
        end
    end
`endif

    assign wr_valid = state_write;
    assign wr_stage = dcr_stage;
    assign rd_state = dcrs[rd_stage];

`ifndef ASIC
    // The level offsets: bank b holds level l (l mod 4 == b) of stage s at
    // {s, l / 4}, so the refresh reads one level group per cycle.
    localparam MIP_AW = TEX_STAGE_BITS + 2;
    wire [VX_DCR_ADDR_WIDTH-1:0] mip_widx = write_addr - VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_MIPOFF_BASE);
    wire mip_write = state_write
                  && (write_addr >= VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_MIPOFF(0)))
                  && (write_addr <= VX_DCR_ADDR_WIDTH'(`VX_DCR_TEX_MIPOFF(`VX_TEX_LOD_MAX)));
    wire [TEX_LOD_BITS-1:0] mip_wlod = mip_widx[TEX_LOD_BITS-1:0];
    `UNUSED_VAR (mip_widx)

    for (genvar b = 0; b < 4; ++b) begin : g_mip_bank
        VX_dp_ram #(
            .DATAW   (`TEX_MIPOFF_BITS),
            .SIZE    (1 << MIP_AW),
            .OUT_REG (0),
            .LUTRAM  (1)
        ) mip_bank (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (mip_write && (mip_wlod[1:0] == 2'(b))),
            .wren  (1'b1),
            .waddr ({dcr_stage, mip_wlod[3:2]}),
            .wdata (write_data[`TEX_MIPOFF_BITS-1:0]),
            .raddr ({rd_stage, rd_k}),
            .rdata (rd_mipoff[b])
        );
    end
`endif

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (write_valid) begin
            `TRACE(1, ("%d: %s-tex-dcr: state=", $time, INSTANCE_ID))
            `TRACE_TEX_DCR(1, write_addr)
            `TRACE(1, (", data=0x%0h\n", write_data))
        end
    end
`endif

endmodule
