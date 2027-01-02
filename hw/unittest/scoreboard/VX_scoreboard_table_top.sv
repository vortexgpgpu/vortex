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

// One warp's scoreboard table behind a staging register, as VX_scoreboard
// drives it: the head instruction enters staging when staging is empty or
// fires, and the staged one fires when it is granted and ready. The table's
// shape is the core's unless the test sets it (-G), and the reference model
// reads it from the shape outputs.
module VX_scoreboard_table_top import VX_gpu_pkg::*; #(
    parameter SB_ENTRIES = SB_TABLE_SIZE,
    parameter SB_SECTOR  = SB_TABLE_SECTOR
) (
    input wire                      clk,
    input wire                      reset,

    // the instruction at the head of the warp's ibuffer
    input wire                      in_valid,
    output wire                     in_ready,
    input wire                      in_wb,
    input wire [NUM_SRC_OPDS-1:0]   in_used_rs,
    input wire [NUM_REGS_BITS-1:0]  in_rd,
    input wire [1:0]                in_grp,     // a register group's log2 register count
    input wire [NUM_REGS_BITS-1:0]  in_rs1,
    input wire [NUM_REGS_BITS-1:0]  in_rs2,
    input wire [NUM_REGS_BITS-1:0]  in_rs3,

    // the issue arbiter's grant
    input wire                      grant,

    // the staged instruction and its fire
    output wire                     stg_valid,
    output wire                     stg_fire,
    output wire                     operands_ready,

    // writeback
    input wire                      wb_valid,
    input wire [NUM_REGS_BITS-1:0]  wb_rd,
    input wire [1:0]                wb_grp,

    // the table's entries and registers per entry
    output wire [31:0]              sb_entries,
    output wire [31:0]              sb_sector
);
    ibuffer_t ibf_data, stg_data;
    always @(*) begin
        ibf_data = '0;
        ibf_data.wb      = in_wb;
        ibf_data.used_rs = in_used_rs;
        ibf_data.rd      = in_rd;
        ibf_data.rs1     = in_rs1;
        ibf_data.rs2     = in_rs2;
        ibf_data.rs3     = in_rs3;
        ibf_data.bytesel = BYTESEL_DEFAULT;
    `ifdef WB_GROUP_ENABLE
        ibf_data.bytesel[2 * XLENB_W +: WB_CNT_BITS] = WB_CNT_BITS'(in_grp);
    `endif
    end
`ifndef WB_GROUP_ENABLE
    `UNUSED_VAR ({in_grp, wb_grp})
`endif

    reg stg_valid_r;
    wire stg_ready = grant && operands_ready;
    wire ibf_ready = ~stg_valid_r || stg_ready;
    always @(posedge clk) begin
        if (reset) begin
            stg_valid_r <= 1'b0;
        end else if (ibf_ready) begin
            stg_valid_r <= in_valid;
        end
        if (ibf_ready) begin
            stg_data <= ibf_data;
        end
    end

`ifdef WB_GROUP_ENABLE
    wire [3:0] wb_rd_grp = (wb_grp == 2) ? 4'hf : ((wb_grp == 1) ? 4'h3 : 4'h1);
    wire [NUM_REGS-1:0] wb_rd_onehot = NUM_REGS'(wb_rd_grp) << wb_rd;
`else
    wire [NUM_REGS-1:0] wb_rd_onehot = NUM_REGS'(1) << wb_rd;
`endif

    VX_scoreboard_table #(
        .INSTANCE_ID ("scoreboard"),
        .SB_ENTRIES  (SB_ENTRIES),
        .SB_SECTOR   (SB_SECTOR)
    ) table_i (
        .clk            (clk),
        .reset          (reset),
        .wid            ('0),
        .fu_goingfull   ('0),
        .ibf_valid      (in_valid),
        .ibf_ready      (ibf_ready),
        .ibf_data       (ibf_data),
        .stg_valid      (stg_valid_r),
        .stg_ready      (stg_ready),
        .stg_data       (stg_data),
        .wb_valid       (wb_valid),
        .wb_eop         (1'b1),
        .wb_wb          (1'b1),
        .wb_rd          (wb_rd),
    `ifdef WB_GROUP_ENABLE
        .wb_grp         (WB_CNT_BITS'(wb_grp)),
    `endif
        .wb_rd_onehot   (wb_rd_onehot),
        .wb_wr_xregs    ('0),
        .wb_PC          ('0),
        .wb_tmask       ('0),
        .wb_uuid        ('0),
        .operands_ready (operands_ready)
    );

    assign sb_entries = 32'(SB_ENTRIES);
    assign sb_sector  = 32'(SB_SECTOR);

    assign in_ready  = ibf_ready;
    assign stg_valid = stg_valid_r;
    assign stg_fire  = stg_valid_r && stg_ready;

endmodule
