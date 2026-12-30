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

// Splits an LSU request into a global-memory part and a local-memory
// part using each lane's is_addr_local user bit, and takes the request
// when every non-empty part has a buffer free. A request with both parts
// enters both buffers in that one cycle, so each part is sent once.
//
// The local path carries the AMOs through to the LMEM banks, which perform the
// read-modify-write in place and hold the LR/SC reservations.

module VX_lmem_switch import VX_gpu_pkg::*; #(
    parameter GLOBAL_OUT_BUF = 1,
    parameter LOCAL_OUT_BUF = 1,
    parameter RSP_OUT_BUF = 0,
    parameter `STRING ARBITER = "R",
    // A release token waits for the local writes before it: other LSU blocks
    // or the DMA ports can otherwise reach the banks first.
    parameter RELEASE_DRAIN = 1
) (
    input wire              clk,
    input wire              reset,
    // The block's local stores have all issued their last bank pass (always 1
    // when nothing reaches the banks around the queue). The engine's passes
    // clear it; they never wait on this switch.
    input wire              store_empty,
    VX_lsu_mem_if.slave     lsu_in_if,
    VX_lsu_mem_if.master    global_out_if,
    VX_lsu_mem_if.master    local_out_if
);
    localparam REQ_DATAW = `VX_CFG_NUM_LSU_LANES + 1 + `VX_CFG_NUM_LSU_LANES * (LSU_WORD_SIZE + LSU_ADDR_WIDTH + MEM_ATTR_WIDTH + LSU_WORD_SIZE * 8) + LSU_TAG_WIDTH;
    localparam RSP_DATAW = `VX_CFG_NUM_LSU_LANES + `VX_CFG_NUM_LSU_LANES * (LSU_WORD_SIZE * 8) + LSU_TAG_WIDTH;

    // Per-lane is_addr_local from the user bits at the fixed offset.
    wire [`VX_CFG_NUM_LSU_LANES-1:0] is_addr_local_mask;
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_LANES; ++i) begin : g_is_addr_local_mask
        assign is_addr_local_mask[i] = lsu_in_if.req_data.user[i][MEM_ATTR_LOCAL_OFFS];
    end

    wire [`VX_CFG_NUM_LSU_LANES-1:0] global_mask = lsu_in_if.req_data.mask & ~is_addr_local_mask;
    wire [`VX_CFG_NUM_LSU_LANES-1:0] local_mask  = lsu_in_if.req_data.mask &  is_addr_local_mask;

    wire is_addr_global = |global_mask;
    wire is_addr_local  = |local_mask;

    wire req_global_ready;
    wire req_local_ready;

    // A part waits for the other part's buffer. That buffer drains into its
    // own memory, and the two memories share only the response arbiter, which
    // drains without this input. Each part needs its buffer, which holds the
    // part's valid up while the other part's ready drops.
    `STATIC_ASSERT((`TO_OUT_BUF_SIZE(GLOBAL_OUT_BUF) != 0) && (`TO_OUT_BUF_SIZE(LOCAL_OUT_BUF) != 0),
        ("invalid parameter: GLOBAL_OUT_BUF=%0d LOCAL_OUT_BUF=%0d", GLOBAL_OUT_BUF, LOCAL_OUT_BUF))

    wire req_global_ok = !is_addr_global || req_global_ready;
    // The two outputs drain independently. A release token must not
    // leave ahead of a write in the local buffer or in its bank passes.
    mem_bus_attr_t attr;
    assign attr = mem_bus_attr_t'(lsu_in_if.req_data.user[0]);
    `UNUSED_VAR (attr)
`ifdef VX_CFG_EXT_A_ENABLE
    fence_op_t op;
    assign op = mem_attr_fence_op(attr);
    `UNUSED_VAR (op)
    wire release_token = attr.is_flush && op.rel;
`else
    wire release_token = attr.is_flush && attr.is_noalloc;
`endif
    wire release_ready = !RELEASE_DRAIN || !release_token || (!local_out_if.req_valid && store_empty);
    wire req_local_ok = (!is_addr_local || req_local_ready) && release_ready;

    assign lsu_in_if.req_ready = req_global_ok && req_local_ok;

    VX_elastic_buffer #(
        .DATAW   (REQ_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(GLOBAL_OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(GLOBAL_OUT_BUF))
    ) req_global_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (lsu_in_if.req_valid && is_addr_global && req_local_ok),
        .data_in   ({
            global_mask,
            lsu_in_if.req_data.rw,
            lsu_in_if.req_data.addr,
            lsu_in_if.req_data.data,
            lsu_in_if.req_data.byteen,
            lsu_in_if.req_data.user,
            lsu_in_if.req_data.tag
        }),
        .ready_in  (req_global_ready),
        .valid_out (global_out_if.req_valid),
        .data_out  (global_out_if.req_data),
        .ready_out (global_out_if.req_ready)
    );

    wire [`VX_CFG_NUM_LSU_LANES-1:0][MEM_ATTR_WIDTH-1:0] local_user;
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_LANES; ++i) begin : g_local_user
        assign local_user[i] = lsu_in_if.req_data.user[i];
    end

    VX_elastic_buffer #(
        .DATAW   (REQ_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(LOCAL_OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(LOCAL_OUT_BUF))
    ) req_local_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (lsu_in_if.req_valid && is_addr_local && req_global_ok),
        .data_in   ({
            local_mask,
            lsu_in_if.req_data.rw,
            lsu_in_if.req_data.addr,
            lsu_in_if.req_data.data,
            lsu_in_if.req_data.byteen,
            local_user,
            lsu_in_if.req_data.tag
        }),
        .ready_in  (req_local_ready),
        .valid_out (local_out_if.req_valid),
        .data_out  (local_out_if.req_data),
        .ready_out (local_out_if.req_ready)
    );

    VX_stream_arb #(
        .NUM_INPUTS (2),
        .DATAW      (RSP_DATAW),
        .ARBITER    (ARBITER),
        .OUT_BUF    (RSP_OUT_BUF)
    ) rsp_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  ({
            local_out_if.rsp_valid,
            global_out_if.rsp_valid
        }),
        .ready_in  ({
            local_out_if.rsp_ready,
            global_out_if.rsp_ready
        }),
        .data_in   ({
            local_out_if.rsp_data,
            global_out_if.rsp_data
        }),
        .data_out  (lsu_in_if.rsp_data),
        .valid_out (lsu_in_if.rsp_valid),
        .ready_out (lsu_in_if.rsp_ready),
        `UNUSED_PIN (sel_out)
    );

endmodule
