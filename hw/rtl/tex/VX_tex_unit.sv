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

// VX_tex_unit — per-core SFU PE that decodes the vx_tex SFU op, emits one
// tex_bus_if request to the cluster-shared TEX core, and forwards the returned
// texel to result_if.
//
//   vx_tex : u,v,lod from rs1/rs2/rs3; texel -> rd. (R4-type.)
//
// The unit does not touch the RTU hit window. It used to also serve vx_tex4, a
// windowed form whose quad mode gave one thread a whole 2x2 quad: eight (u,v)
// operands — more than any RISC-V encoding holds — spilled into window slots, a
// hardware mip-LOD tree over the quad derivatives, and a sequencer that walked
// the four fragments one at a time while holding execute_if. That cost the window
// two full RAM mirrors and serialised four samples behind one op. A shader that
// owns a quad now computes the same integer LOD itself with vx_tex_quad_lod()
// (sw/common/vx_tex_lod.h — already the bit-exact source of truth this RTL was
// written against) and issues four independent vx_tex ops, which the scoreboard
// pipelines.

`include "VX_tex_define.vh"

module VX_tex_unit import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = `VX_CFG_NUM_THREADS
) (
    input wire clk,
    input wire reset,

    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if,

    // the requesting warp's VX_CSR_TEX_DESC (read at execute_if's wid)
    input wire [`VX_CFG_XLEN-1:0] tex_desc,
`ifdef VX_DBG_TEX_DESC_LATE_LATCH
    // known-bad control: the handle is read at the request buffer's output,
    // for its wid, every cycle the request waits there -- not latched at fire
    output wire [NW_WIDTH-1:0] late_wid,
    input wire [`VX_CFG_XLEN-1:0] tex_desc_late,
`endif

    // Cluster-side texture bus (master)
    VX_tex_bus_if.master    tex_bus_if
);

    typedef result_if.data_t result_t;

    `UNUSED_SPARAM (INSTANCE_ID)
    localparam REQ_QUEUE_BITS = `LOG2UP(`VX_CFG_TEX_REQ_QUEUE_SIZE);
    localparam PID_W       = `LOG2UP(`VX_CFG_NUM_THREADS / NUM_LANES);

    // ── coords + lod (all from registers) ─────────────────────────────────
    wire [1:0][NUM_LANES-1:0][31:0]        sfu_exe_coords;
    wire [NUM_LANES-1:0][TEX_ARG_BITS-1:0] sfu_exe_lod;
    // vx_tex_cmp's f32 reference rides in the lod operand, whole.
    `STATIC_ASSERT(TEX_ARG_BITS == 32, ("the lod operand must carry a 32-bit reference"))
    wire [TEX_STAGE_BITS-1:0]              sfu_exe_stage;
    assign sfu_exe_stage = execute_if.data.op_args.tex.stage;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_sfu_exe_coords
        assign sfu_exe_coords[0][i] = execute_if.data.rs1_data[i][31:0];              // u
        assign sfu_exe_coords[1][i] = execute_if.data.rs2_data[i][31:0];              // v
        assign sfu_exe_lod[i]       = execute_if.data.rs3_data[i][0 +: TEX_ARG_BITS]; // lod operand, or vx_tex_cmp's reference
    end

    // ── tag-store echo (round-trips the header past the texel round-trip) ──
    typedef struct packed {
        logic [NW_WIDTH-1:0]                            wid;
        logic [NUM_LANES-1:0]                           tmask;
        logic [PID_W-1:0]                               pid;
        logic                                           sop;
        logic                                           eop;
        logic [PC_BITS-1:0]                             PC;
        logic                                           wb;
        logic [NUM_XREGS-1:0]                           wr_xregs;
        logic [NUM_REGS_BITS-1:0]                       rd;
        logic [BYTESEL_BITS-1:0]                        bytesel;
    } header_echo_t;

    header_echo_t in_echo, out_echo;
    assign in_echo.wid       = execute_if.data.header.wid;
    assign in_echo.tmask     = execute_if.data.header.tmask;
    assign in_echo.pid       = execute_if.data.header.pid;
    assign in_echo.sop       = execute_if.data.header.sop;
    assign in_echo.eop       = execute_if.data.header.eop;
    assign in_echo.PC        = execute_if.data.header.PC;
    assign in_echo.wb        = execute_if.data.header.wb;
    assign in_echo.wr_xregs  = execute_if.data.header.wr_xregs;
    assign in_echo.rd        = execute_if.data.header.rd;
    assign in_echo.bytesel   = execute_if.data.header.bytesel;

    wire [REQ_QUEUE_BITS-1:0] mdata_waddr, mdata_raddr;
    wire mdata_full;

    // ── request submit ────────────────────────────────────────────────────
    // One request per op, accepted as soon as the bus and the tag store allow.
    wire resp_fire = tex_bus_if.rsp_valid && tex_bus_if.rsp_ready;
    wire valid_in, ready_in;
    assign valid_in = execute_if.valid && ~mdata_full;
    wire req_fire = valid_in && ready_in;

    assign execute_if.ready = ready_in && ~mdata_full;

    wire mdata_push = req_fire;          // acquire a tag per issued request
    wire mdata_pop  = resp_fire;         // release a tag per response

    VX_index_buffer #(
        .DATAW ($bits(header_echo_t)),
        .SIZE  (`VX_CFG_TEX_REQ_QUEUE_SIZE)
    ) tag_store (
        .clk          (clk),
        .reset        (reset),
        .acquire_en   (mdata_push),
        .write_addr   (mdata_waddr),
        .write_data   (in_echo),
        .read_data    (out_echo),
        .read_addr    (mdata_raddr),
        .release_en   (mdata_pop),
        .full         (mdata_full),
        `UNUSED_PIN (empty)
    );

    wire [TEX_REQ_TAG_WIDTH-1:0] req_tag = {execute_if.data.header.uuid, mdata_waddr};

    // descriptor mode: the handle is the warp's VX_CSR_TEX_DESC in the cycle the
    // request fires, after its own trip's csrw and before the next one's
    localparam DESC_W = 1 + TEX_HANDLE_BITS;
    wire exe_desc = execute_if.data.op_args.tex.desc;
    wire [DESC_W-1:0] desc_in = {exe_desc, exe_desc ? TEX_HANDLE_BITS'(tex_desc) : TEX_HANDLE_BITS'(0)};
    // a handle is a memory address: the CSR's bits above it are unused
    if (`VX_CFG_XLEN > TEX_HANDLE_BITS) begin : g_handle_hi
        `UNUSED_VAR (tex_desc[`VX_CFG_XLEN-1:TEX_HANDLE_BITS])
    end
`ifdef VX_DBG_TEX_DESC_LATE_LATCH
    localparam LATE_W = NW_WIDTH;
    wire [TEX_HANDLE_BITS-1:0] sbuf_handle;
    wire sbuf_desc;
    assign tex_bus_if.req_data.desc   = sbuf_desc;
    assign tex_bus_if.req_data.handle = sbuf_desc ? TEX_HANDLE_BITS'(tex_desc_late) : TEX_HANDLE_BITS'(0);
    if (`VX_CFG_XLEN > TEX_HANDLE_BITS) begin : g_late_hi
        `UNUSED_VAR (tex_desc_late[`VX_CFG_XLEN-1:TEX_HANDLE_BITS])
    end
    `UNUSED_VAR (sbuf_handle)
`else
    localparam LATE_W = 0;
`endif

    VX_elastic_buffer #(
        .DATAW   (NUM_LANES * (1 + 2 * 32 + TEX_ARG_BITS) + 1 + DESC_W + LATE_W + TEX_STAGE_BITS + TEX_REQ_TAG_WIDTH),
        .SIZE    (2),
        .OUT_REG (2) // external bus should be registered
    ) req_sbuf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (valid_in),
        .ready_in  (ready_in),
        .data_in   ({execute_if.data.header.tmask, sfu_exe_coords, sfu_exe_lod, execute_if.data.op_args.tex.cmp,
                     desc_in,
                 `ifdef VX_DBG_TEX_DESC_LATE_LATCH
                     execute_if.data.header.wid,
                 `endif
                     sfu_exe_stage, req_tag}),
        .data_out  ({tex_bus_if.req_data.mask, tex_bus_if.req_data.coords, tex_bus_if.req_data.lod, tex_bus_if.req_data.cmp,
                 `ifdef VX_DBG_TEX_DESC_LATE_LATCH
                     sbuf_desc, sbuf_handle, late_wid,
                 `else
                     tex_bus_if.req_data.desc, tex_bus_if.req_data.handle,
                 `endif
                     tex_bus_if.req_data.stage, tex_bus_if.req_data.tag}),
        .valid_out (tex_bus_if.req_valid),
        .ready_out (tex_bus_if.req_ready)
    );

    // ── response ──────────────────────────────────────────────────────────
    assign mdata_raddr = tex_bus_if.rsp_data.tag[0 +: REQ_QUEUE_BITS];

    wire [UUID_WIDTH-1:0]      rsp_uuid = tex_bus_if.rsp_data.tag[REQ_QUEUE_BITS +: UUID_WIDTH];
    wire [NUM_LANES-1:0][31:0] rsp_texels = tex_bus_if.rsp_data.texels;

    // Reassemble the result header from echo + uuid.
    result_t rsp_data_in;
    assign rsp_data_in.header.uuid     = rsp_uuid;
    assign rsp_data_in.header.wid      = out_echo.wid;
    assign rsp_data_in.header.tmask    = out_echo.tmask;
    assign rsp_data_in.header.pid      = out_echo.pid;
    assign rsp_data_in.header.sop      = out_echo.sop;
    assign rsp_data_in.header.eop      = out_echo.eop;
    assign rsp_data_in.header.PC       = out_echo.PC;
    assign rsp_data_in.header.wb       = out_echo.wb;
    assign rsp_data_in.header.wr_xregs = out_echo.wr_xregs;
    assign rsp_data_in.header.rd       = out_echo.rd;
    assign rsp_data_in.header.bytesel  = out_echo.bytesel;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_data
        assign rsp_data_in.data[i] = `VX_CFG_XLEN'(rsp_texels[i]);
    end

    // The texel goes straight to rd; there is no window writeback to gate on.
    wire rsp_buf_rdy;
    assign tex_bus_if.rsp_ready = rsp_buf_rdy;

    VX_elastic_buffer #(
        .DATAW ($bits(result_t)),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (tex_bus_if.rsp_valid),
        .ready_in  (rsp_buf_rdy),
        .data_in   (rsp_data_in),
        .data_out  (result_if.data),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (req_fire) begin
            `TRACE(1, ("%d: %s tex-req: wid=%0d, PC=0x%0h, tmask=%b, stage=%0d, ibuf_idx=%0d (#%0d)\n",
                $time, INSTANCE_ID, execute_if.data.header.wid, execute_if.data.header.PC,
                execute_if.data.header.tmask, sfu_exe_stage, mdata_waddr, execute_if.data.header.uuid))
        end
        if (resp_fire) begin
            `TRACE(1, ("%d: %s tex-rsp: wid=%0d, tmask=%b, ibuf_idx=%0d (#%0d)\n",
                $time, INSTANCE_ID, out_echo.wid, out_echo.tmask, mdata_raddr, rsp_uuid))
        end
    end
`endif

endmodule
