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

module VX_dxa_unit import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

    VX_execute_if.slave     execute_if,
    VX_result_if.master     result_if,
    VX_dxa_req_bus_if.master dxa_req_bus_if,
    // DXA_COMPACT forms 3 and 4: the copy's barrier expect_tx (and arrive),
    // a posted request to the warp-shared unit
    VX_warp_shared_if.master bar_shared_if
);

    typedef result_if.header_t header_t;

    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (execute_if.data.rs3_data)

    `STATIC_ASSERT((`VX_CFG_NUM_ALU_LANES >= 4), ("invalid parameter: NUM_ALU_LANES=%0d: the DXA descriptor is packed by WGATHER, which gathers within groups of 4 lanes, so the ALU must hold a whole group in one packet", `VX_CFG_NUM_ALU_LANES))
    // One request per execute beat: a warp split into SFU packets or SIMD
    // slices would issue one copy per beat.
    `STATIC_ASSERT((`VX_CFG_NUM_SFU_LANES == `VX_CFG_NUM_THREADS), ("invalid parameter: the DXA issues a whole warp's copy per instruction, so it requires VX_CFG_NUM_SFU_LANES == VX_CFG_NUM_THREADS"))

    // Wgather-based layout (lane index = thread_id & 3):
    //   Lane 0: rs1=smem_addr, rs2=coord2
    //   Lane 1: rs1=meta,      rs2=coord3
    //   Lane 2: rs1=coord0,    rs2=coord4
    //   Lane 3: rs1=coord1,    rs2=cta_mask (multicast, its low 32 bits)
    //
    // Cluster-contiguous LMEM placement guarantees receiver bases are
    // `issuer_base + r × smem_stride`, so the bus carries the issuer's
    // LMEM-relative byte address (issuer_lmem_base + intra). The per-beat
    // receiver address is `bus_addr + r × stride` and is computed in
    // VX_dxa_smem_wr's replay path. No issuer-side intra_offset, no
    // per-receiver translation in VX_mem_unit.
    //
    // Strip the global LMEM base prefix to land in LMEM's own byte-address
    // space: lane 0's rs1 is a kernel-supplied LMEM pointer whose high bits ARE
    // VX_MEM_LMEM_BASE when the kernel uses `__local_mem()` derivatives.
    localparam CTA_W = `MIN(`VX_CFG_NUM_WARPS, 32);

    wire [DXA_SMEM_ADDR_W-1:0] smem_addr;
    wire [31:0]                meta;
    wire [4:0][31:0]           coords;
    wire [CTA_W-1:0]           cta_bits;

    if (`VX_CFG_NUM_ALU_LANES < `VX_CFG_NUM_THREADS) begin : g_desc_select
        // The ALU does not execute an all-masked packet, so WGATHER writes the
        // descriptor only in packets holding an active lane: it is read from
        // the first of them.
        localparam GRP_LANES = `VX_CFG_NUM_ALU_LANES;
        localparam NUM_GRPS  = `VX_CFG_NUM_THREADS / GRP_LANES;
        localparam DESCW     = DXA_SMEM_ADDR_W + 6 * 32 + CTA_W;
        wire [NUM_GRPS-1:0]            grp_live;
        wire [NUM_GRPS-1:0][DESCW-1:0] grp_desc;
        for (genvar g = 0; g < NUM_GRPS; ++g) begin : g_grps
            localparam B = g * GRP_LANES;
            assign grp_live[g] = (| execute_if.data.header.tmask[B +: GRP_LANES]);
            assign grp_desc[g] = {execute_if.data.rs1_data[B + 0][DXA_SMEM_ADDR_W-1:0],
                                  execute_if.data.rs1_data[B + 1][31:0],
                                  execute_if.data.rs1_data[B + 2][31:0],
                                  execute_if.data.rs1_data[B + 3][31:0],
                                  execute_if.data.rs2_data[B + 0][31:0],
                                  execute_if.data.rs2_data[B + 1][31:0],
                                  execute_if.data.rs2_data[B + 2][31:0],
                                  execute_if.data.rs2_data[B + 3][CTA_W-1:0]};
        end
        wire [DXA_SMEM_ADDR_W-1:0] lmem_byte_addr;
        VX_find_first #(
            .N     (NUM_GRPS),
            .DATAW (DESCW)
        ) desc_select (
            .data_in   (grp_desc),
            .valid_in  (grp_live),
            .data_out  ({lmem_byte_addr, meta, coords[0], coords[1], coords[2], coords[3], coords[4], cta_bits}),
            `UNUSED_PIN (valid_out)
        );
        assign smem_addr = lmem_byte_addr - DXA_SMEM_ADDR_W'(`VX_MEM_LMEM_BASE_ADDR);
    end else begin : g_desc_fixed
        wire [`VX_CFG_XLEN-1:0] lane0_rs1 = execute_if.data.rs1_data[0];
        wire [`VX_CFG_XLEN-1:0] lane1_rs1 = execute_if.data.rs1_data[1];
        wire [`VX_CFG_XLEN-1:0] lane2_rs1 = execute_if.data.rs1_data[2];
        wire [`VX_CFG_XLEN-1:0] lane3_rs1 = execute_if.data.rs1_data[3];
        wire [`VX_CFG_XLEN-1:0] lane0_rs2 = execute_if.data.rs2_data[0];
        wire [`VX_CFG_XLEN-1:0] lane1_rs2 = execute_if.data.rs2_data[1];
        wire [`VX_CFG_XLEN-1:0] lane2_rs2 = execute_if.data.rs2_data[2];
        wire [`VX_CFG_XLEN-1:0] lane3_rs2 = execute_if.data.rs2_data[3];
        wire [`VX_CFG_XLEN-1:0] lmem_rel_byte_addr =
            lane0_rs1 - `VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR);
        assign smem_addr = lmem_rel_byte_addr[DXA_SMEM_ADDR_W-1:0];
        assign meta      = lane1_rs1[31:0];
        assign coords[0] = lane2_rs1[31:0];
        assign coords[1] = lane3_rs1[31:0];
        assign coords[2] = lane0_rs2[31:0];
        assign coords[3] = lane1_rs2[31:0];
        assign coords[4] = lane2_rs2[31:0];
        assign cta_bits  = lane3_rs2[CTA_W-1:0];
        // smem_addr (LMEM byte width) and meta/coords (32-bit ABI) take low bits;
        // high bits unused when XLEN exceeds the field width
        `UNUSED_VAR (lmem_rel_byte_addr)
        `UNUSED_VAR (lane1_rs1)
        `UNUSED_VAR (lane2_rs1)
        `UNUSED_VAR (lane3_rs1)
        `UNUSED_VAR (lane0_rs2)
        `UNUSED_VAR (lane1_rs2)
        `UNUSED_VAR (lane2_rs2)
        `UNUSED_VAR (lane3_rs2)
    end

    // Build dxa_req payload
    // DXA_COMPACT (XLEN 64): funct3 2-4 issue a 2D unicast copy from the
    // lowest active lane's rs1 = {meta, LMEM address}, rs2 = {coord1, coord0}.
    // the decoder passes funct3: forms 2-4, any other value the gather issue
    wire [2:0]                 form_f3 = execute_if.data.op_args.dxa.form;
    wire                       form_arrive = (form_f3 == 3'd4);
    wire                       bar_form = (form_f3 == 3'd3) || form_arrive;
    wire                       is_compact = (form_f3 == 3'd2) || bar_form;
    wire [DXA_SMEM_ADDR_W-1:0] x_smem_addr;
    wire [31:0]                x_meta;
    wire [4:0][31:0]           x_coords;
    wire [CTA_W-1:0]           x_cta_bits;
    if (`VX_CFG_DXA_COMPACT != 0) begin : g_compact
        `STATIC_ASSERT(`VX_CFG_XLEN == 64, ("DXA_COMPACT needs XLEN 64"))
        wire [`VX_CFG_NUM_THREADS-1:0][127:0] lane_ops;
        for (genvar i = 0; i < `VX_CFG_NUM_THREADS; ++i) begin : g_lane
            assign lane_ops[i] = {execute_if.data.rs1_data[i][63:0], execute_if.data.rs2_data[i][63:0]};
        end
        wire [127:0] c_ops;
        VX_find_first #(
            .N     (`VX_CFG_NUM_THREADS),
            .DATAW (128)
        ) compact_select (
            .data_in   (lane_ops),
            .valid_in  (execute_if.data.header.tmask),
            .data_out  (c_ops),
            `UNUSED_PIN (valid_out)
        );
        wire [31:0] c_lmem_rel = c_ops[64 +: 32] - 32'(`VX_MEM_LMEM_BASE_ADDR);
        assign x_smem_addr = is_compact ? c_lmem_rel[DXA_SMEM_ADDR_W-1:0] : smem_addr;
        assign x_meta      = is_compact ? c_ops[96 +: 32] : meta;
        assign x_coords    = is_compact ? {96'(0), c_ops[32 +: 32], c_ops[0 +: 32]} : coords;
        assign x_cta_bits  = is_compact ? '0 : cta_bits;
        `UNUSED_VAR (c_lmem_rel)
    end else begin : g_no_compact
        assign x_smem_addr = smem_addr;
        assign x_meta      = meta;
        assign x_coords    = coords;
        assign x_cta_bits  = cta_bits;
        `UNUSED_VAR (is_compact)
    end

    dxa_req_data_t dxa_req_data_in;
    // cluster-local core index
    assign dxa_req_data_in.core_id   = NC_WIDTH'(core_id % `VX_CFG_NUM_CORES);
    assign dxa_req_data_in.uuid      = execute_if.data.header.uuid;
    assign dxa_req_data_in.wid       = execute_if.data.header.wid;
    assign dxa_req_data_in.smem_addr = x_smem_addr;
    assign dxa_req_data_in.meta      = x_meta;
    assign dxa_req_data_in.coords    = x_coords;
    assign dxa_req_data_in.cta_mask  = `VX_CFG_NUM_WARPS'(x_cta_bits);
    assign dxa_req_data_in.mc_rank   = x_meta[DXA_MC_RANK_LSB +: DXA_MC_RANK_W];
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    assign dxa_req_data_in.is_s2g    = execute_if.data.op_args.dxa.is_s2g;
`endif

    // Output elastic buffer breaks the combinatorial path between
    // dxa_req_arb and this unit. Barrier transaction registration is
    // handled by software via vx_barrier.h::expect_tx.
    wire dxa_buf_ready, wb_ready, bar_buf_ready;
    wire accept = dxa_buf_ready && wb_ready && (~bar_form || bar_buf_ready);
    wire fire   = execute_if.valid && accept;
    assign execute_if.ready = accept;
    // the copy leaves for the engine only after its barrier request has left
    // for the barrier unit (both are pushed in one cycle, the request queue in
    // order), so the copy's completion cannot reach the barrier first
    wire bar_pending;

    wire dxa_req_valid;
    VX_elastic_buffer #(
        .DATAW   ($bits(dxa_req_data_t)),
        .SIZE    (2),
        .OUT_REG (1) // register the dxa-request master boundary
    ) dxa_req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (fire),
        .ready_in  (dxa_buf_ready),
        .data_in   (dxa_req_data_in),
        .valid_out (dxa_req_valid),
        .ready_out (dxa_req_bus_if.req_ready && ~bar_pending),
        .data_out  (dxa_req_bus_if.req_data)
    );
    assign dxa_req_bus_if.req_valid = dxa_req_valid && ~bar_pending;

    // Forms 3 and 4: a posted barrier request, expect_tx 1 (attach one event,
    // is_event with phase 1 and size_m1 0), form 4 also an arrival, on the
    // copy's barrier (meta[26:4], as the engine's completion names it).
    if (`VX_CFG_DXA_COMPACT != 0) begin : g_bar_req
        wire [BAR_ADDR_W-1:0] c_bar_addr;
        if (`VX_CFG_NUM_WARPS > 1) begin : g_bar_addr_wid
            assign c_bar_addr = {x_meta[4 +: NW_BITS], x_meta[(4 + BAR_ID_SHIFT) +: NB_BITS]};
        end else begin : g_bar_addr
            assign c_bar_addr = x_meta[(4 + BAR_ID_SHIFT) +: NB_BITS];
        end
        warp_shared_req_t bar_req;
        always @(*) begin
            bar_req = '0;
            bar_req.kind         = WSH_BAR;
            bar_req.has_rsp      = 1'b0;
            bar_req.wid          = execute_if.data.header.wid;
            bar_req.bar.id       = x_meta[(4 + BAR_ID_SHIFT) +: NB_BITS];
            bar_req.bar.is_event = 1'b1;
            bar_req.bar.phase    = 1'b1;
            bar_req.bar.size_m1  = '0;
            bar_req.bar.is_arrive= form_arrive;
            bar_req.bar_addr     = c_bar_addr;
        end
        wire bar_buf_valid;
        VX_elastic_buffer #(
            .DATAW   ($bits(warp_shared_req_t)),
            .SIZE    (2),
            .OUT_REG (1)
        ) bar_req_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (fire && bar_form),
            .ready_in  (bar_buf_ready),
            .data_in   (bar_req),
            .data_out  (bar_shared_if.req_data),
            .valid_out (bar_buf_valid),
            .ready_out (bar_shared_if.req_ready)
        );
        assign bar_shared_if.req_valid = bar_buf_valid;
        assign bar_pending = bar_buf_valid;
        `UNUSED_VAR (bar_shared_if.rsp_valid)
        `UNUSED_VAR (bar_shared_if.rsp_phase)
    end else begin : g_no_bar_req
        assign bar_buf_ready = 1'b1;
        assign bar_pending   = 1'b0;
        assign bar_shared_if.req_valid = 1'b0;
        assign bar_shared_if.req_data  = '0;
        `UNUSED_VAR (bar_form)
        `UNUSED_VAR (bar_shared_if.req_ready)
        `UNUSED_VAR (bar_shared_if.rsp_valid)
        `UNUSED_VAR (bar_shared_if.rsp_phase)
    end

    header_t header_out;

    VX_elastic_buffer #(
        .DATAW ($bits(header_t)),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (fire),
        .ready_in  (wb_ready),
        .data_in   (execute_if.data.header),
        .data_out  (header_out),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );

    assign result_if.data.header = header_out;
    assign result_if.data.data   = '0;

`ifdef DBG_TRACE_DXA
    always_ff @(posedge clk) begin
        if (~reset && dxa_req_bus_if.req_valid && dxa_req_bus_if.req_ready) begin
            `TRACE(1, ("%t: %s dxa-req: wid=%0d, smem=0x%0h, meta=0x%0h, c0=%0d, c1=%0d, c2=%0d, c3=%0d, c4=%0d\n",
                $time, INSTANCE_ID, dxa_req_bus_if.req_data.wid,
                dxa_req_bus_if.req_data.smem_addr, dxa_req_bus_if.req_data.meta,
                dxa_req_bus_if.req_data.coords[0], dxa_req_bus_if.req_data.coords[1],
                dxa_req_bus_if.req_data.coords[2], dxa_req_bus_if.req_data.coords[3],
                dxa_req_bus_if.req_data.coords[4]))
        end
    end
`endif

endmodule
