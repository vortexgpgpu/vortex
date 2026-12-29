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

`ifdef VX_CFG_EXT_F_ENABLE
`include "VX_fpu_define.vh"
`endif

module VX_csr_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1
) (
    input wire                  clk,
    input wire                  reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

`ifdef VX_CFG_EXT_F_ENABLE
    output wire [NW_WIDTH-1:0]  fcsr_wid,
    input wire [INST_FRM_BITS+`FP_FLAGS_BITS-1:0]  fcsr_rd_data,
    output wire [2:0]           fcsr_wr_sel,
    output wire [INST_FRM_BITS+`FP_FLAGS_BITS-1:0] fcsr_wr_data,
`endif

    VX_sched_csr_if.slave       sched_csr_if,
`ifdef VX_CFG_EXT_TEX_ENABLE
    input wire [`VX_CFG_XLEN-1:0] tex_desc_rd_data,
    output wire                 tex_desc_wr_valid,
    output wire [`VX_CFG_XLEN-1:0] tex_desc_wr_data,
`endif
    input cta_ctx_t             cta_ctx,
    VX_execute_if.slave         execute_if,
    VX_result_if.master         result_if
);

    typedef result_if.data_t result_t;

    `UNUSED_SPARAM (INSTANCE_ID)
    localparam PID_BITS = `CLOG2(`VX_CFG_NUM_THREADS / NUM_LANES);

    `UNUSED_VAR (execute_if.data.rs3_data)

    wire [`VX_CSR_ADDR_BITS-1:0] csr_addr = execute_if.data.op_args.csr.addr;
    wire [RV_REGS_BITS-1:0] csr_imm = execute_if.data.op_args.csr.imm5;

    // A request is held for one cycle before it may fire: the CTA context RAMs
    // are read in that cycle, and the CSR decode is registered in it.
    localparam CTA_READ_LATENCY = 2'd1;
    reg [1:0] cta_read_wait_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            cta_read_wait_r <= 2'd0;
        end else if (execute_if.valid && execute_if.ready) begin
            cta_read_wait_r <= 2'd0;        // fire: next request restarts the wait
        end else if (execute_if.valid) begin
            if (cta_read_wait_r != CTA_READ_LATENCY)
                cta_read_wait_r <= cta_read_wait_r + 2'd1;
        end else begin
            cta_read_wait_r <= 2'd0;
        end
    end

    wire csr_req_ready;
    wire cta_read_done = (cta_read_wait_r == CTA_READ_LATENCY);
    wire csr_req_valid = execute_if.valid && cta_read_done;
    wire csr_req_fire  = csr_req_valid && csr_req_ready;
    assign execute_if.ready = csr_req_ready && cta_read_done;

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] rs1_data;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rs1_data
        assign rs1_data[i] = execute_if.data.rs1_data[i];
    end

    wire [`VX_CFG_XLEN-1:0] rs1_first;
    if (NUM_LANES > 1) begin : g_rs1_first
        // the data's own select tree, not an encoded lane index driving a wide mux
        VX_find_first #(
            .N       (NUM_LANES),
            .DATAW   (`VX_CFG_XLEN),
            .REVERSE (0)
        ) first_lane_sel (
            .valid_in   (execute_if.data.header.tmask),
            .data_in    (rs1_data),
            .data_out   (rs1_first),
            `UNUSED_PIN (valid_out)
        );
    end else begin : g_rs1_first_0
        assign rs1_first = rs1_data[0];
    end

    wire [`VX_CFG_XLEN-1:0] csr_req_src = execute_if.data.op_args.csr.use_imm ? `VX_CFG_XLEN'(csr_imm) : rs1_first;

    wire [`VX_CFG_XLEN-1:0] csr_scalar_data;
    wire [`VX_CFG_XLEN-1:0] csr_eff_src;
    wire [`VX_CFG_XLEN-1:0] csr_eff_rdata;
    wire                    csr_data_fire;

    if (PID_BITS != 0) begin : g_csr_multi_pkt
        reg [`VX_CFG_XLEN-1:0] csr_sop_src_r;
        reg [`VX_CFG_XLEN-1:0] csr_sop_rdata_r;
        always @(posedge clk) begin
            if (csr_req_fire && execute_if.data.header.sop && ~execute_if.data.header.eop) begin
                csr_sop_src_r   <= csr_req_src;
                csr_sop_rdata_r <= csr_scalar_data;
            end
        end
        assign csr_eff_src   = execute_if.data.header.sop ? csr_req_src : csr_sop_src_r;
        assign csr_eff_rdata = execute_if.data.header.sop ? csr_scalar_data : csr_sop_rdata_r;
        assign csr_data_fire = csr_req_fire && execute_if.data.header.eop;
    end else begin : g_csr_single_pkt
        assign csr_eff_src   = csr_req_src;
        assign csr_eff_rdata = csr_scalar_data;
        assign csr_data_fire = csr_req_fire;
    end

    VX_csr_data #(
        .INSTANCE_ID (INSTANCE_ID)
    ) csr_data (
        .clk            (clk),
        .reset          (reset),
        .core_id        (core_id),

        .sched_csr_if   (sched_csr_if),
        .cta_ctx        (cta_ctx),
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_desc_rd_data  (tex_desc_rd_data),
        .tex_desc_wr_valid (tex_desc_wr_valid),
        .tex_desc_wr_data  (tex_desc_wr_data),
    `endif

    `ifdef VX_CFG_EXT_F_ENABLE
        .fcsr_rd_data   (fcsr_rd_data),
        .fcsr_wr_sel    (fcsr_wr_sel),
        .fcsr_wr_data   (fcsr_wr_data),
    `endif

        .req_fire       (csr_data_fire),
        .req_uuid       (execute_if.data.header.uuid),
        .req_wid        (execute_if.data.header.wid),
        .req_cta_id     (execute_if.data.header.cta_id),
        .req_addr       (csr_addr),
        .req_op         (execute_if.data.op_type),
        .req_src        (csr_eff_src),
        .read_data      (csr_scalar_data)
    );

`ifdef VX_CFG_EXT_F_ENABLE
    assign fcsr_wid = execute_if.data.header.wid;
`endif

    // An mstatus access holds its warp from decode until it has fired.
    assign sched_csr_if.csr_unlock = csr_req_fire && execute_if.data.header.eop && (csr_addr == `VX_CSR_MSTATUS);

    // Per-lane CSRs

    // A per-lane CSR is a base, formed at decode, with a lane field on top:
    // - the thread ids: the lane index;
    // - the TLS pointer, base + (mhartid << log2): the lane index shifted by the
    //   block's log2 size;
    // - the stack pointer, STACK_BASE - (mhartid << STACK_LOG2): lane 0 takes its
    //   own base, and lane i > 0 the stack NUM_LANES - i above the request's
    //   last lane.
    // Every base is a multiple of NUM_LANES fields, so the field is concatenated.
    localparam TLS_LOG2_BITS = 4;
    localparam STACK_LOG2    = `VX_MEM_STACK_LOG2_SIZE;
    localparam [`VX_CFG_XLEN-1:0] STACK_BASE = `VX_CFG_XLEN'(`VX_MEM_STACK_BASE_ADDR);

    // mhartid is dense, core_hart + warp_hart + lane, for any NUM_WARPS:
    // core_hart = core * NUM_WARPS * NUM_THREADS, warp_hart = wid * NUM_THREADS
    // + pid * NUM_LANES.
    localparam WARP_HART_BITS = `UP(NW_BITS + NT_BITS);
    wire [`VX_CFG_XLEN-1:0] wtid_base = (PID_BITS != 0) ? `VX_CFG_XLEN'(execute_if.data.header.pid * NUM_LANES) : '0;
    wire [WARP_HART_BITS-1:0] warp_hart = (WARP_HART_BITS'(execute_if.data.header.wid) << NT_BITS)
                                        | WARP_HART_BITS'(wtid_base);

    // VX_DCR_BASE_TLS_LO/HI: {base, log2}, the base aligned to NUM_THREADS blocks
    wire [TLS_LOG2_BITS-1:0] tls_log2 = sched_csr_if.csr_tls[TLS_LOG2_BITS-1:0];
    wire [`VX_CFG_XLEN-1:0]  tls_base = {sched_csr_if.csr_tls[`VX_CFG_XLEN-1:TLS_LOG2_BITS], TLS_LOG2_BITS'(0)};

    // The core's share of each base, which changes only with the DCRs between
    // launches, is registered, so a request adds only its warp's share, which
    // spans the low K bits: the low bits add, and the carry or borrow selects
    // the registered high part or its neighbour, registered a cycle later (the
    // DCRs settle long before a launch). The stack pointer's lane base
    // is the stack NUM_LANES below the request's own.
    localparam K_HART = WARP_HART_BITS;
    localparam K_SP   = WARP_HART_BITS + STACK_LOG2;
    localparam K_TLS  = WARP_HART_BITS + (1 << TLS_LOG2_BITS) - 1;
    `STATIC_ASSERT (K_SP < `VX_CFG_XLEN && K_TLS < `VX_CFG_XLEN, ("invalid parameter"))

    wire [`VX_CFG_XLEN-1:0] core_hart    = (`VX_CFG_XLEN'(core_id) * `VX_CFG_XLEN'(`VX_CFG_NUM_WARPS)) << NT_BITS;
    wire [`VX_CFG_XLEN-1:0] core_sp      = STACK_BASE - (core_hart << STACK_LOG2);
    wire [`VX_CFG_XLEN-1:0] core_sp_last = STACK_BASE - ((core_hart + `VX_CFG_XLEN'(NUM_LANES)) << STACK_LOG2);
    wire [`VX_CFG_XLEN-1:0] core_tls     = tls_base + (core_hart << tls_log2);

    reg [`VX_CFG_XLEN-1:0] core_hart_r, core_sp_r, core_sp_last_r, core_tls_r;
    reg [`VX_CFG_XLEN-K_HART-1:0] core_hart_p1_r;
    reg [`VX_CFG_XLEN-K_SP-1:0]   core_sp_m1_r, core_sp_last_m1_r;
    reg [`VX_CFG_XLEN-K_TLS-1:0]  core_tls_p1_r;
    reg [TLS_LOG2_BITS-1:0] tls_log2_r;
    always @(posedge clk) begin
        core_hart_r       <= core_hart;
        core_sp_r         <= core_sp;
        core_sp_last_r    <= core_sp_last;
        core_tls_r        <= core_tls;
        core_hart_p1_r    <= core_hart_r[`VX_CFG_XLEN-1:K_HART] + 1'b1;
        core_sp_m1_r      <= core_sp_r[`VX_CFG_XLEN-1:K_SP] - 1'b1;
        core_sp_last_m1_r <= core_sp_last_r[`VX_CFG_XLEN-1:K_SP] - 1'b1;
        core_tls_p1_r     <= core_tls_r[`VX_CFG_XLEN-1:K_TLS] + 1'b1;
        tls_log2_r        <= tls_log2;
    end

    wire [K_HART:0] hart_lo    = {1'b0, core_hart_r[K_HART-1:0]} + {1'b0, warp_hart};
    wire [K_SP-1:0] stack_off  = K_SP'(warp_hart) << STACK_LOG2;
    wire [K_SP:0]   sp_lo      = {1'b0, core_sp_r[K_SP-1:0]} - {1'b0, stack_off};
    wire [K_SP:0]   sp_last_lo = {1'b0, core_sp_last_r[K_SP-1:0]} - {1'b0, stack_off};
    wire [K_TLS:0]  tls_lo     = {1'b0, core_tls_r[K_TLS-1:0]} + {1'b0, K_TLS'(warp_hart) << tls_log2_r};

    wire [`VX_CFG_XLEN-1:0] gtid_base = {hart_lo[K_HART] ? core_hart_p1_r : core_hart_r[`VX_CFG_XLEN-1:K_HART],
                                         hart_lo[K_HART-1:0]};
    wire [`VX_CFG_XLEN-1:0] sp_base = {sp_lo[K_SP] ? core_sp_m1_r : core_sp_r[`VX_CFG_XLEN-1:K_SP],
                                       sp_lo[K_SP-1:0]};
    wire [`VX_CFG_XLEN-1:0] sp_last_base = {sp_last_lo[K_SP] ? core_sp_last_m1_r : core_sp_last_r[`VX_CFG_XLEN-1:K_SP],
                                            sp_last_lo[K_SP-1:0]};
    wire [`VX_CFG_XLEN-1:0] tls_lane_base = {tls_lo[K_TLS] ? core_tls_p1_r : core_tls_r[`VX_CFG_XLEN-1:K_TLS],
                                             tls_lo[K_TLS-1:0]};

    wire is_wtid_w    = (csr_addr == `VX_CSR_THREAD_ID);
    wire is_gtid_w    = (csr_addr == `VX_CSR_MHARTID);
    wire is_sp_w      = (csr_addr == `VX_CSR_STACK_PTR);
    wire is_tp_w      = (csr_addr == `VX_CSR_TLS_PTR);
    wire is_cta_x_w   = (csr_addr == `VX_CSR_CTA_THREAD_ID_X);
    wire is_cta_y_w   = (csr_addr == `VX_CSR_CTA_THREAD_ID_Y);
    wire is_cta_z_w   = (csr_addr == `VX_CSR_CTA_THREAD_ID_Z);
`ifdef VX_CFG_EXT_RASTER_ENABLE
    wire is_frag_pos_w = (csr_addr == `VX_CSR_FRAG_POS);
    wire is_frag_pid_w = (csr_addr == `VX_CSR_FRAG_PID);
    wire is_frag_mask_w = (csr_addr == `VX_CSR_FRAG_MASK);
    wire is_frag_zmask_w = (csr_addr == `VX_CSR_FRAG_ZMASK);
`else
    wire is_frag_pos_w = 1'b0;
    wire is_frag_pid_w = 1'b0;
    wire is_frag_mask_w = 1'b0;
    wire is_frag_zmask_w = 1'b0;
`endif
    wire is_lane_w = is_wtid_w || is_gtid_w || is_sp_w || is_tp_w;

    wire [`VX_CFG_XLEN-1:0] lane_base_w = is_gtid_w ? gtid_base
                                        : is_sp_w   ? sp_last_base
                                        : is_tp_w   ? tls_lane_base
                                        : wtid_base;
    wire [`VX_CFG_XLEN-1:0] lane0_base_w = is_sp_w ? sp_base : lane_base_w;
    wire [TLS_LOG2_BITS-1:0] lane_shift_w = is_tp_w ? tls_log2_r : '0;

    // Registered with the scalar decode, in the cycle before the request fires.
    reg is_lane_r, is_sp_r, is_cta_x_r, is_cta_y_r, is_cta_z_r, is_frag_pos_r, is_frag_pid_r;
    reg [`VX_CFG_XLEN-1:0] lane_base_r, lane0_base_r;
    reg [TLS_LOG2_BITS-1:0] lane_shift_r;
    always @(posedge clk) begin
        is_lane_r     <= is_lane_w;
        is_sp_r       <= is_sp_w;
        is_cta_x_r    <= is_cta_x_w;
        is_cta_y_r    <= is_cta_y_w;
        is_cta_z_r    <= is_cta_z_w;
        is_frag_pos_r <= is_frag_pos_w;
        is_frag_pid_r <= is_frag_pid_w;
        lane_base_r   <= lane_base_w;
        lane0_base_r  <= lane0_base_w;
        lane_shift_r  <= lane_shift_w;
    end
`ifdef VX_CFG_EXT_RASTER_ENABLE
    reg is_frag_mask_r, is_frag_zmask_r;
    always @(posedge clk) begin
        is_frag_mask_r  <= is_frag_mask_w;
        is_frag_zmask_r <= is_frag_zmask_w;
    end
`else
    wire is_frag_mask_r = 1'b0;
    wire is_frag_zmask_r = 1'b0;
`endif

`ifdef SIMULATION
    always @(posedge clk) begin
        if (~reset && csr_req_fire) begin
            `ASSERT(is_lane_r == is_lane_w && is_sp_r == is_sp_w && is_cta_x_r == is_cta_x_w && is_cta_y_r == is_cta_y_w
                 && is_cta_z_r == is_cta_z_w && is_frag_pos_r == is_frag_pos_w && is_frag_pid_r == is_frag_pid_w
                 && is_frag_mask_r == is_frag_mask_w && is_frag_zmask_r == is_frag_zmask_w
                 && (~is_lane_r || (lane_base_r == lane_base_w && lane0_base_r == lane0_base_w
                                 && lane_shift_r == lane_shift_w)),
                ("%t: *** %s lane CSR 0x%0h changed between decode and fire (#%0d)", $time, INSTANCE_ID, csr_addr, execute_if.data.header.uuid));
        end
    end
`endif

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] lane_tid;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_tid
        if (i == 0) begin : g_lane0
            assign lane_tid[i] = lane0_base_r;
        end else if (`IS_POW2(NUM_LANES)) begin : g_concat
            wire [`VX_CFG_XLEN-1:0] tid_field = `VX_CFG_XLEN'(i) << lane_shift_r;
            wire [`VX_CFG_XLEN-1:0] sp_field  = `VX_CFG_XLEN'(NUM_LANES - i) << STACK_LOG2;
            assign lane_tid[i] = lane_base_r | (is_sp_r ? sp_field : tid_field);
        end else begin : g_add
            assign lane_tid[i] = is_sp_r ? (lane0_base_r - (`VX_CFG_XLEN'(i) << STACK_LOG2))
                                         : (lane0_base_r + (`VX_CFG_XLEN'(i) << lane_shift_r));
        end
    end
    if (!`IS_POW2(NUM_LANES) || NUM_LANES == 1) begin : g_lane_base_unused
        `UNUSED_VAR (lane_base_r)
    end

    // Per-lane CTA thread coordinates are precomputed divide-free at dispatch
    // and read from cta_warp_ram via sched_csr_if.cta_lane (registered address →
    // 1-cycle read). Lane i maps to thread index wtid[i] within the warp.
    // The lane launch record is an overlay: a compute warp's expanded thread index
    // and a fragment warp's stamp occupy the same bits, and the launch decided which
    // one is meaningful. The dispatcher hands out the raw word; the CSR being read
    // selects the view.
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] cta_tid_x, cta_tid_y, cta_tid_z;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cta_tid
        wire [NT_WIDTH-1:0] lane_idx = (PID_BITS != 0)
            ? NT_WIDTH'(execute_if.data.header.pid * NUM_LANES + i)
            : NT_WIDTH'(i);
        wire [2:0][CTA_TID_WIDTH-1:0] tid =
            sched_csr_if.cta_lane[lane_idx][0 +: CTA_TID_LANE_BITS];
        assign cta_tid_x[i] = `VX_CFG_XLEN'(tid[0]);
        assign cta_tid_y[i] = `VX_CFG_XLEN'(tid[1]);
        assign cta_tid_z[i] = `VX_CFG_XLEN'(tid[2]);
    end

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // The fragment stamp arrived with the launch and sits in the same per-warp
    // launch RAM as the thread coordinates, so a fragment shader reads its pixel
    // straight out of a register — no window op, no memory traffic.
    //
    // One lane is one pixel and a quad owns four adjacent lanes, so the quad's
    // four lanes hold one stamp between them, striped a quarter each. A lane
    // gathers the four slices back and then keeps only its own pixel: the quad
    // origin doubled, offset by the lane's position within the quad.
    localparam FRAG_POS_BITS = `VX_RASTER_DIM_BITS - 1;
    localparam FRAG_PIX_BITS = FRAG_POS_BITS + 1;   // the quad origin doubled

    // x occupies pos[15:0] and y pos[30:16], so a pixel coordinate has 15 bits + 1.
    `STATIC_ASSERT(FRAG_PIX_BITS <= 15, ("VX_RASTER_DIM_BITS=%0d overflows the FRAG_POS packing", `VX_RASTER_DIM_BITS))

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] frag_pos, frag_pid, frag_mask, frag_zmask;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_frag
        wire [NT_WIDTH-1:0] lane_idx = (PID_BITS != 0)
            ? NT_WIDTH'(execute_if.data.header.pid * NUM_LANES + i)
            : NT_WIDTH'(i);
        // the quad's four lanes are the four with this lane's index rounded down
        wire [NT_WIDTH-1:0] quad_base = lane_idx & ~NT_WIDTH'(FRAG_QUAD_LANES - 1);

        wire [FRAG_STAMP_BITS-1:0] st;
        for (genvar s = 0; s < FRAG_QUAD_LANES; ++s) begin : g_gather
            assign st[s * FRAG_LANE_BITS +: FRAG_LANE_BITS] =
                sched_csr_if.cta_lane[quad_base + NT_WIDTH'(s)][0 +: FRAG_LANE_BITS];
        end

        // raster_stamp_t layout: {zmask[4][4], pos_x, pos_y, mask[4][4], pid}
        // (pid in the low bits), mask[p] being pixel p's sample coverage and
        // zmask[p] its samples that passed early-Z
        wire [`VX_RASTER_PID_BITS-1:0] s_pid  = st[0 +: `VX_RASTER_PID_BITS];
        wire [3:0][3:0]                s_mask = st[`VX_RASTER_PID_BITS +: 16];
        wire [FRAG_POS_BITS-1:0]       s_y    = st[`VX_RASTER_PID_BITS + 16 +: FRAG_POS_BITS];
        wire [FRAG_POS_BITS-1:0]       s_x    = st[`VX_RASTER_PID_BITS + 16 + FRAG_POS_BITS +: FRAG_POS_BITS];
    `ifdef VX_CFG_RASTER_EARLYZ_ENABLE
        wire [3:0][3:0]                s_zmask = st[`VX_RASTER_PID_BITS + 16 + 2 * FRAG_POS_BITS +: 16];
    `else
        wire [3:0][3:0]                s_zmask = s_mask;
    `endif

        // this lane's pixel within the quad: x = 2*qx + (sub & 1), y = 2*qy + (sub >> 1)
        wire [1:0]                sub = lane_idx[1:0];
        wire [FRAG_PIX_BITS-1:0]  px  = {s_x, sub[0]};
        wire [FRAG_PIX_BITS-1:0]  py  = {s_y, sub[1]};
        // A lane whose pixel the primitive misses is a HELPER: it runs so its
        // covered neighbours have a value to shuffle for derivatives, and the
        // coverage bit is what tells the shader not to export it.
        wire covered = (| s_mask[sub]);

        assign frag_pos[i] = `VX_CFG_XLEN'({covered, 15'(py), 16'(px)});
        assign frag_pid[i] = `VX_CFG_XLEN'(s_pid);
        assign frag_mask[i] = `VX_CFG_XLEN'(s_mask[sub]);
        assign frag_zmask[i] = `VX_CFG_XLEN'(s_zmask[sub]);
    end
`endif

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] lane_frag;
`ifdef VX_CFG_EXT_RASTER_ENABLE
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane_frag
        assign lane_frag[i] = (is_frag_pos_r ? frag_pos[i] : '0)
                            | (is_frag_pid_r  ? frag_pid[i]  : '0)
                            | (is_frag_mask_r ? frag_mask[i] : '0)
                            | (is_frag_zmask_r ? frag_zmask[i] : '0);
    end
`else
    assign lane_frag = '0;
    `UNUSED_VAR ({is_frag_pos_r, is_frag_pid_r, is_frag_mask_r, is_frag_zmask_r})
`endif

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] csr_read_data;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_read_data
        assign csr_read_data[i] = csr_eff_rdata
                                | (is_lane_r  ? lane_tid[i]  : '0)
                                | (is_cta_x_r ? cta_tid_x[i] : '0)
                                | (is_cta_y_r ? cta_tid_y[i] : '0)
                                | (is_cta_z_r ? cta_tid_z[i] : '0)
                                | lane_frag[i];
    end

    VX_elastic_buffer #(
        .DATAW ($bits(result_t)),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (csr_req_valid),
        .ready_in  (csr_req_ready),
        .data_in   ({execute_if.data.header, csr_read_data}),
        .data_out  (result_if.data),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready)
    );

endmodule
