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

module VX_lsu_block import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

    // Inputs
    VX_execute_if.slave     execute_in_if,

    // Outputs
    VX_result_if.master     result_if,

`ifdef PERF_ENABLE
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] perf_rd_req_fire,
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] perf_wr_req_fire,
    output wire [`VX_CFG_NUM_LSU_LANES-1:0] perf_rsp_fire,
    output wire [PERF_CTR_BITS-1:0] coalescer_misses,
`endif

`ifdef TCU_META_ENABLE
    VX_lsu_sched_if.slave   tcu_mem_if,
`endif

    output wire             sched_empty,
    output wire             store_empty,
    output wire             busy,

`ifdef VX_CFG_LMEM_ENABLE
    VX_lsu_mem_if.master    lmem_if,
`endif
    VX_mem_bus_if.master    dcache_bus_if [DCACHE_CHANNELS]
);

    typedef result_if.header_t header_t;
    typedef result_if.data_t result_t;
    typedef execute_in_if.data_t exec_data_t;

    localparam NUM_LANES    = `VX_CFG_NUM_LSU_LANES;
    localparam PID_BITS     = `CLOG2(`VX_CFG_NUM_THREADS / NUM_LANES);
    localparam LSUQ_SIZEW   = `LOG2UP(`VX_CFG_LSU_PENDING_SIZE);
    localparam REQ_ASHIFT   = `CLOG2(LSU_WORD_SIZE);
    localparam MEM_ASHIFT   = `CLOG2(`VX_CFG_MEM_BLOCK_SIZE);
    localparam MEM_ADDRW    = `VX_CFG_MEM_ADDR_WIDTH - MEM_ASHIFT;
    // Window membership is an equality on the block-address bits above the
    // window: the LMEM base is asserted aligned to the capacity, so the prefix
    // compare is exact and needs no end address -- which is not representable
    // when the window ends at the top of the address space.
`ifdef VX_CFG_LMEM_ENABLE
    localparam LMEM_BLK_LSB = `VX_CFG_LMEM_LOG_SIZE - MEM_ASHIFT;
    localparam [MEM_ADDRW-1:0] LMEM_BLK_BASE = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR) >> MEM_ASHIFT);
    `STATIC_ASSERT (MEM_ADDRW > LMEM_BLK_LSB, ("LMEM window wider than the block address space"))
`endif
`ifndef VX_CFG_EXT_A_ENABLE
    `UNUSED_VAR (core_id)
`endif

    // tag_width = header + op_type + align + pkt_addr + fence
    localparam TAG_WIDTH = $bits(header_t) + INST_LSU_BITS + (NUM_LANES * REQ_ASHIFT) + LSUQ_SIZEW + 1;
    `STATIC_ASSERT (TAG_WIDTH == LSU_CLIENT_TAG_WIDTH, ("LSU client tag width mismatch — pkg/slice out of sync"))

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES)
    ) result_rsp_if();

    VX_result_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES)
    ) result_no_rsp_if();

    // The third operand slot is read only by compare-and-swap, which needs
    // the atomic extension to exist at all.
`ifdef VX_CFG_EXT_A_ENABLE
`ifndef VX_CFG_EXT_ZACAS_ENABLE
    `UNUSED_VAR (execute_if.data.rs3_data)
`endif
`else
    `UNUSED_VAR (execute_if.data.rs3_data)
`endif

    // Register-pair atomics of a 32-bit hart (AMO64; VX_uop_amo splits them):
    //  - the AMO (a .D atomic) issues one thread per request, its 64-bit
    //    operand on the even/odd lane pair holding the thread's own lane (low
    //    word on the even lane), which the dcache coalescer fuses into one
    //    8-byte atomic and the local memory serves as one. Staying on the
    //    thread's lane pair keeps the atomic behind the thread's older accesses
    //    to the same word, which travel the same lane. Its response retires
    //    twice, the old low word into rd, then the old high word into rd+1 as
    //    the HI uop's retirement;
    //  - the CMP uop stages the rd pair here (the compare-and-swap comparand)
    //    and retires like a store;
    //  - the HI uop only reserved rd+1 and is dropped, except where its AMO's
    //    packet faulted: there it retires writing nothing.
    // On a 32-bit hart op_type LD is only ever a pair atomic: the decoder
    // refuses the RV64 load and store encodings, and AMO64 needs FLEN 32, so
    // there is no FLD.
`ifdef VX_CFG_EXT_AMO64_ENABLE
    wire req_is_pair     = execute_if.data.op_args.lsu.amo_valid
                        && (execute_if.data.op_type == INST_OP_BITS'(INST_LSU_LD));
    wire req_is_pair_cmp = execute_if.data.op_args.lsu.amo_pair && execute_if.data.op_args.lsu.is_store;
    wire req_is_pair_hi  = execute_if.data.op_args.lsu.amo_pair && ~execute_if.data.op_args.lsu.is_store;
    `STATIC_ASSERT (((NUM_LANES % 2) == 0), ("AMO64 needs even/odd LSU lane pairs"))
`else
    wire req_is_pair     = 1'b0;
    wire req_is_pair_cmp = 1'b0;
    wire req_is_pair_hi  = 1'b0;
`endif

    // Wide FP loads (vx_flw.d/.q, LSU_WIDE_ENABLE): one instruction whose
    // threads each read 2 or 4 words. The packet is served in passes of one
    // request each; a request's lanes carry XLEN-bit slots, thread-major: lane
    // l of pass j serves slot f = j * NUM_LANES + l, which is slot f % S of the
    // packet's thread f / S, S slots to a thread (16 or 8 bytes / XLENB). The
    // passes are formed at the block's input, ahead of the AGU: the input
    // packet is held while each pass goes through the AGU stages as an entry of
    // its own, carrying its pass, its lanes' mask and whether it is the
    // packet's first or last active pass. A pass without an active thread
    // before the packet's last active one sends nothing and takes a cycle.
    // Each pass's result is the part of a SIMD-wide phase its slots fill: the
    // result's packet id and the bytesel phase say which (VX_opc_unit writes
    // the registers from it), and the instruction's responses are tracked like
    // a multi-packet load's, so only its last ends it.
    wire in_is_wide, in_wide_empty, in_wide_last;
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] in_base;
`ifdef LSU_WIDE_ENABLE
    localparam WSLOTS    = 16 / XLENB;
    localparam WSEL_BITS = `CLOG2(WSLOTS);
    localparam LPID_BITS = `CLOG2(`VX_CFG_SIMD_WIDTH / NUM_LANES);
    localparam LPID_W    = `UP(LPID_BITS);
    localparam DSLOTS    = 8 / XLENB;
    localparam DSEL_BITS = `CLOG2(DSLOTS);
    // a pass entry's own fields: its lanes' mask, its pass, first and last
    localparam WIDE_W    = NUM_LANES + WSEL_BITS + 2;

    wire [WB_CNT_BITS-1:0] in_cnt = bytesel_grp(execute_in_if.data.header.bytesel);
    assign in_is_wide = (in_cnt != 0);

    // the group size: a quad (count 2) or a pair (count 1)
    wire in_q = in_cnt[1];
    wire in_d = in_cnt[0];

    reg [WSEL_BITS-1:0] in_pass_r;
    wire [NUM_LANES-1:0][3:0] in_off;
    wire [NUM_LANES-1:0] in_mask;
    wire [WSLOTS-1:0] q_used;
    wire [DSLOTS-1:0] d_used;
    wire [WSLOTS-1:0] wide_used;

    // A lane's thread is one of WSLOTS for a quad and DSLOTS for a pair,
    // picked by the pass register alone; the group size then selects among
    // the two and the lane's own thread. Each address bit is thus two small
    // muxes on registers and one select, ahead of the AGU's compressor.
    wire [`UP(DSEL_BITS)-1:0] d_pass;
    if (DSEL_BITS != 0) begin : g_d_pass
        assign d_pass = in_pass_r[`UP(DSEL_BITS)-1:0];
    end else begin : g_d_pass0
        assign d_pass = '0;
    end
    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_wide_lanes
        wire [WSLOTS-1:0][`VX_CFG_XLEN-1:0] q_base;
        wire [WSLOTS-1:0]                   q_mask;
        wire [WSLOTS-1:0][3:0]              q_off;
        wire [DSLOTS-1:0][`VX_CFG_XLEN-1:0] d_base;
        wire [DSLOTS-1:0]                   d_mask;
        wire [DSLOTS-1:0][3:0]              d_off;
        for (genvar j = 0; j < WSLOTS; ++j) begin : g_q
            assign q_base[j] = execute_in_if.data.rs1_data[(j * NUM_LANES + l) / WSLOTS];
            assign q_mask[j] = execute_in_if.data.header.tmask[(j * NUM_LANES + l) / WSLOTS];
            assign q_off[j]  = 4'(((j * NUM_LANES + l) % WSLOTS) * XLENB);
        end
        for (genvar j = 0; j < DSLOTS; ++j) begin : g_d
            assign d_base[j] = execute_in_if.data.rs1_data[(j * NUM_LANES + l) / DSLOTS];
            assign d_mask[j] = execute_in_if.data.header.tmask[(j * NUM_LANES + l) / DSLOTS];
            assign d_off[j]  = 4'(((j * NUM_LANES + l) % DSLOTS) * XLENB);
        end
        assign in_base[l] = in_q ? q_base[in_pass_r] : (in_d ? d_base[d_pass] : execute_in_if.data.rs1_data[l]);
        assign in_mask[l] = in_q ? q_mask[in_pass_r] : (in_d ? d_mask[d_pass] : execute_in_if.data.header.tmask[l]);
        assign in_off[l]  = in_q ? q_off[in_pass_r]  : (in_d ? d_off[d_pass]  : 4'd0);
    end
    // whether a pass has an active thread
    for (genvar j = 0; j < WSLOTS; ++j) begin : g_q_used
        assign q_used[j] = | execute_in_if.data.header.tmask[(j * NUM_LANES) / WSLOTS +: `MAX(NUM_LANES / WSLOTS, 1)];
    end
    for (genvar j = 0; j < DSLOTS; ++j) begin : g_d_used
        assign d_used[j] = | execute_in_if.data.header.tmask[(j * NUM_LANES) / DSLOTS +: `MAX(NUM_LANES / DSLOTS, 1)];
    end
    assign wide_used = in_q ? q_used : (in_d ? WSLOTS'(d_used) : '0);

    // the active passes before and after the current one
    wire [WSLOTS-1:0] pass_below = (WSLOTS'(1) << in_pass_r) - WSLOTS'(1);
    wire [WSLOTS-1:0] pass_above = ~(pass_below | (WSLOTS'(1) << in_pass_r));
    wire in_wide_first = ~(| (wide_used & pass_below));
    assign in_wide_empty = in_is_wide && ~wide_used[in_pass_r];
    assign in_wide_last  = ~(| (wide_used & pass_above));
    wire [WIDE_W-1:0] in_wide = {in_mask, in_pass_r, in_wide_first, in_wide_last};
`else
    assign in_is_wide    = 1'b0;
    assign in_wide_empty = 1'b0;
    assign in_wide_last  = 1'b1;
    assign in_base       = execute_in_if.data.rs1_data;
`endif

    // full address calculation — per-lane AGU (all address forms live in
    // VX_lsu_agu; this slice contains no address arithmetic). The AGU takes
    // registered stages ahead of the request's classification and the memory
    // scheduler's queue: the adder (agu_buf), then, past 32 bits, the
    // stack-window test and interleave of the registered address
    // (VX_lsu_agu_swz, swz_buf). A wide load's slots are interleaved one by
    // one, each an XLEN-bit word of its thread's stack.
    wire req_is_fence, rsp_is_fence;
    // A fence goes out on every lane at address 0, which inactive lanes'
    // register values would otherwise decide.
    wire in_is_fence = inst_lsu_is_fence(execute_in_if.data.op_type);
    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] lin_addr_in, lin_addr_agu, lin_addr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lin_addr
        VX_lsu_agu lsu_agu (
            .base     (in_base[i] & {`VX_CFG_XLEN{~in_is_fence}}),
            .stride   (execute_in_if.data.rs2_data[i]),
            .offset   (execute_in_if.data.op_args.lsu.offset),
            .pack     (execute_in_if.data.op_args.lsu.pack),
        `ifdef LSU_WIDE_ENABLE
            .slot_off (in_off[i]),
        `endif
            .lin_addr (lin_addr_in[i])
        );
    end

    VX_execute_if #(
        .NUM_LANES (NUM_LANES)
    ) execute_agu_if();

    VX_execute_if #(
        .NUM_LANES (NUM_LANES)
    ) execute_if();

    // a wide load's empty pass is skipped; the packet leaves with its last pass
    wire agu_valid_in = execute_in_if.valid && ~in_wide_empty;
    wire agu_ready_in;
    assign execute_in_if.ready = agu_ready_in && (~in_is_wide || in_wide_last);
`ifdef LSU_WIDE_ENABLE
    wire [WIDE_W-1:0] agu_wide, swz_wide;

    // the next pass, after the current one enters the AGU or is found empty
    always @(posedge clk) begin
        if (reset) begin
            in_pass_r <= '0;
        end else if (execute_in_if.valid && in_is_wide && (in_wide_empty || (agu_valid_in && agu_ready_in))) begin
            in_pass_r <= (agu_ready_in && in_wide_last) ? '0 : (in_pass_r + WSEL_BITS'(1));
        end
    end
    `RUNTIME_ASSERT(~(execute_in_if.valid && in_wide_empty && in_wide_last),
        ("%t: wide load packet without an active thread", $time))
`endif

    // Where a register-pair atomic faults in the stack window, each lane's
    // atomic check (see the misaligned atomics below) reads rs1 (an atomic's
    // AGU sum has no offset) beside the adder and rides the address stages:
    // misaligned, or a pair in the window. The fault decision then takes a
    // registered bit per lane and no compare.
`ifdef LSU_PAIR_STACK_FAULT
    localparam STK_W = NUM_LANES;
    wire [NUM_LANES-1:0] in_fault_in, in_fault_agu, in_fault;
    wire in_is_d    = (inst_lsu_wsize(execute_in_if.data.op_type) == 2'd3);
    wire in_is_pair = execute_in_if.data.op_args.lsu.amo_valid
                   && (execute_in_if.data.op_type == INST_OP_BITS'(INST_LSU_LD));
    wire [NUM_LANES-1:0] in_stack;
    if (`VX_CFG_NUM_THREADS > 1) begin : g_in_stack
        localparam WIN_BITS = `VX_CFG_XLEN - `VX_MEM_STACK_LOG2_SIZE;
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
            wire [WIN_BITS-1:0] win = execute_in_if.data.rs1_data[i][`VX_CFG_XLEN-1:`VX_MEM_STACK_LOG2_SIZE];
            assign in_stack[i] = (win >= WIN_BITS'(STACK_WINDOW_BOTTOM >> `VX_MEM_STACK_LOG2_SIZE))
                              && (win <  WIN_BITS'(STACK_WINDOW_TOP >> `VX_MEM_STACK_LOG2_SIZE));
        end
    end else begin : g_no_in_stack
        assign in_stack = '0;
    end
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_in_fault
        wire [2:0] rs1_lo = execute_in_if.data.rs1_data[i][2:0];
        assign in_fault_in[i] = (rs1_lo[1:0] != 2'b00) || (in_is_d && rs1_lo[2]) || (in_is_pair && in_stack[i]);
    end
`else
    localparam STK_W = 0;
`endif

    VX_elastic_buffer #(
    `ifdef LSU_WIDE_ENABLE
        .DATAW (WIDE_W + NUM_LANES * `VX_CFG_XLEN + $bits(exec_data_t) + STK_W),
    `else
        .DATAW (NUM_LANES * `VX_CFG_XLEN + $bits(exec_data_t) + STK_W),
    `endif
        .SIZE  (2)
    ) agu_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (agu_valid_in),
        .ready_in  (agu_ready_in),
    `ifdef LSU_WIDE_ENABLE
        .data_in   ({in_wide,  lin_addr_in,  execute_in_if.data  `ifdef LSU_PAIR_STACK_FAULT , in_fault_in `endif}),
        .data_out  ({agu_wide, lin_addr_agu, execute_agu_if.data `ifdef LSU_PAIR_STACK_FAULT , in_fault_agu `endif}),
    `else
        .data_in   ({lin_addr_in,  execute_in_if.data  `ifdef LSU_PAIR_STACK_FAULT , in_fault_in `endif}),
        .data_out  ({lin_addr_agu, execute_agu_if.data `ifdef LSU_PAIR_STACK_FAULT , in_fault_agu `endif}),
    `endif
        .valid_out (execute_agu_if.valid),
        .ready_out (execute_agu_if.ready)
    );
    `UNUSED_VAR (execute_agu_if.data.rs1_data)

    wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] full_addr_agu, full_addr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_full_addr
        VX_lsu_agu_swz lsu_agu_swz (
            .lin_addr (lin_addr_agu[i]),
            .addr     (full_addr_agu[i])
        );
    end

    // Past 32 bits the window compare and the interleave take their own stage;
    // up to 32 bits they fit behind the registered sum, and without the
    // interleave there is nothing to stage.
`ifdef VX_CFG_LSU_STACK_INTERLEAVE_ENABLE
    localparam SWZ_STAGE = (`VX_CFG_XLEN > 32);
`else
    localparam SWZ_STAGE = 0;
`endif
    VX_elastic_buffer #(
    `ifdef LSU_WIDE_ENABLE
        .DATAW (WIDE_W + 2 * NUM_LANES * `VX_CFG_XLEN + $bits(exec_data_t) + STK_W),
    `else
        .DATAW (2 * NUM_LANES * `VX_CFG_XLEN + $bits(exec_data_t) + STK_W),
    `endif
        .SIZE  (SWZ_STAGE ? 2 : 0)
    ) swz_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (execute_agu_if.valid),
        .ready_in  (execute_agu_if.ready),
    `ifdef LSU_WIDE_ENABLE
        .data_in   ({agu_wide, full_addr_agu, lin_addr_agu, execute_agu_if.data `ifdef LSU_PAIR_STACK_FAULT , in_fault_agu `endif}),
        .data_out  ({swz_wide, full_addr,     lin_addr,     execute_if.data     `ifdef LSU_PAIR_STACK_FAULT , in_fault `endif}),
    `else
        .data_in   ({full_addr_agu, lin_addr_agu, execute_agu_if.data `ifdef LSU_PAIR_STACK_FAULT , in_fault_agu `endif}),
        .data_out  ({full_addr,     lin_addr,     execute_if.data     `ifdef LSU_PAIR_STACK_FAULT , in_fault `endif}),
    `endif
        .valid_out (execute_if.valid),
        .ready_out (execute_if.ready)
    );
    `UNUSED_VAR (execute_if.data.rs1_data)

    // a pass entry of a wide load: its lanes' mask, its pass, and whether it
    // is its packet's first or last active pass
    wire req_is_wide;
    wire wide_first, wide_last;
    wire [NUM_LANES-1:0] req_tmask;
`ifdef LSU_WIDE_ENABLE
    wire [WSEL_BITS-1:0] wide_pass;
    wire [WB_CNT_BITS-1:0] req_cnt = bytesel_grp(execute_if.data.header.bytesel);
    assign req_is_wide = (req_cnt != 0);
    assign {req_tmask, wide_pass, wide_first, wide_last} = swz_wide;
`else
    assign req_is_wide = 1'b0;
    assign wide_first  = 1'b1;
    assign wide_last   = 1'b1;
    assign req_tmask   = execute_if.data.header.tmask;
    `UNUSED_VAR ({req_is_wide, wide_first, wide_last})
`endif

    // a copy, commit or wait (cp.async) goes to the block's copy engine, not
    // to the memory path; the engine reads global memory through the memory
    // path in a cycle the block sends nothing of its own
`ifdef VX_CFG_EXT_CPA_ENABLE
    wire req_is_cpa = (execute_if.data.op_type == INST_LSU_CPA);
    cpa_args_t req_cpa_args;
    assign req_cpa_args = cpa_args_t'(execute_if.data.op_args.lsu.offset);
    // a copy or commit retires as the engine takes it, through the
    // no-response buffer, as a store does
    wire req_cpa_norsp = req_is_cpa && (req_cpa_args.op != CPA_OP_WAIT);
    wire cpa_in_ready;
`else
    wire req_is_cpa = 1'b0;
`endif

    // Pair atomic: one thread per request, lowest pending lane first.
    wire [NUM_LANES-1:0] pair_pending;
    wire [NUM_LANES-1:0] pair_sel_onehot;
    wire [`UP(`CLOG2(NUM_LANES))-1:0] pair_sel;
    wire pair_first, pair_last;
`ifdef VX_CFG_EXT_AMO64_ENABLE
    function automatic logic at_most_one(input logic [NUM_LANES-1:0] mask);
        logic seen, multi;
        seen  = 1'b0;
        multi = 1'b0;
        for (integer i = 0; i < NUM_LANES; ++i) begin
            multi = multi | (seen & mask[i]);
            seen  = seen | mask[i];
        end
        return ~multi;
    endfunction

    reg [NUM_LANES-1:0] pair_issued_r;
    // whether the packet's next request is its last, known from the previous
    // one, so the request's ready does not wait on the lane selection
    reg pair_first_r, pair_last_r;
    assign pair_pending = execute_if.data.header.tmask & ~pair_issued_r;
    VX_priority_encoder #(
        .N (NUM_LANES)
    ) pair_sel_enc (
        .data_in    (pair_pending),
        .onehot_out (pair_sel_onehot),
        .index_out  (pair_sel),
        `UNUSED_PIN (valid_out)
    );
    assign pair_first = pair_first_r;
    assign pair_last  = pair_first_r ? at_most_one(execute_if.data.header.tmask) : pair_last_r;
`else
    assign pair_pending    = '0;
    assign pair_sel_onehot = '0;
    assign pair_sel        = '0;
    assign pair_first      = 1'b1;
    assign pair_last       = 1'b1;
    `UNUSED_VAR ({pair_pending, pair_sel_onehot, pair_sel})
`endif

    // The address windows are classified on the address before the stack
    // interleave, which keeps the interleave off the request's attribute
    // path. The interleave maps the stack window onto itself, so this holds
    // for every window outside it.
`ifdef VX_CFG_LSU_STACK_INTERLEAVE_ENABLE
    `STATIC_ASSERT((`VX_CFG_XLEN'(`VX_MEM_IO_END_ADDR) <= STACK_WINDOW_BOTTOM)
                || (`VX_CFG_XLEN'(`VX_MEM_IO_BASE_ADDR) >= STACK_WINDOW_TOP),
                   ("the I/O window overlaps the stack window"))
`ifdef VX_CFG_LMEM_ENABLE
    `STATIC_ASSERT((`VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR) >= STACK_WINDOW_TOP)
                || ((`VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR) + (`VX_CFG_XLEN'(1) << `VX_CFG_LMEM_LOG_SIZE)) <= STACK_WINDOW_BOTTOM),
                   ("the local memory window overlaps the stack window"))
`endif
`ifdef VX_CFG_EXT_OM_ENABLE
    `STATIC_ASSERT((`VX_CFG_XLEN'(`VX_MEM_OM_END_ADDR) <= STACK_WINDOW_BOTTOM)
                || (`VX_CFG_XLEN'(`VX_MEM_OM_BASE_ADDR) >= STACK_WINDOW_TOP),
                   ("the OM aperture overlaps the stack window"))
`endif
`endif

    // address type + AMO classification — per-lane mem_bus_attr_t
    // carried through the scheduler's USER channel and out via the
    // lsu_mem_if's per-lane req_data.user field.

`ifndef VX_CFG_EXT_A_ENABLE
    fence_op_t req_fence_op;
    assign req_fence_op = fence_op_t'(execute_if.data.op_args.lsu.amo_op);
    `UNUSED_VAR ({req_fence_op.io, req_fence_op.sys})
`endif

    mem_bus_attr_t [NUM_LANES-1:0] mem_req_attr_struct;
    wire [NUM_LANES-1:0][MEM_ATTR_WIDTH-1:0] mem_req_attr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_attr
        wire [MEM_ADDRW-1:0] block_addr = lin_addr[i][MEM_ASHIFT +: MEM_ADDRW];
        // is I/O address
        wire [MEM_ADDRW-1:0] io_addr_start = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_IO_BASE_ADDR) >> MEM_ASHIFT);
        wire [MEM_ADDRW-1:0] io_addr_end = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_IO_END_ADDR) >> MEM_ASHIFT);
        assign mem_req_attr_struct[i].is_flush  = req_is_fence;
    `ifdef VX_CFG_EXT_A_ENABLE
        assign mem_req_attr_struct[i].is_noalloc = 1'b0;
    `else
        // Without atomics no lane carries the operation field: a fence's
        // release and acquire halves cross the memory path in the noalloc and
        // io bits, which a token has no other use for, and VX_lsu_mem_path
        // moves them into the operation field.
        assign mem_req_attr_struct[i].is_noalloc = req_is_fence && req_fence_op.rel;
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        // OM fragment-export aperture.
        //
        // An aperture store is presented to the cache hierarchy as an ORDINARY IO
        // STORE: is_addr_io is asserted alongside is_addr_om. That is not a hack —
        // uncached, bypassed and posted is exactly the behaviour an export wants,
        // and it means no cache level needs to know the aperture exists. The
        // caches carry req_data.attr through verbatim without decoding it, so the
        // is_addr_om bit rides along untouched and the cluster's OM steer peels
        // the store off the L1->L2 trunk on that bit alone.
        wire [MEM_ADDRW-1:0] om_addr_start = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_OM_BASE_ADDR) >> MEM_ASHIFT);
        wire [MEM_ADDRW-1:0] om_addr_end = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_OM_END_ADDR) >> MEM_ASHIFT);
        wire lane_is_om = (block_addr >= om_addr_start) && (block_addr < om_addr_end);
        assign mem_req_attr_struct[i].is_addr_om = lane_is_om;
    `else
        wire lane_is_om = 1'b0;
        assign mem_req_attr_struct[i].is_addr_om = 1'b0;
    `endif
        wire lane_is_io = ((block_addr >= io_addr_start) && (block_addr < io_addr_end)) || lane_is_om;
    `ifdef VX_CFG_EXT_A_ENABLE
        assign mem_req_attr_struct[i].is_addr_io = lane_is_io;
    `else
        assign mem_req_attr_struct[i].is_addr_io = req_is_fence ? req_fence_op.acq : lane_is_io;
    `endif
    `ifdef VX_CFG_LMEM_ENABLE
        // is local memory address
        assign mem_req_attr_struct[i].is_addr_local =
            (block_addr[MEM_ADDRW-1:LMEM_BLK_LSB] == LMEM_BLK_BASE[MEM_ADDRW-1:LMEM_BLK_LSB]);
    `else
        assign mem_req_attr_struct[i].is_addr_local = 1'b0;
    `endif
    `ifdef VX_CFG_EXT_A_ENABLE
        amo_req_t lane_amo;
        assign lane_amo.amo_valid    = execute_if.data.op_args.lsu.amo_valid;
        // a fence's token carries its fence operation here
        assign lane_amo.amo_op       = execute_if.data.op_args.lsu.amo_op;
        // amo_unsigned distinguishes signed/unsigned AMOMIN/MAX variants
        // (decoder collapses MINU/MAXU into MIN/MAX + this bit).
    `ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
        // Without an atomic it marks a fragment load (mem_attr_is_mtx), on
        // its local lanes only: only local memory has a matrix port.
        assign lane_amo.amo_unsigned = execute_if.data.op_args.lsu.amo_unsigned
                                    && (execute_if.data.op_args.lsu.amo_valid || mem_req_attr_struct[i].is_addr_local);
    `else
        assign lane_amo.amo_unsigned = execute_if.data.op_args.lsu.amo_unsigned;
    `endif
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        // Compare-and-swap comparand. The decoder routes rd into the third
        // operand slot for it; every other atomic leaves the slot unread.
        assign lane_amo.amo_cmp      = AMO_CMP_BITS'(execute_if.data.rs3_data[i]);
    `endif
    `ifdef VX_CFG_EXT_AMO64_ENABLE
        // on every lane, whether the pair's or masked: the coalescer reads its
        // merge decision from lane 0's attribute
        assign lane_amo.amo_wide     = req_is_pair;
    `endif
        // make_hart_id(cid, wid, tid) — packed concatenation, low bits = tid,
        // the warp thread: the packet's first thread plus the lane. LR/SC
        // reservations are keyed by it, so two packets of one warp must not
        // share an id.
        assign lane_amo.hart_id      = HART_ID_WIDTH'(
            (HART_ID_WIDTH'(core_id) << (NW_BITS + NT_BITS))
          | (HART_ID_WIDTH'(execute_if.data.header.wid) << NT_BITS)
          | (HART_ID_WIDTH'(execute_if.data.header.pid) * HART_ID_WIDTH'(NUM_LANES) + HART_ID_WIDTH'(i))
        );
        assign mem_req_attr_struct[i].amo = lane_amo;
    `else
        // EXT_A disabled: tie the AMO sideband to zero so the bits don't
        // propagate as 'x under --x-assign unique.
    `ifdef VX_CFG_LMEM_MATRIX_PORT_ENABLE
        // but for a fragment load's mark on its local lanes (mem_attr_is_mtx)
        amo_req_t lane_amo;
        always @(*) begin
            lane_amo = '0;
            lane_amo.amo_unsigned = execute_if.data.op_args.lsu.amo_unsigned && mem_req_attr_struct[i].is_addr_local;
        end
        assign mem_req_attr_struct[i].amo = lane_amo;
    `else
        assign mem_req_attr_struct[i].amo = '0;
    `endif
    `endif
        assign mem_req_attr[i] = mem_req_attr_struct[i];
    end

    // The even/odd lanes a pair request occupies are the selected thread's
    // own, so each lane pair takes its operands from one of its two lanes and
    // no operand crosses lane pairs.
    localparam NUM_PAIRS = `UP(NUM_LANES / 2);
    wire [NUM_LANES-1:0] pair_lanes;
    // the selected thread is its lane pair's odd lane
    wire [NUM_PAIRS-1:0] pair_odd;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_pair_lanes
        assign pair_lanes[i] = req_is_pair && (pair_sel_onehot[i & ~1] || pair_sel_onehot[(i | 1) % NUM_LANES]);
    end
    for (genvar p = 0; p < NUM_PAIRS; ++p) begin : g_pair_odd
        assign pair_odd[p] = pair_sel_onehot[(2 * p + 1) % NUM_LANES];
    end
    // The selected thread's attribute rides both lanes of its pair, carrying
    // the staged 64-bit comparand.
    wire [NUM_PAIRS-1:0][MEM_ATTR_WIDTH-1:0] pair_attr;
`ifdef VX_CFG_EXT_AMO64_ENABLE
    // One staging entry (comparand, fault) per (issue slot within this block,
    // operand collector, packet). A warp's uops leave its collector in order
    // and the CMP..HI burst holds the slot's issue lock, so no other pair
    // atomic of the same slot and collector can land inside the burst.
    localparam BLK_BITS   = `CLOG2(`VX_CFG_NUM_LSU_BLOCKS);
    localparam STG_WBITS  = ISSUE_ISW_BITS + NUM_OPCS_BITS - BLK_BITS;
    localparam STG_ADDRW  = STG_WBITS + PID_BITS;
    localparam STG_SIZE   = 1 << STG_ADDRW;
    // the warp id's low bits are {collector, issue slot}, the slot's low bits
    // the LSU block
    `STATIC_ASSERT (((ISSUE_ISW_BITS + NUM_OPCS_BITS) <= NW_BITS) && (BLK_BITS <= ISSUE_ISW_BITS),
                    ("the staging index does not fit the warp id"))
    wire [`UP(STG_ADDRW)-1:0] stg_addr;
    if (STG_ADDRW != 0) begin : g_stg_addr
        wire [`UP(STG_WBITS)-1:0] stg_wsel;
        if (STG_WBITS != 0) begin : g_wsel
            assign stg_wsel = execute_if.data.header.wid[BLK_BITS +: STG_WBITS];
        end else begin : g_no_wsel
            assign stg_wsel = '0;
        end
        if (PID_BITS != 0) begin : g_stg_pid
            assign stg_addr = STG_ADDRW'({stg_wsel, execute_if.data.header.pid[PID_BITS-1:0]});
        end else begin : g_stg_no_pid
            assign stg_addr = STG_ADDRW'(stg_wsel);
        end
    end else begin : g_stg_addr0
        assign stg_addr = '0;
    end
    wire [NUM_PAIRS-1:0][63:0] pair_cmp;
`ifdef VX_CFG_EXT_ZACAS_ENABLE
    wire [NUM_LANES-1:0][63:0] stg_wdata;
    wire [NUM_LANES-1:0][63:0] stg_rdata;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_stg_wdata
        assign stg_wdata[i] = {execute_if.data.rs3_data[i], execute_if.data.rs2_data[i]};
    end
    VX_dp_ram #(
        .DATAW   (NUM_LANES * 64),
        .SIZE    (STG_SIZE),
        .OUT_REG (0),
        .LUTRAM  (1)
    ) pair_cmp_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (execute_if.valid && execute_if.ready && req_is_pair_cmp),
        .wren  (1'b1),
        .waddr (stg_addr),
        .wdata (stg_wdata),
        .raddr (stg_addr),
        .rdata (stg_rdata)
    );
    for (genvar p = 0; p < NUM_PAIRS; ++p) begin : g_pair_cmp
        assign pair_cmp[p] = stg_rdata[2 * p + 32'(pair_odd[p])];
    end
`else
    assign pair_cmp = '0;
    `UNUSED_VAR (pair_cmp)
`endif
    for (genvar p = 0; p < NUM_PAIRS; ++p) begin : g_pair_attr
        mem_bus_attr_t pair_attr_struct;
        always @(*) begin
            pair_attr_struct = mem_req_attr_struct[2 * p + 32'(pair_odd[p])];
        `ifdef VX_CFG_EXT_ZACAS_ENABLE
            pair_attr_struct.amo.amo_cmp = pair_cmp[p];
        `endif
        end
        assign pair_attr[p] = pair_attr_struct;
    end
`else
    assign pair_attr = '0;
`endif

    // schedule memory request

    wire                            mem_req_valid;
    wire [NUM_LANES-1:0]            mem_req_mask;
    wire                            mem_req_rw;
    wire [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] mem_req_addr;
    wire [NUM_LANES-1:0][LSU_WORD_SIZE-1:0] mem_req_byteen;
    reg  [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] mem_req_data;
    wire [TAG_WIDTH-1:0]            mem_req_tag;
    wire                            mem_req_ready;

    wire                            mem_rsp_valid;
    wire [NUM_LANES-1:0]            mem_rsp_mask;
    wire [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] mem_rsp_data;
    wire [TAG_WIDTH-1:0]            mem_rsp_tag;
    wire                            mem_rsp_sop;
    wire                            mem_rsp_eop;
    wire                            mem_rsp_ready;

    wire mem_req_fire = mem_req_valid && mem_req_ready;
    wire mem_rsp_fire = mem_rsp_valid && mem_rsp_ready;

    wire mem_rsp_sop_pkt, mem_rsp_eop_pkt;
    wire no_rsp_buf_valid, no_rsp_buf_ready;

    wire [LSUQ_SIZEW-1:0] pkt_waddr, pkt_raddr;
    // requests of the packet still being sent (its slot not yet acquired) are
    // out at memory
    wire pkt_open;

    // misaligned atomics, and register-pair atomics in the stack window

    // An atomic with an active lane whose address (rs1: an atomic's AGU sum
    // has no offset) is not aligned to the access size performs no access: its warp traps through the atomic's
    // alignment check (VX_uop_amo), and this packet and the instruction's
    // later ones retire writing nothing. The instruction's earlier packets
    // have gone to memory. A register-pair atomic's HI uop, which otherwise
    // retires with the atomic's response, retires writing nothing exactly
    // where its atomic did: the atomic records each packet's fault for it.
    wire req_fault, hi_fault;
    // A pair atomic's HI uop whose rd+1 the atomic's response has already
    // written retires writing nothing, which releases rd+1 (see the response).
    wire hi_late;
    wire hi_retire = hi_fault || hi_late;
`ifdef VX_CFG_EXT_A_ENABLE
    // a register-pair atomic in the stack window faults likewise (VX_alu_int),
    // its lanes' checks staged with the address
    wire [NUM_LANES-1:0] req_lane_mis;
`ifdef LSU_PAIR_STACK_FAULT
    assign req_lane_mis = execute_if.data.header.tmask & in_fault;
`else
    wire req_is_d = (inst_lsu_wsize(execute_if.data.op_type) == 2'd3);
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_req_lane_mis
        assign req_lane_mis[i] = execute_if.data.header.tmask[i]
                              && ((lin_addr[i][1:0] != 2'b00) || (req_is_d && lin_addr[i][2]));
    end
`endif
    reg fault_open_r;
    assign req_fault = execute_if.data.op_args.lsu.amo_valid && (fault_open_r || (| req_lane_mis));
    always @(posedge clk) begin
        if (reset) begin
            fault_open_r <= 1'b0;
        end else if (execute_if.valid && execute_if.ready) begin
            fault_open_r <= req_fault && ~execute_if.data.header.eop;
        end
    end
`ifdef VX_CFG_EXT_AMO64_ENABLE
    reg [STG_SIZE-1:0] pair_fault_r;
    always @(posedge clk) begin
        if (reset) begin
            pair_fault_r <= '0;
        end else if (execute_if.valid && execute_if.ready && req_is_pair) begin
            pair_fault_r[stg_addr] <= req_fault;
        end
    end
    assign hi_fault = req_is_pair_hi && pair_fault_r[stg_addr];
    reg [STG_SIZE-1:0] rsp_early_r;
    assign hi_late = req_is_pair_hi && execute_if.data.header.eop && rsp_early_r[stg_addr];
`else
    assign hi_fault = 1'b0;
    assign hi_late  = 1'b0;
`endif
`else
    assign req_fault = 1'b0;
    assign hi_fault  = 1'b0;
    assign hi_late   = 1'b0;
`endif

    // fence handling

    reg fence_lock;

    assign req_is_fence = inst_lsu_is_fence(execute_if.data.op_type);

    always @(posedge clk) begin
        if (reset) begin
            fence_lock <= 0;
        end else begin
            if (mem_req_fire && req_is_fence && execute_if.data.header.eop) begin
                fence_lock <= 1;
            end
            if (mem_rsp_fire && rsp_is_fence && mem_rsp_eop_pkt) begin
                fence_lock <= 0;
            end
        end
    end

    wire req_skip = req_is_fence && ~execute_if.data.header.eop;
    // A faulted packet that ends its instruction, while packets before it
    // have gone to memory, waits for their responses: they opened the packet
    // slot its end-of-packet request would have acquired, so the next
    // instruction's packet could otherwise start in a slot still counting
    // them, and the instruction's end would retire ahead of their data.
    wire fault_hold = (req_fault || hi_fault) && execute_if.data.header.eop && pkt_open;
    // retires through the no-response path without a memory request
    wire req_bypass = req_skip || req_is_pair_cmp || req_fault || hi_retire;
    wire no_rsp_buf_enable = (mem_req_rw && ~execute_if.data.header.wb) || req_bypass;
    // a pair atomic holds the packet until its last thread's request; a wide
    // load's pass entry leaves with its request
    wire req_done = ~req_is_pair || pair_last;

`ifdef VX_CFG_EXT_CPA_ENABLE
    wire cpa_in_valid = execute_if.valid
                     && req_is_cpa
                     && ~(req_cpa_norsp && ~no_rsp_buf_ready)
                     && ~fence_lock;
    wire cpa_norsp_push = cpa_in_valid && req_cpa_norsp && cpa_in_ready;
    wire cpa_ready = cpa_in_ready
                  && ~(req_cpa_norsp && ~no_rsp_buf_ready)
                  && ~fence_lock;
`else
    wire cpa_norsp_push = 1'b0;
    wire cpa_ready = 1'b0;
`endif

    assign mem_req_valid = execute_if.valid
                        && ~req_is_cpa
                        && ~req_bypass
                        && ~req_is_pair_hi
                        && ~(no_rsp_buf_enable && ~no_rsp_buf_ready)
                        && ~fence_lock;

    assign no_rsp_buf_valid = (execute_if.valid
                            && no_rsp_buf_enable
                            && (req_bypass || mem_req_ready)
                            && ~fault_hold
                            && ~fence_lock)
                           || cpa_norsp_push;

    assign execute_if.ready = req_is_cpa ? cpa_ready
                            : (((req_is_pair_hi && ~hi_retire)
                             || (((mem_req_ready && req_done) || req_bypass)
                              && ~(no_rsp_buf_enable && ~no_rsp_buf_ready)))
                            && ~fault_hold
                            && ~fence_lock);

    // A fence is sent on every lane, whatever the thread mask: the block's
    // older requests travel on all of them, and each copy only follows those
    // on its own lane.
    assign mem_req_mask = req_is_pair  ? pair_lanes
                        : req_is_fence ? {NUM_LANES{1'b1}}
                                       : req_tmask;

`ifdef VX_CFG_EXT_AMO64_ENABLE
    always @(posedge clk) begin
        if (reset) begin
            pair_issued_r <= '0;
            pair_first_r  <= 1'b1;
            pair_last_r   <= 1'b0;
        end else if (mem_req_fire && req_is_pair) begin
            pair_issued_r <= pair_last ? '0 : (pair_issued_r | pair_sel_onehot);
            pair_first_r  <= pair_last;
            pair_last_r   <= at_most_one(pair_pending & ~pair_sel_onehot);
        end
    end
`endif

    // a pair atomic's requests carry one packet's sop/eop between them
    wire req_sop = execute_if.data.header.sop && (~req_is_pair || pair_first) && (~req_is_wide || wide_first);
    wire req_eop = execute_if.data.header.eop && req_done && wide_last;
`ifdef VX_CFG_EXT_A_ENABLE
    // AMO MemReq.rw is unconditionally 0: a missing line under SC must
    // miss-and-return-failure, not write-and-succeed.
    assign mem_req_rw = execute_if.data.op_args.lsu.is_store
                     && ~execute_if.data.op_args.lsu.amo_valid;
`else
    assign mem_req_rw = execute_if.data.op_args.lsu.is_store;
`endif

    // address formatting

    wire [NUM_LANES-1:0][REQ_ASHIFT-1:0] req_align;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_addr
        localparam PAIR_LO = i & ~1;
        localparam PAIR_HI = (PAIR_LO + 1) % NUM_LANES;
        // the pair's 8-byte address
        wire [LSU_ADDR_WIDTH-2:0] pair_addr = pair_odd[i / 2] ? full_addr[PAIR_HI][`VX_CFG_MEM_ADDR_WIDTH-1:REQ_ASHIFT+1]
                                                              : full_addr[PAIR_LO][`VX_CFG_MEM_ADDR_WIDTH-1:REQ_ASHIFT+1];
        assign req_align[i] = full_addr[i][REQ_ASHIFT-1:0];
        // the even lane carries the low word, the odd lane the high word; a
        // pair that goes to memory is 8-byte aligned (a misaligned one
        // faults), so the high word's address only sets the low bit
        assign mem_req_addr[i] = pair_lanes[i] ? {pair_addr, 1'(i % 2)}
                                               : full_addr[i][`VX_CFG_MEM_ADDR_WIDTH-1:REQ_ASHIFT];
    end

    // byte enable formatting
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_byteen_w
        reg [LSU_WORD_SIZE-1:0] mem_req_byteen_w;
        always @(*) begin
            mem_req_byteen_w = '0;
            case (inst_lsu_wsize(execute_if.data.op_type))
                0: begin // 8-bit
                    mem_req_byteen_w[req_align[i]] = 1'b1;
                end
                1: begin // 16 bit
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:1], 1'b0}] = 1'b1;
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:1], 1'b1}] = 1'b1;
                end
            `ifdef VX_CFG_XLEN_64
                2: begin // 32 bit
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:2], 2'b00}] = 1'b1;
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:2], 2'b01}] = 1'b1;
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:2], 2'b10}] = 1'b1;
                    mem_req_byteen_w[{req_align[i][REQ_ASHIFT-1:2], 2'b11}] = 1'b1;
                end
            `endif
                // 3: 64 bit
                default : mem_req_byteen_w = {LSU_WORD_SIZE{1'b1}};
            endcase
        end
        assign mem_req_byteen[i] = mem_req_byteen_w;
    end

    // memory misalignment not supported! (a misaligned atomic traps instead)
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_missalign
        wire lsu_req_fire = execute_if.valid && execute_if.ready;
        `RUNTIME_ASSERT((~lsu_req_fire || ~req_tmask[i] || req_is_fence || req_fault || req_is_cpa || req_is_pair_cmp || req_is_pair_hi || (full_addr[i] % (1 << inst_lsu_wsize(execute_if.data.op_type))) == 0),
            ("%t: misaligned memory access, wid=%0d, PC=0x%0h, addr=0x%0h, wsize=%0d! (#%0d)",
                $time, execute_if.data.header.wid, to_fullPC(execute_if.data.header.PC), full_addr[i], inst_lsu_wsize(execute_if.data.op_type), execute_if.data.header.uuid))
    end

    // store data formatting
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_data
        always @(*) begin
            mem_req_data[i] = execute_if.data.rs2_data[i];
            case (req_align[i])
                1: mem_req_data[i][`VX_CFG_XLEN-1:8]  = execute_if.data.rs2_data[i][`VX_CFG_XLEN-9:0];
                2: mem_req_data[i][`VX_CFG_XLEN-1:16] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-17:0];
                3: mem_req_data[i][`VX_CFG_XLEN-1:24] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-25:0];
            `ifdef VX_CFG_XLEN_64
                4: mem_req_data[i][`VX_CFG_XLEN-1:32] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-33:0];
                5: mem_req_data[i][`VX_CFG_XLEN-1:40] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-41:0];
                6: mem_req_data[i][`VX_CFG_XLEN-1:48] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-49:0];
                7: mem_req_data[i][`VX_CFG_XLEN-1:56] = execute_if.data.rs2_data[i][`VX_CFG_XLEN-57:0];
            `endif
                default:;
            endcase
            if (pair_lanes[i]) begin
                if (pair_odd[i / 2]) begin
                    mem_req_data[i] = ((i % 2) == 0) ? execute_if.data.rs2_data[(i | 1) % NUM_LANES]
                                                     : execute_if.data.rs3_data[(i | 1) % NUM_LANES];
                end else begin
                    mem_req_data[i] = ((i % 2) == 0) ? execute_if.data.rs2_data[i & ~1]
                                                     : execute_if.data.rs3_data[i & ~1];
                end
            end
        end
    end

    // multi-packet load responses could return out-of-order.
    // we should track and flag SOP and EOP responses.
    // A pair atomic sends one request per thread, so it needs the tracking
    // even for a single packet, and its count spans every thread.
    // A wide load sends one request per pass, so it needs the tracking too,
    // its count spanning every pass of every packet.
`ifdef LSU_WIDE_ENABLE
    localparam WIDE_CTR_BITS = `CLOG2((`VX_CFG_NUM_THREADS / NUM_LANES) * WSLOTS + 1);
`ifdef VX_CFG_EXT_AMO64_ENABLE
    localparam PKT_TRACK    = 1;
    localparam PKT_CTR_BITS = `MAX(`CLOG2(`VX_CFG_NUM_THREADS + 1), WIDE_CTR_BITS);
`else
    localparam PKT_TRACK    = 1;
    localparam PKT_CTR_BITS = `MAX(PID_BITS + 1, WIDE_CTR_BITS);
`endif
`elsif VX_CFG_EXT_AMO64_ENABLE
    localparam PKT_TRACK    = 1;
    localparam PKT_CTR_BITS = `CLOG2(`VX_CFG_NUM_THREADS + 1);
`else
    localparam PKT_TRACK    = (PID_BITS != 0);
    localparam PKT_CTR_BITS = PID_BITS + 1;
`endif

    if (PKT_TRACK) begin : g_pid
        wire [`VX_CFG_LSU_PENDING_SIZE-1:0][PKT_CTR_BITS-1:0] pkt_ctr;
        wire [`VX_CFG_LSU_PENDING_SIZE-1:0] pkt_sop;
    `ifdef LSU_WIDE_ENABLE
        wire [`VX_CFG_LSU_PENDING_SIZE-1:0] pkt_fin;
    `else
        wire [`VX_CFG_LSU_PENDING_SIZE-1:0] pkt_eop;
    `endif

        wire mem_req_rd_fire     = mem_req_fire && ~mem_req_rw;
        wire mem_req_rd_sop_fire = mem_req_rd_fire && req_sop;
        wire mem_req_rd_eop_fire = mem_req_rd_fire && req_eop;
        wire mem_rsp_eop_fire    = mem_rsp_fire && mem_rsp_eop;
        wire mem_rsp_eop_pkt_fire= mem_rsp_fire && mem_rsp_eop_pkt;
        wire full;

        // The release (slot read out of the scheduler's index table) arrives
        // late: keep it off the free-slot encoder.
        VX_allocator #(
            .SIZE     (`VX_CFG_LSU_PENDING_SIZE),
            .FREE_REG (1)
        ) pkt_allocator (
            .clk        (clk),
            .reset      (reset),
            .acquire_en (mem_req_rd_eop_fire),
            .acquire_addr(pkt_waddr),
            .release_en (mem_rsp_eop_pkt_fire),
            .release_addr(pkt_raddr),
            `UNUSED_PIN (empty),
            .full       (full)
        );

        // Each slot counts on its own: the response's slot (pkt_raddr, read out
        // of the memory scheduler's index table late in the cycle) only selects
        // which counters step, never the value a counter steps from. A request
        // and a response on the same slot in one cycle cancel.
        for (genvar k = 0; k < `VX_CFG_LSU_PENDING_SIZE; ++k) begin : g_pkt
            wire is_w = (pkt_waddr == LSUQ_SIZEW'(k));
            wire is_r = (pkt_raddr == LSUQ_SIZEW'(k));
            wire inc  = mem_req_rd_fire && is_w;
            wire dec  = mem_rsp_eop_fire && is_r;
            reg [PKT_CTR_BITS-1:0] ctr_r;
            reg sop_r, eop_r;
            always @(posedge clk) begin
                if (reset) begin
                    ctr_r <= '0;
                    sop_r <= 0;
                    eop_r <= 0;
                end else begin
                    if (mem_req_rd_sop_fire && is_w) begin
                        sop_r <= 1;
                    end
                    if (mem_req_rd_eop_fire && is_w) begin
                        eop_r <= 1;
                    end
                    if (mem_rsp_fire && is_r) begin
                        sop_r <= 0;
                    end
                    if (dec && eop_r && (ctr_r == PKT_CTR_BITS'(1))) begin
                        eop_r <= 0;
                    end
                    if (inc && ~dec) begin
                        ctr_r <= ctr_r + PKT_CTR_BITS'(1);
                    end
                    if (dec && ~inc) begin
                        ctr_r <= ctr_r - PKT_CTR_BITS'(1);
                    end
                end
            end
            assign pkt_ctr[k] = ctr_r;
            assign pkt_sop[k] = sop_r;
        `ifndef LSU_WIDE_ENABLE
            assign pkt_eop[k] = eop_r;
        `else
            // Whether the slot's packet ends with its next eop response: its
            // eop request is sent and one response is left. A register that
            // follows eop_r and ctr_r, so the release reads one bit of the
            // slot instead of comparing its counter. Whether the next count is
            // one is picked from compares of the current count, so the late
            // inc and dec only select.
            `STATIC_ASSERT (PKT_CTR_BITS >= 2, ("a wide load's packet count needs 2 bits"))
            wire ctr_0 = (ctr_r == PKT_CTR_BITS'(0));
            wire ctr_1 = (ctr_r == PKT_CTR_BITS'(1));
            wire ctr_2 = (ctr_r == PKT_CTR_BITS'(2));
            wire eop_clr = dec && eop_r && ctr_1;
            wire eop_n = ~eop_clr && (eop_r || (mem_req_rd_eop_fire && is_w));
            wire one_n = (inc && ~dec) ? ctr_0 : ((dec && ~inc) ? ctr_2 : ctr_1);
            reg fin_r;
            always @(posedge clk) begin
                fin_r <= ~reset && eop_n && one_n;
            end
            assign pkt_fin[k] = fin_r;
        `endif
        end

        assign mem_rsp_sop_pkt = pkt_sop[pkt_raddr];
        assign pkt_open = (pkt_ctr[pkt_waddr] != 0);
    `ifdef LSU_WIDE_ENABLE
        assign mem_rsp_eop_pkt = mem_rsp_eop && pkt_fin[pkt_raddr];
    `else
        assign mem_rsp_eop_pkt = mem_rsp_eop && pkt_eop[pkt_raddr] && (pkt_ctr[pkt_raddr] == 1);
    `endif
        `RUNTIME_ASSERT(~(mem_req_rd_fire && full), ("allocator full!"))
        `RUNTIME_ASSERT(~(mem_req_rd_sop_fire && pkt_ctr[pkt_waddr] != 0), ("oops! broken sop request!"))
        // A slot's counter is guarded against a same-cycle request/response
        // (the two cancel); its eop and sop flags are not, so the release wins
        // and the incoming packet loses the flag that would ever complete it.
        `RUNTIME_ASSERT(~(mem_req_rd_eop_fire && mem_rsp_eop_pkt_fire && (pkt_waddr == pkt_raddr)),
            ("%t: *** pkt_eop collision on slot %0d: incoming packet loses its eop flag", $time, pkt_waddr))
        `UNUSED_VAR (mem_rsp_sop)
    end else begin : g_no_pid
        assign pkt_waddr = 0;
        assign pkt_open  = 1'b0;
        assign mem_rsp_sop_pkt = mem_rsp_sop;
        assign mem_rsp_eop_pkt = mem_rsp_eop;
        `UNUSED_VAR (pkt_raddr)
        `UNUSED_VAR ({req_sop, req_eop})
    end

    // A pair request's lanes are 8-byte aligned, so its alignment field
    // carries the thread the request serves instead.
    localparam SEL_W = `UP(`CLOG2(NUM_LANES));
    wire [NUM_LANES-1:0][REQ_ASHIFT-1:0] req_align_tag = req_is_pair ? (NUM_LANES * REQ_ASHIFT)'(pair_sel) : req_align;

    wire [NUM_LANES-1:0][MEM_ATTR_WIDTH-1:0] mem_req_attr_out;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_mem_req_attr_out
        assign mem_req_attr_out[i] = pair_lanes[i] ? pair_attr[i / 2] : mem_req_attr[i];
    end

    // A wide load's pass carries, in its result's packet id and phase, the
    // part of a phase it fills: pass j of packet p is part p * S + j of the
    // SIMD slice, of NUM_PACKETS parts to a phase.
    header_t req_hdr;
`ifdef LSU_WIDE_ENABLE
    localparam PART_W = LPID_W + WSEL_BITS;
    wire [LPID_W-1:0] req_lpid;
    if (LPID_BITS != 0) begin : g_req_lpid
        assign req_lpid = execute_if.data.header.pid[LPID_W-1:0];
    end else begin : g_req_no_lpid
        assign req_lpid = '0;
    end
    // {packet, pass}: the pass in log2(S) bits
    wire [PART_W-1:0] req_part = (req_cnt == WB_CNT_BITS'(2))
        ? ((PART_W'(req_lpid) << `CLOG2(16 / XLENB)) | PART_W'(wide_pass))
        : ((PART_W'(req_lpid) << `CLOG2(8 / XLENB))  | PART_W'(wide_pass));
    always @(*) begin
        req_hdr = execute_if.data.header;
        if (req_is_wide) begin
            if (LPID_BITS != 0) begin
                req_hdr.pid[LPID_W-1:0] = req_part[LPID_W-1:0];
            end
            req_hdr.bytesel[2 * XLENB_W + WB_CNT_BITS +: WB_PHASE_BITS] = WB_PHASE_BITS'(req_part >> LPID_BITS);
        end
    end
`else
    assign req_hdr = execute_if.data.header;
`endif

    // pack memory request tag
    assign mem_req_tag = {
        req_hdr,
        execute_if.data.op_type,
        req_align_tag,
        pkt_waddr,
        req_is_fence
    };

    VX_lsu_sched_if client_if();

`ifdef VX_CFG_EXT_CPA_ENABLE
    VX_lsu_mem_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .ADDR_WIDTH (LSU_ADDR_WIDTH),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) cpa_fill_if();
    wire cpa_busy;
    wire path_busy;
`endif
    VX_lsu_mem_path #(
        .INSTANCE_ID (INSTANCE_ID)
    ) mem_path (
        .clk              (clk),
        .reset            (reset),
    `ifdef PERF_ENABLE
        .perf_rd_req_fire (perf_rd_req_fire),
        .perf_wr_req_fire (perf_wr_req_fire),
        .perf_rsp_fire    (perf_rsp_fire),
        .coalescer_misses (coalescer_misses),
    `endif
        .client_if        (client_if),
    `ifdef TCU_META_ENABLE
        .tcu_mem_if       (tcu_mem_if),
    `endif
        .sched_empty      (sched_empty),
        .store_empty      (store_empty),
    `ifdef VX_CFG_EXT_CPA_ENABLE
        .busy             (path_busy),
    `else
        .busy             (busy),
    `endif
    `ifdef VX_CFG_LMEM_ENABLE
    `ifdef VX_CFG_EXT_CPA_ENABLE
        .cpa_fill_if      (cpa_fill_if),
    `endif
        .lmem_if          (lmem_if),
    `endif
        .dcache_bus_if    (dcache_bus_if)
    );

`ifdef VX_CFG_EXT_CPA_ENABLE
    assign busy = path_busy || cpa_busy;
`endif

`ifdef VX_CFG_EXT_CPA_ENABLE

    // The copy engine. A read's tag is the LSU tag with op_type INST_LSU_CPA
    // and the beat's pending-table entry in the header's low bits, under its
    // uuid; its response goes to the engine, never to the result path.
    localparam HDR_W      = $bits(header_t);
    localparam CPA_PIDX_W = `LOG2UP(CPA_PENDING_SIZE);
    `STATIC_ASSERT (HDR_W >= UUID_WIDTH + CPA_PIDX_W, ("LSU header too narrow for a copy tag"))

    wire                            cpa_rd_valid;
    wire [NUM_LANES-1:0]            cpa_rd_mask;
    wire [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] cpa_rd_addr;
    wire [CPA_PIDX_W-1:0]           cpa_rd_pidx;
    wire [UUID_WIDTH-1:0]           cpa_rd_uuid;
    wire                            cpa_rd_ready;

    wire                            cpa_res_valid;
    header_t                        cpa_res_hdr;
    wire [1:0]                      cpa_res_faults;
    wire                            cpa_res_ready;

    wire [HDR_W-1:0] cpa_rd_hdr = {cpa_rd_uuid, (HDR_W - UUID_WIDTH)'(cpa_rd_pidx)};
    wire [TAG_WIDTH-1:0] cpa_rd_tag = {cpa_rd_hdr, INST_LSU_BITS'(INST_LSU_CPA), (NUM_LANES * REQ_ASHIFT)'(0), LSUQ_SIZEW'(0), 1'b0};

    // a copy read is a plain global load
    wire [NUM_LANES-1:0][MEM_ATTR_WIDTH-1:0] cpa_rd_attr = '0;

    // the block's own request first; a copy read in a cycle it sends none
    assign client_if.req_valid       = mem_req_valid || cpa_rd_valid;
    assign client_if.req_data.rw     = mem_req_valid ? mem_req_rw     : 1'b0;
    assign client_if.req_data.mask   = mem_req_valid ? mem_req_mask   : cpa_rd_mask;
    assign client_if.req_data.byteen = mem_req_valid ? mem_req_byteen : {NUM_LANES{{LSU_WORD_SIZE{1'b1}}}};
    assign client_if.req_data.addr   = mem_req_valid ? mem_req_addr   : cpa_rd_addr;
    assign client_if.req_data.attr   = mem_req_valid ? mem_req_attr_out : cpa_rd_attr;
    assign client_if.req_data.data   = mem_req_data;
    assign client_if.req_data.tag    = mem_req_valid ? mem_req_tag    : cpa_rd_tag;
    assign mem_req_ready             = client_if.req_ready;
    assign cpa_rd_ready              = client_if.req_ready && ~mem_req_valid;

    wire rsp_is_cpa = (client_if.rsp_data.tag[TAG_WIDTH - HDR_W - 1 -: INST_LSU_BITS] == INST_LSU_BITS'(INST_LSU_CPA));
    wire [CPA_PIDX_W-1:0] cpa_rsp_pidx = client_if.rsp_data.tag[TAG_WIDTH - HDR_W +: CPA_PIDX_W];
    wire [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] cpa_rsp_data;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cpa_rsp_data
        assign cpa_rsp_data[i] = client_if.rsp_data.data[i][LSU_WORD_SIZE*8-1:0];
    end

    assign mem_rsp_valid             = client_if.rsp_valid && ~rsp_is_cpa;
    assign mem_rsp_mask              = client_if.rsp_data.mask;
    assign mem_rsp_data              = client_if.rsp_data.data;
    assign mem_rsp_tag               = client_if.rsp_data.tag;
    assign mem_rsp_sop               = client_if.rsp_data.sop;
    assign mem_rsp_eop               = client_if.rsp_data.eop;
    assign client_if.rsp_ready       = rsp_is_cpa || mem_rsp_ready;

    wire                            cpa_fill_valid;
    wire [NUM_LANES-1:0]            cpa_fill_mask;
    wire [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] cpa_fill_addr;
    wire [NUM_LANES-1:0][LSU_WORD_SIZE-1:0] cpa_fill_byteen;
    wire [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] cpa_fill_data;
    wire [UUID_WIDTH-1:0]           cpa_fill_uuid;

    VX_cpa_engine #(
        .INSTANCE_ID (`SFORMATF(("%s-cpa", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES),
        .HDR_WIDTH   (HDR_W),
        .PIDX_W      (CPA_PIDX_W)
    ) cpa_engine (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (cpa_in_valid),
        .in_args    (req_cpa_args),
        .in_wid     (execute_if.data.header.wid),
        .in_eop     (execute_if.data.header.eop),
        .in_tmask   (execute_if.data.header.tmask),
        .in_src     (execute_if.data.rs1_data),
        .in_dst     (execute_if.data.rs2_data),
        .in_uuid    (execute_if.data.header.uuid),
        .in_hdr     (execute_if.data.header),
        .in_ready   (cpa_in_ready),
        .res_valid  (cpa_res_valid),
        .res_hdr    (cpa_res_hdr),
        .res_faults (cpa_res_faults),
        .res_ready  (cpa_res_ready),
        .rd_valid   (cpa_rd_valid),
        .rd_mask    (cpa_rd_mask),
        .rd_addr    (cpa_rd_addr),
        .rd_pidx    (cpa_rd_pidx),
        .rd_uuid    (cpa_rd_uuid),
        .rd_ready   (cpa_rd_ready),
        .rsp_valid  (client_if.rsp_valid && rsp_is_cpa),
        .rsp_mask   (client_if.rsp_data.mask),
        .rsp_data   (cpa_rsp_data),
        .rsp_pidx   (cpa_rsp_pidx),
        .rsp_eop    (client_if.rsp_data.eop),
        .fill_valid (cpa_fill_valid),
        .fill_mask  (cpa_fill_mask),
        .fill_addr  (cpa_fill_addr),
        .fill_byteen(cpa_fill_byteen),
        .fill_data  (cpa_fill_data),
        .fill_uuid  (cpa_fill_uuid),
        .fill_ready (cpa_fill_if.req_ready),
        .busy       (cpa_busy)
    );

    // a fill is a local-memory write of the lanes' low words
    function automatic mem_bus_attr_t cpa_fill_attr();
        mem_bus_attr_t attr;
        attr = '0;
        attr.is_addr_local = 1'b1;
        return attr;
    endfunction
    wire [MEM_ATTR_WIDTH-1:0] cpa_fill_attr_s = MEM_ATTR_WIDTH'(cpa_fill_attr());
    assign cpa_fill_if.req_valid       = cpa_fill_valid;
    assign cpa_fill_if.req_data.rw     = 1'b1;
    assign cpa_fill_if.req_data.mask   = cpa_fill_mask;
    assign cpa_fill_if.req_data.addr   = cpa_fill_addr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cpa_fill
        assign cpa_fill_if.req_data.byteen[i] = LSU_WORD_SIZE'(cpa_fill_byteen[i]);
        assign cpa_fill_if.req_data.data[i]   = (LSU_WORD_SIZE*8)'(cpa_fill_data[i]);
        assign cpa_fill_if.req_data.user[i]   = cpa_fill_attr_s;
    end
    assign cpa_fill_if.req_data.tag    = {cpa_fill_uuid, (LSU_TAG_WIDTH - UUID_WIDTH)'(0)};
    `UNUSED_VAR (cpa_fill_if.rsp_valid)
    `UNUSED_VAR (cpa_fill_if.rsp_data)
    assign cpa_fill_if.rsp_ready       = 1'b0;

`else

    // Pack per-lane mem_req signals into the client_if request payload;
    // unpack the response payload into per-lane mem_rsp signals.
    assign client_if.req_valid       = mem_req_valid;
    assign client_if.req_data.rw     = mem_req_rw;
    assign client_if.req_data.mask   = mem_req_mask;
    assign client_if.req_data.byteen = mem_req_byteen;
    assign client_if.req_data.addr   = mem_req_addr;
    assign client_if.req_data.attr   = mem_req_attr_out;
    assign client_if.req_data.data   = mem_req_data;
    assign client_if.req_data.tag    = mem_req_tag;
    assign mem_req_ready             = client_if.req_ready;

    assign mem_rsp_valid             = client_if.rsp_valid;
    assign mem_rsp_mask              = client_if.rsp_data.mask;
    assign mem_rsp_data              = client_if.rsp_data.data;
    assign mem_rsp_tag               = client_if.rsp_data.tag;
    assign mem_rsp_sop               = client_if.rsp_data.sop;
    assign mem_rsp_eop               = client_if.rsp_data.eop;
    assign client_if.rsp_ready       = mem_rsp_ready;

`endif

    header_t rsp_hdr;
    wire [INST_LSU_BITS-1:0] rsp_op_type;
    wire [NUM_LANES-1:0][REQ_ASHIFT-1:0] rsp_align;
    `UNUSED_VAR (rsp_op_type)

    // unpack memory response tag
    assign {
        rsp_hdr,
        rsp_op_type,
        rsp_align,
        pkt_raddr,
        rsp_is_fence
    } = mem_rsp_tag;

    wire [SEL_W-1:0] rsp_pair_sel = SEL_W'(rsp_align);
    wire [SEL_W-1:0] rsp_pair_lo  = rsp_pair_sel & ~SEL_W'(1);

    // A pair response retires in two beats: the old low word into rd, then the
    // old high word into rd+1, which is the HI uop's retirement.
    wire rsp_is_pair;
    wire rsp_hi;
    // the instruction's last high-word beat leaves rd+1 reserved
    wire rsp_defer;
    wire rsp_buf_ready;
`ifdef VX_CFG_EXT_AMO64_ENABLE
    reg rsp_hi_r;
    assign rsp_is_pair = (rsp_op_type == INST_LSU_BITS'(INST_LSU_LD));
    assign rsp_hi = rsp_hi_r;
    always @(posedge clk) begin
        if (reset) begin
            rsp_hi_r <= 1'b0;
        end else if (mem_rsp_valid && rsp_buf_ready && rsp_is_pair) begin
            rsp_hi_r <= ~rsp_hi_r;
        end
    end
    `RUNTIME_ASSERT(~(mem_rsp_valid && rsp_is_pair) || (mem_rsp_mask[rsp_pair_lo +: 2] == 2'b11),
        ("%t: pair atomic response without both halves (mask=%b)", $time, mem_rsp_mask))

    // rd+1 is reserved by the HI uop when it issues, behind the atomic, so the
    // atomic's last high-word beat can come back first. rd+1 is released by
    // whichever of the two reaches this block last:
    //  - HI first: it marks the atomic's packet slot, which the atomic left in
    //    their staging entry and holds until that beat retires; the beat then
    //    retires as usual;
    //  - the beat first: it writes rd+1 but does not end the instruction, and
    //    marks the staging entry; HI then retires writing nothing (hi_late).
    // A later pair atomic of the entry reaches this block after HI, so each
    // mark has one owner.
    wire [`UP(STG_ADDRW)-1:0] rsp_stg_addr;
    if (STG_ADDRW != 0) begin : g_rsp_stg_addr
        wire [`UP(STG_WBITS)-1:0] stg_wsel;
        if (STG_WBITS != 0) begin : g_wsel
            assign stg_wsel = rsp_hdr.wid[BLK_BITS +: STG_WBITS];
        end else begin : g_no_wsel
            assign stg_wsel = '0;
        end
        if (PID_BITS != 0) begin : g_stg_pid
            assign rsp_stg_addr = STG_ADDRW'({stg_wsel, rsp_hdr.pid[PID_BITS-1:0]});
        end else begin : g_stg_no_pid
            assign rsp_stg_addr = STG_ADDRW'(stg_wsel);
        end
    end else begin : g_rsp_stg_addr0
        assign rsp_stg_addr = '0;
    end

    reg [STG_SIZE-1:0][LSUQ_SIZEW-1:0] stg_pkt_r;
    reg [`VX_CFG_LSU_PENDING_SIZE-1:0] hi_seen_r;
    wire hi_fire = execute_if.valid && execute_if.ready && req_is_pair_hi && execute_if.data.header.eop;
    wire hi_mark = hi_fire && ~hi_retire;
    wire [LSUQ_SIZEW-1:0] hi_slot = stg_pkt_r[stg_addr];
    wire rsp_hi_last = rsp_is_pair && rsp_hi && mem_rsp_eop_pkt;
    assign rsp_defer = rsp_hi_last && ~(hi_seen_r[pkt_raddr] || (hi_mark && (hi_slot == pkt_raddr)));
    always @(posedge clk) begin
        if (mem_req_fire && req_is_pair && req_eop) begin
            stg_pkt_r[stg_addr] <= pkt_waddr;
        end
    end
    always @(posedge clk) begin
        if (reset) begin
            hi_seen_r   <= '0;
            rsp_early_r <= '0;
        end else begin
            if (hi_mark) begin
                hi_seen_r[hi_slot] <= 1'b1;
            end
            if (hi_fire && hi_late) begin
                rsp_early_r[stg_addr] <= 1'b0;
            end
            if (mem_rsp_fire && rsp_hi_last) begin
                hi_seen_r[pkt_raddr] <= 1'b0;
                if (rsp_defer) begin
                    rsp_early_r[rsp_stg_addr] <= 1'b1;
                end
            end
        end
    end
`else
    assign rsp_is_pair = 1'b0;
    assign rsp_hi = 1'b0;
    assign rsp_defer = 1'b0;
`endif
    assign mem_rsp_ready = rsp_buf_ready && (~rsp_is_pair || rsp_hi);

    // load response formatting

    reg [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] rsp_data;

`ifdef VX_CFG_EXT_F_ENABLE
    // apply nan-boxing to flw outputs
    wire rsp_is_float = (get_reg_type(rsp_hdr.rd) == REG_TYPE_F);
`else
    wire rsp_is_float = 0;
`endif
`ifndef VX_CFG_XLEN_64
`ifndef VX_CFG_EXT_ZFHMIN_ENABLE
    `UNUSED_VAR (rsp_is_float)
`endif
`endif

    for (genvar i = 0; i < NUM_LANES; i++) begin : g_rsp_data
    `ifdef VX_CFG_XLEN_64
        wire [63:0] rsp_data64 = mem_rsp_data[i];
        wire [31:0] rsp_data32 = (rsp_align[i][2] ? mem_rsp_data[i][63:32] : mem_rsp_data[i][31:0]);
    `else
        wire [31:0] rsp_data32 = mem_rsp_data[i];
    `endif
        wire [15:0] rsp_data16 = rsp_align[i][1] ? rsp_data32[31:16] : rsp_data32[15:0];
        wire [7:0]  rsp_data8  = rsp_align[i][0] ? rsp_data16[15:8] : rsp_data16[7:0];

        always @(*) begin
            case (inst_lsu_fmt(rsp_op_type))
            LSU_FMT_B:  rsp_data[i] = `VX_CFG_XLEN'(signed'(rsp_data8));
        `ifdef VX_CFG_EXT_ZFHMIN_ENABLE
            LSU_FMT_H:  rsp_data[i] = rsp_is_float ? {{(`VX_CFG_XLEN-16){1'b1}}, rsp_data16} : `VX_CFG_XLEN'(signed'(rsp_data16));
        `else
            LSU_FMT_H:  rsp_data[i] = `VX_CFG_XLEN'(signed'(rsp_data16));
        `endif
            LSU_FMT_BU: rsp_data[i] = `VX_CFG_XLEN'(unsigned'(rsp_data8));
            LSU_FMT_HU: rsp_data[i] = `VX_CFG_XLEN'(unsigned'(rsp_data16));
        `ifdef VX_CFG_XLEN_64
            LSU_FMT_W:  rsp_data[i] = rsp_is_float ? (`VX_CFG_XLEN'(rsp_data32) | 64'hffffffff00000000) : `VX_CFG_XLEN'(signed'(rsp_data32));
            LSU_FMT_WU: rsp_data[i] = `VX_CFG_XLEN'(unsigned'(rsp_data32));
            LSU_FMT_D:  rsp_data[i] = `VX_CFG_XLEN'(signed'(rsp_data64));
        `else
            LSU_FMT_W:  rsp_data[i] = `VX_CFG_XLEN'(signed'(rsp_data32));
        `endif
            default: rsp_data[i] = 'x;
            endcase
        end
    end

    // result

    header_t rsp_hdr2;
    reg [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] rsp_data2;
    wire [RV_REGS_BITS-1:0] rsp_rd_idx = get_reg_idx(rsp_hdr.rd);
    always @(*) begin
        rsp_hdr2 = rsp_hdr;
        rsp_hdr2.tmask = mem_rsp_mask;
        rsp_hdr2.sop = mem_rsp_sop_pkt;
        rsp_hdr2.eop = mem_rsp_eop_pkt && ~rsp_defer;
        rsp_data2 = rsp_data;
        if (rsp_is_pair) begin
            rsp_hdr2.tmask = NUM_LANES'(1) << rsp_pair_sel;
            rsp_data2[rsp_pair_sel] = rsp_hi ? `VX_CFG_XLEN'(mem_rsp_data[rsp_pair_lo + 1])
                                              : `VX_CFG_XLEN'(mem_rsp_data[rsp_pair_lo]);
            if (rsp_hi && (rsp_rd_idx != 0)) begin
                rsp_hdr2.rd = make_reg_num(REG_TYPE_I, rsp_rd_idx | RV_REGS_BITS'(1));
            end
        end
    end

    VX_elastic_buffer #(
        .DATAW ($bits(result_t)),
        .SIZE  (2)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_rsp_valid),
        .ready_in  (rsp_buf_ready),
        .data_in   ({rsp_hdr2, rsp_data2}),
        .data_out  (result_rsp_if.data),
        .valid_out (result_rsp_if.valid),
        .ready_out (result_rsp_if.ready)
    );

    // a faulted atomic, or a late HI uop, retires writing nothing
    header_t no_rsp_hdr;
    always @(*) begin
        no_rsp_hdr = execute_if.data.header;
        if (req_fault || hi_retire) begin
            no_rsp_hdr.tmask = '0;
        end
    end

    VX_elastic_buffer #(
        .DATAW ($bits(header_t)),
        .SIZE  (2)
    ) no_rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (no_rsp_buf_valid),
        .ready_in  (no_rsp_buf_ready),
        .data_in   (no_rsp_hdr),
        .data_out  (result_no_rsp_if.data.header),
        .valid_out (result_no_rsp_if.valid),
        .ready_out (result_no_rsp_if.ready)
    );
    assign result_no_rsp_if.data.data = result_rsp_if.data.data; // arbiter MUX optimization

`ifdef VX_CFG_EXT_CPA_ENABLE
    // a wait's packets retire with its warp's fault bits
    result_t cpa_result;
    assign cpa_result.header = cpa_res_hdr;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_cpa_result
        assign cpa_result.data[i] = `VX_CFG_XLEN'(cpa_res_faults);
    end

    VX_stream_arb #(
        .NUM_INPUTS (3),
        .DATAW      ($bits(result_t)),
        .ARBITER    ("P"), // prioritize result_rsp_if
        .OUT_BUF    (3)
    ) rsp_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  ({cpa_res_valid, result_no_rsp_if.valid, result_rsp_if.valid}),
        .ready_in  ({cpa_res_ready, result_no_rsp_if.ready, result_rsp_if.ready}),
        .data_in   ({cpa_result, result_no_rsp_if.data, result_rsp_if.data}),
        .data_out  (result_if.data),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready),
        `UNUSED_PIN (sel_out)
    );
`else
    VX_stream_arb #(
        .NUM_INPUTS (2),
        .DATAW      ($bits(result_t)),
        .ARBITER    ("P"), // prioritize result_rsp_if
        .OUT_BUF    (3)
    ) rsp_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  ({result_no_rsp_if.valid, result_rsp_if.valid}),
        .ready_in  ({result_no_rsp_if.ready, result_rsp_if.ready}),
        .data_in   ({result_no_rsp_if.data, result_rsp_if.data}),
        .data_out  (result_if.data),
        .valid_out (result_if.valid),
        .ready_out (result_if.ready),
        `UNUSED_PIN (sel_out)
    );
`endif

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (execute_if.valid && fence_lock) begin
            `TRACE(2, ("%t: *** %s fence wait\n", $time, INSTANCE_ID))
        end
        if (mem_req_fire) begin
            if (mem_req_rw) begin
                `TRACE(2, ("%t: %s Wr Req: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b, addr=", $time, INSTANCE_ID, execute_if.data.header.wid, execute_if.data.header.cta_id, to_fullPC(execute_if.data.header.PC), mem_req_mask))
                `TRACE_ARRAY1D(2, "0x%h", full_addr, NUM_LANES)
                `TRACE(2, (", attr="))
                `TRACE_ARRAY1D(2, "%b", mem_req_attr, NUM_LANES)
                `TRACE(2, (", byteen=0x%0h, data=", mem_req_byteen))
                `TRACE_ARRAY1D(2, "0x%0h", mem_req_data, NUM_LANES)
                `TRACE(2, (", sop=%b, pid=%0d, eop=%b, tag=0x%0h (#%0d)\n", execute_if.data.header.pid, execute_if.data.header.sop, execute_if.data.header.eop, mem_req_tag, execute_if.data.header.uuid))
            end else begin
                `TRACE(2, ("%t: %s Rd Req: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b, addr=", $time, INSTANCE_ID, execute_if.data.header.wid, execute_if.data.header.cta_id, to_fullPC(execute_if.data.header.PC), mem_req_mask))
                `TRACE_ARRAY1D(2, "0x%h", full_addr, NUM_LANES)
                `TRACE(2, (", attr="))
                `TRACE_ARRAY1D(2, "%b", mem_req_attr, NUM_LANES)
                `TRACE(2, (", byteen=0x%0h, rd=%0d, pid=%0d, sop=%b, eop=%b, tag=0x%0h (#%0d)\n", mem_req_byteen, execute_if.data.header.rd, execute_if.data.header.pid, execute_if.data.header.sop, execute_if.data.header.eop, mem_req_tag, execute_if.data.header.uuid))
            end
        end
        if (mem_rsp_fire) begin
            `TRACE(2, ("%t: %s Rsp: wid=%0d, cta_id=%0d, PC=0x%0h, tmask=%b, rd=%0d, pid=%0d, sop=%b, eop=%b, data=",
                $time, INSTANCE_ID, rsp_hdr.wid, rsp_hdr.cta_id, to_fullPC(rsp_hdr.PC), mem_rsp_mask, rsp_hdr.rd, rsp_hdr.pid, mem_rsp_sop_pkt, mem_rsp_eop_pkt))
            `TRACE_ARRAY1D(2, "0x%0h", mem_rsp_data, NUM_LANES)
            `TRACE(2, (", tag=0x%0h (#%0d)\n", mem_rsp_tag, rsp_hdr.uuid))
        end
    end
`endif


`ifdef SCOPE
    `SCOPE_IO_SWITCH (1);
`ifdef DBG_SCOPE_LSU
    wire reset_negedge;
    `NEG_EDGE (reset_negedge, reset);
    `SCOPE_TAP_EX (0, 3, 4, 2, (
            1 + NUM_LANES * (`VX_CFG_XLEN + LSU_WORD_SIZE + LSU_WORD_SIZE * 8) + UUID_WIDTH + NUM_LANES * LSU_WORD_SIZE * 8 + UUID_WIDTH
        ), {
            mem_req_valid,
            mem_req_ready,
            mem_rsp_valid,
            mem_rsp_ready
        }, {
            mem_req_fire,
            mem_rsp_fire
        }, {
            mem_req_rw,
            full_addr,
            mem_req_byteen,
            mem_req_data,
            execute_if.data.header.uuid,
            rsp_data,
            rsp_hdr.uuid
        },
        reset_negedge, 1'b0,	4096
    );
`else
    `SCOPE_IO_UNUSED(0)
`endif
`endif

`ifdef CHIPSCOPE
`ifdef DBG_SCOPE_LSU
    ila_lsu ila_lsu_inst (
        .clk    (clk),
        .probe0 ({execute_if.valid, execute_if.data, execute_if.ready}),
        .probe1 ({client_if.req_valid, client_if.req_data, client_if.req_ready}),
        .probe2 ({client_if.rsp_valid, client_if.rsp_data, client_if.rsp_ready})
    );
`endif
`endif

endmodule
