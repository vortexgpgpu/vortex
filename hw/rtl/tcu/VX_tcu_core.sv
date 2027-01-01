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

module VX_tcu_core import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire          clk,
    input wire          reset,

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    input wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data,
    input wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] tbuf_rs2_data,
    input wire          tbuf_ready,
`ifdef TCU_WARP_WGMMA_ENABLE
    // WG_COMMIT: the block's barrier unit can take one; the array takes it
    input wire          commit_ready,
    output wire         commit_fire,
    output wire         setup_fire,
    // each FEDP array row's copy of the micro-op's control (tcu_row_ctrl)
    input wire [TCU_PE_M-1:0][TCU_PE_CTRL_W-1:0] pe_ctrl,
`endif
`endif

    // Metadata write port from the block's VX_tcu_agu.
`ifdef TCU_META_ENABLE
    input wire                     ext_meta_wr_en,
    input wire [NW_WIDTH-1:0]      ext_meta_wr_wid,
    input wire [4:0]               ext_meta_wr_idx,
    input wire [TCU_BLOCK_CAP-1:0] ext_meta_wr_mask,
    input wire [TCU_BLOCK_CAP-1:0][31:0] ext_meta_wr_data,
`endif

`ifdef VX_CFG_TCU_UMMA_ENABLE
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // A tensor job's K-tile metadata; warps do not issue WGMMA_SP with UMMA.
    input wire [TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta,
    input wire [TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta_hi,
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    // A tensor job's MX scales: TC_M A rows, then TC_N B columns.
    input wire [TCU_TC_M+TCU_TC_N-1:0][TCU_MX_MAX_SF-1:0][7:0] job_sf,
`endif
`endif

    // Inputs
    VX_execute_if.slave execute_if,

    // Outputs
    VX_result_if.master result_if
);

    typedef result_if.header_t header_t;

`ifdef SCOPE
    `SCOPE_IO_SWITCH (1);
    `SCOPE_IO_UNUSED (0)
`endif
    `UNUSED_SPARAM (INSTANCE_ID);

    // FEDP dot-product width in 32-bit words (doubles under FEDP2K).
    localparam FEDP_K = TCU_WG_FEDP_K;
    `STATIC_ASSERT (TCU_WG_SP_FULLK == 0 || TCU_WG_FEDP_K == 2 * TCU_TC_K,
                    ("a full-K sparse tensor-op step requires VX_CFG_TCU_FEDP2K"))

    // Latency of the configured FEDP backend. Each variant
    // asserts it against its internal stage structure.
    localparam FEDP_LATENCY = `VX_CFG_TCU_LATENCY;

    localparam PIPE_LATENCY = FEDP_LATENCY + 1;
    localparam MDATA_QUEUE_DEPTH = TCU_CORE_ADMIT_DEPTH;

    localparam LG_A_BS    = $clog2(TCU_A_BLOCK_SIZE);
    localparam LG_B_BS    = $clog2(TCU_B_BLOCK_SIZE);
    localparam OFF_W      = $clog2(TCU_BLOCK_CAP);
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam LG_WG_B_BS = $clog2(TCU_WG_B_BLOCK_SIZE);
    localparam WG_B_OFF_W = $clog2(TCU_WG_RS2_WIDTH);
`endif

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam LG_B_BS_SP = $clog2(TCU_B_BLOCK_SIZE_SP);
    wire is_sparse = (execute_if.data.op_type == INST_TCU_WMMA_SP)
              `ifdef VX_CFG_TCU_WGMMA_ENABLE
                 || (execute_if.data.op_type == INST_TCU_WGMMA_SP)
              `endif
                 ;
`endif

`ifdef VX_CFG_TCU_MX_ENABLE
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire mx_is_sparse = is_sparse;
`else
    wire mx_is_sparse = 1'b0;
`endif
    localparam FEDP_SF = TCU_MX_MAX_SF;
`else
    localparam FEDP_SF = 1;
`endif

    // The FEDP array holds TC_M x TC_N / PE_RATIO dot products, PE_M x PE_N.
    // A micro-op occupies it for PE_RATIO cycles, one output slice per cycle:
    // column slices first, so a PE keeps its A row while PE_RATIO <= TC_N.
    localparam PE_RATIO   = `VX_CFG_TCU_PE_RATIO;
    localparam PE_RATIO_N = `MIN(PE_RATIO, TCU_TC_N);
    localparam PE_RATIO_M = PE_RATIO / PE_RATIO_N;
    localparam PE_M       = TCU_TC_M / PE_RATIO_M;
    localparam PE_N       = TCU_TC_N / PE_RATIO_N;
    localparam SLICE_W    = `LOG2UP(PE_RATIO);
    localparam SLICE_M_W  = `LOG2UP(PE_RATIO_M);
    localparam SLICE_N_W  = `LOG2UP(PE_RATIO_N);
    localparam ROW_W      = `LOG2UP(TCU_TC_M);
    localparam COL_W      = `LOG2UP(TCU_TC_N);

    // the slice counters wrap at PE_RATIO by their width (SLICE_W bits)
    `STATIC_ASSERT (PE_RATIO == 1 || (1 << SLICE_W) == PE_RATIO, ("invalid parameter: slice counter width"))
    `STATIC_ASSERT (`IS_POW2(PE_RATIO) && `IS_DIVISBLE(TCU_TC_M * TCU_TC_N, PE_RATIO),
        ("invalid parameter: VX_CFG_TCU_PE_RATIO=%0d must be a power of two that divides TC_M x TC_N = %0d", PE_RATIO, TCU_TC_M * TCU_TC_N))

    // the output slice entering the array this cycle
    wire [SLICE_W-1:0] slice_idx;
    wire array_issue;
    wire [SLICE_M_W-1:0] slice_m = SLICE_M_W'(32'(slice_idx) / PE_RATIO_N);
    wire [SLICE_N_W-1:0] slice_n = SLICE_N_W'(32'(slice_idx) % PE_RATIO_N);

    // At XLEN 64 a dense MMA's fragment registers hold two 32-bit words
    // (#1098): a packed micro-op runs two passes of its PE_RATIO slices, one
    // per word of its result, and writes the two words at once. Pass p reads
    // word p of C and pairs either the m-steps (a WGMMA, and a WMMA along M:
    // word p of A, B's word k[0]) or, for a WMMA along K, the n-steps (B
    // sub-block p; A and B's word k[0], or with FEDP2K word q in K half q).
    localparam FEDP2K = TCU_FEDP2K_EN;
    wire packed_in = 1'(MTX_PACKED) && ((execute_if.data.op_type == INST_TCU_WMMA)
                `ifdef TCU_WARP_WGMMA_ENABLE
                    || (execute_if.data.op_type == INST_TCU_WGMMA)
                `endif
                    );
    wire pass_in;                 // the pass entering the array
    wire [PE_M-1:0] pass_row;     // its copy for each FEDP array row
    wire pass_bsub;               // B sub-block of a WMMA along K's pass
    // a packed WMMA's pairing: along K, else along M
    wire kpair_in = 1'(MTX_PACKED) && (execute_if.data.op_type == INST_TCU_WMMA)
                 && tcu_wmma_kpair(execute_if.data.op_args.tcu.fmt_s);
    `UNUSED_VAR ({packed_in, pass_in, pass_row, pass_bsub, kpair_in})

    // Word w of a register lane (word 0 at XLEN 32).
    function automatic logic [31:0] lane_word(input logic [`VX_CFG_XLEN-1:0] v, input logic w);
        return 32'(v >> (w ? 32 : 0));
    endfunction

    // -----------------------------------------------------------------------
    // WGMMA / WMMA abstraction layer
    // -----------------------------------------------------------------------
    // All WGMMA-vs-WMMA runtime differences are resolved here behind a
    // common interface.  Downstream code uses only these wires and never
    // references tbuf_* or is_wgmma directly.

    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] rs1_data;
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_data;
`else
    wire [TCU_BLOCK_CAP-1:0][`VX_CFG_XLEN-1:0] rs2_data;
`endif
    wire exe_ready_extra; // additional ready gating (tbuf_ready)
    // its two terms: the tile buffers' ready, the deepest input of
    // execute_if.ready, and the commit's
    wire exe_ready_deep, exe_ready_side;
    assign exe_ready_extra = exe_ready_deep && exe_ready_side;
`ifdef TCU_WARP_WGMMA_ENABLE
    wire is_wg_commit = (execute_if.data.op_type == INST_TCU_WG_COMMIT);
`endif
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] wmma_sp_meta; // the sparse metadata SRAM's block (VX_tcu_sp_meta below)
`endif

`ifdef VX_CFG_TCU_WGMMA_ENABLE
`ifdef VX_CFG_TCU_WMMA_ENABLE
    wire is_wgmma = (execute_if.data.op_type == INST_TCU_WGMMA)
              `ifdef VX_CFG_TCU_SPARSE_ENABLE
                 || (execute_if.data.op_type == INST_TCU_WGMMA_SP)
              `endif
                 ;
`else
    // Without per-warp MMAs every op is a tensor op's step.
    wire is_wgmma = 1'b1;
`endif
`ifdef TCU_WARP_WGMMA_ENABLE
    wire wg_a_smem = execute_if.data.op_args.tcu.a_from_smem;
`else
    // A tensor job's step reads A from the tile buffer (shared memory or TMEM).
    wire wg_a_smem = 1'b1;
    `RUNTIME_ASSERT (~execute_if.valid || ~is_wgmma || execute_if.data.op_args.tcu.a_from_smem,
        ("%t: *** %s WGMMA step with A from registers in a UMMA build", $time, INSTANCE_ID))
`endif

    // A/B operand mux: tile buffer (smem) or register file. The
    // RF-side rs2_data is NUM_THREADS lanes wide; the WGMMA bbuf can be
    // wider (TCU_WG_RS2_WIDTH lanes). Pad/truncate to the wgmma width on
    // the false branch so both arms match TCU_WG_RS2_WIDTH * XLEN bits.
    localparam WG_RS1_BITS = TCU_WG_A_DATA_SIZE * `VX_CFG_XLEN;
    localparam WG_RS2_BITS = TCU_WG_RS2_WIDTH * `VX_CFG_XLEN;
    wire [WG_RS1_BITS-1:0] rs1_data_rf = WG_RS1_BITS'(execute_if.data.rs1_data);
    wire [WG_RS2_BITS-1:0] rs2_data_rf = WG_RS2_BITS'(execute_if.data.rs2_data);
    assign rs1_data = (is_wgmma && wg_a_smem) ? tbuf_rs1_data : rs1_data_rf;
    assign rs2_data = is_wgmma ? tbuf_rs2_data : rs2_data_rf;

  `ifdef VX_CFG_TCU_SPARSE_ENABLE
    // Sparse metadata lives in VX_tcu_sp_meta SRAM, preloaded via TCU_LD.
  `ifdef VX_CFG_TCU_UMMA_ENABLE
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block    = is_wgmma ? job_meta : wmma_sp_meta;
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block_hi = job_meta_hi;
  `else
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block    = wmma_sp_meta;
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block_hi = '0;
  `endif
  `endif

`ifdef TCU_WARP_WGMMA_ENABLE
    // A WG_COMMIT is never a WGMMA: two independent terms, no select on is_wgmma.
    assign exe_ready_deep = ~is_wgmma || tbuf_ready;
    assign exe_ready_side = ~is_wg_commit || commit_ready;
`else
    assign exe_ready_deep = !is_wgmma || tbuf_ready;
    assign exe_ready_side = 1'b1;
`endif
`else
    // FEDP2K widens rs1_data past the RF operand; the upper half stays zero.
    assign rs1_data = $bits(rs1_data)'(execute_if.data.rs1_data);
    assign rs2_data = execute_if.data.rs2_data;
  `ifdef VX_CFG_TCU_SPARSE_ENABLE
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block    = wmma_sp_meta;
    wire [TCU_MAX_META_BLOCK_WIDTH-1:0] vld_meta_block_hi = '0;
  `endif
    assign exe_ready_deep = 1'b1;
    assign exe_ready_side = 1'b1;
`endif

    wire [3:0] step_m = execute_if.data.op_args.tcu.step_m;
    wire [3:0] step_n = execute_if.data.op_args.tcu.step_n;
    wire [3:0] step_k = execute_if.data.op_args.tcu.step_k;

    wire [4:0] fmt_s = execute_if.data.op_args.tcu.fmt_s;
    wire [4:0] fmt_d = execute_if.data.op_args.tcu.fmt_d;

    wire execute_fire = execute_if.valid && execute_if.ready;
`ifdef TCU_WARP_WGMMA_ENABLE
    wire is_wgmma_setup = is_wgmma && !execute_if.data.header.wb;
`else
    wire is_wgmma_setup = 1'b0;
`endif
    // A result slot is taken by a compute micro-op, and by a WG_COMMIT, which
    // keeps its place among the results and carries no data.
`ifdef TCU_WARP_WGMMA_ENABLE
    wire takes_result_slot = execute_if.data.header.wb || is_wg_commit;
`else
    wire takes_result_slot = execute_if.data.header.wb;
`endif
    `UNUSED_VAR (takes_result_slot)
    // The micro-op's result-slot flags (tcu_pe_sel): it takes a slot; it
    // takes one and runs two passes. From a register where the array has
    // control copies, so the slice hold adds no decode to admission.
    wire slot_in, slot_pk_in;
`ifdef TCU_WARP_WGMMA_ENABLE
    if (MTX_PACKED) begin : g_slot_sel
        assign {slot_in, slot_pk_in} = pe_ctrl[0][4:3];
    end else begin : g_slot_dec
        assign {slot_in, slot_pk_in} = {takes_result_slot, 1'b0};
    end
`else
    assign {slot_in, slot_pk_in} = 2'(tcu_pe_sel(execute_if.data.op_type, fmt_s, step_k, execute_if.data.header.wb) >> 3);
`endif
    `UNUSED_VAR ({slot_in, slot_pk_in})
    wire setup_enqueue = execute_fire && is_wgmma_setup;
    wire fedp_enqueue  = execute_fire && !is_wgmma_setup;

    // The accumulator is fp32 (int32 for integer inputs); no other fmt_d exists.
    `RUNTIME_ASSERT (~fedp_enqueue || (fmt_d == (tcu_fmt_is_int(fmt_s) ? TCU_FMT_WIDTH'(TCU_I32_ID) : TCU_FMT_WIDTH'(TCU_FP32_ID))),
        ("%t: *** %s unsupported TCU output format: fmt_s=%0d, fmt_d=%0d (fp32 only)", $time, INSTANCE_ID, fmt_s, fmt_d))

    // -----------------------------------------------------------------------
    // Sparse metadata: VX_tcu_sp_meta (for WMMA_SP) + optional tile-buffer mux
    // -----------------------------------------------------------------------

    header_t mdata_queue_in;
    always_comb begin
        mdata_queue_in = execute_if.data.header;
    end

    `UNUSED_VAR ({step_m, step_n, step_k, fmt_s, fmt_d, execute_if.data});

`ifdef VX_TCU_LD_TRACE
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // META_RD trace: logs vld_meta_block at FEDP consume time.
    // Format: META_RD,wid,step_m,step_k,wg_bank,word_lo32
    wire trc_is_sp = (execute_if.data.op_type == INST_OP_BITS'(INST_TCU_WMMA_SP))
        `ifdef VX_CFG_TCU_WGMMA_ENABLE
                  || (execute_if.data.op_type == INST_OP_BITS'(INST_TCU_WGMMA_SP))
        `endif
                  ;
    wire [3:0] trc_wg_bank = ((TCU_K_STEPS > 2) ? (step_m << 1) : step_m) | step_k;
    always @(posedge clk) begin
        if (execute_fire && trc_is_sp) begin
            $write("META_RD,%0d,%0d,%0d,%0d,0x%08h\n",
                execute_if.data.header.wid, step_m, step_k, trc_wg_bank,
                vld_meta_block[31:0]);
        end
    end
`endif
`endif

    // -----------------------------------------------------------------------
    // Pipeline control
    // -----------------------------------------------------------------------
    // The FEDP array free-runs (no freeze enable): admission reserves a slot
    // in the result landing queue, so a completing result always has a place
    // to land and no per-register enable network spans the grid.

`ifdef VX_CFG_TCU_WMMA_ENABLE
    // Landing capacity matches the header FIFO: credits bound the results
    // outstanding, so both queues share one occupancy invariant.
    localparam LANDQ_SIZE = MDATA_QUEUE_DEPTH;
`endif

    wire mdata_queue_full;

    wire result_fire = result_if.valid && result_if.ready;

    reg setup_valid_r;
    header_t setup_header_r;
    header_t mdata_queue_out;

    wire setup_result_fire = setup_valid_r && result_if.ready;
    // A non-setup result retires whenever the consumer takes one, whether it
    // comes straight off the array (fedp_done) or from the landing queue —
    // the header queue must pop in lockstep with either source.
    wire fedp_result_fire  = result_fire && !setup_valid_r;

    always @(posedge clk) begin
        if (reset) begin
            setup_valid_r <= 1'b0;
        end else begin
            if (setup_result_fire) begin
                setup_valid_r <= 1'b0;
            end
            if (setup_enqueue) begin
                setup_valid_r <= 1'b1;
                setup_header_r <= execute_if.data.header;
            end
        end
    end

    reg [PIPE_LATENCY-1:0] fedp_delay_pipe;
    always @(posedge clk) begin
        if (reset) begin
            fedp_delay_pipe <= '0;
        end else begin
            fedp_delay_pipe <= {fedp_enqueue, fedp_delay_pipe[PIPE_LATENCY-1:1]};
        end
    end

    wire fedp_done = fedp_delay_pipe[0];

    wire landq_credits_full;
`ifdef VX_CFG_TCU_WMMA_ENABLE
    VX_pending_size #(
        .SIZE (LANDQ_SIZE)
    ) landq_credits (
        .clk   (clk),
        .reset (reset),
        .incr  (execute_fire),
        .decr  (result_fire),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (landq_credits_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
`else
    // Tensor memory takes every result as it completes: nothing lands.
    assign landq_credits_full = 1'b0;
`endif

    // Admission stalls while a completed result waits on the consumer: this
    // keeps the landing queue shallow so a chained MMA never sees queueing
    // delay behind other warps' results. The credit bound stays as the hard
    // overflow guarantee for the free-running array.
    // A setup uop needs no FEDP slot but must not overwrite a setup result
    // still waiting on the consumer.
    wire setup_ready = ~is_wgmma_setup || ~setup_valid_r || result_if.ready;

    wire admit_ready = ~mdata_queue_full && ~landq_credits_full
                    && (~fedp_done || result_if.ready)
                    && exe_ready_extra;

`ifdef TCU_WARP_WGMMA_ENABLE
    // The commit's own acceptance, without the tile buffers' ready, the
    // deepest input of execute_if.ready.
    wire commit_unblocked;
    assign commit_fire = execute_if.valid && is_wg_commit && commit_ready && commit_unblocked;
    // A setup micro-op reads no tile buffer either, and takes no result
    // slot, so no slice hold applies to it.
    wire setup_unblocked;
    assign setup_fire = execute_if.valid && is_wgmma_setup && setup_unblocked && setup_ready;
    `RUNTIME_ASSERT (setup_fire == (execute_fire && is_wgmma_setup),
        ("%t: %s: setup acceptance out of step with the micro-op", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (commit_fire == (execute_fire && is_wg_commit),
        ("%t: %s: WG_COMMIT acceptance out of step with the micro-op", $time, INSTANCE_ID))
`endif

    wire mdata_push = fedp_enqueue;

    VX_fifo_queue #(
        .DATAW ($bits(header_t)),
        .DEPTH (MDATA_QUEUE_DEPTH),
        .OUT_REG (1)
    ) mdata_queue (
        .clk    (clk),
        .reset  (reset),
        .push   (mdata_push),
        .pop    (fedp_result_fire),
        .data_in(mdata_queue_in),
        .data_out(mdata_queue_out),
        `UNUSED_PIN(empty),
        `UNUSED_PIN(alm_empty),
        .full   (mdata_queue_full),
        `UNUSED_PIN(alm_full),
        `UNUSED_PIN(size)
    );

    assign result_if.data.header = setup_valid_r ? setup_header_r : mdata_queue_out;

    // -----------------------------------------------------------------------
    // Operand offset computation
    // -----------------------------------------------------------------------

    wire [OFF_W-1:0] a_off = (OFF_W'(step_m) & OFF_W'(TCU_A_SUB_BLOCKS-1)) << LG_A_BS;
    wire [OFF_W-1:0] b_off_wm;
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    assign b_off_wm = is_sparse
        ? (OFF_W'(step_n) & OFF_W'(TCU_B_SUB_BLOCKS_SP-1)) << LG_B_BS_SP
        : (OFF_W'(step_n) & OFF_W'(TCU_B_SUB_BLOCKS-1)) << LG_B_BS;
`else
    assign b_off_wm = (OFF_W'(step_n) & OFF_W'(TCU_B_SUB_BLOCKS-1)) << LG_B_BS;
`endif
    // A packed WMMA's B selects (#1098), the array's: every FEDP row reads
    // the same B words. Its word and, along K with FEDP2K, whether it reads
    // both words (tcu_pe_sel), from a register where the array has control
    // copies; its sub-block takes a WMMA along K's pass as its low bit.
    wire [2:0] b_sel_wm;
`ifdef TCU_WARP_WGMMA_ENABLE
    if (MTX_PACKED) begin : g_b_sel
        assign b_sel_wm = pe_ctrl[0][2:0];
    end else begin : g_b_sel_none
        assign b_sel_wm = '0;
    end
`else
    assign b_sel_wm = 3'(tcu_pe_sel(execute_if.data.op_type, fmt_s, step_k, 1'b0));
`endif
    wire b_w_wm    = b_sel_wm[0];
    wire b_kp2k_wm = b_sel_wm[2] && (FEDP2K != 0);
    wire [OFF_W-1:0] b_off_pk_wm = MTX_PACKED
        ? (OFF_W'(step_n | 4'(pass_bsub)) & OFF_W'(TCU_B_SUB_BLOCKS-1)) << LG_B_BS
        : b_off_wm;
    `UNUSED_VAR ({b_sel_wm, b_w_wm, b_kp2k_wm, b_off_pk_wm})
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    wire [WG_B_OFF_W-1:0] b_off_wg =
        (WG_B_OFF_W'(step_n) & WG_B_OFF_W'(TCU_WG_B_SUB_BLOCKS-1)) << LG_WG_B_BS;
`endif
`ifdef TCU_WARP_WGMMA_ENABLE
    // the array rows decode their own A selects (g_i)
    `UNUSED_VAR ({rs1_data, a_off})
`endif

`ifdef VX_CFG_TCU_MX_ENABLE
    wire [TCU_BLOCK_CAP-1:0][31:0] mx_meta_a;
    wire [TCU_BLOCK_CAP-1:0][31:0] mx_meta_b;
`endif

`ifdef TCU_META_ENABLE
    // a TCU block only executes one residue class of warps modulo NUM_TCU_BLOCKS
    VX_tcu_meta #(
        .INSTANCE_ID (INSTANCE_ID),
        .WID_STRIDE  (`VX_CFG_NUM_TCU_BLOCKS)
    ) tcu_meta (
        .clk    (clk),
        .reset  (reset),
        .wr_en  (ext_meta_wr_en),
        .wr_wid (ext_meta_wr_wid),
        .wr_idx (ext_meta_wr_idx),
        .wr_mask(ext_meta_wr_mask),
        .wr_data(ext_meta_wr_data),
        .rd_wid (execute_if.data.header.wid)
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        , .step_m   (step_m)
        , .step_k   (step_k)
        , .vld_block(wmma_sp_meta)
    `endif
    `ifdef VX_CFG_TCU_MX_ENABLE
        , .meta_a   (mx_meta_a)
        , .meta_b   (mx_meta_b)
    `endif
    );
`else
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    assign wmma_sp_meta    = '0;
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    assign mx_meta_a = '0;
    assign mx_meta_b = '0;
`endif
`endif

`ifdef VX_CFG_TCU_MX_ENABLE

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam MX_MAX_MN = `MAX(`MAX(TCU_TILE_M, TCU_TILE_N), `MAX(TCU_WG_TILE_M, TCU_WG_TILE_N));
`else
    localparam MX_MAX_MN = `MAX(TCU_TILE_M, TCU_TILE_N);
`endif
    localparam MX_IDX_W = $clog2(MX_MAX_MN);
    localparam MX_TILE_K_MAX = `MAX(TCU_TILE_K, TCU_WG_K_STEPS * TCU_WG_FEDP_K);
    localparam MX_K_IDX_W = `LOG2UP(MX_TILE_K_MAX * TCU_MAX_ELT_RATIO);
    localparam MX_SCALE_BLOCKS_MAX = mx_scale_blocks_k_words(TCU_NVFP4_ID, MX_TILE_K_MAX);
    localparam MX_SCALE_IDX_W = $clog2(MX_MAX_MN * MX_SCALE_BLOCKS_MAX);

    localparam MX_SCALE_LG2_W = `LOG2UP(MX_SCALE_IDX_W);

    // The per-row block count is a power of two, so the row offset is a shift:
    // a multiply here maps to a DSP slice per scale lookup.
    function automatic [7:0] mx_scale_at(
        input logic [TCU_BLOCK_CAP-1:0][31:0] meta,
        input logic [4:0] fmt,
        input logic [MX_SCALE_LG2_W-1:0] scale_blocks_k_lg2,
        input logic scale_blocks_k_nz,
        input logic [MX_IDX_W-1:0] mn_idx,
        input logic [MX_K_IDX_W-1:0] k_base_idx
    );
        logic [MX_SCALE_IDX_W-1:0] scale_k;
        logic [MX_SCALE_IDX_W-1:0] scale_row;
        logic [MX_SCALE_IDX_W-1:0] scale_idx;
        logic [`LOG2UP(TCU_BLOCK_CAP)-1:0] word_idx;
        logic [1:0] byte_idx;
        begin
            scale_k = MX_SCALE_IDX_W'(k_base_idx >> mx_scale_block_log2(fmt));
            scale_row = scale_blocks_k_nz ? (MX_SCALE_IDX_W'(mn_idx) << scale_blocks_k_lg2) : '0;
            scale_idx = scale_row + scale_k;
            word_idx = `LOG2UP(TCU_BLOCK_CAP)'(scale_idx >> 2);
            byte_idx = scale_idx[1:0];
            mx_scale_at = meta[word_idx][byte_idx * 8 +: 8];
        end
    endfunction

    wire [TCU_TC_M-1:0][FEDP_SF-1:0][7:0] mx_sf_a;
    wire [TCU_TC_N-1:0][FEDP_SF-1:0][7:0] mx_sf_b;
`ifdef VX_CFG_TCU_UMMA_ENABLE
    // Per-format constants are tabulated: computed from fmt_s at run time they
    // build dividers (a 187-level path in an every-format UMMA build).
    localparam MX_NFMT = 1 << TCU_FMT_WIDTH;
    function automatic logic [MX_NFMT-1:0][MX_SCALE_LG2_W-1:0] mx_lg2_table(input int unsigned tile_k_words);
        logic [MX_NFMT-1:0][MX_SCALE_LG2_W-1:0] t;
        for (int f = 0; f < MX_NFMT; ++f) begin
            t[f] = MX_SCALE_LG2_W'(mx_scale_blocks_k_lg2(TCU_FMT_WIDTH'(f), tile_k_words));
        end
        return t;
    endfunction
    function automatic logic [MX_NFMT-1:0][3:0] mx_epw_table();
        logic [MX_NFMT-1:0][3:0] t;
        for (int f = 0; f < MX_NFMT; ++f) begin
            automatic int unsigned w = tcu_fmt_width(TCU_FMT_WIDTH'(f));
            t[f] = (w != 0) ? 4'(32 / w) : 4'd0;
        end
        return t;
    endfunction
    localparam logic [MX_NFMT-1:0][3:0] MX_EPW = mx_epw_table();
    localparam logic [MX_NFMT-1:0][MX_SCALE_LG2_W-1:0] MX_LG2_TILE = mx_lg2_table(TCU_TILE_K);
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam logic [MX_NFMT-1:0][MX_SCALE_LG2_W-1:0] MX_LG2_WG = mx_lg2_table(TCU_WG_K_STEPS * TCU_WG_FEDP_K);
`endif

    wire [3:0] mx_elems_per_word = MX_EPW[fmt_s];
`else
    wire [3:0] mx_elems_per_word = 4'(32 / tcu_fmt_width(fmt_s));
`endif
    `STATIC_ASSERT ((TCU_TILE_K & (TCU_TILE_K - 1)) == 0, ("the MX scale row shift needs a power-of-two TCU_TILE_K"))
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    `STATIC_ASSERT ((TCU_WG_K_STEPS * TCU_WG_FEDP_K & (TCU_WG_K_STEPS * TCU_WG_FEDP_K - 1)) == 0, ("the MX scale row shift needs a power-of-two WGMMA K"))
`endif
`ifdef VX_CFG_TCU_UMMA_ENABLE
    wire [MX_SCALE_LG2_W-1:0] mx_blocks_k_lg2 =
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        is_wgmma ? MX_LG2_WG[fmt_s] : MX_LG2_TILE[fmt_s];
    `else
        MX_LG2_TILE[fmt_s];
    `endif
`else
    wire [MX_SCALE_LG2_W-1:0] mx_blocks_k_lg2 =
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        is_wgmma ? MX_SCALE_LG2_W'(mx_scale_blocks_k_lg2(fmt_s, TCU_WG_K_STEPS * TCU_WG_FEDP_K))
                 : MX_SCALE_LG2_W'(mx_scale_blocks_k_lg2(fmt_s, TCU_TILE_K));
    `else
        MX_SCALE_LG2_W'(mx_scale_blocks_k_lg2(fmt_s, TCU_TILE_K));
    `endif
`endif
    wire mx_blocks_k_nz = (tcu_fmt_width(fmt_s) != 0);
    wire [MX_K_IDX_W:0] mx_uop_k_words =
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        is_wgmma ? (MX_K_IDX_W+1)'(TCU_WG_FEDP_K) : (MX_K_IDX_W+1)'(TCU_TC_K);
    `else
        (MX_K_IDX_W+1)'(TCU_TC_K);
    `endif
    wire [MX_K_IDX_W:0] mx_uop_k_elems = (MX_K_IDX_W+1)'(
        mx_uop_k_words * (MX_K_IDX_W+1)'(mx_elems_per_word)
        * (MX_K_IDX_W+1)'(mx_is_sparse ? 2 : 1));
    wire [MX_K_IDX_W:0] mx_fedp_k_elems = (MX_K_IDX_W+1)'(
        (MX_K_IDX_W+1)'(FEDP_K) * (MX_K_IDX_W+1)'(mx_elems_per_word)
        * (MX_K_IDX_W+1)'(mx_is_sparse ? 2 : 1));
    wire [MX_K_IDX_W-1:0] mx_k_base_idx = MX_K_IDX_W'(step_k * mx_uop_k_elems);
    // a pass along M is m-step step_m + pass (step_m even); a block-scaled
    // format never pairs along K
    wire [3:0] mx_step_m = step_m | 4'(pass_in && !kpair_in);
    `UNUSED_VAR (mx_step_m)

    for (genvar i = 0; i < TCU_TC_M; ++i) begin : g_mx_sf_a_i
        wire [MX_IDX_W-1:0] mx_a_idx = MX_IDX_W'(mx_step_m) * MX_IDX_W'(TCU_TC_M) + MX_IDX_W'(i);
        for (genvar s = 0; s < FEDP_SF; ++s) begin : g_s
            wire [MX_K_IDX_W-1:0] mx_k_idx = mx_k_base_idx + MX_K_IDX_W'((s * mx_fedp_k_elems) / FEDP_SF);
        `ifdef VX_CFG_TCU_UMMA_ENABLE
            // Warps issue no WGMMA with UMMA: a WGMMA step is a tensor job's.
            assign mx_sf_a[i][s] = is_wgmma ? job_sf[i][s]
                                 : mx_scale_at(mx_meta_a, fmt_s, mx_blocks_k_lg2, mx_blocks_k_nz, mx_a_idx, mx_k_idx);
        `else
            assign mx_sf_a[i][s] = mx_scale_at(mx_meta_a, fmt_s, mx_blocks_k_lg2, mx_blocks_k_nz, mx_a_idx, mx_k_idx);
        `endif
        end
    end

    for (genvar j = 0; j < TCU_TC_N; ++j) begin : g_mx_sf_b_j
        wire [MX_IDX_W-1:0] mx_b_idx = MX_IDX_W'(step_n) * MX_IDX_W'(TCU_TC_N) + MX_IDX_W'(j);
        for (genvar s = 0; s < FEDP_SF; ++s) begin : g_s
            wire [MX_K_IDX_W-1:0] mx_k_idx = mx_k_base_idx + MX_K_IDX_W'((s * mx_fedp_k_elems) / FEDP_SF);
        `ifdef VX_CFG_TCU_UMMA_ENABLE
            assign mx_sf_b[j][s] = is_wgmma ? job_sf[TCU_TC_M + j][s]
                                 : mx_scale_at(mx_meta_b, fmt_s, mx_blocks_k_lg2, mx_blocks_k_nz, mx_b_idx, mx_k_idx);
        `else
            assign mx_sf_b[j][s] = mx_scale_at(mx_meta_b, fmt_s, mx_blocks_k_lg2, mx_blocks_k_nz, mx_b_idx, mx_k_idx);
        `endif
        end
    end
`endif

    // -----------------------------------------------------------------------
    // FEDP grid: PE_M × PE_N compute elements
    // -----------------------------------------------------------------------

    wire [TCU_TC_M-1:0][TCU_TC_N-1:0][31:0] d_val;
    wire [PE_M-1:0][PE_N-1:0][31:0] d_pe;

    // The array free-runs, but only the PIPE_LATENCY cycles after a slice
    // enters it carry a result anyone reads (fedp_done / slice_done), so with
    // clock gating it is clocked only then and holds its state otherwise.
`ifdef VX_CFG_CLOCK_GATING_ENABLE
    wire fedp_clk;
    VX_pipe_clockgate #(
        .DEPTH (PIPE_LATENCY)
    ) fedp_cg (
        .clk_in   (clk),
        .reset    (reset),
        .enable   (1'b1),
        .valid_in (array_issue),
        .clk_out  (fedp_clk)
    );
`else
    `UNUSED_VAR (array_issue)
`endif

`ifdef TCU_WARP_WGMMA_ENABLE
    `STATIC_ASSERT (TCU_PE_M == PE_M, ("invalid parameter"))
`endif

    for (genvar i = 0; i < PE_M; ++i) begin : g_i
        // The row's operand selects. A warp-issued WGMMA build decodes them
        // from the row's own copy of the micro-op's control, which only this
        // row's FEDPs read.
    `ifdef TCU_WARP_WGMMA_ENABLE
        wire [INST_OP_BITS-1:0] r_op_type;
        op_args_t r_op_args;
        assign {r_op_type, r_op_args} = pe_ctrl[i][TCU_PE_CTRL_W-1 -: (INST_OP_BITS + INST_ARGS_BITS)];
        `UNUSED_VAR ({r_op_type, r_op_args})
        // the row's packed word selects, decoded ahead of its control copy
        wire [2:0] r_sel;
        if (MTX_PACKED) begin : g_r_sel
            assign r_sel = pe_ctrl[i][2:0];
            `UNUSED_VAR (pe_ctrl[i][TCU_PE_SEL_W-1:3])
        end else begin : g_r_sel_none
            assign r_sel = '0;
        end
    `ifdef VX_CFG_TCU_WMMA_ENABLE
        wire r_is_wgmma = (r_op_type == INST_TCU_WGMMA)
                      `ifdef VX_CFG_TCU_SPARSE_ENABLE
                         || (r_op_type == INST_TCU_WGMMA_SP)
                      `endif
                         ;
    `else
        wire r_is_wgmma = 1'b1;
    `endif
        wire r_wg_a_smem = r_op_args.tcu.a_from_smem;
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        wire r_is_sparse = (r_op_type == INST_TCU_WMMA_SP) || (r_op_type == INST_TCU_WGMMA_SP);
    `endif
        wire [3:0] r_step_m = r_op_args.tcu.step_m;
        wire [3:0] r_step_n = r_op_args.tcu.step_n;
        wire [4:0] r_fmt_s  = r_op_args.tcu.fmt_s;
        wire [4:0] r_fmt_d  = r_op_args.tcu.fmt_d;
        // A's shared-memory words are read only under a WGMMA from shared
        // memory: the row's A selects read the tile buffer directly
        wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] r_rs1_data = tbuf_rs1_data;
        wire [OFF_W-1:0] r_a_off = (OFF_W'(r_step_m) & OFF_W'(TCU_A_SUB_BLOCKS-1)) << LG_A_BS;
        `RUNTIME_ASSERT (~execute_if.valid || (pe_ctrl[i] == tcu_row_ctrl(execute_if.data.op_type, execute_if.data.op_args, execute_if.data.header.wb)),
            ("%t: *** %s FEDP row %0d control copy differs from the micro-op's", $time, INSTANCE_ID, i))
    `else
        wire [2:0] r_sel = 3'(tcu_pe_sel(execute_if.data.op_type, fmt_s, step_k, 1'b0));
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        wire r_is_wgmma  = is_wgmma;
        wire r_wg_a_smem = wg_a_smem;
    `endif
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        wire r_is_sparse = is_sparse;
    `endif
        wire [3:0] r_step_m = step_m;
        wire [3:0] r_step_n = step_n;
        wire [4:0] r_fmt_s  = fmt_s;
        wire [4:0] r_fmt_d  = fmt_d;
        wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] r_rs1_data = rs1_data;
        wire [OFF_W-1:0] r_a_off    = a_off;
    `endif
        // The row's packed word selects (XLEN 64; all zero at XLEN 32): pass
        // r_pass reads C word r_pass; a WGMMA's A word r_pass; a WMMA along M
        // A word r_pass and B word k[0]; a WMMA along K B sub-block r_pass and
        // A and B word k[0], or with FEDP2K word q in K half q.
        // The selects come decoded (tcu_pe_sel) from registers: the row's
        // control copy and pass.
        wire r_pass  = pass_row[i];
        wire r_kpair = r_sel[2];
        wire r_kp2k  = r_kpair && (FEDP2K != 0);
        wire r_a_w   = r_kpair ? r_sel[1] : r_pass;
        `UNUSED_VAR (r_sel[0]) // B's word: the array's (b_w_wm)
        // B's selects are the array's, not the row's: every row reads the
        // same B words, so one select serves all of them. At XLEN 64 a dense
        // B operand's sub-block takes a WMMA along K's pass as its low bit
        // (step_n is even there), from a register.
        wire r_b_w   = b_w_wm;
        wire [OFF_W-1:0] r_b_off_wm = b_off_pk_wm;
        `UNUSED_VAR (r_kp2k)
    `ifdef VX_CFG_TCU_SPARSE_ENABLE
        // The row's candidate selects, shared by its FEDPs (all columns).
        wire [TCU_TC_K-1:0][7:0][5:0] sp_sel, sp_sel_hi;
        VX_tcu_sp_sel #(
            .ROW_IDX    (i),
            .ROW_STRIDE (PE_M),
            .ROW_SELS   (PE_RATIO_M)
        ) tcu_sp_sel (
            .row_sel  (slice_m),
            .fmt_s    (r_fmt_s),
            .vld_mask (vld_meta_block),
            .sel      (sp_sel)
        );
    `ifdef TCU_SP_FULLK
        begin : g_sp_sel_hi
            VX_tcu_sp_sel #(
                .ROW_IDX    (i),
                .ROW_STRIDE (PE_M),
                .ROW_SELS   (PE_RATIO_M)
            ) tcu_sp_sel_hi (
                .row_sel  (slice_m),
                .fmt_s    (r_fmt_s),
                .vld_mask (vld_meta_block_hi),
                .sel      (sp_sel_hi)
            );
        end
    `else
        assign sp_sel_hi = '0;
        `UNUSED_VAR (sp_sel_hi)
        `UNUSED_VAR (vld_meta_block_hi)
    `endif
    `endif
        for (genvar j = 0; j < PE_N; ++j) begin : g_j
            // the output element (row_i, col_j) this PE computes this cycle
            wire [ROW_W-1:0] row_i = ROW_W'(i) + ROW_W'(PE_M) * ROW_W'(slice_m);
            wire [COL_W-1:0] col_j = COL_W'(j) + COL_W'(PE_N) * COL_W'(slice_n);
            `UNUSED_VAR ({row_i, col_j})
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            wire [FEDP_K-1:0][31:0] a_row, b_col_dense;
            wire [TCU_TC_K-1:0][31:0] b_col_1, b_col_2;
        `else
            wire [FEDP_K-1:0][31:0] a_row, b_col;
        `endif
        `ifdef VX_CFG_TCU_MX_ENABLE
            wire [FEDP_SF-1:0][7:0] sf_a = mx_sf_a[row_i];
            wire [FEDP_SF-1:0][7:0] sf_b = mx_sf_b[col_j];
        `endif
            for (genvar k_idx = 0; k_idx < FEDP_K; ++k_idx) begin : g_slice_assign
            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                wire [31:0] wg_b_idx = 32'(col_j) * TCU_WG_FEDP_K + k_idx;
            `endif
                if (k_idx < TCU_TC_K) begin : g_lo
                `ifdef VX_CFG_TCU_WGMMA_ENABLE
                    wire [31:0] a_wgmma_smem = lane_word(r_rs1_data[row_i * TCU_WG_FEDP_K + k_idx], r_pass);
                    wire [31:0] a_wgmma_reg  = lane_word(execute_if.data.rs1_data[row_i * TCU_TC_K + k_idx], r_pass);
                    assign a_row[k_idx] = r_is_wgmma
                        ? (r_wg_a_smem ? a_wgmma_smem : a_wgmma_reg)
                        : lane_word(execute_if.data.rs1_data[r_a_off + row_i * TCU_TC_K + k_idx], r_a_w);
                `else
                    assign a_row[k_idx] = lane_word(r_rs1_data[r_a_off + row_i * TCU_TC_K + k_idx], r_a_w);
                `endif
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                    assign b_col_dense[k_idx] =
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                        is_wgmma ? 32'(rs2_data[int'(b_off_wg) + wg_b_idx]) :
                    `endif
                        lane_word(rs2_data[r_b_off_wm + col_j * TCU_TC_K + k_idx], r_b_w);
                `else
                    assign b_col[k_idx] =
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                        is_wgmma ? 32'(rs2_data[int'(b_off_wg) + wg_b_idx]) :
                    `endif
                        lane_word(rs2_data[r_b_off_wm + col_j * TCU_TC_K + k_idx], r_b_w);
                `endif
                end else begin : g_hi
                    // a WMMA along K with FEDP2K: k-step 2k'+1 from word 1
                    wire [31:0] a_wmma_hi = r_kp2k ? lane_word(execute_if.data.rs1_data[r_a_off + row_i * TCU_TC_K + (k_idx - TCU_TC_K)], 1'b1) : 32'b0;
                    wire [31:0] b_wmma_hi = b_kp2k_wm ? lane_word(rs2_data[r_b_off_wm + col_j * TCU_TC_K + (k_idx - TCU_TC_K)], 1'b1) : 32'b0;
                `ifdef VX_CFG_TCU_WGMMA_ENABLE
                    wire [31:0] a_wgmma_smem = lane_word(r_rs1_data[row_i * TCU_WG_FEDP_K + k_idx], r_pass);
                    wire [31:0] a_wgmma_reg =
                    `ifdef VX_CFG_TCU_FEDP2K
                        `ifdef VX_CFG_TCU_SPARSE_ENABLE
                            r_is_sparse ? 32'b0 :
                        `endif
                        lane_word(execute_if.data.rs2_data[row_i * TCU_TC_K + (k_idx - TCU_TC_K)], r_pass);
                    `else
                        32'b0;
                    `endif
                    assign a_row[k_idx] = (r_is_wgmma
                        `ifdef VX_CFG_TCU_SPARSE_ENABLE
                            && (!r_is_sparse || (TCU_WG_SP_FULLK != 0))
                        `endif
                        ) ? (r_wg_a_smem ? a_wgmma_smem : a_wgmma_reg) : a_wmma_hi;
                `else
                    assign a_row[k_idx] = a_wmma_hi;
                `endif
                `ifdef VX_CFG_TCU_SPARSE_ENABLE
                    assign b_col_dense[k_idx] =
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                        (is_wgmma && !is_sparse) ? 32'(rs2_data[int'(b_off_wg) + wg_b_idx]) :
                    `endif
                        b_wmma_hi;
                `else
                    assign b_col[k_idx] =
                    `ifdef VX_CFG_TCU_WGMMA_ENABLE
                        is_wgmma ? 32'(rs2_data[int'(b_off_wg) + wg_b_idx]) :
                    `endif
                        b_wmma_hi;
                `endif
                end
            end

        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            for (genvar k_idx = 0; k_idx < TCU_TC_K; ++k_idx) begin : g_sparse_slice_assign
                wire [COL_W-1:0] col_j_sp = SYM_SPARSE ? (col_j % COL_W'(`MAX(TCU_TC_N / 2, 1))) : col_j;
                // rs2_data sparse-pair layout differs by op:
                //   WGMMA_SP: source is tbuf (shared mem), K-major, all columns →
                //     idx = k_idx*(TC_N*2) + j*2 + lane
                //   WMMA_SP : source is the register file, J-major, folded to
                //     column pairs when SYM_SPARSE →
                //     idx = col_j_sp*(TC_K*2) + k_idx*2 + lane
                // The two layouts are incompatible; separate formulas are required.
            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                wire [31:0] b_col_1_wg = 32'(rs2_data[k_idx * TCU_TC_N * 2 + col_j * 2]);
                wire [31:0] b_col_2_wg = 32'(rs2_data[k_idx * TCU_TC_N * 2 + col_j * 2 + 1]);
                wire [31:0] b_col_1_wm = 32'(rs2_data[b_off_wm + col_j_sp * TCU_TC_K * 2 + k_idx * 2]);
                wire [31:0] b_col_2_wm = 32'(rs2_data[b_off_wm + col_j_sp * TCU_TC_K * 2 + k_idx * 2 + 1]);
                assign b_col_1[k_idx] = is_wgmma ? b_col_1_wg : b_col_1_wm;
                assign b_col_2[k_idx] = is_wgmma ? b_col_2_wg : b_col_2_wm;
            `else
                assign b_col_1[k_idx] = 32'(rs2_data[b_off_wm + col_j_sp * TCU_TC_K * 2 + k_idx * 2]);
                assign b_col_2[k_idx] = 32'(rs2_data[b_off_wm + col_j_sp * TCU_TC_K * 2 + k_idx * 2 + 1]);
            `endif
            end
        `endif

            wire [31:0] c_val = lane_word(execute_if.data.rs3_data[row_i * TCU_TC_N + col_j], r_pass);

        `ifdef TCU_SP_FULLK
            // A full-K sparse step: the upper FEDP half selects its B candidates
            // from the second K-word group with the upper half-K metadata.
            wire [TCU_TC_K-1:0][31:0] b_col_1_hi, b_col_2_hi;
            for (genvar k_idx = 0; k_idx < TCU_TC_K; ++k_idx) begin : g_hi_slice
                assign b_col_1_hi[k_idx] = 32'(rs2_data[(TCU_TC_K + k_idx) * TCU_TC_N * 2 + col_j * 2]);
                assign b_col_2_hi[k_idx] = 32'(rs2_data[(TCU_TC_K + k_idx) * TCU_TC_N * 2 + col_j * 2 + 1]);
            end
        `endif

            VX_tcu_pe #(
                .INSTANCE_ID  (INSTANCE_ID),
                .FEDP_K       (FEDP_K),
                .FEDP_LATENCY (FEDP_LATENCY),
                .FEDP_SF      (FEDP_SF),
                .ROW_W        (ROW_W),
                .COL_W        (COL_W)
            ) pe (
                .clk         (`GATED_CLK(clk, fedp_clk)),
                .reset       (reset),
                .fmt_s       (r_fmt_s),
                .fmt_d       (r_fmt_d),
                .a_row       (a_row),
            `ifdef VX_CFG_TCU_SPARSE_ENABLE
                .b_col_dense (b_col_dense),
                .is_sparse   (r_is_sparse),
                .sp_sel      (sp_sel),
                .b_col_1     (b_col_1),
                .b_col_2     (b_col_2),
            `ifdef TCU_SP_FULLK
                .sp_hi_en    (r_is_wgmma),
                .sp_sel_hi   (sp_sel_hi),
                .b_col_1_hi  (b_col_1_hi),
                .b_col_2_hi  (b_col_2_hi),
            `endif
            `else
                .b_col_dense (b_col),
            `endif
                .c_val       (c_val),
            `ifdef VX_CFG_TCU_MX_ENABLE
                .sf_a        (sf_a),
                .sf_b        (sf_b),
            `endif
                .array_issue (array_issue),
                .uuid        (execute_if.data.header.uuid),
                .wid         (execute_if.data.header.wid),
                .cta_id      (execute_if.data.header.cta_id),
                .step_m      (r_step_m),
                .step_n      (r_step_n),
                .row_i       (row_i),
                .col_j       (col_j),
                .d_val       (d_pe[i][j])
            );

        `ifdef DBG_TRACE_TCU
            always @(posedge clk) begin
                if (result_if.valid && result_if.ready) begin
                    for (int s = 0; s < PE_RATIO; ++s) begin
                        automatic int ri = i + PE_M * (s / PE_RATIO_N);
                        automatic int cj = j + PE_N * (s % PE_RATIO_N);
                        `TRACE(3, ("%t: %s FEDP-deq: wid=%0d, cta_id=%0d, i=%0d, j=%0d, d_val=0x%0h (#%0d)\n", $time, INSTANCE_ID, result_if.data.header.wid, result_if.data.header.cta_id, ri, cj, result_if.data.data[ri * TCU_TC_N + cj][31:0], result_if.data.header.uuid));
                    end
                end
            end
        `endif // DBG_TRACE_TCU
        end
    end

    // -----------------------------------------------------------------------
    // Output slices
    // -----------------------------------------------------------------------

    // a packed result's first word, and whether the completing result is packed
    wire [TCU_TC_M-1:0][TCU_TC_N-1:0][31:0] d_val0;
    wire res_packed;

    if (MTX_PACKED) begin : g_passes
        // A micro-op holds the execute interface while its slices enter the
        // array, a packed one's two passes of PE_RATIO slices each, pass 0's
        // first, and fires with the last one, so its result completes with
        // that slice, PIPE_LATENCY after the fire, as an unsliced micro-op's
        // does. The earlier slices complete first and wait here: pass 0's in
        // one register per slice, as the result's first word, and every pass's
        // in one register per slice but the last, as without passes. The next
        // micro-op's first slice completes a cycle after this one's result
        // retires or lands.
        reg [SLICE_W-1:0] slice_in_r, slice_out_r;
        reg pass_in_r, pass_out_r;
        reg [PE_M-1:0] pass_row_r;
        reg pass_bsub_r;
        reg [PIPE_LATENCY-1:0] slice_delay_pipe;
        reg [PIPE_LATENCY-1:0] slice_pk_pipe;
        reg [PE_RATIO-1:0][PE_M-1:0][PE_N-1:0][31:0] d_pass0_r;
        wire pe_last_in, pe_last_out;
        wire slice_last;

        // As g_slices: a compute micro-op is taken with its last slice.
        `RUNTIME_ASSERT (~mdata_queue_full || landq_credits_full,
            ("%t: %s: header queue full with landing credits left", $time, INSTANCE_ID))
        `RUNTIME_ASSERT (~execute_if.valid || takes_result_slot || is_wgmma_setup,
            ("%t: %s: a compute micro-op without a writeback", $time, INSTANCE_ID))
        `RUNTIME_ASSERT (~execute_if.valid || ~is_wgmma_setup || (pass_in_r == 1'b0 && slice_in_r == '0),
            ("%t: %s: a setup micro-op between the slices of another", $time, INSTANCE_ID))
        // Admission, held until the micro-op's last slice. Every other term,
        // the hold included (a function of registers), is gathered before
        // the tile buffers' ready (exe_ready_deep) joins it, the deepest input.
        // takes_result_slot && ~slice_last, from the slot flags
        wire slice_hold = (slot_in && ~pe_last_in) || (slot_pk_in && ~pass_in_r);
        `RUNTIME_ASSERT (~execute_if.valid || (slice_hold == (takes_result_slot && ~slice_last)),
            ("%t: %s: slot flags out of step with the micro-op", $time, INSTANCE_ID))
        wire slice_room = ~landq_credits_full && (~fedp_done || result_if.ready);
        wire admit_side = exe_ready_side && slice_room && setup_ready && ~slice_hold;
        `UNUSED_VAR (admit_ready)
        assign execute_if.ready = exe_ready_deep && admit_side;
    `ifdef TCU_WARP_WGMMA_ENABLE
        assign commit_unblocked = slice_room && ~slice_hold;
        assign setup_unblocked  = slice_room;
    `endif
        wire issue_side  = execute_if.valid && ~is_wgmma_setup && exe_ready_side && slice_room;
        wire slice_issue = exe_ready_deep && issue_side;
        wire slice_done  = slice_delay_pipe[0];
        // the pass after this slice: pass 1 follows a packed micro-op's pass 0
        wire pass_next   = ~pass_in_r && packed_in;
        // The pass registers' next values should a slice issue, from the
        // shallow terms alone; the tile buffers' ready (exe_ready_deep, the
        // deepest input, with the widest fanout) joins them in the last LUT.
        wire pass_adv    = issue_side && pe_last_in;
        wire pass_in_n   = pass_adv ? pass_next : pass_in_r;
        wire [PE_M-1:0] pass_row_n = pass_adv ? {PE_M{pass_next}} : pass_row_r;
        // pass 1 runs the micro-op that ran pass 0
        wire pass_bsub_n = pass_adv ? (pass_next && kpair_in) : pass_bsub_r;

        always @(posedge clk) begin
            if (reset) begin
                slice_in_r       <= '0;
                slice_out_r      <= '0;
                pass_in_r        <= 1'b0;
                pass_out_r       <= 1'b0;
                pass_row_r       <= '0;
                pass_bsub_r      <= 1'b0;
                slice_delay_pipe <= '0;
                slice_pk_pipe    <= '0;
            end else begin
                // The slice counters wrap at PE_RATIO, a power of two, by
                // their width; at PE_RATIO 1 (a one-bit width) they hold at
                // slice 0, so a one-slice micro-op leaves the next one's
                // pass-0 capture in step.
                if (slice_issue && (PE_RATIO > 1)) begin
                    slice_in_r <= slice_in_r + SLICE_W'(1);
                end
                if (exe_ready_deep) begin
                    pass_in_r   <= pass_in_n;
                    pass_row_r  <= pass_row_n;
                    pass_bsub_r <= pass_bsub_n;
                end
                if (slice_done) begin
                    if (PE_RATIO > 1) begin
                        slice_out_r <= slice_out_r + SLICE_W'(1);
                    end
                    if (pe_last_out) begin
                        // a result completes with its last slice
                        pass_out_r <= ~pass_out_r && ~fedp_done;
                    end
                end
                slice_delay_pipe <= {slice_issue, slice_delay_pipe[PIPE_LATENCY-1:1]};
                slice_pk_pipe    <= {slice_issue && packed_in, slice_pk_pipe[PIPE_LATENCY-1:1]};
            end
        end

        for (genvar s = 0; s < PE_RATIO; ++s) begin : g_slice
            localparam ROW_BASE = PE_M * (s / PE_RATIO_N);
            localparam COL_BASE = PE_N * (s % PE_RATIO_N);
            always @(posedge clk) begin
                if (slice_done && slice_pk_pipe[0] && ~pass_out_r && slice_out_r == SLICE_W'(s)) begin
                    d_pass0_r[s] <= d_pe;
                end
            end
            if (s < PE_RATIO - 1) begin : g_held
                reg [PE_M-1:0][PE_N-1:0][31:0] d_slice_r;
                always @(posedge clk) begin
                    if (slice_done && slice_out_r == SLICE_W'(s)) begin
                        d_slice_r <= d_pe;
                    end
                end
                for (genvar i = 0; i < PE_M; ++i) begin : g_i
                    for (genvar j = 0; j < PE_N; ++j) begin : g_j
                        assign d_val[ROW_BASE + i][COL_BASE + j] = d_slice_r[i][j];
                    end
                end
            end else begin : g_live
                for (genvar i = 0; i < PE_M; ++i) begin : g_i
                    for (genvar j = 0; j < PE_N; ++j) begin : g_j
                        assign d_val[ROW_BASE + i][COL_BASE + j] = d_pe[i][j];
                    end
                end
            end
            for (genvar i = 0; i < PE_M; ++i) begin : g_i0
                for (genvar j = 0; j < PE_N; ++j) begin : g_j0
                    assign d_val0[ROW_BASE + i][COL_BASE + j] = d_pass0_r[s][i][j];
                end
            end
        end

        if (PE_RATIO > 2) begin : g_slice_idx
            // a pass's last slice as a flag, set as the one before it enters
            reg pe_last_r;
            always @(posedge clk) begin
                if (reset) begin
                    pe_last_r <= 1'b0;
                end else if (slice_issue) begin
                    pe_last_r <= (slice_in_r == SLICE_W'(PE_RATIO - 2));
                end
            end
            assign slice_idx   = slice_in_r;
            assign pe_last_in  = pe_last_r;
            assign pe_last_out = (slice_out_r == SLICE_W'(PE_RATIO - 1));
            `RUNTIME_ASSERT (pe_last_r == (slice_in_r == SLICE_W'(PE_RATIO - 1)),
                ("%t: %s: last-slice flag out of step with the slice counter", $time, INSTANCE_ID))
        end else if (PE_RATIO == 2) begin : g_slice_idx2
            assign slice_idx   = slice_in_r;
            assign pe_last_in  = slice_in_r[0];
            assign pe_last_out = slice_out_r[0];
        end else begin : g_no_slice_idx
            assign slice_idx   = '0;
            assign pe_last_in  = 1'b1;
            assign pe_last_out = 1'b1;
            `UNUSED_VAR ({slice_in_r, slice_out_r})
        end
        assign slice_last  = pe_last_in && (pass_in_r || ~packed_in);
        `UNUSED_VAR (slice_last)
        assign array_issue = slice_issue;
        assign pass_in     = pass_in_r;
        assign pass_row    = pass_row_r;
        assign pass_bsub   = pass_bsub_r;
        assign res_packed  = slice_pk_pipe[0];

        `RUNTIME_ASSERT (fedp_done == (slice_done && pe_last_out && (pass_out_r || ~slice_pk_pipe[0])),
            ("%t: %s: output slices out of step with their micro-op: fedp_done=%b, slice_done=%b, slice=%0d, pass=%b", $time, INSTANCE_ID, fedp_done, slice_done, slice_out_r, pass_out_r))
        `RUNTIME_ASSERT (~pass_bsub_r || pass_in_r,
            ("%t: %s: a B sub-block pass outside pass 1", $time, INSTANCE_ID))
        `RUNTIME_ASSERT (~slice_done || (slice_pk_pipe[0] || ~pass_out_r),
            ("%t: %s: an unpacked micro-op's slice in a second pass", $time, INSTANCE_ID))

    end else if (PE_RATIO > 1) begin : g_slices
        // A micro-op holds the execute interface while its slices enter the
        // array and fires with the last one, so its result completes with that
        // slice, PIPE_LATENCY after the fire, as an unsliced micro-op's does.
        // The earlier slices complete first and wait here; the next
        // micro-op's first slice completes a cycle after this one's result
        // retires or lands, so one register per slice suffices.
        reg [SLICE_W-1:0] slice_in_r, slice_out_r;
        reg [PIPE_LATENCY-1:0] slice_delay_pipe;
        reg [PE_RATIO-2:0][PE_M-1:0][PE_N-1:0][31:0] d_slices_r;
        wire slice_last;

        // A compute micro-op is taken with its last output slice. The tile
        // buffer's ready, the deepest input, meets the other terms last, as
        // without slices, so the slice term replaces one there: a full header
        // queue implies full landing credits, which also count a pending setup
        // result, and only a setup micro-op has no writeback.
        `RUNTIME_ASSERT (~mdata_queue_full || landq_credits_full,
            ("%t: %s: header queue full with landing credits left", $time, INSTANCE_ID))
        `RUNTIME_ASSERT (~execute_if.valid || takes_result_slot || is_wgmma_setup,
            ("%t: %s: a compute micro-op without a writeback", $time, INSTANCE_ID))
        `UNUSED_VAR (admit_ready)
        wire slice_blocked = landq_credits_full || (fedp_done && ~result_if.ready)
                          || (takes_result_slot && ~slice_last);
        assign execute_if.ready = ~slice_blocked && exe_ready_extra && setup_ready;
    `ifdef TCU_WARP_WGMMA_ENABLE
        assign commit_unblocked = ~slice_blocked;
        assign setup_unblocked  = commit_unblocked;
    `endif
        wire slice_issue = execute_if.valid && ~is_wgmma_setup && ~landq_credits_full
                        && (~fedp_done || result_if.ready) && exe_ready_extra;
        wire slice_done  = slice_delay_pipe[0];

        always @(posedge clk) begin
            if (reset) begin
                slice_in_r       <= '0;
                slice_out_r      <= '0;
                slice_delay_pipe <= '0;
            end else begin
                if (slice_issue) begin
                    slice_in_r <= slice_in_r + SLICE_W'(1);
                end
                if (slice_done) begin
                    slice_out_r <= slice_out_r + SLICE_W'(1);
                end
                slice_delay_pipe <= {slice_issue, slice_delay_pipe[PIPE_LATENCY-1:1]};
            end
        end

        for (genvar s = 0; s < PE_RATIO; ++s) begin : g_slice
            localparam ROW_BASE = PE_M * (s / PE_RATIO_N);
            localparam COL_BASE = PE_N * (s % PE_RATIO_N);
            if (s < PE_RATIO - 1) begin : g_held
                always @(posedge clk) begin
                    if (slice_done && slice_out_r == SLICE_W'(s)) begin
                        d_slices_r[s] <= d_pe;
                    end
                end
            end
            for (genvar i = 0; i < PE_M; ++i) begin : g_i
                for (genvar j = 0; j < PE_N; ++j) begin : g_j
                    if (s < PE_RATIO - 1) begin : g_held
                        assign d_val[ROW_BASE + i][COL_BASE + j] = d_slices_r[s][i][j];
                    end else begin : g_live
                        assign d_val[ROW_BASE + i][COL_BASE + j] = d_pe[i][j];
                    end
                end
            end
        end

        assign slice_idx   = slice_in_r;
        if (PE_RATIO > 2) begin : g_last_flag
            // the last slice as a flag, set as the one before it enters
            reg slice_last_r;
            always @(posedge clk) begin
                if (reset) begin
                    slice_last_r <= 1'b0;
                end else if (slice_issue) begin
                    slice_last_r <= (slice_in_r == SLICE_W'(PE_RATIO - 2));
                end
            end
            assign slice_last = slice_last_r;
            `RUNTIME_ASSERT (slice_last_r == (slice_in_r == SLICE_W'(PE_RATIO - 1)),
                ("%t: %s: last-slice flag out of step with the slice counter", $time, INSTANCE_ID))
        end else begin : g_last_bit
            assign slice_last = slice_in_r[0];
        end
        assign array_issue = slice_issue;

        `RUNTIME_ASSERT (fedp_done == (slice_done && slice_out_r == SLICE_W'(PE_RATIO - 1)),
            ("%t: %s: output slices out of step with their micro-op: fedp_done=%b, slice_done=%b, slice=%0d", $time, INSTANCE_ID, fedp_done, slice_done, slice_out_r))
        assign pass_in    = 1'b0;
        assign pass_row   = '0;
        assign pass_bsub  = 1'b0;
        assign d_val0     = '0;
        assign res_packed = 1'b0;

    end else begin : g_no_slices
        assign execute_if.ready = admit_ready && setup_ready;
    `ifdef TCU_WARP_WGMMA_ENABLE
        assign commit_unblocked = ~mdata_queue_full && ~landq_credits_full
                               && (~fedp_done || result_if.ready);
        assign setup_unblocked  = commit_unblocked;
    `endif
        assign slice_idx   = '0;
        assign array_issue = fedp_enqueue;
        assign d_val       = d_pe;
        assign pass_in     = 1'b0;
        assign pass_row    = '0;
        assign pass_bsub  = 1'b0;
        assign d_val0      = '0;
        assign res_packed  = 1'b0;
    end

    // -----------------------------------------------------------------------
    // Result landing queue
    // -----------------------------------------------------------------------
    // A stalled consumer parks completing results here (a slot was reserved
    // at admission), so the FEDP grid never needs a backpressure enable. An
    // unblocked result bypasses the queue and retires with no added latency.

    // A packed result lands formatted: its two words, or an unpacked word
    // sign-extended (Zfinx) as at the interface.
    localparam RESULT_EW    = MTX_PACKED ? 64 : 32;
    localparam RESULT_DATAW = TCU_TC_M * TCU_TC_N * RESULT_EW;
    wire [RESULT_DATAW-1:0] d_res;
    if (MTX_PACKED) begin : g_res_pk
        wire [TCU_TC_M * TCU_TC_N-1:0][31:0] d_w1 = d_val;
        wire [TCU_TC_M * TCU_TC_N-1:0][31:0] d_w0 = d_val0;
        for (genvar e = 0; e < TCU_TC_M * TCU_TC_N; ++e) begin : g_e
            assign d_res[e * 64 +: 64] = res_packed ? {d_w1[e], d_w0[e]} : 64'(signed'(d_w1[e]));
        end
    end else begin : g_res
        assign d_res = d_val;
        `UNUSED_VAR ({d_val0, res_packed})
    end

`ifdef VX_CFG_TCU_WMMA_ENABLE
    wire [RESULT_DATAW-1:0] landq_data;
    wire landq_empty, landq_full;

    // A setup result occupying the interface must neither bypass into nor
    // pop the landing queue: its slot carries no FEDP payload.
    wire landq_bypass = landq_empty && result_if.ready && ~setup_valid_r;
    wire landq_push   = fedp_done && ~landq_bypass;
    wire landq_pop    = result_fire && ~landq_empty && ~setup_valid_r;

    VX_fifo_queue #(
        .DATAW (RESULT_DATAW),
        .DEPTH (LANDQ_SIZE),
        .OUT_REG (1),
        .LUTRAM (1)
    ) landing_queue (
        .clk    (clk),
        .reset  (reset),
        .push   (landq_push),
        .pop    (landq_pop),
        .data_in(d_res),
        .data_out(landq_data),
        .empty  (landq_empty),
        `UNUSED_PIN(alm_empty),
        .full   (landq_full),
        `UNUSED_PIN(alm_full),
        `UNUSED_PIN(size)
    );

    assign result_if.valid = setup_valid_r || fedp_done || ~landq_empty;

    wire [RESULT_DATAW-1:0] result_data = landq_empty ? d_res : landq_data;

    `RUNTIME_ASSERT (~(landq_push && landq_full), ("%t: %s: result landing queue overflow", $time, INSTANCE_ID))
`else
    assign result_if.valid = setup_valid_r || fedp_done;
    wire [RESULT_DATAW-1:0] result_data = d_res;
    `RUNTIME_ASSERT (~fedp_done || result_if.ready, ("%t: %s: a result stalled with no landing queue", $time, INSTANCE_ID))
`endif

    // Zfinx: a 32-bit result sits in its x register sign-extended to XLEN.
    for (genvar e = 0; e < TCU_TC_M * TCU_TC_N; ++e) begin : g_result
        if (MTX_PACKED) begin : g_pk
            assign result_if.data.data[e] = `VX_CFG_XLEN'(result_data[e * RESULT_EW +: RESULT_EW]);
        end else begin : g_w
            assign result_if.data.data[e] = `VX_CFG_XLEN'(signed'(result_data[e * 32 +: 32]));
        end
    end

endmodule
