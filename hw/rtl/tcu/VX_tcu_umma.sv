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

`ifdef VX_CFG_TCU_UMMA_ENABLE

// Tensor memory and its MMA engine.
//
// TMEM is BLOCK_SIZE * XM lanes by TMEM_COLS 32-bit columns. Block b owns
// lanes [b*XM, (b+1)*XM), the M rows it computes, stored fragment-major: a
// storage row is one C/D fragment (TC_M lanes by TC_N columns, word
// i*TC_N + j = lane m*TC_M + i, column g*TC_N + j), and the two M steps of a
// column group g sit at row g of two RAMs. An MMA step reads and writes one
// row of one RAM with identity wiring; the transfer shapes are built on the
// tmem.ld/st path only.
//
// tmem.ld/st go to the issuing warp's own block, each block through its own
// port. tc.mma, tc.cp, tc.commit and the allocation ops pass a scalar-only
// port; tc.mma/tc.cp enter one in-order queue, and a tc.commit rides on the
// youngest op still queued or running. The engine runs the head op: a tc.mma
// is one K step, walked (m, n) over the WGMMA tile buffers and the blocks'
// FEDP arrays, each block taking a step when its core is ready; a tc.cp
// copies pre-packed fragment rows, one LMEM bank row per read, through the
// tile buffers' LMEM port. An op leaving the engine posts its commits with
// the count of steps loaded so far; a commit arrives on its barrier once
// every block has written that many back. Ordering between tmem.ld/st and
// the MMAs is the software's (commit, barrier wait, tmem::wait_st); the only
// hazard checked here is a step whose C fragment is still being written.
// A CTA deallocates its columns before it exits.

module VX_tcu_umma import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter BLOCK_SIZE = `VX_CFG_NUM_TCU_BLOCKS
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_busy,
    output wire [PERF_CTR_BITS-1:0] perf_opnd,
    output wire [PERF_CTR_BITS-1:0] perf_other,
    output wire [PERF_CTR_BITS-1:0] perf_idle,
    output wire [PERF_CTR_BITS-1:0] perf_xfers,
`endif

    // TMEM ops and tc ops from each block's dispatch
    input  wire [BLOCK_SIZE-1:0]    op_valid,
    input  tcu_execute_t            op_data [BLOCK_SIZE],
    output wire [BLOCK_SIZE-1:0]    op_ready,

    output wire [BLOCK_SIZE-1:0]    rsp_valid,
    output tcu_result_t             rsp_data [BLOCK_SIZE],
    input  wire [BLOCK_SIZE-1:0]    rsp_ready,

    // MMA steps to the blocks' tcu_cores: each block takes the presented
    // step once
    output wire [BLOCK_SIZE-1:0]    job_valid,
    output tcu_execute_t            job_data [BLOCK_SIZE],
    input  wire [BLOCK_SIZE-1:0]    core_ready,

    // Tile-buffer requests of the presented step
    output tcu_tbuf_req_t [BLOCK_SIZE-1:0] tbuf_req,

    // A K step's A from TMEM, one fragment group of every lane per read
    output wire                     a_fill_valid,
    output wire [3:0]               a_fill_idx,
    output wire [BLOCK_SIZE-1:0][TCU_WG_TILE_M-1:0][TCU_TC_N-1:0][31:0] a_fill_data,

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // Metadata of the presented step: its two TC_K halves
    output wire [BLOCK_SIZE-1:0][TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta,
    output wire [BLOCK_SIZE-1:0][TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta_hi,
`endif
`ifdef VX_CFG_TCU_MX_ENABLE
    // MX scales of the presented step: TC_M A rows, then TC_N B columns
    output wire [BLOCK_SIZE-1:0][TCU_TC_M+TCU_TC_N-1:0][TCU_MX_MAX_SF-1:0][7:0] job_sf,
`endif

    // Step results from the blocks' tcu_cores, in issue order per block
    input  wire [BLOCK_SIZE-1:0]    jres_valid,
    input  wire [BLOCK_SIZE-1:0][`VX_CFG_NUM_THREADS-1:0][31:0] jres_data,

    // CTA launches, for the simulation check that a CTA freed its columns
    input  cta_bcast_t              cta_bcast,

    VX_txbar_bus_if.master            tcu_bar_if,
    VX_mem_bus_if.master            cp_lmem_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam NT       = `VX_CFG_NUM_THREADS;
    localparam TC_M     = TCU_TC_M;
    localparam TC_N     = TCU_TC_N;
    localparam M_STEPS  = TCU_WG_M_STEPS;
    localparam XM       = TCU_WG_TILE_M;
    localparam TPL      = NT / XM;              // threads per lane (lane per thread)
    localparam RG       = TC_N / TPL;           // lane-per-thread registers per group
    localparam COLS     = `VX_CFG_TCU_TMEM_COLS;
    localparam LANES    = BLOCK_SIZE * XM;
    localparam GROUPS   = COLS / TC_N;
    localparam GW       = `LOG2UP(GROUPS);
    localparam BLKW     = `LOG2UP(BLOCK_SIZE);
    localparam COLW     = 16;
    localparam OPQ      = 4;                    // tc.mma / tc.cp queue
    localparam OPQW     = `LOG2UP(OPQ);
    localparam CMQ      = 4;                    // posted commits
    localparam CMQW     = `LOG2UP(CMQ);
    // Steps loaded and not yet written back by every block: as many as a
    // core admits, at most 16; a full queue holds the next step back.
    localparam WQ_DEPTH = (TCU_CORE_ADMIT_DEPTH < 16) ? TCU_CORE_ADMIT_DEPTH : 16;
    localparam WQW      = `LOG2UP(WQ_DEPTH);
    localparam SCNTW    = 16;                   // step counters
    localparam A_READS  = TCU_WG_FEDP_K / TC_N;
    localparam CP_ROW_WORDS = `VX_CFG_LMEM_NUM_BANKS * (`VX_CFG_XLEN / 32);
    localparam CP_FRAGS = CP_ROW_WORDS / NT;    // fragment rows per LMEM bank row
    localparam CP_ADDRW = `VX_CFG_LMEM_LOG_SIZE - `CLOG2(CP_ROW_WORDS * 4);
    localparam ACOLS    = 32;
    localparam ACHUNKS  = COLS / ACOLS;
    localparam ACW      = `UP(`CLOG2(ACHUNKS));

    `STATIC_ASSERT (TC_M * TC_N == NT, ("C fragment must span the warp"))
    `STATIC_ASSERT (M_STEPS == 2, ("TMEM stores the two M steps of a group in two RAMs"))
    `STATIC_ASSERT (NT % XM == 0, ("TMEM needs NUM_THREADS to be a multiple of WGMMA M"))
    `STATIC_ASSERT (TCU_WG_FEDP_K % TC_N == 0, ("a K step of A from TMEM is whole fragment groups"))
    `STATIC_ASSERT (CP_ROW_WORDS % NT == 0, ("an LMEM bank row holds whole fragment rows"))
    `STATIC_ASSERT ((2 * BLOCK_SIZE) % CP_FRAGS == 0, ("a bank row's fragment rows are in one column group"))
    // MMA steps issue to every block's core in one cycle; a time-multiplexed
    // FEDP array takes a micro-op over several.
    `STATIC_ASSERT (`VX_CFG_TCU_PE_RATIO == 1, ("UMMA requires VX_CFG_TCU_PE_RATIO=1"))
    `STATIC_ASSERT (`IS_POW2(WQ_DEPTH) && WQ_DEPTH >= 2, ("step queue depth"))
    // the allocation map is at most 32 chunks; tc.mma's D group field is
    // 8 bits and its side column field 9 bits
    `STATIC_ASSERT (COLS % ACOLS == 0 && COLS <= 1024, ("TMEM_COLS must be a multiple of 32 up to 1024"))
    `STATIC_ASSERT (GROUPS <= 256, ("tc.mma D group field"))
    `STATIC_ASSERT (COLS <= 512 || TC_N % 2 == 0, ("tc.mma side column alignment"))

    // Above 512 columns, the aligned side address carries bit 9 in bit 0.
    function automatic logic [31:0] side_column(input logic [8:0] field);
        return (COLS > 512) ? 32'({field[0], field[8:1], 1'b0}) : 32'(field);
    endfunction

    `IGNORE_UNUSED_BEGIN
    // WGMMA shared-memory descriptor: byte offset below (its bit 0 the swizzle
    // flag, which a whole-word block offset leaves alone), row stride in words above.
    function automatic logic [31:0] smem_desc(input logic [17:0] off, input logic [15:0] stride_bytes);
        smem_desc = {(32 - TCU_SMEM_DESC_OFF_BITS)'(stride_bytes[15:2]), TCU_SMEM_DESC_OFF_BITS'(off)};
    endfunction

    function automatic logic [BAR_ADDR_W-1:0] bar_addr(input logic [31:0] raw);
        logic [NB_WIDTH-1:0] id;
        logic [BAR_ADDR_W-1:0] addr;
        id = NB_WIDTH'(raw[BAR_ID_SHIFT +: NB_WIDTH]);
        addr = BAR_ADDR_W'(id);
        if (NW_BITS != 0) begin
            addr = BAR_ADDR_W'({raw[`UP(NW_BITS)-1:0], NB_BITS'(id)});
        end
        return addr;
    endfunction
    `IGNORE_UNUSED_END

    // Metadata rows per K step: one per TC_K words of compressed A.
    localparam SP_ROWS = TCU_WG_FEDP_K / TCU_TC_K;
`ifndef VX_CFG_TCU_SPARSE_ENABLE
    `UNUSED_PARAM (SP_ROWS)
`endif
    function automatic logic [15:0] meta_row_bits(input logic [4:0] fmt);
        return 16'(TCU_TC_K * 2 * (32 / tcu_fmt_width(fmt)));
    endfunction

    // -----------------------------------------------------------------------
    // Storage: per block and M step one RAM of GROUPS fragment rows
    // -----------------------------------------------------------------------

    logic [BLOCK_SIZE-1:0][M_STEPS-1:0]               ram_read;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0][GW-1:0]       ram_raddr;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0]               ram_write;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0]       ram_wren;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0][GW-1:0]       ram_waddr;
    wire  [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0][31:0] ram_wdata;
    wire  [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0][31:0] ram_rdata;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_bank
        for (genvar m = 0; m < M_STEPS; ++m) begin : g_m
            VX_dp_ram #(
                .DATAW    (NT * 32),
                .SIZE     (GROUPS),
                .WRENW    (NT),
                .OUT_REG  (1),
                .RDW_MODE ("R")
            ) mem (
                .clk   (clk),
                .reset (reset),
                .read  (ram_read[b][m]),
                .write (ram_write[b][m]),
                .wren  (ram_wren[b][m]),
                .waddr (ram_waddr[b][m]),
                .wdata (ram_wdata[b][m]),
                .raddr (ram_raddr[b][m]),
                .rdata (ram_rdata[b][m])
            );
        end
    end

    // An allocation is a power-of-two run of ACOLS-column chunks: its size
    // class and chunk mask, decoded as the op is registered.
    localparam NCLS = $clog2(ACHUNKS + 1);
    localparam CLSW = `UP(`CLOG2(NCLS));

    function automatic logic [CLSW-1:0] size_class(input logic [31:0] nck);
        size_class = '0;
        for (int c = 0; c < NCLS; ++c) begin
            if (nck == (32'(1) << c)) begin
                size_class = CLSW'(c);
            end
        end
    endfunction

    // -----------------------------------------------------------------------
    // Op select: each block's op is registered, then either served by the
    // block's transfer unit or presented to the scalar port.
    // -----------------------------------------------------------------------

    // Only what the ops read is kept: thread 0's rs1, rs2 and rs3 (the tc.*
    // operands and the transfer address). A tmem.st does not enter the slot:
    // it writes from the input, whose data the sender holds until op_ready,
    // in a cycle the slot is empty, so it never passes an earlier op.
    typedef struct packed {
        tcu_header_t             header;
        logic [INST_OP_BITS-1:0] op_type;
        logic [4:0]              fmt_d;      // transfer register index
        logic                    frag;       // transfer shape
        logic [31:0]             s1;
        logic [31:0]             s2;
        logic [31:0]             s3;
    } q_op_t;

    logic [BLOCK_SIZE-1:0] q_valid_r;
    q_op_t                 q_op_r [BLOCK_SIZE];
    logic [BLOCK_SIZE-1:0][CLSW-1:0]    q_cls_r;
    logic [BLOCK_SIZE-1:0][ACHUNKS-1:0] q_amask_r;
    wire  [BLOCK_SIZE-1:0] q_fire;     // the registered op is done with
    // An allocation that does not fit waits in its block's wait register,
    // which leaves the slot to the block's other ops (a second allocation
    // that does not fit then waits in the slot).
    logic [BLOCK_SIZE-1:0] w_valid_r;
    q_op_t                 w_op_r [BLOCK_SIZE];
    logic [BLOCK_SIZE-1:0][CLSW-1:0]    w_cls_r;
    logic [BLOCK_SIZE-1:0][ACHUNKS-1:0] w_amask_r;
    wire  [BLOCK_SIZE-1:0] w_park;     // the slot's allocation moves to the wait register
    wire  [BLOCK_SIZE-1:0] w_fire;     // the waiting allocation is served
    wire  [BLOCK_SIZE-1:0] st_valid;   // a tmem.st at the input, the slot empty
    wire  [BLOCK_SIZE-1:0] st_take;    // it writes this cycle
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_q
        q_op_t q_in;
        assign q_in = {op_data[b].header, op_data[b].op_type,
                       op_data[b].op_args.tcu.fmt_d, op_data[b].op_args.tcu.a_from_smem,
                       op_data[b].rs1_data[0][31:0], op_data[b].rs2_data[0][31:0],
                       op_data[b].rs3_data[0][31:0]};
        wire in_st  = (op_data[b].op_type == INST_OP_BITS'(INST_TCU_TMEM_ST));
        wire q_ready;
        assign st_valid[b] = op_valid[b] && in_st && ~q_valid_r[b];
        assign op_ready[b] = in_st ? st_take[b] : q_ready;
        wire [31:0] in_nck = ((op_data[b].op_type == INST_OP_BITS'(INST_TCU_TMEM_ALLOC))
                              ? op_data[b].rs1_data[0][31:0] : op_data[b].rs2_data[0][31:0]) / ACOLS;
        wire [ACHUNKS-1:0] in_mask = ACHUNKS'((33'(1) << in_nck) - 1);
        VX_elastic_buffer #(
            .DATAW ($bits(q_op_t) + CLSW + ACHUNKS),
            .SIZE  (2)
        ) op_skid (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (op_valid[b] && ~in_st),
            .ready_in  (q_ready),
            .data_in   ({q_in, size_class(in_nck), in_mask}),
            .valid_out (q_valid_r[b]),
            .ready_out (q_fire[b]),
            .data_out  ({q_op_r[b], q_cls_r[b], q_amask_r[b]})
        );
        always_ff @(posedge clk) begin
            if (reset) begin
                w_valid_r[b] <= 1'b0;
            end else if (w_park[b]) begin
                w_valid_r[b] <= 1'b1;
            end else if (w_fire[b]) begin
                w_valid_r[b] <= 1'b0;
            end
            if (w_park[b]) begin
                w_op_r[b]    <= q_op_r[b];
                w_cls_r[b]   <= q_cls_r[b];
                w_amask_r[b] <= q_amask_r[b];
            end
        end
    end

    // Transfer-unit write requests, central-port responses and engine reads
    // meet at the per-block ports below.
    wire [BLOCK_SIZE-1:0] job_writing;     // a D write-back this cycle
    wire [BLOCK_SIZE-1:0] cp_wr_blk;       // a tc.cp row write this cycle
    wire [BLOCK_SIZE-1:0] xf_rd;           // the transfer unit reads both RAMs
    wire [BLOCK_SIZE-1:0] xf_want;         // it would read, but for a presented step's C
    wire [BLOCK_SIZE-1:0] xf_hold;         // a load's response holds the RAM outputs
    wire                  e_cwait;         // a presented step's C holds the RAM outputs
    wire [BLOCK_SIZE-1:0][M_STEPS-1:0] xf_rd_m;
    wire [BLOCK_SIZE-1:0][GW-1:0] xf_rd_g;
    wire [BLOCK_SIZE-1:0] xf_wr;           // the transfer unit writes
    wire [BLOCK_SIZE-1:0][M_STEPS-1:0] xf_wr_m;
    wire [BLOCK_SIZE-1:0][GW-1:0] xf_wr_g;
    wire [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0] xf_wr_en;
    wire [BLOCK_SIZE-1:0] xf_wr_frag;      // the transfer is fragment shaped
    wire [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0][31:0] xf_wd_frag;  // a store's word, fragment
    wire [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0][31:0] xf_wd_lpt;   // a store's word, lane per thread

    // Central-port response, delivered through the issuing block's response slot.
    logic                  c_rsp_valid_r;
    logic [BLKW-1:0]       c_rsp_blk_r;
    tcu_header_t           c_rsp_header_r;
    logic [31:0]           c_rsp_value_r;
    wire [BLOCK_SIZE-1:0]  c_rsp_take;

    // -----------------------------------------------------------------------
    // Per-block transfer unit (tmem.ld/st)
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] is_xfer;
    wire [BLOCK_SIZE-1:0] xfer_fire;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_xf
        q_op_t op;
        assign op = q_op_r[b];
        `UNUSED_VAR (op)
        // the transfer: a tmem.ld in the slot, or a tmem.st at the input
        // (the slot then empty)
        wire op_ld  = q_valid_r[b] && (op.op_type == INST_OP_BITS'(INST_TCU_TMEM_LD));
        wire op_st  = st_valid[b];
        assign is_xfer[b] = op_ld;
        wire         x_in     = ~q_valid_r[b];
        tcu_header_t x_header;
        assign x_header = x_in ? op_data[b].header : op.header;
        wire [31:0]  x_s1     = x_in ? op_data[b].rs1_data[0][31:0] : op.s1;

        // taddr = {lane [31:16], column [15:0]}: the block's first lane.
        wire [15:0]     lane  = x_s1[31:16];
        wire [COLW-1:0] col0  = x_s1[15:0];
        wire [4:0]      r     = x_in ? op_data[b].op_args.tcu.fmt_d : op.fmt_d;
        wire            frag  = x_in ? op_data[b].op_args.tcu.a_from_smem : op.frag;   // fragment shape
        `RUNTIME_ASSERT (~(op_ld || op_st) || (32'(lane) == b * XM && (32'(col0) % TC_N) == 0),
            ("%t: %s: tmem transfer of lane %0d column %0d from a warp of block %0d", $time, INSTANCE_ID, lane, col0, b))
        // A transfer is warp-wide, as tcgen05.ld/st are .sync.aligned: its
        // address is thread 0's, and a store writes every thread's register.
        `RUNTIME_ASSERT (~(op_ld || op_st) || (x_header.tmask == '1),
            ("%t: %s: tmem transfer with inactive threads (tmask=0x%0h)", $time, INSTANCE_ID, x_header.tmask))

        // Lane per thread: register r is group (col0 + r*TPL) / TC_N of both
        // RAMs; thread t takes lane t % XM, word ((r*TPL + t/XM) % TC_N).
        wire [GW-1:0] tp_g = GW'((32'(col0) + 32'(r) * TPL) / TC_N);
        wire [`UP(`CLOG2(RG))-1:0] tp_sel = `UP(`CLOG2(RG))'(32'(r) % RG);
        // Fragment: register r is the row of M step r % M_STEPS, group
        // col0 / TC_N + r / M_STEPS, thread t its word t (the layout of the
        // WGMMA accumulator registers).
        wire [`UP(`CLOG2(M_STEPS))-1:0] fm = `UP(`CLOG2(M_STEPS))'(32'(r) % M_STEPS);
        wire [GW-1:0] fg = GW'(32'(col0) / TC_N + 32'(r) / M_STEPS);
        // the register's columns lie in TMEM
        wire [31:0] x_col_end = frag ? ((32'(col0) / TC_N + 32'(r) / M_STEPS + 1) * TC_N)
                                     : (32'(col0) + (32'(r) + 1) * TPL);
        `RUNTIME_ASSERT (~(op_ld || op_st) || (x_col_end <= COLS),
            ("%t: %s: tmem transfer register %0d from column %0d past column %0d", $time, INSTANCE_ID, r, col0, COLS))

        // response slot
        logic rsp_valid_r;
        tcu_header_t rsp_header_r;
        logic rsp_ld_r;                          // the response is a load's: its data is
                                                 // the RAM outputs, held by no other read
        // a load's word source, encoded once: RAM m for a fragment
        // (0..M_STEPS-1), else M_STEPS + the lane-per-thread select
        localparam RSRC  = M_STEPS + RG;
        localparam RSRCW = `UP(`CLOG2(RSRC));
        logic [RSRCW-1:0] rd_src_r;
        wire rsp_fire = rsp_valid_r && rsp_ready[b];
        assign xf_hold[b] = rsp_valid_r && rsp_ld_r && ~rsp_ready[b];
        wire rsp_free = ~rsp_valid_r && ~(c_rsp_valid_r && c_rsp_blk_r == BLKW'(b));

        // A step's D write-back and a tc.cp row have the write port first.
        wire wr_blocked = job_writing[b] || cp_wr_blk[b];

        // one read or write per register, then the response
        assign xf_want[b] = op_ld && rsp_free;
        wire rd_go = xf_want[b] && ~e_cwait;
        wire wr_go = op_st && rsp_free && ~wr_blocked;
        assign xfer_fire[b] = rd_go || wr_go;
        assign st_take[b]   = wr_go;

        assign xf_rd[b]    = rd_go;
        assign xf_rd_m[b]  = frag ? (2'b01 << fm) : 2'b11;
        assign xf_rd_g[b]  = frag ? fg : tp_g;
        assign xf_wr[b]    = wr_go;
        assign xf_wr_m[b]  = frag ? (2'b01 << fm) : 2'b11;
        assign xf_wr_g[b]  = frag ? fg : tp_g;
        assign xf_wr_frag[b] = frag;

        // write data and enables
        for (genvar m = 0; m < M_STEPS; ++m) begin : g_wm
            for (genvar i = 0; i < TC_M; ++i) begin : g_wi
                for (genvar j = 0; j < TC_N; ++j) begin : g_wj
                    localparam W = i * TC_N + j;
                    localparam L = m * TC_M + i;          // lane in the block
                    // lane per thread: the thread holding (L, j) for register r
                    // is L + XM * d, d = (j - r*TPL) mod TC_N, if d < TPL. The
                    // data is not gated by the enable: with one candidate
                    // thread per word (NT=32) it is plain wiring.
                    logic tp_en;
                    logic [31:0] tp_data;
                    always_comb begin
                        tp_en   = 1'b0;
                        tp_data = '0;
                        for (int s = 0; s < RG; ++s) begin
                            automatic int d = (j - s * TPL + TC_N) % TC_N;
                            if (d < TPL) begin
                                if (~tp_en || int'(tp_sel) == s) begin
                                    tp_data = op_data[b].rs2_data[L + XM * d][31:0];
                                end
                                if (int'(tp_sel) == s) begin
                                    tp_en = 1'b1;
                                end
                            end
                        end
                    end
                    assign xf_wr_en[b][m][W]   = frag ? 1'b1 : tp_en;
                    assign xf_wd_frag[b][m][W] = op_data[b].rs2_data[W][31:0];
                    assign xf_wd_lpt[b][m][W]  = tp_data;
                end
            end
        end

        // read data at the RAM outputs: thread t's word is one of RSRC
        // candidates, picked by one encoded select (with M_STEPS = RG = 2, a
        // 4-way select: one 6-input LUT per bit)
        logic [NT-1:0][31:0] rd_value;
        always_comb begin
            for (int t = 0; t < NT; ++t) begin
                rd_value[t] = ram_rdata[b][0][t];
                for (int mm = 1; mm < M_STEPS; ++mm) begin
                    if (int'(rd_src_r) == mm) begin
                        rd_value[t] = ram_rdata[b][mm][t];
                    end
                end
                for (int s = 0; s < RG; ++s) begin
                    if (int'(rd_src_r) == M_STEPS + s) begin
                        rd_value[t] = ram_rdata[b][(t % XM) / TC_M][((t % XM) % TC_M) * TC_N + (s * TPL + t / XM) % TC_N];
                    end
                end
            end
        end

        always_ff @(posedge clk) begin
            if (reset) begin
                rsp_valid_r <= 1'b0;
            end else begin
                if (rsp_fire) begin
                    rsp_valid_r <= 1'b0;
                end
                if (xfer_fire[b]) begin
                    rsp_valid_r <= 1'b1;
                end
            end
            if (xfer_fire[b]) begin
                rsp_header_r <= x_header;
                rsp_ld_r     <= op_ld;
            end
            if (rd_go) begin
                rd_src_r <= frag ? RSRCW'(fm) : RSRCW'(32'(M_STEPS) + 32'(tp_sel));
            end
        end

        // a load answers from the RAM outputs, which hold until it is taken
        wire [NT-1:0][31:0] payload = rd_value;
        // the response: this unit's, else a central-port one for this block
        wire c_here = c_rsp_valid_r && (c_rsp_blk_r == BLKW'(b)) && ~rsp_valid_r;
        assign c_rsp_take[b] = c_here && rsp_ready[b];
        assign rsp_valid[b] = rsp_valid_r || c_here;
        tcu_result_t rd;
        always_comb begin
            rd        = '0;
            rd.header = rsp_valid_r ? rsp_header_r : c_rsp_header_r;
            // A central-port result (tmem.alloc's column) goes to thread 0
            // only; the other threads' words are undefined then.
            for (int t = 0; t < NT; ++t) begin
                if (t == 0 && ~rsp_valid_r) begin
                    rd.data[t] = `VX_CFG_XLEN'(c_rsp_value_r);
                end else begin
                    // Zfinx: a TMEM word lands in its x register sign-extended
                    rd.data[t] = `VX_CFG_XLEN'(signed'(payload[t]));
                end
            end
        end
        assign rsp_data[b] = rd;
    end

    // -----------------------------------------------------------------------
    // Scalar port: tc.mma, tc.cp, tc.commit, tmem.alloc/dealloc (from thread 0)
    // -----------------------------------------------------------------------

    // Allocation: one bit per ACOLS-column chunk and its owner CTA; per size
    // class, whether a free aligned run exists, where the lowest starts and
    // its chunks. The search is registered, so the central port's choice does
    // not wait on it: it describes the map of the cycle before, and an
    // allocation is served only when the map did not change in that cycle.
    logic [ACHUNKS-1:0] amap_r;
    logic [ACHUNKS-1:0][NCTA_WIDTH-1:0] aown_r;
    wire [NCLS-1:0] cls_avail;
    wire [NCLS-1:0][ACW-1:0] cls_first;
    logic [NCLS-1:0]              cls_avail_r;
    logic [NCLS-1:0][ACW-1:0]     cls_first_r;
    logic [NCLS-1:0][ACHUNKS-1:0] cls_run_r;
    logic                         cls_fresh_r;   // the search is of amap_r
    for (genvar c = 0; c < NCLS; ++c) begin : g_cls
        localparam SZ = 1 << c;
        localparam NR = ACHUNKS / SZ;
        wire [NR-1:0] run_free;
        for (genvar k = 0; k < NR; ++k) begin : g_run
            assign run_free[k] = (amap_r[k * SZ +: SZ] == '0);
        end
        wire [`LOG2UP(NR)-1:0] run_idx;
        wire [NR-1:0] run_first;
        VX_priority_encoder #(
            .N (NR)
        ) run_pe (
            .data_in    (run_free),
            .onehot_out (run_first),
            .index_out  (run_idx),
            .valid_out  (cls_avail[c])
        );
        assign cls_first[c] = ACW'(32'(run_idx) * SZ);
        wire [ACHUNKS-1:0] run_chunks;
        for (genvar k = 0; k < NR; ++k) begin : g_chunks
            assign run_chunks[k * SZ +: SZ] = {SZ{run_first[k]}};
        end
        always_ff @(posedge clk) begin
            cls_avail_r[c] <= cls_avail[c];
            cls_first_r[c] <= cls_first[c];
            cls_run_r[c]   <= run_chunks;
        end
    end

    // op queue: the payload, written once at push, sits in a LUTRAM FIFO; the
    // commits (the low fields), which a later tc.commit can add to the
    // youngest entry, are registers alongside it.
    typedef struct packed {
        logic [1:0]             ncommit;
        logic [1:0][BAR_ADDR_W-1:0] bar;
        logic [1:0][BAR_SIZE_W-1:0] cnt;
    } tc_cm_t;
    typedef struct packed {
        logic                   is_cp;
        logic                   is_marker;     // commits only
        logic [NCTA_WIDTH-1:0]  cta;
        logic [NW_WIDTH-1:0]    wid;
        logic [UUID_WIDTH-1:0]  uuid;
        logic [31:0]            w1;            // tc.mma idesc / tc.cp {cols, taddr}
        logic [31:0]            w2;            // A / tc.cp source
        logic [31:0]            w3;            // B
        logic [1:0]             ncommit;
        logic [1:0][BAR_ADDR_W-1:0] bar;
        logic [1:0][BAR_SIZE_W-1:0] cnt;       // arrival count - 1
    } tc_op_t;

    localparam CMW  = $bits(tc_cm_t);
    localparam PAYW = $bits(tc_op_t) - CMW;
    tc_cm_t           opq_cm_r [OPQ];
    logic [OPQW-1:0]  opq_head_r, opq_tail_r;
    logic [OPQW:0]    opq_count_r;
    wire              opq_pop;
    tc_op_t           run_op_r;
    logic             run_valid_r;
    wire [OPQW-1:0]   opq_last = opq_tail_r - OPQW'(1);

    // The youngest op not out of the engine, which a commit rides on: queued,
    // or a running tc.mma short of its last step (one that may leave this
    // cycle has its commits already being posted).
    wire run_leaves;
    wire run_open;
    wire young_in_q  = (opq_count_r != 0);
    wire young_v     = young_in_q || run_open;
    wire [1:0] young_ncommit = young_in_q ? opq_cm_r[opq_last].ncommit : run_op_r.ncommit;

    // A commit waits while the only queued entry may leave (start, or post as
    // a marker): that entry is read out with the commits it had, so one
    // attached in the same cycle would be lost. "May leave" is the engine
    // being free or its op being able to leave this cycle, from registers
    // only, so the scalar port does not wait on the step handshake.
    wire run_may_leave;
    wire q_sole_leaves = run_may_leave && (opq_count_r == (OPQW+1)'(1));

    // Per block, the central port takes the waiting allocation once it fits,
    // else the slot's op. The port is free for every block alike, so it gates
    // the grant, not each request.
    wire c_port_free = ~c_rsp_valid_r || (|c_rsp_take);
    logic [BLOCK_SIZE-1:0] c_elig;
    wire  [BLOCK_SIZE-1:0] c_use_w;
    // Each block's op and its masks, picked before the grant so that the
    // grant selects them in one step.
    q_op_t                              c_op_b [BLOCK_SIZE];
    wire  [BLOCK_SIZE-1:0][CLSW-1:0]    c_cls_b;
    wire  [BLOCK_SIZE-1:0][ACHUNKS-1:0] c_amask_b;
    wire  [BLOCK_SIZE-1:0][ACHUNKS-1:0] free_run;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_celig
        q_op_t op;
        assign op = q_op_r[b];
        `UNUSED_VAR (op)
        wire is_mma   = (op.op_type == INST_OP_BITS'(INST_TCU_TC_MMA));
        wire is_cp    = (op.op_type == INST_OP_BITS'(INST_TCU_TC_CP));
        wire is_cmt   = (op.op_type == INST_OP_BITS'(INST_TCU_TC_COMMIT));
        wire is_alloc = (op.op_type == INST_OP_BITS'(INST_TCU_TMEM_ALLOC));
        wire is_free  = (op.op_type == INST_OP_BITS'(INST_TCU_TMEM_DEALLOC));
        wire fits   = cls_fresh_r && cls_avail_r[q_cls_r[b]];
        wire w_fits = w_valid_r[b] && cls_fresh_r && cls_avail_r[w_cls_r[b]];
        wire q_ok = ((is_mma || is_cp) && (opq_count_r < OPQ))
                 || (is_cmt && ~q_sole_leaves && ((young_v && young_ncommit != 2'd2) || (opq_count_r < OPQ)))
                 || (is_alloc && fits)
                 || is_free;
        assign c_use_w[b] = w_fits;
        assign c_op_b[b]    = w_fits ? w_op_r[b] : q_op_r[b];
        assign c_cls_b[b]   = w_fits ? w_cls_r[b] : q_cls_r[b];
        assign c_amask_b[b] = w_fits ? w_amask_r[b] : q_amask_r[b];
        assign c_elig[b]  = w_fits || (q_valid_r[b] && ~is_xfer[b] && q_ok);
        assign w_park[b]  = q_valid_r[b] && is_alloc && cls_fresh_r && ~fits && ~w_valid_r[b];
        // the chunks a dealloc of this block frees
        assign free_run[b] = q_amask_r[b] << ACW'(op.s1 / ACOLS);
    end

    // Round robin: a block that streams tc.mma cannot hold the port from the
    // others each time the op queue frees an entry.
    wire [BLKW-1:0] c_sel;
    wire            c_req_v;
    VX_rr_arbiter #(
        .NUM_REQS (BLOCK_SIZE)
    ) c_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (c_elig),
        .grant_index  (c_sel),
        `UNUSED_PIN (grant_onehot),
        .grant_valid  (c_req_v),
        .grant_ready  (c_port_free)
    );
    wire c_go = c_req_v && c_port_free;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_qfire
        wire c_here = c_go && (c_sel == BLKW'(b));
        assign q_fire[b] = xfer_fire[b] || (c_here && ~c_use_w[b]) || w_park[b];
        assign w_fire[b] = c_here && c_use_w[b];
    end

    q_op_t cop;
    assign cop = c_op_b[c_sel];
    `UNUSED_VAR (cop)
    wire c_mma   = (cop.op_type == INST_OP_BITS'(INST_TCU_TC_MMA));
    wire c_cp    = (cop.op_type == INST_OP_BITS'(INST_TCU_TC_CP));
    wire c_cmt   = (cop.op_type == INST_OP_BITS'(INST_TCU_TC_COMMIT));
    wire c_alloc = (cop.op_type == INST_OP_BITS'(INST_TCU_TMEM_ALLOC));
    wire c_free  = (cop.op_type == INST_OP_BITS'(INST_TCU_TMEM_DEALLOC));
    wire [31:0] cs1 = cop.s1;
    wire [31:0] cs2 = cop.s2;
    wire [31:0] cs3 = cop.s3;
    `RUNTIME_ASSERT (~c_go || cop.header.tmask[0], ("%t: %s: tensor-memory op without thread 0", $time, INSTANCE_ID))

    // allocation: the lowest free run aligned to its size
    wire [31:0] c_ncols = c_alloc ? cs1 : cs2;
    wire [31:0] c_nck = c_ncols / ACOLS;
    wire [ACHUNKS-1:0] c_amask = c_amask_b[c_sel];
    wire [CLSW-1:0] c_cls = c_cls_b[c_sel];
    wire [ACHUNKS-1:0] alloc_run = cls_run_r[c_cls];
    wire [ACW-1:0] free_idx = ACW'(cs1 / ACOLS);
    logic free_owned;
    always_comb begin
        free_owned = (cs1 <= COLS - c_ncols)
                  && ((cs1 % (c_nck * ACOLS)) == 0) && ((amap_r & (c_amask << free_idx)) == (c_amask << free_idx));
        for (int i = 0; i < ACHUNKS; ++i) begin
            if (1'(((c_amask << free_idx) >> i) & ACHUNKS'(1))) begin
                free_owned &= (aown_r[i] == cop.header.cta_id);
            end
        end
    end
    `RUNTIME_ASSERT (~(c_go && (c_alloc || c_free)) || (c_ncols >= ACOLS && c_ncols <= COLS && (c_ncols & (c_ncols - 1)) == 0),
        ("%t: %s: TMEM allocation of %0d columns (a power of two from %0d to %0d)", $time, INSTANCE_ID, c_ncols, ACOLS, COLS))
    `RUNTIME_ASSERT (~(c_go && c_free) || free_owned,
        ("%t: %s: TMEM dealloc of columns the CTA does not own", $time, INSTANCE_ID))

    // A CTA deallocates its columns before it exits: an allocation finds no
    // column of its slot still owned by the slot's previous CTA.
    `UNUSED_VAR (cta_bcast)
`ifdef SIMULATION
    localparam NCTA = 1 << NCTA_WIDTH;
    logic [NCTA-1:0][2:0][31:0]    slot_blk_r;      // the block index of each slot's CTA
    logic [ACHUNKS-1:0][2:0][31:0] aown_blk_r;
    always_ff @(posedge clk) begin
        if (cta_bcast.ctx_write) begin
            slot_blk_r[cta_bcast.ctx_waddr] <= cta_bcast.ctx_wdata.block_idx;
        end
        if (c_go && c_alloc) begin
            for (int i = 0; i < ACHUNKS; ++i) begin
                if (alloc_run[i]) begin
                    aown_blk_r[i] <= slot_blk_r[cop.header.cta_id];
                end
            end
        end
    end
    logic c_leak;
    always_comb begin
        c_leak = 1'b0;
        for (int i = 0; i < ACHUNKS; ++i) begin
            if (amap_r[i] && aown_r[i] == cop.header.cta_id && aown_blk_r[i] != slot_blk_r[cop.header.cta_id]) begin
                c_leak = 1'b1;
            end
        end
    end
    `RUNTIME_ASSERT (~(c_go && c_alloc) || ~c_leak,
        ("%t: %s: TMEM columns of CTA slot %0d's previous CTA were never deallocated", $time, INSTANCE_ID, cop.header.cta_id))
`endif

    // the count - 1 is kept in BAR_SIZE_W bits (cnt), as a local arrival's
    `RUNTIME_ASSERT (~(c_go && c_cmt) || (cs2 >= 32'd1 && cs2 <= (32'd1 << BAR_SIZE_W)),
        ("%t: %s: tc.commit arrival count %0d out of range", $time, INSTANCE_ID, cs2))
    wire c_attach = c_go && c_cmt && young_v && (young_ncommit != 2'd2);
    wire c_push   = c_go && (c_mma || c_cp || (c_cmt && ~c_attach));

    tc_op_t c_entry;
    always_comb begin
        c_entry            = '0;
        c_entry.is_cp      = c_cp;
        c_entry.is_marker  = c_cmt;
        c_entry.cta        = cop.header.cta_id;
        c_entry.wid        = cop.header.wid;
        c_entry.uuid       = cop.header.uuid;
        c_entry.w1         = cs1;
        c_entry.w2         = cs2;
        c_entry.w3         = cs3;
        c_entry.ncommit    = c_cmt ? 2'd1 : 2'd0;
        c_entry.bar[0]     = bar_addr(cs1);
        c_entry.cnt[0]     = BAR_SIZE_W'(cs2 - 32'd1);
    end

    // -----------------------------------------------------------------------
    // Engine
    // -----------------------------------------------------------------------

    // step counters (loaded into E; written back, per block) and posted commits
    logic [SCNTW-1:0] steps_loaded_r;
    logic [BLOCK_SIZE-1:0][SCNTW-1:0] steps_done_r;
    logic [BAR_ADDR_W-1:0] cmq_bar_r [CMQ];
    logic [BAR_SIZE_W-1:0] cmq_cnt_r [CMQ];
    logic [SCNTW-1:0]      cmq_tgt_r [CMQ];
    logic [CMQW-1:0] cmq_head_r, cmq_tail_r;
    logic [CMQW:0]   cmq_count_r;
    // room in the commit queue for n = 0..3 posted commits, a compare each,
    // and the count and tail after them, so a post selects rather than adds
    wire [3:0] cmq_room;
    wire [3:0][CMQW:0] cmq_count_add;   // count + d - 1
    wire [3:0][CMQW-1:0] cmq_tail_add;  // tail + d
    for (genvar d = 0; d < 4; ++d) begin : g_cmq_room
        assign cmq_room[d]      = (cmq_count_r <= (CMQW+1)'(CMQ - d));
        assign cmq_count_add[d] = cmq_count_r + (CMQW+1)'(d) - (CMQW+1)'(1);
        assign cmq_tail_add[d]  = cmq_tail_r + CMQW'(d);
    end

    // decoded running op (never a marker: a marker posts from the queue)
    tc_op_t rj;
    assign rj = run_op_r;
    `UNUSED_VAR (rj.is_marker)
    wire [4:0]      r_fmt_s   = rj.w1[4:0];
    wire            r_sparse  = rj.w1[5];
`ifdef VX_CFG_TCU_MX_ENABLE
    wire            r_mx      = tcu_fmt_is_mx(TCU_FMT_WIDTH'(rj.w1[4:0]));
`else
    wire            r_mx      = 1'b0;
`endif
    wire            r_a_tmem  = rj.w1[6];
    wire            r_acc_init= rj.w1[7];
    wire [7:0]      r_n_last  = {1'b0, rj.w1[14:8]};     // n_frag - 1
    wire [GW-1:0]   r_d_g     = GW'(rj.w1[22:15]);
    wire [GW-1:0]   r_side_g  = GW'(side_column(rj.w1[31:23]) / TC_N);
    wire [GW-1:0]   r_a_g     = GW'(rj.w2 / TC_N);
    wire [17:0]     r_a_off   = 18'(rj.w2[TCU_SMEM_DESC_OFF_BITS-1:0]);
    wire [15:0]     r_lda     = 16'({rj.w2[31:TCU_SMEM_DESC_OFF_BITS], 2'b00});
    wire [17:0]     r_b_off   = 18'(rj.w3[TCU_SMEM_DESC_OFF_BITS-1:0]);
    wire [15:0]     r_ldb     = 16'({rj.w3[31:TCU_SMEM_DESC_OFF_BITS], 2'b00});
    // tc.cp
    wire [GW-1:0]   cp_g0     = GW'(rj.w1[15:0] / TC_N);
    wire [15:0]     cp_rows   = 16'((32'(rj.w1[31:16]) * LANES) / CP_ROW_WORDS);
    wire [17:0]     cp_src    = 18'(rj.w2);

    // walk state
    logic             run_go_r;       // the descriptors are set; prologue and steps follow
    logic             run_m_r;
    logic [7:0]       run_n_r;
    logic [3:0]       pro_idx_r;

    // step register E: each block takes the step once (taken_r)
    logic             e_valid_r;
    logic [BLOCK_SIZE-1:0] e_taken_r;
    logic             e_last_r;
    logic             e_m_r;
    logic [7:0]       e_sn_r;
    logic             e_first_r;
    logic [TCU_TBUF_PF_W-1:0] e_pf_n_r;
    `STATIC_ASSERT (TCU_UMMA_B_AHEAD >= 0 && TCU_UMMA_B_AHEAD < (1 << TCU_TBUF_N_W),
                    ("TCU_UMMA_B_AHEAD must fit the N block index"))
    logic             e_zero_r;
    logic [UUID_WIDTH-1:0] e_uuid_r;
    logic [NW_WIDTH-1:0]   e_wid_r;
    logic [NCTA_WIDTH-1:0] e_cta_r;
    logic [4:0]       e_fmt_s_r;
    logic [15:0]      e_lda_r, e_ldb_r;
    logic             e_a_tmem_r, e_sparse_r;
    logic [BLOCK_SIZE-1:0][17:0] e_a_off_r;
    logic [17:0]      e_b_off_r;

    wire [BLOCK_SIZE-1:0] step_valid = {BLOCK_SIZE{e_valid_r}} & ~e_taken_r;
    wire [BLOCK_SIZE-1:0] step_fire  = step_valid & core_ready;
    // every block has taken the step, or takes it this cycle
    wire e_done     = e_valid_r && (&(e_taken_r | step_fire));
    // a presented step's C is at the RAM outputs until every block took it
    assign e_cwait  = e_valid_r && ~e_zero_r && ~e_done;
    wire e_advance  = ~e_valid_r || e_done;

    // A transfer read on any block, or a load response waiting at a block's
    // RAM outputs, takes the cycle from the engine's reads. The engine reads
    // only as E advances, when no step's C holds the RAM outputs, and a
    // transfer then reads whenever it wants to: the test does not wait on
    // the cores' ready.
    wire xf_busy = (|xf_want) || (|xf_hold);

    wire is_mma_run = run_valid_r && ~rj.is_cp;
    wire is_cp_run  = run_valid_r && rj.is_cp;

    // prologue: metadata, then A, each a read of both RAMs on all blocks. It
    // replaces the A stripe, metadata and A scales the previous op's steps
    // read, so it waits until the step in E has been taken.
    wire       r_side    = r_sparse || r_mx;
    wire [3:0] pro_total = (r_side ? 4'd1 : 4'd0) + (r_a_tmem ? 4'(A_READS) : 4'd0);
    wire       pro_pending = is_mma_run && run_go_r && (pro_idx_r < pro_total);
    wire       pro_go   = pro_pending && ~xf_busy && e_advance;
    wire       pro_meta = r_side && (pro_idx_r == 4'd0);
    wire [3:0] pro_a_idx = pro_idx_r - (r_side ? 4'd1 : 4'd0);
    wire [GW-1:0] pro_g = pro_meta ? r_side_g : (r_a_g + GW'(pro_a_idx));

    // MX B-scale read of a step (below)
    wire                          sfb_rd;
    wire [`UP(`CLOG2(BLOCK_SIZE))-1:0] sfb_blk;
    wire [GW-1:0]                 sfb_g;

    // Steps loaded and not yet written back: (m, group) and the blocks still
    // to write it. An entry is pushed when its step loads into E; each block
    // writes back in order, from its own head, the D row its head entry names.
    // The entries also give the row hazard.
    logic [WQ_DEPTH-1:0][BLOCK_SIZE-1:0] wb_pend_r;
    logic [WQ_DEPTH-1:0][GW:0]     wb_key_r;
    logic [WQW-1:0]                wb_tail_r;
    logic [BLOCK_SIZE-1:0][WQW-1:0] wb_head_r;
    wire wb_full = (|wb_pend_r[wb_tail_r]);
    wire [GW-1:0] load_g = r_d_g + GW'(run_n_r);
    logic row_hazard;
    always_comb begin
        row_hazard = 1'b0;
        for (int i = 0; i < WQ_DEPTH; ++i) begin
            if ((|wb_pend_r[i]) && wb_key_r[i] == {run_m_r, load_g}) begin
                row_hazard = 1'b1;
            end
        end
    end

    wire load_m_last = (run_m_r == 1'(M_STEPS - 1));
    wire load_last   = load_m_last && (run_n_r == r_n_last);
    wire [7:0] n_left = r_n_last - run_n_r;
    assign run_open  = is_mma_run && ~load_last;
    // the op's commits go out with its last step
    wire cmq_room2   = cmq_room[rj.ncommit];
    wire load = e_advance && is_mma_run && run_go_r && ~pro_pending && ~xf_busy && ~wb_full
             && (r_acc_init || ~row_hazard) && (~load_last || cmq_room2);

    // tc.cp: drain the write-backs, then one bank-row read at a time
    logic [15:0] cp_req_r, cp_rsp_r;
    logic        cp_inflight_r;
    logic cp_drained;
    always_comb begin
        cp_drained = 1'b1;
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            if (steps_done_r[b] != steps_loaded_r) begin
                cp_drained = 1'b0;
            end
        end
    end
    wire cp_issue = is_cp_run && run_go_r && cp_drained && (cp_req_r < cp_rows) && ~cp_inflight_r;
    wire cp_fire  = cp_issue && cp_lmem_if.req_ready;
    wire cp_rsp   = cp_lmem_if.rsp_valid;
    wire cp_done  = is_cp_run && run_go_r && (cp_rsp_r == cp_rows) && cmq_room2;

    assign cp_lmem_if.req_valid        = cp_issue;
    assign cp_lmem_if.req_data.rw      = 1'b0;
    assign cp_lmem_if.req_data.addr    = CP_ADDRW'((cp_src + 18'(cp_req_r) * 18'(CP_ROW_WORDS * 4)) >> `CLOG2(CP_ROW_WORDS * 4));
    // With the swizzle every LMEM row read takes its row address per bank.
    for (genvar i = 0; i < CP_ROW_WORDS / (`VX_CFG_XLEN / 32); ++i) begin : g_cp_bank_row
        assign cp_lmem_if.req_data.data[i * `VX_CFG_XLEN +: `VX_CFG_XLEN] =
            `VX_CFG_TCU_SWIZZLE_ENABLED ? `VX_CFG_XLEN'(cp_lmem_if.req_data.addr) : '0;
    end
    assign cp_lmem_if.req_data.byteen  = '0;
    assign cp_lmem_if.req_data.attr    = '0;
    assign cp_lmem_if.req_data.tag.uuid  = rj.uuid;
    assign cp_lmem_if.req_data.tag.value = '0;
    assign cp_lmem_if.rsp_ready        = 1'b1;
    `UNUSED_VAR (cp_lmem_if.rsp_data.tag)

    // a response's fragment rows: blob fragment f = row * CP_FRAGS + q is
    // M step f % 2 of block (f / 2) % BLOCK_SIZE in group f / (2 * BLOCK_SIZE)
    wire [31:0] cp_f0 = 32'(cp_rsp_r) * CP_FRAGS;
    wire [GW-1:0] cp_g = cp_g0 + GW'(cp_f0 / (2 * BLOCK_SIZE));
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_cpw
        logic hit;
        always_comb begin
            hit = 1'b0;
            for (int q = 0; q < CP_FRAGS; ++q) begin
                if (((cp_f0 + 32'(q)) / 2) % BLOCK_SIZE == b) begin
                    hit = 1'b1;
                end
            end
        end
        assign cp_wr_blk[b] = cp_rsp && hit;
    end

    // the next op: when the engine is free, or its op leaves this cycle
    assign run_leaves = (load && load_last) || cp_done;
    // the registered conditions run_leaves needs: free, or a tc.mma at its
    // last step, or a tc.cp with every row back
    assign run_may_leave = ~run_valid_r || (is_mma_run && load_last)
                        || (is_cp_run && run_go_r && (cp_rsp_r == cp_rows));
    wire eng_free   = ~run_valid_r || run_leaves;
    wire [PAYW-1:0] head_pay;
    VX_fifo_queue #(
        .DATAW  (PAYW),
        .DEPTH  (OPQ),
        .LUTRAM (1)
    ) opq_pay (
        .clk     (clk),
        .reset   (reset),
        .push    (c_push),
        .pop     (opq_pop),
        .data_in (c_entry[CMW +: PAYW]),
        .data_out(head_pay),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    tc_op_t head;
    assign head = {head_pay, opq_cm_r[opq_head_r]};
    wire head_v      = (opq_count_r != 0);
    wire head_marker = head_v && head.is_marker;
    // a marker posts only on an empty engine, where no op leaves
    wire marker_post = ~run_valid_r && head_marker && cmq_room[head.ncommit];
    wire start       = eng_free && head_v && ~head.is_marker;
    assign opq_pop   = start || marker_post;

    assign job_valid = step_valid;
    `UNUSED_VAR (e_sparse_r)

    // C cells of the presented step: identity from the RAM of its M step,
    // whose outputs hold them until the step is taken (e_cwait keeps transfer
    // and prologue reads off the RAMs meanwhile).
    logic [BLOCK_SIZE-1:0][NT-1:0][31:0] e_c;
    always_comb begin
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            for (int t = 0; t < NT; ++t) begin
                e_c[b][t] = e_zero_r ? 32'd0 : ram_rdata[b][e_m_r][t];
            end
        end
    end

    // prologue responses
    logic pro_rsp_valid_r, pro_rsp_meta_r;
    logic [3:0] pro_rsp_idx_r;
    assign a_fill_valid = pro_rsp_valid_r && ~pro_rsp_meta_r;
    assign a_fill_idx   = pro_rsp_idx_r;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_afill
        for (genvar l = 0; l < XM; ++l) begin : g_l
            for (genvar j = 0; j < TC_N; ++j) begin : g_j
                assign a_fill_data[b][l][j] = ram_rdata[b][l / TC_M][(l % TC_M) * TC_N + j];
            end
        end
    end

`ifdef VX_CFG_TCU_SPARSE_ENABLE
    // Metadata, latched once per op: a lane's group words hold, from bit 0,
    // the VX_tcu_sp_mux rows of the step's lower then upper TC_K words.
    logic [BLOCK_SIZE-1:0][XM-1:0][TC_N*32-1:0] meta_r;
    always_ff @(posedge clk) begin
        if (pro_rsp_valid_r && pro_rsp_meta_r) begin
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                for (int l = 0; l < XM; ++l) begin
                    meta_r[b][l] <= ram_rdata[b][l / TC_M][(l % TC_M) * TC_N +: TC_N];
                end
            end
        end
    end

    // Rows of M step e_m_r, packed as VX_tcu_sp_mux expects for the format.
    logic [BLOCK_SIZE-1:0][TCU_MAX_META_BLOCK_WIDTH-1:0] job_meta_lo_c, job_meta_hi_c;
    always_comb begin
        job_meta_lo_c = '0;
        job_meta_hi_c = '0;
        for (int lw = 0; lw <= $clog2(TCU_MAX_ELT_RATIO); ++lw) begin
            int w;
            w = (TCU_TC_K * 2) << lw;
            if (meta_row_bits(e_fmt_s_r) == 16'(w)) begin
                for (int b = 0; b < BLOCK_SIZE; ++b) begin
                    for (int i = 0; i < TC_M; ++i) begin
                        for (int j = 0; j < w; ++j) begin
                            job_meta_lo_c[b][i * w + j] = meta_r[b][32'(e_m_r) * TC_M + i][j];
                            if (SP_ROWS > 1) begin
                                job_meta_hi_c[b][i * w + j] = meta_r[b][32'(e_m_r) * TC_M + i][w + j];
                            end
                        end
                    end
                end
            end
        end
    end
    assign job_meta    = job_meta_lo_c;
    assign job_meta_hi = job_meta_hi_c;
`endif

`ifdef VX_CFG_TCU_MX_ENABLE
    // MX scales, SF = TCU_MX_MAX_SF bytes per A row and B column of a step
    // (scale s covers the step's K elements from s * fedpK_elems / SF).
    // A: lane l, columns side + s/4, byte s%4; latched by the prologue.
    // B: byte q = col * SF + s of a dense stream of NT*4-byte rows; row r is
    // M step 1 of block r % BLOCK_SIZE at group side/TC_N + 1 + r / BLOCK_SIZE.
    // A step (m = 0, n) whose n starts a row reads it on the RAM the step
    // leaves free, and every block takes it.
    localparam SF       = TCU_MX_MAX_SF;
    localparam SF_WORDS = (SF + 3) / 4;
    localparam SFB_NPR  = (NT * 4) / (TC_N * SF);     // n groups per B-scale row
    `STATIC_ASSERT (SFB_NPR >= 1 && (SFB_NPR & (SFB_NPR - 1)) == 0, ("a B-scale row holds whole n groups"))
    `STATIC_ASSERT (SF_WORDS <= TC_N, ("a row's A scales fit one fragment group"))
    localparam NPOSW    = `UP(`CLOG2(SFB_NPR));
    localparam BLKW_SF  = `UP(`CLOG2(BLOCK_SIZE));

    wire [7:0]         sfb_row = run_n_r / 8'(SFB_NPR);
    assign sfb_rd  = r_mx && (run_m_r == 1'b0) && ((run_n_r % 8'(SFB_NPR)) == 8'd0);
    assign sfb_blk = BLKW_SF'(32'(sfb_row) % BLOCK_SIZE);
    assign sfb_g   = r_side_g + GW'(1) + GW'(32'(sfb_row) / BLOCK_SIZE);

    logic [BLOCK_SIZE-1:0][XM-1:0][SF_WORDS-1:0][31:0] sfa_r;
    logic [NT-1:0][31:0] sfb_r;
    logic                sfb_rd_r;
    logic [BLKW_SF-1:0]  sfb_blk_r;
    logic [NPOSW-1:0]    e_npos_r;
    always_ff @(posedge clk) begin
        if (pro_rsp_valid_r && pro_rsp_meta_r) begin
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                for (int l = 0; l < XM; ++l) begin
                    for (int w = 0; w < SF_WORDS; ++w) begin
                        sfa_r[b][l][w] <= ram_rdata[b][l / TC_M][(l % TC_M) * TC_N + w];
                    end
                end
            end
        end
        sfb_rd_r <= load && sfb_rd;
        if (load) begin
            sfb_blk_r <= sfb_blk;
            e_npos_r  <= NPOSW'(run_n_r % 8'(SFB_NPR));
        end
        if (sfb_rd_r) begin
            sfb_r <= ram_rdata[sfb_blk_r][1];
        end
    end
    wire [NT-1:0][31:0] sfb_cur = sfb_rd_r ? ram_rdata[sfb_blk_r][1] : sfb_r;
    wire [NT*4-1:0][7:0] sfb_bytes = sfb_cur;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_sf
        for (genvar i = 0; i < TC_M; ++i) begin : g_a
            for (genvar sx = 0; sx < SF; ++sx) begin : g_s
                assign job_sf[b][i][sx] = e_m_r ? sfa_r[b][TC_M + i][sx / 4][(sx % 4) * 8 +: 8]
                                                : sfa_r[b][i][sx / 4][(sx % 4) * 8 +: 8];
            end
        end
        for (genvar j = 0; j < TC_N; ++j) begin : g_b
            for (genvar sx = 0; sx < SF; ++sx) begin : g_s
                assign job_sf[b][TC_M + j][sx] = sfb_bytes[(32'(e_npos_r) * TC_N + j) * SF + sx];
            end
        end
    end
`else
    assign sfb_rd  = 1'b0;
    assign sfb_blk = '0;
    assign sfb_g   = '0;
`endif

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_job
        tcu_execute_t  jd;
        tcu_tbuf_req_t tr;
        always_comb begin
            jd = '0;
            jd.header.uuid   = e_uuid_r;
            jd.header.wid    = e_wid_r;
            jd.header.cta_id = e_cta_r;
            jd.header.tmask  = '1;
            jd.header.sop    = 1'b1;
            jd.header.eop    = 1'b1;
            jd.header.wb     = 1'b1;
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            jd.op_type       = e_sparse_r ? INST_OP_BITS'(INST_TCU_WGMMA_SP) : INST_OP_BITS'(INST_TCU_WGMMA);
        `else
            jd.op_type       = INST_OP_BITS'(INST_TCU_WGMMA);
        `endif
            jd.op_args.tcu.a_from_smem  = 1'b1;
            jd.op_args.tcu.cd_nregs     = 2'd2;
            jd.op_args.tcu.fmt_s        = e_fmt_s_r;
            jd.op_args.tcu.fmt_d        = (e_fmt_s_r >= 5'(TCU_I32_ID)) ? 5'(TCU_I32_ID) : 5'(TCU_FP32_ID);
            jd.op_args.tcu.step_m       = 4'(e_m_r);
            jd.op_args.tcu.step_n       = 4'(e_sn_r);   // the core takes its low bits
            jd.op_args.tcu.is_first_uop = e_first_r;
            for (int t = 0; t < NT; ++t) begin
                jd.rs3_data[t] = `VX_CFG_XLEN'(e_c[b][t]);
            end

            tr              = '0;
            tr.valid        = step_valid[b];
            tr.uuid         = e_uuid_r;
            tr.wid          = e_wid_r;
            tr.cta_id       = e_cta_r;
            tr.step_m       = 4'(e_m_r);
            tr.step_n       = TCU_TBUF_N_W'(e_sn_r);
            tr.cd_nregs     = 2'd2;
            tr.desc_a       = `VX_CFG_XLEN'(smem_desc(e_a_off_r[b], e_lda_r));
            tr.desc_b       = `VX_CFG_XLEN'(smem_desc(e_b_off_r, e_ldb_r));
            tr.a_is_smem    = ~e_a_tmem_r;
        `ifdef VX_CFG_TCU_SPARSE_ENABLE
            tr.is_sparse    = e_sparse_r;
        `endif
            tr.is_first_uop = e_first_r;
            tr.pf_n         = e_pf_n_r;
            tr.is_last_uop  = e_last_r;
        end
        assign job_data[b] = jd;
        assign tbuf_req[b] = tr;
    end

    // each block's D write-back: the row its oldest pending entry names
    wire [BLOCK_SIZE-1:0][GW:0] wq_head;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_wq
        assign wq_head[b] = wb_key_r[wb_head_r[b]];
        `RUNTIME_ASSERT (~jres_valid[b] || wb_pend_r[wb_head_r[b]][b],
            ("%t: %s: step result on block %0d with no step pending", $time, INSTANCE_ID, b))
    end
    assign job_writing = jres_valid;

    // -----------------------------------------------------------------------
    // Port control
    // -----------------------------------------------------------------------

    // The write data is a 4-way select per RAM, its select encoded once
    // per RAM, so each data bit is one 6-input LUT: D write-back, a tc.cp
    // row, or a store in either shape.
    localparam WS_WB = 2'd0, WS_CP = 2'd1, WS_FRAG = 2'd2, WS_LPT = 2'd3;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0][1:0]          ram_wsel;
    logic [BLOCK_SIZE-1:0][M_STEPS-1:0][NT-1:0][31:0] cp_wdata;

    always_comb begin
        ram_read  = '0;
        ram_raddr = '0;
        ram_write = '0;
        ram_wren  = '0;
        ram_waddr = '0;
        ram_wsel  = '0;
        cp_wdata  = '0;
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            for (int m = 0; m < M_STEPS; ++m) begin
                // read: a transfer, else the prologue, else the step's C
                if (xf_rd[b]) begin
                    ram_read[b][m]  = xf_rd_m[b][m];
                    ram_raddr[b][m] = xf_rd_g[b];
                end else if (pro_go) begin
                    ram_read[b][m]  = 1'b1;
                    ram_raddr[b][m] = pro_g;
                end else if (load && ~r_acc_init && (32'(run_m_r) == m)) begin
                    ram_read[b][m]  = 1'b1;
                    ram_raddr[b][m] = load_g;
                end else if (load && sfb_rd && (32'(sfb_blk) == b) && (m == 1)) begin
                    // MX: a B-scale row, on the RAM the M-step-0 step leaves free
                    ram_read[b][m]  = 1'b1;
                    ram_raddr[b][m] = sfb_g;
                end
                // tc.cp: the fragment row of the LMEM bank row bound for this
                // RAM (with one fragment per bank row, plain wiring)
                for (int q = 0; q < CP_FRAGS; ++q) begin
                    if (q == 0 || (((cp_f0 + 32'(q)) / 2) % BLOCK_SIZE == b && (cp_f0 + 32'(q)) % 2 == m)) begin
                        cp_wdata[b][m] = cp_lmem_if.rsp_data.data[q * NT * 32 +: NT * 32];
                    end
                end
                // write: D write-back, else a tc.cp row, else a transfer;
                // the data select is a store's when nothing writes
                ram_wsel[b][m] = xf_wr_frag[b] ? WS_FRAG : WS_LPT;
                if (jres_valid[b] && (32'(wq_head[b][GW]) == m)) begin
                    ram_write[b][m] = 1'b1;
                    ram_wren[b][m]  = '1;
                    ram_waddr[b][m] = wq_head[b][GW-1:0];
                    ram_wsel[b][m]  = WS_WB;
                end else if (cp_wr_blk[b]) begin
                    ram_wsel[b][m] = WS_CP;
                    for (int q = 0; q < CP_FRAGS; ++q) begin
                        if (((cp_f0 + 32'(q)) / 2) % BLOCK_SIZE == b && (cp_f0 + 32'(q)) % 2 == m) begin
                            ram_write[b][m] = 1'b1;
                            ram_wren[b][m]  = '1;
                            ram_waddr[b][m] = cp_g;
                        end
                    end
                end else if (xf_wr[b] && xf_wr_m[b][m]) begin
                    ram_write[b][m] = 1'b1;
                    ram_wren[b][m]  = xf_wr_en[b][m];
                    ram_waddr[b][m] = xf_wr_g[b];
                end
            end
        end
    end

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_wd
        for (genvar m = 0; m < M_STEPS; ++m) begin : g_wdm
            wire [1:0] ws = ram_wsel[b][m];
            for (genvar w = 0; w < NT; ++w) begin : g_wdw
                assign ram_wdata[b][m][w] = ws[1] ? (ws[0] ? xf_wd_lpt[b][m][w] : xf_wd_frag[b][m][w])
                                                  : (ws[0] ? cp_wdata[b][m][w]  : jres_data[b][w]);
            end
        end
    end

    // -----------------------------------------------------------------------
    // Commit arrivals
    // -----------------------------------------------------------------------

    // the head commit arrives once every block has written its steps back
    wire [SCNTW-1:0] cmq_head_tgt = cmq_tgt_r[cmq_head_r];
    logic cm_steps_done;
    always_comb begin
        cm_steps_done = 1'b1;
        for (int b = 0; b < BLOCK_SIZE; ++b) begin
            logic [SCNTW-1:0] slack;
            slack = steps_done_r[b] - cmq_head_tgt;    // >= 0 once its steps are done
            if (slack[SCNTW-1]) begin
                cm_steps_done = 1'b0;
            end
        end
    end
    wire cm_ready = (cmq_count_r != 0) && cm_steps_done;
    txbar_t bar_req;
    always_comb begin
        bar_req         = '0;
        bar_req.is_arrive = 1'b1;
        bar_req.addr    = cmq_bar_r[cmq_head_r];
        bar_req.size_m1 = cmq_cnt_r[cmq_head_r];
    end
    assign tcu_bar_if.valid = cm_ready;
    assign tcu_bar_if.data  = bar_req;
    wire cm_fire = cm_ready && tcu_bar_if.ready;

    // The commits posted this cycle: by the op leaving the engine, or a
    // marker's on an empty engine, never both. Each queue entry's write from
    // either source is decided from registers; the op leaving selects last.
    logic [CMQ-1:0] post_op, post_mk;
    logic [CMQ-1:0][BAR_ADDR_W-1:0] post_bar_op, post_bar_mk;
    logic [CMQ-1:0][BAR_SIZE_W-1:0] post_cnt_op, post_cnt_mk;
    always_comb begin
        for (int i = 0; i < CMQ; ++i) begin
            logic [CMQW-1:0] k;    // the entry's place among the posted ones
            k = CMQW'(i) - cmq_tail_r;
            post_op[i]     = (2'(k) < rj.ncommit) && (k < CMQW'(2));
            post_mk[i]     = marker_post && (2'(k) < head.ncommit) && (k < CMQW'(2));
            post_bar_op[i] = rj.bar[k[0]];
            post_cnt_op[i] = rj.cnt[k[0]];
            post_bar_mk[i] = head.bar[k[0]];
            post_cnt_mk[i] = head.cnt[k[0]];
        end
    end
    wire [1:0]      post_n_mk   = marker_post ? head.ncommit : 2'd0;
    wire [CMQW-1:0] cmq_tail_op = cmq_tail_add[rj.ncommit];
    wire [CMQW-1:0] cmq_tail_mk = cmq_tail_add[post_n_mk];
    wire [CMQW:0]   cmq_count_op = cmq_count_add[rj.ncommit + {1'b0, ~cm_fire}];
    wire [CMQW:0]   cmq_count_mk = cmq_count_add[post_n_mk + {1'b0, ~cm_fire}];
    // the steps loaded so far, the one in E included; the step loading with
    // load_last counts toward its own commits
    wire [SCNTW-1:0] steps_loaded_p1 = steps_loaded_r + SCNTW'(1);
    wire [SCNTW-1:0] post_tgt = (load && load_last) ? steps_loaded_p1 : steps_loaded_r;

    // -----------------------------------------------------------------------
    // State update
    // -----------------------------------------------------------------------

    always_ff @(posedge clk) begin
        if (reset) begin
            opq_head_r     <= '0;
            opq_tail_r     <= '0;
            opq_count_r    <= '0;
            run_valid_r    <= 1'b0;
            run_go_r       <= 1'b0;
            e_valid_r      <= 1'b0;
            pro_idx_r      <= '0;
            pro_rsp_valid_r<= 1'b0;
            e_taken_r      <= '0;
            steps_loaded_r <= '0;
            steps_done_r   <= '0;
            cmq_head_r     <= '0;
            cmq_tail_r     <= '0;
            cmq_count_r    <= '0;
            wb_pend_r      <= '0;
            wb_head_r      <= '0;
            wb_tail_r      <= '0;
            amap_r         <= '0;
            cls_fresh_r    <= 1'b0;
            c_rsp_valid_r  <= 1'b0;
            cp_req_r       <= '0;
            cp_rsp_r       <= '0;
            cp_inflight_r  <= 1'b0;
        end else begin
            // central port
            if (c_go) begin
                c_rsp_valid_r <= 1'b1;
            end else if (|c_rsp_take) begin
                c_rsp_valid_r <= 1'b0;
            end
            if (c_go && c_alloc) begin
                amap_r <= amap_r | alloc_run;
                for (int i = 0; i < ACHUNKS; ++i) begin
                    if (alloc_run[i]) begin
                        aown_r[i] <= cop.header.cta_id;
                    end
                end
            end else if (c_go && c_free) begin
                amap_r <= amap_r & ~free_run[c_sel];
            end
            cls_fresh_r <= ~(c_go && (c_alloc || c_free));

            // op queue
            if (c_push) begin
                opq_cm_r[opq_tail_r] <= c_entry[CMW-1:0];
                opq_tail_r <= opq_tail_r + OPQW'(1);
            end
            if (c_attach) begin
                if (young_in_q) begin
                    opq_cm_r[opq_last].bar[young_ncommit[0]] <= bar_addr(cs1);
                    opq_cm_r[opq_last].cnt[young_ncommit[0]] <= BAR_SIZE_W'(cs2 - 32'd1);
                    opq_cm_r[opq_last].ncommit <= young_ncommit + 2'd1;
                end else begin
                    run_op_r.bar[young_ncommit[0]] <= bar_addr(cs1);
                    run_op_r.cnt[young_ncommit[0]] <= BAR_SIZE_W'(cs2 - 32'd1);
                    run_op_r.ncommit <= young_ncommit + 2'd1;
                end
            end
            if (opq_pop) begin
                opq_head_r <= opq_head_r + OPQW'(1);
            end
            opq_count_r <= opq_count_r + (OPQW+1)'(c_push) - (OPQW+1)'(opq_pop);

            // posted commits
            for (int i = 0; i < CMQ; ++i) begin
                if ((run_leaves && post_op[i]) || post_mk[i]) begin
                    cmq_bar_r[i] <= run_leaves ? post_bar_op[i] : post_bar_mk[i];
                    cmq_cnt_r[i] <= run_leaves ? post_cnt_op[i] : post_cnt_mk[i];
                    cmq_tgt_r[i] <= post_tgt;
                end
            end
            cmq_tail_r <= run_leaves ? cmq_tail_op : cmq_tail_mk;
            if (cm_fire) begin
                cmq_head_r <= cmq_head_r + CMQW'(1);
            end
            cmq_count_r <= run_leaves ? cmq_count_op : cmq_count_mk;

            // steps and their write-backs: an entry is pushed only when free,
            // so a push never meets a block's clear
            for (int b = 0; b < BLOCK_SIZE; ++b) begin
                if (jres_valid[b]) begin
                    steps_done_r[b] <= steps_done_r[b] + SCNTW'(1);
                    wb_pend_r[wb_head_r[b]][b] <= 1'b0;
                    wb_head_r[b] <= wb_head_r[b] + WQW'(1);
                end
            end
            if (load) begin
                steps_loaded_r <= steps_loaded_r + SCNTW'(1);
                wb_pend_r[wb_tail_r] <= '1;
                wb_key_r[wb_tail_r]  <= {run_m_r, load_g};
                wb_tail_r <= wb_tail_r + WQW'(1);
            end

            // prologue
            pro_rsp_valid_r <= pro_go;
            if (pro_go) begin
                pro_idx_r      <= pro_idx_r + 4'd1;
                pro_rsp_meta_r <= pro_meta;
                pro_rsp_idx_r  <= pro_a_idx;
            end

            // step register
            if (e_done) begin
                e_taken_r <= '0;
            end else begin
                e_taken_r <= e_taken_r | step_fire;
            end
            if (load) begin
                e_valid_r      <= 1'b1;
                e_last_r       <= load_last;
                e_m_r          <= run_m_r;
                e_sn_r         <= run_n_r;
                e_uuid_r       <= rj.uuid;
                e_wid_r        <= rj.wid;
                e_cta_r        <= rj.cta;
                e_fmt_s_r      <= r_fmt_s;
                e_lda_r        <= r_lda;
                e_ldb_r        <= r_ldb;
                e_a_tmem_r     <= r_a_tmem;
                e_sparse_r     <= r_sparse;
                for (int b = 0; b < BLOCK_SIZE; ++b) begin
                    e_a_off_r[b] <= r_a_off + 18'(32'(b) * XM * 32'(r_lda));
                end
                e_b_off_r      <= r_b_off;
                e_pf_n_r       <= (n_left > 8'(TCU_UMMA_B_AHEAD)) ? TCU_TBUF_PF_W'(TCU_UMMA_B_AHEAD)
                                                                    : TCU_TBUF_PF_W'(n_left);
                e_first_r      <= (run_m_r == 1'b0) && (run_n_r == 8'd0);
                e_zero_r       <= r_acc_init;
            end else if (e_done) begin
                e_valid_r <= 1'b0;
            end

            // walk m (inner), then n
            if (load) begin
                if (~load_m_last) begin
                    run_m_r <= 1'b1;
                end else begin
                    run_m_r <= 1'b0;
                    if (~load_last) begin
                        run_n_r <= run_n_r + 8'd1;
                    end
                end
            end

            // tc.cp
            if (cp_fire) begin
                cp_req_r      <= cp_req_r + 16'd1;
                cp_inflight_r <= 1'b1;
            end else if (cp_rsp) begin
                cp_inflight_r <= 1'b0;
            end
            if (cp_rsp) begin
                cp_rsp_r <= cp_rsp_r + 16'd1;
            end

            // the engine
            if (run_leaves) begin
                run_valid_r <= 1'b0;
                run_go_r    <= 1'b0;
            end
            if (run_valid_r && ~run_go_r) begin
                run_go_r <= 1'b1;   // the descriptors take a cycle
            end
            if (start) begin
                run_valid_r <= 1'b1;
                run_go_r    <= 1'b0;
                run_op_r    <= head;
                run_m_r     <= 1'b0;
                run_n_r     <= 8'd0;
                pro_idx_r   <= 4'd0;
                cp_req_r    <= '0;
                cp_rsp_r    <= '0;
            end
        end
        if (c_go) begin
            c_rsp_blk_r    <= c_sel;
            c_rsp_header_r <= cop.header;
            c_rsp_value_r  <= c_alloc ? (32'(cls_first_r[c_cls]) * ACOLS) : 32'd0;
        end
    end

    // -----------------------------------------------------------------------
    // Descriptor checks
    // -----------------------------------------------------------------------

    // D, and the side (metadata or scale) and A columns, which lie in TMEM
    // apart from D
    wire [31:0] c_d_lo   = 32'(cs1[22:15]) * TC_N;
    wire [31:0] c_d_end  = c_d_lo + (32'(cs1[14:8]) + 1) * TC_N;
    function automatic logic cols_bad(input logic [31:0] lo, input logic [31:0] n);
        cols_bad = (lo % TC_N) != 0 || lo + n > COLS || (lo < c_d_end && c_d_lo < lo + n);
    endfunction
`ifdef VX_CFG_TCU_MX_ENABLE
    // MX: the A scales' group, then the B scale rows, BLOCK_SIZE per group
    localparam MX_ROW_BYTES = NT * 4;
    wire        c_mx       = tcu_fmt_is_mx(TCU_FMT_WIDTH'(cs1[4:0]));
    wire [31:0] c_mx_rows  = ((32'(cs1[14:8]) + 1) * TC_N * TCU_MX_MAX_SF + MX_ROW_BYTES - 1) / MX_ROW_BYTES;
    wire [31:0] c_mx_cols  = (1 + (c_mx_rows + BLOCK_SIZE - 1) / BLOCK_SIZE) * TC_N;
`else
    wire        c_mx       = 1'b0;
    wire [31:0] c_mx_cols  = '0;
`endif
    wire [31:0] c_side     = side_column(cs1[31:23]);
    wire mma_bad = 1'b0
                `ifndef VX_CFG_TCU_SPARSE_ENABLE
                    || cs1[5]
                `endif
                    || (c_d_end > COLS)
                    || (cs1[5] && cols_bad(c_side, TC_N))
                    || (c_mx && cols_bad(c_side, c_mx_cols))
                    || (cs1[6] && cols_bad(cs2, TCU_WG_FEDP_K))
                    || (~cs1[6] && cs2[31:TCU_SMEM_DESC_OFF_BITS] == 0)
                    || (cs3[31:TCU_SMEM_DESC_OFF_BITS] == 0);
    `RUNTIME_ASSERT (~(c_push && c_cp) || (64'(cs2) + 64'(cs1[31:16]) * LANES * 4 <= `VX_CFG_LMEM_SIZE),
        ("%t: %s: tc.cp copy source exceeds LMEM", $time, INSTANCE_ID))
    wire cp_bad = (cs1[31:16] == 0) || (32'(cs1[31:16]) % TC_N != 0) || (32'(cs1[15:0]) % TC_N != 0)
               || (cs2 % (CP_ROW_WORDS * 4) != 0) || ((32'(cs1[31:16]) * LANES) % CP_ROW_WORDS != 0)
               || (32'(cs1[15:0]) + 32'(cs1[31:16]) > COLS);
    `RUNTIME_ASSERT (~(c_push && (c_mma ? mma_bad : (c_cp ? cp_bad : 1'b0))),
        ("%t: %s: unsupported tensor op (cta=%0d)", $time, INSTANCE_ID, cop.header.cta_id))

`ifdef PERF_ENABLE
    // Each cycle counts once: an MMA step, else a running op's operand wait,
    // else posted commits or a copy, else idle.
    wire perf_fire     = (|step_fire);
    wire perf_is_opnd  = ~perf_fire && (is_mma_run || e_valid_r);
    wire perf_is_other = ~perf_fire && ~perf_is_opnd && ((cmq_count_r != 0) || is_cp_run);
    logic [PERF_CTR_BITS-1:0] perf_busy_r, perf_opnd_r, perf_other_r, perf_idle_r, perf_xfers_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            perf_busy_r  <= '0;
            perf_opnd_r  <= '0;
            perf_other_r <= '0;
            perf_idle_r  <= '0;
            perf_xfers_r <= '0;
        end else begin
            if (perf_fire) begin
                perf_busy_r  <= perf_busy_r + PERF_CTR_BITS'($countones(step_fire));
            end else if (perf_is_opnd) begin
                perf_opnd_r  <= perf_opnd_r + PERF_CTR_BITS'(1);
            end else if (perf_is_other) begin
                perf_other_r <= perf_other_r + PERF_CTR_BITS'(1);
            end else begin
                perf_idle_r  <= perf_idle_r + PERF_CTR_BITS'(1);
            end
            perf_xfers_r <= perf_xfers_r + PERF_CTR_BITS'($countones(xfer_fire));
        end
    end
    assign perf_busy  = perf_busy_r;
    assign perf_opnd  = perf_opnd_r;
    assign perf_other = perf_other_r;
    assign perf_idle  = perf_idle_r;
    assign perf_xfers = perf_xfers_r;
`endif

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (c_push && c_mma) begin
            `TRACE(3, ("%t: %s tc-mma: cta=%0d, idesc=0x%0h, a=0x%0h, b=0x%0h\n",
                $time, INSTANCE_ID, cop.header.cta_id, cs1, cs2, cs3))
        end
        if (c_push && c_cp) begin
            `TRACE(3, ("%t: %s tc-cp: cta=%0d, cols=%0d, taddr=%0d\n",
                $time, INSTANCE_ID, cop.header.cta_id, cs1[31:16], cs1[15:0]))
        end
        if (cm_fire) begin
            `TRACE(3, ("%t: %s tc-commit: addr=%0d\n", $time, INSTANCE_ID, bar_req.addr))
        end
        if (start) begin
            `TRACE(3, ("%t: %s tc-run: cta=%0d\n", $time, INSTANCE_ID, head.cta))
        end
    end
`endif

endmodule

`endif // VX_CFG_TCU_UMMA_ENABLE
