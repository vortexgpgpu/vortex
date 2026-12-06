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

`ifdef VX_CFG_EXT_CPA_ENABLE

// The copy engine of one LSU block (cp.async): the copies, commits and waits
// the block's input takes, the global reads the copies issue, their
// shared-memory fills and each warp's copy groups.
// Mirrors: sim/simx/cpa/cpa_engine.cpp.
//
// A copy packet of S bytes per thread is a list of words, thread-major: thread
// t of the packet copies words w = 0 .. ceil(S / W) - 1, W = XLEN / 8, each
// word min(S, W) bytes at offset w * W. Beat j takes words [jL, (j+1)L) of the
// list, L = NUM_LANES: it reads them from global memory as one L-lane request
// (rd_*), its responses land in the beat's entry of the pending table, and once
// its last response has landed it writes them to shared memory as one L-lane
// fill (fill_*). A beat whose lanes are all inactive is not issued. A thread
// whose source is misaligned, outside global memory or in the stack, or whose
// destination is misaligned or outside shared memory, copies nothing and sets
// its warp's fault bits.
//
// A warp's copies count, in beats, against the warp's open group; a commit
// opens the next group, and waits while CPA_NUM_GROUPS - 1 committed groups
// are in flight; a wait retires once at most N committed groups have beats in
// flight, with the warp's fault bits since its last wait. A beat is done when
// its fill is accepted by the block's local-memory port: a later read of the
// warp reaches that port after it.
//
// A copy or commit retires as the engine takes it (in_ready), a wait's packets
// through res_*. A wait's last packet holds the block's input until its
// groups have landed; landing does not depend on that input.
module VX_cpa_engine import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = `VX_CFG_NUM_LSU_LANES,
    parameter HDR_WIDTH = 1,
    parameter PIDX_W    = `LOG2UP(CPA_PENDING_SIZE)
) (
    input wire              clk,
    input wire              reset,

    // the block's input head
    input wire              in_valid,
    input cpa_args_t        in_args,
    input wire [NW_WIDTH-1:0] in_wid,
    input wire              in_eop,
    input wire [NUM_LANES-1:0] in_tmask,
    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] in_src,
    input wire [NUM_LANES-1:0][`VX_CFG_XLEN-1:0] in_dst,
    input wire [UUID_WIDTH-1:0] in_uuid,
    input wire [HDR_WIDTH-1:0] in_hdr,
    output wire             in_ready,

    // a wait packet retiring, with its warp's fault bits
    output wire             res_valid,
    output wire [HDR_WIDTH-1:0] res_hdr,
    output wire [1:0]       res_faults,
    input wire              res_ready,

    // global reads
    output wire             rd_valid,
    output wire [NUM_LANES-1:0] rd_mask,
    output wire [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] rd_addr,
    output wire [PIDX_W-1:0] rd_pidx,
    output wire [UUID_WIDTH-1:0] rd_uuid,
    input wire              rd_ready,

    // their responses (always taken)
    input wire              rsp_valid,
    input wire [NUM_LANES-1:0] rsp_mask,
    input wire [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] rsp_data,
    input wire [PIDX_W-1:0] rsp_pidx,
    input wire              rsp_eop,

    // shared-memory fills
    output wire             fill_valid,
    output wire [NUM_LANES-1:0] fill_mask,
    output wire [NUM_LANES-1:0][LSU_ADDR_WIDTH-1:0] fill_addr,
    output wire [NUM_LANES-1:0][LSU_WORD_SIZE-1:0] fill_byteen,
    output wire [NUM_LANES-1:0][LSU_WORD_SIZE*8-1:0] fill_data,
    output wire [UUID_WIDTH-1:0] fill_uuid,
    input wire              fill_ready,

    output wire             busy
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_VAR (in_args.cg)
    `UNUSED_VAR (in_args.__padding)

    localparam L       = NUM_LANES;
    localparam LOG_L   = `CLOG2(L);
    localparam W       = LSU_WORD_SIZE;
    localparam LOG_W   = `CLOG2(W);
    // the most words a thread copies (16 B), and its log
    localparam MAX_LW  = (LOG_W < 4) ? (4 - LOG_W) : 0;
    localparam WPL_MAX = 1 << MAX_LW;
    localparam LWW     = `UP(`CLOG2(MAX_LW + 1));
    localparam BEATW   = `UP(MAX_LW);
    localparam QSIZE   = CPA_QUEUE_SIZE;
    localparam PSIZE   = CPA_PENDING_SIZE;
    localparam G       = CPA_NUM_GROUPS;
    localparam GW      = `LOG2UP(G);
    localparam NW      = `VX_CFG_NUM_WARPS;
    localparam LMEM_W  = `VX_CFG_LMEM_LOG_SIZE;
    // beats one group can have in flight: queued, then pending
    localparam CNT_W   = `CLOG2(QSIZE * WPL_MAX + PSIZE + 1);
    localparam MEM_ASHIFT = `CLOG2(`VX_CFG_MEM_BLOCK_SIZE);
    localparam MEM_ADDRW  = `VX_CFG_MEM_ADDR_WIDTH - MEM_ASHIFT;
    localparam LMEM_BLK_LSB = LMEM_W - MEM_ASHIFT;
    localparam [MEM_ADDRW-1:0] LMEM_BLK_BASE = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR) >> MEM_ASHIFT);
    localparam [MEM_ADDRW-1:0] IO_BLK_START  = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_IO_BASE_ADDR) >> MEM_ASHIFT);
    localparam [MEM_ADDRW-1:0] IO_BLK_END    = MEM_ADDRW'(`VX_CFG_XLEN'(`VX_MEM_IO_END_ADDR) >> MEM_ASHIFT);
    localparam [LSU_ADDR_WIDTH-1:0] LMEM_WBASE = LSU_ADDR_WIDTH'(`VX_CFG_XLEN'(`VX_MEM_LMEM_BASE_ADDR) >> LOG_W);

    `STATIC_ASSERT ((G & (G - 1)) == 0, ("CPA_NUM_GROUPS must be a power of two"))
    `STATIC_ASSERT (G >= 2, ("CPA_NUM_GROUPS must be at least 2"))
    `STATIC_ASSERT (W == (`VX_CFG_XLEN / 8), ("a copy word is an XLEN word"))
    `STATIC_ASSERT (LMEM_W > LOG_W + MAX_LW, ("the local memory is smaller than a copy"))
    `STATIC_ASSERT (L >= WPL_MAX, ("a 16 B copy needs at least as many LSU lanes as words per thread"))

    // -----------------------------------------------------------------------
    // per-thread checks and the packet's copy entry
    // -----------------------------------------------------------------------

    wire [3:0] size_mask = 4'((5'd1 << in_args.size_log2) - 5'd1);
    wire [LWW-1:0] in_lw = (32'(in_args.size_log2) > LOG_W) ? LWW'(32'(in_args.size_log2) - LOG_W) : LWW'(0);

    wire [L-1:0] src_ok, dst_ok;
    for (genvar k = 0; k < L; ++k) begin : g_check
        wire [MEM_ADDRW-1:0] src_blk = in_src[k][MEM_ASHIFT +: MEM_ADDRW];
        wire src_local = (src_blk[MEM_ADDRW-1:LMEM_BLK_LSB] == LMEM_BLK_BASE[MEM_ADDRW-1:LMEM_BLK_LSB]);
        wire dst_local = (in_dst[k][`VX_CFG_MEM_ADDR_WIDTH-1:LMEM_W] == LMEM_BLK_BASE[MEM_ADDRW-1:LMEM_BLK_LSB]);
        wire src_io    = (src_blk >= IO_BLK_START) && (src_blk < IO_BLK_END);
    `ifdef VX_CFG_LSU_STACK_INTERLEAVE_ENABLE
        wire src_stack = (in_src[k] >= STACK_WINDOW_BOTTOM) && (in_src[k] < STACK_WINDOW_TOP);
    `else
        wire src_stack = 1'b0;
    `endif
        assign src_ok[k] = ((in_src[k][3:0] & size_mask) == 4'd0) && ~src_local && ~src_io && ~src_stack;
        assign dst_ok[k] = ((in_dst[k][3:0] & size_mask) == 4'd0) && dst_local;
    end

    wire [L-1:0] in_active = in_tmask & src_ok & dst_ok;
    wire [1:0]   in_faults;
    assign in_faults[CPA_FAULT_SRC] = | (in_tmask & ~src_ok);
    assign in_faults[CPA_FAULT_DST] = | (in_tmask & ~dst_ok);

    // the packet's beats with a thread in its mask (in_tbeats) and with an
    // active lane (in_beats): beat j holds threads [j * L / wpl, (j + 1) * L / wpl).
    // Each copy size's beats are OR-reduced in parallel, then the size selects.
    wire [(1 << LWW)-1:0][WPL_MAX-1:0] beats_lw, tbeats_lw;
    for (genvar v = 0; v < (1 << LWW); ++v) begin : g_lw
        for (genvar j = 0; j < WPL_MAX; ++j) begin : g_beat
            if ((v <= MAX_LW) && (j < (1 << v))) begin : g_on
                localparam TPB = L >> v;
                assign beats_lw[v][j]  = | in_active[j * TPB +: TPB];
                assign tbeats_lw[v][j] = | in_tmask[j * TPB +: TPB];
            end else begin : g_off
                assign beats_lw[v][j]  = 1'b0;
                assign tbeats_lw[v][j] = 1'b0;
            end
        end
    end
    wire [WPL_MAX-1:0] in_beats  = beats_lw[in_lw];
    wire [WPL_MAX-1:0] in_tbeats = tbeats_lw[in_lw];
    wire [WPL_MAX-1:0] in_drop   = in_tbeats & ~in_beats;
    // A copy counts its masked beats against its group as it is taken, which
    // needs only its thread mask; the beats its address checks drop are taken
    // off the group a cycle later (skip_*).
    wire [`CLOG2(WPL_MAX+1)-1:0] in_ntbeats, in_nskip;
    `POP_COUNT(in_ntbeats, in_tbeats);
    `POP_COUNT(in_nskip, in_drop);

    typedef struct packed {
        logic [NW_WIDTH-1:0]                wid;
        logic [GW-1:0]                      gid;
        logic [2:0]                         size_log2;
        logic [UUID_WIDTH-1:0]              uuid;
        logic [WPL_MAX-1:0]                 beats;
        logic [L-1:0]                       mask;
        logic [L-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] src;
        logic [L-1:0][LMEM_W-1:0]           dst;
    } copy_t;

    // -----------------------------------------------------------------------
    // warp state: copy groups and fault bits
    // -----------------------------------------------------------------------

    reg  [NW-1:0][GW-1:0] open_r;
    wire [NW-1:0][GW-1:0] oldest;
    wire [NW-1:0][G-1:0][CNT_W-1:0] cnt;
    reg  [NW-1:0][1:0] faults_r;

    wire [GW-1:0] in_open     = open_r[in_wid];
    wire [GW-1:0] in_inflight = in_open - oldest[in_wid];

    // admission
    wire is_copy   = (in_args.op == CPA_OP_COPY);
    wire is_commit = (in_args.op == CPA_OP_COMMIT);
    wire is_wait   = (in_args.op == CPA_OP_WAIT);

    wire q_full, q_empty;
    wire wait_done = ~in_eop || (32'(in_inflight) <= 32'(in_args.groups));
    wire res_in_ready;

    assign in_ready = is_copy   ? ~q_full
                    : is_commit ? (~in_eop || (32'(in_inflight) < (G - 1)))
                    : (res_in_ready && wait_done);

    // each op's own ready term, so that a copy's group count does not wait
    // on a commit's or a wait's group compare
    wire copy_fire   = in_valid && is_copy && ~q_full;
    wire commit_fire = in_valid && is_commit && in_eop && (32'(in_inflight) < (G - 1));
    wire wait_fire   = in_valid && is_wait && res_in_ready && wait_done;
    wire q_push      = copy_fire && (in_tbeats != 0);

    // a beat's fill accepted: the beat is done
    wire             done_fire;
    wire [NW_WIDTH-1:0] done_wid;
    wire [GW-1:0]    done_gid;

    // a copy's dropped beats, taken off its group the cycle after it
    reg                 skip_valid_r;
    reg [NW_WIDTH-1:0]  skip_wid_r;
    reg [GW-1:0]        skip_gid_r;
    reg [`CLOG2(WPL_MAX+1)-1:0] skip_n_r;
    always @(posedge clk) begin
        if (reset) begin
            skip_valid_r <= 1'b0;
        end else begin
            skip_valid_r <= copy_fire && (| in_drop);
        end
        skip_wid_r <= in_wid;
        skip_gid_r <= in_open;
        skip_n_r   <= in_nskip;
    end

    // per group: beats admitted in, beats done or dropped out
    for (genvar w = 0; w < NW; ++w) begin : g_warp
        for (genvar g = 0; g < G; ++g) begin : g_group
            wire inc = q_push && (in_wid == NW_WIDTH'(w)) && (in_open == GW'(g));
            wire dec = done_fire && (done_wid == NW_WIDTH'(w)) && (done_gid == GW'(g));
            wire skp = skip_valid_r && (skip_wid_r == NW_WIDTH'(w)) && (skip_gid_r == GW'(g));
            reg [CNT_W-1:0] cnt_r;
            always @(posedge clk) begin
                if (reset) begin
                    cnt_r <= '0;
                end else if (inc || dec || skp) begin
                    cnt_r <= cnt_r + (inc ? CNT_W'(in_ntbeats) : CNT_W'(0)) - (dec ? CNT_W'(1) : CNT_W'(0))
                                   - (skp ? CNT_W'(skip_n_r) : CNT_W'(0));
                end
            end
            assign cnt[w][g] = cnt_r;
        end
        // the oldest committed group moves on once it has landed
        reg [GW-1:0] oldest_r;
        always @(posedge clk) begin
            if (reset) begin
                oldest_r <= '0;
            end else if ((oldest_r != open_r[w]) && (cnt[w][oldest_r] == 0)) begin
                oldest_r <= oldest_r + GW'(1);
            end
        end
        assign oldest[w] = oldest_r;
    end

    always @(posedge clk) begin
        if (reset) begin
            open_r   <= '0;
            faults_r <= '0;
        end else begin
            if (commit_fire) begin
                open_r[in_wid] <= in_open + GW'(1);
            end
            if (copy_fire) begin
                faults_r[in_wid] <= faults_r[in_wid] | in_faults;
            end
            if (wait_fire && in_eop) begin
                faults_r[in_wid] <= '0;
            end
        end
    end

    `RUNTIME_ASSERT(~commit_fire || (cnt[in_wid][in_open + GW'(1)] == 0),
        ("%t: %s copy group reused while in flight, wid=%0d", $time, INSTANCE_ID, in_wid))

    // wait results
    VX_elastic_buffer #(
        .DATAW (HDR_WIDTH + 2),
        .SIZE  (2)
    ) res_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (in_valid && is_wait && wait_done),
        .ready_in  (res_in_ready),
        .data_in   ({in_hdr, faults_r[in_wid]}),
        .data_out  ({res_hdr, res_faults}),
        .valid_out (res_valid),
        .ready_out (res_ready)
    );

    // -----------------------------------------------------------------------
    // copy queue and beat issue
    // -----------------------------------------------------------------------

    copy_t q_in, q_head;
    assign q_in.wid       = in_wid;
    assign q_in.gid       = in_open;
    assign q_in.size_log2 = in_args.size_log2;
    assign q_in.uuid      = in_uuid;
    assign q_in.beats     = in_beats;
    assign q_in.mask      = in_active;
    for (genvar k = 0; k < L; ++k) begin : g_q_in
        assign q_in.src[k] = in_src[k][`VX_CFG_MEM_ADDR_WIDTH-1:0];
        assign q_in.dst[k] = in_dst[k][LMEM_W-1:0];
    end

    wire q_pop;

    VX_fifo_queue #(
        .DATAW (`UP($bits(copy_t))),
        .DEPTH (QSIZE)
    ) copy_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (q_push),
        .pop      (q_pop),
        .data_in  (q_in),
        .data_out (q_head),
        .empty    (q_empty),
        `UNUSED_PIN (alm_empty),
        .full     (q_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // the head's next beat with an active lane
    reg [BEATW-1:0] beat_r;
    wire [WPL_MAX-1:0] beats_left = q_head.beats & ~((WPL_MAX'(1) << beat_r) - WPL_MAX'(1));
    wire [BEATW-1:0] cur_beat;
    VX_priority_encoder #(
        .N (WPL_MAX)
    ) beat_sel (
        .data_in   (beats_left),
        `UNUSED_PIN (onehot_out),
        .index_out (cur_beat),
        `UNUSED_PIN (valid_out)
    );
    wire last_beat = ((beats_left & ~(WPL_MAX'(1) << cur_beat)) == 0);

    wire [LWW-1:0] head_lw = (32'(q_head.size_log2) > LOG_W) ? LWW'(32'(q_head.size_log2) - LOG_W) : LWW'(0);

    // lane m of beat j: thread (j * L + m) >> lw, word m mod 2^lw
    wire [L-1:0] beat_mask;
    wire [L-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] beat_src;
    wire [L-1:0][LMEM_W-1:0] beat_dst;
    for (genvar m = 0; m < L; ++m) begin : g_beat
        wire [LOG_L-1:0] t = LOG_L'(((32'(cur_beat) << LOG_L) + m) >> head_lw);
        wire [`VX_CFG_MEM_ADDR_WIDTH-1:0] woff = `VX_CFG_MEM_ADDR_WIDTH'((m & ((1 << head_lw) - 1)) << LOG_W);
        assign beat_mask[m] = q_head.mask[t];
        assign beat_src[m]  = q_head.src[t] | woff;
        assign beat_dst[m]  = q_head.dst[t] | LMEM_W'(woff);
    end

    wire p_full, p_empty;
    wire [PIDX_W-1:0] p_widx;

    // a head whose lanes all failed their checks leaves without a beat
    wire head_live = (q_head.beats != 0);
    assign rd_valid = ~q_empty && head_live && ~p_full;
    assign rd_mask  = beat_mask;
    for (genvar m = 0; m < L; ++m) begin : g_rd_addr
        assign rd_addr[m] = beat_src[m][`VX_CFG_MEM_ADDR_WIDTH-1:LOG_W];
    end
    assign rd_pidx  = p_widx;
    assign rd_uuid  = q_head.uuid;

    wire rd_fire = rd_valid && rd_ready;
    assign q_pop = (rd_fire && last_beat) || (~q_empty && ~head_live);

    always @(posedge clk) begin
        if (reset) begin
            beat_r <= '0;
        end else if (rd_fire) begin
            beat_r <= last_beat ? BEATW'(0) : (cur_beat + BEATW'(1));
        end
    end

    // -----------------------------------------------------------------------
    // pending table: a beat's destinations, then its data
    // -----------------------------------------------------------------------

    typedef struct packed {
        logic [NW_WIDTH-1:0]                wid;
        logic [GW-1:0]                      gid;
        logic [2:0]                         size_log2;
        logic [UUID_WIDTH-1:0]              uuid;
        logic [L-1:0]                       mask;
        logic [L-1:0][LOG_W-1:0]            src_align;
        logic [L-1:0][LMEM_W-1:0]           dst;
    } beat_t;

    beat_t p_in, p_out;
    assign p_in.wid       = q_head.wid;
    assign p_in.gid       = q_head.gid;
    assign p_in.size_log2 = q_head.size_log2;
    assign p_in.uuid      = q_head.uuid;
    assign p_in.mask      = beat_mask;
    for (genvar m = 0; m < L; ++m) begin : g_p_in
        assign p_in.src_align[m] = beat_src[m][LOG_W-1:0];
        assign p_in.dst[m]       = beat_dst[m];
    end

    wire             f_release;
    wire [PIDX_W-1:0] f_pidx;

    VX_allocator #(
        .SIZE (PSIZE)
    ) pending_alloc (
        .clk          (clk),
        .reset        (reset),
        .acquire_en   (rd_fire),
        .acquire_addr (p_widx),
        .release_en   (f_release),
        .release_addr (f_pidx),
        .empty        (p_empty),
        .full         (p_full)
    );

    // the fill stage reads a landed beat's entry and data
    wire l_empty, l_pop;
    wire [PIDX_W-1:0] l_head;

    VX_fifo_queue #(
        .DATAW (PIDX_W),
        .DEPTH (PSIZE)
    ) landed_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (rsp_valid && rsp_eop),
        .pop      (l_pop),
        .data_in  (rsp_pidx),
        .data_out (l_head),
        .empty    (l_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    VX_dp_ram #(
        .DATAW    ($bits(beat_t)),
        .SIZE     (PSIZE),
        .OUT_REG  (1),
        .RDW_MODE ("R")
    ) beat_ram (
        .clk   (clk),
        .reset (reset),
        .read  (l_pop),
        .write (rd_fire),
        .wren  (1'b1),
        .waddr (p_widx),
        .wdata (p_in),
        .raddr (l_head),
        .rdata (p_out)
    );

    wire [L-1:0][W*8-1:0] f_data;

    VX_dp_ram #(
        .DATAW    (L * W * 8),
        .SIZE     (PSIZE),
        .WRENW    (L),
        .OUT_REG  (1),
        .RDW_MODE ("R")
    ) data_ram (
        .clk   (clk),
        .reset (reset),
        .read  (l_pop),
        .write (rsp_valid),
        .wren  (rsp_mask),
        .waddr (rsp_pidx),
        .wdata (rsp_data),
        .raddr (l_head),
        .rdata (f_data)
    );

    reg              s1_valid;
    reg [PIDX_W-1:0] s1_pidx;
    wire fill_fire = fill_valid && fill_ready;
    assign l_pop = ~l_empty && (~s1_valid || fill_fire);

    always @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
        end else if (l_pop) begin
            s1_valid <= 1'b1;
        end else if (fill_fire) begin
            s1_valid <= 1'b0;
        end
        if (l_pop) begin
            s1_pidx <= l_head;
        end
    end

    // the fill: each lane's word rotated from its source to its destination
    // offset, min(S, W) bytes written
    wire [LOG_W:0] f_wsize_log2 = (32'(p_out.size_log2) > LOG_W) ? (LOG_W+1)'(LOG_W) : (LOG_W+1)'(p_out.size_log2);
    wire [W:0]   f_one   = (W+1)'(1) << (32'(1) << f_wsize_log2);
    wire [W-1:0] f_bytes = W'(f_one - (W+1)'(1));
    for (genvar m = 0; m < L; ++m) begin : g_fill
        wire [LOG_W-1:0] dst_align = p_out.dst[m][LOG_W-1:0];
        wire [LOG_W-1:0] rot = dst_align - p_out.src_align[m];
        assign fill_data[m]   = (f_data[m] << (32'(rot) * 8)) | (f_data[m] >> ((W - 32'(rot)) * 8));
        assign fill_byteen[m] = f_bytes << dst_align;
        assign fill_addr[m]   = LMEM_WBASE | LSU_ADDR_WIDTH'(p_out.dst[m][LMEM_W-1:LOG_W]);
    end
    assign fill_valid = s1_valid;
    assign fill_mask  = p_out.mask;
    assign fill_uuid  = p_out.uuid;

    assign f_release = fill_fire;
    assign f_pidx    = s1_pidx;
    assign done_fire = fill_fire;
    assign done_wid  = p_out.wid;
    assign done_gid  = p_out.gid;

    assign busy = ~q_empty || ~p_empty || res_valid;

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (in_fire) begin
            `TRACE(2, ("%t: %s cpa-in: wid=%0d, op=%0d, eop=%b, open=%0d, inflight=%0d, faults=%b (#%0d)\n",
                $time, INSTANCE_ID, in_wid, in_args.op, in_eop, in_open, in_inflight, faults_r[in_wid], in_uuid))
        end
        if (rd_fire) begin
            `TRACE(2, ("%t: %s cpa-beat: wid=%0d, gid=%0d, beat=%0d, mask=%b, pidx=%0d (#%0d)\n",
                $time, INSTANCE_ID, q_head.wid, q_head.gid, cur_beat, beat_mask, p_widx, q_head.uuid))
        end
        if (fill_fire) begin
            `TRACE(2, ("%t: %s cpa-fill: wid=%0d, gid=%0d, mask=%b, pidx=%0d (#%0d)\n",
                $time, INSTANCE_ID, p_out.wid, p_out.gid, p_out.mask, s1_pidx, p_out.uuid))
        end
    end
`endif

endmodule

`endif // VX_CFG_EXT_CPA_ENABLE
