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

// DXA SMEM Writer — OOO direct drain.
//
// Receives CLs directly from gmem_req on the `sw_*` channel, no rsp_buf
// in the middle. The pend slot is filled asynchronously by whatever rsp
// (real or OOB-synthetic) gmem_req presents. A transfer's final bus packet
// carries notify_smem_done, so it must follow every other line of it:
//   CTXS = 1: the CL marked `last` is held in `defer_*_r` until all other CLs
//             have released, then promoted to the fill buffer.
//   CTXS > 1: lines drain in arrival order, and the line that leaves its
//             context empty (ctx_last) completes the transfer. `defer_*_r` is
//             then a second line slot behind pend.
//
// Drain: pend → barrel-shift → fb_data_r → SMEM_WORD beats.
// 1 SMEM-word/cycle steady state.

`include "VX_define.vh"

module VX_dxa_smem_wr import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter CL_SIZE         = `VX_CFG_L2_WORD_SIZE,
    parameter SMEM_WORD_SIZE  = DXA_LMEM_WORD_SIZE,
    parameter SMEM_ADDR_WIDTH = DXA_LMEM_ADDR_W,
    parameter GMEM_DATAW      = CL_SIZE * 8,
    parameter CTXS            = 1,
    // SMEM bus output buffer (`TO_OUT_BUF_*` encoding); 0 drives the bus
    // straight from the drain.
    parameter OUT_BUF         = 0,
    localparam CTX_W          = `LOG2UP(CTXS),
    localparam CL_OFF_BITS    = `CLOG2(CL_SIZE),
    localparam SEQ_W          = DXA_LINE_CNT_W
) (
    input  wire                        clk,
    input  wire                        reset,
    input  wire                        transfer_active,
    input  wire                        transfer_start,

    // cfill of the CL on the sw channel.
    input  wire [31:0]                 cfill,

    // Per-context metadata for SMEM bus tag + completion attr.
    input  dxa_ctx_meta_t [CTXS-1:0]   ctx_meta,

    // Direct drain channel (from gmem_req).
    input  wire                        sw_valid,
    output wire                        sw_ready,
    input  wire [GMEM_DATAW-1:0]       sw_data,
    input  wire [DXA_SMEM_ADDR_W-1:0]  sw_smem_byte_addr, // tiled: {K-row, N}
    input  wire [CL_OFF_BITS-1:0]      sw_byte_offset,
    input  wire [CL_OFF_BITS:0]        sw_valid_length,
    input  wire                        sw_oob,
    input  wire                        sw_last,
    input  wire [SEQ_W-1:0]            sw_outstanding,
    input  wire [CTX_W-1:0]            sw_ctx,      // transfer context of the CL
    input  wire [CTXS-1:0]             ctx_last,    // every line issued, one left in flight

    // A line drained, and its context (to gmem_req).
    output wire                        release_en,
    output wire [CTX_W-1:0]            release_ctx,

    // SMEM bus interface (writes only).
    VX_mem_bus_if.master               smem_bus_if,
    // the row buffer holds a head, going or held (DXA_LMEM_ROW)
    output wire                        smem_head,

    // Completion.
    output wire                        transfer_done,
    output wire [CTX_W-1:0]            done_ctx,
    output wire [31:0]                 wr_done_count,
    output wire                        smem_req_fire,

    // Multicast (always available; active when is_multicast is set).
    input  wire                        is_multicast,
    input  wire [`VX_CFG_NUM_WARPS-1:0]       cta_mask,
    input  wire [31:0]                 smem_stride,

    // K-major scatter mode (stable per transfer):
    //   dest_kmajor=1 → drain one element (elem_bytes wide) per SMEM beat,
    //   with per-beat addr += per_lane_stride_bytes. byteen masks all bytes
    //   except the `elem_bytes`-wide window at the current in-word offset.
    input  wire                        dest_kmajor,
    input  wire [15:0]                 per_lane_stride_bytes,
    input  wire [3:0]                  elem_bytes,

    // Tiled (Flat/BlockMajor) scatter geometry (stable per transfer). When
    // dest_mode is Flat/BlockMajor the per-element SMEM byte address is the
    // bbuf-native index dxa_tiled_dest_byte(k_row, n), drained 1 element/beat
    // like K-major but with a permuted (non-uniform) destination.
    input  wire [1:0]                  dest_mode,
    input  wire [3:0]                  lg_ratio,
    input  wire [3:0]                  lg_tcN,
    input  wire [3:0]                  lg_nsteps,
    input  wire [3:0]                  lg_bkK,
    input  wire [DXA_SMEM_ADDR_W-1:0]  smem_base    // tile SMEM byte base

`ifdef PERF_ENABLE
    ,
    output wire [31:0]                 perf_lmem_writes
`endif
);
    localparam SMEM_OFF_W   = `CLOG2(SMEM_WORD_SIZE);
    localparam SMEM_DATAW   = SMEM_WORD_SIZE * 8;
    localparam FILL_CAP     = CL_SIZE + SMEM_WORD_SIZE;
    localparam FILL_W       = `CLOG2(FILL_CAP + 1);
    // Positioning is split fine (intra-word, at capture) + coarse (whole-word, at
    // fb-load) so no single-cycle barrel spans the full FILL_CAP.
    localparam SMEM_DATAW_LOG = SMEM_OFF_W + 3;
    localparam SMEM_WORDS_CAP = (FILL_CAP + SMEM_WORD_SIZE - 1) / SMEM_WORD_SIZE;
    localparam COARSE_W       = `CLOG2(SMEM_WORDS_CAP + 1);

    localparam ENGINE_VALUE_W = DXA_LMEM_ENGINE_TAG_W - UUID_WIDTH;
    localparam SMEM_TAG_VALUE_W = DXA_LMEM_TAG_W - UUID_WIDTH;

    // ════════════════════════════════════════════════════════════════════
    // Per-transfer descriptor snapshot. These fields are constant from
    // transfer_start until completion, and the first CL arrives only after
    // the GMEM round-trip; registering them locally keeps every beat-rate
    // cone sourced at local registers instead of routing from the
    // setup/addr-gen configuration registers on every beat.
    // ════════════════════════════════════════════════════════════════════
    reg [1:0]                 dest_mode_q;
    reg                       dest_kmajor_q;
    reg [3:0]                 elem_bytes_q;
    reg [3:0]                 lg_ratio_q, lg_tcN_q, lg_nsteps_q, lg_bkK_q;
    reg [DXA_SMEM_ADDR_W-1:0] smem_base_q;
    reg [DXA_SMEM_ADDR_W-1:0] per_lane_stride_q;
    always @(posedge clk) begin
        dest_mode_q       <= dest_mode;
        dest_kmajor_q     <= dest_kmajor;
        elem_bytes_q      <= elem_bytes;
        lg_ratio_q        <= lg_ratio;
        lg_tcN_q          <= lg_tcN;
        lg_nsteps_q       <= lg_nsteps;
        lg_bkK_q          <= lg_bkK;
        smem_base_q       <= smem_base;
        per_lane_stride_q <= DXA_SMEM_ADDR_W'(per_lane_stride_bytes);
    end

    // ════════════════════════════════════════════════════════════════════
    // Scatter mode: K-major (uniform stride) OR tiled Flat/BlockMajor
    // (permuted dest). Both drain 1 element/beat (vs row-major streaming).
    // ════════════════════════════════════════════════════════════════════
    wire dest_tiled = (dest_mode_q == DXA_DEST_FLAT) || (dest_mode_q == DXA_DEST_BLOCKMAJOR);
    wire scatter    = dest_kmajor_q || dest_tiled;
    // esize = log2(elem_bytes), for the tiled destination formula.
    wire [3:0] esize = (elem_bytes_q == 4'd8) ? 4'd3
                     : (elem_bytes_q == 4'd4) ? 4'd2
                     : (elem_bytes_q == 4'd2) ? 4'd1 : 4'd0;

    // Incremental tiled addressing: within a transfer, n advances by one per
    // drain beat and dxa_tiled_dest_byte is affine in n inside an n-block, so
    // the per-beat byte delta is one of two per-transfer constants (in-block
    // step, block-wrap step). Deriving them once here removes the per-beat
    // permute from the drain path entirely; the full permute runs only once
    // per CL at capture (sw_dest_addr below).
    //   FLAT:        step = 1 << (lg_ratio+esize)
    //                wrap = ((1 << (2*lg_tcN+1)) - (tcN-1)) << (lg_ratio+esize)
    //   BlockMajor:  step = 1 << (lg_bkK+esize)
    //                wrap = ((1 << lg_tcN) - (tcN-1)) << (lg_bkK+esize)  (= step)
    reg [15:0]                tcn_mask_q;
    reg [DXA_SMEM_ADDR_W-1:0] tiled_step_q;
    reg [DXA_SMEM_ADDR_W-1:0] tiled_wrap_q;
    reg [4:0]                 calc_sh2_q;
    reg [15:0]                intra_khi_mask_q, intra_klo_mask_q;
    reg [4:0]                 intra_khi_sh_q, intra_n_sh_q;
    reg [3:0]                 esize_q;
    // A tiled line's place is {K-row, N}, N lg_tcN + lg_nsteps bits wide.
    reg [3:0]                 lg_row_q;
    reg [DXA_SMEM_ADDR_W-1:0] n_mask_q;
    wire is_flat_w = (dest_mode_q == DXA_DEST_FLAT);
    wire [15:0] tcn_mask_w = (16'd1 << lg_tcN_q) - 16'd1;
    wire [4:0] step_sh_w = is_flat_w ? (5'(lg_ratio_q) + 5'(esize))
                                     : (5'(lg_bkK_q) + 5'(esize));
    wire [DXA_SMEM_ADDR_W-1:0] wrap_elems_w = is_flat_w
        ? ((DXA_SMEM_ADDR_W'(1) << (5'(lg_tcN_q) + 5'(lg_tcN_q) + 5'd1)) - DXA_SMEM_ADDR_W'(tcn_mask_w))
        : ((DXA_SMEM_ADDR_W'(1) << lg_tcN_q) - DXA_SMEM_ADDR_W'(tcn_mask_w));
    always @(posedge clk) begin
        tcn_mask_q   <= tcn_mask_w;
        tiled_step_q <= DXA_SMEM_ADDR_W'(1) << step_sh_w;
        tiled_wrap_q <= wrap_elems_w << step_sh_w;
        // block-index shift of the per-CL dest calc (stage 2 below):
        //   FLAT: 2*lg_tcN+1+lg_ratio+esize   BM: lg_tcN+lg_bkK+esize
        calc_sh2_q   <= is_flat_w
            ? (5'(lg_tcN_q) + 5'(lg_tcN_q) + 5'd1 + 5'(lg_ratio_q) + 5'(esize))
            : (5'(lg_tcN_q) + 5'(lg_bkK_q) + 5'(esize));
        // intra-block term of the per-CL dest calc (stage 1 below), as disjoint
        // k/n bit fields shifted into place:
        //   FLAT: k[hi] << (lg_tcN+esize) | n_in << (lg_ratio+esize) | k[lo] << esize
        //         hi = ((2 << lg_tcN) - 1) << lg_ratio, lo = (1 << lg_ratio) - 1
        //   BM:   n_in << (lg_bkK+esize) | k[lo] << esize, lo = (1 << lg_bkK) - 1
        intra_khi_mask_q <= is_flat_w ? (((16'd2 << lg_tcN_q) - 16'd1) << lg_ratio_q) : 16'd0;
        intra_khi_sh_q   <= 5'(lg_tcN_q) + 5'(esize);
        intra_n_sh_q     <= step_sh_w;
        intra_klo_mask_q <= (16'd1 << (is_flat_w ? lg_ratio_q : lg_bkK_q)) - 16'd1;
        esize_q          <= esize;
        lg_row_q         <= lg_tcN_q + lg_nsteps_q;
        n_mask_q         <= (DXA_SMEM_ADDR_W'(1) << (lg_tcN_q + lg_nsteps_q)) - DXA_SMEM_ADDR_W'(1);
    end

    // ════════════════════════════════════════════════════════════════════
    // Cfill replication (for OOB CLs)
    // ════════════════════════════════════════════════════════════════════
    wire [GMEM_DATAW-1:0] cfill_replicated;
    for (genvar i = 0; i < CL_SIZE / 4; ++i) begin : g_cfill
        assign cfill_replicated[i*32 +: 32] = cfill;
    end

    // ════════════════════════════════════════════════════════════════════
    // Pending slot (1-deep skid from sw channel).
    // ════════════════════════════════════════════════════════════════════
    reg                       pend_valid_r;
    reg [DXA_SMEM_ADDR_W-1:0] pend_smem_byte_addr_r;
    reg [CL_OFF_BITS:0]       pend_valid_length_r;
    // Tiled scatter: the CL's raw (k, n) captured from the sw channel, its n
    // phase within an n-block, and the element-0 destination computed by the
    // shared permute one cycle after capture (pend_calc_r marks it pending;
    // fb-load waits on it — a CL drains over many beats, so the extra cycle
    // is off the steady state).
    reg [DXA_SMEM_ADDR_W-1:0] pend_k_r, pend_n_r;
    reg [DXA_SMEM_ADDR_W-1:0] pend_dest_addr_r;
    reg [15:0]                pend_n_in_r;
    reg                       pend_calc_r;
    reg                       pend_addr_rdy_r;
    // Fine-positioned payload; pend_coarse_r is the whole-word residual applied at
    // fb-load. Width FILL_CAP (CL + one SMEM word of in-word-offset headroom).
    reg [FILL_CAP*8-1:0]      pend_data_r;
    reg [COARSE_W-1:0]        pend_coarse_r;

    // ════════════════════════════════════════════════════════════════════
    // Second line slot. CTXS = 1: holds the CL marked `last` while other CLs
    // drain ahead of it. CTXS > 1: takes a CL while pend is occupied.
    // ════════════════════════════════════════════════════════════════════
    reg                       defer_valid_r;
    reg [DXA_SMEM_ADDR_W-1:0] defer_smem_byte_addr_r;
    reg [CL_OFF_BITS:0]       defer_valid_length_r;
    reg [FILL_CAP*8-1:0]      defer_data_r;   // fine-positioned (see pend_data_r)
    reg [COARSE_W-1:0]        defer_coarse_r; // coarse word count (see pend_coarse_r)
    reg [DXA_SMEM_ADDR_W-1:0] defer_k_r, defer_n_r;
    reg [DXA_SMEM_ADDR_W-1:0] defer_dest_addr_r;
    reg [15:0]                defer_n_in_r;
    reg                       defer_calc_r;
    reg                       defer_addr_rdy_r;

    // ════════════════════════════════════════════════════════════════════
    // Drain fill buffer
    // ════════════════════════════════════════════════════════════════════
    reg                        fb_active_r;
    wire                       fb_last;  // its drain completes the transfer
    wire [CTX_W-1:0]           fb_ctx;   // its transfer context
    wire dxa_ctx_meta_t        fb_meta;  // and that context's metadata
    wire dxa_ctx_meta_t        fb_load_meta; // the metadata of the line loading into fb
    reg [FILL_CAP*8-1:0]       fb_data_r;
    reg [FILL_W-1:0]           fb_level_r;
    reg [SMEM_ADDR_WIDTH-1:0]  fb_word_addr_r;
    reg [SMEM_OFF_W-1:0]       fb_byte_offset_r;
    reg [SMEM_ADDR_WIDTH-1:0]  fb_start_word_r;
    // K-major scatter state: per-beat target byte address (this CL's
    // element-0 destination plus N*per_lane_stride per beat).
    reg [DXA_SMEM_ADDR_W-1:0] fb_byte_addr_r;
    // K-major read offset (bytes into fb_data_r), advances by elem_bytes per
    // beat. A read pointer instead of a per-beat shift of fb_data_r keeps a
    // variable barrel shift out of the fb_data_r path.
    reg [CL_OFF_BITS-1:0]     km_rd_off_r;
    // Tiled scatter (Flat/BlockMajor): the per-element SMEM destination is the
    // bbuf-native permuted index, not a uniform stride. fb_byte_addr_r holds
    // it directly (loaded with the CL's precomputed element-0 dest, advanced
    // by the step/wrap constants per beat); the in-block phase counter and
    // its registered wrap flag pick which constant applies.
    reg [15:0]                fb_n_in_r;
    reg                       fb_n_wrap_r;

    // K-major/tiled drain quantum (in bytes) = 1 element per beat in scatter
    // mode, SMEM_WORD_SIZE bytes per beat in row-major streaming mode.
    wire [FILL_W-1:0] drain_q_bytes = scatter ? FILL_W'(elem_bytes_q) : FILL_W'(SMEM_WORD_SIZE);
    // Effective per-element SMEM byte address: both scatter sub-modes read
    // the fb_byte_addr_r accumulator.
    wire [SMEM_OFF_W-1:0] km_in_word_off = fb_byte_addr_r[SMEM_OFF_W-1:0];
    wire [SMEM_ADDR_WIDTH-1:0] km_word_addr = SMEM_ADDR_WIDTH'(fb_byte_addr_r >> SMEM_OFF_W);

    // ════════════════════════════════════════════════════════════════════
    // Drain-side combinational
    // ════════════════════════════════════════════════════════════════════
    // Mode-aware drain accounting.
    //   Row-major:  word at a time, possibly with a trailing partial word.
    //   K-major:    one element at a time, no partials (valid_length is a
    //               multiple of elem_bytes by descriptor invariant).
    wire has_full_word    = (fb_level_r >= drain_q_bytes);
    wire has_last_partial = !scatter && !has_full_word && (fb_level_r > 0);
    wire drain_valid      = fb_active_r && (has_full_word || has_last_partial);
    wire drain_will_empty = (fb_level_r <= drain_q_bytes);

    wire smem_wr_ready_internal;
    wire drain_fire = drain_valid && smem_wr_ready_internal;
    wire drain_emptying_now = drain_fire && drain_will_empty;
    wire fb_will_be_empty   = drain_emptying_now || ~fb_active_r;

    // SMEM word data and byteen from fill buffer.
    //
    // Row-major (default): fb_data_r is pre-shifted at load to start at the
    //   destination in-word offset; per beat we emit SMEM_WORD bytes with a
    //   leading/trailing mask. is_first_word covers the leading mask;
    //   trailing-tail bytes are masked by `byte_has_data` running out.
    //
    // K-major scatter: fb_data_r holds source bytes starting at element 0;
    //   per beat we emit one element worth of bytes shifted to km_in_word_off
    //   and a byteen of `elem_bytes` contiguous ones at that offset.
    wire is_first_word = (fb_word_addr_r == fb_start_word_r);

    // Per-beat element bytes: the 64-bit window at km_rd_off_r (a moving read
    // pointer, not a shifted register), then scattered to km_in_word_off below.
    // elem_bytes ≤ 8, so a 64-bit window covers the live element.
    wire [$clog2(FILL_CAP*8)-1:0] km_rd_bit = ($clog2(FILL_CAP*8))'({km_rd_off_r, 3'b000});
    wire [63:0] km_elem_bytes_slice = fb_data_r[km_rd_bit +: 64];
    wire [SMEM_DATAW-1:0] km_elem_data_shifted =
        SMEM_DATAW'(km_elem_bytes_slice) << ({3'b000, km_in_word_off} << 3);

    // Row-major word data and byte enables, in the WGMMA swizzled layout when
    // the line's transfer asks for it (below).
    wire [SMEM_DATAW-1:0]     rm_data;
    wire [SMEM_WORD_SIZE-1:0] rm_byteen;

    wire [SMEM_DATAW-1:0] fb_word_data = scatter ? km_elem_data_shifted : rm_data;

    // K-major byteen: `elem_bytes` contiguous bytes at km_in_word_off.
    wire [SMEM_WORD_SIZE-1:0] km_elem_mask_raw =
        SMEM_WORD_SIZE'((SMEM_WORD_SIZE'(1) << elem_bytes_q) - SMEM_WORD_SIZE'(1));
    wire [SMEM_WORD_SIZE-1:0] km_byteen = km_elem_mask_raw << km_in_word_off;

    wire [SMEM_WORD_SIZE-1:0] rm_byteen_lin;
    for (genvar i = 0; i < SMEM_WORD_SIZE; ++i) begin : g_byteen
        wire byte_has_data = (FILL_W'(i) < fb_level_r);
        if (i < SMEM_WORD_SIZE - 1) begin : g_with_offset
            wire byte_is_offset = is_first_word && (SMEM_OFF_W'(i) < fb_byte_offset_r);
            assign rm_byteen_lin[i] = byte_has_data && !byte_is_offset;
        end else begin : g_no_offset
            assign rm_byteen_lin[i] = byte_has_data;
        end
    end

    wire [SMEM_WORD_SIZE-1:0] fb_word_byteen = scatter ? km_byteen : rm_byteen;

    // ════════════════════════════════════════════════════════════════════
    // sw-channel accept + load scheduling
    // ════════════════════════════════════════════════════════════════════
    //
    // The arriving sw CL is captured into pend or into defer (sw_to_defer), and
    // a fill-empty boundary loads fb from one of the two. Every CL is captured
    // first (no combinational sw→fb bypass), so the fb-load source is always a
    // register; only the shallow coarse shift is on the load path. The extra
    // cycle is at fill-empty boundaries only.
    wire sw_to_defer;
    wire load_pend_to_fb;
    wire promote_defer;

    wire sw_accept     = sw_valid && sw_ready;
    wire sw_defer_path = sw_accept && sw_to_defer;
    wire sw_pend_path  = sw_accept && ~sw_to_defer;

    // Tiled loads additionally wait for the slot's dest-addr calc pipeline
    // (2 cycles after capture) to complete.
    wire pend_addr_ok  = pend_addr_rdy_r;
    wire defer_addr_ok = defer_addr_rdy_r;

    // fb-load source select (pend preferred over a promoted defer).
    wire use_pend_for_fb  = load_pend_to_fb;
    wire use_defer_for_fb = promote_defer && ~use_pend_for_fb;
    wire fb_load_now      = use_pend_for_fb || use_defer_for_fb;

    if (CTXS == 1) begin : g_ctx1
        // The `last` CL goes to defer while other CLs are outstanding, all
        // others to pend.
        assign sw_to_defer = sw_valid && sw_last && (sw_outstanding > SEQ_W'(1));
        assign sw_ready    = sw_to_defer ? ~defer_valid_r : ~pend_valid_r;

        // Deferred-CL promotion to fb: fires when fb is emptying and we are
        // about to be down to 1 outstanding (= just the deferred).
        // Equivalent: sw_outstanding == 2 && drain_emptying_now, or
        // sw_outstanding == 1 with fb idle (no other CL in flight).
        assign promote_defer = defer_valid_r && defer_addr_ok && fb_will_be_empty && ~pend_valid_r
                            && ((sw_outstanding == SEQ_W'(1))
                                || (sw_outstanding == SEQ_W'(2) && drain_emptying_now));
        assign load_pend_to_fb = pend_valid_r && pend_addr_ok && fb_will_be_empty;

        reg pend_last_r, fb_last_r;
        always @(posedge clk) begin
            if (reset || transfer_start) begin
                fb_last_r <= 1'b0;
            end else begin
                if (sw_pend_path) begin
                    pend_last_r <= sw_last;
                end
                if (fb_load_now) begin
                    fb_last_r <= use_pend_for_fb ? pend_last_r : 1'b1; // promoted defer is the last
                end
            end
        end
        assign fb_last = fb_last_r;
        assign fb_ctx  = '0;
        assign fb_meta = ctx_meta[0];
        assign fb_load_meta = ctx_meta[0];
        `UNUSED_VAR (sw_ctx)
        `UNUSED_VAR (ctx_last)
    end else begin : g_ctxn
        // A CL goes to pend when it is free, else to defer. Holding a second
        // CL keeps the drain fed across a CL that drains in one or two beats.
        // Both slots full stalls the channel, and either one drains
        // through fb without waiting for a CL still to come.
        assign sw_to_defer = pend_valid_r;
        assign sw_ready    = ~(pend_valid_r && defer_valid_r);

        // The older slot loads first.
        reg  defer_older_r;
        wire take_defer = defer_valid_r && (~pend_valid_r || defer_older_r);
        assign promote_defer   = take_defer && defer_addr_ok && fb_will_be_empty;
        assign load_pend_to_fb = pend_valid_r && ~take_defer && pend_addr_ok && fb_will_be_empty;

        // The metadata is captured with the line, which keeps the context select
        // off the SMEM write path; it is stable while the context has lines.
        reg [CTX_W-1:0] pend_ctx_r, defer_ctx_r, fb_ctx_r;
        dxa_ctx_meta_t  fb_meta_r;
        wire [CTX_W-1:0] fb_load_ctx = use_pend_for_fb ? pend_ctx_r : defer_ctx_r;
        always @(posedge clk) begin
            if (sw_pend_path) begin
                pend_ctx_r    <= sw_ctx;
                defer_older_r <= 1'b1;
            end
            if (sw_defer_path) begin
                defer_ctx_r   <= sw_ctx;
                defer_older_r <= 1'b0;
            end
            if (fb_load_now) begin
                fb_ctx_r  <= fb_load_ctx;
                fb_meta_r <= ctx_meta[fb_load_ctx];
            end
        end
        // Stable while a beat stalls: no other line can release meanwhile, and
        // a newly issued line raises the count before or with the issued flag.
        assign fb_last = ctx_last[fb_ctx_r];
        assign fb_ctx  = fb_ctx_r;
        assign fb_meta = fb_meta_r;
        assign fb_load_meta = ctx_meta[fb_load_ctx];
        `UNUSED_VAR (sw_last)
        `UNUSED_VAR (sw_outstanding)
    end

    // Apply the coarse whole-word shift the capture stage deferred; with the fine
    // shift already in pend/defer this fully positions the payload.
    wire [FILL_CAP*8-1:0]      fb_load_fine            = use_pend_for_fb ? pend_data_r : defer_data_r;
    wire [COARSE_W-1:0]        fb_load_coarse          = use_pend_for_fb ? pend_coarse_r : defer_coarse_r;
    wire [FILL_CAP*8-1:0]      fb_load_data            = fb_load_fine >> {fb_load_coarse, {SMEM_DATAW_LOG{1'b0}}};
    wire [DXA_SMEM_ADDR_W-1:0] fb_load_smem_byte_addr  = use_pend_for_fb ? pend_smem_byte_addr_r : defer_smem_byte_addr_r;
    wire [CL_OFF_BITS:0]       fb_load_valid_length    = use_pend_for_fb ? pend_valid_length_r : defer_valid_length_r;
    wire [DXA_SMEM_ADDR_W-1:0] fb_load_dest_addr       = use_pend_for_fb ? pend_dest_addr_r : defer_dest_addr_r;
    wire [15:0]                fb_load_n_in            = use_pend_for_fb ? pend_n_in_r : defer_n_in_r;

    wire [SMEM_OFF_W-1:0]      new_smem_byte_off = fb_load_smem_byte_addr[SMEM_OFF_W-1:0];
    wire [SMEM_ADDR_WIDTH-1:0] new_start_word    = SMEM_ADDR_WIDTH'(fb_load_smem_byte_addr >> SMEM_OFF_W);
    //   Row-major fill level = leading-offset padding + valid bytes.
    //   K-major fill level   = exactly valid_length (each elem drained alone).
    wire [FILL_W-1:0]          new_fill_level    =
        scatter ? FILL_W'(fb_load_valid_length)
                : (FILL_W'(new_smem_byte_off) + FILL_W'(fb_load_valid_length));

    // Positioning drops the CL byte_offset and lands bytes at their destination;
    // POS_BIAS keeps the amount non-negative. sw_pos_amt splits into fine
    // (capture) + coarse (fb-load), bit-identical to the one byte-shift but with
    // neither stage barreling the full FILL_CAP.
    localparam POS_BIAS = SMEM_WORD_SIZE - 1;
    // Positioning amount = POS_BIAS (≤ SMEM_WORD_SIZE-1) + byte_offset (≤ CL_SIZE-1),
    // less the SMEM in-word offset. With wide SMEM words (XLEN=64 → SMEM_WORD_SIZE
    // up to 256B) POS_BIAS+byte_offset exceeds 8 bits, so size to FILL_W to avoid
    // wrap (which would mis-shift word-aligned rows and drop their data).
    wire [SMEM_OFF_W-1:0] sw_smem_off = sw_smem_byte_addr[SMEM_OFF_W-1:0];
    wire [FILL_W-1:0] sw_pos_amt = scatter
        ? (FILL_W'(POS_BIAS) + FILL_W'(sw_byte_offset))
        : ((FILL_W'(POS_BIAS) + FILL_W'(sw_byte_offset)) - FILL_W'(sw_smem_off));
    // Fine = intra-word bytes (capture barrel); coarse = whole words (at fb-load).
    wire [SMEM_OFF_W-1:0] sw_fine_amt   = sw_pos_amt[SMEM_OFF_W-1:0];
    wire [COARSE_W-1:0]   sw_coarse_amt = COARSE_W'(sw_pos_amt >> SMEM_OFF_W);
    // Per-CL element-0 tiled destination — the only place the full permute
    // runs; drain beats advance fb_byte_addr_r by the precomputed step/wrap
    // constants. The permute is deeper than one cycle (two nested shift-add
    // trees), so it is pipelined over two: stage 1 decomposes the (k, n)
    // captured the cycle before and folds every element-granular term into
    // an esize-scaled intra term; stage 2 shifts the block index by the
    // registered constant and sums with the base. Per-CL rate makes the
    // latency free (a CL drains over many beats); captures are at least a
    // cycle apart, so one shared pipeline serves both slots, pend first.
    wire calc_pend  = pend_calc_r;
    wire calc_defer = defer_calc_r && ~pend_calc_r;
    wire [15:0] calc_k = 16'(calc_pend ? pend_k_r : defer_k_r);
    wire [15:0] calc_n = 16'(calc_pend ? pend_n_r : defer_n_r);

    wire [15:0] calc_n_blk   = calc_n >> lg_tcN_q;
    wire [15:0] calc_n_in    = calc_n & tcn_mask_q;
    wire [15:0] f_k_word     = calc_k >> lg_ratio_q;
    wire [15:0] f_k_blk      = f_k_word >> (lg_tcN_q + 4'd1);
    wire [15:0] b_k_blk      = calc_k >> lg_bkK_q;

    wire [15:0] calc_k_blk = is_flat_w ? f_k_blk : b_k_blk;
    wire [31:0] calc_blk_w   = (32'(calc_k_blk) << lg_nsteps_q) + 32'(calc_n_blk);
    // the masked fields are disjoint, so the nested shift-adds are one OR
    wire [31:0] calc_intra_w = (32'(calc_k & intra_khi_mask_q) << intra_khi_sh_q)
                             | (32'(calc_n_in) << intra_n_sh_q)
                             | (32'(calc_k & intra_klo_mask_q) << esize_q);

    reg [31:0] calc_blk_r, calc_intra_r;
    reg        calc2_valid_r, calc2_pend_r;
    wire [DXA_SMEM_ADDR_W-1:0] calc_dest_addr = smem_base_q
        + DXA_SMEM_ADDR_W'((calc_blk_r << calc_sh2_q) + calc_intra_r);

    wire [DXA_SMEM_ADDR_W-1:0] sw_k_row = sw_smem_byte_addr >> lg_row_q;
    wire [DXA_SMEM_ADDR_W-1:0] sw_n_base = sw_smem_byte_addr & n_mask_q;
    // N's phase in its n-block (tcN divides the row).
    wire [15:0] sw_n_in = 16'(sw_smem_byte_addr) & tcn_mask_q;

    wire [GMEM_DATAW-1:0] sw_payload      = sw_oob ? cfill_replicated : sw_data;
    wire [FILL_CAP*8-1:0] sw_padded       = (FILL_CAP*8)'(sw_payload) << (POS_BIAS*8);
    // Capture applies the fine shift only; coarse follows at fb-load.
    wire [FILL_CAP*8-1:0] sw_fine_shifted = sw_padded >> {sw_fine_amt, 3'b000};

    // ════════════════════════════════════════════════════════════════════
    // Sequential update
    // ════════════════════════════════════════════════════════════════════
    // With several contexts a new transfer starts beside draining lines.
    wire line_reset = reset || ((CTXS == 1) && transfer_start);

    // The WGMMA swizzled layout (VX_CFG_TCU_SWIZZLE_ENABLE): a word is one LMEM
    // bank row of SWZ_COLS K-slices, and the slice in column c of bank row q
    // lands in column c ^ (q mod SWZ_COLS). A multicast receiver is a whole
    // number of slot pitches away, each a multiple of SWZ_COLS rows, so the
    // word address before the replay offset gives every receiver's q mod SWZ_COLS.
    localparam SWZ_COLS = TCU_SWZ_COLS;
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    wire swz_line = fb_meta.swizzle;
    wire swz_load_line = fb_load_meta.swizzle;
`else
    wire swz_line = 1'b0;
    wire swz_load_line = 1'b0;
`endif
    `UNUSED_VAR (fb_load_meta) // only its swizzle flag is read
    if (SWZ_COLS > 1) begin : g_swizzle
        localparam SWZ_COLS_W = $clog2(SWZ_COLS);
        localparam SLICE_SIZE = SMEM_WORD_SIZE / SWZ_COLS;
        `STATIC_ASSERT (SMEM_WORD_SIZE == LMEM_DMA_DATA_SIZE, ("a DXA SMEM word must be one LMEM bank row"))
        `STATIC_ASSERT ((LMEM_SLOT_ALIGN % (SMEM_WORD_SIZE * SWZ_COLS)) == 0,
                        ("the CTA slot pitch must keep the swizzle's period"))
        // The key is registered, with the line's flag folded in, so the
        // permutation's select comes straight from a register: it steps with
        // fb_word_addr_r and is 0 for a line that is not swizzled.
        reg [SWZ_COLS_W-1:0] swz_key_r;
        always @(posedge clk) begin
            if (line_reset) begin
                swz_key_r <= '0;
            end else if (fb_load_now) begin
                swz_key_r <= swz_load_line ? new_start_word[SWZ_COLS_W-1:0] : '0;
            end else if (drain_fire && ~drain_will_empty && ~scatter) begin
                swz_key_r <= swz_key_r + SWZ_COLS_W'(swz_line);
            end
        end
        wire [SWZ_COLS_W-1:0] swz_key = swz_key_r;
        wire [SWZ_COLS-1:0][SLICE_SIZE*8-1:0] lin_data   = fb_data_r[SMEM_DATAW-1:0];
        wire [SWZ_COLS-1:0][SLICE_SIZE-1:0]   lin_byteen = rm_byteen_lin;
        wire [SWZ_COLS-1:0][SLICE_SIZE*8-1:0] swz_data;
        wire [SWZ_COLS-1:0][SLICE_SIZE-1:0]   swz_byteen;
        for (genvar c = 0; c < SWZ_COLS; ++c) begin : g_cols
            assign swz_data[c]   = lin_data[SWZ_COLS_W'(c) ^ swz_key];
            assign swz_byteen[c] = lin_byteen[SWZ_COLS_W'(c) ^ swz_key];
        end
        assign rm_data   = swz_data;
        assign rm_byteen = swz_byteen;
    end else begin : g_linear
        assign rm_data   = fb_data_r[SMEM_DATAW-1:0];
        assign rm_byteen = rm_byteen_lin;
        `UNUSED_VAR (swz_line)
        `UNUSED_VAR (swz_load_line)
    end

    always @(posedge clk) begin
        if (line_reset) begin
            pend_valid_r     <= 1'b0;
            defer_valid_r    <= 1'b0;
            pend_calc_r      <= 1'b0;
            defer_calc_r     <= 1'b0;
            pend_addr_rdy_r  <= 1'b0;
            defer_addr_rdy_r <= 1'b0;
            calc2_valid_r    <= 1'b0;
            fb_active_r      <= 1'b0;
            fb_data_r        <= '0;
            fb_level_r       <= '0;
            fb_word_addr_r   <= '0;
            fb_byte_offset_r <= '0;
            fb_start_word_r  <= '0;
            fb_byte_addr_r   <= '0;
            km_rd_off_r      <= '0;
            fb_n_in_r        <= '0;
            fb_n_wrap_r      <= 1'b0;
        end else begin
            // ── Drain advance (mid-CL beat) ──
            if (drain_fire && ~drain_will_empty) begin
                if (scatter) begin
                    // Read pointer advances; fb_data_r is NOT shifted. K-major
                    // strides the dest uniformly; tiled advances it by the
                    // in-block/wrap constant selected by the registered flag.
                    km_rd_off_r    <= km_rd_off_r + CL_OFF_BITS'(elem_bytes_q);
                    fb_level_r     <= fb_level_r - drain_q_bytes;
                    fb_byte_addr_r <= fb_byte_addr_r
                        + (dest_tiled ? (fb_n_wrap_r ? tiled_wrap_q : tiled_step_q)
                                      : per_lane_stride_q);
                    fb_n_in_r      <= fb_n_wrap_r ? 16'd0 : (fb_n_in_r + 16'd1);
                    fb_n_wrap_r    <= ((fb_n_wrap_r ? 16'd0 : (fb_n_in_r + 16'd1)) == tcn_mask_q);
                end else begin
                    // Row-major: fixed whole-word shift (free), per-beat slice
                    // is the low SMEM_DATAW bits.
                    fb_data_r      <= fb_data_r >> SMEM_DATAW;
                    fb_level_r     <= fb_level_r - FILL_W'(SMEM_WORD_SIZE);
                    fb_word_addr_r <= fb_word_addr_r + SMEM_ADDR_WIDTH'(1);
                end
            end

            // ── Load fill buffer with the next CL ──
            //   fb_load_data is already fully positioned (fine from pend/defer +
            //   coarse applied above), so this is a plain register load.
            if (fb_load_now) begin
                fb_data_r        <= fb_load_data;
                fb_level_r       <= new_fill_level;
                fb_word_addr_r   <= new_start_word;
                fb_byte_offset_r <= new_smem_byte_off;
                fb_start_word_r  <= new_start_word;
                fb_byte_addr_r   <= dest_tiled ? fb_load_dest_addr : fb_load_smem_byte_addr;
                km_rd_off_r      <= '0;
                fb_n_in_r        <= fb_load_n_in;
                fb_n_wrap_r      <= (fb_load_n_in == tcn_mask_q);
                fb_active_r      <= 1'b1;
            end else if (drain_emptying_now) begin
                fb_data_r   <= '0;
                fb_level_r  <= '0;
                fb_active_r <= 1'b0;
            end

            // ── Per-CL dest-addr calc pipeline: stage-1 issue, stage-2 land ──
            calc2_valid_r <= calc_pend || calc_defer;
            calc2_pend_r  <= calc_pend;
            if (calc_pend || calc_defer) begin
                calc_blk_r   <= calc_blk_w;
                calc_intra_r <= calc_intra_w;
            end
            if (calc_pend) begin
                pend_calc_r <= 1'b0;
            end else if (calc_defer) begin
                defer_calc_r <= 1'b0;
            end
            if (calc2_valid_r) begin
                if (calc2_pend_r) begin
                    pend_dest_addr_r <= calc_dest_addr;
                    pend_addr_rdy_r  <= 1'b1;
                end else begin
                    defer_dest_addr_r <= calc_dest_addr;
                    defer_addr_rdy_r  <= 1'b1;
                end
            end

            // ── pend slot management ──
            if (sw_pend_path) begin
                pend_smem_byte_addr_r <= sw_smem_byte_addr;
                pend_valid_length_r   <= sw_valid_length;
                pend_data_r           <= sw_fine_shifted;
                pend_coarse_r         <= sw_coarse_amt;
                pend_k_r              <= sw_k_row;
                pend_n_r              <= sw_n_base;
                pend_n_in_r           <= sw_n_in;
                pend_calc_r           <= dest_tiled;
                pend_addr_rdy_r       <= ~dest_tiled;
                pend_valid_r          <= 1'b1;
            end else if (use_pend_for_fb) begin
                pend_valid_r <= 1'b0;
            end

            // ── defer slot management ──
            if (sw_defer_path) begin
                defer_smem_byte_addr_r <= sw_smem_byte_addr;
                defer_valid_length_r   <= sw_valid_length;
                defer_data_r           <= sw_fine_shifted;
                defer_coarse_r         <= sw_coarse_amt;
                defer_k_r              <= sw_k_row;
                defer_n_r              <= sw_n_base;
                defer_n_in_r           <= sw_n_in;
                defer_calc_r           <= dest_tiled;
                defer_addr_rdy_r       <= ~dest_tiled;
                defer_valid_r          <= 1'b1;
            end else if (use_defer_for_fb) begin
                defer_valid_r <= 1'b0;
            end
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // Line drained
    // ════════════════════════════════════════════════════════════════════
    wire drain_complete = drain_fire && drain_will_empty;

    assign release_en  = drain_complete;
    assign release_ctx = fb_ctx;

    // ════════════════════════════════════════════════════════════════════
    // SMEM write output (with optional multicast replay)
    // ════════════════════════════════════════════════════════════════════
    wire                       smem_wr_valid;
    wire [SMEM_ADDR_WIDTH-1:0] smem_wr_addr;
    wire                       smem_wr_last_pkt;

    // LOG2UP (not CLOG2): NUM_WARPS=1 would make CLOG2 0 and the index vector
    // [-1:0]. VX_priority_encoder.index_out is `LOG2UP(N)` wide — match it.
    localparam MC_NW_BITS = `LOG2UP(`VX_CFG_NUM_WARPS);

    // ════════════════════════════════════════════════════════════════════
    // Pipelined multicast replay control
    // ════════════════════════════════════════════════════════════════════
    // cta_mask/smem_stride are stable per transfer, so the replay walk is a
    // deterministic iteration over the set bits of a fixed mask: the current
    // receiver, and the receivers after it in this word. Only registered
    // control reaches the drain-ready feedback. The next state is one of three
    // candidates (reload from cta_mask, hold, advance to the next receiver),
    // each decoded from registers in parallel; the beat's fire only picks one,
    // so no priority encoder follows the drain's valid or ready.
    reg  [`VX_CFG_NUM_WARPS-1:0] replay_rest_r;      // receivers after the current one
    reg  [MC_NW_BITS-1:0]        replay_next_idx_r;  // the current receiver
    reg                          replay_has_rem_r;   // a receiver is current
    reg                          replay_is_last_r;   // and none follows it
    // High from reset or a transfer start until the walk's first update: the
    // registers hold no decode yet, so a cycle without a beat reloads cta_mask
    // instead of holding.
    reg                          replay_fresh_r;
    // Per-receiver SMEM word offset = stride_words × (receivers serviced so far
    // in this word). Maintained as a running accumulator instead of a multiply:
    // +stride_words per serviced receiver, reset at each word boundary. Removes
    // both the popcount and the address-path multiply.
    reg  [SMEM_ADDR_WIDTH-1:0]   beat_offset_r;

    wire [MC_NW_BITS-1:0]  replay_next_idx      = replay_next_idx_r;
    wire                   replay_has_remaining = replay_has_rem_r;
    wire                   replay_is_last       = replay_is_last_r;

    wire mc_write_valid = transfer_active && drain_valid
                       && (!is_multicast || replay_has_remaining);
    wire smem_wr_ready;
    wire mc_write_fire = mc_write_valid && smem_wr_ready;
    assign smem_wr_ready_internal = is_multicast
        ? (smem_wr_ready && (!replay_has_remaining || replay_is_last))
        : smem_wr_ready;

    // The walk reloads cta_mask at word boundaries (after the last receiver)
    // and whenever the engine is idle, so the first beat of any word starts
    // from the full mask without a reload bubble; it holds on a stall and
    // advances one receiver per beat.
    wire replay_beat_fire = mc_write_fire && replay_has_remaining;
    wire replay_reload  = ~drain_valid
                       || (replay_beat_fire && replay_is_last)
                       || (~replay_beat_fire && replay_fresh_r);
    wire replay_advance = replay_beat_fire && ~replay_is_last;

    // stride_words: smem_stride is byte units on the bus; convert to word units
    // (SMEM_OFF_W = log2(SMEM_WORD_SIZE)). The accumulator follows the walk:
    // 0 when idle/word-boundary, hold on stall, +stride_words per serviced
    // receiver.
    wire [SMEM_ADDR_WIDTH-1:0] stride_words = SMEM_ADDR_WIDTH'(smem_stride >> SMEM_OFF_W);
    wire [SMEM_ADDR_WIDTH-1:0] beat_offset_next =
          ~drain_valid      ? '0                              // idle: prime to 0
        : ~replay_beat_fire ? beat_offset_r                   // stalled mid-word
        : replay_is_last    ? '0                              // word done: reset
        :                     (beat_offset_r + stride_words); // advance one receiver

    // A walk's first receiver, the rest, and whether the rest is empty, for
    // the two masks a walk can move to: cta_mask and the current rest.
    wire [1:0][`VX_CFG_NUM_WARPS-1:0] cand_vec = {replay_rest_r, cta_mask};
    wire [1:0][`VX_CFG_NUM_WARPS-1:0] cand_rest;
    wire [1:0][MC_NW_BITS-1:0]        cand_idx;
    wire [1:0]                        cand_has;
    wire [1:0]                        cand_last;
    for (genvar c = 0; c < 2; ++c) begin : g_cand
        wire [`VX_CFG_NUM_WARPS-1:0] first;
        VX_priority_encoder #(
            .N     (`VX_CFG_NUM_WARPS),
            .MODEL (2)
        ) first_pe (
            .data_in    (cand_vec[c]),
            .onehot_out (first),
            .index_out  (cand_idx[c]),
            .valid_out  (cand_has[c])
        );
        assign cand_rest[c] = cand_vec[c] & ~first;
        assign cand_last[c] = cand_has[c] && ~(| cand_rest[c]);
    end

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            replay_rest_r     <= '0;
            replay_next_idx_r <= '0;
            replay_has_rem_r  <= 1'b0;
            replay_is_last_r  <= 1'b0;
            replay_fresh_r    <= 1'b1;
            beat_offset_r     <= '0;
        end else if (transfer_active && is_multicast) begin
            if (replay_reload || replay_advance) begin
                replay_rest_r     <= cand_rest[replay_advance];
                replay_next_idx_r <= cand_idx[replay_advance];
                replay_has_rem_r  <= cand_has[replay_advance];
                replay_is_last_r  <= cand_last[replay_advance];
            end
            replay_fresh_r    <= 1'b0;
            beat_offset_r     <= beat_offset_next;
        end
    end

    // Base word addr per beat: km_word_addr in K-major (per-elem scatter),
    // fb_word_addr_r in row-major (streamed). Replay adds the per-receiver
    // offset accumulated in beat_offset_r (VX_dxa_setup rounds smem_stride to
    // the CTA slot pitch, a multiple of LMEM_SLOT_ALIGN, itself a multiple of
    // SMEM_WORD_SIZE, so the byte→word shift in stride_words is lossless).
    `STATIC_ASSERT((LMEM_SLOT_ALIGN % SMEM_WORD_SIZE) == 0,
                   ("the CTA slot pitch must be a whole number of SMEM words"))
    wire [SMEM_ADDR_WIDTH-1:0] base_word_addr = scatter ? km_word_addr : fb_word_addr_r;
    wire [SMEM_ADDR_WIDTH-1:0] replay_addr  = base_word_addr + beat_offset_r;
    // Only the low SMEM_ADDR_WIDTH+SMEM_OFF_W bits of smem_stride are used.
    `UNUSED_VAR (smem_stride)
    // per_lane_stride_bytes is LMEM-bounded; only the low DXA_SMEM_ADDR_W bits feed fb_byte_addr_r.
    // Wide LMEM configurations consume the whole field, leaving no high bits to tag.
    if (DXA_SMEM_ADDR_W < 16) begin : g_stride_hi_unused
        `UNUSED_VAR (per_lane_stride_bytes[15:DXA_SMEM_ADDR_W])
    end

    assign smem_wr_valid   = mc_write_valid;
    assign smem_wr_addr    = is_multicast ? replay_addr : base_word_addr;
    assign smem_req_fire   = mc_write_fire;

    wire is_last_drain = fb_last && drain_will_empty;
    assign smem_wr_last_pkt = is_last_drain && (!is_multicast || replay_is_last);

    // Completion attr: bar_stride hardcoded to 1.
    // Use mc_write_valid (not mc_write_fire) to break a UNOPTFLAT loop:
    // mc_write_fire = mc_write_valid && smem_wr_ready, and using
    // it on the request side closes a comb cycle through the downstream
    // LMEM arbiter. Attr is sampled by the receiver only when req_valid
    // && req_ready, so qualifying with req_ready here is redundant.
    `UNUSED_VAR (fb_meta.cfill)
    wire smem_wr_attr_last = fb_meta.notify && (
        is_multicast ? (mc_write_valid && is_last_drain) : smem_wr_last_pkt);
    wire [BAR_ADDR_W-1:0] smem_wr_attr_bar = is_multicast
        ? BAR_ADDR_W'(fb_meta.bar_addr + (BAR_ADDR_W'(replay_next_idx) << NB_BITS))
        : fb_meta.bar_addr;

    // ════════════════════════════════════════════════════════════════════
    // SMEM bus wiring
    // ════════════════════════════════════════════════════════════════════
    localparam SMEM_REQ_DATAW = SMEM_ADDR_WIDTH + SMEM_DATAW + SMEM_WORD_SIZE + DXA_LMEM_ATTR_W
                              + UUID_WIDTH + SMEM_TAG_VALUE_W;

    if (DXA_LMEM_PARTS > 1) begin : g_row_buf
        // Row writes: assemble the bank row from this worker's beats.
        wire [DXA_LMEM_DONE_W-1:0] row_done_out;
        // the buffer forms the address itself (only the trace reads the sum)
        `UNUSED_VAR (smem_wr_addr)
        VX_dxa_row_buf #(
            .WORD_SIZE   (SMEM_WORD_SIZE),
            .ADDR_WIDTH  (SMEM_ADDR_WIDTH),
            .DONE_WIDTH  (DXA_LMEM_DONE_W),
            .META_WIDTH  (UUID_WIDTH + SMEM_TAG_VALUE_W),
            .MATCH_WIDTH (SMEM_TAG_VALUE_W),
            .DEPTH       (DXA_ROW_DEPTH),
            .HOLD        (DXA_ROW_HOLD)
        ) out_buf (
            .clk        (clk),
            .reset      (reset),
            .valid_in   (smem_wr_valid),
            .ready_in   (smem_wr_ready),
            // the replay's receiver offset is added in the buffer, whose
            // merge compares the sum without a carry chain
            .addr_in    (base_word_addr),
            .addr_add_in(is_multicast ? beat_offset_r : '0),
            .data_in    (fb_word_data),
            .byteen_in  (fb_word_byteen),
            .done_in    ({smem_wr_attr_last, smem_wr_attr_bar}),
            .meta_in    ({fb_meta.uuid,
                          SMEM_TAG_VALUE_W'(SMEM_TAG_VALUE_W'(fb_meta.core_id) << ENGINE_VALUE_W)}),
            // A row-major line continues where the last one ended, so a beat
            // short of the row's end has more of the row coming. Tile rows as
            // wide as a bank row fill it alone, from lines that return in any
            // order, so their beats do not wait for each other. A scatter
            // writes an element per beat and a multicast replays each beat to
            // rows apart: theirs do not wait either.
            .row_end_in (scatter || is_multicast || ~fb_meta.row_wait || has_full_word),
            .valid_out  (smem_bus_if.req_valid),
            .head_out   (smem_head),
            .ready_out  (smem_bus_if.req_ready),
            .addr_out   (smem_bus_if.req_data.addr),
            .data_out   (smem_bus_if.req_data.data),
            .byteen_out (smem_bus_if.req_data.byteen),
            .done_out   (row_done_out),
            .meta_out   ({smem_bus_if.req_data.tag.uuid, smem_bus_if.req_data.tag.value})
        );
        assign smem_bus_if.req_data.attr = DXA_LMEM_ATTR_W'(row_done_out);
        `UNUSED_PARAM (OUT_BUF)
    end else begin : g_out_buf
        `UNUSED_VAR (fb_meta.row_wait)
        assign smem_head = smem_bus_if.req_valid;
        VX_elastic_buffer #(
            .DATAW   (SMEM_REQ_DATAW),
            .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
            .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
            .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
        ) out_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (smem_wr_valid),
            .ready_in  (smem_wr_ready),
            .data_in   ({smem_wr_addr,
                         fb_word_data,
                         fb_word_byteen,
                         DXA_LMEM_ATTR_W'({smem_wr_attr_last, smem_wr_attr_bar}),
                         fb_meta.uuid,  // tag DXA write with its issuing uuid
                         SMEM_TAG_VALUE_W'(SMEM_TAG_VALUE_W'(fb_meta.core_id) << ENGINE_VALUE_W)}),
            .data_out  ({smem_bus_if.req_data.addr,
                         smem_bus_if.req_data.data,
                         smem_bus_if.req_data.byteen,
                         smem_bus_if.req_data.attr,
                         smem_bus_if.req_data.tag.uuid,
                         smem_bus_if.req_data.tag.value}),
            .valid_out (smem_bus_if.req_valid),
            .ready_out (smem_bus_if.req_ready)
        );
    end
    assign smem_bus_if.req_data.rw = 1'b1;
    assign smem_bus_if.rsp_ready   = 1'b0;

    `UNUSED_VAR (smem_bus_if.rsp_valid)
    `UNUSED_VAR (smem_bus_if.rsp_data)

    // ════════════════════════════════════════════════════════════════════
    // Completion tracking
    // ════════════════════════════════════════════════════════════════════
    reg [31:0] wr_count_r;

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            wr_count_r <= '0;
        end else if (smem_req_fire) begin
            wr_count_r <= wr_count_r + 32'd1;
        end
    end

    assign wr_done_count = wr_count_r;
    assign transfer_done = transfer_active && smem_req_fire && smem_wr_last_pkt;
    assign done_ctx      = fb_ctx;

`ifdef PERF_ENABLE
    reg [31:0] wrp_total_lmem_writes_r;
    always @(posedge clk) begin
        if (reset || transfer_start) begin
            wrp_total_lmem_writes_r <= '0;
        end else if (smem_req_fire) begin
            wrp_total_lmem_writes_r <= wrp_total_lmem_writes_r + 32'd1;
        end
    end
    assign perf_lmem_writes = wrp_total_lmem_writes_r + 32'(smem_req_fire);
`endif

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset) begin
            if (sw_accept) begin
                $write("DXA_PIPE,%0d,SW_RX,ctx=%0d,smem=0x%0h,oob=%0d,last=%0d,path=%s\n",
                    $time, sw_ctx, sw_smem_byte_addr, sw_oob, sw_last,
                    sw_defer_path ? "defer" : "pend");
            end
            if (smem_req_fire) begin
                $write("DXA_PIPE,%0d,SMEM_WR,addr=0x%0h,byteen=0x%0h,last=%0d\n",
                    $time, smem_wr_addr, fb_word_byteen, smem_wr_last_pkt);
            end
        end
    end
`endif

endmodule
