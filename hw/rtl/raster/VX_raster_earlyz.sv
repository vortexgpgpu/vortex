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

// Rasterizer Early-Z (occlusion cull) stage
// Functionality: Receive a covered-quad wave with its screen-space depth plane.
// 1. Evaluate the per-pixel candidate depth (bit-identical to the FS late-Z).
// 2. Read the committed depth from the depth buffer (via the OM's ocache, so the
//    read is coherent with the ROP's write-through depth stores).
// 3. Find the covered samples that pass the depth compare (VX_om_compare).
// 4. In an owned draw, write the candidate depth of every surviving sample.
// 5. Forward the wave: zmask names the passing samples, and a pixel with none
//    is dropped.
//
// The draw's early-Z mode (VX_OM_EARLYZ_*) picks one of three behaviours
// (OWNED_ORDERED is owned here; only the OM tells it apart):
// - owned, depth writes on: the exact test of record, followed by the depth
//   write. Each pixel belongs to one slice, which takes its waves in primitive
//   order, so every test reads the depth of exactly the earlier fragments: the
//   culled set is a function of the draw stream. The OM writes no depth.
// - test or owned, depth writes off: the exact test, read-only. Depth is
//   constant during the draw, so the result is again a function of the stream.
// - test, depth writes on (a shader that discards): a read-only test relaxed to
//   strictly-behind, since the OM writes depth behind it in arrival order. Its
//   culling depends on timing, as on any GPU running early-then-late Z.
// Any other draw passes through unchanged.
//
// Under 4x multisampling every covered sample is tested: sample k is the plane
// at sample k's position (the FS's per-sample depth) against pixel (X, Y) of
// sample k's depth image, k sample strides past sample 0's. The four samples'
// reads are issued back to back, one scheduler request each, so their memory
// latencies overlap. A pixel is culled when every sample it covers fails; a
// pixel that keeps any sample keeps its whole mask, because the shader's view
// of coverage (gl_SampleMaskIn, the centroid) is the rasterized one, before the
// depth test. The stamp's zmask names the samples that passed, which an owned
// draw's shader exports alone; an owned draw writes each passing sample's depth.

`include "VX_raster_define.vh"

`ifdef VX_CFG_RASTER_EARLYZ_ENABLE

module VX_raster_earlyz import VX_gpu_pkg::*; import VX_raster_pkg::*; import VX_om_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter OUTPUT_QUADS = 4
) (
    input wire clk,
    input wire reset,

    // Device configuration (shared depth-buffer config snooped from the OM DCRs)
    raster_dcrs_t                       dcrs,

    // Depth-buffer port (through the cluster ocache, coherent with the OM's
    // write-through stores).
    VX_mem_bus_if.master                cache_bus_if [OCACHE_NUM_REQS],

    // An early-Z depth write of this engine has not reached the ocache yet.
    // With several ocache ports a read may otherwise pass it on another one.
    input wire                          raw_hold,

    // The draw's kick (assertions only)
    input wire                          draw_start,

    // Input wave (from the slice)
    input wire                          valid_in,
    input raster_quad_t [OUTPUT_QUADS-1:0]  stamps_in,
    input wire [2:0][`RASTER_DATA_BITS-1:0] zplane_in,
    output wire                         ready_in,

    // Output wave (to the raster bus arbiter)
    output wire                         valid_out,
    output raster_stamp_t [OUTPUT_QUADS-1:0] stamps_out,
    input wire                          ready_out,

`ifdef PERF_ENABLE
    // Covered samples culled
    output wire [PERF_CTR_BITS-1:0]     perf_culled,
`endif

    // High while a wave is being depth-tested (keeps the frame drain honest)
    output wire                         busy,

    // High while a depth write is still on its way out of this slice
    output wire                         wr_busy
);
    localparam NUM_PIX     = OUTPUT_QUADS * 4;   // 4 pixels per quad
    localparam W_ADDR_BITS = (`RASTER_ADDR_BITS + 6) - 2;

    // dcrs carries the full raster config; early-Z uses only the depth fields.
    `UNUSED_VAR (dcrs)

    // ── Draw mode ──────────────────────────────────────────────────────────
    // The candidate is the 24-bit unorm plane, so only a D24S8 target is tested.
    // The relaxed function keeps a pixel unless it is strictly behind the depth
    // read: the OM writes depth behind the test, so the value read may already
    // hold this fragment's own depth, a coplanar one or a later nearer one, and
    // culling on equality would drop visible fragments. An owned draw with a
    // stencil test is late-Z only.
    // The DCRs change only between draws, so the decode is registered.
    reg [OM_DEPTH_FUNC_BITS-1:0] relaxed_func;
    always @(*) begin
        case (dcrs.depth_func)
            `VX_OM_DEPTH_FUNC_LESS,
            `VX_OM_DEPTH_FUNC_LEQUAL  : relaxed_func = `VX_OM_DEPTH_FUNC_LEQUAL;
            `VX_OM_DEPTH_FUNC_GREATER,
            `VX_OM_DEPTH_FUNC_GEQUAL  : relaxed_func = `VX_OM_DEPTH_FUNC_GEQUAL;
            default                   : relaxed_func = `VX_OM_DEPTH_FUNC_ALWAYS;
        endcase
    end
    wire monotone   = (relaxed_func != `VX_OM_DEPTH_FUNC_ALWAYS);
    wire mode_test  = (dcrs.earlyz_mode == OM_EARLYZ_MODE_BITS'(`VX_OM_EARLYZ_TEST));
    wire stencil_on = ~(& {dcrs.stencil_func_always, dcrs.stencil_zpass_keep, dcrs.stencil_zfail_keep});
    wire mode_owned = ((dcrs.earlyz_mode == OM_EARLYZ_MODE_BITS'(`VX_OM_EARLYZ_OWNED))
                    || (dcrs.earlyz_mode == OM_EARLYZ_MODE_BITS'(`VX_OM_EARLYZ_OWNED_ORDERED)))
                    && ~stencil_on;
    wire ez_write_w = mode_owned && dcrs.depth_d24 && monotone && dcrs.depth_writemask;
    wire exact_w    = (mode_test || mode_owned) && ~dcrs.depth_writemask;
    wire relaxed_w  = mode_test && dcrs.depth_writemask;
    wire [OM_DEPTH_FUNC_BITS-1:0] func_w = (ez_write_w || exact_w) ? dcrs.depth_func : relaxed_func;
    wire enabled_w  = dcrs.depth_d24 && (ez_write_w || exact_w || relaxed_w)
                   && (func_w != `VX_OM_DEPTH_FUNC_ALWAYS);

    reg enabled, ez_write, msaa;
    reg [OM_DEPTH_FUNC_BITS-1:0] earlyz_func;
    always @(posedge clk) begin
        if (reset) begin
            enabled  <= 1'b0;
            ez_write <= 1'b0;
        end else begin
            enabled  <= enabled_w;
            ez_write <= enabled_w && ez_write_w;
        end
        msaa        <= dcrs.msaa;
        earlyz_func <= func_w;
    end

    // ═══════════════════════════════════════════════════════════════════════
    // Candidate depth: bit-identical to the FS late-Z (kernel PLANE_Z Q7.24 plane
    // MAC, saturated to the 24-bit zbuf range). Absolute pixel coords per pixel:
    //   X = pos_x*2 + (i&1),  Y = pos_y*2 + (i>>1)
    //
    // Late-Z evaluates the plane in 64 bits. At a covered pixel or sample the
    // plane lies within the primitive's depth range, so a mod-2^32 sum of 32-bit
    // products gives the same value -- as long as nothing is shifted after it
    // wraps, which is why a sample's offset is summed wide before its shift
    // (raster_sample_offset). The quad origin term za*2qx + zb*2qy + zc is
    // computed once per quad from the registered wave; each pixel then adds
    // za/zb for its intra-quad offset a stage later.
    // ═══════════════════════════════════════════════════════════════════════

    localparam SAMPLE_BITS = `CLOG2(RASTER_SAMPLES);

    `STATIC_ASSERT((RASTER_SAMPLES == 4), ("the sample offsets are the 4x pattern's"))

    wire [NUM_PIX-1:0][RASTER_SAMPLES-1:0] pix_mask_in;
    for (genvar q = 0; q < OUTPUT_QUADS; ++q) begin : g_cov_in
        for (genvar i = 0; i < 4; ++i) begin : g_pix
            assign pix_mask_in[q * 4 + i] = stamps_in[q].mask[i];
        end
    end

    // ═══════════════════════════════════════════════════════════════════════
    // Single-wave FSM: hold one wave, read its covered samples' committed depth,
    // compare, narrow coverage, write the survivors' depth (owned draws),
    // forward. Waves are serialized; within a wave the sample reads are
    // pipelined (RUN issues one request per sample while the responses of
    // earlier ones are being compared). The writes are posted: the next wave's
    // reads follow them through the same in-order scheduler queue.
    // ═══════════════════════════════════════════════════════════════════════
    localparam STATE_IDLE  = 3'd0;
    localparam STATE_EVAL1 = 3'd1;  // per-quad plane / pitch products
    localparam STATE_EVAL1B= 3'd5;  // per-quad plane sums
    localparam STATE_EVAL2 = 3'd2;  // sample 0's candidates
    localparam STATE_RUN   = 3'd3;  // issuing sample reads, comparing responses
    localparam STATE_WRITE = 3'd6;  // issuing the survivors' depth writes
    localparam STATE_SEND  = 3'd4;  // forwarding the narrowed wave

    reg [2:0] state;

    raster_quad_t [OUTPUT_QUADS-1:0]  wave_stamps;
    reg [2:0][`RASTER_DATA_BITS-1:0]  wave_zplane;
    reg [NUM_PIX-1:0][23:0]           wave_cand;      // candidates of sample cand_k
    reg [SAMPLE_BITS-1:0]             cand_k;
    reg [W_ADDR_BITS-1:0]             sample_base;    // issue_k's depth image (word address)
    reg [NUM_PIX-1:0][RASTER_SAMPLES-1:0] wave_mask;  // each pixel's sample coverage
    reg [RASTER_SAMPLES-1:0][31:0]    wave_zoff;      // the plane's move to each sample

    reg [SAMPLE_BITS-1:0]             issue_k;        // next sample to read
    reg                               issue_done;
    reg [RASTER_SAMPLES-1:0]          pending_r;      // samples read, not yet compared

    wire issue_last = ~msaa || (issue_k == SAMPLE_BITS'(RASTER_SAMPLES - 1));

    // Per-quad products (from the registered wave): EVAL1 registers the plane's
    // two products, EVAL1B their sum, so no multiply feeds an adder in its cycle.
    reg [OUTPUT_QUADS-1:0][31:0]      quad_zbase;   // za*2qx
    reg [OUTPUT_QUADS-1:0][31:0]      quad_zy;      // zb*2qy
    reg [OUTPUT_QUADS-1:0][31:0]      quad_ypitch;  // 2qy * zbuf_pitch
    reg [OUTPUT_QUADS-1:0][29:0]      quad_ypitch1; // ((2qy+1) * zbuf_pitch)[31:2]

    wire signed [31:0] za = wave_zplane[0];   // A' (Q7.24)
    wire signed [31:0] zb = wave_zplane[1];   // B'
    wire signed [31:0] zc = wave_zplane[2];   // C'

    wire [OUTPUT_QUADS-1:0][31:0] quad_zx_n;
    wire [OUTPUT_QUADS-1:0][31:0] quad_zy_n;
    wire [OUTPUT_QUADS-1:0][31:0] quad_ypitch_n;
    for (genvar q = 0; q < OUTPUT_QUADS; ++q) begin : g_quad_eval
        wire [`VX_RASTER_DIM_BITS-1:0] qx2 = {wave_stamps[q].pos_x, 1'b0};
        wire [`VX_RASTER_DIM_BITS-1:0] qy2 = {wave_stamps[q].pos_y, 1'b0};
        assign quad_zx_n[q] = 32'(za * $signed({{(32-`VX_RASTER_DIM_BITS){1'b0}}, qx2}));
        assign quad_zy_n[q] = 32'(zb * $signed({{(32-`VX_RASTER_DIM_BITS){1'b0}}, qy2}));
        assign quad_ypitch_n[q] = 32'(qy2) * dcrs.zbuf_pitch;
    end

    // Each quad's odd row, from the registered row product (EVAL1B).
    wire [OUTPUT_QUADS-1:0][29:0] quad_ypitch1_n;
    for (genvar q = 0; q < OUTPUT_QUADS; ++q) begin : g_quad_row
        wire [31:0] y_pitch1 = quad_ypitch[q] + 32'(dcrs.zbuf_pitch);
        assign quad_ypitch1_n[q] = y_pitch1[31:2];
        `UNUSED_VAR (y_pitch1)
    end

    wire [RASTER_SAMPLES-1:0][31:0] wave_zoff_n;
    for (genvar k = 0; k < RASTER_SAMPLES; ++k) begin : g_zoff
        assign wave_zoff_n[k] = raster_sample_offset(za, zb, SAMPLE_BITS'(k));
    end

    // Memory request/response (one request per sample of the wave)
    wire                         mreq_valid;
    wire                         mreq_ready;
    wire                         mreq_fire = mreq_valid && mreq_ready;

    wire                         mrsp_valid;
    wire [NUM_PIX-1:0]           mrsp_mask;
    wire [NUM_PIX-1:0][31:0]     mrsp_data;
    wire [SAMPLE_BITS-1:0]       mrsp_k;
    wire                         mrsp_ready;
    wire                         mrsp_fire = mrsp_valid && mrsp_ready;

    // A response is compared once the candidates of its sample are registered:
    // at once when they already are (the sample read first, or in order), else
    // a cycle later.
    wire rsp_hit = (cand_k == mrsp_k);

    // The sample whose candidates are registered next: a waiting response's, else
    // the oldest sample still to be compared after this cycle -- or, with none
    // in flight, the one being read (a request issued this cycle is younger
    // than every sample already in flight). At the last sample it is sample 0,
    // the first write's: the reads end there with none in flight, and a read
    // issued there is in flight the cycle after, before its response. Without
    // MSAA issue_k stays at sample 0.
    wire [RASTER_SAMPLES-1:0] rsp_done  = mrsp_fire ? (RASTER_SAMPLES'(1) << mrsp_k) : '0;
    wire [RASTER_SAMPLES-1:0] in_flight = pending_r & ~rsp_done;
    wire [RASTER_SAMPLES-1:0] pending_n = in_flight | (mreq_fire ? (RASTER_SAMPLES'(1) << issue_k) : '0);
    reg [SAMPLE_BITS-1:0] next_k;
    always @(*) begin
        next_k = (issue_k == SAMPLE_BITS'(RASTER_SAMPLES - 1)) ? '0 : issue_k;
        for (integer k = RASTER_SAMPLES - 1; k >= 0; --k) begin
            if (in_flight[k]) begin
                next_k = SAMPLE_BITS'(k);
            end
        end
    end
    // A write sends registered candidates, so the depth adders feed no request:
    // in WRITE they compute the next sample's, ready when the cursor steps.
    wire [SAMPLE_BITS-1:0] cand_k_n = (state == STATE_WRITE) ? (issue_k + SAMPLE_BITS'(1))
                                    : (state != STATE_RUN) ? '0
                                    : (mrsp_valid && ~rsp_hit) ? mrsp_k : next_k;

    // Per-pixel composition (from the registered per-quad products):
    //   zbits(p) = quad_zbase + i0*za + i1*zb [+ zoff_k]  (mod 2^32), then saturate;
    //   waddr(p) = {zbuf_addr,4'b0} + k * sample stride + X + ((2qy + i1) * pitch)[31:2]
    // for the sample k being read.
    // The [31:2] shift is applied after the full 32-bit row product, so the
    // odd row adds the pitch before shifting (carries out of bits [1:0]).
    // A request's address sums registered terms only: sample_base holds
    // {zbuf_addr,4'b0} + k * sample stride, and EVAL1B registers the odd row's
    // ((2qy + 1) * pitch)[31:2] beside the even row's product.
    wire [NUM_PIX-1:0][23:0]           pix_cand_n;
    wire [NUM_PIX-1:0][W_ADDR_BITS-1:0] pix_waddr_n;
    wire signed [31:0] zoff = msaa ? $signed(wave_zoff[cand_k_n]) : 32'sd0;
    // each pixel's plane value without a sample offset, summed once in EVAL1B:
    // a sample's candidate then only adds its offset
    wire [NUM_PIX-1:0][31:0] pix_zbase_n;
    reg  [NUM_PIX-1:0][31:0] pix_zbase;
    // a quad pixel's own plane term zc + i0*za + i1*zb, the same in every quad (EVAL1)
    wire [3:0][31:0] pix_zc_n;
    reg  [3:0][31:0] pix_zc;
    for (genvar i = 0; i < 4; ++i) begin : g_pix_zc
        assign pix_zc_n[i] = 32'(zc + (i[0] ? za : 32'sd0) + (i[1] ? zb : 32'sd0));
    end
    for (genvar q = 0; q < OUTPUT_QUADS; ++q) begin : g_pix_eval
        for (genvar i = 0; i < 4; ++i) begin : g_pix
            localparam p = q * 4 + i;
            assign pix_zbase_n[p] = 32'($signed(quad_zbase[q]) + $signed(quad_zy[q]) + $signed(pix_zc[i]));
            wire signed [31:0] zbits = $signed(pix_zbase[p]) + zoff;
            assign pix_cand_n[p] = zbits[31] ? 24'd0
                                 : (|zbits[30:24]) ? 24'(OM_DEPTH_MASK)
                                 : zbits[23:0];
            wire [`VX_RASTER_DIM_BITS-1:0] px = {wave_stamps[q].pos_x, 1'b0} | `VX_RASTER_DIM_BITS'(i[0]);
            wire [29:0] y_words = i[1] ? quad_ypitch1[q] : quad_ypitch[q][31:2];
            assign pix_waddr_n[p] = sample_base + W_ADDR_BITS'(px) + W_ADDR_BITS'(y_words);
            `UNUSED_VAR (y_words)   // its top bits on a narrow address
        end
    end

    // Depth compare per pixel (a = candidate, b = committed & mask). pix_pass is
    // the KEEP decision; a pixel is culled iff ~pix_pass.
    wire [NUM_PIX-1:0] pix_pass;
    for (genvar p = 0; p < NUM_PIX; ++p) begin : g_cmp
        wire [23:0] committed = mrsp_data[p][23:0] & 24'(OM_DEPTH_MASK);
        VX_om_compare #(
            .DATAW (24)
        ) cmp (
            .func   (earlyz_func),
            .a      (wave_cand[p]),
            .b      (committed),
            .result (pix_pass[p])
        );
    end

    // The pixels covering a sample: the request's lane mask, and a response's.
    wire [NUM_PIX-1:0] issue_cov;
    wire [NUM_PIX-1:0] rsp_cov;
    for (genvar p = 0; p < NUM_PIX; ++p) begin : g_sample_cov
        assign issue_cov[p] = wave_mask[p][issue_k];
        assign rsp_cov[p]   = wave_mask[p][mrsp_k];
    end

    // Rebuild the per-quad stamps: a pixel keeps its rasterized mask while any of
    // its samples survives, and is dropped otherwise; zmask names the survivors.
    // One process writes the whole vector: per-quad processes that each write a
    // slice of it leave CIRCT a multiply-driven signal (llhd.sig) that the
    // Beacon/logic_gate front end cannot map.
    raster_stamp_t [OUTPUT_QUADS-1:0] wave_stamps_n;
    always @(*) begin
        for (integer q = 0; q < OUTPUT_QUADS; ++q) begin
            wave_stamps_n[q] = raster_stamp_of(wave_stamps[q]);
            for (integer i = 0; i < 4; ++i) begin
                wave_stamps_n[q].mask[i]  = (| wave_mask[q*4 + i]) ? wave_stamps[q].mask[i] : '0;
                wave_stamps_n[q].zmask[i] = wave_mask[q*4 + i];
            end
        end
    end

    raster_stamp_t [OUTPUT_QUADS-1:0] stamps_thru;
    for (genvar q = 0; q < OUTPUT_QUADS; ++q) begin : g_stamps_thru
        assign stamps_thru[q] = raster_stamp_of(stamps_in[q]);
    end

    // A wave whose coverage narrowed to nothing is dropped, not forwarded: the
    // rasterizer never emits an all-uncovered wave, and launching a fragment
    // shader with zero coverage would submit an empty OM request. Dropping is
    // image-identical (a fully-culled wave contributes no pixels).
    wire wave_all_empty = ~(| wave_mask);

    // A sample no pixel covers is skipped without a read; after the compare, a
    // sample no pixel kept is skipped without a write. With several ocache
    // ports, a read of an owned draw waits until the engine's earlier writes
    // reach the ocache. They release it: writes wait only for ocache input
    // space, and the ocache drains them without waiting on any early-Z read.
    // Stress case: two banks, owned draw (gfx_raster-earlyz-write-banks2).
    localparam RAW_HOLD = (OCACHE_NUM_REQS > 1);
    wire run         = (state == STATE_RUN);
    wire write       = (state == STATE_WRITE);
    wire issue_hold  = RAW_HOLD && run && ez_write && raw_hold;
    wire issue_step  = (run || write) && ~issue_done && (mreq_fire || ~(| issue_cov));
    wire issue_done_n = issue_done || (issue_step && issue_last);

    assign mreq_valid = (run || write) && ~issue_done && (| issue_cov) && ~issue_hold;
    assign mrsp_ready = run && rsp_hit;

    // sample_base follows issue_k: sample 0's image when a wave's reads or
    // writes start, one sample stride further per step. The stride add reads
    // the register alone and the step selects after it: the step decision is
    // deep (the request handshake over every pixel's coverage).
    wire sample_rewind = (state == STATE_EVAL1) || (run && issue_done_n && (pending_n == '0));
    wire sample_step   = issue_step && ~issue_last && ~sample_rewind;
    always @(posedge clk) begin
        sample_base <= sample_rewind ? W_ADDR_BITS'({dcrs.zbuf_addr, 4'b0})
                     : sample_step ? (sample_base + W_ADDR_BITS'(dcrs.zbuf_sample_stride))
                     : sample_base;
    end

    // A write's depth: the next sample's candidates the cycle after the cursor
    // steps (and at the first write, sample 0's from the last read cycle), else
    // the depth it held, while the scheduler stalls it.
    reg cand_fresh_r;
    reg [NUM_PIX-1:0][23:0] wdata_held_r;
    wire [NUM_PIX-1:0][23:0] wdata = cand_fresh_r ? wave_cand : wdata_held_r;
    always @(posedge clk) begin
        cand_fresh_r <= ~write || (issue_step && ~issue_last);
        wdata_held_r <= wdata;
    end

    always @(posedge clk) begin
        if (reset) begin
            state     <= STATE_IDLE;
            pending_r <= '0;
        end else begin
            case (state)
            STATE_IDLE: begin
                if (valid_in && enabled) begin
                    wave_stamps <= stamps_in;
                    wave_zplane <= zplane_in;
                    wave_mask   <= pix_mask_in;
                    state       <= STATE_EVAL1;
                end
            end
            STATE_EVAL1: begin
                quad_zbase  <= quad_zx_n;
                pix_zc      <= pix_zc_n;
                quad_zy     <= quad_zy_n;
                quad_ypitch <= quad_ypitch_n;
                wave_zoff   <= wave_zoff_n;
                issue_k     <= '0;
                state       <= STATE_EVAL1B;
            end
            STATE_EVAL1B: begin
                pix_zbase    <= pix_zbase_n;
                quad_ypitch1 <= quad_ypitch1_n;
                state        <= STATE_EVAL2;
            end
            STATE_EVAL2: begin
                wave_cand  <= pix_cand_n;
                cand_k     <= cand_k_n;
                issue_done <= 1'b0;
                state      <= STATE_RUN;
            end
            STATE_RUN: begin
                wave_cand <= pix_cand_n;
                cand_k    <= cand_k_n;
                pending_r <= pending_n;
                if (issue_step && ~issue_last) begin
                    issue_k    <= issue_k + SAMPLE_BITS'(1);
                end
                issue_done <= issue_done_n;
                if (mrsp_fire) begin
                    for (integer p = 0; p < NUM_PIX; ++p) begin
                        wave_mask[p][mrsp_k] <= rsp_cov[p] && pix_pass[p];
                    end
                end
                if (issue_done_n && (pending_n == '0)) begin
                    issue_k    <= '0;
                    issue_done <= 1'b0;
                    state      <= ez_write ? STATE_WRITE : STATE_SEND;
                end
            end
            STATE_WRITE: begin
                wave_cand <= pix_cand_n;
                if (issue_step && ~issue_last) begin
                    issue_k    <= issue_k + SAMPLE_BITS'(1);
                end
                issue_done <= issue_done_n;
                if (issue_done_n) begin
                    state <= STATE_SEND;
                end
            end
            STATE_SEND: begin
                // Drop a fully-culled wave immediately; otherwise forward it.
                if (wave_all_empty || ready_out) begin
                    state <= STATE_IDLE;
                end
            end
            default: state <= STATE_IDLE;
            endcase
        end
    end

    // Accept a new wave only in IDLE (serialized). When disabled the wave is
    // passed straight through (combinational).
    wire fsm_accept = (state == STATE_IDLE) && enabled;

    // ── Output wave ────────────────────────────────────────────────────────
    // Enabled: forward the narrowed wave from STATE_SEND unless it is fully
    // culled. Disabled: pass the input straight through (no reads, no reorder).
    assign valid_out  = enabled ? ((state == STATE_SEND) && ~wave_all_empty) : valid_in;
    assign stamps_out = enabled ? wave_stamps_n                              : stamps_thru;
    assign ready_in   = enabled ? fsm_accept                                 : ready_out;

    // ── Memory batch read / write (through the ocache) ───────────────────
    // A read's tag is its sample. A write stores the candidate in the depth
    // bytes and leaves the stencil byte alone; writes get no response.
    localparam SCHED_TAG_WIDTH = UUID_WIDTH + SAMPLE_BITS;
    wire [SCHED_TAG_WIDTH-1:0] mrsp_tag;
    wire wr_dequeued;

    wire [NUM_PIX-1:0][OCACHE_ADDR_WIDTH-1:0] mreq_addr;
    wire [NUM_PIX-1:0][OCACHE_WORD_SIZE-1:0]  mreq_byteen;
    wire [NUM_PIX-1:0][OCACHE_WORD_SIZE*8-1:0] mreq_data;
    for (genvar p = 0; p < NUM_PIX; ++p) begin : g_mreq
        assign mreq_addr[p]   = OCACHE_ADDR_WIDTH'(pix_waddr_n[p]);
        assign mreq_byteen[p] = write ? OCACHE_WORD_SIZE'(4'b0111) : {OCACHE_WORD_SIZE{1'b1}};
        assign mreq_data[p]   = (OCACHE_WORD_SIZE*8)'(wdata[p]);
    end

    VX_lsu_mem_if #(
        .NUM_LANES (OCACHE_NUM_REQS),
        .DATA_SIZE (OCACHE_WORD_SIZE),
        .TAG_WIDTH (OCACHE_EARLYZ_REQ_TAG_WIDTH)
    ) lsu_mem_if();

    VX_mem_scheduler #(
        .INSTANCE_ID  (`SFORMATF(("%s-memsched", INSTANCE_ID))),
        .CORE_REQS    (NUM_PIX),
        .MEM_CHANNELS (OCACHE_NUM_REQS),
        .WORD_SIZE    (OCACHE_WORD_SIZE),
        .ADDR_WIDTH   (OCACHE_ADDR_WIDTH),
        .USER_WIDTH   (0),
        .TAG_WIDTH    (SCHED_TAG_WIDTH),
        .CORE_QUEUE_SIZE(`VX_CFG_RASTER_MEM_QUEUE_SIZE),
        .UUID_WIDTH   (UUID_WIDTH),
        .RSP_PARTIAL  (0),
        .RW_ENABLE    (1),
        .MEM_OUT_BUF  (2),
        .CORE_OUT_BUF (2)
    ) mem_scheduler (
        .clk            (clk),
        .reset          (reset),

        // Input request
        .core_req_valid (mreq_valid),
        .core_req_rw    (write),
        .core_req_mask  (issue_cov),
        .core_req_byteen(mreq_byteen),
        .core_req_addr  (mreq_addr),
        .core_req_user  ('0),
        .core_req_data  (mreq_data),
        .core_req_tag   (SCHED_TAG_WIDTH'(issue_k)),
        .core_req_ready (mreq_ready),
        `UNUSED_PIN (core_req_ready_rd),
        `UNUSED_PIN (core_req_ready_wr),
        `UNUSED_PIN (req_queue_empty),
        `UNUSED_PIN (req_queue_sent),
        .req_queue_rw_notify (wr_dequeued),

        // Output response
        .core_rsp_valid (mrsp_valid),
        .core_rsp_mask  (mrsp_mask),
        .core_rsp_data  (mrsp_data),
        .core_rsp_tag   (mrsp_tag),
        `UNUSED_PIN (core_rsp_sop),
        `UNUSED_PIN (core_rsp_eop),
        .core_rsp_ready (mrsp_ready),

        // Memory request
        .mem_req_valid  (lsu_mem_if.req_valid),
        .mem_req_rw     (lsu_mem_if.req_data.rw),
        .mem_req_mask   (lsu_mem_if.req_data.mask),
        .mem_req_byteen (lsu_mem_if.req_data.byteen),
        .mem_req_addr   (lsu_mem_if.req_data.addr),
        `UNUSED_PIN (mem_req_user),
        .mem_req_data   (lsu_mem_if.req_data.data),
        .mem_req_tag    (lsu_mem_if.req_data.tag),
        .mem_req_ready  (lsu_mem_if.req_ready),

        // Memory response
        .mem_rsp_valid  (lsu_mem_if.rsp_valid),
        .mem_rsp_mask   (lsu_mem_if.rsp_data.mask),
        .mem_rsp_data   (lsu_mem_if.rsp_data.data),
        .mem_rsp_tag    (lsu_mem_if.rsp_data.tag),
        .mem_rsp_ready  (lsu_mem_if.rsp_ready)
    );

    `UNUSED_VAR (mrsp_mask)
    assign mrsp_k = mrsp_tag[SAMPLE_BITS-1:0];
    `UNUSED_VAR (mrsp_tag)

    // Early-Z never sets any memory attr; tie off the scheduler-driven LSU bus.
    assign lsu_mem_if.req_data.user = '0;

    VX_lsu_adapter #(
        .NUM_LANES    (OCACHE_NUM_REQS),
        .DATA_SIZE    (OCACHE_WORD_SIZE),
        .TAG_WIDTH    (OCACHE_EARLYZ_REQ_TAG_WIDTH),
        .TAG_SEL_BITS (OCACHE_EARLYZ_REQ_TAG_WIDTH),
        .REQ_OUT_BUF  (0),
        .RSP_OUT_BUF  (0)
    ) lsu_adapter (
        .clk        (clk),
        .reset      (reset),
        .lsu_mem_if (lsu_mem_if),
        .mem_bus_if (cache_bus_if)
    );

    // Busy while any wave is mid-flight (drain must cover in-flight depth reads).
    assign busy = (state != STATE_IDLE);

    // A write is on its way out from its request until its last word leaves
    // the scheduler's output buffer. The scheduler queue holds a write until
    // its last word moves to that buffer, which then shows it at its head: the
    // wave's reads all returned before its writes issued, so nothing older is
    // ahead of them.
    wire wr_enqueued = mreq_fire && write;
    localparam WRQ_BITS = `CLOG2(`VX_CFG_RASTER_MEM_QUEUE_SIZE+1); // 0..queue size
    reg [WRQ_BITS-1:0] wr_queued;
    always @(posedge clk) begin
        if (reset) begin
            wr_queued <= '0;
        end else begin
            wr_queued <= wr_queued + WRQ_BITS'(wr_enqueued) - WRQ_BITS'(wr_dequeued);
        end
    end
    assign wr_busy = (wr_queued != '0) || (lsu_mem_if.req_valid && lsu_mem_if.req_data.rw);

    `RUNTIME_ASSERT(~(mreq_valid && write && ~ez_write),
        ("%t: *** %s: depth write outside an owned draw", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(wr_dequeued && (wr_queued == '0) && ~wr_enqueued),
        ("%t: *** %s: depth write count underflow", $time, INSTANCE_ID))

`ifdef SIMULATION
`ifdef VERILATOR
    // RAW within the slice: a read issued after this slice wrote the word in
    // the same draw returns the written value (nothing else writes depth in an
    // owned draw, and the slice owns its pixels). The shadow is an associative
    // array, which only the Verilator engine models.
    logic [23:0] raw_shadow [logic [OCACHE_ADDR_WIDTH-1:0]];
    reg [RASTER_SAMPLES-1:0][NUM_PIX-1:0][OCACHE_ADDR_WIDTH-1:0] raw_rd_addr;
    function automatic void raw_shadow_write(logic [OCACHE_ADDR_WIDTH-1:0] addr, logic [23:0] value);
        raw_shadow[addr] = value;
    endfunction
    always @(posedge clk) begin
        if (reset || draw_start) begin
            raw_shadow.delete();
        end else begin
            if (mreq_fire && write) begin
                for (integer p = 0; p < NUM_PIX; ++p) begin
                    if (issue_cov[p]) begin
                        raw_shadow_write(mreq_addr[p], pix_cand_n[p]);
                    end
                end
            end
            if (mreq_fire && ~write) begin
                raw_rd_addr[issue_k] <= mreq_addr;
            end
            if (mrsp_fire && ez_write) begin
                for (integer p = 0; p < NUM_PIX; ++p) begin
                    if (rsp_cov[p] && raw_shadow.exists(raw_rd_addr[mrsp_k][p])) begin
                        `ASSERT(raw_shadow[raw_rd_addr[mrsp_k][p]] == mrsp_data[p][23:0],
                            ("%t: *** %s: depth read 0x%0h returned 0x%0h, slice wrote 0x%0h", $time, INSTANCE_ID,
                             raw_rd_addr[mrsp_k][p], mrsp_data[p][23:0], raw_shadow[raw_rd_addr[mrsp_k][p]]));
                    end
                end
            end
        end
    end
`else
    `UNUSED_VAR (draw_start)
`endif
`else
    `UNUSED_VAR (draw_start)
`endif

`ifdef PERF_ENABLE
    wire [NUM_PIX-1:0] perf_culled_lanes = mrsp_fire ? (rsp_cov & ~pix_pass) : '0;
    wire [`CLOG2(NUM_PIX+1)-1:0] perf_culled_cnt;
    `POP_COUNT(perf_culled_cnt, perf_culled_lanes);

    reg [PERF_CTR_BITS-1:0] perf_culled_r;
    always @(posedge clk) begin
        if (reset) begin
            perf_culled_r <= '0;
        end else begin
            perf_culled_r <= perf_culled_r + PERF_CTR_BITS'(perf_culled_cnt);
        end
    end
    assign perf_culled = perf_culled_r;
`endif

endmodule

`endif
