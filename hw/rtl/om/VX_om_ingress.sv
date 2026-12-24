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

// VX_om_ingress — turns aperture write beats back into om_bus fragment requests.
//
// One instance per OM steer (i.e. per socket->L2 trunk input). It reconstructs
// what the old dedicated om bus used to carry -- {pos, colour, depth, face} --
// from a plain memory write, and feeds the existing VX_om_bus_arb -> VX_om_core
// unchanged.
//
// APERTURE ENCODING (shift-only, deliberately):
//     offset = ((face << (XBITS+YBITS)) | (y << XBITS) | x) << RECORD_SHIFT
// The framebuffer pitch is padded to a power of two, so decoding an offset back
// into (face, y, x) is pure bit-slicing. A packed `y*fb_width + x` would need a
// DIVIDER here. The aperture is virtual -- nothing is stored there -- so the
// address space the padding wastes costs nothing.
//
// RECORD SHAPE: a shader emits colour only (early-Z owns depth), depth only
// (z-prepass), or both (gl_FragDepth). RECORD_SHIFT is 2 for the one-word modes
// and 3 for the two-word mode; the DCR tells us which, because it is a property
// of the draw, not of the beat.
//
// MULTISAMPLING: a 4x export names one sample k, and the fragment it becomes
// carries column x*4 + k, so the merger orders same-pixel fragments per sample;
// its memory stage splits the column back into the pixel and the sample image it
// addresses. A colour+depth pair carries k in its depth word next to the face;
// every other record carries it in the address directly above y.
//
// PAIRING (two-word mode only): the colour beat is held until its depth beat
// arrives, then one om_bus request fires. The hold table is sized so it CANNOT
// fill -- see MAX_OPEN below. That is the deadlock argument: if an allocating
// beat can never be refused, a completing beat can never be stuck behind one.
// A record is keyed by its pixel AND the warp that exported it: two warps can
// each hold a record of one pixel open (their words take different paths), and
// their depth beats can arrive in either order.

`include "VX_om_define.vh"

module VX_om_ingress import VX_gpu_pkg::*, VX_om_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATA_SIZE  = 1,
    parameter TAG_WIDTH  = 1,
    parameter NUM_LANES  = 1,
    parameter OUT_BUF    = 0
) (
    input wire clk,
    input wire reset,

    input om_dcrs_t dcrs,

    VX_mem_bus_if.slave  mem_bus_if,   // aperture writes, peeled by VX_om_steer
    VX_om_bus_if.master  om_bus_if,    // fragments -> VX_om_bus_arb -> VX_om_core

    output wire busy,
    output wire frag_pending
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_PARAM (TAG_WIDTH)
    // Only the aperture fields and the depth format are read here; the rest of
    // the OM state belongs to VX_om_core (buffer addresses, blend, stencil,
    // depth func).
    `UNUSED_VAR (dcrs)

    localparam WORD_SIZE      = 4;
    localparam WORDS_PER_LINE = DATA_SIZE / WORD_SIZE;
    localparam WSEL_BITS      = `CLOG2(WORDS_PER_LINE);
    localparam LINE_ADDRW     = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DATA_SIZE);
    localparam SAMPLE_BITS    = `CLOG2(OM_MSAA_SAMPLES);

    // A colour beat stays open until its depth beat lands. The open set must be
    // bounded, and the table sized to that bound, or the pairing is not
    // deadlock-free: if an allocating beat can never be refused, a completing beat
    // can never be stuck behind one.
    //
    // The bound is per LANE, not per port. A store uop fans out across EVERY lane
    // of the warp, so the colour uop's beats for all lanes reach the ingress
    // before the depth uop emits any -- one open record per lane, not one per
    // dcache port. (An earlier attempt sized this by dcache ports and the overflow
    // assert below caught it immediately.)
    //
    // Per lane the open count is one per issue slice: fu_lock lives in each slice's
    // scoreboard, so a slice has one export burst in flight and per-lane order closes
    // each record before its next one opens; the ISSUE_WIDTH slices issue bursts
    // independently. So the bound is every lane of every slice of every core on this
    // trunk -- taken conservatively, not assuming lanes spread across L1 mem ports.
    localparam MAX_OPEN  = `VX_CFG_SOCKET_SIZE * `VX_CFG_ISSUE_WIDTH * `VX_CFG_NUM_THREADS;
    localparam OPEN_IDXW = `UP(`CLOG2(MAX_OPEN));

    // The exporting warp, {core, wid}: the hart id the LSU puts on every OM
    // write, above its thread bits (a beat merges lanes of one warp). One
    // ingress serves one socket, whose cores differ in their low id bits.
    localparam WARP_W = `UP(`CLOG2(`VX_CFG_SOCKET_SIZE) + NW_BITS);
    mem_bus_attr_t beat_attr;
    assign beat_attr = mem_bus_attr_t'(mem_bus_if.req_data.attr);
    wire [WARP_W-1:0] beat_warp = WARP_W'(beat_attr.amo.hart_id >> NT_BITS);

    // ── beat decode ────────────────────────────────────────────────────────
    wire [LINE_ADDRW-1:0] line_addr = mem_bus_if.req_data.addr;

    // The bypass path widens a word write into a line write whose byteen selects
    // the words, so recover the word indices from the byteen.
    wire [WORDS_PER_LINE-1:0] word_en;
    for (genvar w = 0; w < WORDS_PER_LINE; ++w) begin : g_word_en
        assign word_en[w] = |mem_bus_if.req_data.byteen[w * WORD_SIZE +: WORD_SIZE];
    end

    // A beat can carry MORE THAN ONE aperture word. An export record is 4 or 8
    // bytes, so several of them -- and both words of a colour+depth pair -- fit
    // inside one line, and the LSU merges the lanes that share a line into a
    // single write. Taking only the lowest word and releasing the beat would drop
    // every other fragment on the floor, so the beat is drained a word at a time
    // and only released once the last word has gone. Words are drained
    // low-to-high, which is also colour-before-depth within a pair, so the hold
    // table sees the allocating word first.
    reg [WORDS_PER_LINE-1:0] word_rem_r;    // words of the held beat still to drain
    reg                      draining_r;

    wire [WORDS_PER_LINE-1:0] word_todo = draining_r ? word_rem_r : word_en;

    wire [WORDS_PER_LINE-1:0] word_onehot;
    wire [WSEL_BITS-1:0]      wsel;
    VX_priority_encoder #(
        .N (WORDS_PER_LINE)
    ) wsel_enc (
        .data_in    (word_todo),
        .onehot_out (word_onehot),
        .index_out  (wsel),
        `UNUSED_PIN (valid_out)
    );

    wire [WORDS_PER_LINE-1:0] word_next = word_todo & ~word_onehot;
    wire                      last_word = (word_next == '0);

    wire [`VX_CFG_XLEN-1:0] byte_addr =
        (`VX_CFG_XLEN'(line_addr) << `CLOG2(DATA_SIZE)) | (`VX_CFG_XLEN'(wsel) << 2);

    wire [`VX_CFG_XLEN-1:0] aperture_off = byte_addr - `VX_CFG_XLEN'(`VX_MEM_OM_BASE_ADDR);

    // two-word record (colour + depth) vs one-word (colour only, or depth only)
    wire is_pair = (dcrs.aperture_record_shift == 2'd3);

    // Which word of the record this beat carries. In one-word mode the shader
    // emits exactly one of colour/depth, and the DCR says which.
    wire beat_is_depth = is_pair ? aperture_off[2] : dcrs.aperture_depth_only;

    wire [`VX_CFG_XLEN-1:0] record_idx = aperture_off >> dcrs.aperture_record_shift;

    // Zero-extend before slicing: py's base is a DCR, so the window can run past
    // the top of record_idx on a narrow framebuffer.
    localparam REC_EXT_W = `VX_CFG_XLEN + `VX_OM_DIM_BITS;
    wire [REC_EXT_W-1:0] rec_ext = REC_EXT_W'(record_idx);

    wire [31:0] xb = 32'(dcrs.aperture_xbits);
    wire [31:0] yb = 32'(dcrs.aperture_ybits);
    // The sample index's width, above y in an address-meta record.
    wire [31:0] sb = dcrs.msaa ? 32'(SAMPLE_BITS) : 32'd0;

    // The record index packs {face, y, x} in xbits/ybits-wide fields, so each
    // field must be masked to its own width on the way out. Slicing DIM_BITS off
    // the bottom leaves y sitting above x, which the colour buffer's row-major
    // address arithmetic then folds back in as extra rows.
    wire [`VX_OM_DIM_BITS-1:0] x_mask = `VX_OM_DIM_BITS'((32'd1 << xb) - 32'd1);
    wire [`VX_OM_DIM_BITS-1:0] y_mask = `VX_OM_DIM_BITS'((32'd1 << yb) - 32'd1);

    wire [`VX_OM_DIM_BITS-1:0] px   = rec_ext[0 +: `VX_OM_DIM_BITS] & x_mask;
    wire [`VX_OM_DIM_BITS-1:0] py   = rec_ext[xb +: `VX_OM_DIM_BITS] & y_mask;
    // A one-word record carries face above y and has attachment zero. A
    // colour+depth pair addresses the pixel only: face and the attachment ride
    // the depth word (OM_DEPTH_WORD_*), which keeps the whole window for x and y.
    // A float depth fills the depth word, so its pair carries both above y, the
    // attachment above the face.
    wire                       addr_meta = ~is_pair || dcrs.depth_float;
    wire [SAMPLE_BITS-1:0]     sample_addr = dcrs.msaa ? rec_ext[xb + yb +: SAMPLE_BITS] : '0;
    wire                       face_addr = addr_meta && rec_ext[xb + yb + sb];
    wire [OM_RT_IDX_BITS-1:0]  rt_addr   = (is_pair && dcrs.depth_float)
                                         ? rec_ext[xb + yb + sb + 1 +: OM_RT_IDX_BITS] : '0;

    localparam OM_DEPTH_WORD_RT     = `VX_OM_DEPTH_WORD_RT_SHIFT;
    localparam OM_DEPTH_WORD_FACE   = `VX_OM_DEPTH_WORD_FACE_SHIFT;
    localparam OM_DEPTH_WORD_SAMPLE = `VX_OM_DEPTH_WORD_SAMPLE_SHIFT;

    `STATIC_ASSERT((OM_DEPTH_WORD_RT >= `VX_OM_DEPTH_BITS)
                && (OM_DEPTH_WORD_RT + OM_RT_IDX_BITS <= OM_DEPTH_WORD_FACE)
                && (OM_DEPTH_WORD_FACE < OM_DEPTH_WORD_SAMPLE)
                && (OM_DEPTH_WORD_SAMPLE + SAMPLE_BITS <= 32), ("depth word fields overlap"))

    wire [31:0] wsel_ext = 32'(wsel);
    wire [31:0] beat_word = mem_bus_if.req_data.data[wsel_ext * 32 +: 32];

    // one word of the beat is consumed per cycle; the beat itself is released on
    // its last word (see word_todo).
    //
    // The per-word decode is a deep cone out of the held beat, so the decoded
    // word is registered through an in-order elastic stage before the hold
    // table — preserving the colour-before-depth arrival order the pairing
    // relies on.
    wire word_fire;
    wire rec_ready;

    wire                       rec_valid;
    wire [UUID_WIDTH-1:0]      s2_uuid;
    wire [31:0]                s2_word;
    wire [`VX_CFG_XLEN-1:0]    s2_record_idx;
    wire [WARP_W-1:0]          s2_warp;
    wire [`VX_OM_DIM_BITS-1:0] s2_px;
    wire [`VX_OM_DIM_BITS-1:0] s2_py;
    wire                       s2_face_addr;
    wire [SAMPLE_BITS-1:0]     s2_sample_addr;
    wire [OM_RT_IDX_BITS-1:0]  s2_rt_addr;
    wire                       s2_addr_meta;
    wire                       s2_is_depth;
    wire                       s2_is_pair;
    wire                       s2_ready;

    VX_elastic_buffer #(
        .DATAW   (UUID_WIDTH + 32 + `VX_CFG_XLEN + WARP_W + 2 * `VX_OM_DIM_BITS + SAMPLE_BITS + OM_RT_IDX_BITS + 4),
        .SIZE    (2),
        .OUT_REG (1)
    ) rec_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_bus_if.req_valid),
        .ready_in  (rec_ready),
        .data_in   ({mem_bus_if.req_data.tag.uuid, beat_word, record_idx, beat_warp,
                     px, py, face_addr, sample_addr, rt_addr, addr_meta, beat_is_depth, is_pair}),
        .data_out  ({s2_uuid, s2_word, s2_record_idx, s2_warp,
                     s2_px, s2_py, s2_face_addr, s2_sample_addr, s2_rt_addr, s2_addr_meta, s2_is_depth, s2_is_pair}),
        .valid_out (rec_valid),
        .ready_out (s2_ready)
    );

    // ── the hold table (two-word mode) ─────────────────────────────────────
    reg [MAX_OPEN-1:0]                       open_valid;
    reg [MAX_OPEN-1:0][`VX_CFG_XLEN-1:0]     open_rec;
    reg [MAX_OPEN-1:0][WARP_W-1:0]           open_warp;
    reg [MAX_OPEN-1:0][31:0]                 open_colour;

    // match this word against the open colour record of its pixel and warp
    wire [MAX_OPEN-1:0] hit_vec;
    for (genvar i = 0; i < MAX_OPEN; ++i) begin : g_hit
        assign hit_vec[i] = open_valid[i] && (open_rec[i] == s2_record_idx) && (open_warp[i] == s2_warp);
    end
    wire hit = |hit_vec;

    wire [OPEN_IDXW-1:0] hit_idx;
    VX_priority_encoder #(
        .N (MAX_OPEN)
    ) hit_enc (
        .data_in    (hit_vec),
        `UNUSED_PIN (onehot_out),
        .index_out  (hit_idx),
        `UNUSED_PIN (valid_out)
    );

    // At most one open record matches (asserted below): two open records of one
    // index and warp would leave a depth word's colour ambiguous. So the colour is the
    // AND-OR of the matching entries, with no index encoded on the way to
    // req_buf; the index only clears the entry.
    logic [31:0] hit_colour;
    always_comb begin
        hit_colour = '0;
        for (integer i = 0; i < MAX_OPEN; ++i) begin
            hit_colour = hit_colour | (hit_vec[i] ? open_colour[i] : 32'd0);
        end
    end

    wire [OPEN_IDXW-1:0] free_idx;
    wire                 has_free;
    VX_priority_encoder #(
        .N (MAX_OPEN)
    ) free_enc (
        .data_in    (~open_valid),
        `UNUSED_PIN (onehot_out),
        .index_out  (free_idx),
        .valid_out  (has_free)
    );

    // In two-word mode a colour word only ALLOCATES; a depth word COMPLETES the
    // record it matches and fires the fragment.
    // A depth word always matches its open colour record (asserted below: the
    // fu_lock keeps a pair together), so it fires on its own, and the record
    // compare stays off the handshake and the table's write enables; it only
    // picks the colour and the entry to clear.
    wire alloc = s2_is_pair && ~s2_is_depth;
    wire fire  = ~s2_is_pair || s2_is_depth;
    // = s2_fire && alloc: an allocating word never fires, so it leaves as soon as it is valid
    wire alloc_fire = rec_valid && alloc;

    // ── the om_bus request ─────────────────────────────────────────────────
    // One fragment per beat, which is why the OM core is beat-serial
    // (OM_CORE_LANES = 1): a fragment's colour+depth accesses drain through the
    // ocache at bank rate, so a wider transport buys no fill rate. The fill-rate
    // levers are NUM_OM_CORES and OCACHE_NUM_BANKS, not the request width.
    wire [31:0] frag_colour = s2_is_depth ? hit_colour : s2_word;
    wire [31:0] frag_word   = s2_is_depth ? s2_word : 32'd0;
    // A D24S8 pair fires on its depth word, which carries the face and
    // attachment; a float word is all depth, and the address carries them.
    wire                      s2_face = s2_addr_meta ? s2_face_addr
                                                     : frag_word[OM_DEPTH_WORD_FACE];
    wire [OM_RT_IDX_BITS-1:0] s2_rt   = s2_addr_meta ? s2_rt_addr
                                                     : frag_word[OM_DEPTH_WORD_RT +: OM_RT_IDX_BITS];
    // The fragment's column: under 4x its sample's, within the pixel's four.
    wire [SAMPLE_BITS-1:0]    s2_sample = s2_addr_meta ? s2_sample_addr
                                                     : (dcrs.msaa ? frag_word[OM_DEPTH_WORD_SAMPLE +: SAMPLE_BITS] : '0);
    wire [`VX_OM_DIM_BITS-1:0] s2_col = dcrs.msaa ? {s2_px[`VX_OM_DIM_BITS-SAMPLE_BITS-1:0], s2_sample}
                                                  : s2_px;
    wire [`VX_OM_DEPTH_BUS_BITS-1:0] frag_depth = dcrs.depth_float
        ? `VX_OM_DEPTH_BUS_BITS'(frag_word)
        : `VX_OM_DEPTH_BUS_BITS'(frag_word[`VX_OM_DEPTH_BITS-1:0]);

    wire om_ready;
    wire [NUM_LANES-1:0] frag_mask;
    assign frag_mask = NUM_LANES'(1);

    VX_elastic_buffer #(
        .DATAW   (UUID_WIDTH + OM_RT_IDX_BITS + NUM_LANES * (1 + 2 * `VX_OM_DIM_BITS + 32 + `VX_OM_DEPTH_BUS_BITS + 1)),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rec_valid && fire),
        .ready_in  (om_ready),
        .data_in   ({s2_uuid,
                     frag_mask,
                     {NUM_LANES{s2_col}},
                     {NUM_LANES{s2_py}},
                     {NUM_LANES{frag_colour}},
                     {NUM_LANES{frag_depth}},
                     {NUM_LANES{s2_face}},
                     s2_rt}),
        .data_out  ({om_bus_if.req_data.uuid, om_bus_if.req_data.mask,
                     om_bus_if.req_data.pos_x, om_bus_if.req_data.pos_y,
                     om_bus_if.req_data.color, om_bus_if.req_data.depth,
                     om_bus_if.req_data.face, om_bus_if.req_data.rt}),
        .valid_out (om_bus_if.req_valid),
        .ready_out (om_bus_if.req_ready)
    );

    // An allocating word is never refused (the table cannot fill), so the only
    // back-pressure is the om_bus itself, through the record stage.
    wire s2_fire = rec_valid && (fire ? om_ready : 1'b1);
    assign s2_ready = fire ? om_ready : 1'b1;

    // The beat is held until its last word has entered the record stage.
    assign word_fire = mem_bus_if.req_valid && rec_ready;
    assign mem_bus_if.req_ready = word_fire && last_word;

    always @(posedge clk) begin
        if (reset) begin
            open_valid <= '0;
            word_rem_r <= '0;
            draining_r <= 1'b0;
        end else begin
            if (word_fire) begin
                draining_r <= ~last_word;
                word_rem_r <= word_next;
            end
            if (alloc_fire) begin
                open_valid[free_idx]  <= 1'b1;
                open_rec[free_idx]    <= s2_record_idx;
                open_warp[free_idx]   <= s2_warp;
                open_colour[free_idx] <= s2_word;
            end
            if (s2_fire && s2_is_pair && s2_is_depth && hit) begin
                open_valid[hit_idx] <= 1'b0;
            end
        end
    end

    assign busy = (open_valid != '0) || rec_valid || om_bus_if.req_valid;

    // Work that completes without another beat. An open record waits for its
    // depth beat, which may be queued behind a flush token held at the steer.
    assign frag_pending = rec_valid || om_bus_if.req_valid;

    `RUNTIME_ASSERT(alloc_fire == (s2_fire && alloc),
        ("%t: *** %s: an allocating word's write enable differs from its fire", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(s2_fire && alloc && ~has_free),
        ("%t: *** %s: OM ingress hold table overflow — MAX_OPEN bound is wrong", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(rec_valid && (hit_vec & (hit_vec - MAX_OPEN'(1))) != '0),
        ("%t: *** %s: two open colour records share index %0d and warp %0d", $time, INSTANCE_ID, s2_record_idx, s2_warp))
    `RUNTIME_ASSERT(~(rec_valid && s2_is_pair && s2_is_depth && ~hit),
        ("%t: *** %s: depth word with no open colour record — the fu_lock pair was split", $time, INSTANCE_ID))
    // A 4x column holds the pixel's x in all but its sample bits.
    `RUNTIME_ASSERT(~(rec_valid && fire && dcrs.msaa && (s2_px >> (`VX_OM_DIM_BITS - SAMPLE_BITS)) != '0),
        ("%t: *** %s: 4x fragment x=%0d past the column field", $time, INSTANCE_ID, s2_px))

    `UNUSED_VAR (mem_bus_if.req_data.rw)
    `UNUSED_VAR (beat_attr)
    `UNUSED_VAR (mem_bus_if.rsp_ready)
    assign mem_bus_if.rsp_valid = 1'b0;
    assign mem_bus_if.rsp_data  = '0;

endmodule
