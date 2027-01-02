// Copyright © 2019-2026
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

`include "VX_tex_define.vh"

// The D stage at the head of VX_tex_core's input, and the unit's one texture-
// state store. The store has SLOTS descriptor rows (0 .. SLOTS-1), a cache of
// in-memory descriptors, and one pinned row per DCR stage (SLOTS + stage). Every
// head takes one compare cycle:
//   descriptor head: its handle (handle[HB-1:3]) is compared against the
//         descriptor rows' tags, fully associative.
//   stage head: its row hits unless a DCR write changed the stage since the row
//         was last copied from VX_tex_dcr's shadow.
//   hit:  `resolved` and `slot` are registered with the row's state (the row
//         RAM's registered read); the head enters the core from the next cycle.
//   descriptor miss: the head waits while the victim is filled: bytes [0,100)
//         of the texstate (the LAYOUT form) as tcache words, 7 of 16 bytes or
//         25 of 4 bytes, from the cycle after the compare, one a cycle;
//         responses in any order write the staging register; the cycle after
//         the last one, finalize decodes it into the row; the head then
//         compares again.
//   stage miss (the refresh): 4 cycles copy the shadow into the stage's row,
//         one level group (4 offsets) a cycle; the head then compares again. A
//         DCR write to the stage during the copy leaves the row invalid, so the
//         head refreshes again.
// Only the head resolves and never during a fill or refresh, so no row is held
// while a victim is chosen. The descriptor rows are emptied by reset and by the
// tcache flush only; the stage rows by reset and by their stage's DCR writes.
// On FPGA the rows' mip offsets live in per-lane LUTRAM banks (bank b holds the
// levels l with l mod 4 == b), written from the fill responses and the refresh,
// so the core never multiplexes a row's 16 offsets per lane; on ASIC they ride
// in the row. The compare registers each lane's bank addresses, and the banks
// are read in the entry cycle, so the tag compare never drives a bank's address.
module VX_tex_desc import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1,
    parameter SLOTS     = `TEX_DESC_SLOTS,
    parameter STAGES    = `VX_TEX_STAGE_COUNT
) (
    input wire clk,
    input wire reset,

    // the tcache flush (level-held): empties the descriptor rows
    input wire                              flush,

    // the head of the TEX input
    input wire                              head_valid,
    input wire                              head_desc,
    input wire [TEX_STAGE_BITS-1:0]         head_stage,
    input wire [TEX_HANDLE_BITS-1:0]        head_handle,
    // each lane's lod operand as the core reads it (for vx_tex_cmp, the fields
    // above its coordinates), and whether the head is a vx_tex_cmp
    input wire [NUM_LANES-1:0][TEX_ARG_BITS-1:0] head_arg,
    input wire                              head_cmp,
    input wire                              head_fire,

    output wire                             resolved,
    output wire [`LOG2UP(SLOTS + STAGES)-1:0] slot,
    output tex_state_t                      slot_state,
    output wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] mip_off,
    // a descriptor row was (re)written this cycle
    output wire                             fin,

    // VX_tex_dcr's shadow: its state writes, and the refresh's reads
    input wire                              dcr_wr_valid,
    input wire [TEX_STAGE_BITS-1:0]         dcr_wr_stage,
    output wire [TEX_STAGE_BITS-1:0]        ref_stage,
    input tex_state_t                       ref_state,
`ifndef ASIC
    output wire [1:0]                       ref_k,
    input wire [3:0][`TEX_MIPOFF_BITS-1:0]  ref_mipoff,
`endif

    // fill word reads (tcache words), and their responses
    output wire                             fill_req_valid,
    output wire [TCACHE_ADDR_WIDTH-1:0]     fill_req_addr,
    output wire [TEX_DESC_FILL_K_BITS-1:0]  fill_req_k,
    input wire                              fill_req_ready,
    input wire                              fill_rsp_valid,
    input wire [TEX_DESC_FILL_K_BITS-1:0]   fill_rsp_k,
    input wire [TCACHE_WORD_SIZE/4-1:0][31:0] fill_rsp_data
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT (TCACHE_WORD_SIZE == 16 || TCACHE_WORD_SIZE == 4, ("descriptor fills read 16- or 4-byte tcache words"))
    `STATIC_ASSERT (SLOTS >= 1, ("invalid parameter"))
    `STATIC_ASSERT (STAGES <= (1 << TEX_STAGE_BITS), ("invalid parameter"))

    localparam ROWS    = SLOTS + STAGES;
    localparam ROW_W   = `LOG2UP(ROWS);
    localparam SLOT_W  = `LOG2UP(SLOTS);
    localparam AGE_W   = `LOG2UP(SLOTS);
    localparam TAG_W   = TEX_HANDLE_BITS - 3;
    // a fill word holds WPW descriptor words; the handle is 8-byte aligned, so
    // a 16-byte word's first descriptor word sits at lane 2*handle[3]
    localparam WPW     = TCACHE_WORD_SIZE / 4;
    localparam WSB     = `CLOG2(TCACHE_WORD_SIZE);
    localparam WORDS   = TEX_DESC_FILL_WORDS;
    localparam KW      = TEX_DESC_FILL_K_BITS;
    localparam NLODS   = `VX_TEX_LOD_MAX + 1;
    localparam MIPW    = `TEX_MIPOFF_BITS;
    // texstate words: base (0, 1), mip_off (2..17), logdim, format, filter,
    // wrap, width, height, border (18..24)
    localparam W_MIP   = 2;
    localparam W_LOGD  = 18;
    localparam W_FMT   = 19;
    localparam W_FILT  = 20;
    localparam W_WRAP  = 21;
    localparam W_WIDTH = 22;
    localparam W_HEIGHT= 23;
    localparam W_BORDER= 24;
    localparam NWORDS  = 25;
    // the base's upper word is read where ADDR reaches past bit 31
    localparam BASE_HI = ((`TEX_ADDR_BITS + 6) > 32);
`ifdef VX_DBG_TEX_DESC_BAD
    localparam BAD = `VX_DBG_TEX_DESC_BAD;
`else
    localparam BAD = 0;
`endif
`ifdef ASIC
    localparam MIP_IN_ROW = 1;
`else
    localparam MIP_IN_ROW = 0;
`endif

    localparam S_IDLE = 2'd0, S_FILL = 2'd1, S_FIN = 2'd2, S_REF = 2'd3;

    reg [1:0]             state;
    reg                   resolved_r;
    reg [ROW_W-1:0]       slot_r;
    reg [SLOTS-1:0]       valid;
    reg [STAGES-1:0]      stage_ok;
    reg [SLOTS-1:0][TAG_W-1:0] tags;
    reg [SLOTS-1:0][AGE_W-1:0] ages;
    reg [SLOT_W-1:0]      fill_slot;
    reg [TEX_HANDLE_BITS-1:3] fill_handle;
    reg [TCACHE_ADDR_WIDTH-1:0] fill_addr;
    reg [KW-1:0]          issued, arrived;
    reg [TEX_STAGE_BITS-1:0] ref_stage_r;
    reg [1:0]             ref_k_r;
    reg                   ref_abort;

    // ---- compare ------------------------------------------------------------

    wire [TAG_W-1:0] head_tag = head_handle[TEX_HANDLE_BITS-1:3];
    `UNUSED_VAR (head_handle[2:0])
    wire [SLOTS-1:0] hit_oh;
    for (genvar i = 0; i < SLOTS; ++i) begin : g_cmp
        if (BAD == 1) begin : g_bad
            // known-bad control 1: a 4-bit tag (bits [6:3]): descriptors 16
            // table entries apart alias
            assign hit_oh[i] = valid[i] && (tags[i][3:0] == head_tag[3:0]);
            `UNUSED_VAR ({tags[i][TAG_W-1:4], head_tag[TAG_W-1:4]})
        end else begin : g_tag
            assign hit_oh[i] = valid[i] && (tags[i] == head_tag);
        end
    end
    wire any_hit = (| hit_oh);
    wire [SLOT_W-1:0] hit_idx;
    VX_onehot_encoder #(
        .N (SLOTS)
    ) hit_enc (
        .data_in  (hit_oh),
        .data_out (hit_idx),
        `UNUSED_PIN (valid_out)
    );
    wire [ROW_W-1:0] stage_row = ROW_W'(SLOTS) + ROW_W'(head_stage);
    wire stage_hit = stage_ok[head_stage];

    wire cmp_en   = (state == S_IDLE) && ~resolved_r && head_valid;
    wire dhit_en  = cmp_en && head_desc && any_hit;
    wire miss_en  = cmp_en && head_desc && ~any_hit;
    wire shit_en  = cmp_en && ~head_desc && stage_hit;
    wire ref_en   = cmp_en && ~head_desc && ~stage_hit;
    wire hit_en   = dhit_en || shit_en;
    wire [ROW_W-1:0] hit_row = head_desc ? ROW_W'(hit_idx) : stage_row;
    wire fin_en   = (state == S_FIN);
    wire ref_last = (state == S_REF) && (ref_k_r == 2'd3);
    // the refresh writes the row in its first cycle
    wire ref_row_en = (state == S_REF) && (ref_k_r == 2'd0);
    wire [ROW_W-1:0] ref_row = ROW_W'(SLOTS) + ROW_W'(ref_stage_r);

    // ---- victim: the lowest invalid descriptor row, else the least recently used

    wire [SLOT_W-1:0] inv_idx, old_idx;
    wire inv_any;
    VX_priority_encoder #(
        .N (SLOTS)
    ) inv_enc (
        .data_in   (~valid),
        .index_out (inv_idx),
        `UNUSED_PIN (onehot_out),
        .valid_out (inv_any)
    );
    wire [SLOTS-1:0] old_oh;
    for (genvar i = 0; i < SLOTS; ++i) begin : g_old
        assign old_oh[i] = (ages[i] == AGE_W'(SLOTS - 1));
    end
    VX_onehot_encoder #(
        .N (SLOTS)
    ) old_enc (
        .data_in  (old_oh),
        .data_out (old_idx),
        `UNUSED_PIN (valid_out)
    );
    wire [SLOT_W-1:0] victim = inv_any ? inv_idx : old_idx;

    // ---- LRU ages: a permutation; a touched descriptor row becomes the youngest

    wire touch_en = dhit_en || fin_en;
    wire [SLOT_W-1:0] touch_idx = fin_en ? fill_slot : hit_idx;
    wire [AGE_W-1:0] touch_age = ages[touch_idx];

    // ---- staging register and fill FSM -------------------------------------

    // the first descriptor word's lane in a fill word (0 with 4-byte words)
    wire [1:0] h_off = (WPW == 4) ? {fill_handle[3], 1'b0} : 2'b0;
    // known-bad control 4: the aligner's lane select ignores handle[3]
    wire [1:0] h_sel = (BAD == 4) ? 2'b0 : h_off;
    wire rsp_last = fill_rsp_valid && (arrived == KW'(WORDS - 1));

    wire [NWORDS-1:0][31:0] stage_w;
    for (genvar j = 0; j < NWORDS; ++j) begin : g_stage
        localparam KEEP = (j == 0) || (BASE_HI && j == 1) || (j >= W_LOGD) || (MIP_IN_ROW && j >= W_MIP);
        if (KEEP) begin : g_keep
            // descriptor word j sits in fill word (j + h_off) / WPW, lane
            // (j + h_off) % WPW
            wire [5:0] pos  = 6'(j) + 6'(h_off);
            wire [5:0] lpos = 6'(j) + 6'(h_sel);
            wire [KW-1:0] wk;
            wire [31:0]   wd;
            if (WPW == 4) begin : g_w16
                assign wk = KW'(pos[5:2]);
                assign wd = fill_rsp_data[lpos[1:0]];
                `UNUSED_VAR ({pos[1:0], lpos[5:2]})
            end else begin : g_w4
                assign wk = KW'(pos);
                assign wd = fill_rsp_data[0];
                `UNUSED_VAR ({lpos, pos[5]})
            end
            reg [31:0] word_r;
            always @(posedge clk) begin
                if (fill_rsp_valid && (fill_rsp_k == wk)) begin
                    word_r <= wd;
                end
            end
            assign stage_w[j] = word_r;
        end else begin : g_skip
            assign stage_w[j] = '0;
        end
    end

    // ---- finalize decode: the values a DCR write of the same texstate stores

    tex_state_t fin_slot;
    wire [63:0] fin_base = {stage_w[1], stage_w[0]};
    wire [31:0] fin_w = (stage_w[W_WIDTH] != 0) ? stage_w[W_WIDTH] : (32'd1 << stage_w[W_LOGD][15:0]);
    wire [31:0] fin_h = (stage_w[W_HEIGHT] != 0) ? stage_w[W_HEIGHT] : (32'd1 << stage_w[W_LOGD][31:16]);
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    wire [1:0]  fin_li = stage_w[W_FILT][29:28];
    reg  [31:0] li_layout;
    always @(*) begin
        case (fin_li)
        2'd1: li_layout = `VX_TEX_LAYOUT_CANONICAL | `VX_TEX_LAYOUT_ALIGN_X | `VX_TEX_LAYOUT_ALIGN_Y | 32'd6;
        2'd2: li_layout = `VX_TEX_LAYOUT_CANONICAL | `VX_TEX_LAYOUT_ALIGN_X | 32'd6;
        2'd3: li_layout = `VX_TEX_LAYOUT_CANONICAL;
        default: li_layout = '0;
        endcase
    end
    `UNUSED_VAR (li_layout)
`endif
    always @(*) begin
        fin_slot = '0;
        fin_slot.dims[0]      = fin_w[TEX_DIM_W-1:0];
        fin_slot.dims[1]      = fin_h[TEX_DIM_W-1:0];
        fin_slot.wraps[0]     = stage_w[W_WRAP][0  +: TEX_WRAP_BITS];
        fin_slot.wraps[1]     = stage_w[W_WRAP][16 +: TEX_WRAP_BITS];
        fin_slot.baseaddr     = fin_base[6 +: `TEX_ADDR_BITS];
        // the base's low bits ride the layer term (a descriptor head's layer
        // operand is 1)
        fin_slot.layer_stride = 32'(fin_base[5:0]);
        fin_slot.format       = tex_format_clamp(32'(stage_w[W_FMT][6:0]));
        fin_slot.filter       = stage_w[W_FILT][TEX_FILTER_BITS-1:0];
        fin_slot.reduction    = stage_w[W_FILT][`VX_TEX_FILTER_REDUCTION_SHIFT +: 2];
    `ifdef VX_CFG_TEX_DESC_CMP_ENABLE
        // the compare function a vx_tex_cmp naming this descriptor tests,
        // from the filter word's HW_CMP bits ([1:0] at 31:30, [2] at 15;
        // gfx_sw_tex_filter_hw_cmp_pack); 0 (ALWAYS) when the driver set none
        fin_slot.compare      = TEX_CMP_BITS'({stage_w[W_FILT][15], stage_w[W_FILT][31:30]});
    `endif
        fin_slot.border       = stage_w[W_BORDER];
    `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
        // the HW_LAYOUT index names a canonical layout (gfx_tex_desc_layout);
        // index 0 loads LAYOUT 0
        fin_slot.layout.row_align = li_layout[0 +: `VX_TEX_LAYOUT_ROW_ALIGN_BITS];
        fin_slot.layout.align_x   = (li_layout & `VX_TEX_LAYOUT_ALIGN_X) != 0;
        fin_slot.layout.align_y   = (li_layout & `VX_TEX_LAYOUT_ALIGN_Y) != 0;
        fin_slot.layout.canonical = (li_layout & `VX_TEX_LAYOUT_CANONICAL) != 0;
    `endif
    `ifdef ASIC
        for (integer l = 0; l < NLODS; ++l) begin
            fin_slot.mipoff[l] = stage_w[W_MIP + l][MIPW-1:0];
        end
    `endif
    end
    `UNUSED_VAR ({stage_w, fin_base, fin_w, fin_h})

    // ---- state ---------------------------------------------------------------

    wire wr_ref_stage = dcr_wr_valid && (dcr_wr_stage == ref_stage_r);

    always @(posedge clk) begin
        if (reset) begin
            state      <= S_IDLE;
            resolved_r <= 1'b0;
            valid      <= '0;
            stage_ok   <= '0;
            issued     <= '0;
            arrived    <= '0;
            ref_k_r    <= '0;
            ref_abort  <= 1'b0;
            for (integer i = 0; i < SLOTS; ++i) begin
                ages[i] <= AGE_W'(i);
            end
        end else begin
            if (hit_en) begin
                resolved_r <= 1'b1;
            end else if (head_fire && (BAD != 3)) begin
                // (known-bad control 3: the resolve outlives its head, so the
                // next head samples this row with no compare)
                resolved_r <= 1'b0;
            end
            if (touch_en) begin
                for (integer i = 0; i < SLOTS; ++i) begin
                    if (SLOT_W'(i) == touch_idx) begin
                        ages[i] <= '0;
                    end else if (ages[i] < touch_age) begin
                        ages[i] <= ages[i] + AGE_W'(1);
                    end
                end
            end
            case (state)
            S_IDLE: begin
                issued  <= '0;
                arrived <= '0;
                if (miss_en) begin
                    state   <= S_FILL;
                    valid[victim] <= 1'b0;
                end else if (ref_en) begin
                    state     <= S_REF;
                    ref_k_r   <= '0;
                    ref_abort <= 1'b0;
                end
            end
            S_FILL: begin
                if (fill_req_valid && fill_req_ready) begin
                    issued <= issued + KW'(1);
                end
                if (fill_rsp_valid) begin
                    arrived <= arrived + KW'(1);
                end
                if (rsp_last) begin
                    state <= S_FIN;
                end
            end
            S_FIN: begin
                valid[fill_slot] <= 1'b1;
                state <= S_IDLE;
            end
            default: begin // S_REF
                ref_k_r <= ref_k_r + 2'd1;
                if (wr_ref_stage) begin
                    ref_abort <= 1'b1;
                end
                if (ref_last) begin
                    stage_ok[ref_stage_r] <= ~(ref_abort || wr_ref_stage);
                    state <= S_IDLE;
                end
            end
            endcase
            // a state write invalidates its stage's row (after the refresh's set)
            if (dcr_wr_valid) begin
                stage_ok[dcr_wr_stage] <= 1'b0;
            end
            if (flush && (BAD != 2)) begin
                // (known-bad control 2: no invalidation)
                valid      <= '0;
                resolved_r <= 1'b0;
            end
        end
        if (hit_en) begin
            slot_r <= hit_row;
        end
        if (ref_en) begin
            ref_stage_r <= head_stage;
        end
        // the fill's head and victim are taken in every idle cycle, so a miss
        // keeps the ones of its compare cycle and the compare drives no enable
        if (state == S_IDLE) begin
            fill_slot   <= victim;
            fill_handle <= head_handle[TEX_HANDLE_BITS-1:3];
            fill_addr   <= head_handle[TEX_HANDLE_BITS-1:WSB];
        end else if (fill_req_valid && fill_req_ready) begin
            fill_addr   <= fill_addr + TCACHE_ADDR_WIDTH'(1);
        end
        if (fin_en) begin
            tags[fill_slot] <= TAG_W'(fill_handle);
        end
    end

    // a registered output: the first word goes the cycle after the miss
    assign fill_req_valid = (state == S_FILL) && (issued != KW'(WORDS));
    assign fill_req_addr  = fill_addr;
    assign fill_req_k     = issued;

    assign ref_stage = ref_stage_r;

    // ---- row RAM: written at finalize and refresh, read (registered) at the
    // compare; the read repeats until the head resolves, then holds

    wire             row_we    = fin_en || ref_row_en;
    wire [ROW_W-1:0] row_waddr = fin_en ? ROW_W'(fill_slot) : ref_row;
    tex_state_t      row_wdata;
    assign row_wdata = fin_en ? fin_slot : ref_state;

    VX_dp_ram #(
        .DATAW    ($bits(tex_state_t)),
        .SIZE     (ROWS),
        .OUT_REG  (1),
        .RDW_MODE ("R"),
        .LUTRAM   (1)
    ) slot_ram (
        .clk   (clk),
        .reset (reset),
        .read  (~resolved_r),
        .write (row_we),
        .wren  (1'b1),
        .waddr (row_waddr),
        .wdata (row_wdata),
        .raddr (hit_row),
        .rdata (slot_state)
    );

`ifdef ASIC
    assign mip_off = '0;
    `UNUSED_VAR ({head_arg, head_cmp})
`else
    // ---- FPGA: the rows' mip offsets in per-lane banks ---------------------
    // Each row's FILTER mip-linear bit, beside its tag, gives the head's levels
    // in the compare cycle (the core recomputes the same levels at entry from
    // the row's FILTER).
    reg [ROWS-1:0] mipl;
    always @(posedge clk) begin
        if (fin_en) begin
            mipl[ROW_W'(fill_slot)] <= fin_slot.filter[TEX_FILTER_BITS-1];
        end
        if (ref_row_en) begin
            mipl[ref_row] <= ref_state.filter[TEX_FILTER_BITS-1];
        end
    end
    wire [SLOTS-1:0]  dmipl = mipl[SLOTS-1:0];
    wire [STAGES-1:0] smipl = mipl[ROWS-1:SLOTS];

    // The hit row's mip-linear bit and index set every bank's read address:
    // one kept copy per group of LGRP lanes, so each copy's net stays local to
    // its lanes. The compare registers the index per group; the banks read
    // from that register in the entry cycle.
    localparam LGRP  = 2;
    localparam NGRPS = `CDIV(NUM_LANES, LGRP);
    wire [NGRPS-1:0]             grp_mipl;
    wire [NGRPS-1:0][ROW_W-1:0]  grp_idx;
    for (genvar g = 0; g < NGRPS; ++g) begin : g_grp
        `PRESERVE_NET wire mipl_w = head_desc ? (| (hit_oh & dmipl)) : smipl[head_stage];
        wire [SLOT_W-1:0] didx_w;
        VX_onehot_encoder #(
            .N (SLOTS)
        ) grp_enc (
            .data_in  (hit_oh),
            .data_out (didx_w),
            `UNUSED_PIN (valid_out)
        );
        `PRESERVE_NET reg [ROW_W-1:0] idx_q;
        always @(posedge clk) begin
            if (~resolved_r) begin
                idx_q <= head_desc ? ROW_W'(didx_w) : stage_row;
            end
        end
        assign grp_mipl[g] = mipl_w;
        assign grp_idx[g]  = idx_q;
    end

    localparam BANK_SIZE = ROWS * (NLODS / 4);
    localparam BANK_AW   = `LOG2UP(BANK_SIZE);
    `STATIC_ASSERT (NLODS == 16, ("invalid parameter"))

    // the bank writes: a fill response's mip-offset words (consecutive levels,
    // one per bank), or the refresh's level group k (level 4k + b in bank b)
    wire [3:0]               bank_we;
    wire [3:0][BANK_AW-1:0]  bank_waddr;
    wire [3:0][MIPW-1:0]     bank_wdata;
    for (genvar b = 0; b < 4; ++b) begin : g_bank_w
        // the response's first level: WPW*k - 2 - h_off (W_MIP = 2); bank b
        // takes the level l == b (mod 4) among the response's WPW levels
        wire signed [7:0] base_l = $signed({1'b0, 7'(fill_rsp_k) * 7'(WPW)}) - 8'sd2 - $signed({6'b0, h_off});
        wire [1:0] off = 2'(b) - base_l[1:0];
        wire signed [7:0] lvl = base_l + $signed({6'b0, off});
        // its descriptor word (2 + lvl) sits at lane (2 + lvl + h_off) % WPW
        wire [1:0] lane = 2'(lvl[1:0] + 2'd2 + h_sel);
        wire [MIPW-1:0] fill_wd;
        if (WPW == 4) begin : g_w16
            assign fill_wd = fill_rsp_data[lane][MIPW-1:0];
        end else begin : g_w4
            assign fill_wd = fill_rsp_data[0][MIPW-1:0];
            `UNUSED_VAR (lane)
        end
        wire fill_we = fill_rsp_valid && (32'(off) < WPW) && (lvl >= 0) && (lvl < 8'sd16);
        wire ref_we  = (state == S_REF);
        assign bank_we[b]    = fill_we || ref_we;
        assign bank_waddr[b] = ref_we ? (BANK_AW'(ref_row) * BANK_AW'(NLODS / 4) + BANK_AW'(ref_k_r))
                                      : (BANK_AW'(fill_slot) * BANK_AW'(NLODS / 4) + BANK_AW'(lvl[3:2]));
        assign bank_wdata[b] = ref_we ? ref_mipoff[b] : fill_wd;
    end
    `UNUSED_VAR (fill_rsp_data)
    assign ref_k = ref_k_r;

    // Each lane's four bank indices and its two levels' bank selects are
    // registered at the compare, loaded until the head resolves and then held
    // with it (the banks are written only in a fill or a refresh, never while
    // a head is resolved). The entry cycle reads the banks and picks the two
    // levels.
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
        // the lane's level, as VX_tex_core's select stage forms it, for either
        // value of the hit row's mip-linear bit: both are formed beside the
        // compare, which then only selects one
        wire [TEX_ARG_BITS-1:0] arg = head_arg[i];
        wire gather = arg[`VX_TEX_ARG_GATHER];
        wire [1:0][1:0]      lb_m;
        wire [1:0][1:0]      ub_m;
        wire [1:0][3:0][1:0] idx_m;
        for (genvar m = 0; m < 2; ++m) begin : g_mipl
            // a gather or a compare reads one level
            wire lmipl = (gather || head_cmp) ? 1'b0 : (arg[`VX_TEX_ARG_LANE_FILTER] ? arg[`VX_TEX_ARG_MIP_LINEAR] : 1'(m));
            wire [TEX_LOD_BITS-1:0] l = lmipl ? arg[`VX_TEX_LOD_FRAC_BITS +: TEX_LOD_BITS] : arg[TEX_LOD_BITS-1:0];
            assign lb_m[m] = l[1:0];
            // the upper level's bank: the next one, or the same at the top
            assign ub_m[m] = (l == TEX_LOD_BITS'(`VX_TEX_LOD_MAX)) ? l[1:0] : (l[1:0] + 2'd1);
            for (genvar b = 0; b < 4; ++b) begin : g_idx
                // bank b gives level l or l + 1: index l/4, or l/4 + 1 below l's bank
                assign idx_m[m][b] = l[3:2] + 2'((b < l[1:0]) ? 1 : 0);
            end
        end
        wire hit_mipl = grp_mipl[i / LGRP];
        reg [3:0][1:0] idx_q;
        reg [1:0] lb_q, ub_q;
        always @(posedge clk) begin
            if (~resolved_r) begin
                idx_q <= idx_m[hit_mipl];
                lb_q  <= lb_m[hit_mipl];
                ub_q  <= ub_m[hit_mipl];
            end
        end
        wire [3:0][MIPW-1:0] rd;
        for (genvar b = 0; b < 4; ++b) begin : g_bank
            VX_dp_ram #(
                .DATAW   (MIPW),
                .SIZE    (BANK_SIZE),
                .OUT_REG (0),
                .LUTRAM  (1)
            ) mip_bank (
                .clk   (clk),
                .reset (reset),
                .read  (1'b1),
                .write (bank_we[b]),
                .wren  (1'b1),
                .waddr (bank_waddr[b]),
                .wdata (bank_wdata[b]),
                .raddr (BANK_AW'({grp_idx[i / LGRP], idx_q[b]})),
                .rdata (rd[b])
            );
        end
        assign mip_off[i][0] = rd[lb_q];
        assign mip_off[i][1] = rd[ub_q];
        `UNUSED_VAR (arg)
    end
`endif

    assign resolved = resolved_r;
    assign slot     = slot_r;
    assign fin      = fin_en;

`ifdef SIMULATION
    reg [TEX_HANDLE_BITS:0] res_head;
    wire [TEX_HANDLE_BITS:0] head_key = head_desc ? {1'b1, head_handle} : {1'b0, TEX_HANDLE_BITS'(head_stage)};
    always @(posedge clk) begin
        if (hit_en) begin
            res_head <= head_key;
        end
        if (~reset) begin
            if (resolved_r && (BAD != 3)) begin
                `ASSERT(head_valid && (head_key == res_head),
                    ("%t: *** %s: a resolved head changed or left before it fired", $time, INSTANCE_ID));
            end
            if (flush) begin
                `ASSERT((state == S_IDLE) && ~resolved_r,
                    ("%t: *** %s: tcache flush while the descriptor stage is busy", $time, INSTANCE_ID));
            end
            if (fill_rsp_valid) begin
                `ASSERT(state == S_FILL, ("%t: *** %s: descriptor fill response with no fill", $time, INSTANCE_ID));
            end
        end
    end
`endif

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (dhit_en) begin
            `TRACE(2, ("%t: %s-desc: hit handle=0x%0h slot=%0d\n", $time, INSTANCE_ID, head_handle, hit_idx))
        end
        if (miss_en) begin
            `TRACE(2, ("%t: %s-desc: miss handle=0x%0h victim=%0d\n", $time, INSTANCE_ID, head_handle, victim))
        end
        if (fin_en) begin
            `TRACE(2, ("%t: %s-desc: finalize slot=%0d\n", $time, INSTANCE_ID, fill_slot))
        end
        if (ref_en) begin
            `TRACE(2, ("%t: %s-desc: refresh stage=%0d\n", $time, INSTANCE_ID, head_stage))
        end
    end
`endif

endmodule
