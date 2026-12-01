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

// Descriptor-mode TEX: the D stage at the head of VX_tex_core's input. A head
// that names a descriptor (its address in `head_handle`) takes one cycle of tag
// compare against SLOTS fully associative tags (handle[31:3]):
//   hit:  `resolved` and `slot` are registered with the slot's state (the slot
//         RAM's registered read); the head enters the core from the next cycle.
//   miss: the head waits while the victim is filled: 7 word reads of 16 bytes
//         (bytes [0,100) of the texstate, the LAYOUT form) from the cycle after
//         the compare, one a cycle; responses in any order write the staging
//         register; the cycle after the last one, finalize decodes it into the
//         slot; the head then compares again.
// Only the head resolves and never during a fill, so no slot is held while a
// victim is chosen. The slots are emptied by reset and by the tcache flush only.
// On FPGA the slots' mip offsets live in per-lane LUTRAM banks (bank b holds the
// levels l with l mod 4 == b), written straight from the fill responses and read
// in the compare cycle at the head's levels, so the core never multiplexes a
// slot's 16 offsets per lane; on ASIC they ride in the slot row.
module VX_tex_desc import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 1,
    parameter SLOTS     = `TEX_DESC_SLOTS
) (
    input wire clk,
    input wire reset,

    // the tcache flush (level-held): empties the slots
    input wire                              flush,

    // the head of the TEX input, when it names a descriptor
    input wire                              head_valid,
    input wire [31:0]                       head_handle,
    input wire [NUM_LANES-1:0][TEX_ARG_BITS-1:0] head_lod,
    input wire                              head_fire,

    output wire                             resolved,
    output wire [`LOG2UP(SLOTS)-1:0]        slot,
    output tex_desc_slot_t                  slot_state,
    output wire [NUM_LANES-1:0][1:0][`TEX_MIPOFF_BITS-1:0] mip_off,
    // a slot was (re)written this cycle
    output wire                             fin,

    // fill word reads (tcache words), and their responses
    output wire                             fill_req_valid,
    output wire [TCACHE_ADDR_WIDTH-1:0]     fill_req_addr,
    output wire [2:0]                       fill_req_k,
    input wire                              fill_req_ready,
    input wire                              fill_rsp_valid,
    input wire [2:0]                        fill_rsp_k,
    input wire [3:0][31:0]                  fill_rsp_data
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `STATIC_ASSERT (TCACHE_WORD_SIZE == 16, ("descriptor fills read 16-byte tcache words"))
    `STATIC_ASSERT (SLOTS >= 1, ("invalid parameter"))

    localparam SLOT_W  = `LOG2UP(SLOTS);
    localparam AGE_W   = `LOG2UP(SLOTS);
    localparam WORDS   = 7;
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

    localparam S_IDLE = 2'd0, S_FILL = 2'd1, S_FIN = 2'd2;

    reg [1:0]             state;
    reg                   resolved_r;
    reg [SLOT_W-1:0]      slot_r;
    reg [SLOTS-1:0]       valid;
    reg [SLOTS-1:0][28:0] tags;
    reg [SLOTS-1:0][AGE_W-1:0] ages;
    reg [SLOT_W-1:0]      fill_slot;
    reg [31:3]            fill_handle;
    reg [TCACHE_ADDR_WIDTH-1:0] fill_addr;
    reg [2:0]             issued, arrived;

    // ---- compare ------------------------------------------------------------

    wire [28:0] head_tag = head_handle[31:3];
    `UNUSED_VAR (head_handle[2:0])
    wire [SLOTS-1:0] hit_oh;
    for (genvar i = 0; i < SLOTS; ++i) begin : g_cmp
        if (BAD == 1) begin : g_bad
            // known-bad control 1: a 4-bit tag (bits [6:3]): descriptors 16
            // table entries apart alias
            assign hit_oh[i] = valid[i] && (tags[i][3:0] == head_tag[3:0]);
            `UNUSED_VAR ({tags[i][28:4], head_tag[28:4]})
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

    wire cmp_en  = (state == S_IDLE) && ~resolved_r && head_valid;
    wire hit_en  = cmp_en && any_hit;
    wire miss_en = cmp_en && ~any_hit;
    wire fin_en  = (state == S_FIN);

    // ---- victim: the lowest invalid slot, else the least recently used ------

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

    // ---- LRU ages: a permutation; a touched slot becomes the youngest -------

    wire touch_en = hit_en || fin_en;
    wire [SLOT_W-1:0] touch_idx = fin_en ? fill_slot : hit_idx;
    wire [AGE_W-1:0] touch_age = ages[touch_idx];

    // ---- staging register and fill FSM -------------------------------------

    wire h3 = fill_handle[3];
    // known-bad control 4: the aligner's lane select ignores handle[3]
    wire h3_sel = (BAD == 4) ? 1'b0 : h3;
    wire rsp_last = fill_rsp_valid && (arrived == 3'(WORDS - 1));

    wire [NWORDS-1:0][31:0] stage_w;
    for (genvar j = 0; j < NWORDS; ++j) begin : g_stage
        localparam KEEP = (j == 0) || (j >= W_LOGD) || (MIP_IN_ROW && j >= W_MIP);
        if (KEEP) begin : g_keep
            // descriptor word j sits in fill word (j + 2*handle[3]) / 4, lane
            // (j + 2*handle[3]) % 4
            wire [4:0] pos  = 5'(j) + {3'b0, h3, 1'b0};
            wire [4:0] lpos = 5'(j) + {3'b0, h3_sel, 1'b0};
            reg [31:0] word_r;
            always @(posedge clk) begin
                if (fill_rsp_valid && (fill_rsp_k == pos[4:2])) begin
                    word_r <= fill_rsp_data[lpos[1:0]];
                end
            end
            assign stage_w[j] = word_r;
            `UNUSED_VAR ({pos[1:0], lpos[4:2]})
        end else begin : g_skip
            assign stage_w[j] = '0;
        end
    end

    // ---- finalize decode: the values a DCR write of the same texstate stores

    tex_desc_slot_t fin_slot;
    wire [31:0] fin_w = (stage_w[W_WIDTH] != 0) ? stage_w[W_WIDTH] : (32'd1 << stage_w[W_LOGD][15:0]);
    wire [31:0] fin_h = (stage_w[W_HEIGHT] != 0) ? stage_w[W_HEIGHT] : (32'd1 << stage_w[W_LOGD][31:16]);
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
    always @(*) begin
        fin_slot = '0;
        fin_slot.dims[0]   = fin_w[TEX_DIM_W-1:0];
        fin_slot.dims[1]   = fin_h[TEX_DIM_W-1:0];
        fin_slot.wraps[0]  = stage_w[W_WRAP][0  +: TEX_WRAP_BITS];
        fin_slot.wraps[1]  = stage_w[W_WRAP][16 +: TEX_WRAP_BITS];
        fin_slot.baseaddr  = stage_w[0][6 +: `TEX_ADDR_BITS];
        fin_slot.base_lo   = stage_w[0][5:0];
        fin_slot.format    = tex_format_clamp(32'(stage_w[W_FMT][6:0]));
        fin_slot.filter    = stage_w[W_FILT][TEX_FILTER_BITS-1:0];
        fin_slot.reduction = stage_w[W_FILT][`VX_TEX_FILTER_REDUCTION_SHIFT +: 2];
        fin_slot.border    = stage_w[W_BORDER];
        // the HW_LAYOUT index names a canonical layout (gfx_tex_desc_layout);
        // index 0 loads LAYOUT 0
        fin_slot.layout.row_align = li_layout[0 +: `VX_TEX_LAYOUT_ROW_ALIGN_BITS];
        fin_slot.layout.align_x   = (li_layout & `VX_TEX_LAYOUT_ALIGN_X) != 0;
        fin_slot.layout.align_y   = (li_layout & `VX_TEX_LAYOUT_ALIGN_Y) != 0;
        fin_slot.layout.canonical = (li_layout & `VX_TEX_LAYOUT_CANONICAL) != 0;
    `ifdef ASIC
        for (integer l = 0; l < NLODS; ++l) begin
            fin_slot.mipoff[l] = stage_w[W_MIP + l][MIPW-1:0];
        end
    `endif
    end
    `UNUSED_VAR ({stage_w, fin_w, fin_h, li_layout})

    // ---- state ---------------------------------------------------------------

    always @(posedge clk) begin
        if (reset) begin
            state      <= S_IDLE;
            resolved_r <= 1'b0;
            valid      <= '0;
            issued     <= '0;
            arrived    <= '0;
            for (integer i = 0; i < SLOTS; ++i) begin
                ages[i] <= AGE_W'(i);
            end
        end else begin
            if (hit_en) begin
                resolved_r <= 1'b1;
            end else if (head_fire && (BAD != 3)) begin
                // (known-bad control 3: the resolve outlives its head, so the
                // next descriptor head samples this slot with no compare)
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
                if (miss_en) begin
                    state   <= S_FILL;
                    issued  <= '0;
                    arrived <= '0;
                    valid[victim] <= 1'b0;
                end
            end
            S_FILL: begin
                if (fill_req_valid && fill_req_ready) begin
                    issued <= issued + 3'd1;
                end
                if (fill_rsp_valid) begin
                    arrived <= arrived + 3'd1;
                end
                if (rsp_last) begin
                    state <= S_FIN;
                end
            end
            default: begin // S_FIN
                valid[fill_slot] <= 1'b1;
                state <= S_IDLE;
            end
            endcase
            if (flush && (BAD != 2)) begin
                // (known-bad control 2: no invalidation)
                valid      <= '0;
                resolved_r <= 1'b0;
            end
        end
        if (hit_en) begin
            slot_r <= hit_idx;
        end
        if (miss_en) begin
            fill_slot   <= victim;
            fill_handle <= head_handle[31:3];
            fill_addr   <= TCACHE_ADDR_WIDTH'(head_handle[31:4]);
        end else if (fill_req_valid && fill_req_ready) begin
            fill_addr   <= fill_addr + TCACHE_ADDR_WIDTH'(1);
        end
        if (fin_en) begin
            tags[fill_slot] <= fill_handle;
        end
    end

    // a registered output: the first word goes the cycle after the miss
    assign fill_req_valid = (state == S_FILL) && (issued != 3'(WORDS));
    assign fill_req_addr  = fill_addr;
    assign fill_req_k     = issued;

    // ---- slot RAM: written at finalize, read (registered) at the compare -----

    VX_dp_ram #(
        .DATAW    ($bits(tex_desc_slot_t)),
        .SIZE     (SLOTS),
        .OUT_REG  (1),
        .RDW_MODE ("R"),
        .LUTRAM   (1)
    ) slot_ram (
        .clk   (clk),
        .reset (reset),
        .read  (hit_en),
        .write (fin_en),
        .wren  (1'b1),
        .waddr (fill_slot),
        .wdata (fin_slot),
        .raddr (hit_idx),
        .rdata (slot_state)
    );

`ifdef ASIC
    assign mip_off = '0;
    `UNUSED_VAR (head_lod)
`else
    // ---- FPGA: the slots' mip offsets in per-lane banks ---------------------
    // Each slot's FILTER mip-linear bit, beside its tag, gives the head's levels
    // in the compare cycle (the core recomputes the same levels at entry from
    // the slot row's FILTER).
    reg [SLOTS-1:0] mipl;
    always @(posedge clk) begin
        if (fin_en) begin
            mipl[fill_slot] <= fin_slot.filter[TEX_FILTER_BITS-1];
        end
    end

    // The hit slot's mip-linear bit and index drive every bank's read address
    // (64 LUTRAM address ports per bit): one kept copy per group of LGRP lanes,
    // so each copy's net stays local to its lanes (U55C: a 4-lane copy's
    // mip-linear net, fo 176, took 0.96 ns of the compare-to-bank path).
    localparam LGRP  = 2;
    localparam NGRPS = `CDIV(NUM_LANES, LGRP);
    wire [NGRPS-1:0]             grp_mipl;
    wire [NGRPS-1:0][SLOT_W-1:0] grp_idx;
    for (genvar g = 0; g < NGRPS; ++g) begin : g_grp
        `PRESERVE_NET wire mipl_w = (| (hit_oh & mipl));
        `PRESERVE_NET wire [SLOT_W-1:0] idx_w;
        VX_onehot_encoder #(
            .N (SLOTS)
        ) grp_enc (
            .data_in  (hit_oh),
            .data_out (idx_w),
            `UNUSED_PIN (valid_out)
        );
        assign grp_mipl[g] = mipl_w;
        assign grp_idx[g]  = idx_w;
    end

    localparam BANK_SIZE = SLOTS * (NLODS / 4);
    localparam BANK_AW   = `LOG2UP(BANK_SIZE);
    `STATIC_ASSERT (NLODS == 16, ("invalid parameter"))

    // a response's mip-offset words: consecutive levels, one per bank
    wire [3:0]               bank_we;
    wire [3:0][BANK_AW-1:0]  bank_waddr;
    wire [3:0][MIPW-1:0]     bank_wdata;
    for (genvar b = 0; b < 4; ++b) begin : g_bank_w
        // the response's first level slot: 4k - 2 - 2*handle[3] (W_MIP = 2)
        wire signed [6:0] base_l = $signed({2'b0, fill_rsp_k, 2'b00}) - 7'sd2 - $signed({5'b0, h3, 1'b0});
        wire [1:0] off = 2'(b) - base_l[1:0];
        wire signed [6:0] lvl = base_l + $signed({5'b0, off});
        // its descriptor word (2 + lvl) sits at lane (2 + lvl + 2*handle[3]) % 4
        wire [1:0] lane = 2'(lvl[1:0] + 2'd2 + {h3_sel, 1'b0});
        assign bank_we[b]    = fill_rsp_valid && (lvl >= 0) && (lvl < 7'sd16);
        assign bank_waddr[b] = BANK_AW'(fill_slot) * BANK_AW'(NLODS / 4) + BANK_AW'(lvl[3:2]);
        assign bank_wdata[b] = fill_rsp_data[lane][MIPW-1:0];
    end
    `UNUSED_VAR (fill_rsp_data)

    // the four banks' words are registered at the compare and the lane's two
    // levels picked from them at entry: the 4:1 stays off the compare path
    reg [NUM_LANES-1:0][3:0][MIPW-1:0] dbank_q;
    reg [NUM_LANES-1:0][1:0] dlb_q;
    reg [NUM_LANES-1:0] dtop_q;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
        // the lane's level, as VX_tex_core's select stage forms it (descriptor
        // mode takes no compare), for either value of the hit slot's
        // mip-linear bit: both are formed beside the compare, which then only
        // selects one
        wire [TEX_ARG_BITS-1:0] arg = head_lod[i];
        wire gather = arg[`VX_TEX_ARG_GATHER];
        wire [1:0]           top_m;
        wire [1:0][1:0]      lb_m;
        wire [1:0][3:0][1:0] idx_m;
        for (genvar m = 0; m < 2; ++m) begin : g_mipl
            wire lmipl = gather ? 1'b0 : (arg[`VX_TEX_ARG_LANE_FILTER] ? arg[`VX_TEX_ARG_MIP_LINEAR] : 1'(m));
            wire [TEX_LOD_BITS-1:0] l = lmipl ? arg[`VX_TEX_LOD_FRAC_BITS +: TEX_LOD_BITS] : arg[TEX_LOD_BITS-1:0];
            assign top_m[m] = (l == TEX_LOD_BITS'(`VX_TEX_LOD_MAX));
            assign lb_m[m]  = l[1:0];
            for (genvar b = 0; b < 4; ++b) begin : g_idx
                // bank b gives level l or l + 1: index l/4, or l/4 + 1 below l's bank
                assign idx_m[m][b] = l[3:2] + 2'((b < l[1:0]) ? 1 : 0);
            end
        end
        wire hit_mipl = grp_mipl[i / LGRP];
        wire at_top   = top_m[hit_mipl];
        wire [1:0] lb = lb_m[hit_mipl];
        wire [3:0][MIPW-1:0] rd;
        for (genvar b = 0; b < 4; ++b) begin : g_bank
            wire [1:0] idx = idx_m[hit_mipl][b];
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
                .raddr (BANK_AW'({grp_idx[i / LGRP], idx})),
                .rdata (rd[b])
            );
        end
        always @(posedge clk) begin
            if (hit_en) begin
                dbank_q[i] <= rd;
                dlb_q[i]   <= lb;
                dtop_q[i]  <= at_top;
            end
        end
        wire [1:0] lb_n = dlb_q[i] + 2'd1;
        assign mip_off[i][0] = dbank_q[i][dlb_q[i]];
        assign mip_off[i][1] = dtop_q[i] ? dbank_q[i][dlb_q[i]] : dbank_q[i][lb_n];
        `UNUSED_VAR (arg)
    end
`endif

    assign resolved = resolved_r;
    assign slot     = slot_r;
    assign fin      = fin_en;

`ifdef SIMULATION
    reg [31:0] res_handle;
    always @(posedge clk) begin
        if (hit_en) begin
            res_handle <= head_handle;
        end
        if (~reset) begin
            if (resolved_r && (BAD != 3)) begin
                `ASSERT(head_valid && (head_handle == res_handle),
                    ("%t: *** %s: a resolved descriptor head changed or left before it fired", $time, INSTANCE_ID));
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
        if (hit_en) begin
            `TRACE(2, ("%t: %s-desc: hit handle=0x%0h slot=%0d\n", $time, INSTANCE_ID, head_handle, hit_idx))
        end
        if (miss_en) begin
            `TRACE(2, ("%t: %s-desc: miss handle=0x%0h victim=%0d\n", $time, INSTANCE_ID, head_handle, victim))
        end
        if (fin_en) begin
            `TRACE(2, ("%t: %s-desc: finalize slot=%0d\n", $time, INSTANCE_ID, fill_slot))
        end
    end
`endif

endmodule
