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

// DTCU fill: writes arrived operand lines into the engine's buffers.
//
// Two independent writers, each taking one line at a time from the request
// window and reporting the cycle of its last write, which frees the entry.
//   Operand writer: A and B lines, two words per cycle, into the streaming
//     operand SRAM (one word per bank) or the stationary registers of the
//     array. The socket engine streams A and keeps B stationary; the cluster
//     engine streams B and keeps A stationary.
//   Accumulator writer: C lines, one word per accumulator bank per cycle,
//     into the accumulator half the next output tile starts from.
//
// A line carries one or more segments, each a run of consecutive words of one
// A row, B column or C row. The line's metadata describes the first segment;
// a following segment belongs to the next row (column), starts at its first
// word and lies a fixed number of words behind the previous one.
//
// Words outside the matrix are never written: the array masks them when it
// reads. The one exception is the last K word of a GEMM with an odd K, which
// holds one valid 16-bit element: its upper half is cleared here.
//
// Either writer pauses, keeping its position, while its target is in use: the
// operand buffer by a K tile still in the array, the accumulator half by a
// store that still reads it.

module VX_dtcu_fill import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE    = DTCU_ENGINE_SOCKET,

    // derived from ENGINE
    parameter ACC_BANKS = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_ACC_BANKS : DTCU_SOCKET_ACC_BANKS,
    parameter TILE_M    = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M : DTCU_SOCKET_TILE_M,
    parameter TILE_N    = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_N_MAX : DTCU_SOCKET_TILE_N_MAX,
    parameter OPB_ADDRW = `CLOG2(((ENGINE == DTCU_ENGINE_CLUSTER) ? TILE_N : TILE_M) * DTCU_TILE_K_WORDS / DTCU_SMEM_BANKS),
    parameter ACC_ADDRW = `CLOG2(TILE_M * TILE_N / ACC_BANKS)
) (
    input wire clk,
    input wire reset,

    // constants of the load kick the lines belong to
    input dtcu_fill_ctx_t fk,

    // operand line stream (A and B)
    input  wire                       opl_valid,
    input  dtcu_lmeta_t               opl_meta,
    input  wire [DTCU_LINE_DATAW-1:0] opl_data,
    output wire                       opl_done,

    // accumulator line stream (C)
    input  wire                       acl_valid,
    input  dtcu_lmeta_t               acl_meta,
    input  wire [DTCU_LINE_DATAW-1:0] acl_data,
    output wire                       acl_done,

    // no write in a cycle with the block set
    input wire opw_block,
    input wire accw_block,

    // streaming operand buffer, one word per bank
    output wire [1:0]                opb_wr_en,
    output wire                      opb_wr_buf,
    output wire [1:0][OPB_ADDRW-1:0] opb_wr_addr,
    output wire [1:0][31:0]          opb_wr_data,

    // stationary operand registers
    output wire [1:0]                   st_wr_en,
    output wire                         st_wr_set,
    output wire [1:0][DTCU_N_BITS-1:0]  st_wr_vec,
    output wire [1:0][DTCU_KW_BITS-1:0] st_wr_kw,
    output wire [1:0][31:0]             st_wr_data,

    // accumulator line write port
    output wire [ACC_BANKS-1:0]                lwr_en,
    output wire                                lwr_half,
    output wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] lwr_addr,
    output wire [ACC_BANKS-1:0][31:0]          lwr_data
);
    localparam STATIONARY_A = (ENGINE == DTCU_ENGINE_CLUSTER) ? 1 : 0;
    localparam N_MAX_LOG2   = `CLOG2(TILE_N);
    localparam BANK_BITS    = `CLOG2(ACC_BANKS);
    localparam WORDS        = DTCU_LINE_WORDS;

    // Of 16 consecutive columns of a row, AW_STEP fall on each accumulator
    // bank, AW_STEP columns apart: a segment needs up to AW_STEP write cycles.
    localparam AW_STEP = WORDS / ACC_BANKS;
    localparam PHASE_W = `LOG2UP(AW_STEP);

    `STATIC_ASSERT (WORDS == 16, ("the line walk assumes 16 words per line"))
    `STATIC_ASSERT (AW_STEP * ACC_BANKS == WORDS, ("ACC_BANKS must divide the words of a line"))
    `STATIC_ASSERT (DTCU_SMEM_BANKS == 2, ("the operand writer writes one word to each of two banks"))

    ///////////////////////////////////////////////////////////////////////////
    // Operand writer

    // position inside the line; the first write cycle uses the metadata
    reg                   ow_mid;
    reg [DTCU_N_BITS-1:0] ow_vec_r;
    reg [3:0]             ow_idx_r;
    reg [3:0]             ow_pos_r;
    reg [4:0]             ow_seg_r;

    wire [DTCU_N_BITS-1:0] ow_vec = ow_mid ? ow_vec_r : opl_meta.vec;       // A row or B column
    wire [3:0]             ow_idx = ow_mid ? ow_idx_r : opl_meta.idx[3:0];  // K word
    wire [3:0]             ow_pos = ow_mid ? ow_pos_r : opl_meta.pos;       // word of the line
    wire [4:0]             ow_seg = ow_mid ? ow_seg_r : opl_meta.nseg;      // segments left

    wire       ow_is_b = (opl_meta.kind == DTCU_KIND_BITS'(DTCU_KIND_B));
    wire [3:0] ow_gap  = ow_is_b ? fk.gap_b : fk.gap_a;

    // words of the segment from the current position on
    wire [3:0] ow_rem = fk.k_valid - ow_idx;
    wire [4:0] ow_len = dtcu_seg_len(DTCU_N_BITS'(ow_rem), ow_pos);
    wire       ow_two = (ow_len >= 5'd2);
    wire [3:0] ow_num = ow_two ? 4'd2 : 4'd1;

    wire ow_fire      = opl_valid && ~opw_block;
    wire ow_seg_end   = (ow_len <= 5'd2);
    wire ow_slice_end = (ow_idx + ow_num == fk.k_valid);
    wire ow_next_seg  = ow_seg_end && ow_slice_end && (ow_seg != 5'd1);

    assign opl_done = ow_fire && ow_seg_end && ~ow_next_seg;

    always @(posedge clk) begin
        if (reset) begin
            ow_mid <= 0;
        end else if (ow_fire) begin
            ow_mid <= ~opl_done;
        end
        if (ow_fire) begin
            if (ow_next_seg) begin
                ow_vec_r <= ow_vec + DTCU_N_BITS'(1);
                ow_idx_r <= '0;
                ow_pos_r <= ow_pos + ow_num + ow_gap;
                ow_seg_r <= ow_seg - 5'd1;
            end else begin
                ow_vec_r <= ow_vec;
                ow_idx_r <= ow_idx + ow_num;
                ow_pos_r <= ow_pos + ow_num;
                ow_seg_r <= ow_seg;
            end
        end
    end

    `UNUSED_VAR (opl_meta.idx[DTCU_N_BITS-1:4])

    `RUNTIME_ASSERT (~(ow_fire && ow_next_seg) || ({1'b0, ow_pos} + {1'b0, ow_num} + {1'b0, ow_gap} <= 5'd15),
        ("%t: operand writer: next segment starts beyond the line", $time))
    `RUNTIME_ASSERT (~opl_valid || (opl_meta.kind == DTCU_KIND_BITS'(DTCU_KIND_A)) || ow_is_b,
        ("%t: operand writer: line of kind %0d", $time, opl_meta.kind))

    // the two words of this cycle; the second one exists only with ow_two
    wire [WORDS-1:0][31:0] ow_words = opl_data;

    wire [1:0][DTCU_KW_BITS-1:0] ow_kw;
    wire [1:0][31:0]             ow_word;

    for (genvar w = 0; w < 2; ++w) begin : g_ow_word
        wire [3:0]  kw   = ow_idx + 4'(w);
        wire [3:0]  pos  = ow_pos + 4'(w);
        wire [31:0] data = ow_words[pos];
        // the last K word of an odd K keeps only its lower element
        wire half_only = fk.k_partial && (kw + 4'd1 == fk.k_valid);
        assign ow_kw[w]   = kw[DTCU_KW_BITS-1:0];
        assign ow_word[w] = half_only ? {16'd0, data[15:0]} : data;
    end

    // streaming operand: the two K words of a cycle sit on different banks
    wire ow_strm = (STATIONARY_A != 0) ? ow_is_b : ~ow_is_b;

    wire                      ow_bank0 = dtcu_strm_bank(STATIONARY_A, ow_vec, ow_kw[0]);
    wire [1:0][OPB_ADDRW-1:0] ow_addr;

    for (genvar w = 0; w < 2; ++w) begin : g_ow_strm
        assign ow_addr[w] = OPB_ADDRW'(dtcu_strm_addr(STATIONARY_A, N_MAX_LOG2, ow_vec, ow_kw[w]));
    end

`ifdef SIMULATION
    wire ow_bank1 = dtcu_strm_bank(STATIONARY_A, ow_vec, ow_kw[1]);
    `RUNTIME_ASSERT (~(ow_fire && ow_strm && ow_two) || (ow_bank0 != ow_bank1),
        ("%t: operand writer: two words on one bank", $time))
`endif

    for (genvar b = 0; b < 2; ++b) begin : g_opb_wr
        wire first = (ow_bank0 == 1'(b)); // this bank takes the first word of the pair
        assign opb_wr_en[b]   = ow_fire && ow_strm && (first || ow_two);
        assign opb_wr_addr[b] = first ? ow_addr[0] : ow_addr[1];
        assign opb_wr_data[b] = first ? ow_word[0] : ow_word[1];
    end

    assign opb_wr_buf = fk.buf_sel;

    // stationary operand
    assign st_wr_en   = {ow_two, 1'b1} & {2{ow_fire && ~ow_strm}};
    assign st_wr_set  = fk.buf_sel;
    assign st_wr_vec  = {2{ow_vec}};
    assign st_wr_kw   = ow_kw;
    assign st_wr_data = ow_word;

    ///////////////////////////////////////////////////////////////////////////
    // Accumulator writer

    reg                   aw_mid;
    reg [DTCU_N_BITS-1:0] aw_vec_r;
    reg [DTCU_N_BITS-1:0] aw_idx_r;
    reg [3:0]             aw_pos_r;
    reg [4:0]             aw_seg_r;
    reg [PHASE_W-1:0]     aw_phase_r;

    wire [DTCU_N_BITS-1:0] aw_vec   = aw_mid ? aw_vec_r   : acl_meta.vec;  // C row
    wire [DTCU_N_BITS-1:0] aw_idx   = aw_mid ? aw_idx_r   : acl_meta.idx;  // first column of the segment
    wire [3:0]             aw_pos   = aw_mid ? aw_pos_r   : acl_meta.pos;  // its word of the line
    wire [4:0]             aw_seg   = aw_mid ? aw_seg_r   : acl_meta.nseg; // segments left
    wire [PHASE_W-1:0]     aw_phase = aw_mid ? aw_phase_r : '0;            // write cycle of the segment

    wire [4:0] aw_len = dtcu_seg_len(fk.n_valid - aw_idx, aw_pos);

    wire aw_fire      = acl_valid && ~accw_block;
    wire aw_seg_end   = (5'(aw_phase) + 5'd1 == aw_len) || (aw_phase == PHASE_W'(AW_STEP - 1));
    wire aw_slice_end = (aw_idx + DTCU_N_BITS'(aw_len) == fk.n_valid);
    wire aw_next_seg  = aw_seg_end && aw_slice_end && (aw_seg != 5'd1);

    assign acl_done = aw_fire && aw_seg_end && ~aw_next_seg;

    always @(posedge clk) begin
        if (reset) begin
            aw_mid <= 0;
        end else if (aw_fire) begin
            aw_mid <= ~acl_done;
        end
        if (aw_fire) begin
            if (aw_next_seg) begin
                aw_vec_r <= aw_vec + DTCU_N_BITS'(1);
                aw_idx_r <= '0;
                aw_pos_r <= aw_pos + aw_len[3:0] + fk.gap_c;
                aw_seg_r <= aw_seg - 5'd1;
            end else begin
                aw_vec_r <= aw_vec;
                aw_idx_r <= aw_idx;
                aw_pos_r <= aw_pos;
                aw_seg_r <= aw_seg;
            end
            aw_phase_r <= aw_seg_end ? '0 : (aw_phase + PHASE_W'(1));
        end
    end

    `UNUSED_VAR (acl_meta.kind)

    `RUNTIME_ASSERT (~(aw_fire && aw_next_seg) || ({1'b0, aw_pos} + aw_len + {1'b0, fk.gap_c} <= 5'd15),
        ("%t: accumulator writer: next segment starts beyond the line", $time))

    // In write cycle p of a segment, slot k carries the segment's word number
    // p + k * AW_STEP: these columns sit on different banks.
    wire [WORDS-1:0][31:0] aw_words = acl_data;

    wire [DTCU_M_BITS-1:0] aw_m = aw_vec[DTCU_M_BITS-1:0];
    `UNUSED_VAR (aw_vec[DTCU_N_BITS-1:DTCU_M_BITS])

    wire [ACC_BANKS-1:0]                aw_slot_en;
    wire [ACC_BANKS-1:0][BANK_BITS-1:0] aw_slot_bank;
    wire [ACC_BANKS-1:0][ACC_ADDRW-1:0] aw_slot_addr;
    wire [ACC_BANKS-1:0][31:0]          aw_slot_data;

    for (genvar k = 0; k < ACC_BANKS; ++k) begin : g_aw_slot
        wire [4:0]             off = 5'(aw_phase) + 5'(k * AW_STEP);
        wire [DTCU_N_BITS-1:0] n   = aw_idx + DTCU_N_BITS'(off);
        wire [3:0]             pos = aw_pos + off[3:0];
        assign aw_slot_en[k]   = aw_fire && (off < aw_len);
        assign aw_slot_bank[k] = BANK_BITS'(dtcu_acc_bank(STATIONARY_A, aw_m, n));
        assign aw_slot_addr[k] = ACC_ADDRW'(dtcu_acc_addr(STATIONARY_A, aw_m, n));
        assign aw_slot_data[k] = aw_words[pos];
    end

    reg [ACC_BANKS-1:0]                lwr_en_w;
    reg [ACC_BANKS-1:0][ACC_ADDRW-1:0] lwr_addr_w;
    reg [ACC_BANKS-1:0][31:0]          lwr_data_w;

    always @(*) begin
        lwr_en_w   = '0;
        lwr_addr_w = 'x;
        lwr_data_w = 'x;
        for (integer k = 0; k < ACC_BANKS; ++k) begin
            if (aw_slot_en[k]) begin
                lwr_en_w[aw_slot_bank[k]]   = 1;
                lwr_addr_w[aw_slot_bank[k]] = aw_slot_addr[k];
                lwr_data_w[aw_slot_bank[k]] = aw_slot_data[k];
            end
        end
    end

`ifdef SIMULATION
    reg aw_clash;
    always @(*) begin
        aw_clash = 0;
        for (integer i = 0; i < ACC_BANKS; ++i) begin
            for (integer j = i + 1; j < ACC_BANKS; ++j) begin
                if (aw_slot_en[i] && aw_slot_en[j] && (aw_slot_bank[i] == aw_slot_bank[j])) begin
                    aw_clash = 1;
                end
            end
        end
    end
    `RUNTIME_ASSERT (~aw_clash, ("%t: accumulator writer: two words on one bank", $time))
`endif

    assign lwr_en   = lwr_en_w;
    assign lwr_half = fk.half;
    assign lwr_addr = lwr_addr_w;
    assign lwr_data = lwr_data_w;

endmodule
