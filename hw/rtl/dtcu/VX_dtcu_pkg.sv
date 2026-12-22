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

`ifndef VX_DTCU_PKG_VH
`define VX_DTCU_PKG_VH

`include "VX_define.vh"

// Disaggregated tensor core (DTCU): shared constants and address maps.
//
// One engine RTL serves both placements. The socket engine keeps B next to the
// PEs and streams A; the cluster engine keeps A next to the PEs and streams B.
// "Stationary" is the operand held in the PE registers for a whole K tile,
// "streaming" is the operand read from the operand SRAM and broadcast to all PEs.
//
// Geometry mirrors sw/common/dtcu_cfg.h and sim/simx/dtcu/dtcu_params.h.

package VX_dtcu_pkg;

    /* verilator lint_off UNUSED */

    import VX_tcu_pkg::*;

    // engine ids (dtcu_cfg.h: DTCU_ENGINE_SOCKET / DTCU_ENGINE_CLUSTER)
    localparam DTCU_ENGINE_SOCKET  = 0;
    localparam DTCU_ENGINE_CLUSTER = 1;

    // K tile: 8 operand words (32-bit) per A row / B column
    localparam DTCU_TILE_K_WORDS = 8;
    localparam DTCU_KW_BITS      = 3;

    // native output tile
    localparam DTCU_SOCKET_TILE_M      = 32;
    localparam DTCU_SOCKET_TILE_N_MAX  = 16;
    localparam DTCU_CLUSTER_TILE_M     = 64;
    localparam DTCU_CLUSTER_TILE_N_MAX = 128;
    localparam DTCU_TILE_N_GRAN        = 16;

    // array width (number of FEDP cells) and accumulator banks
    localparam DTCU_SOCKET_NUM_PE     = 4;
    localparam DTCU_CLUSTER_NUM_PE    = 16;
    localparam DTCU_SOCKET_ACC_BANKS  = 4;
    localparam DTCU_CLUSTER_ACC_BANKS = 16;

    // operand SRAM banks: two, with the bank swizzle
    localparam DTCU_SMEM_BANKS = 2;

    // FEDP width in words and the FEDP chain length per output element
    localparam DTCU_FEDP_K     = TCU_TC_K;
    localparam DTCU_FEDP_CHAIN = DTCU_TILE_K_WORDS / DTCU_FEDP_K;

    // Each PE holds PE_VECS stationary vectors (B columns or A rows) and works
    // on groups of GROUP_STRM streaming vectors: GROUP_ELEMS output elements.
    localparam DTCU_PE_VECS     = 4;
    localparam DTCU_GROUP_STRM  = 2;
    localparam DTCU_GROUP_ELEMS = DTCU_PE_VECS * DTCU_GROUP_STRM;

    // widest coordinates over both engines
    localparam DTCU_M_BITS = 7; // 0..64
    localparam DTCU_N_BITS = 8; // 0..128

    ///////////////////////////////////////////////////////////////////////////
    // Streaming-operand SRAM map (two banks, one word per bank per cycle).
    //
    // SimX bank_of_(): bank = (w ^ (w >> log2(n_stride))) & 1 on the word index
    // w of the unified operand SRAM. The address inside a bank is w >> 1, which
    // keeps the map one-to-one because flipping bit 0 of w flips the bank.
    //   socket,  A row x:    w = x*8 + kw          -> bank = kw[0] ^ x[1]
    //   cluster, B column x: w = kw*N_MAX + x      -> bank = kw[0] ^ x[0]
    // A 4-word FEDP chunk therefore lands two words on each bank: two cycles.

    function automatic logic dtcu_strm_bank (
        input int                     stationary_a, // 1: A stationary (cluster)
        input logic [DTCU_N_BITS-1:0] x,
        input logic [DTCU_KW_BITS-1:0] kw
    );
        return kw[0] ^ ((stationary_a != 0) ? x[0] : x[1]);
    endfunction

    // bank address of streaming word (x, kw); ADDRW differs per engine
    function automatic logic [15:0] dtcu_strm_addr (
        input int                     stationary_a,
        input int                     n_max_log2,
        input logic [DTCU_N_BITS-1:0] x,
        input logic [DTCU_KW_BITS-1:0] kw
    );
        logic [15:0] w;
        if (stationary_a != 0) begin
            w = (16'(kw) << n_max_log2) | 16'(x); // B: kw * N_MAX + n
        end else begin
            w = (16'(x) << DTCU_KW_BITS) | 16'(kw); // A: m * 8 + kw
        end
        return w >> 1;
    endfunction

    ///////////////////////////////////////////////////////////////////////////
    // Accumulator map: element (m, n) -> (bank, address inside the bank).
    //
    // Two requirements meet here. Within a cycle every PE works on a different
    // bank, and one D line (16 consecutive columns of a row) spreads over the
    // banks the way SimX charges it (tile_m*tile_n/banks read cycles).
    //   socket  (4 banks):  bank = n / 4,               addr = m*4 + n%4
    //   cluster (16 banks): bank = (n + m/4) mod 16,    addr = m*8 + n/16

    function automatic logic [3:0] dtcu_acc_bank (
        input int                     stationary_a,
        input logic [DTCU_M_BITS-1:0] m,
        input logic [DTCU_N_BITS-1:0] n
    );
        if (stationary_a != 0) begin
            return 4'(n[3:0] + m[5:2]);
        end else begin
            return 4'(n[3:2]);
        end
    endfunction

    function automatic logic [15:0] dtcu_acc_addr (
        input int                     stationary_a,
        input logic [DTCU_M_BITS-1:0] m,
        input logic [DTCU_N_BITS-1:0] n
    );
        if (stationary_a != 0) begin
            return (16'(m[5:0]) << 3) | 16'(n[6:4]);
        end else begin
            return (16'(m[4:0]) << 2) | 16'(n[1:0]);
        end
    endfunction

    ///////////////////////////////////////////////////////////////////////////
    // Memory interface. Every request and response moves one 64-byte line.
    // Word p of a line is bits [32p+31:32p] (bytes 4p..4p+3, little endian).

    localparam DTCU_ADDR_W     = `VX_CFG_MEM_ADDR_WIDTH;        // byte address
    localparam DTCU_LINE_OFFW  = 6;
    localparam DTCU_LINE_BYTES = 1 << DTCU_LINE_OFFW;
    localparam DTCU_LINE_WORDS = DTCU_LINE_BYTES / 4;
    localparam DTCU_LINE_DATAW = DTCU_LINE_BYTES * 8;
    localparam DTCU_LINE_AW    = DTCU_ADDR_W - DTCU_LINE_OFFW;  // line address

    // Request window: outstanding operand lines (A, B, C), one line buffer each.
    localparam DTCU_WINDOW      = 16;
    localparam DTCU_SLOT_BITS   = 4;
    localparam DTCU_FILL_OP_CAP = 6; // K0: operand lines issued and not yet written

    // Request tag = {kind, slot}. Kinds A, B, C carry a window slot. Kind X has
    // no window entry and its slot field tells the three single users apart.
    localparam DTCU_KIND_BITS  = 2;
    localparam DTCU_TAG_W      = DTCU_KIND_BITS + DTCU_SLOT_BITS;
    localparam DTCU_KIND_A     = 0;
    localparam DTCU_KIND_B     = 1;
    localparam DTCU_KIND_C     = 2;
    localparam DTCU_KIND_X     = 3;
    localparam DTCU_XTAG_DESC  = 0; // descriptor read
    localparam DTCU_XTAG_STORE = 1; // D store, acknowledged by the memory
    localparam DTCU_XTAG_DONE  = 2; // done flag store, acknowledgement not used

    // descriptor queue depth
    localparam DTCU_SOCKET_QUEUE_DEPTH  = 2;
    localparam DTCU_CLUSTER_QUEUE_DEPTH = 8;

    // K tiles of a GEMM: K is 16 bits and a K tile holds 16 fp16 elements
    localparam DTCU_KIDX_BITS = 12;

    ///////////////////////////////////////////////////////////////////////////
    // Descriptor (sw/common/dtcu_cfg.h, dtensor_desc_t): one 64-byte line.

    typedef struct packed {
        logic [31:0] done;         // byte 60, written by the engine
        logic [15:0] shape_policy; // byte 58
        logic [7:0]  shape_n_size; // byte 57
        logic [7:0]  flags;        // byte 56
        logic [7:0]  fmt_d;        // byte 55
        logic [7:0]  fmt_s;        // byte 54
        logic [15:0] K;            // byte 52
        logic [15:0] N;            // byte 50
        logic [15:0] M;            // byte 48
        logic [31:0] ldmD;         // byte 44, leading dimensions in elements
        logic [31:0] ldmC;         // byte 40
        logic [31:0] ldmB;         // byte 36
        logic [31:0] ldmA;         // byte 32
        logic [63:0] ptrD;         // byte 24
        logic [63:0] ptrC;         // byte 16
        logic [63:0] ptrB;         // byte 8
        logic [63:0] ptrA;         // byte 0
    } dtcu_desc_raw_t;

    localparam DTCU_DONE_OFFSET   = 60;
    localparam DTCU_FLAG_ZERO_ACC = 0; // bit numbers in flags
    localparam DTCU_FLAG_NO_TMA   = 1;
    localparam DTCU_FLAG_BITS     = 2;

    // Done flag values: 1 = finished, bit 31 set = rejected with an error code.
    localparam DTCU_ERR_BITS        = 4;
    localparam DTCU_ERR_NONE        = 0;
    localparam DTCU_ERR_DESC_ALIGN  = 1; // descriptor address not 64-byte aligned
    localparam DTCU_ERR_DIM_ZERO    = 2; // M, N or K is zero
    localparam DTCU_ERR_FLAGS       = 3; // unknown flag bit
    localparam DTCU_ERR_SHAPE_N     = 4; // shape_n_size not allowed for this engine
    localparam DTCU_ERR_SHAPE_POL   = 5; // shape_policy is not zero
    localparam DTCU_ERR_FORMAT      = 6; // not fp16 sources with an fp32 destination
    localparam DTCU_ERR_WORD_ALIGN  = 7; // a pointer or a row stride is not a multiple of 4 bytes
    localparam DTCU_ERR_LDM         = 8; // a leading dimension is smaller than the row it holds

    // Decoded descriptor: the fields the engine keeps.
    typedef struct packed {
        logic [DTCU_ADDR_W-1:0]    ptrA;
        logic [DTCU_ADDR_W-1:0]    ptrB;
        logic [DTCU_ADDR_W-1:0]    ptrC;
        logic [DTCU_ADDR_W-1:0]    ptrD;
        logic [31:0]               ldmA;
        logic [31:0]               ldmB;
        logic [31:0]               ldmC;
        logic [31:0]               ldmD;
        logic [15:0]               M;
        logic [15:0]               N;
        logic [15:0]               K;
        logic                      zero_acc;
        logic                      no_tma;
        logic [DTCU_N_BITS-1:0]    tile_n;  // output tile width: 16 * shape_n_size
        logic [DTCU_KIDX_BITS-1:0] k_last;  // index of the last K tile: (K - 1) / 16
        logic [3:0]                kw_last; // K words of the last K tile inside the matrix (1..8)
        logic                      k_odd;   // the last of them holds one element only
    } dtcu_desc_t;

    ///////////////////////////////////////////////////////////////////////////
    // Kicks from the control unit.

    // Load one K tile of an output tile into operand buffer buf_sel; the first
    // K tile also loads C into accumulator half `half` unless zero_acc.
    typedef struct packed {
        logic                      buf_sel;
        logic                      half;
        logic                      first_k;
        logic                      zero_acc;
        logic [DTCU_ADDR_W-1:0]    ptrA;
        logic [DTCU_ADDR_W-1:0]    ptrB;
        logic [DTCU_ADDR_W-1:0]    ptrC;
        logic [31:0]               ldmA;
        logic [31:0]               ldmB;
        logic [31:0]               ldmC;
        logic [15:0]               m0;        // matrix row of the tile's first row
        logic [15:0]               n0;        // matrix column of the tile's first column
        logic [DTCU_KIDX_BITS-1:0] k_idx;     // K tile
        logic [DTCU_M_BITS-1:0]    m_valid;   // tile rows inside the matrix (1..TILE_M)
        logic [DTCU_N_BITS-1:0]    n_valid;   // tile columns inside the matrix (1..tile_n)
        logic [3:0]                k_valid;   // K words inside the matrix (1..8)
        logic                      k_partial; // K word k_valid-1 holds one element only
    } dtcu_ld_kick_t;

    // Store one output tile from accumulator half `half`.
    typedef struct packed {
        logic                   half;
        logic [DTCU_ADDR_W-1:0] ptrD;
        logic [31:0]            ldmD;
        logic [15:0]            m0;
        logic [15:0]            n0;
        logic [DTCU_M_BITS-1:0] m_valid;
        logic [DTCU_N_BITS-1:0] n_valid;
    } dtcu_st_kick_t;

    ///////////////////////////////////////////////////////////////////////////
    // Operand lines.
    //
    // A row of A, a column of B or a row of C contributes a "slice" of
    // consecutive words to one K tile (A, B: the K words; C: the tile columns).
    // The part of a slice that lies in one line is a "segment". A line carries
    // nseg segments of consecutive rows (columns for B): the first one may start
    // in the middle of its slice (idx > 0), the others start at index 0. The
    // slices of two consecutive rows are `gap` words apart (dtcu_fill_ctx_t).

    typedef struct packed {
        logic [DTCU_KIND_BITS-1:0] kind;
        logic [DTCU_N_BITS-1:0]    vec;  // first segment: A row, B column or C row inside the tile
        logic [DTCU_N_BITS-1:0]    idx;  // first segment: first K word (A, B) or first tile column (C)
        logic [3:0]                pos;  // first segment: word position in the line
        logic [4:0]                nseg; // segments in this line (1..16)
    } dtcu_lmeta_t;

    // Constants of the load kick in progress, used to write its lines.
    typedef struct packed {
        logic                   buf_sel;   // operand buffer and stationary set
        logic                   half;      // accumulator half of the C lines
        logic [3:0]             k_valid;   // slice length of an A row / B column (1..8)
        logic                   k_partial; // K word k_valid-1 keeps only bits [15:0]
        logic [DTCU_N_BITS-1:0] n_valid;   // slice length of a C row (1..128)
        logic [3:0]             gap_a;     // saturated at 15
        logic [3:0]             gap_b;
        logic [3:0]             gap_c;
    } dtcu_fill_ctx_t;

    // Length of a segment: the slice has `rem` words left and its next word is
    // at word position `pos` of the line.
    function automatic logic [4:0] dtcu_seg_len (
        input logic [DTCU_N_BITS-1:0] rem,
        input logic [3:0]             pos
    );
        logic [4:0] room;
        room = 5'd16 - 5'(pos);
        return (rem < DTCU_N_BITS'(room)) ? 5'(rem) : room;
    endfunction

    /* verilator lint_on UNUSED */

endpackage

`endif // VX_DTCU_PKG_VH
