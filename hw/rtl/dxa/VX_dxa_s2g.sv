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

// DXA tensor store (shared -> global), the worker's datapath for a store.
//
// The address generator walks the source tile row-major, one global cache
// line per beat. The source and destination agree modulo the line, so a
// line's source bytes are one aligned line-sized part of an LMEM row.
//
//   accept : a line enters the line queue (LINES deep). A row's last line
//            sends the row's read on the worker's LMEM port, if a row buffer
//            is free (ROWS rows read or held); the transfer's last row read
//            carries the completion, released as the banks serve it.
//   rows   : the read rows, in order (ROWS deep).
//   write  : the oldest line takes its chunks from the head row, through the
//            descriptor's swizzle, and leaves as one masked line write on the
//            worker's GMEM port; its row is dropped after the row's last line.
//            A line outside the tensor writes nothing.
//
// Columns past the tensor's dim 0 are clipped: room_r counts the tile row's
// bytes still inside the tensor (col_limit at the row's start), so a line
// keeps at most room_r bytes; it goes negative after the line that reaches
// the tensor's edge, and the row's later lines keep none.

`include "VX_define.vh"

module VX_dxa_s2g import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter GMEM_BYTES      = `VX_CFG_L1_LINE_SIZE,
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(GMEM_BYTES),
    parameter ROW_BYTES       = DXA_LMEM_WORD_SIZE,
    parameter LINES           = 4,
    parameter ROWS            = 2,
    localparam OFF_BITS       = `CLOG2(GMEM_BYTES)
) (
    input  wire                         clk,
    input  wire                         reset,

    // a store starts, with its constants
    input  wire                         start,
    input  wire [31:0]                  row_len_bytes,
    input  wire [31:0]                  col_limit_bytes,
    input  wire [1:0]                   swizzle,
    input  wire [BAR_ADDR_W-1:0]        bar_addr,
    input  wire                         notify,

    // the address generator's lines
    input  wire                         ag_valid,
    output wire                         ag_ready,
    input  wire [GMEM_ADDR_WIDTH-1:0]   ag_cl_addr,
    input  wire [DXA_SMEM_ADDR_W-1:0]   ag_smem_byte_addr,
    input  wire [OFF_BITS-1:0]          ag_byte_offset,
    input  wire [OFF_BITS:0]            ag_valid_length,
    input  wire                         ag_oob,
    input  wire                         ag_last,
    input  wire                         ag_line_end,
    input  wire                         ag_row_cl_last,

    // LMEM row reads
    output wire                         lmem_req_valid,
    input  wire                         lmem_req_ready,
    output wire [DXA_LMEM_ADDR_W-1:0]   lmem_req_addr,
    output wire [DXA_LMEM_ATTR_W-1:0]   lmem_req_attr,
    input  wire                         lmem_rsp_valid,
    input  wire [ROW_BYTES*8-1:0]       lmem_rsp_data,

    // GMEM line writes
    output wire                         gmem_req_valid,
    input  wire                         gmem_req_ready,
    output wire [GMEM_ADDR_WIDTH-1:0]   gmem_req_addr,
    output wire [GMEM_BYTES*8-1:0]      gmem_req_data,
    output wire [GMEM_BYTES-1:0]        gmem_req_byteen,

    // the store's last line has left
    output wire                         done
);
    localparam CHUNK      = 16;
    localparam ROW_CHUNKS = ROW_BYTES / CHUNK;
    localparam LN_CHUNKS  = GMEM_BYTES / CHUNK;
    localparam CHUNK_BITS = `CLOG2(ROW_CHUNKS);
    localparam LN_BITS    = `CLOG2(LN_CHUNKS);
    localparam PART_BITS  = CHUNK_BITS - LN_BITS;  // the line's part of the row
    localparam ROW_OFF    = `CLOG2(ROW_BYTES);
    localparam KEY_BITS   = 3;                     // the 128-byte swizzle's row key

    `STATIC_ASSERT(ROW_BYTES >= GMEM_BYTES && `IS_POW2(ROW_BYTES) && `IS_POW2(GMEM_BYTES),
                   ("a tensor store reads LMEM rows of at least one cache line"))
    `STATIC_ASSERT(GMEM_BYTES >= CHUNK, ("invalid parameter"))
`ifdef VX_CFG_TCU_SWIZZLE_ENABLE
    `STATIC_ASSERT(LMEM_SWZ_SEG_BYTES == CHUNK && LMEM_SWZ_ROWS == 8,
                   ("a swizzled tensor store needs the 128-byte LMEM row's 16-byte chunks"))
`endif

    // line queue entry
    typedef struct packed {
        logic [GMEM_ADDR_WIDTH-1:0] cl_addr;
        logic [`UP(PART_BITS)-1:0]  part;
        logic [KEY_BITS-1:0]        key;
        logic [OFF_BITS-1:0]        offset;
        logic [OFF_BITS:0]          len;      // bytes written (0: none)
        logic                       row_last;
        logic                       last;
    } s2g_line_t;

    // ── accept ──────────────────────────────────────────────────────────
    // the tile row's bytes left inside the tensor; negative (the top bit) past
    // its edge: a row spans less than 2^32 bytes, so 33 bits do not wrap
    reg  [32:0] room_r;
    reg  [`CLOG2(ROWS+1)-1:0] rows_r;   // rows read or held

    // A row's last line ends at the row's end: the line reaches its own end
    // and is the row's last line slot. The source agrees with the destination
    // modulo the line, so this is (smem_byte_addr + valid_length) % ROW_BYTES
    // == 0 without the add on the LMEM read request.
    wire ag_row_end;
    if (PART_BITS != 0) begin : g_row_end
        assign ag_row_end = ag_line_end && (&ag_smem_byte_addr[OFF_BITS +: PART_BITS]);
    end else begin : g_row_end_line
        assign ag_row_end = ag_line_end;
    end
    wire ag_row_last = ag_row_end || ag_last;

    // room_r - valid_length, valid_length at most one line: the low part
    // subtracts, the high part only takes the borrow (its decrement starts
    // at the register); room_r < valid_length when the high part is zero
    // and the low part borrows
    localparam LO_BITS = OFF_BITS + 1;
    wire                room_out     = room_r[32];
    wire [LO_BITS:0]    room_lo_diff = {1'b0, room_r[LO_BITS-1:0]} - {1'b0, ag_valid_length};
    wire                room_borrow  = room_lo_diff[LO_BITS];
    wire [32-LO_BITS:0] room_hi      = room_r[32:LO_BITS];
    wire [32-LO_BITS:0] room_hi_dec  = room_hi - (33-LO_BITS)'(1);
    wire room_short = ~(|room_hi) && room_borrow;
    wire [32:0] room_less = {(room_borrow ? room_hi_dec : room_hi), room_lo_diff[LO_BITS-1:0]};
    wire [OFF_BITS:0] ag_len = (ag_oob || room_out) ? '0
                             : (room_short ? room_r[OFF_BITS:0] : ag_valid_length);

    wire lq_full, lq_empty;
    wire rd_credit = (rows_r != ROWS);
    assign lmem_req_valid = ag_valid && ag_row_last && ~lq_full && rd_credit;
    assign ag_ready = ~lq_full && (~ag_row_last || (rd_credit && lmem_req_ready));
    wire ag_fire = ag_valid && ag_ready;
    wire rd_fire = lmem_req_valid && lmem_req_ready;

    assign lmem_req_addr = DXA_LMEM_ADDR_W'(ag_smem_byte_addr >> ROW_OFF);
    assign lmem_req_attr = {notify && ag_last, bar_addr};

    s2g_line_t lq_in, lq_out;
    assign lq_in.cl_addr  = ag_cl_addr;
    if (PART_BITS != 0) begin : g_part
        assign lq_in.part = ag_smem_byte_addr[OFF_BITS +: `UP(PART_BITS)];
    end else begin : g_no_part
        assign lq_in.part = '0;
    end
    // the 128-byte swizzle XORs a row's chunk index with the row's address bits
    wire [KEY_BITS-1:0] key_mask = KEY_BITS'((1 << swizzle) - 1);
    assign lq_in.key      = KEY_BITS'(ag_smem_byte_addr >> 7) & key_mask;
    assign lq_in.offset   = ag_byte_offset;
    assign lq_in.len      = ag_len;
    assign lq_in.row_last = ag_row_last;
    assign lq_in.last     = ag_last;

    // ── write ───────────────────────────────────────────────────────────
    wire rq_empty;
    wire [ROW_BYTES*8-1:0] row_data;
    wire line_ready = ~lq_empty && ~rq_empty;
    wire line_skip  = (lq_out.len == '0);
    assign gmem_req_valid = line_ready && ~line_skip;
    wire line_take = line_ready && (line_skip || gmem_req_ready);
    wire row_pop   = line_take && lq_out.row_last;

    VX_fifo_queue #(
        .DATAW   ($bits(s2g_line_t)),
        .DEPTH   (LINES),
        .OUT_REG (1)
    ) line_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (ag_fire),
        .pop      (line_take),
        .data_in  (lq_in),
        .data_out (lq_out),
        .empty    (lq_empty),
        .full     (lq_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // a read is sent only with a row buffer free for its response
    VX_fifo_queue #(
        .DATAW   (ROW_BYTES*8),
        .DEPTH   (ROWS),
        .OUT_REG (1)
    ) row_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (lmem_rsp_valid),
        .pop      (row_pop),
        .data_in  (lmem_rsp_data),
        .data_out (row_data),
        .empty    (rq_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    for (genvar j = 0; j < LN_CHUNKS; ++j) begin : g_chunks
        wire [CHUNK_BITS-1:0] logical;
        if (PART_BITS != 0) begin : g_part
            assign logical = {lq_out.part[PART_BITS-1:0], LN_BITS'(j)};
        end else begin : g_no_part
            assign logical = CHUNK_BITS'(j);
        end
        wire [CHUNK_BITS-1:0] phys = logical ^ CHUNK_BITS'(lq_out.key);
        assign gmem_req_data[j*CHUNK*8 +: CHUNK*8] = row_data[phys * (CHUNK*8) +: CHUNK*8];
    end
    if (PART_BITS == 0) begin : g_part_unused
        `UNUSED_VAR (lq_out.part)
    end

    // bytes [offset, offset + len) of the line
    wire [GMEM_BYTES:0] len_mask = ((GMEM_BYTES+1)'(1) << lq_out.len) - (GMEM_BYTES+1)'(1);
    assign gmem_req_byteen = GMEM_BYTES'(len_mask) << lq_out.offset;
    `UNUSED_VAR (len_mask[GMEM_BYTES])
    assign gmem_req_addr   = lq_out.cl_addr;

    assign done = line_take && lq_out.last;

    // ── state ───────────────────────────────────────────────────────────
    always @(posedge clk) begin
        if (reset) begin
            room_r <= '0;
            rows_r <= '0;
        end else begin
            // a tile row starts with col_limit bytes inside the tensor
            if (start || (ag_fire && ag_row_cl_last)) begin
                room_r <= {1'b0, col_limit_bytes};
            end else if (ag_fire) begin
                room_r <= room_less;
            end
            rows_r <= rows_r + `CLOG2(ROWS+1)'(rd_fire) - `CLOG2(ROWS+1)'(row_pop);
        end
    end

    `RUNTIME_ASSERT(~lmem_rsp_valid || (rows_r != 0), ("%t: *** DXA tensor store: an unrequested row", $time))
`ifdef SIMULATION
    // the tile row's bytes up to the line: its last line reaches row_len
    reg  [31:0] pos_r;
    wire [31:0] pos_end = pos_r + 32'(ag_valid_length);
    always @(posedge clk) begin
        if (reset || start) begin
            pos_r <= '0;
        end else if (ag_fire) begin
            pos_r <= ag_row_cl_last ? 32'd0 : pos_end;
        end
    end
    `RUNTIME_ASSERT(~ag_valid || (ag_row_cl_last == (pos_end >= row_len_bytes)),
        ("%t: *** DXA tensor store: a tile row's last line differs from its byte count", $time))
    `RUNTIME_ASSERT(~ag_valid || ((room_out ? 32'd0 : room_r[31:0]) == ((pos_r < col_limit_bytes) ? (col_limit_bytes - pos_r) : 32'd0)),
        ("%t: *** DXA tensor store: the row's room differs from its byte count", $time))
`else
    `UNUSED_VAR (row_len_bytes)
`endif
`ifdef SIMULATION
    wire [ROW_OFF-1:0] ag_end = ag_smem_byte_addr[ROW_OFF-1:0] + ROW_OFF'(ag_valid_length);
    `RUNTIME_ASSERT(~ag_valid || (ag_row_end == (ag_end == '0)),
        ("%t: *** DXA tensor store: a line's row end differs from its byte span", $time))
`endif
    `RUNTIME_ASSERT(~(ag_fire && ~ag_oob) || (ag_byte_offset[OFF_BITS-1:0] == ag_smem_byte_addr[OFF_BITS-1:0]),
        ("%t: *** DXA tensor store: source and destination differ modulo the cache line", $time))

endmodule
