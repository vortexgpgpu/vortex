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

`include "VX_tex_define.vh"

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE

// TEX format extension: the decoder slot between VX_tex_mem's memory scheduler
// and the tcache. The scheduler keeps its 4-byte words, so its
// gather buffer, response bus and tags keep their width; this slot turns each
// word it issues into a read of the 16-byte tcache word that holds the tap,
// and each response back into the 32-bit tap word (VX_tex_decode) before the
// scheduler gathers it.
//
// What the decoder needs per word rides with the word: the scheduler's address
// is VX_tex_mem's tap address (the tcache word address above bit 6, the tap's
// position in the word and its channel pair in bits [5:0]), and the request's
// format is the top of the scheduler's tag, which the scheduler forwards per
// word in its memory tag. Both are looked up at the response through a small
// table indexed by a read id that replaces the scheduler's (slot, word) tag on
// the tcache request: NUM_IDS reads may be in flight (the tcache holds at most
// its MSHR entries plus its pipeline), so the table is NUM_IDS entries rather
// than one per (slot, word).
module VX_tex_fetch import VX_gpu_pkg::*, VX_tex_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter TAP_W      = 33,    // tap address width
    parameter STAG_W     = TEX_FORMAT_BITS + TEX_MEM_CACHE_TAG_WIDTH,  // scheduler memory tag
    parameter NUM_IDS    = 2 * `VX_CFG_TCACHE_MSHR_SIZE,
    parameter DEC_STAGES = 2,     // decode registers (VX_tex_decode STAGES)
    parameter OUT_W      = 32     // the tap word (64: both channel pairs, the pair buffer)
) (
    input wire                  clk,
    input wire                  reset,

    // scheduler side (one channel)
    input wire                  req_valid,
    input wire [TAP_W-1:0]      req_addr,
    input wire [STAG_W-1:0]     req_tag,
    output wire                 req_ready,

    output wire                 rsp_valid,
    output wire [OUT_W-1:0]     rsp_data,
    output wire [STAG_W-1:0]    rsp_tag,
    input wire                  rsp_ready,

    // tcache side
    VX_lsu_mem_if.master        cache_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam ID_W    = `LOG2UP(NUM_IDS);
    // the scheduler's memory tag: {format, the tcache tag's width: uuid, slot, word}
    localparam CTAG_W  = TEX_MEM_CACHE_TAG_WIDTH;
    localparam CID_W   = CTAG_W - UUID_WIDTH;        // the tcache tag's id field
    localparam ENTRY_W = TEX_FORMAT_BITS + CID_W + 6;

    `STATIC_ASSERT (STAG_W == TEX_FORMAT_BITS + CTAG_W, ("invalid parameter"))
    `STATIC_ASSERT (ID_W <= CID_W, ("invalid parameter"))

    // ---- request -----------------------------------------------------------

    wire [TEX_FORMAT_BITS-1:0] req_format = req_tag[STAG_W-1 -: TEX_FORMAT_BITS];
    wire [CTAG_W-1:0] req_ctag = req_tag[CTAG_W-1:0];

    wire [ID_W-1:0] alloc_id;
    wire ids_full;
    wire [ID_W-1:0] rsp_id;
    wire [ENTRY_W-1:0] rsp_entry;
    wire cache_rsp_fire;

    wire req_fire = req_valid && req_ready;

    VX_index_buffer #(
        .DATAW    (ENTRY_W),
        .SIZE     (NUM_IDS),
        .FREE_REG (1)
    ) id_table (
        .clk        (clk),
        .reset      (reset),
        .write_addr (alloc_id),
        .write_data ({req_format, req_ctag[CID_W-1:0], req_addr[5:0]}),
        .acquire_en (req_fire),
        .read_addr  (rsp_id),
        .read_data  (rsp_entry),
        .release_en (cache_rsp_fire),
        `UNUSED_PIN (empty),
        .full       (ids_full)
    );

    wire [CTAG_W-1:0] cache_req_tag;
    if (UUID_WIDTH != 0) begin : g_req_uuid
        assign cache_req_tag = {req_ctag[CTAG_W-1 -: UUID_WIDTH], CID_W'(alloc_id)};
    end else begin : g_req_nouuid
        assign cache_req_tag = CID_W'(alloc_id);
    end

    assign cache_if.req_valid        = req_valid && ~ids_full;
    assign cache_if.req_data.mask    = 1'b1;
    assign cache_if.req_data.rw      = 1'b0;
    // the tcache word address (zero-extended, or the bits it spans)
    if (TAP_W - 6 > TCACHE_ADDR_WIDTH) begin : g_addr_trunc
        assign cache_if.req_data.addr = req_addr[6 +: TCACHE_ADDR_WIDTH];
        `UNUSED_VAR (req_addr[TAP_W-1:6+TCACHE_ADDR_WIDTH])
    end else begin : g_addr_ext
        assign cache_if.req_data.addr = TCACHE_ADDR_WIDTH'(req_addr[TAP_W-1:6]);
    end
    assign cache_if.req_data.data    = '0;
    assign cache_if.req_data.byteen  = '1;
    assign cache_if.req_data.user    = '0;
    assign cache_if.req_data.tag     = cache_req_tag;
    assign req_ready = cache_if.req_ready && ~ids_full;


    // ---- response ----------------------------------------------------------

    wire stall;
    assign rsp_id = ID_W'(cache_if.rsp_data.tag.value);
    assign cache_if.rsp_ready = ~stall;
    assign cache_rsp_fire = cache_if.rsp_valid && cache_if.rsp_ready;
    `UNUSED_VAR (cache_if.rsp_data.mask)
    `UNUSED_VAR (cache_if.rsp_data.tag.value)

    wire [CTAG_W-1:0] rsp_ctag;
    if (UUID_WIDTH != 0) begin : g_rsp_uuid
        assign rsp_ctag = {cache_if.rsp_data.tag.uuid, rsp_entry[6 +: CID_W]};
    end else begin : g_rsp_nouuid
        assign rsp_ctag = rsp_entry[6 +: CID_W];
    end
    wire [TEX_FORMAT_BITS-1:0] rsp_format = rsp_entry[6 + CID_W +: TEX_FORMAT_BITS];

    // the tcache's response registered, then decoded
    wire                       st0_valid;
    wire [TEX_FORMAT_BITS-1:0] st0_format;
    wire [CTAG_W-1:0]          st0_ctag;
    wire [5:0]                 st0_meta;
    wire [127:0]               st0_data;

    VX_pipe_register #(
        .DATAW  (1 + TEX_FORMAT_BITS + CTAG_W + 6 + 128),
        .RESETW (1)
    ) st0_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall),
        .data_in  ({cache_if.rsp_valid, rsp_format, rsp_ctag, rsp_entry[5:0], cache_if.rsp_data.data}),
        .data_out ({st0_valid,          st0_format, st0_ctag, st0_meta,       st0_data})
    );

    wire [CTAG_W-1:0] out_ctag;
    wire [TEX_FORMAT_BITS-1:0] out_format;

    VX_tex_decode #(
        .STAGES (DEC_STAGES),
        .SIDE_W (1 + TEX_FORMAT_BITS + CTAG_W),
        .OUT_W  (OUT_W)
    ) tex_decode (
        .clk      (clk),
        .reset    (reset),
        .enable   (~stall),
        .side_in  ({st0_valid, st0_format, st0_ctag}),
        .format   (st0_format),
        .meta     (st0_meta),
        .data     (st0_data),
        .side_out ({rsp_valid, out_format, out_ctag}),
        .texel    (rsp_data)
    );

    assign rsp_tag = {out_format, out_ctag};
    assign stall = rsp_valid && ~rsp_ready;

`ifdef DBG_TRACE_TEX
    always @(posedge clk) begin
        if (cache_if.req_valid && cache_if.req_ready) begin
            `TRACE(3, ("%d: %s-fetch-req: addr=0x%0h, format=%0d, meta=0x%0h, id=%0d\n",
                $time, INSTANCE_ID, cache_if.req_data.addr, req_format, req_addr[5:0], alloc_id))
        end
        if (rsp_valid && rsp_ready) begin
            `TRACE(3, ("%d: %s-fetch-rsp: format=%0d, data=0x%0h\n", $time, INSTANCE_ID, out_format, rsp_data))
        end
    end
`endif

endmodule

`endif // VX_CFG_EXT_TEX_FMT_ENABLE
