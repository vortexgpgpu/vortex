// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_platform.vh"

// ============================================================================
// VX_mem_from_axi — bridges an AXI4 slave port (flat, interface-free) to a
// Vortex request/response memory master. The flat core behind VX_membus_from_axi
// and the inverse of VX_mem_to_axi: it lets any AXI master drive the Vortex
// request/response mem fabric, since that fabric is not AXI4.
//
// Each direction accepts up to MAX_PENDING transactions (AW or AR) and serves
// them in order. Bursts are INCR of full-width beats: beat k is the request
// for line (Axaddr / line size) + k. AXI4 forbids a burst to cross a 4 KB
// page, so only the line's offset in the page counts up, as in standard AXI
// slaves: a master must keep each burst in its page. A burst that crosses
// one wraps to its page's start; simulation asserts against it.
//
// Reads: each line read takes a reorder-buffer slot, whose index is the
// request's tag; up to MAX_PENDING line reads are in flight. The memory may
// answer them in any order; the R beats leave in issue order, so every burst
// returns in order with RLAST on its last beat, and bursts never interleave.
// The slot is reserved at issue, so the response port never backpressures.
//
// Writes: each W beat is one request, passed through as it arrives. A burst's
// B is queued once the memory has accepted its last line. A Vortex memory
// answers no write: it performs the requests it accepts for one address in
// the order it accepted them (VX_mem_to_axi's write tracker, VX_mem_to_avs's
// in-order banks, the caches), so acceptance orders the write before every
// later request that enters the same memory. A master that issues an access
// only after B, as AXI requires for ordering, observes the write. An access
// reaching the line through another path is ordered once that path joins
// this memory, not before.
//
// Arbitration: with MAX_PENDING > 1, a line read and a W beat that both wait
// take turns, so neither direction waits for more than one request of the
// other. With one transaction in flight writes go first: B and the next AW
// keep write bursts at least two cycles apart, and a waiting read issues there.
// ============================================================================

`TRACING_OFF
module VX_mem_from_axi #(
    parameter ADDR_W      = 64,        // AXI byte address width
    parameter DATA_W      = 512,
    parameter ID_W        = 6,
    parameter MEM_ADDR_W  = ADDR_W - `CLOG2(DATA_W/8), // cache-line address (output)
    parameter MAX_PENDING = 1,         // transactions per direction; line reads in flight
    parameter TAG_W       = ID_W       // memory tag width, at least log2(MAX_PENDING)
)(
    input wire clk,
    input wire reset,

    // ---- AXI4 slave (flat, reduced view) ----
    input  wire                  s_awvalid,
    output wire                  s_awready,
    input  wire [ADDR_W-1:0]     s_awaddr,
    input  wire [ID_W-1:0]       s_awid,
    input  wire [7:0]            s_awlen,

    input  wire                  s_wvalid,
    output wire                  s_wready,
    input  wire [DATA_W-1:0]     s_wdata,
    input  wire [DATA_W/8-1:0]   s_wstrb,
    input  wire                  s_wlast,

    output wire                  s_bvalid,
    input  wire                  s_bready,
    output wire [ID_W-1:0]       s_bid,
    output wire [1:0]            s_bresp,

    input  wire                  s_arvalid,
    output wire                  s_arready,
    input  wire [ADDR_W-1:0]     s_araddr,
    input  wire [ID_W-1:0]       s_arid,
    input  wire [7:0]            s_arlen,

    output wire                  s_rvalid,
    input  wire                  s_rready,
    output wire [DATA_W-1:0]     s_rdata,
    output wire [ID_W-1:0]       s_rid,
    output wire                  s_rlast,
    output wire [1:0]            s_rresp,

    // ---- Vortex request/response memory master ----
    output wire                  mem_req_valid,
    output wire                  mem_req_rw,
    output wire [MEM_ADDR_W-1:0] mem_req_addr,
    output wire [DATA_W-1:0]     mem_req_data,
    output wire [DATA_W/8-1:0]   mem_req_byteen,
    output wire [TAG_W-1:0]      mem_req_tag,
    input  wire                  mem_req_ready,

    input  wire                  mem_rsp_valid,
    input  wire [DATA_W-1:0]     mem_rsp_data,
    input  wire [TAG_W-1:0]      mem_rsp_tag,
    output wire                  mem_rsp_ready
);
    localparam CL_SHIFT = `CLOG2(DATA_W / 8);
    localparam SLOT_W   = `LOG2UP(MAX_PENDING);
    localparam CMD_W    = ID_W + MEM_ADDR_W + 8;   // an accepted AW or AR: {id, line, len}
    localparam OFF_W    = `MIN(12 - CL_SHIFT, MEM_ADDR_W);  // a line's offset in its 4 KB page
    localparam PAGE_W   = MEM_ADDR_W - OFF_W;

    `STATIC_ASSERT(`IS_POW2(MAX_PENDING), ("invalid parameter: MAX_PENDING=%0d", MAX_PENDING))
    `STATIC_ASSERT(MEM_ADDR_W <= ADDR_W - CL_SHIFT, ("invalid parameter: MEM_ADDR_W=%0d", MEM_ADDR_W))
    `STATIC_ASSERT(TAG_W >= SLOT_W, ("invalid parameter: TAG_W=%0d", TAG_W))
    `STATIC_ASSERT(CL_SHIFT < 12, ("invalid parameter: DATA_W=%0d", DATA_W))

    `UNUSED_VAR (s_awaddr[CL_SHIFT-1:0])
    `UNUSED_VAR (s_araddr[CL_SHIFT-1:0])

    function automatic [SLOT_W-1:0] next_slot(input [SLOT_W-1:0] slot);
        next_slot = (MAX_PENDING == 1) ? '0 : (slot + SLOT_W'(1));
    endfunction

    // Whether a burst of len+1 lines from page offset off leaves the page.
    function automatic crosses_page(input [OFF_W-1:0] off, input [7:0] len);
        crosses_page = ((32'(off) + 32'(len)) >> OFF_W) != 0;
    endfunction

    wire wr_valid;  // a W beat can issue
    wire rd_valid;  // a line read can issue
    wire rd_first;  // the waiting read goes before the next write beat
    wire sel_wr = wr_valid && ~rd_first;

    wire req_fire = mem_req_valid && mem_req_ready;
    wire wr_fire  = req_fire && sel_wr;
    wire rd_fire  = req_fire && ~sel_wr;

    // ------------------------------------------------------------------------
    // Write side
    // ------------------------------------------------------------------------

    wire aw_fire = s_awvalid && s_awready;
    wire b_fire  = s_bvalid && s_bready;

    // A write transaction holds a credit from AW to B. The releaser is the
    // master's BREADY, which AXI does not let it make wait on AWREADY.
    wire wr_txn_full;
    VX_pending_size #(
        .SIZE (MAX_PENDING)
    ) wr_txns (
        .clk   (clk),
        .reset (reset),
        .incr  (aw_fire),
        .decr  (b_fire),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (wr_txn_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    assign s_awready = ~wr_txn_full;

    wire                  aw_q_valid;
    wire                  aw_q_ready;
    wire [ID_W-1:0]       aw_q_id;
    wire [MEM_ADDR_W-1:0] aw_q_line;
    wire [7:0]            aw_q_len;
    wire                  wr_last;
    wire                  wr_last_fire = wr_fire && wr_last;

    VX_elastic_buffer #(
        .DATAW (CMD_W),
        .SIZE  (MAX_PENDING)
    ) aw_queue (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (aw_fire),
        .ready_in  (aw_q_ready),
        .data_in   ({s_awid, MEM_ADDR_W'(s_awaddr[ADDR_W-1:CL_SHIFT]), s_awlen}),
        .data_out  ({aw_q_id, aw_q_line, aw_q_len}),
        .valid_out (aw_q_valid),
        .ready_out (wr_last_fire)
    );
    `RUNTIME_ASSERT(~aw_fire || aw_q_ready, ("%t: write queue overflow", $time))

    reg  [7:0]       wr_beat;
    reg              wr_mid;      // past the burst's first beat
    reg  [OFF_W-1:0] wr_off_n;    // then, the next beat's offset in the page
    wire [OFF_W-1:0] wr_off = wr_mid ? wr_off_n : aw_q_line[OFF_W-1:0];
    wire [MEM_ADDR_W-1:0] wr_line;
    if (PAGE_W != 0) begin : g_wr_page
        assign wr_line = {aw_q_line[MEM_ADDR_W-1:OFF_W], wr_off};
    end else begin : g_wr_no_page
        assign wr_line = wr_off;
    end
    assign wr_last = (wr_beat == aw_q_len);

    always @(posedge clk) begin
        if (reset) begin
            wr_beat <= '0;
            wr_mid  <= 1'b0;
        end else if (wr_fire) begin
            wr_beat <= wr_last ? 8'd0 : (wr_beat + 8'd1);
            wr_mid  <= ~wr_last;
        end
        if (wr_fire) begin
            wr_off_n <= wr_off + OFF_W'(1);
        end
    end
    `RUNTIME_ASSERT(~aw_fire || ~crosses_page(s_awaddr[CL_SHIFT +: OFF_W], s_awlen),
        ("%t: write burst crosses a 4 KB page: awaddr=0x%0h, awlen=%0d", $time, s_awaddr, s_awlen))
    `RUNTIME_ASSERT(~wr_fire || (s_wlast == wr_last),
        ("%t: WLAST=%0d on beat %0d of a %0d-beat burst", $time, s_wlast, wr_beat, aw_q_len + 9'd1))

    assign wr_valid = aw_q_valid && s_wvalid;
    assign s_wready = aw_q_valid && ~rd_first && mem_req_ready;

    wire b_q_ready;
    VX_elastic_buffer #(
        .DATAW (ID_W),
        .SIZE  (MAX_PENDING)
    ) b_queue (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (wr_last_fire),
        .ready_in  (b_q_ready),
        .data_in   (aw_q_id),
        .data_out  (s_bid),
        .valid_out (s_bvalid),
        .ready_out (s_bready)
    );
    `RUNTIME_ASSERT(~wr_last_fire || b_q_ready, ("%t: write response queue overflow", $time))
    assign s_bresp = 2'b00;

    // ------------------------------------------------------------------------
    // Read side
    // ------------------------------------------------------------------------

    wire ar_fire     = s_arvalid && s_arready;
    wire r_fire      = s_rvalid && s_rready;
    wire r_last_fire = r_fire && s_rlast;

    // A read transaction holds a credit from AR to its last R beat, and a
    // line read a slot from its issue to its R beat. The releaser is the
    // master's RREADY, which AXI does not let it make wait on ARREADY; the
    // beat's data comes from the memory, whose responses are never
    // backpressured here.
    wire rd_txn_full;
    VX_pending_size #(
        .SIZE (MAX_PENDING)
    ) rd_txns (
        .clk   (clk),
        .reset (reset),
        .incr  (ar_fire),
        .decr  (r_last_fire),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (rd_txn_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );
    assign s_arready = ~rd_txn_full;

    wire rd_slots_full;
    VX_pending_size #(
        .SIZE (MAX_PENDING)
    ) rd_slots (
        .clk   (clk),
        .reset (reset),
        .incr  (rd_fire),
        .decr  (r_fire),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (rd_slots_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    wire                  ar_q_valid;
    wire                  ar_q_ready;
    wire [ID_W-1:0]       ar_q_id;
    wire [MEM_ADDR_W-1:0] ar_q_line;
    wire [7:0]            ar_q_len;
    wire                  rd_last;

    VX_elastic_buffer #(
        .DATAW (CMD_W),
        .SIZE  (MAX_PENDING)
    ) ar_queue (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (ar_fire),
        .ready_in  (ar_q_ready),
        .data_in   ({s_arid, MEM_ADDR_W'(s_araddr[ADDR_W-1:CL_SHIFT]), s_arlen}),
        .data_out  ({ar_q_id, ar_q_line, ar_q_len}),
        .valid_out (ar_q_valid),
        .ready_out (rd_fire && rd_last)
    );
    `RUNTIME_ASSERT(~ar_fire || ar_q_ready, ("%t: read queue overflow", $time))

    reg  [7:0]       rd_beat;
    reg              rd_mid;      // past the burst's first line
    reg  [OFF_W-1:0] rd_off_n;    // then, the next line's offset in the page
    wire [OFF_W-1:0] rd_off = rd_mid ? rd_off_n : ar_q_line[OFF_W-1:0];
    wire [MEM_ADDR_W-1:0] rd_line;
    if (PAGE_W != 0) begin : g_rd_page
        assign rd_line = {ar_q_line[MEM_ADDR_W-1:OFF_W], rd_off};
    end else begin : g_rd_no_page
        assign rd_line = rd_off;
    end
    assign rd_last = (rd_beat == ar_q_len);

    always @(posedge clk) begin
        if (reset) begin
            rd_beat <= '0;
            rd_mid  <= 1'b0;
        end else if (rd_fire) begin
            rd_beat <= rd_last ? 8'd0 : (rd_beat + 8'd1);
            rd_mid  <= ~rd_last;
        end
        if (rd_fire) begin
            rd_off_n <= rd_off + OFF_W'(1);
        end
    end
    `RUNTIME_ASSERT(~ar_fire || ~crosses_page(s_araddr[CL_SHIFT +: OFF_W], s_arlen),
        ("%t: read burst crosses a 4 KB page: araddr=0x%0h, arlen=%0d", $time, s_araddr, s_arlen))

    assign rd_valid = ar_q_valid && ~rd_slots_full;

    // Reorder buffer: slots are taken at issue and freed at their R beat, both
    // in order; a response fills its slot by tag.
    reg  [SLOT_W-1:0]      alloc_slot;
    reg  [SLOT_W-1:0]      head_slot;
    reg  [MAX_PENDING-1:0] slot_done;
    wire [SLOT_W-1:0]      rsp_slot = mem_rsp_tag[SLOT_W-1:0];

    if (TAG_W > SLOT_W) begin : g_rsp_tag_hi
        `UNUSED_VAR (mem_rsp_tag[TAG_W-1:SLOT_W])
    end

    always @(posedge clk) begin
        if (reset) begin
            alloc_slot <= '0;
            head_slot  <= '0;
            slot_done  <= '0;
        end else begin
            if (rd_fire) begin
                alloc_slot <= next_slot(alloc_slot);
            end
            if (r_fire) begin
                head_slot <= next_slot(head_slot);
                slot_done[head_slot] <= 1'b0;
            end
            if (mem_rsp_valid) begin
                slot_done[rsp_slot] <= 1'b1;
            end
        end
    end
    `RUNTIME_ASSERT(~mem_rsp_valid || ~slot_done[rsp_slot],
        ("%t: second response for read slot %0d", $time, rsp_slot))

    if (MAX_PENDING > 1) begin : g_rsp_ram
        VX_dp_ram #(
            .DATAW (DATA_W),
            .SIZE  (MAX_PENDING)
        ) rsp_data (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (mem_rsp_valid),
            .wren  (1'b1),
            .waddr (rsp_slot),
            .wdata (mem_rsp_data),
            .raddr (head_slot),
            .rdata (s_rdata)
        );
    end else begin : g_rsp_reg
        // one slot: a register
        reg [DATA_W-1:0] rsp_data_r;
        always @(posedge clk) begin
            if (mem_rsp_valid) begin
                rsp_data_r <= mem_rsp_data;
            end
        end
        assign s_rdata = rsp_data_r;
    end

    wire rd_meta_valid;
    wire rd_meta_ready;
    VX_elastic_buffer #(
        .DATAW (ID_W + 1),
        .SIZE  (MAX_PENDING)
    ) rd_meta (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rd_fire),
        .ready_in  (rd_meta_ready),
        .data_in   ({ar_q_id, rd_last}),
        .data_out  ({s_rid, s_rlast}),
        .valid_out (rd_meta_valid),
        .ready_out (r_fire)
    );
    `RUNTIME_ASSERT(~rd_fire || rd_meta_ready, ("%t: read slot overflow", $time))
    `RUNTIME_ASSERT(~s_rvalid || rd_meta_valid, ("%t: read response without a request", $time))

    assign s_rvalid      = slot_done[head_slot];
    assign s_rresp       = 2'b00;
    assign mem_rsp_ready = 1'b1;

    // ------------------------------------------------------------------------
    // Request port
    // ------------------------------------------------------------------------

    if (MAX_PENDING > 1) begin : g_rd_turn
        // Set when a W beat issues while a line read waits; cleared when that
        // read issues. rd_valid stays up meanwhile: only a read issue fills
        // the slots.
        reg rd_turn;
        always @(posedge clk) begin
            if (reset) begin
                rd_turn <= 1'b0;
            end else if (rd_fire) begin
                rd_turn <= 1'b0;
            end else if (wr_fire && rd_valid) begin
                rd_turn <= 1'b1;
            end
        end
        assign rd_first = rd_turn && rd_valid;
    end else begin : g_no_rd_turn
        assign rd_first = 1'b0;
    end

    assign mem_req_valid  = wr_valid || rd_valid;
    assign mem_req_rw     = sel_wr;
    assign mem_req_addr   = sel_wr ? wr_line : rd_line;
    assign mem_req_data   = s_wdata;
    assign mem_req_byteen = sel_wr ? s_wstrb : {(DATA_W/8){1'b1}};
    assign mem_req_tag    = sel_wr ? TAG_W'(0) : TAG_W'(alloc_slot);

endmodule
`TRACING_ON
