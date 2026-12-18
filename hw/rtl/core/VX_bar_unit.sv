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

module VX_bar_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    // 0: read_phase is the phase at read_addr in the same cycle (asynchronous
    // read). 1: read_phase is the phase at the previous cycle's read_addr, read
    // through the store's output register.
    parameter PHASE_REG = 0
) (
    input wire                clk,
    input wire                reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

    // local barrier interface
    input wire                req_valid,
    input wire [NW_WIDTH-1:0] req_wid,
    input barrier_t           req_data,
    input wire [BAR_ADDR_W-1:0] read_addr, // valid one cycle before req_valid
    output wire               read_phase,  // phase bit at read_addr (see PHASE_REG)

    // global barrier interface
    VX_gbar_bus_if.master gbar_bus_if,

    // scheduler interface
    input wire [`VX_CFG_NUM_WARPS-1:0] active_warps,
    output wire               unlock_valid, // unlock stalled warps
    output wire [`VX_CFG_NUM_WARPS-1:0] unlock_mask // warps to unlock
);
    `UNUSED_SPARAM (INSTANCE_ID)

    //                    warp mask + warp count + event count
    localparam EVENT_WIDTH = `CLOG2(`VX_CFG_MAX_BAR_EVENTS + 1);
    // the count holds warps for a local barrier, cores for a global one
    localparam COUNT_W = `MAX(NW_WIDTH, CORE_ID_WIDTH);
    localparam BAR_STATEW = 1 + `VX_CFG_NUM_WARPS + COUNT_W + EVENT_WIDTH;
    localparam GBAR_REQW = NB_WIDTH + CORE_ID_WIDTH;
    localparam USE_GBAR = ((`VX_CFG_NUM_CORES * `VX_CFG_NUM_CLUSTERS) > 1);

    logic [`VX_CFG_NUM_WARPS-1:0] mask_r, mask_n;
    logic [COUNT_W-1:0]    count_r, count_n;
    logic [EVENT_WIDTH-1:0] events_r, events_n;
    logic                  phase_r, phase_n;
    logic                  arrived_r, arrived_n;

    logic                  unlock_valid_n;
    logic [`VX_CFG_NUM_WARPS-1:0] unlock_mask_n;

    // A response carries only its id after the barrier-store read port has moved on.
    logic [`VX_CFG_NUM_BARRIERS-1:0] gbar_pending_r, gbar_pending_n;
    logic [`VX_CFG_NUM_BARRIERS-1:0] gbar_pending_phase_r, gbar_pending_phase_n;
    logic [`VX_CFG_NUM_BARRIERS-1:0][`VX_CFG_NUM_WARPS-1:0] gbar_waiters_r, gbar_waiters_n;

    logic gbar_complete;
    logic gbar_enqueue;
    logic [NB_WIDTH-1:0] gbar_enqueue_id;
    logic [CORE_ID_WIDTH-1:0] gbar_enqueue_size_m1;

    wire gbar_rsp_ready = ~req_valid;
    wire gbar_rsp_fire = gbar_bus_if.rsp_valid && gbar_rsp_ready;
    wire gbar_rsp_apply = USE_GBAR && gbar_rsp_fire && gbar_pending_r[gbar_bus_if.rsp_data.id];

    wire [`VX_CFG_NUM_WARPS-1:0] wait_mask = ((`VX_CFG_NUM_WARPS)'(1) << req_wid) | mask_r;
    wire [COUNT_W-1:0] next_count  = count_r + COUNT_W'(1);
    wire next_phase  = ~phase_r;

    // A warp may exit once it has arrived at a global barrier, so the arrivals
    // must cover the active warps, not equal them.
    wire gbar_arrivals_done = & (mask_r | ~active_warps);
    wire gbar_last_arrival  = & (wait_mask | ~active_warps);

    always @(*) begin
        mask_n  = mask_r;
        count_n = count_r;
        events_n = events_r;
        phase_n = phase_r;
        arrived_n = arrived_r;
        unlock_valid_n = 0;
        unlock_mask_n = 'x;
        gbar_pending_n = gbar_pending_r;
        gbar_pending_phase_n = gbar_pending_phase_r;
        gbar_waiters_n = gbar_waiters_r;
        gbar_complete = 0;
        gbar_enqueue = 0;
        gbar_enqueue_id = 'x;
        gbar_enqueue_size_m1 = 'x;

        // local barrier scheduling
        if (req_valid && ~req_data.is_global) begin
            if (req_data.is_event) begin
                // event tracking
                if (req_data.phase) begin
                    // attach/expect_tx: increment by (size_m1 + 1) so that
                    // a software expect_tx(N) adds N events, while ordinary
                    // single-event paths (size_m1=0) add 1.
                    events_n = events_r + EVENT_WIDTH'(req_data.size_m1) + EVENT_WIDTH'(1);
                end else begin
                    events_n = events_r - EVENT_WIDTH'(1);
                end
                // unlock warps if decrementing event to 0 and all warps have arrived
                if ((req_data.phase == 0) && (events_r == EVENT_WIDTH'(1)) && arrived_r) begin
                    arrived_n = 0;
                    mask_n = '0;
                    unlock_valid_n = 1; // release waiting warps
                    unlock_mask_n = mask_r;
                    phase_n = next_phase; // advance phase
                end
            `ifdef VX_BAR_ARRIVE_TX_ENABLE
                // arrive.expect_tx: the arrival follows its own transactions,
                // which are still pending, so it never completes the phase
                if (req_data.is_arrive) begin
                    if (count_r == COUNT_W'(req_data.arrive_m1)) begin
                        count_n = '0;
                        arrived_n = 1;
                    end else begin
                        count_n = next_count;
                    end
                end
            `endif
            end else if (req_data.is_arrive) begin
                // barrier arrival
                if (count_r == COUNT_W'(NW_WIDTH'(req_data.size_m1))) begin
                    count_n = '0;
                    if (events_r == 0) begin
                        arrived_n = 0;
                        mask_n = '0;
                        unlock_valid_n = 1; // release waiting warps
                        unlock_mask_n = req_data.is_sync ? wait_mask : mask_r;
                        phase_n = next_phase; // advance phase
                    end else begin
                        arrived_n = 1;
                        if (req_data.is_sync) begin
                            // Add arriving warp to wait mask
                            mask_n = wait_mask;
                        end
                    end
                end else begin
                    count_n = next_count;
                    if (req_data.is_sync) begin
                        mask_n = wait_mask;
                    end
                end
            end else begin
                // barrier waiting
                if (req_data.phase != phase_r) begin
                    unlock_valid_n = 1; // release warp
                    unlock_mask_n = (`VX_CFG_NUM_WARPS)'(1) << req_wid;
                end else begin
                    // add warp to wait list
                    mask_n = wait_mask;
                end
            end
        end
        // global barrier scheduling
        if (req_valid && req_data.is_global) begin
            if (req_data.is_event) begin
                // event tracking
                if (req_data.phase) begin
                    // expect_tx(N): add (size_m1 + 1)
                    events_n = events_r + EVENT_WIDTH'(req_data.size_m1) + EVENT_WIDTH'(1);
                end else begin
                    events_n = events_r - EVENT_WIDTH'(1);
                end
                // unlock warps if decrementing event to 0 and all warps have arrived
                if ((req_data.phase == 0) && (events_r == EVENT_WIDTH'(1)) && gbar_arrivals_done) begin
                    mask_n = '0;
                    gbar_complete = 1;
                    gbar_enqueue_size_m1 = CORE_ID_WIDTH'(count_r); // was saved in barrier_arrive
                end
            end else if (req_data.is_arrive) begin
                // barrier arrival
                count_n = COUNT_W'(req_data.size_m1); // store participating number of cores
                if (req_data.is_sync) begin
                    gbar_waiters_n[req_data.id][req_wid] = 1;
                end
                if (gbar_last_arrival && events_r == 0) begin
                    mask_n = '0;
                    gbar_complete = 1;
                    gbar_enqueue_size_m1 = CORE_ID_WIDTH'(req_data.size_m1);
                end else begin
                    // Add arriving warp to arrival mask
                    mask_n = wait_mask;
                end
            end else begin
                // barrier waiting
                if (req_data.phase != phase_r) begin
                    unlock_valid_n = 1; // release warp
                    unlock_mask_n = (`VX_CFG_NUM_WARPS)'(1) << req_wid;
                end else begin
                    // add warp to wait list
                    gbar_waiters_n[req_data.id][req_wid] = 1;
                end
            end
            // this core is done with the barrier: the device unit completes it
            // across cores, or on a single core this core's arrival does
            if (gbar_complete) begin
                if (USE_GBAR) begin
                    gbar_enqueue = 1; // notify global barrier
                    gbar_enqueue_id = req_data.id;
                end else begin
                    unlock_valid_n = (gbar_waiters_n[req_data.id] != '0);
                    unlock_mask_n = gbar_waiters_n[req_data.id];
                    gbar_waiters_n[req_data.id] = '0;
                    phase_n = next_phase;
                end
            end
        end
        if (USE_GBAR) begin

            // global barrier response handling
            if (gbar_rsp_apply) begin
                unlock_valid_n = (gbar_waiters_r[gbar_bus_if.rsp_data.id] != '0);
                unlock_mask_n = gbar_waiters_r[gbar_bus_if.rsp_data.id];
                gbar_waiters_n[gbar_bus_if.rsp_data.id] = '0;
                gbar_pending_n[gbar_bus_if.rsp_data.id] = 0;
            end

            if (gbar_enqueue) begin
                gbar_pending_n[gbar_enqueue_id] = 1;
                gbar_pending_phase_n[gbar_enqueue_id] = phase_r;
            end
        end
    end

    // Barriers store
    wire [BAR_STATEW-1:0] store_state_rdata;
    wire                  store_phase_rdata;
    wire [BAR_ADDR_W-1:0] store_raddr = read_addr;
    reg [BAR_ADDR_W-1:0]  store_waddr;
    wire [BAR_STATEW-1:0] store_state_wdata = {arrived_n, mask_n, count_n, events_n};
    wire                  store_state_write = req_valid;
    wire [BAR_ADDR_W-1:0] store_phase_waddr = gbar_rsp_apply ? BAR_ADDR_W'(gbar_bus_if.rsp_data.id) : store_waddr;
    wire                  store_phase_wdata = gbar_rsp_apply ? ~gbar_pending_phase_r[gbar_bus_if.rsp_data.id] : phase_n;
    wire                  store_phase_write = req_valid || gbar_rsp_apply;

    // The state is read, updated and written back every cycle: in distributed
    // RAM the loop starts from a fabric read rather than a block RAM's
    // clock-to-out.
    VX_dp_ram #(
        .DATAW    (BAR_STATEW),
        .SIZE     (1 << BAR_ADDR_BITS),
        .RDW_MODE ("W"),
        .OUT_REG  (1),
        .LUTRAM   (1)
    ) barrier_state_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (store_state_write),
        .wren  (1'b1),
        .raddr (store_raddr),
        .waddr (store_waddr),
        .wdata (store_state_wdata),
        .rdata (store_state_rdata)
    );

    // Store reset handling
    reg [(1 << BAR_ADDR_BITS)-1:0] store_valids;

    // The state read's valid bit is registered with its address (forwarding a
    // same-cycle write), so the state's consumers start from a flop rather than
    // a store_valids lookup.
    reg store_state_valid;

    always @(posedge clk) begin
        if (reset) begin
            store_valids <= '0;
            store_state_valid <= 0;
        end else begin
            if (store_state_write) begin
                store_valids[store_waddr] <= 1'b1;
            end
            store_state_valid <= store_valids[store_raddr] || (store_state_write && (store_waddr == store_raddr));
        end
        store_waddr <= store_raddr;
    end

    assign {arrived_r, mask_r, count_r, events_r} = store_state_valid ? store_state_rdata : '0;

    wire phase_async;

    if (PHASE_REG) begin : g_phase_reg
        // Read like the state store: write-first through the output register,
        // so a same-cycle write is seen and the read address is the last logic
        // in the cycle. A phase is written only with or after its state, so the
        // state's valid bit covers it.
        VX_dp_ram #(
            .DATAW    (1),
            .SIZE     (1 << BAR_ADDR_BITS),
            .RDW_MODE ("W"),
            .OUT_REG  (1),
            .LUTRAM   (1)
        ) barrier_phase_store (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (store_phase_write),
            .wren  (1'b1),
            .raddr (store_raddr),
            .waddr (store_phase_waddr),
            .wdata (store_phase_wdata),
            .rdata (store_phase_rdata)
        );
        assign phase_r     = store_state_valid && store_phase_rdata;
        assign phase_async = phase_r;
    end else begin : g_phase_async
        VX_dp_ram #(
            .DATAW    (1),
            .SIZE     (1 << BAR_ADDR_BITS),
            .RDW_MODE ("W")
        ) barrier_phase_store (
            .clk   (clk),
            .reset (reset),
            .read  (1'b1),
            .write (store_phase_write),
            .wren  (1'b1),
            .raddr (store_raddr),
            .waddr (store_phase_waddr),
            .wdata (store_phase_wdata),
            .rdata (store_phase_rdata)
        );

        wire is_phase_rdw_hazard = store_phase_write && (store_phase_waddr == store_raddr);
        wire store_phase_rdata_v = store_valids[store_raddr] ? store_phase_rdata : '0;
        assign phase_async = is_phase_rdw_hazard ? store_phase_wdata : store_phase_rdata_v;

        reg phase_q;
        always @(posedge clk) begin
            if (reset) begin
                phase_q <= '0;
            end else begin
                phase_q <= phase_async;
            end
        end
        assign phase_r = phase_q;
    end

    reg unlock_valid_r;
    reg [`VX_CFG_NUM_WARPS-1:0] unlock_mask_r;

    always @(posedge clk) begin
        if (reset) begin
            unlock_valid_r <= 0;
        end else begin
            unlock_valid_r <= unlock_valid_n;
        end
        unlock_mask_r <= unlock_mask_n;
    end

    assign read_phase   = phase_async;
    assign unlock_valid = unlock_valid_r;
    assign unlock_mask  = unlock_mask_r;

    always @(posedge clk) begin
        if (reset) begin
            gbar_pending_r <= '0;
            gbar_pending_phase_r <= '0;
            gbar_waiters_r <= '0;
        end else begin
            gbar_pending_r <= gbar_pending_n;
            gbar_pending_phase_r <= gbar_pending_phase_n;
            gbar_waiters_r <= gbar_waiters_n;
        end
    end

    if (USE_GBAR) begin : g_gbar

        wire [GBAR_REQW-1:0] req_queue_data;
        wire req_empty, req_alm_empty;
        wire req_pop = ~req_empty && gbar_bus_if.req_ready;

        VX_fifo_queue #(
            .DATAW  (GBAR_REQW),
            .DEPTH  (1 << NB_WIDTH),
            .LUTRAM (1)
        ) req_queue (
            .clk     (clk),
            .reset   (reset),
            .push    (gbar_enqueue),
            .pop     (req_pop),
            .data_in ({gbar_enqueue_id, gbar_enqueue_size_m1}),
            .data_out(req_queue_data),
            .empty   (req_empty),
            .alm_empty(req_alm_empty),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (full),
            `UNUSED_PIN (size)
        );

        // The queue's empty flag is already a register, but inverting it for the
        // outgoing valid leaves a combinational cell on a net that crosses the
        // core, socket and cluster boundaries. Track non-emptiness in its own
        // flop: same next state on the same edge, so the request still leaves
        // one cycle after the arrival that produced it.
        reg gbar_req_valid_r;

        always @(posedge clk) begin
            if (reset) begin
                gbar_req_valid_r <= 0;
            end else begin
                gbar_req_valid_r <= gbar_enqueue | (req_pop ? ~req_alm_empty : ~req_empty);
            end
        end

        assign gbar_bus_if.req_valid        = gbar_req_valid_r;
        assign {gbar_bus_if.req_data.id, gbar_bus_if.req_data.size_m1} = req_queue_data;
        assign gbar_bus_if.req_data.core_id = core_id;
        assign gbar_bus_if.rsp_ready        = gbar_rsp_ready;

        `RUNTIME_ASSERT(~gbar_enqueue || ~gbar_pending_r[gbar_enqueue_id], ("%s duplicate global barrier generation: id=%0d", INSTANCE_ID, gbar_enqueue_id))
        `RUNTIME_ASSERT(~gbar_enqueue || (store_waddr == BAR_ADDR_W'(gbar_enqueue_id)), ("%s invalid global barrier slot: id=%0d, slot=%0d", INSTANCE_ID, gbar_enqueue_id, store_waddr))
    end else begin : g_nogbar
        `UNUSED_VAR (core_id)

        assign gbar_bus_if.req_valid = 0;
        assign gbar_bus_if.req_data  = 'x;
        assign gbar_bus_if.rsp_ready = 0;

        `UNUSED_VAR (gbar_bus_if.req_ready)
        `UNUSED_VAR (gbar_enqueue)
        `UNUSED_VAR (gbar_enqueue_id)
        `UNUSED_VAR (gbar_enqueue_size_m1)

    end

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // Arrivals and transaction completions come from other units, unordered
    // with the warps that open the next generation.
    `RUNTIME_ASSERT (~(req_valid && req_data.is_event && ~req_data.phase && (events_r == 0)),
        ("%t: *** %s completion of a transaction the barrier does not expect: bar=0x%0h", $time, INSTANCE_ID, store_waddr))
    `RUNTIME_ASSERT (~(req_valid && req_data.is_event && req_data.phase
                    && ((32'(events_r) + 32'(req_data.size_m1) + 1) > `VX_CFG_MAX_BAR_EVENTS)),
        ("%t: *** %s barrier event count overflow: bar=0x%0h", $time, INSTANCE_ID, store_waddr))
    `RUNTIME_ASSERT (~(req_valid && req_data.is_arrive && ~req_data.is_global && arrived_r),
        ("%t: *** %s arrival on a barrier whose last generation still waits for transactions: bar=0x%0h", $time, INSTANCE_ID, store_waddr))
`endif

`ifdef VX_BAR_ARRIVE_TX_ENABLE
    // transaction completions release local barriers only
    `RUNTIME_ASSERT(~(req_valid && req_data.is_global && req_data.is_event && req_data.is_arrive),
        ("%t: *** %s arrive.expect_tx on a global barrier: id=%0d", $time, INSTANCE_ID, req_data.id))
`ifndef VX_CFG_TCU_WGMMA_ENABLE
    // a ring producer may arrive.expect_tx on a stage whose copies are still in flight
    `RUNTIME_ASSERT (~(req_valid && req_data.is_event && req_data.phase
                    && ((32'(events_r) + 32'(req_data.size_m1) + 1) > `VX_CFG_MAX_BAR_EVENTS)),
        ("%t: *** %s barrier event count overflow: bar=0x%0h", $time, INSTANCE_ID, store_waddr))
    `RUNTIME_ASSERT (~(req_valid && req_data.is_arrive && ~req_data.is_global && arrived_r),
        ("%t: *** %s arrival on a barrier whose last generation still waits for transactions: bar=0x%0h", $time, INSTANCE_ID, store_waddr))
`endif
`endif

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        if (req_valid) begin
            `TRACE(2, ("%t: %s req: wid=%0d, bar_id=%0d, is_global=%b, is_event=%b, is_arrive=%b, is_sync=%b, phase=%b, size_m1=%0d\n",
                $time, INSTANCE_ID, req_wid, req_data.id, req_data.is_global, req_data.is_event, req_data.is_arrive, req_data.is_sync, req_data.phase, req_data.size_m1))
        end
    `ifdef VX_BAR_ARRIVE_TX_ENABLE
        if (req_valid && req_data.is_event && req_data.is_arrive) begin
            `TRACE(2, ("%t: %s arrive-tx: bar_id=%0d, arrive_m1=%0d\n", $time, INSTANCE_ID, req_data.id, req_data.arrive_m1))
        end
    `endif
        if (USE_GBAR && gbar_bus_if.req_valid && gbar_bus_if.req_ready) begin
            `TRACE(2, ("%t: %s global-req: bar_id=%0d, size_m1=%0d\n",
                $time, INSTANCE_ID, gbar_bus_if.req_data.id, gbar_bus_if.req_data.size_m1))
        end
        if (USE_GBAR && gbar_bus_if.rsp_valid && gbar_rsp_ready) begin
            `TRACE(2, ("%t: %s global-rsp: bar_id=%0d\n",
                $time, INSTANCE_ID, gbar_bus_if.rsp_data.id))
        end
        if (unlock_valid_n) begin
            `TRACE(2, ("%t: %s unlock: mask=%b\n",
                $time, INSTANCE_ID, unlock_mask_n))
        end
    end
`endif

endmodule
