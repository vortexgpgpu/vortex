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

module VX_dxa_core import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_REQS = 1,
    parameter GMEM_OUT_PORTS = 1
) (
    input wire clk,
    input wire reset,
`ifdef PERF_ENABLE
    output dxa_perf_t dxa_perf,
`endif
    VX_dcr_bus_if.slave dcr_bus_if,
    VX_dxa_req_bus_if.slave req_bus_if[NUM_REQS],
    VX_mem_bus_if.master gmem_bus_if[GMEM_OUT_PORTS],
    VX_mem_bus_if.master smem_bus_if[1],
    output wire busy
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // ================================================================
    // Descriptor table (single read port, driven by dispatch queue)
    // ================================================================
    wire [DXA_DESC_SLOT_W-1:0] desc_read_addr;
    dxa_desc_t desc_read_data;

    VX_dxa_desc_table desc_table (
        .clk        (clk),
        .reset      (reset),
        .dcr_bus_if (dcr_bus_if),
        .read_addr  (desc_read_addr),
        .read_desc  (desc_read_data)
    );

    // ================================================================
    // Request path: sockets → arb(N:1) → queue → dispatch(1:N) → workers
    // ================================================================
    localparam REQ_DATAW = $bits(dxa_req_data_t);

    VX_dxa_req_bus_if arb_out_bus_if[1]();

    VX_dxa_req_arb #(
        .NUM_INPUTS  (NUM_REQS),
        .NUM_OUTPUTS (1),
        // Register the arbitration output whenever it actually arbitrates
        // (>1 input). 1:1 stays a passthrough (no area/latency cost).
        .OUT_BUF     ((NUM_REQS > 1) ? 3 : 0)
    ) req_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (req_bus_if),
        .bus_out_if (arb_out_bus_if)
    );

    VX_dxa_req_bus_if queue_out_bus_if[1]();

    VX_elastic_buffer #(
        .DATAW  (REQ_DATAW),
        .SIZE   (`VX_CFG_DXA_QUEUE_SIZE),
        // LUTRAM=0: the wide-shallow queue is BRAM-eligible, moving it off the
        // LUT pool onto an (abundant) BRAM tile.
        .LUTRAM (0)
    ) req_queue (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (arb_out_bus_if[0].req_valid),
        .ready_in  (arb_out_bus_if[0].req_ready),
        .data_in   (arb_out_bus_if[0].req_data),
        .valid_out (queue_out_bus_if[0].req_valid),
        .ready_out (queue_out_bus_if[0].req_ready),
        .data_out  (queue_out_bus_if[0].req_data)
    );

    // Read desc_table using the queued request's desc_slot. desc_store is now
    // a registered-read BRAM (OUT_REG=1), so desc_read_data lands one cycle
    // after desc_read_addr. A 1-deep fetch register absorbs that latency: the
    // queue head's slot drives the address combinationally; the next cycle the
    // captured request and its descriptor are presented together to dispatch.
    // DXA launches are infrequent (one per multi-hundred-cycle transfer), so
    // the extra launch cycle is throughput-irrelevant.
    assign desc_read_addr = DXA_DESC_SLOT_W'(queue_out_bus_if[0].req_data.meta[DXA_DESC_SLOT_W-1:0]);

    // Bundle request + descriptor into dispatch input
    VX_dxa_worker_req_if dispatch_in_if[1]();

    // desc_store is a registered-read BRAM: desc_read_data lags desc_read_addr
    // by one cycle. A 2-state fetch FSM waits that cycle, and crucially holds
    // the queue head (so desc_read_addr — and therefore desc_read_data — stays
    // stable) until dispatch consumes. The queue is popped only on consume, so
    // a request and its descriptor are always presented in alignment, even when
    // dispatch back-pressures during streamed back-to-back transfers. Launch
    // latency is +1 cycle, negligible against a multi-hundred-cycle drain.
    localparam FETCH_IDLE = 1'b0, FETCH_PRESENT = 1'b1;
    reg fetch_state_r;

    // Pop only when presenting AND dispatch accepts; the head (hence the read
    // address) stays put through IDLE→PRESENT and across any dispatch stall.
    assign queue_out_bus_if[0].req_ready =
        (fetch_state_r == FETCH_PRESENT) && dispatch_in_if[0].ready;

    always @(posedge clk) begin
        if (reset) begin
            fetch_state_r <= FETCH_IDLE;
        end else begin
            case (fetch_state_r)
                FETCH_IDLE:    if (queue_out_bus_if[0].req_valid) fetch_state_r <= FETCH_PRESENT;
                FETCH_PRESENT: if (dispatch_in_if[0].ready)       fetch_state_r <= FETCH_IDLE;
            endcase
        end
    end

    assign dispatch_in_if[0].valid     = (fetch_state_r == FETCH_PRESENT);
    assign dispatch_in_if[0].req_data  = queue_out_bus_if[0].req_data;
    assign dispatch_in_if[0].desc_data = desc_read_data;

    VX_dxa_worker_req_if worker_req_if[`VX_CFG_NUM_DXA_CORES]();
    wire [`VX_CFG_NUM_DXA_CORES-1:0] worker_xfer_idle;

    VX_dxa_dispatch #(
        .NUM_INPUTS  (1),
        .NUM_OUTPUTS (`VX_CFG_NUM_DXA_CORES)
    ) issue_dispatch (
        .clk       (clk),
        .reset     (reset),
        .req_in    (dispatch_in_if),
        .prefer    (worker_xfer_idle),
        .req_out   (worker_req_if)
    );

    // ================================================================
    // Workers
    // ================================================================
    localparam GMEM_ARB_SEL_BITS = arb_sel_bits(`VX_CFG_NUM_DXA_CORES, GMEM_OUT_PORTS);
    localparam WORKER_GMEM_TAG_WIDTH = SOCKET_MEM_TAG_WIDTH - GMEM_ARB_SEL_BITS;

    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
        .TAG_WIDTH (WORKER_GMEM_TAG_WIDTH)
    ) worker_gmem_bus_if[`VX_CFG_NUM_DXA_CORES]();

    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) worker_smem_bus_if[`VX_CFG_NUM_DXA_CORES]();
    wire [`VX_CFG_NUM_DXA_CORES-1:0] worker_smem_head;

`ifdef PERF_ENABLE
    dxa_perf_t worker_dxa_perf [`VX_CFG_NUM_DXA_CORES];
`endif

    for (genvar i = 0; i < `VX_CFG_NUM_DXA_CORES; ++i) begin : g_workers
        VX_dxa_worker #(
            .INSTANCE_ID(`SFORMATF(("%s-worker%0d", INSTANCE_ID, i))),
            .GMEM_TAG_WIDTH (WORKER_GMEM_TAG_WIDTH),
            // Row packing arbitrates registered beats: each worker buffers its
            // own writes, so its drain sees a registered ready.
            .SMEM_OUT_BUF   ((DXA_LMEM_PARTS > 1) ? 3 : 0)
        ) worker (
            .clk            (clk),
            .reset          (reset),
        `ifdef PERF_ENABLE
            .dxa_perf       (worker_dxa_perf[i]),
        `endif
            .req_if         (worker_req_if[i]),
            .xfer_idle      (worker_xfer_idle[i]),
            .gmem_bus_if    (worker_gmem_bus_if[i]),
            .smem_bus_if    (worker_smem_bus_if[i]),
            .smem_head      (worker_smem_head[i])
        );
    end

    // ================================================================
    // Output arbitration
    // ================================================================
`ifdef SOCKET_UNIT_MMU_ENABLE
    localparam GMEM_OUT_REG = 1;
`else
    localparam GMEM_OUT_REG = 0;
`endif
    if (GMEM_OUT_PORTS == 1) begin : g_gmem_arb
        VX_mem_bus_arb #(
            .NUM_INPUTS  (`VX_CFG_NUM_DXA_CORES),
            .NUM_OUTPUTS (1),
            .DATA_SIZE   (`VX_CFG_L2_WORD_SIZE),
            .TAG_WIDTH   (WORKER_GMEM_TAG_WIDTH),
            .ARBITER     ("R"),
            // Registered whenever its consumer needs a flop to start from: the
            // arbiter's merge, or the unit MMU's TLB lookup under VM.
            .REQ_OUT_BUF (((`VX_CFG_NUM_DXA_CORES > 1) || GMEM_OUT_REG) ? 3 : 0)
        ) gmem_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (worker_gmem_bus_if),
            .bus_out_if (gmem_bus_if)
        );
    end else begin : g_gmem_ports
        // Port p serves workers p, p + GMEM_OUT_PORTS, ... with an arbiter of
        // its own, so the ports move independently (an N:P stream arbiter
        // grants one group of workers across all its outputs per cycle) and a
        // dispatch that fills the lowest idle workers first uses every port.
        `STATIC_ASSERT((GMEM_OUT_PORTS <= `VX_CFG_NUM_DXA_CORES),
            ("invalid parameter: DXA_MEM_PORTS=%0d leaves a port without a worker (NUM_DXA_CORES=%0d)", GMEM_OUT_PORTS, `VX_CFG_NUM_DXA_CORES))
        for (genvar p = 0; p < GMEM_OUT_PORTS; ++p) begin : g_port
            localparam SIZE = (`VX_CFG_NUM_DXA_CORES - p + GMEM_OUT_PORTS - 1) / GMEM_OUT_PORTS;
            localparam PORT_TAG_WIDTH = WORKER_GMEM_TAG_WIDTH + arb_sel_bits(SIZE, 1);

            VX_mem_bus_if #(
                .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH (WORKER_GMEM_TAG_WIDTH)
            ) slice_bus_if[SIZE]();

            for (genvar j = 0; j < SIZE; ++j) begin : g_slice
                VX_mem_bus_connect worker_connect (
                    .bus_in_if(worker_gmem_bus_if[p + j * GMEM_OUT_PORTS]),
                    .bus_out_if(slice_bus_if[j])
                );
            end

            VX_mem_bus_if #(
                .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH (PORT_TAG_WIDTH)
            ) port_bus_if[1]();

            VX_mem_bus_arb #(
                .NUM_INPUTS  (SIZE),
                .NUM_OUTPUTS (1),
                .DATA_SIZE   (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH   (WORKER_GMEM_TAG_WIDTH),
                .ARBITER     ("R"),
                .REQ_OUT_BUF (((SIZE > 1) || GMEM_OUT_REG) ? 3 : 0)
            ) gmem_arb (
                .clk        (clk),
                .reset      (reset),
                .bus_in_if  (slice_bus_if),
                .bus_out_if (port_bus_if)
            );

            VX_mem_bus_connect port_connect (
                .bus_in_if(port_bus_if[0]),
                .bus_out_if(gmem_bus_if[p])
            );
        end
    end

    // Register the SMEM write request at the DXA boundary: the tiled
    // dest-address is a deep cone whose sink is the far-away core LMEM BRAM,
    // so terminate it at a local flop to keep placement compact and isolate
    // the long DXA→core route into its own cycle.
    if (DXA_LMEM_PARTS > 1) begin : g_lmem_row_arb
        VX_dxa_lmem_arb #(
            .NUM_INPUTS  (`VX_CFG_NUM_DXA_CORES),
            .PARTS       (DXA_LMEM_PARTS),
            .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
            .ADDR_WIDTH  (DXA_LMEM_ADDR_W),
            .TAG_WIDTH   (DXA_LMEM_TAG_W),
            .TAG_SEL_IDX (DXA_LMEM_TAG_W - UUID_WIDTH),
            .DONE_WIDTH  (DXA_LMEM_DONE_W),
            .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
            .REQ_OUT_BUF (3)
        ) lmem_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (worker_smem_bus_if),
            .head_in    (worker_smem_head),
            .bus_out_if (smem_bus_if)
        );
    end else begin : g_lmem_arb
        `UNUSED_VAR (worker_smem_head)
        VX_mem_bus_arb #(
            .NUM_INPUTS  (`VX_CFG_NUM_DXA_CORES),
            .NUM_OUTPUTS (1),
            .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
            .TAG_WIDTH   (DXA_LMEM_TAG_W),
            .TAG_SEL_IDX (DXA_LMEM_TAG_W - UUID_WIDTH),
            .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
            .ADDR_WIDTH  (DXA_LMEM_ADDR_W),
            .ARBITER     ("R"),
            .REQ_OUT_BUF (3)
        ) lmem_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (worker_smem_bus_if),
            .bus_out_if (smem_bus_if)
        );
    end

    // ================================================================
    // Busy / perf
    // ================================================================
    wire [NUM_REQS-1:0] req_bus_valid;
    for (genvar i = 0; i < NUM_REQS; ++i) begin : g_req_valid
        assign req_bus_valid[i] = req_bus_if[i].req_valid;
    end

    wire [`VX_CFG_NUM_DXA_CORES-1:0] worker_idle;
    for (genvar i = 0; i < `VX_CFG_NUM_DXA_CORES; ++i) begin : g_worker_idle
        assign worker_idle[i] = worker_req_if[i].ready;
    end

    reg dxa_busy_r;
    always @(posedge clk) begin
        if (reset)
            dxa_busy_r <= 1'b0;
        else
            dxa_busy_r <= dcr_bus_if.req_valid | (|req_bus_valid) | ~(&worker_idle);
    end
    assign busy = dxa_busy_r | dcr_bus_if.req_valid | (|req_bus_valid);

`ifdef PERF_ENABLE
    always_comb begin
        dxa_perf = '0;
        for (int w = 0; w < `VX_CFG_NUM_DXA_CORES; ++w) begin
            dxa_perf.transfers   += worker_dxa_perf[w].transfers;
            dxa_perf.gmem_reads  += worker_dxa_perf[w].gmem_reads;
            dxa_perf.gmem_dedup  += worker_dxa_perf[w].gmem_dedup;
            dxa_perf.lmem_writes += worker_dxa_perf[w].lmem_writes;
            dxa_perf.gmem_latency += worker_dxa_perf[w].gmem_latency;
            dxa_perf.noslot_stalls += worker_dxa_perf[w].noslot_stalls;
            dxa_perf.active       += worker_dxa_perf[w].active;
            dxa_perf.port_stalls  += worker_dxa_perf[w].port_stalls;
            dxa_perf.drain_stalls += worker_dxa_perf[w].drain_stalls;
            dxa_perf.outstanding  += worker_dxa_perf[w].outstanding;
        end
    end
`endif

`ifdef DBG_TRACE_DXA
    // Interface-array indexing must be elaboration-time constant; use a
    // genvar loop instead of an integer loop.
    for (genvar w = 0; w < `VX_CFG_NUM_DXA_CORES; ++w) begin : g_trace_worker
        always @(posedge clk) begin
            if (~reset && worker_req_if[w].valid) begin
                `TRACE(1, ("%t: %s dispatch-issue: worker=%0d, core=%0d, wid=%0d, meta=0x%0h\n",
                    $time, INSTANCE_ID, w,
                    worker_req_if[w].req_data.core_id,
                    worker_req_if[w].req_data.wid,
                    worker_req_if[w].req_data.meta))
            end
        end
    end
`endif

endmodule
