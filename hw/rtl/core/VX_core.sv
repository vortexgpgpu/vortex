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

`ifdef VX_CFG_EXT_F_ENABLE
`include "VX_fpu_define.vh"
`endif

module VX_core import VX_gpu_pkg::*, VX_tlb_pkg::*;
`ifdef VX_CFG_EXT_TCU_ENABLE
import VX_tcu_pkg::*;
`endif
#(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    // Clock
    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] core_id,

`ifdef PERF_ENABLE
    input sysmem_perf_t     sysmem_perf,
`endif

    VX_dcr_bus_if.slave     dcr_bus_if,

    VX_mem_bus_if.master    dcache_bus_if [DCACHE_NUM_REQS],

    VX_mem_bus_if.master    icache_bus_if [ICACHE_NUM_REQS],

    // Per LSU block (with VM, for the whole core in every bit): none of the
    // block's requests is held on its way to the dcache, in this core's dMMU
    // lanes or on the link, and none of its stores in a shared dcache's input
    // arbiters.
    input wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] dcache_path_drained,
    // Per LSU block: none of the block's stores is in a dcache port's request
    // stage short of its bank.
    input wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] dcache_staged_drained,

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if.master dxa_req_bus_if,
    VX_mem_bus_if.slave     dxa_lmem_bus_if,
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if.master    tex_bus_if,
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if.master    rtu_bus_if,
`endif

`ifdef EXT_GFX_ANY_ENABLE
    VX_dcr_flush_if.master  cluster_flush_if,
`endif

    // KMU bus
    VX_kmu_bus_if.slave     kmu_bus_if,

    // Global barrier
    VX_gbar_bus_if.master   gbar_bus_if,

`ifdef VX_CFG_CLOCK_GATING_ENABLE
    // Registered: the core has work that none of its ports shows (busy, an
    // LSU block's memory path, a DCR flush); the parent's clock gate stays open.
    output wire             cg_busy,
`endif

    // Status: the core's own busy, and each LSU block's memory path busy
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_busy,
    output wire             busy
);
    // the warp-group lane ops and the tensor core's block shape assume it
    `STATIC_ASSERT (`IS_POW2(`VX_CFG_NUM_THREADS), ("VX_CFG_NUM_THREADS must be a power of two"))

    VX_warp_shared_if   warp_shared_if[`VX_CFG_NUM_SFU_BLOCKS]();

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_txbar_bus_if     dxa_txbar_bus_if();
`endif
`ifdef VX_CFG_TCU_WGMMA_ENABLE
`ifdef TCU_WARP_WGMMA_ENABLE
    VX_txbar_bus_if     tcu_block_txbar_bus_if[`VX_CFG_NUM_TCU_BLOCKS]();
`endif

    // The barrier unit's posted updates: with DXA its completions, first, then
    // the WG_COMMIT or tc.commit arrivals. The DXA completion queue does not wait, so it
    // has fixed priority; a TCU block holds its commits while its arrivals wait.
    // With UMMA the output is registered: a tc.commit arrival is computed from
    // the engine's step counters, and the barrier store's read address is
    // selected from it. A WG_COMMIT arrives registered from VX_tcu_shared.
    localparam TXBAR_TCU_IDX = `VX_CFG_EXT_DXA_ENABLED;
    VX_txbar_bus_if     txbar_bus_in_if[TXBAR_TCU_IDX + 1]();
    VX_txbar_bus_if     txbar_bus_if();

`ifdef VX_CFG_EXT_DXA_ENABLE
    assign txbar_bus_in_if[0].valid = dxa_txbar_bus_if.valid;
    assign txbar_bus_in_if[0].data  = dxa_txbar_bus_if.data;
    assign dxa_txbar_bus_if.ready   = txbar_bus_in_if[0].ready;
`endif

    VX_txbar_arb #(
        .NUM_REQS (TXBAR_TCU_IDX + 1),
        .ARBITER  ("P"),
        .OUT_BUF  (`VX_CFG_TCU_UMMA_ENABLED ? 3 : 0)
    ) txbar_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (txbar_bus_in_if),
        .bus_out_if (txbar_bus_if)
    );
`endif

    // the LSU blocks' memory paths
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_sched_empty;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_path_empty;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lmem_store_empty;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_sched_sent;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0] lsu_store_empty;
    if (`VX_CFG_LMEM_ENABLED && `VX_CFG_LMEM_WR_ROW_ENABLED && (`VX_CFG_NUM_LSU_BLOCKS > 1)) begin : g_row_drain
        assign lsu_store_empty = lsu_path_empty & lmem_store_empty;
    end else begin : g_shared_drain
        assign lsu_store_empty = lsu_path_empty;
        `UNUSED_VAR (lmem_store_empty)
    end
`ifdef VX_CFG_LMEM_ENABLE
    VX_lsu_mem_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) lsu_lmem_if[`VX_CFG_NUM_LSU_BLOCKS]();
`else
    assign lmem_store_empty = '1;
`endif
    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_WORD_SIZE),
        .TAG_WIDTH (DCACHE_TAG_WIDTH)
    ) lsu_dcache_bus_if[DCACHE_NUM_REQS]();
`ifdef PERF_ENABLE
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rd_req_fire;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_wr_req_fire;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_perf_rsp_fire;
    wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][PERF_CTR_BITS-1:0] lsu_coalescer_misses;
`endif

    // frontend-slice icache ports, tagged with the flush arbiter's select bit (the
    // LSB): each slice's L0 misses, or with the L0 off its fetch requests
    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH (ICACHE_L0_TAG_WIDTH)
    ) slice_icache_if[`VX_CFG_FETCH_WIDTH]();

    // the icache's ports; port 0 also carries the injected flush
    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH (ICACHE_L1_TAG_WIDTH)
    ) fetch_icache_if[ICACHE_NUM_REQS]();

    if (ICACHE_NUM_REQS == `VX_CFG_FETCH_WIDTH) begin : g_icache_slices
        for (genvar i = 0; i < ICACHE_NUM_REQS; ++i) begin : g_ports
            VX_mem_bus_connect icache_slice_connect (
                .bus_in_if  (slice_icache_if[i]),
                .bus_out_if (fetch_icache_if[i])
            );
        end
    end else begin : g_icache_arb
        // The slices' L0 fills share one port, round-robin; the slice's index
        // goes in the tag above the flush select bit.
        VX_mem_bus_arb #(
            .NUM_INPUTS  (`VX_CFG_FETCH_WIDTH),
            .NUM_OUTPUTS (ICACHE_NUM_REQS),
            .DATA_SIZE   (ICACHE_WORD_SIZE),
            .TAG_WIDTH   (ICACHE_SLICE_TAG_WIDTH),
            .TAG_SEL_IDX (1),
            .ARBITER     ("R"),
            .REQ_OUT_BUF (0),
            .RSP_OUT_BUF (0)
        ) icache_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (slice_icache_if),
            .bus_out_if (fetch_icache_if)
        );
    end

`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam TCU_LMEM_BANK_ADDR_W = `VX_CFG_LMEM_LOG_SIZE - `CLOG2(LSU_WORD_SIZE) - `CLOG2(`VX_CFG_LMEM_NUM_BANKS);
    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE),
        .TAG_WIDTH  (TCU_LMEM_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (TCU_LMEM_BANK_ADDR_W)
    ) tcu_lmem_if();
`endif

`ifdef PERF_ENABLE
    lmem_perf_t lmem_perf;
    coalescer_perf_t coalescer_perf;
    pipeline_perf_t pipeline_perf;
`ifdef VX_CFG_EXT_TCU_ENABLE
    tcu_perf_t tcu_perf;
    assign pipeline_perf.tcu = tcu_perf;
`endif
    sysmem_perf_t sysmem_perf_tmp;
    always @(*) begin
        sysmem_perf_tmp = sysmem_perf;
        sysmem_perf_tmp.lmem = lmem_perf;
        sysmem_perf_tmp.coalescer = coalescer_perf;
    end
`endif

    VX_dcr_csr_if dcr_csr_if();

    // One DCR flush request invalidates both L1s: a kernel re-loaded at the same
    // address must not execute stale icache lines.
    VX_dcr_flush_if dcr_flush_if();
    VX_dcr_flush_if dcr_flush_dcache_if();
    VX_dcr_flush_if dcr_flush_icache_if();
    fence_op_t dcr_flush_op;

    // the in-core global-store path is empty
    wire mem_unit_empty = (& lsu_store_empty);
    wire mem_unit_busy;

    // A barrier fences this core's data requests on their way to the dcache:
    // none waits at the dMMU input, none is in this core's dMMU lanes or on the
    // link. Fetches order no data and other cores' requests belong to their own
    // barriers. Release: the path drains; the dMMU and the link drain without
    // this core, and the barrier's warp issues nothing while it waits; a lane
    // counts only its own requests in the shared miss station.
    // Stress: vm:* with 2 cores per socket (barrier kernels beside traffic).
    // Even without translation or a link, the per-lane arbiters in front of a
    // shared dcache, or of its bypass when there is none, can hold a store
    // past another lane's post-barrier load. Those arbiters drain without
    // this core: the cache takes each lane's head whatever the barrier does,
    // and the round-robin reaches this core's store. A dcache with more than
    // four ports takes a store into a port's request stage, where a later
    // request on another port can still reach the bank first; the store
    // leaves the stage whatever the barrier does.
    // With VM the barrier waits for the whole core: none of its requests at
    // its dcache ports, and its path drained, registered, set only for a
    // cycle in which the path was idle and accepted none of this core's
    // requests. Other warps of this core can delay the release for as long as
    // they keep sending.
    // Otherwise it waits for its warp's LSU blocks only, as it does for the
    // LSU's own drain, which is as before. At the ports, in a shared dcache's
    // input arbiters and in the port stages it waits for their stores only.
    // A link reports a block idle only when it holds none of the block's
    // requests and responses, loads included; those loads await their
    // responses, for which the LSU's own drain already waits unless the
    // warp-scope option is on. Its waiting bit is a store of the block valid
    // at a port that takes it straight from the LSU, whose requests behind it
    // are still in the LSU (its drain covers them), or a store in the flush
    // injector's buffer in front of a port, counted from the LSU's handshake
    // to the port's. The LSU's store drain covers the handshake's own cycle,
    // so the count's registered input is not early. The status is registered,
    // set only for a cycle in which the block's link was idle, its arbiters
    // and stages held none of its stores and none of them was valid at its
    // ports, so it covers the store that left a port in that cycle and that
    // the counts see a cycle later. A store not taken stays a valid store.
    // Requests of other blocks never delay it. The two bits go to the slices
    // uncombined, as the LSU blocks' do.
    localparam BAR_VM     = (`VX_CFG_VM_ENABLED != 0);
    localparam BAR_PATH   = (`VX_CFG_L1_LINK_LATENCY != 0) || (`VX_CFG_SOCKET_SIZE > `UP(`VX_CFG_NUM_DCACHES));
    localparam BAR_STAGED = (`VX_CFG_NUM_DCACHES > 0) && (DCACHE_NUM_REQS > 4);
    wire core_req_idle;
    wire core_path_fenced;
    if (BAR_VM) begin : g_bar_core
        wire [DCACHE_NUM_REQS-1:0] dcache_req_waiting;
        wire [DCACHE_NUM_REQS-1:0] dcache_req_fire;
        for (genvar i = 0; i < DCACHE_NUM_REQS; ++i) begin : g_dcache_req_waiting
            assign dcache_req_waiting[i] = dcache_bus_if[i].req_valid;
            assign dcache_req_fire[i]    = dcache_bus_if[i].req_valid && dcache_bus_if[i].req_ready;
        end
        reg dcache_path_fenced;
        always @(posedge clk) begin
            if (reset) begin
                dcache_path_fenced <= 1'b1;
            end else begin
                dcache_path_fenced <= dcache_path_drained[0] && ~(| dcache_req_fire);
            end
        end
        assign core_req_idle    = ~(| dcache_req_waiting);
        assign core_path_fenced = dcache_path_fenced;
    end else begin : g_bar_nocore
        assign core_req_idle    = 1'b1;
        assign core_path_fenced = 1'b1;
    end

    wire [MMU_EMPTY_W-1:0] mmu_empty;
    if ((!BAR_VM && BAR_PATH) || BAR_STAGED) begin : g_bar_block
        localparam BLOCK_PORTS = DCACHE_NUM_REQS / `VX_CFG_NUM_LSU_BLOCKS;
        `STATIC_ASSERT(BLOCK_PORTS * `VX_CFG_NUM_LSU_BLOCKS == DCACHE_NUM_REQS, ("invalid parameter: DCACHE_NUM_REQS=%0d", DCACHE_NUM_REQS))
        // the lanes with a flush injector's buffer in front of the port
        localparam FLUSH_LANES = (`VX_CFG_SOCKET_SIZE == `VX_CFG_NUM_DCACHES) ? 1 : DCACHE_NUM_REQS;
        wire [DCACHE_NUM_REQS-1:0] dcache_store_valid;
        wire [DCACHE_NUM_REQS-1:0] dcache_store_queued;
        for (genvar i = 0; i < DCACHE_NUM_REQS; ++i) begin : g_dcache_req_valid
            assign dcache_store_valid[i] = dcache_bus_if[i].req_valid && dcache_bus_if[i].req_data.rw;
            // the fence reads a store's valid for its fire: a request not
            // taken stays valid, and stays a store
            `ASSERT_STALL_HOLD(dcache_bus_if[i].req_valid, dcache_bus_if[i].req_ready, dcache_bus_if[i].req_data.rw)
            if (BAR_VM) begin : g_core
                // the whole core's waiting bit covers every request at the ports
                assign dcache_store_queued[i] = 1'b0;
            end else if (i < FLUSH_LANES) begin : g_buffered
                wire buf_store_empty;
                VX_mem_req_pending #(
                    .NUM_INPUTS  (1),
                    .NUM_OUTPUTS (1)
                ) buf_store_pending (
                    .clk      (clk),
                    .reset    (reset),
                    .in_fire  (lsu_dcache_bus_if[i].req_valid && lsu_dcache_bus_if[i].req_ready && lsu_dcache_bus_if[i].req_data.rw),
                    .out_fire (dcache_store_valid[i] && dcache_bus_if[i].req_ready),
                    .empty    (buf_store_empty)
                );
                assign dcache_store_queued[i] = ~buf_store_empty;
            end else begin : g_direct
                assign dcache_store_queued[i] = dcache_store_valid[i];
            end
        end
        for (genvar b = 0; b < `VX_CFG_NUM_LSU_BLOCKS; ++b) begin : g_block
            wire dcache_req_waiting   = (| dcache_store_queued[b * BLOCK_PORTS +: BLOCK_PORTS]);
            wire dcache_store_waiting = (| dcache_store_valid[b * BLOCK_PORTS +: BLOCK_PORTS]);
            wire block_drained = (BAR_VM || !BAR_PATH || dcache_path_drained[b])
                              && (!BAR_STAGED || dcache_staged_drained[b]);
            reg dcache_block_fenced;
            always @(posedge clk) begin
                if (reset) begin
                    dcache_block_fenced <= 1'b1;
                end else begin
                    dcache_block_fenced <= block_drained && ~dcache_store_waiting;
                end
            end
            assign mmu_empty[2 * b +: 2] = {core_req_idle && ~dcache_req_waiting, core_path_fenced && dcache_block_fenced};
        end
    end else begin : g_bar_unblocked
        `UNUSED_VAR (dcache_staged_drained)
        for (genvar b = 0; b < `VX_CFG_NUM_LSU_BLOCKS; ++b) begin : g_block
            assign mmu_empty[2 * b +: 2] = {core_req_idle, core_path_fenced};
        end
    end


    // Stores are ack-less and lag warp exit, so the dcache flush waits until every
    // store of this core has reached L1.
    wire store_drained = (&lsu_sched_empty) && mem_unit_empty;
    // Past the core a store may still be parked on a TLB miss in this core's
    // dMMU lanes (VM) or crossing the link to the dcache, where a flush token on
    // another lane would overtake it: the flush also waits for those lanes. The
    // request is level-held and the token's own trip clears the lanes' idle, so
    // the start is latched until the flush request drops.
    if ((`VX_CFG_VM_ENABLED != 0) || (`VX_CFG_L1_LINK_LATENCY != 0)) begin : g_flush_path
        reg dcache_flush_go_r;
        always @(posedge clk) begin
            if (reset || ~dcr_flush_if.req) begin
                dcache_flush_go_r <= 1'b0;
            end else if (store_drained && (& dcache_path_drained) && (& dcache_staged_drained)) begin
                dcache_flush_go_r <= 1'b1;
            end
        end
        assign dcr_flush_dcache_if.req = dcr_flush_if.req
                                      && ((store_drained && (& dcache_path_drained) && (& dcache_staged_drained)) || dcache_flush_go_r);
    end else begin : g_flush_direct
        `UNUSED_VAR ({dcache_path_drained, dcache_staged_drained})
        assign dcr_flush_dcache_if.req = dcr_flush_if.req && store_drained;
    end
    // Only the dcache flush walks the shared levels (the icache does not
    // forward its flush), so the icache flushes alongside it.
    assign dcr_flush_icache_if.req = dcr_flush_if.req;
    // Each flush holds done until its req drops, so the dones AND into the combined
    // completion (with the cluster graphics caches when present).
`ifdef EXT_GFX_ANY_ENABLE
    assign cluster_flush_if.req  = dcr_flush_if.req;
    assign dcr_flush_if.done = dcr_flush_dcache_if.done & dcr_flush_icache_if.done & cluster_flush_if.done;
`else
    assign dcr_flush_if.done = dcr_flush_dcache_if.done & dcr_flush_icache_if.done;
`endif

    VX_dcr_data #(
        .INSTANCE_ID (`SFORMATF(("%s-dcr_data", INSTANCE_ID)))
    ) dcr_data (
        .clk        (clk),
        .reset      (reset),
        .core_id    (core_id),
        .dcr_bus_if (dcr_bus_if),
        .dcr_csr_if (dcr_csr_if),
        .dcr_flush_if(dcr_flush_if),
        .flush_op   (dcr_flush_op)
    );

    wire sched_busy;
    wire [PERF_CTR_BITS-1:0] sched_cycles;
    wire [PERF_CTR_BITS-1:0] sched_instret;

    VX_csr_mpm #(
        .INSTANCE_ID (`SFORMATF(("%s-mpm", INSTANCE_ID)))
    ) csr_mpm (
    `ifdef PERF_ENABLE
        .sysmem_perf   (sysmem_perf_tmp),
        .pipeline_perf (pipeline_perf),
    `endif
        .cycles        (sched_cycles),
        .instret       (sched_instret),
        .dcr_csr_if    (dcr_csr_if)
    );

    `SCOPE_IO_SWITCH (3);

`ifdef VX_CFG_ICACHE_L0_ENABLE
    // The frontend slices' L0s share one icache port, round-robin; the slice's
    // index goes in the tag above the flush select bit.
    VX_mem_bus_arb #(
        .NUM_INPUTS  (`VX_CFG_FETCH_WIDTH),
        .NUM_OUTPUTS (ICACHE_NUM_REQS),
        .DATA_SIZE   (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH   (ICACHE_L0_TAG_WIDTH),
        .TAG_SEL_IDX (1),
        .ARBITER     ("R"),
        .REQ_OUT_BUF (0),
        .RSP_OUT_BUF (0)
    ) icache_l0_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (slice_icache_if),
        .bus_out_if (fetch_icache_if)
    );
`else
    for (genvar f = 0; f < `VX_CFG_FETCH_WIDTH; ++f) begin : g_icache_slices
        assign fetch_icache_if[f].req_valid = slice_icache_if[f].req_valid;
        assign fetch_icache_if[f].req_data  = slice_icache_if[f].req_data;
        assign slice_icache_if[f].req_ready = fetch_icache_if[f].req_ready;
        assign slice_icache_if[f].rsp_valid = fetch_icache_if[f].rsp_valid;
        assign slice_icache_if[f].rsp_data  = fetch_icache_if[f].rsp_data;
        assign fetch_icache_if[f].rsp_ready = slice_icache_if[f].rsp_ready;
    end
`endif

    // Port 0 injects the cache flush into its request stream; the cache flushes
    // every bank. The merged request leaves the core registered. The response
    // goes to the frontend slice as the cache returns it, and the slice drops the
    // flush's own (select bit set), so no logic lies between the cache's response
    // register and the slice. The injector observes the response for its done.
    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH (ICACHE_L1_TAG_WIDTH-1)
    ) flush_core_if();

    assign flush_core_if.req_valid       = fetch_icache_if[0].req_valid;
    assign flush_core_if.req_data.rw     = fetch_icache_if[0].req_data.rw;
    assign flush_core_if.req_data.addr   = fetch_icache_if[0].req_data.addr;
    assign flush_core_if.req_data.data   = fetch_icache_if[0].req_data.data;
    assign flush_core_if.req_data.byteen = fetch_icache_if[0].req_data.byteen;
    assign flush_core_if.req_data.attr   = fetch_icache_if[0].req_data.attr;
    assign flush_core_if.req_data.tag    = fetch_icache_if[0].req_data.tag[ICACHE_L1_TAG_WIDTH-1:1];
    assign fetch_icache_if[0].req_ready  = flush_core_if.req_ready;
    `UNUSED_VAR (fetch_icache_if[0].req_data.tag[0])

    assign fetch_icache_if[0].rsp_valid  = icache_bus_if[0].rsp_valid;
    assign fetch_icache_if[0].rsp_data   = icache_bus_if[0].rsp_data;
    assign flush_core_if.rsp_ready       = fetch_icache_if[0].rsp_ready;
    `UNUSED_VAR (flush_core_if.rsp_valid)
    `UNUSED_VAR (flush_core_if.rsp_data)

    VX_dcr_flush #(
        .WORD_SIZE   (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH   (ICACHE_L1_TAG_WIDTH-1),
        .REQ_OUT_BUF (3)
    ) icache_dcr_flush (
        .clk          (clk),
        .reset        (reset),
        .dcr_flush_if (dcr_flush_icache_if),
        .flush_op     (dcr_flush_op),
        .core_bus_if  (flush_core_if),
        .cache_bus_if (icache_bus_if[0])
    );

    // The other ports carry their frontend slice's registered requests, whose
    // select bit is clear; a response's is cleared as a constant, so the slice's
    // flush check folds away.
    for (genvar i = 1; i < ICACHE_NUM_REQS; ++i) begin : g_icache_ports
        assign icache_bus_if[i].req_valid       = fetch_icache_if[i].req_valid;
        assign icache_bus_if[i].req_data        = fetch_icache_if[i].req_data;
        assign fetch_icache_if[i].req_ready     = icache_bus_if[i].req_ready;

        assign fetch_icache_if[i].rsp_valid     = icache_bus_if[i].rsp_valid;
        assign fetch_icache_if[i].rsp_data.data = icache_bus_if[i].rsp_data.data;
        assign fetch_icache_if[i].rsp_data.tag  = {icache_bus_if[i].rsp_data.tag[ICACHE_L1_TAG_WIDTH-1:1], 1'b0};
        assign icache_bus_if[i].rsp_ready       = fetch_icache_if[i].rsp_ready;
        `UNUSED_VAR (icache_bus_if[i].rsp_data.tag[0])
    end

    // scheduling: the core scheduler and its per-frontend-slice interfaces

    localparam FW = `VX_CFG_FETCH_WIDTH;

    VX_slice_sched_if   slice_sched_if[FW]();
`ifdef VX_CFG_EXT_RASTER_ENABLE
    // the scheduler's side; the primitive-order merge joins its barrier unlock
    VX_slice_sched_if   sched_slice_if[FW]();
`endif

    wire [`VX_CFG_NUM_WARPS-1:0] committed_warps;
    wire [`VX_CFG_NUM_WARPS-1:0] sched_active_warps;
`ifdef VX_CFG_VM_ENABLE
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0][`VX_CFG_XLEN-1:0] sched_satp;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0] satp_wr_valid;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0][INST_SFU_BITS-1:0] satp_wr_op;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0][`VX_CFG_XLEN-1:0] satp_wr_src;
`endif
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0][`VX_CFG_XLEN-1:0] sched_mtvec;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0] mtvec_wr_valid;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0][`VX_CFG_XLEN-1:0] mtvec_wr_data;

    cta_bcast_t cta_bcast;

    VX_scheduler #(
        .INSTANCE_ID (`SFORMATF(("%s-scheduler", INSTANCE_ID)))
    ) scheduler (
        .clk            (clk),
        .reset          (reset),
        .core_id        (core_id),
    `ifdef PERF_ENABLE
        .sched_perf     (pipeline_perf.sched),
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        .slice_if       (sched_slice_if),
    `else
        .slice_if       (slice_sched_if),
    `endif
        .warp_shared_if (warp_shared_if),
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .txbar_bus_if   (txbar_bus_if),
    `elsif VX_CFG_EXT_DXA_ENABLE
        .txbar_bus_if   (dxa_txbar_bus_if),
    `endif
        .committed_warps(committed_warps),
        .cta_bcast      (cta_bcast),
        .kmu_bus_if     (kmu_bus_if),
        .gbar_bus_if    (gbar_bus_if),
        .cycles         (sched_cycles),
        .instret        (sched_instret),
        .active_warps   (sched_active_warps),
    `ifdef VX_CFG_VM_ENABLE
        .satp           (sched_satp),
        .satp_wr_valid  (satp_wr_valid),
        .satp_wr_op     (satp_wr_op),
        .satp_wr_src    (satp_wr_src),
    `endif
        .mtvec          (sched_mtvec),
        .mtvec_wr_valid (mtvec_wr_valid),
        .mtvec_wr_data  (mtvec_wr_data),
        .busy           (sched_busy)
    );

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // primitive-order merge: it watches the scheduler's launch, CTA-id and
    // warp-control ports, and admits warps through the barrier unlock
    wire [FW-1:0] forder_id_write;
    wire [FW-1:0][FETCH_WFS_W-1:0] forder_id_waddr;
    wire [`VX_CFG_NUM_SFU_BLOCKS-1:0] forder_wsh_fire;
    warp_shared_req_t [`VX_CFG_NUM_SFU_BLOCKS-1:0] forder_wsh_req;
    for (genvar b = 0; b < `VX_CFG_NUM_SFU_BLOCKS; ++b) begin : g_forder_wsh
        assign forder_wsh_fire[b] = warp_shared_if[b].req_valid && warp_shared_if[b].req_ready;
        assign forder_wsh_req[b]  = warp_shared_if[b].req_data;
    end
    wire forder_unlock_valid;
    wire [`VX_CFG_NUM_WARPS-1:0] forder_unlock_mask;

    VX_frag_order_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-frag-order", INSTANCE_ID)))
    ) frag_order_unit (
        .clk          (clk),
        .reset        (reset),
        .kmu_fire     (kmu_bus_if.valid && kmu_bus_if.ready),
        .kmu_data     (kmu_bus_if.data),
        .id_write     (forder_id_write),
        .id_waddr     (forder_id_waddr),
        .wsh_fire     (forder_wsh_fire),
        .wsh_req      (forder_wsh_req),
    `ifdef PERF_ENABLE
        .perf         (pipeline_perf.frag),
    `endif
        .unlock_valid (forder_unlock_valid),
        .unlock_mask  (forder_unlock_mask)
    );

    for (genvar p = 0; p < FW; ++p) begin : g_forder_join
        assign forder_id_write[p] = sched_slice_if[p].id_write;
        assign forder_id_waddr[p] = sched_slice_if[p].id_waddr;

        assign slice_sched_if[p].cta_fire         = sched_slice_if[p].cta_fire;
        assign slice_sched_if[p].cta_lid          = sched_slice_if[p].cta_lid;
        assign slice_sched_if[p].cta_PC           = sched_slice_if[p].cta_PC;
        assign slice_sched_if[p].cta_tmask        = sched_slice_if[p].cta_tmask;
        assign slice_sched_if[p].cta_param        = sched_slice_if[p].cta_param;
        assign slice_sched_if[p].cta_init         = sched_slice_if[p].cta_init;
        assign slice_sched_if[p].warp_write       = sched_slice_if[p].warp_write;
        assign slice_sched_if[p].warp_waddr       = sched_slice_if[p].warp_waddr;
        assign slice_sched_if[p].warp_wdata       = sched_slice_if[p].warp_wdata;
        assign slice_sched_if[p].id_write         = sched_slice_if[p].id_write;
        assign slice_sched_if[p].id_waddr         = sched_slice_if[p].id_waddr;
        assign slice_sched_if[p].id_wdata         = sched_slice_if[p].id_wdata;
        assign slice_sched_if[p].wspawn_apply     = sched_slice_if[p].wspawn_apply;
        assign slice_sched_if[p].wspawn_wmask     = sched_slice_if[p].wspawn_wmask;
        assign slice_sched_if[p].wspawn_pc        = sched_slice_if[p].wspawn_pc;
        assign slice_sched_if[p].wspawn_src       = sched_slice_if[p].wspawn_src;
        assign slice_sched_if[p].wspawn_src_lid   = sched_slice_if[p].wspawn_src_lid;
        assign slice_sched_if[p].wspawn_mscratch  = sched_slice_if[p].wspawn_mscratch;
        assign slice_sched_if[p].retire_valid     = sched_slice_if[p].retire_valid;
        assign slice_sched_if[p].retire_lid       = sched_slice_if[p].retire_lid;
        assign slice_sched_if[p].slice_ibuf_full  = sched_slice_if[p].slice_ibuf_full;
        assign slice_sched_if[p].mtvec            = sched_slice_if[p].mtvec;
    `ifdef EXT_SCHED_TIMEOUT_DUMP
        assign slice_sched_if[p].timeout_dump     = sched_slice_if[p].timeout_dump;
    `endif
        // a merge grant releases its warps the way a barrier release does
        wire [PER_FETCH_WARPS-1:0] forder_slice_mask;
        for (genvar l = 0; l < PER_FETCH_WARPS; ++l) begin : g_lw
            assign forder_slice_mask[l] = forder_unlock_mask[l * FW + p];
        end
        assign slice_sched_if[p].bar_unlock_valid = sched_slice_if[p].bar_unlock_valid || forder_unlock_valid;
        assign slice_sched_if[p].bar_unlock_mask  = (sched_slice_if[p].bar_unlock_valid ? sched_slice_if[p].bar_unlock_mask : '0)
                                                  | (forder_unlock_valid ? forder_slice_mask : '0);

        assign sched_slice_if[p].active           = slice_sched_if[p].active;
        assign sched_slice_if[p].stalled          = slice_sched_if[p].stalled;
        assign sched_slice_if[p].ibuf_full        = slice_sched_if[p].ibuf_full;
        assign sched_slice_if[p].pending_empty    = slice_sched_if[p].pending_empty;
        assign sched_slice_if[p].branch_valid     = slice_sched_if[p].branch_valid;
        assign sched_slice_if[p].divergence       = slice_sched_if[p].divergence;
        assign sched_slice_if[p].sched_valid_room = slice_sched_if[p].sched_valid_room;
        assign sched_slice_if[p].sched_valid_full = slice_sched_if[p].sched_valid_full;
        assign sched_slice_if[p].sched_fire       = slice_sched_if[p].sched_fire;
        assign sched_slice_if[p].sched_tmask      = slice_sched_if[p].sched_tmask;
    end
`endif

`ifdef PERF_ENABLE
    fetch_perf_t per_slice_fetch_perf [FW];
    `PERF_COUNTER_ADD (pipeline_perf.fetch, per_slice_fetch_perf, stalls, PERF_CTR_BITS, FW, (FW > 2))
`ifdef VX_CFG_ICACHE_L0_ENABLE
    wire [FW-1:0] per_slice_icache_req_fire;
    wire [FW-1:0] per_slice_icache_rsp_fire;
`endif
`endif

    // core-wide services, reached through one port per SFU or TCU block

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if block_dxa_req_bus_if[`VX_CFG_NUM_SFU_BLOCKS]();
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (TEX_REQ_TAG_WIDTH)
    ) block_tex_bus_if[`VX_CFG_NUM_SFU_BLOCKS]();
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (RTU_REQ_TAG_WIDTH)
    ) block_rtu_bus_if[`VX_CFG_NUM_SFU_BLOCKS]();
`endif
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    VX_execute_if #(
        .NUM_LANES (`VX_CFG_NUM_TCU_LANES)
    ) tcu_exec_if [`VX_CFG_NUM_TCU_BLOCKS] ();
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0]   tcu_bbuf_rs2_data;
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_bbuf_ready;
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0] tcu_cta_conflict;
    // each TCU block's A-buffer fill, onto the core's TCU LMEM port
    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE),
        .TAG_WIDTH  (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (TCU_LMEM_BANK_ADDR_W)
    ) tcu_abuf_lmem_if [`VX_CFG_NUM_TCU_BLOCKS] ();
`ifdef PERF_ENABLE
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][PERF_CTR_BITS-1:0] tcu_abuf_stalls;
    wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][PERF_CTR_BITS-1:0] tcu_abuf_lmem_reads;
`endif
`endif
`ifdef VX_CFG_TCU_UMMA_ENABLE
    VX_tcu_job_if       tcu_job_if [`VX_CFG_NUM_TCU_BLOCKS]();
`endif

    VX_sfu_shared #(
        .INSTANCE_ID (`SFORMATF(("%s-sfu-shared", INSTANCE_ID)))
    ) sfu_shared (
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .block_dxa_req_bus_if (block_dxa_req_bus_if),
        .dxa_req_bus_if       (dxa_req_bus_if),
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .block_tex_bus_if     (block_tex_bus_if),
        .tex_bus_if           (tex_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        .block_rtu_bus_if     (block_rtu_bus_if),
        .rtu_bus_if           (rtu_bus_if),
    `endif
        .clk                  (clk),
        .reset                (reset)
    );

`ifdef VX_CFG_EXT_TCU_ENABLE
    VX_tcu_shared #(
        .INSTANCE_ID (`SFORMATF(("%s-tcu-shared", INSTANCE_ID))),
        .BLOCK_SIZE  (`VX_CFG_NUM_TCU_BLOCKS)
    ) tcu_shared (
    `ifdef PERF_ENABLE
        .tcu_perf         (tcu_perf),
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .exec_if          (tcu_exec_if),
        .bbuf_rs2_data    (tcu_bbuf_rs2_data),
        .bbuf_ready       (tcu_bbuf_ready),
        .cta_conflict     (tcu_cta_conflict),
        .abuf_lmem_if     (tcu_abuf_lmem_if),
    `ifdef PERF_ENABLE
        .abuf_stalls      (tcu_abuf_stalls),
        .abuf_lmem_reads  (tcu_abuf_lmem_reads),
    `endif
        .tcu_lmem_if      (tcu_lmem_if),
    `endif
    `ifdef TCU_WARP_WGMMA_ENABLE
        .block_txbar_bus_if (tcu_block_txbar_bus_if),
        .txbar_bus_if     (txbar_bus_in_if[TXBAR_TCU_IDX]),
    `endif
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        .job_if           (tcu_job_if),
        .tcu_bar_if       (txbar_bus_in_if[TXBAR_TCU_IDX]),
        .cta_bcast        (cta_bcast),
    `endif
        .clk              (clk),
        .reset            (reset)
    );
`endif

    // fetch, issue, execute and commit, structured by COMPUTE_SLICES / BACKEND_SLICES

    if (COMPUTE_SLICES) begin : g_compute_slices

    `ifdef PERF_ENABLE
        issue_perf_t per_slice_issue_perf [`VX_CFG_ISSUE_WIDTH];
        `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, ibf_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
        `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, scb_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
        `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, opd_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
        for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_issue_perf_units_uses
            `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, dispatch_stalls[i], PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
            `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, dispatch_instrs[i], PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
        end
    `endif

    `ifdef SCOPE
        wire [`VX_CFG_ISSUE_WIDTH-1:0] slice_scope_bus_in, slice_scope_bus_out;
        VX_scope_switch #(
            .N (`VX_CFG_ISSUE_WIDTH)
        ) slice_scope_switch (
            .clk     (clk),
            .reset   (scope_reset_w[1]),
            .req_in  (scope_bus_in_w[1]),
            .rsp_out (scope_bus_out_w[1]),
            .req_out (slice_scope_bus_in),
            .rsp_in  (slice_scope_bus_out)
        );
    `endif
        `SCOPE_IO_UNUSED (0)
        `SCOPE_IO_UNUSED (2)

        for (genvar i = 0; i < `VX_CFG_ISSUE_WIDTH; ++i) begin : g_slices
            wire [PER_ISSUE_WARPS-1:0] committed_wis;

            VX_compute_slice #(
                .INSTANCE_ID (INSTANCE_ID),
                .SLICE_STR   (`SFORMATF(("%0d", i)))
            ) compute_slice (
            `ifdef SCOPE
                .scope_reset          (scope_reset_w[1]),
                .scope_bus_in         (slice_scope_bus_in[i]),
                .scope_bus_out        (slice_scope_bus_out[i]),
            `endif
                .clk                  (clk),
                .reset                (reset),
                .core_id              (core_id),
                .slice_id             (ISSUE_ISW_W'(i)),
            `ifdef PERF_ENABLE
                .fetch_perf           (per_slice_fetch_perf[i]),
                .issue_perf           (per_slice_issue_perf[i]),
            `endif
                .slice_sched_if       (slice_sched_if[i]),
                .icache_bus_if        (slice_icache_if[i]),
            `ifdef VX_CFG_ICACHE_L0_ENABLE
                .icache_flush         (dcr_flush_icache_if.req),
            `ifdef PERF_ENABLE
                .perf_icache_req_fire (per_slice_icache_req_fire[i]),
                .perf_icache_rsp_fire (per_slice_icache_rsp_fire[i]),
            `endif
            `endif
                .committed_wis        (committed_wis),
                .cycles               (sched_cycles),
                .instret              (sched_instret),
                .active_warps         (sched_active_warps),
                .all_lsu_sched_empty  (lsu_sched_empty),
                .all_lsu_sched_sent   (lsu_sched_sent),
                .all_lsu_store_empty  (lsu_store_empty),
                .mmu_empty            (mmu_empty),
                .cta_bcast            (cta_bcast),
            `ifdef VX_CFG_VM_ENABLE
                .satp                 (sched_satp[i]),
                .satp_wr_valid        (satp_wr_valid[i]),
                .satp_wr_op           (satp_wr_op[i]),
                .satp_wr_src          (satp_wr_src[i]),
            `endif
                .mtvec                (sched_mtvec[i]),
                .mtvec_wr_valid       (mtvec_wr_valid[i]),
                .mtvec_wr_data        (mtvec_wr_data[i]),
            `ifdef PERF_ENABLE
                .lsu_perf_rd_req_fire (lsu_perf_rd_req_fire[i]),
                .lsu_perf_wr_req_fire (lsu_perf_wr_req_fire[i]),
                .lsu_perf_rsp_fire    (lsu_perf_rsp_fire[i]),
                .lsu_coalescer_misses (lsu_coalescer_misses[i]),
            `endif
                .lsu_sched_empty      (lsu_sched_empty[i]),
                .lsu_sched_sent       (lsu_sched_sent[i]),
                .lsu_store_empty      (lsu_path_empty[i]),
                .lsu_busy             (lsu_busy[i]),
            `ifdef VX_CFG_LMEM_ENABLE
                .lmem_if              (lsu_lmem_if[i]),
            `endif
                .dcache_bus_if        (lsu_dcache_bus_if[i * DCACHE_CHANNELS +: DCACHE_CHANNELS]),
            `ifdef VX_CFG_EXT_DXA_ENABLE
                .dxa_req_bus_if       (block_dxa_req_bus_if[i]),
            `endif
            `ifdef VX_CFG_EXT_TEX_ENABLE
                .tex_bus_if           (block_tex_bus_if[i]),
            `endif
            `ifdef VX_CFG_EXT_RTU_ENABLE
                .rtu_bus_if           (block_rtu_bus_if[i]),
            `endif
            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                .tcu_exec_if          (tcu_exec_if[i]),
                .tcu_bbuf_rs2_data    (tcu_bbuf_rs2_data[i]),
                .tcu_bbuf_ready       (tcu_bbuf_ready[i]),
                .tcu_cta_conflict     (tcu_cta_conflict[i]),
                .tcu_abuf_lmem_if     (tcu_abuf_lmem_if[i]),
            `ifdef TCU_WARP_WGMMA_ENABLE
                .tcu_txbar_bus_if     (tcu_block_txbar_bus_if[i]),
            `endif
            `ifdef PERF_ENABLE
                .tcu_abuf_stalls      (tcu_abuf_stalls[i]),
                .tcu_abuf_lmem_reads  (tcu_abuf_lmem_reads[i]),
            `endif
            `endif
            `ifdef VX_CFG_TCU_UMMA_ENABLE
                .tcu_job_if           (tcu_job_if[i]),
            `endif
                .warp_shared_if       (warp_shared_if[i])
            );

            // wid = {wis, isw}: slice i owns every ISSUE_WIDTH-th warp starting at i
            for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_committed
                assign committed_warps[w * `VX_CFG_ISSUE_WIDTH + i] = committed_wis[w];
            end
        end

    end else begin : g_crossbar

        VX_decode_if        fs_decode_if[FW]();
        VX_decode_if        is_decode_if[`VX_CFG_ISSUE_WIDTH]();
        VX_branch_ctl_if    branch_ctl_if[`VX_CFG_NUM_ALU_BLOCKS]();
        VX_warp_ctl_if      warp_ctl_if[`VX_CFG_NUM_SFU_BLOCKS]();
        VX_sched_csr_if     sched_csr_if[`VX_CFG_NUM_SFU_BLOCKS]();
    `ifdef VX_SCHED_UNLOCK_ENABLE
        VX_sched_unlock_if  sched_unlock_if[`VX_CFG_NUM_SFU_BLOCKS]();
    `endif
        wire [`VX_CFG_ISSUE_WIDTH-1:0] issue_valid;
        wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] issue_wis;

        localparam NPA = FETCH_ALU_PORTS;
        localparam NPS = FETCH_SFU_PORTS;

        sched_branch_t [FW-1:0][NPA-1:0] fs_branch;
        sched_wctl_t [FW-1:0][NPS-1:0] fs_wctl;
        wire [FW-1:0][NPS-1:0][NW_WIDTH-1:0] fs_dvstack_wid;
        wire [FW-1:0][NPS-1:0][DV_STACK_SIZEW-1:0] fs_dvstack_ptr;
        wire [FW-1:0][NPS-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] fs_dvstack_mscratch;
        wire [FW-1:0][NPS-1:0][NW_WIDTH-1:0] fs_csr_rd_wid;
        sched_csr_rd_t [FW-1:0][NPS-1:0] fs_csr_rd;
        sched_csr_wr_t [FW-1:0][NPS-1:0] fs_csr_wr;
    `ifdef VX_SCHED_UNLOCK_ENABLE
        wire [FW-1:0][NPS-1:0] fs_sched_unlock_valid;
        wire [FW-1:0][NPS-1:0][NW_WIDTH-1:0] fs_sched_unlock_wid;
    `endif
        wire [FW-1:0][PER_FETCH_WARPS-1:0] fs_issued;
        wire [FW-1:0][PER_FETCH_WARPS-1:0] fs_committed;
        wire [FW-1:0][PER_FETCH_WARPS-1:0] fs_pending_alm_empty;

        VX_frontend_xbar frontend_xbar (
            .fs_decode_if         (fs_decode_if),
            .is_decode_if         (is_decode_if),
            .issue_valid          (issue_valid),
            .issue_wis            (issue_wis),
            .committed_warps      (committed_warps),
            .fs_issued            (fs_issued),
            .fs_committed         (fs_committed),
            .fs_pending_alm_empty (fs_pending_alm_empty),
            .branch_ctl_if        (branch_ctl_if),
            .warp_ctl_if          (warp_ctl_if),
            .sched_csr_if         (sched_csr_if),
        `ifdef VX_SCHED_UNLOCK_ENABLE
            .sched_unlock_if      (sched_unlock_if),
        `endif
            .cycles               (sched_cycles),
            .instret              (sched_instret),
            .active_warps         (sched_active_warps),
            .lsu_sched_empty      (lsu_sched_empty),
            .lsu_sched_sent       (lsu_sched_sent),
            .lsu_store_empty      (lsu_store_empty),
            .mmu_empty            (mmu_empty),
        `ifdef VX_CFG_VM_ENABLE
            .satp                 (sched_satp),
            .satp_wr_valid        (satp_wr_valid),
            .satp_wr_op           (satp_wr_op),
            .satp_wr_src          (satp_wr_src),
        `endif
            .mtvec                (sched_mtvec),
            .mtvec_wr_valid       (mtvec_wr_valid),
            .mtvec_wr_data        (mtvec_wr_data),
            .fs_branch            (fs_branch),
            .fs_wctl              (fs_wctl),
            .fs_dvstack_wid       (fs_dvstack_wid),
            .fs_dvstack_ptr       (fs_dvstack_ptr),
            .fs_dvstack_mscratch  (fs_dvstack_mscratch),
            .fs_csr_rd_wid        (fs_csr_rd_wid),
            .fs_csr_rd            (fs_csr_rd),
        `ifdef VX_SCHED_UNLOCK_ENABLE
            .fs_sched_unlock_valid (fs_sched_unlock_valid),
            .fs_sched_unlock_wid   (fs_sched_unlock_wid),
        `endif
            .fs_csr_wr            (fs_csr_wr)
        );

    `ifdef SCOPE
        wire [FW-1:0] frontend_scope_bus_in, frontend_scope_bus_out;
        VX_scope_switch #(
            .N (FW)
        ) frontend_scope_switch (
            .clk     (clk),
            .reset   (scope_reset_w[0]),
            .req_in  (scope_bus_in_w[0]),
            .rsp_out (scope_bus_out_w[0]),
            .req_out (frontend_scope_bus_in),
            .rsp_in  (frontend_scope_bus_out)
        );
    `endif

        for (genvar f = 0; f < FW; ++f) begin : g_frontend_slices
            VX_frontend_slice #(
                .INSTANCE_ID (INSTANCE_ID),
                .SLICE_STR   ((FW > 1) ? `SFORMATF(("%0d", f)) : "")
            ) frontend_slice (
            `ifdef SCOPE
                .scope_reset       (scope_reset_w[0]),
                .scope_bus_in      (frontend_scope_bus_in[f]),
                .scope_bus_out     (frontend_scope_bus_out[f]),
            `endif
                .clk               (clk),
                .reset             (reset),
                .core_id           (core_id),
                .slice_id          (FETCH_FSW_W'(f)),
            `ifdef PERF_ENABLE
                .fetch_perf        (per_slice_fetch_perf[f]),
            `endif
                .slice_sched_if    (slice_sched_if[f]),
                .icache_bus_if     (slice_icache_if[f]),
            `ifdef VX_CFG_ICACHE_L0_ENABLE
                .icache_flush      (dcr_flush_icache_if.req),
            `ifdef PERF_ENABLE
                .perf_icache_req_fire (per_slice_icache_req_fire[f]),
                .perf_icache_rsp_fire (per_slice_icache_rsp_fire[f]),
            `endif
            `endif
                .decode_if         (fs_decode_if[f]),
                .branch            (fs_branch[f]),
                .wctl              (fs_wctl[f]),
                .dvstack_wid       (fs_dvstack_wid[f]),
                .dvstack_ptr       (fs_dvstack_ptr[f]),
                .dvstack_mscratch  (fs_dvstack_mscratch[f]),
                .csr_rd_wid        (fs_csr_rd_wid[f]),
                .csr_rd            (fs_csr_rd[f]),
                .csr_wr            (fs_csr_wr[f]),
            `ifdef VX_SCHED_UNLOCK_ENABLE
                .sched_unlock_valid (fs_sched_unlock_valid[f]),
                .sched_unlock_wid   (fs_sched_unlock_wid[f]),
            `endif
                .issued            (fs_issued[f]),
                .committed         (fs_committed[f]),
                .pending_alm_empty (fs_pending_alm_empty[f])
            );
        end

        if (BACKEND_SLICES) begin : g_backend_slices

        `ifdef PERF_ENABLE
            issue_perf_t per_slice_issue_perf [`VX_CFG_ISSUE_WIDTH];
            `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, ibf_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
            `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, scb_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
            `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, opd_stalls, PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
            for (genvar i = 0; i < NUM_EX_UNITS; ++i) begin : g_issue_perf_units_uses
                `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, dispatch_stalls[i], PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
                `PERF_COUNTER_ADD (pipeline_perf.issue, per_slice_issue_perf, dispatch_instrs[i], PERF_CTR_BITS, `VX_CFG_ISSUE_WIDTH, (`VX_CFG_ISSUE_WIDTH > 2))
            end
        `endif

        `ifdef SCOPE
            wire [`VX_CFG_ISSUE_WIDTH-1:0] slice_scope_bus_in, slice_scope_bus_out;
            VX_scope_switch #(
                .N (`VX_CFG_ISSUE_WIDTH)
            ) slice_scope_switch (
                .clk     (clk),
                .reset   (scope_reset_w[1]),
                .req_in  (scope_bus_in_w[1]),
                .rsp_out (scope_bus_out_w[1]),
                .req_out (slice_scope_bus_in),
                .rsp_in  (slice_scope_bus_out)
            );
        `endif
            `SCOPE_IO_UNUSED (2)

            for (genvar i = 0; i < `VX_CFG_ISSUE_WIDTH; ++i) begin : g_slices
                wire [PER_ISSUE_WARPS-1:0] committed_wis;

                VX_backend_slice #(
                    .INSTANCE_ID (INSTANCE_ID),
                    .SLICE_STR   (`SFORMATF(("%0d", i)))
                ) backend_slice (
                `ifdef SCOPE
                    .scope_reset          (scope_reset_w[1]),
                    .scope_bus_in         (slice_scope_bus_in[i]),
                    .scope_bus_out        (slice_scope_bus_out[i]),
                `endif
                    .clk                  (clk),
                    .reset                (reset),
                    .core_id              (core_id),
                    .slice_id             (ISSUE_ISW_W'(i)),
                `ifdef PERF_ENABLE
                    .issue_perf           (per_slice_issue_perf[i]),
                `endif
                    .decode_if            (is_decode_if[i]),
                    .warp_issued          (issue_valid[i]),
                    .warp_issued_wis      (issue_wis[i]),
                    .committed_wis        (committed_wis),
                    .branch_ctl_if        (branch_ctl_if[i]),
                    .warp_ctl_if          (warp_ctl_if[i]),
                    .sched_csr_if         (sched_csr_if[i]),
                `ifdef VX_SCHED_UNLOCK_ENABLE
                    .sched_unlock_if      (sched_unlock_if[i]),
                `endif
                `ifdef PERF_ENABLE
                    .lsu_perf_rd_req_fire (lsu_perf_rd_req_fire[i]),
                    .lsu_perf_wr_req_fire (lsu_perf_wr_req_fire[i]),
                    .lsu_perf_rsp_fire    (lsu_perf_rsp_fire[i]),
                    .lsu_coalescer_misses (lsu_coalescer_misses[i]),
                `endif
                    .lsu_sched_empty      (lsu_sched_empty[i]),
                    .lsu_sched_sent       (lsu_sched_sent[i]),
                    .lsu_store_empty      (lsu_path_empty[i]),
                    .lsu_busy             (lsu_busy[i]),
                `ifdef VX_CFG_LMEM_ENABLE
                    .lmem_if              (lsu_lmem_if[i]),
                `endif
                    .dcache_bus_if        (lsu_dcache_bus_if[i * DCACHE_CHANNELS +: DCACHE_CHANNELS]),
                `ifdef VX_CFG_EXT_DXA_ENABLE
                    .dxa_req_bus_if       (block_dxa_req_bus_if[i]),
                `endif
                `ifdef VX_CFG_EXT_TEX_ENABLE
                    .tex_bus_if           (block_tex_bus_if[i]),
                `endif
                `ifdef VX_CFG_EXT_RTU_ENABLE
                    .rtu_bus_if           (block_rtu_bus_if[i]),
                `endif
                `ifdef VX_CFG_TCU_WGMMA_ENABLE
                    .tcu_exec_if          (tcu_exec_if[i]),
                    .tcu_bbuf_rs2_data    (tcu_bbuf_rs2_data[i]),
                    .tcu_bbuf_ready       (tcu_bbuf_ready[i]),
                    .tcu_cta_conflict     (tcu_cta_conflict[i]),
                    .tcu_abuf_lmem_if     (tcu_abuf_lmem_if[i]),
                `ifdef TCU_WARP_WGMMA_ENABLE
                    .tcu_txbar_bus_if     (tcu_block_txbar_bus_if[i]),
                `endif
                `ifdef PERF_ENABLE
                    .tcu_abuf_stalls      (tcu_abuf_stalls[i]),
                    .tcu_abuf_lmem_reads  (tcu_abuf_lmem_reads[i]),
                `endif
                `endif
                `ifdef VX_CFG_TCU_UMMA_ENABLE
                    .tcu_job_if           (tcu_job_if[i]),
                `endif
                    .warp_shared_if       (warp_shared_if[i]),
                    .cta_bcast            (cta_bcast)
                );

                // wid = {wis, isw}: slice i owns every ISSUE_WIDTH-th warp starting at i
                for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_committed
                    assign committed_warps[w * `VX_CFG_ISSUE_WIDTH + i] = committed_wis[w];
                end
            end

        end else begin : g_stage_sliced

            VX_issue_sched_if   issue_sched_if[`VX_CFG_ISSUE_WIDTH]();
            VX_commit_sched_if  commit_sched_if();

            VX_dispatch_if  dispatch_if[NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH]();
            VX_commit_if    commit_if[NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH]();
            VX_writeback_if writeback_if[`VX_CFG_ISSUE_WIDTH]();

            VX_issue #(
                .INSTANCE_ID (`SFORMATF(("%s-issue", INSTANCE_ID)))
            ) issue (
                `SCOPE_IO_BIND  (1)

                .clk            (clk),
                .reset          (reset),

            `ifdef PERF_ENABLE
                .issue_perf     (pipeline_perf.issue),
            `endif

                .decode_if      (is_decode_if),
                .writeback_if   (writeback_if),
                .dispatch_if    (dispatch_if),
                .issue_sched_if (issue_sched_if)
            );

            for (genvar i = 0; i < `VX_CFG_ISSUE_WIDTH; ++i) begin : g_issue_sched
                assign issue_valid[i] = issue_sched_if[i].valid;
                assign issue_wis[i]   = issue_sched_if[i].wis;
            end

            VX_execute #(
                .INSTANCE_ID (`SFORMATF(("%s-execute", INSTANCE_ID)))
            ) execute (
                `SCOPE_IO_BIND  (2)

                .clk                  (clk),
                .reset                (reset),
                .core_id              (core_id),

            `ifdef PERF_ENABLE
                .lsu_perf_rd_req_fire (lsu_perf_rd_req_fire),
                .lsu_perf_wr_req_fire (lsu_perf_wr_req_fire),
                .lsu_perf_rsp_fire    (lsu_perf_rsp_fire),
                .lsu_coalescer_misses (lsu_coalescer_misses),
            `endif
                .lsu_sched_empty      (lsu_sched_empty),
                .lsu_sched_sent       (lsu_sched_sent),
                .lsu_store_empty      (lsu_path_empty),
                .lsu_busy             (lsu_busy),
            `ifdef VX_CFG_LMEM_ENABLE
                .lmem_if              (lsu_lmem_if),
            `endif
                .dcache_bus_if        (lsu_dcache_bus_if),

                .dispatch_if          (dispatch_if),
                .commit_if            (commit_if),

                .sched_csr_if         (sched_csr_if),

            `ifdef VX_CFG_TCU_WGMMA_ENABLE
                .tcu_exec_if          (tcu_exec_if),
                .tcu_bbuf_rs2_data    (tcu_bbuf_rs2_data),
                .tcu_bbuf_ready       (tcu_bbuf_ready),
                .tcu_cta_conflict     (tcu_cta_conflict),
                .tcu_abuf_lmem_if     (tcu_abuf_lmem_if),
            `ifdef TCU_WARP_WGMMA_ENABLE
                .tcu_txbar_bus_if     (tcu_block_txbar_bus_if),
            `endif
            `ifdef PERF_ENABLE
                .tcu_abuf_stalls      (tcu_abuf_stalls),
                .tcu_abuf_lmem_reads  (tcu_abuf_lmem_reads),
            `endif
            `endif
            `ifdef VX_CFG_TCU_UMMA_ENABLE
                .tcu_job_if           (tcu_job_if),
            `endif
            `ifdef VX_CFG_EXT_DXA_ENABLE
                .dxa_req_bus_if       (block_dxa_req_bus_if),
            `endif
            `ifdef VX_CFG_EXT_TEX_ENABLE
                .tex_bus_if           (block_tex_bus_if),
            `endif
            `ifdef VX_CFG_EXT_RTU_ENABLE
                .rtu_bus_if           (block_rtu_bus_if),
            `endif
            `ifdef VX_SCHED_UNLOCK_ENABLE
                .sched_unlock_if      (sched_unlock_if),
            `endif

                .warp_shared_if       (warp_shared_if),

                .warp_ctl_if          (warp_ctl_if),
                .branch_ctl_if        (branch_ctl_if),
                .cta_bcast            (cta_bcast)
            );

            VX_commit #(
                .INSTANCE_ID (`SFORMATF(("%s-commit", INSTANCE_ID)))
            ) commit (
                .clk            (clk),
                .reset          (reset),

                .commit_if      (commit_if),

                .writeback_if   (writeback_if),

                .commit_sched_if(commit_sched_if)
            );

            assign committed_warps = commit_sched_if.committed_warps;

        end
    end

    VX_mem_unit #(
        .INSTANCE_ID (INSTANCE_ID)
    ) mem_unit (
        .clk             (clk),
        .reset           (reset),
    `ifdef PERF_ENABLE
        .lmem_perf       (lmem_perf),
    `endif
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        .tcu_lmem_if     (tcu_lmem_if),
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .dxa_lmem_bus_if (dxa_lmem_bus_if),
        .dxa_txbar_bus_if(dxa_txbar_bus_if),
    `endif
    `ifdef VX_CFG_LMEM_ENABLE
        .lmem_if         (lsu_lmem_if),
        .lmem_store_empty(lmem_store_empty),
    `endif
        .lsu_dcache_bus_if (lsu_dcache_bus_if),
        .dcr_flush_if    (dcr_flush_dcache_if),
        .flush_op        (dcr_flush_op),
        .dcache_bus_if   (dcache_bus_if),
        .busy            (mem_unit_busy)
    );

    // Fragment work drains at the producer (VX_raster_core.busy), not here.
    // DCR reads (cache flush, MPM readback) order on their own DCR response, so
    // busy tracks only kernel execution: warps resident or stores not yet at L1.
    // A store still in an LSU block's memory path shows on lsu_busy, which the
    // parent ORs in; one past a flush injector's buffer shows on mem_unit_busy.
    // busy depends on no input: the socket covers the launches it sends and its
    // MMU's translations.
    assign busy = sched_busy || mem_unit_busy;

`ifdef VX_CFG_CLOCK_GATING_ENABLE
    reg cg_busy_r;
    always @(posedge clk) begin
        if (reset) begin
            cg_busy_r <= 1'b0;
        end else begin
            cg_busy_r <= busy || (| lsu_busy) || dcr_flush_if.req;
        end
    end
    assign cg_busy = cg_busy_r;
`endif

`ifdef PERF_ENABLE

    wire [`CLOG2(LSU_NUM_REQS+1)-1:0] perf_dcache_rd_req_per_cycle;
    wire [`CLOG2(LSU_NUM_REQS+1)-1:0] perf_dcache_wr_req_per_cycle;
    wire [`CLOG2(LSU_NUM_REQS+1)-1:0] perf_dcache_rsp_per_cycle;

    wire [`CLOG2(`VX_CFG_FETCH_WIDTH+1)-1:0] perf_icache_req_per_cycle;
    wire [`CLOG2(`VX_CFG_FETCH_WIDTH+1)-1:0] perf_icache_rsp_per_cycle;
    wire [`CLOG2(`VX_CFG_FETCH_WIDTH+1)+1-1:0] perf_icache_pending_read_cycle;
    wire [`CLOG2(LSU_NUM_REQS+1)+1-1:0] perf_dcache_pending_read_cycle;

    reg [PERF_CTR_BITS-1:0] perf_icache_pending_reads;
    reg [PERF_CTR_BITS-1:0] perf_dcache_pending_reads;

    reg [PERF_CTR_BITS-1:0] perf_ifetches;
    reg [PERF_CTR_BITS-1:0] perf_loads;
    reg [PERF_CTR_BITS-1:0] perf_stores;

    wire [`VX_CFG_FETCH_WIDTH-1:0] perf_icache_req_fire;
    wire [`VX_CFG_FETCH_WIDTH-1:0] perf_icache_rsp_fire;
`ifdef VX_CFG_ICACHE_L0_ENABLE
    // fetches, counted in the frontend slices ahead of their L0s
    assign perf_icache_req_fire = per_slice_icache_req_fire;
    assign perf_icache_rsp_fire = per_slice_icache_rsp_fire;
`else
    for (genvar i = 0; i < `VX_CFG_FETCH_WIDTH; ++i) begin : g_perf_icache
        assign perf_icache_req_fire[i] = icache_bus_if[i].req_valid && icache_bus_if[i].req_ready;
        assign perf_icache_rsp_fire[i] = icache_bus_if[i].rsp_valid && icache_bus_if[i].rsp_ready;
    end
`endif
    `POP_COUNT(perf_icache_req_per_cycle, perf_icache_req_fire);
    `POP_COUNT(perf_icache_rsp_per_cycle, perf_icache_rsp_fire);

    wire [LSU_NUM_REQS-1:0] perf_dcache_rd_req_fire, perf_dcache_rd_req_fire_r;
    wire [LSU_NUM_REQS-1:0] perf_dcache_wr_req_fire, perf_dcache_wr_req_fire_r;
    wire [LSU_NUM_REQS-1:0] perf_dcache_rsp_fire;

    assign perf_dcache_rd_req_fire = lsu_perf_rd_req_fire;
    assign perf_dcache_wr_req_fire = lsu_perf_wr_req_fire;
    assign perf_dcache_rsp_fire    = lsu_perf_rsp_fire;

    wire [PERF_CTR_BITS-1:0] coalescer_misses;
    VX_reduce_tree #(
        .IN_W (PERF_CTR_BITS),
        .N    (`VX_CFG_NUM_LSU_BLOCKS),
        .OP   ("+")
    ) coalescer_reduce (
        .data_in  (lsu_coalescer_misses),
        .data_out (coalescer_misses)
    );
    `BUFFER(coalescer_perf.misses, coalescer_misses);

    `BUFFER(perf_dcache_rd_req_fire_r, perf_dcache_rd_req_fire);
    `BUFFER(perf_dcache_wr_req_fire_r, perf_dcache_wr_req_fire);

    `POP_COUNT(perf_dcache_rd_req_per_cycle, perf_dcache_rd_req_fire_r);
    `POP_COUNT(perf_dcache_wr_req_per_cycle, perf_dcache_wr_req_fire_r);
    `POP_COUNT(perf_dcache_rsp_per_cycle, perf_dcache_rsp_fire);

    assign perf_icache_pending_read_cycle = perf_icache_req_per_cycle - perf_icache_rsp_per_cycle;
    assign perf_dcache_pending_read_cycle = perf_dcache_rd_req_per_cycle - perf_dcache_rsp_per_cycle;

    always @(posedge clk) begin
        if (reset) begin
            perf_icache_pending_reads <= '0;
            perf_dcache_pending_reads <= '0;
        end else begin
            perf_icache_pending_reads <= $signed(perf_icache_pending_reads) + PERF_CTR_BITS'($signed(perf_icache_pending_read_cycle));
            perf_dcache_pending_reads <= $signed(perf_dcache_pending_reads) + PERF_CTR_BITS'($signed(perf_dcache_pending_read_cycle));
        end
    end

    reg [PERF_CTR_BITS-1:0] perf_icache_lat;
    reg [PERF_CTR_BITS-1:0] perf_dcache_lat;

    always @(posedge clk) begin
        if (reset) begin
            perf_ifetches   <= '0;
            perf_loads      <= '0;
            perf_stores     <= '0;
            perf_icache_lat <= '0;
            perf_dcache_lat <= '0;
        end else begin
            perf_ifetches   <= perf_ifetches   + PERF_CTR_BITS'(perf_icache_req_per_cycle);
            perf_loads      <= perf_loads      + PERF_CTR_BITS'(perf_dcache_rd_req_per_cycle);
            perf_stores     <= perf_stores     + PERF_CTR_BITS'(perf_dcache_wr_req_per_cycle);
            perf_icache_lat <= perf_icache_lat + perf_icache_pending_reads;
            perf_dcache_lat <= perf_dcache_lat + perf_dcache_pending_reads;
        end
    end

    assign pipeline_perf.ifetches = perf_ifetches;
    assign pipeline_perf.loads = perf_loads;
    assign pipeline_perf.stores = perf_stores;
    assign pipeline_perf.ifetch_latency = perf_icache_lat;
    assign pipeline_perf.load_latency = perf_dcache_lat;

`endif

endmodule
