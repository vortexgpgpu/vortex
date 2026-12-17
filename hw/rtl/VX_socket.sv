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

module VX_socket import VX_gpu_pkg::*, VX_tlb_pkg::*;
`ifdef VX_CFG_EXT_DXA_ENABLE
    import VX_dxa_pkg::*;
`endif
#(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    // Clock
    input wire              clk,
    input wire              reset,

    input wire [CORE_ID_WIDTH-1:0] socket_id,

`ifdef PERF_ENABLE
    input sysmem_perf_t     sysmem_perf,
`endif

    // DCRs
    VX_dcr_bus_if.slave     dcr_bus_if,

    // Memory
    VX_mem_bus_if.master    mem_bus_if [L1_MEM_PORTS],

`ifdef VX_CFG_VM_ENABLE
    // TLB miss/fill fabric up to the cluster walker (socket-arbitrated).
    VX_tlb_bus_if.master    cluster_tlb_bus_if,
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
`endif

`ifdef EXT_GFX_ANY_ENABLE
    VX_dcr_flush_if.master  cluster_flush_if,
`endif

    // KMU bus
    VX_kmu_bus_if.slave     kmu_bus_if[1],

    // Global barrier
    VX_gbar_bus_if.master   gbar_bus_if,

    // Status
    output wire             busy
);

`ifdef SCOPE
    localparam scope_core = 0;
`ifdef VX_CFG_EXT_TEX_ENABLE
    localparam scope_tex = `VX_CFG_SOCKET_SIZE;
    `SCOPE_IO_SWITCH (`VX_CFG_SOCKET_SIZE + `VX_CFG_NUM_TEX_CORES);
`else
    `SCOPE_IO_SWITCH (`VX_CFG_SOCKET_SIZE);
`endif
`endif

    VX_kmu_bus_if per_core_kmu_bus_if[`VX_CFG_SOCKET_SIZE]();

    VX_kmu_bus_arb #(
        .NUM_INPUTS (1),
        .NUM_OUTPUTS (`VX_CFG_SOCKET_SIZE),
        .DEST_DIV   (KMU_DEST_DIV_SOCKET),
        .OUT_BUF    ((`VX_CFG_SOCKET_SIZE > 1) ? 3 : 0)
    ) kmu_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (kmu_bus_if),
        .bus_out_if (per_core_kmu_bus_if)
    );

    VX_gbar_bus_if per_core_gbar_bus_if[`VX_CFG_SOCKET_SIZE]();

    VX_gbar_arb #(
        .NUM_REQS (`VX_CFG_SOCKET_SIZE),
        .REQ_OUT_BUF ((`VX_CFG_SOCKET_SIZE > 1) ? 3 : 0),
        .RSP_OUT_BUF ((`VX_CFG_SOCKET_SIZE > 1) ? 3 : 0)
    ) gbar_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_core_gbar_bus_if),
        .bus_out_if (gbar_bus_if)
    );

    ///////////////////////////////////////////////////////////////////////////

`ifdef PERF_ENABLE
    cache_perf_t icache_perf, dcache_perf;
`ifdef VX_CFG_EXT_DXA_ENABLE
    dxa_perf_t dxa_core_perf;
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    tex_perf_t   socket_tex_perf;
    cache_perf_t socket_tcache_perf;
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    rtu_perf_t   socket_rtu_perf;
    cache_perf_t socket_rtcache_perf;
`endif
`ifdef VX_CFG_VM_ENABLE
    reg [PERF_CTR_BITS-1:0] mmu_tlb_reads, mmu_tlb_hits, mmu_tlb_misses, mmu_tlb_evicts;
`endif
    sysmem_perf_t sysmem_perf_tmp;
    always @(*) begin
        sysmem_perf_tmp = sysmem_perf;
        sysmem_perf_tmp.icache = icache_perf;
        sysmem_perf_tmp.dcache = dcache_perf;
    `ifdef VX_CFG_VM_ENABLE
        // the walker fields come from the device walker
        sysmem_perf_tmp.mmu.tlb_reads     = mmu_tlb_reads;
        sysmem_perf_tmp.mmu.tlb_hits      = mmu_tlb_hits;
        sysmem_perf_tmp.mmu.tlb_misses    = mmu_tlb_misses;
        sysmem_perf_tmp.mmu.tlb_evictions = mmu_tlb_evicts;
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        sysmem_perf_tmp.dxa = dxa_core_perf;
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        sysmem_perf_tmp.tex    = socket_tex_perf;
        sysmem_perf_tmp.tcache = socket_tcache_perf;
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        sysmem_perf_tmp.rtu     = socket_rtu_perf;
        sysmem_perf_tmp.rtcache = socket_rtcache_perf;
    `endif
    end
`endif

    ///////////////////////////////////////////////////////////////////////////

    // Core-side (virtual under VM) and cache-side (physical) icache buses. The
    // socket iMMU translates between them; without VM they pass straight through.
    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH (ICACHE_L1_TAG_WIDTH)
    ) per_core_icache_bus_if[`VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH (ICACHE_L1_TAG_WIDTH)
    ) icache_phys_bus_if[`VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (ICACHE_SECTOR_SIZE),
        .TAG_WIDTH (ICACHE_MEM_TAG_WIDTH)
    ) icache_mem_bus_if[1]();
    wire icache_req_empty;
    wire tcache_req_empty;
    wire rtcache_req_empty;

    VX_cache_cluster #(
        .INSTANCE_ID    (`SFORMATF(("%s-icache", INSTANCE_ID))),
        .NUM_UNITS      (`VX_CFG_NUM_ICACHES),
        .NUM_INPUTS     (`VX_CFG_SOCKET_SIZE),
        .TAG_SEL_IDX    (0),
        .CACHE_SIZE     (`VX_CFG_ICACHE_SIZE),
        .LINE_SIZE      (ICACHE_LINE_SIZE),
        .SECTOR_SIZE    (ICACHE_SECTOR_SIZE),
        .NUM_BANKS      (ICACHE_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_ICACHE_NUM_WAYS),
        .WORD_SIZE      (ICACHE_L1_WORD_SIZE),
        .NUM_REQS       (ICACHE_NUM_REQS),
        .MEM_PORTS      (1),
        .CRSQ_SIZE      (`VX_CFG_ICACHE_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_ICACHE_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_ICACHE_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_ICACHE_MREQ_SIZE),
        .LATENCY        (`VX_CFG_ICACHE_LATENCY),
        .TAG_WIDTH      (ICACHE_L1_TAG_WIDTH),
        .WRITE_ENABLE   (0),
        .REPL_POLICY    (`VX_CFG_ICACHE_REPL_POLICY),
        .NC_ENABLE      (0),
        // read-only: no dirty data, and the dcache's flush walks the shared levels
        .FLUSH_FORWARD  (0),
        // a core's fetch slices read different words of the same lines
        .READ_MERGE     (`VX_CFG_ICACHE_READ_MERGE ? ICACHE_NUM_REQS : 0),
        .READ_MERGE_LINE (1),
        // its port loop is short without the port stages, which would only add a cycle to every fetch
        .PORT_STAGES    (0),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3)
    ) icache (
    `ifdef PERF_ENABLE
        .cache_perf     (icache_perf),
    `endif
        .clk            (clk),
        .reset          (reset),
        .core_bus_if    (icache_phys_bus_if),
        .mem_bus_if     (icache_mem_bus_if),
        .req_empty      (icache_req_empty)
    );

    ///////////////////////////////////////////////////////////////////////////

    // Core-side (virtual under VM) and cache-side (physical) dcache buses. The
    // socket dMMU translates between them; without VM they pass straight through.
    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_WORD_SIZE),
        .TAG_WIDTH (DCACHE_TAG_WIDTH)
    ) per_core_dcache_bus_if[`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_WORD_SIZE),
        .TAG_WIDTH (DCACHE_TAG_WIDTH)
    ) dcache_phys_bus_if[`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS]();

    // dcache side of the cores' link to it
    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_WORD_SIZE),
        .TAG_WIDTH (DCACHE_TAG_WIDTH)
    ) dcache_link_bus_if[`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS]();

    // The cores' link to the dcache: L1_LINK_LATENCY cycles each way, past the
    // dMMU, so it carries physical requests.
    wire [`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS-1:0] dcache_link_empty;
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS; ++i) begin : g_dcache_link
        if (`VX_CFG_L1_LINK_LATENCY != 0) begin : g_delay
            VX_mem_bus_delay #(
                .DATA_SIZE (DCACHE_WORD_SIZE),
                .TAG_WIDTH (DCACHE_TAG_WIDTH),
                .LATENCY   (`VX_CFG_L1_LINK_LATENCY)
            ) link (
                .clk        (clk),
                .reset      (reset),
                .bus_in_if  (dcache_phys_bus_if[i]),
                .bus_out_if (dcache_link_bus_if[i]),
                .empty      (dcache_link_empty[i])
            );
        end else begin : g_wire
            VX_mem_bus_connect dcache_link_bus_connect (
                .bus_in_if  (dcache_phys_bus_if[i]),
                .bus_out_if (dcache_link_bus_if[i])
            );
            assign dcache_link_empty[i] = 1'b1;
        end
    end
    wire dcache_link_busy = ~(& dcache_link_empty);

    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_SECTOR_SIZE),
        .TAG_WIDTH (DCACHE_MEM_TAG_WIDTH)
    ) dcache_mem_bus_if[L1_MEM_PORTS]();
    wire dcache_req_empty;

    VX_cache_cluster #(
        .INSTANCE_ID    (`SFORMATF(("%s-dcache", INSTANCE_ID))),
        .NUM_UNITS      (`VX_CFG_NUM_DCACHES),
        .NUM_INPUTS     (`VX_CFG_SOCKET_SIZE),
        .TAG_SEL_IDX    (0),
        .CACHE_SIZE     (`VX_CFG_DCACHE_SIZE),
        .LINE_SIZE      (DCACHE_LINE_SIZE),
        .SECTOR_SIZE    (DCACHE_SECTOR_SIZE),
        .NUM_BANKS      (DCACHE_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_DCACHE_NUM_WAYS),
        .WORD_SIZE      (DCACHE_WORD_SIZE),
        .NUM_REQS       (DCACHE_NUM_REQS),
        .MEM_PORTS      (L1_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_DCACHE_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_DCACHE_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_DCACHE_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_DCACHE_MREQ_SIZE),
        .LATENCY        (`VX_CFG_DCACHE_LATENCY),
        .TAG_WIDTH      (DCACHE_TAG_WIDTH),
        .WRITE_ENABLE   (1),
        .WRITEBACK      (`VX_CFG_DCACHE_WRITEBACK),
        .DIRTY_BYTES    (`VX_CFG_DCACHE_DIRTYBYTES),
        .LAZY_FETCH     (`VX_CFG_DCACHE_LAZY_FETCH),
        .REPL_POLICY    (`VX_CFG_DCACHE_REPL_POLICY),
        .NC_ENABLE      (1),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3),
        .IS_LLC         (DCACHE_IS_LLC),
        .SHARED_LLC     (DCACHE_SHARED_LLC),
        .NEXT_IS_POC    (DCACHE_NEXT_IS_POC),
        .BANK_HASH      (`VX_CFG_DCACHE_BANK_HASH),
        .SET_HASH       (`VX_CFG_DCACHE_SET_HASH),
        .READ_MERGE     (`VX_CFG_DCACHE_READ_MERGE ? DCACHE_CHANNELS : 0),
        .AMO_ENABLE     (`VX_CFG_EXT_A_ENABLED)
    ) dcache (
    `ifdef PERF_ENABLE
        .cache_perf     (dcache_perf),
    `endif
        .clk            (clk),
        .reset          (reset),
        .core_bus_if    (dcache_link_bus_if),
        .mem_bus_if     (dcache_mem_bus_if),
        .req_empty      (dcache_req_empty)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Socket MMUs — one per L1 cache. Each translates the (virtual) addresses
    // its cores emit and feeds physical addresses to the cache. Misses ride the
    // socket->cluster tlb_bus to the shared walker. Without VM the core-side and
    // cache-side buses pass straight through.
    ///////////////////////////////////////////////////////////////////////////
`ifdef VX_CFG_VM_ENABLE
    // Socket MMU control tapped from the DCR chain: the module sits inline,
    // forwarding DCR to the cores via socket_dcr_bus_if, and derives the
    // translation-enable bit + self-times the L1 flush — so no satp/flush ports
    // cross the boundary.
    wire vm_active;
    VX_dcr_bus_if   socket_dcr_bus_if();
    VX_tlb_flush_if dmmu_flush_if();
    VX_tlb_flush_if immu_flush_if();
    VX_mmu_fault_if dmmu_fault_if();
    VX_mmu_fault_if immu_fault_if();
`ifdef SOCKET_UNIT_MMU_ENABLE
    VX_tlb_flush_if ummu_flush_if();
    VX_dcr_flush_if ucache_flush_if();
`endif

    VX_mmu_snoop mmu_snoop (
        .clk             (clk),
        .reset           (reset),
        .dcr_bus_in_if   (dcr_bus_if),
        .dcr_bus_out_if  (socket_dcr_bus_if),
        .vm_active       (vm_active),
        .dmmu_flush_if   (dmmu_flush_if),
    `ifdef SOCKET_UNIT_MMU_ENABLE
        .ummu_flush_if   (ummu_flush_if),
        .ucache_flush_if (ucache_flush_if),
    `endif
        .immu_flush_if   (immu_flush_if)
    );

    // dtlb + itlb (+ the unit MMU) each drive one tlb_bus into the socket
    // arbiter below.
    VX_tlb_bus_if #(.ID_WIDTH (L1_TLB_ID_WIDTH))
        socket_tlb_bus_if [SOCKET_NUM_MMUS] ();

    wire dmmu_empty, immu_empty;
    // Per dMMU lane: none of that lane's requests is in the MMU; each core's
    // dcache flush waits only on its own lanes.
    wire [`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS-1:0] dmmu_lane_idle;

`ifdef PERF_ENABLE
    mmu_perf_t dmmu_perf, immu_perf;
`endif

    VX_mmu #(
        .INSTANCE_ID ("dmmu"),
        .NUM_REQS    (`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS),
        .TLB_SIZE    (`VX_CFG_DTLB_SIZE),
        .EXEC_SIDE   (0),
        .DATA_SIZE   (DCACHE_WORD_SIZE),
        .TAG_WIDTH   (DCACHE_TAG_WIDTH_BASE)
    ) dmmu (
        .clk         (clk),
        .reset       (reset),
        .vm_active   (vm_active),
    `ifdef PERF_ENABLE
        .mmu_perf    (dmmu_perf),
    `endif
        .core_bus_if (per_core_dcache_bus_if),
        .mem_bus_if  (dcache_phys_bus_if),
        .tlb_bus_if  (socket_tlb_bus_if[0]),
        .flush_if    (dmmu_flush_if),
        .fault_if    (dmmu_fault_if),
        .lane_idle   (dmmu_lane_idle),
        .empty       (dmmu_empty)
    );

    VX_mmu #(
        .INSTANCE_ID ("immu"),
        .NUM_REQS    (`VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS),
        .TLB_SIZE    (`VX_CFG_ITLB_SIZE),
        .EXEC_SIDE   (1),
        .DATA_SIZE   (ICACHE_L1_WORD_SIZE),
        .TAG_WIDTH   (ICACHE_L1_TAG_WIDTH)
    ) immu (
        .clk         (clk),
        .reset       (reset),
        .vm_active   (vm_active),
    `ifdef PERF_ENABLE
        .mmu_perf    (immu_perf),
    `endif
        .core_bus_if (per_core_icache_bus_if),
        .mem_bus_if  (icache_phys_bus_if),
        .tlb_bus_if  (socket_tlb_bus_if[1]),
        .flush_if    (immu_flush_if),
        .fault_if    (immu_fault_if),
        `UNUSED_PIN (lane_idle),
        .empty       (immu_empty)
    );

    // L1 MMU faults are not surfaced at the socket; the authoritative page-fault
    // report comes from the walker at the cluster level.
    `UNUSED_VAR (dmmu_fault_if.valid)
    `UNUSED_VAR (dmmu_fault_if.va)
    `UNUSED_VAR (dmmu_fault_if.access)
    `UNUSED_VAR (dmmu_fault_if.amo)
    `UNUSED_VAR (immu_fault_if.valid)
    `UNUSED_VAR (immu_fault_if.va)
    `UNUSED_VAR (immu_fault_if.access)
    `UNUSED_VAR (immu_fault_if.amo)

    // Socket MMU drain status, for the socket's busy: no request is held in
    // either MMU (output stages and miss stations). A core's barrier fences
    // only its own data path (dcache_path_idle), never this status.
    //
    // The status is registered: it is set only when both MMUs held nothing and
    // accepted nothing in the cycle before, so it never reports an MMU empty
    // that holds a request; it can report a drain one cycle late.
    reg socket_mmu_drained;

    // Requests still waiting at the MMU inputs, for the socket's own busy.
    wire [`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS-1:0] dmmu_in_valid, dmmu_in_fire;
    wire [`VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS-1:0] immu_in_valid, immu_in_fire;
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS; ++i) begin : g_dmmu_in_valid
        assign dmmu_in_valid[i] = per_core_dcache_bus_if[i].req_valid;
        assign dmmu_in_fire[i]  = per_core_dcache_bus_if[i].req_valid && per_core_dcache_bus_if[i].req_ready;
    end
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS; ++i) begin : g_immu_in_valid
        assign immu_in_valid[i] = per_core_icache_bus_if[i].req_valid;
        assign immu_in_fire[i]  = per_core_icache_bus_if[i].req_valid && per_core_icache_bus_if[i].req_ready;
    end

    always @(posedge clk) begin
        if (reset) begin
            socket_mmu_drained <= 1'b1;
        end else begin
            socket_mmu_drained <= dmmu_empty && immu_empty && ~(| dmmu_in_fire) && ~(| immu_in_fire);
        end
    end
    `RUNTIME_ASSERT(reset || ~socket_mmu_drained || (dmmu_empty && immu_empty),
        ("%t: *** %s socket MMU reported drained while it holds a request", $time, INSTANCE_ID))
    // The unit MMU carries no core load or store, so it holds only the socket
    // busy, not the barriers.
`ifdef SOCKET_UNIT_MMU_ENABLE
    wire ummu_empty;
    wire unit_mmu_drained = ummu_empty;
`else
    wire unit_mmu_drained = 1'b1;
`endif

`ifdef PERF_ENABLE
    // Socket TLB counters, data + instruction side. Walks and their latency are
    // counted once, at the device walker, so the L1s' walk-request counts are
    // not reported.
    always @(posedge clk) begin
        if (reset) begin
            mmu_tlb_reads  <= '0;
            mmu_tlb_hits   <= '0;
            mmu_tlb_misses <= '0;
            mmu_tlb_evicts <= '0;
        end else begin
            mmu_tlb_reads  <= dmmu_perf.tlb_reads     + immu_perf.tlb_reads;
            mmu_tlb_hits   <= dmmu_perf.tlb_hits      + immu_perf.tlb_hits;
            mmu_tlb_misses <= dmmu_perf.tlb_misses    + immu_perf.tlb_misses;
            mmu_tlb_evicts <= dmmu_perf.tlb_evictions + immu_perf.tlb_evictions;
        end
    end
    `UNUSED_VAR ({dmmu_perf.ptw_walks, dmmu_perf.ptw_latency, immu_perf.ptw_walks, immu_perf.ptw_latency})
`endif

    // Merge the MMU tlb buses onto the one cluster-facing bus.
    VX_tlb_bus_arb #(
        .NUM_INPUTS  (SOCKET_NUM_MMUS),
        .ID_WIDTH_IN (L1_TLB_ID_WIDTH),
        .OUT_BUF     (3)
    ) tlb_socket_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (socket_tlb_bus_if),
        .bus_out_if (cluster_tlb_bus_if)
    );

`else
    // No-VM passthrough: cache-side buses mirror the core-side buses.
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS; ++i) begin : g_dcache_phys_passthru
        VX_mem_bus_connect dcache_phys_bus_connect (
            .bus_in_if  (per_core_dcache_bus_if[i]),
            .bus_out_if (dcache_phys_bus_if[i])
        );
    end
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE * ICACHE_NUM_REQS; ++i) begin : g_icache_phys_passthru
        VX_mem_bus_connect icache_phys_bus_connect (
            .bus_in_if  (per_core_icache_bus_if[i]),
            .bus_out_if (icache_phys_bus_if[i])
        );
    end
`endif

    ///////////////////////////////////////////////////////////////////////////

    // DCR fan-out — cores first, then socket-resident unit consumers
    // (TEX units, DXA). Declared before its consumers below.
    localparam SOCKET_NUM_DCR_TEX  = `VX_CFG_EXT_TEX_ENABLED * `VX_CFG_NUM_TEX_CORES;
    localparam SOCKET_NUM_DCR_RTU  = `VX_CFG_EXT_RTU_ENABLED * `VX_CFG_NUM_RTU_CORES;
    localparam SOCKET_NUM_DCR_REQS = `VX_CFG_SOCKET_SIZE + SOCKET_NUM_DCR_TEX + `VX_CFG_EXT_DXA_ENABLED
                                   + SOCKET_NUM_DCR_RTU;
`ifdef VX_CFG_EXT_TEX_ENABLE
    localparam SOCKET_DCR_TEX_BASE = `VX_CFG_SOCKET_SIZE;
`endif
`ifdef VX_CFG_EXT_DXA_ENABLE
    localparam SOCKET_DCR_DXA_IDX  = `VX_CFG_SOCKET_SIZE + SOCKET_NUM_DCR_TEX;
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    localparam SOCKET_DCR_RTU_BASE = `VX_CFG_SOCKET_SIZE + SOCKET_NUM_DCR_TEX + `VX_CFG_EXT_DXA_ENABLED;
`endif

    VX_dcr_bus_if per_core_dcr_bus_if[SOCKET_NUM_DCR_REQS]();
    VX_dcr_arb #(
        .NUM_REQS    (SOCKET_NUM_DCR_REQS),
        .REQ_OUT_BUF ((SOCKET_NUM_DCR_REQS > 1) ? 1 : 0),
        .RSP_OUT_BUF ((SOCKET_NUM_DCR_REQS > 1) ? 1 : 0)
    ) dcr_core_arb (
        .clk        (clk),
        .reset      (reset),
    `ifdef VX_CFG_VM_ENABLE
        .bus_in_if  (socket_dcr_bus_if),
    `else
        .bus_in_if  (dcr_bus_if),
    `endif
        .bus_out_if (per_core_dcr_bus_if)
    );

    ///////////////////////////////////////////////////////////////////////////
    // TEX — socket-resident texture units + private tcache
    ///////////////////////////////////////////////////////////////////////////

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (TEX_CORE_TAG_WIDTH)
    ) per_core_tex_bus_if[`VX_CFG_SOCKET_SIZE]();

    VX_tex_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (TEX_REQ_ARB1_TAG_WIDTH)
    ) tex_bus_if [`VX_CFG_NUM_TEX_CORES] ();

    VX_tex_bus_arb #(
        .NUM_INPUTS  (`VX_CFG_SOCKET_SIZE),
        .NUM_LANES   (`VX_CFG_NUM_SFU_LANES),
        .NUM_OUTPUTS (`VX_CFG_NUM_TEX_CORES),
        .TAG_WIDTH   (TEX_CORE_TAG_WIDTH),
        .ARBITER     ("R"),
        .OUT_BUF_REQ ((`VX_CFG_SOCKET_SIZE != `VX_CFG_NUM_TEX_CORES) ? 3 : 0), // register request fan-in
        .OUT_BUF_RSP ((`VX_CFG_SOCKET_SIZE != `VX_CFG_NUM_TEX_CORES) ? 3 : 0)  // register response distribution (skid registers the core-facing rsp and its backward ready)
    ) tex_socket_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_core_tex_bus_if),
        .bus_out_if (tex_bus_if)
    );

    VX_mem_bus_if #(
        .DATA_SIZE (TCACHE_WORD_SIZE),
        .TAG_WIDTH (TCACHE_TAG_WIDTH)
    ) tcache_bus_if [`VX_CFG_NUM_TEX_CORES * TCACHE_NUM_REQS] ();

`ifdef PERF_ENABLE
    VX_tex_perf_if per_core_tex_perf_if [`VX_CFG_NUM_TEX_CORES] ();
`endif

    // the tcache flush also empties the TEX cores' descriptor slots (assigned
    // with the flush below)
    wire tex_desc_flush;

    for (genvar i = 0; i < `VX_CFG_NUM_TEX_CORES; ++i) begin : g_tex_core
        VX_tex_core #(
            .INSTANCE_ID (`SFORMATF(("%s-tex%0d", INSTANCE_ID, i))),
            .NUM_LANES   (`VX_CFG_NUM_SFU_LANES),
            .TAG_WIDTH   (TEX_REQ_ARB1_TAG_WIDTH)
        ) tex_core (
            `SCOPE_IO_BIND (scope_tex + i)
            .clk          (clk),
            .reset        (reset),
        `ifdef PERF_ENABLE
            .perf_tex_if  (per_core_tex_perf_if[i]),
        `endif
            .dcr_bus_if   (per_core_dcr_bus_if[SOCKET_DCR_TEX_BASE + i]),
            .desc_flush   (tex_desc_flush),
            .tex_bus_if   (tex_bus_if[i]),
            .cache_bus_if (tcache_bus_if[i * TCACHE_NUM_REQS +: TCACHE_NUM_REQS])
        );
    end

`ifdef PERF_ENABLE
    // Sum per-unit TEX counters across the socket. Verilator forbids
    // dynamic indexing into an interface array, so first copy each interface
    // member into a packed wire array via a genvar, then sum.
    wire [`VX_CFG_NUM_TEX_CORES-1:0][PERF_CTR_BITS-1:0] tex_mr_w, tex_ml_w, tex_sc_w;
    for (genvar i = 0; i < `VX_CFG_NUM_TEX_CORES; ++i) begin : g_tex_perf_pack
        assign tex_mr_w[i] = per_core_tex_perf_if[i].mem_reads;
        assign tex_ml_w[i] = per_core_tex_perf_if[i].mem_latency;
        assign tex_sc_w[i] = per_core_tex_perf_if[i].stall_cycles;
    end
    tex_perf_t tex_perf_sum;
    always @(*) begin
        tex_perf_sum = '0;
        for (int i = 0; i < `VX_CFG_NUM_TEX_CORES; ++i) begin
            tex_perf_sum.mem_reads    = tex_perf_sum.mem_reads    + tex_mr_w[i];
            tex_perf_sum.mem_latency  = tex_perf_sum.mem_latency  + tex_ml_w[i];
            tex_perf_sum.stall_cycles = tex_perf_sum.stall_cycles + tex_sc_w[i];
        end
    end
    assign socket_tex_perf = tex_perf_sum;
`endif

    VX_mem_bus_if #(
        .DATA_SIZE (TCACHE_LINE_SIZE),
        .TAG_WIDTH (TCACHE_MEM_TAG_WIDTH)
    ) tcache_mem_bus_tmp_if [TCACHE_MEM_PORTS] ();

    // Cache-side bus with the +1 flush-tag bit (port 0 carries it through
    // VX_dcr_flush; ports 1..N-1 zero-extend their tags into the same width).
    VX_mem_bus_if #(
        .DATA_SIZE (TCACHE_WORD_SIZE),
        .TAG_WIDTH (TCACHE_BUS_TAG_WIDTH)
    ) tcache_flushable_bus_if [`VX_CFG_NUM_TEX_CORES * TCACHE_NUM_REQS] ();

    VX_dcr_flush_if tcache_flush_if();

    VX_dcr_flush #(
        .WORD_SIZE   (TCACHE_WORD_SIZE),
        .TAG_WIDTH   (TCACHE_TAG_WIDTH),
        .REQ_OUT_BUF (3) // register cache-request master boundary; rsp registered by cache CORE_OUT_BUF
    ) tcache_dcr_flush (
        .clk          (clk),
        .reset        (reset),
        .dcr_flush_if (tcache_flush_if),
        .flush_op     (FENCE_OP_FULL),
        .core_bus_if  (tcache_bus_if[0]),
        .cache_bus_if (tcache_flushable_bus_if[0])
    );

    for (genvar i = 1; i < `VX_CFG_NUM_TEX_CORES * TCACHE_NUM_REQS; ++i) begin : g_tcache_passthru
        VX_mem_bus_connect #(
            .UUID_TAG (0)
        ) tcache_flushable_bus_connect (
            .bus_in_if  (tcache_bus_if[i]),
            .bus_out_if (tcache_flushable_bus_if[i])
        );
    end

    VX_cache_cluster #(
        .INSTANCE_ID    (`SFORMATF(("%s-tcache", INSTANCE_ID))),
        .NUM_UNITS      (`VX_CFG_NUM_TCACHES),
        .NUM_INPUTS     (`VX_CFG_NUM_TEX_CORES),
        .TAG_SEL_IDX    (0),
        .CACHE_SIZE     (`VX_CFG_TCACHE_SIZE),
        .LINE_SIZE      (TCACHE_LINE_SIZE),
        .NUM_BANKS      (`VX_CFG_TCACHE_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_TCACHE_NUM_WAYS),
        .WORD_SIZE      (TCACHE_WORD_SIZE),
        .NUM_REQS       (TCACHE_NUM_REQS),
        .MEM_PORTS      (TCACHE_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_TCACHE_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_TCACHE_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_TCACHE_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_TCACHE_MREQ_SIZE),
        .TAG_WIDTH      (TCACHE_BUS_TAG_WIDTH),
        .WRITE_ENABLE   (0),
        .WRITEBACK      (0),
        .DIRTY_BYTES    (0),
        .NC_ENABLE      (0),
        // read-only: no dirty data, and the dcache's flush walks the shared levels
        .FLUSH_FORWARD  (0),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3)
    ) tcache (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .cache_perf     (socket_tcache_perf),
    `endif
        .core_bus_if    (tcache_flushable_bus_if),
        .mem_bus_if     (tcache_mem_bus_tmp_if),
        .req_empty      (tcache_req_empty)
    );
`endif // VX_CFG_EXT_TEX_ENABLE

    ///////////////////////////////////////////////////////////////////////////
    // RTU — socket-resident ray-traversal units + private rtcache
    ///////////////////////////////////////////////////////////////////////////

`ifdef VX_CFG_EXT_RTU_ENABLE
    // How many cores share one RTU. Its beats name their source core with this many
    // bits, which is what keeps two cores' identically numbered warps apart in the
    // RTU's ray staging (see VX_rtu_bus_if.req_data_t.src).
    localparam RTU_CORES_PER_RTU = `VX_CFG_SOCKET_SIZE / `VX_CFG_NUM_RTU_CORES;
    localparam RTU_SRC_WIDTH     = `UP(arb_sel_bits(RTU_CORES_PER_RTU, 1));

    VX_rtu_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (RTU_CORE_TAG_WIDTH),
        .SRC_WIDTH (1)   // a core does not know its own index; the arbiter fills it in
    ) per_core_rtu_bus_if[`VX_CFG_SOCKET_SIZE]();

    VX_rtu_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (RTU_REQ_ARB1_TAG_WIDTH),
        .SRC_WIDTH (RTU_SRC_WIDTH)
    ) rtu_bus_if [`VX_CFG_NUM_RTU_CORES] ();

    VX_rtu_bus_arb #(
        .NUM_INPUTS  (`VX_CFG_SOCKET_SIZE),
        .NUM_LANES   (`VX_CFG_NUM_SFU_LANES),
        .NUM_OUTPUTS (`VX_CFG_NUM_RTU_CORES),
        .TAG_WIDTH   (RTU_CORE_TAG_WIDTH),
        .ARBITER     ("R"),
        // The arm may be buffered: it does not mean "the RTU has taken your ray"
        // (the RTU stages a ray per {src, wid}), so registering it cannot let a
        // TRACE retire into somebody else's traversal. See VX_rtu_bus_slice.
        .OUT_BUF_ARM ((`VX_CFG_SOCKET_SIZE != `VX_CFG_NUM_RTU_CORES) ? 3 : 0),
        .OUT_BUF_REQ ((`VX_CFG_SOCKET_SIZE != `VX_CFG_NUM_RTU_CORES) ? 3 : 0),
        .OUT_BUF_WIN ((`VX_CFG_SOCKET_SIZE != `VX_CFG_NUM_RTU_CORES) ? 3 : 0)
    ) rtu_socket_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_core_rtu_bus_if),
        .bus_out_if (rtu_bus_if)
    );

    VX_mem_bus_if #(
        .DATA_SIZE (RTCACHE_WORD_SIZE),
        .TAG_WIDTH (RTCACHE_TAG_WIDTH)
    ) rtcache_bus_if [`VX_CFG_NUM_RTU_CORES * RTCACHE_NUM_REQS] ();

`ifdef PERF_ENABLE
    rtu_perf_t [`VX_CFG_NUM_RTU_CORES-1:0] per_core_rtu_perf;
`endif

    for (genvar i = 0; i < `VX_CFG_NUM_RTU_CORES; ++i) begin : g_rtu_core
        // Alias the DCR array element onto a scalar interface (see the DXA's).
        VX_dcr_bus_if rtu_dcr_bus_if();
        assign rtu_dcr_bus_if.req_valid = per_core_dcr_bus_if[SOCKET_DCR_RTU_BASE + i].req_valid;
        assign rtu_dcr_bus_if.req_data  = per_core_dcr_bus_if[SOCKET_DCR_RTU_BASE + i].req_data;
        assign per_core_dcr_bus_if[SOCKET_DCR_RTU_BASE + i].rsp_valid = rtu_dcr_bus_if.rsp_valid;
        assign per_core_dcr_bus_if[SOCKET_DCR_RTU_BASE + i].rsp_data  = rtu_dcr_bus_if.rsp_data;

        VX_rtu_core #(
            .INSTANCE_ID     (`SFORMATF(("%s-rtu%0d", INSTANCE_ID, i))),
            .NUM_LANES       (`VX_CFG_NUM_SFU_LANES),
            .NUM_SRCS        (RTU_CORES_PER_RTU),
            .TAG_WIDTH       (RTU_REQ_ARB1_TAG_WIDTH),
            .CACHE_DATA_SIZE (RTCACHE_WORD_SIZE),
            .CACHE_TAG_WIDTH (RTCACHE_TAG_WIDTH)
        ) rtu_core (
            .clk          (clk),
            .reset        (reset),
            .core_base    (CORE_ID_WIDTH'(socket_id * `VX_CFG_SOCKET_SIZE) + CORE_ID_WIDTH'(i * RTU_CORES_PER_RTU)),
            .dcr_bus_if   (rtu_dcr_bus_if),
        `ifdef PERF_ENABLE
            .perf_rtu     (per_core_rtu_perf[i]),
        `endif
            .rtu_bus_if   (rtu_bus_if[i]),
            .cache_bus_if (rtcache_bus_if[i * RTCACHE_NUM_REQS])
        );
    end

`ifdef PERF_ENABLE
    // Every rtu_perf_t field is one PERF_CTR_BITS counter: sum them field-wise.
    localparam RTU_PERF_FIELDS = $bits(rtu_perf_t) / PERF_CTR_BITS;
    wire [`VX_CFG_NUM_RTU_CORES-1:0][RTU_PERF_FIELDS-1:0][PERF_CTR_BITS-1:0] rtu_perf_w = per_core_rtu_perf;
    reg [RTU_PERF_FIELDS-1:0][PERF_CTR_BITS-1:0] rtu_perf_sum;
    always @(*) begin
        rtu_perf_sum = '0;
        for (integer i = 0; i < `VX_CFG_NUM_RTU_CORES; ++i) begin
            for (integer f = 0; f < RTU_PERF_FIELDS; ++f) begin
                rtu_perf_sum[f] = rtu_perf_sum[f] + rtu_perf_w[i][f];
            end
        end
    end
    assign socket_rtu_perf = rtu_perf_sum;
`endif

    VX_mem_bus_if #(
        .DATA_SIZE (RTCACHE_LINE_SIZE),
        .TAG_WIDTH (RTCACHE_MEM_TAG_WIDTH)
    ) rtcache_mem_bus_tmp_if [RTCACHE_MEM_PORTS] ();

    VX_mem_bus_if #(
        .DATA_SIZE (RTCACHE_WORD_SIZE),
        .TAG_WIDTH (RTCACHE_BUS_TAG_WIDTH)
    ) rtcache_flushable_bus_if [`VX_CFG_NUM_RTU_CORES * RTCACHE_NUM_REQS] ();

    VX_dcr_flush_if rtcache_flush_if();

    VX_dcr_flush #(
        .WORD_SIZE   (RTCACHE_WORD_SIZE),
        .TAG_WIDTH   (RTCACHE_TAG_WIDTH),
        .REQ_OUT_BUF (3) // register cache-request master boundary; rsp registered by cache CORE_OUT_BUF
    ) rtcache_dcr_flush (
        .clk          (clk),
        .reset        (reset),
        .dcr_flush_if (rtcache_flush_if),
        .flush_op     (FENCE_OP_FULL),
        .core_bus_if  (rtcache_bus_if[0]),
        .cache_bus_if (rtcache_flushable_bus_if[0])
    );

    for (genvar i = 1; i < `VX_CFG_NUM_RTU_CORES * RTCACHE_NUM_REQS; ++i) begin : g_rtcache_passthru
        VX_mem_bus_connect #(
            .UUID_TAG (0)
        ) rtcache_flushable_bus_connect (
            .bus_in_if  (rtcache_bus_if[i]),
            .bus_out_if (rtcache_flushable_bus_if[i])
        );
    end

    VX_cache_cluster #(
        .INSTANCE_ID    (`SFORMATF(("%s-rtcache", INSTANCE_ID))),
        .NUM_UNITS      (`VX_CFG_NUM_RTCACHES),
        .NUM_INPUTS     (`VX_CFG_NUM_RTU_CORES),
        .TAG_SEL_IDX    (0),
        .CACHE_SIZE     (`VX_CFG_RTCACHE_SIZE),
        .LINE_SIZE      (RTCACHE_LINE_SIZE),
        .NUM_BANKS      (`VX_CFG_RTCACHE_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_RTCACHE_NUM_WAYS),
        .WORD_SIZE      (RTCACHE_WORD_SIZE),
        .NUM_REQS       (RTCACHE_NUM_REQS),
        .MEM_PORTS      (RTCACHE_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_RTCACHE_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_RTCACHE_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_RTCACHE_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_RTCACHE_MREQ_SIZE),
        .TAG_WIDTH      (RTCACHE_BUS_TAG_WIDTH),
        .WRITE_ENABLE   (1),   // a trace's spill record goes out through it
        .WRITEBACK      (0),
        .DIRTY_BYTES    (0),
        .NC_ENABLE      (0),
        // read-only: no dirty data, and the dcache's flush walks the shared levels
        .FLUSH_FORWARD  (0),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3)
    ) rtcache (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .cache_perf     (socket_rtcache_perf),
    `endif
        .core_bus_if    (rtcache_flushable_bus_if),
        .mem_bus_if     (rtcache_mem_bus_tmp_if),
        .req_empty      (rtcache_req_empty)
    );
`endif // VX_CFG_EXT_RTU_ENABLE

    ///////////////////////////////////////////////////////////////////////////
    // DXA — socket-resident transfer engine
    ///////////////////////////////////////////////////////////////////////////

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if per_core_dxa_req_bus_if[`VX_CFG_SOCKET_SIZE]();

    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
        .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
    ) dxa_gmem_bus_if[DXA_GMEM_PORTS]();
    `STATIC_ASSERT(DXA_LANES <= L1_MEM_PORTS, ("a DXA issue lane per socket memory port"))
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    wire dxa_busy;
`endif

    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) dxa_lmem_bus_if[1]();

    // Alias the DXA's DCR array element onto a scalar interface via signal
    // assigns. A constant array index in a modport binding is rejected by
    // sv2v; aliasing moves the index out of that context. Pure net joins.
    VX_dcr_bus_if dxa_dcr_bus_if();
    assign dxa_dcr_bus_if.req_valid                          = per_core_dcr_bus_if[SOCKET_DCR_DXA_IDX].req_valid;
    assign dxa_dcr_bus_if.req_data                           = per_core_dcr_bus_if[SOCKET_DCR_DXA_IDX].req_data;
    assign per_core_dcr_bus_if[SOCKET_DCR_DXA_IDX].rsp_valid = dxa_dcr_bus_if.rsp_valid;
    assign per_core_dcr_bus_if[SOCKET_DCR_DXA_IDX].rsp_data  = dxa_dcr_bus_if.rsp_data;

    VX_dxa_core #(
        .INSTANCE_ID    (`SFORMATF(("%s-dxa", INSTANCE_ID))),
        .NUM_REQS       (`VX_CFG_SOCKET_SIZE),
        .GMEM_OUT_PORTS (DXA_GMEM_PORTS)
    ) dxa_core (
        .clk              (clk),
        .reset            (reset),
    `ifdef PERF_ENABLE
        .dxa_perf         (dxa_core_perf),
    `endif
        .dcr_bus_if       (dxa_dcr_bus_if),
        .req_bus_if       (per_core_dxa_req_bus_if),
        .smem_bus_if      (dxa_lmem_bus_if),
        .gmem_bus_if      (dxa_gmem_bus_if),
    `ifdef VX_CFG_EXT_DXA_S2G_ENABLE
        .busy             (dxa_busy)
    `else
        `UNUSED_PIN (busy)
    `endif
    );

    // Route DXA lmem requests to per-core buses by the core named in the tag.
    // Tag value layout: {core_id[NC_BITS-1:0], engine_value[0]}, core_id being
    // the cluster-local index, so the core within this socket is core_id % SOCKET_SIZE.
    localparam DXA_LMEM_CORE_LOCAL_BITS = `CLOG2(`VX_CFG_SOCKET_SIZE);
    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) per_core_dxa_lmem_bus_if[`VX_CFG_SOCKET_SIZE]();

    wire [`UP(DXA_LMEM_CORE_LOCAL_BITS)-1:0] dxa_lmem_core_sel;
    if (`VX_CFG_SOCKET_SIZE > 1) begin : g_dxa_lmem_sel
        assign dxa_lmem_core_sel = DXA_LMEM_CORE_LOCAL_BITS'(dxa_lmem_bus_if[0].req_data.tag.value[1 +: NC_BITS] % `VX_CFG_SOCKET_SIZE);
    end else begin : g_dxa_lmem_sel
        assign dxa_lmem_core_sel = '0;
    end

    VX_mem_bus_switch #(
        .NUM_INPUTS  (1),
        .NUM_OUTPUTS (`VX_CFG_SOCKET_SIZE),
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W),
        .REQ_OUT_BUF ((`VX_CFG_SOCKET_SIZE > 1) ? 3 : 0), // register the per-core DXA lmem request fan-out
        .RSP_OUT_BUF ((`VX_CFG_SOCKET_SIZE > 1) ? 3 : 0)  // register its response (skid registers rsp and its backward ready)
    ) dxa_lmem_core_switch (
        .clk        (clk),
        .reset      (reset),
        .bus_sel    (dxa_lmem_core_sel),
        .bus_in_if  (dxa_lmem_bus_if),
        .bus_out_if (per_core_dxa_lmem_bus_if)
    );
`endif // VX_CFG_EXT_DXA_ENABLE

`ifdef SOCKET_UNIT_MMU_ENABLE
    ///////////////////////////////////////////////////////////////////////////
    // Socket unit MMU — translates the socket-resident units' memory ports
    // (tcache and rtcache misses, DXA gmem reads and tensor-store writes)
    // between them and the socket memory arbiter, so the unit caches are
    // virtually indexed and tagged. Its own TLB keeps texture, BVH and tensor
    // streams from evicting the dTLB's entries, and its misses ride the third
    // socket tlb_bus.
    ///////////////////////////////////////////////////////////////////////////

    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
        .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
    ) unit_mem_bus_if[UMMU_NUM_REQS]();

    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
        .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
    ) unit_phys_bus_if[UMMU_NUM_REQS]();


`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_mem_bus_connect unit_mem_bus_ummu_tcache_idx_connect (
        .bus_in_if  (tcache_mem_bus_tmp_if[0]),
        .bus_out_if (unit_mem_bus_if[UMMU_TCACHE_IDX])
    );
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_mem_bus_connect unit_mem_bus_ummu_rtcache_idx_connect (
        .bus_in_if  (rtcache_mem_bus_tmp_if[0]),
        .bus_out_if (unit_mem_bus_if[UMMU_RTCACHE_IDX])
    );
`endif
`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_mem_bus_connect unit_mem_bus_ummu_dxa_idx_connect (
        .bus_in_if  (dxa_gmem_bus_if[0]),
        .bus_out_if (unit_mem_bus_if[UMMU_DXA_IDX])
    );
`endif

    VX_mmu_fault_if ummu_fault_if();

    // The rtcache writes a trace's spill record and the DXA a tensor store's
    // lines, so with either the MMU carries write data.
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    localparam UMMU_WRITE_ENABLE = 1;
`else
    localparam UMMU_WRITE_ENABLE = `VX_CFG_EXT_RTU_ENABLED;
`endif

`ifdef PERF_ENABLE
    mmu_perf_t ummu_perf;
    `UNUSED_VAR (ummu_perf)
`endif

    VX_mmu #(
        .INSTANCE_ID  ("ummu"),
        .NUM_REQS     (UMMU_NUM_REQS),
        .TLB_SIZE     (`VX_CFG_UTLB_SIZE),
        .EXEC_SIDE    (0),
        .WRITE_ENABLE (UMMU_WRITE_ENABLE),
        .FLUSH_ORDER  (0),  // the tcache and rtcache forward no flush, the DXA sends none
        .RSP_OUT_BUF  (2),
        .ALWAYS_JOIN  (1),
        .DATA_SIZE    (`VX_CFG_L2_WORD_SIZE),
        .TAG_WIDTH    (SOCKET_MEM_TAG_WIDTH)
    ) ummu (
        .clk         (clk),
        .reset       (reset),
        .vm_active   (vm_active),
    `ifdef PERF_ENABLE
        .mmu_perf    (ummu_perf),
    `endif
        .core_bus_if (unit_mem_bus_if),
        .mem_bus_if  (unit_phys_bus_if),
        .tlb_bus_if  (socket_tlb_bus_if[2]),
        .flush_if    (ummu_flush_if),
        .fault_if    (ummu_fault_if),
        `UNUSED_PIN (lane_idle),
        .empty       (ummu_empty)
    );

`ifdef VX_CFG_EXT_DXA_ENABLE
    // The DXA lanes share the MMU port: after it, a request goes to its lane's
    // memory port by the lane bit at the tag's LSB (the DXA's merge put it there),
    // and the lanes' responses merge back round robin. No buffer either way.
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
    ) dxa_phys_bus_if[DXA_LANES]();
    if (DXA_LANES > 1) begin : g_dxa_lane_split
        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
        ) dxa_ummu_out_if[1]();
        VX_mem_bus_connect dxa_ummu_out_connect (
            .bus_in_if  (unit_phys_bus_if[UMMU_DXA_IDX]),
            .bus_out_if (dxa_ummu_out_if[0])
        );
        wire [`CLOG2(DXA_LANES)-1:0] dxa_lane_sel = dxa_ummu_out_if[0].req_data.tag.value[`CLOG2(DXA_LANES)-1:0];
        VX_mem_bus_switch #(
            .NUM_INPUTS  (1),
            .NUM_OUTPUTS (DXA_LANES),
            .DATA_SIZE   (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH   (SOCKET_MEM_TAG_WIDTH),
            .ARBITER     ("R"),
            .REQ_OUT_BUF (0),
            .RSP_OUT_BUF (0)
        ) dxa_lane_switch (
            .clk        (clk),
            .reset      (reset),
            .bus_sel    (dxa_lane_sel),
            .bus_in_if  (dxa_ummu_out_if),
            .bus_out_if (dxa_phys_bus_if)
        );
    end else begin : g_dxa_lane_one
        VX_mem_bus_connect dxa_phys_connect (
            .bus_in_if  (unit_phys_bus_if[UMMU_DXA_IDX]),
            .bus_out_if (dxa_phys_bus_if[0])
        );
    end
`endif

    // Faults are reported by the cluster walker, as for the dMMU/iMMU.
    `UNUSED_VAR (ummu_fault_if.valid)
    `UNUSED_VAR (ummu_fault_if.va)
    `UNUSED_VAR (ummu_fault_if.access)
    `UNUSED_VAR (ummu_fault_if.amo)

`ifndef EXT_GFX_ANY_ENABLE
    // no unit cache to invalidate
    assign ucache_flush_if.done = 1'b1;
    `UNUSED_VAR (ucache_flush_if.req)
`endif
`endif // SOCKET_UNIT_MMU_ENABLE

    ///////////////////////////////////////////////////////////////////////////

    wire mem_arb_empty;

    // The icache and dcache memory ports on the L2 word: a narrower L1 sector
    // rides its slot of the word.
    VX_mem_bus_if #(
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (ICACHE_MEM_TAG_WIDTH + L1_MEM_SLOT_BITS)
    ) icache_l2_bus_if[1]();

    VX_mem_bus_if #(
        .DATA_SIZE (L2_WORD_SIZE),
        .TAG_WIDTH (DCACHE_MEM_TAG_WIDTH + L1_MEM_SLOT_BITS)
    ) dcache_l2_bus_if[L1_MEM_PORTS]();

    VX_mem_bus_widen icache_widen (
        .bus_in_if  (icache_mem_bus_if[0]),
        .bus_out_if (icache_l2_bus_if[0])
    );

    for (genvar i = 0; i < L1_MEM_PORTS; ++i) begin : g_l1_l2_bus
        VX_mem_bus_widen dcache_widen (
            .bus_in_if  (dcache_mem_bus_if[i]),
            .bus_out_if (dcache_l2_bus_if[i])
        );
    end

    // L2-facing memory ports. Port 0 arbitrates icache and dcache with the
    // socket-resident units' memory ports (tcache, rtcache, DXA gmem) as
    // peers; priority order keeps icache first and DXA bulk traffic last so
    // it cannot starve core fetch/load traffic. Ports 1.. carry the extra
    // dcache banks straight through, each with DXA issue lane i (DXA_ISSUE_WIDTH)
    // behind it.
    for (genvar i = 0; i < L1_MEM_PORTS; ++i) begin : g_mem_bus_if
        if (i == 0) begin : g_i0
            VX_mem_bus_if #(
                .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
            ) socket_arb_in_if[SOCKET_MEM_ARB_REQS]();

            VX_mem_bus_if #(
                .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
            ) socket_arb_out_if[1]();

            VX_mem_bus_connect socket_arb_in_icache_mem_arb_idx_connect (
                .bus_in_if  (icache_l2_bus_if[0]),
                .bus_out_if (socket_arb_in_if[ICACHE_MEM_ARB_IDX])
            );
            VX_mem_bus_connect socket_arb_in_dcache_mem_arb_idx_connect (
                .bus_in_if  (dcache_l2_bus_if[0]),
                .bus_out_if (socket_arb_in_if[DCACHE_MEM_ARB_IDX])
            );
        `ifdef SOCKET_UNIT_MMU_ENABLE
        `ifdef VX_CFG_EXT_TEX_ENABLE
            VX_mem_bus_connect socket_arb_in_tcache_mem_arb_idx_connect (
                .bus_in_if  (unit_phys_bus_if[UMMU_TCACHE_IDX]),
                .bus_out_if (socket_arb_in_if[TCACHE_MEM_ARB_IDX])
            );
        `endif
        `ifdef VX_CFG_EXT_RTU_ENABLE
            VX_mem_bus_connect socket_arb_in_rtcache_mem_arb_idx_connect (
                .bus_in_if  (unit_phys_bus_if[UMMU_RTCACHE_IDX]),
                .bus_out_if (socket_arb_in_if[RTCACHE_MEM_ARB_IDX])
            );
        `endif
        `ifdef VX_CFG_EXT_DXA_ENABLE
            VX_mem_bus_connect socket_arb_in_dxa_mem_arb_idx_connect (
                .bus_in_if  (dxa_phys_bus_if[0]),
                .bus_out_if (socket_arb_in_if[DXA_MEM_ARB_IDX])
            );
        `endif
        `else
        `ifdef VX_CFG_EXT_TEX_ENABLE
            VX_mem_bus_connect socket_arb_in_tcache_mem_arb_idx_connect (
                .bus_in_if  (tcache_mem_bus_tmp_if[0]),
                .bus_out_if (socket_arb_in_if[TCACHE_MEM_ARB_IDX])
            );
        `endif
        `ifdef VX_CFG_EXT_RTU_ENABLE
            VX_mem_bus_connect socket_arb_in_rtcache_mem_arb_idx_connect (
                .bus_in_if  (rtcache_mem_bus_tmp_if[0]),
                .bus_out_if (socket_arb_in_if[RTCACHE_MEM_ARB_IDX])
            );
        `endif
        `ifdef VX_CFG_EXT_DXA_ENABLE
            VX_mem_bus_connect socket_arb_in_dxa_mem_arb_idx_connect (
                .bus_in_if  (dxa_gmem_bus_if[0]),
                .bus_out_if (socket_arb_in_if[DXA_MEM_ARB_IDX])
            );
        `endif
        `endif

            VX_mem_bus_arb #(
                .NUM_INPUTS (SOCKET_MEM_ARB_REQS),
                .NUM_OUTPUTS(1),
                .DATA_SIZE  (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH  (SOCKET_MEM_TAG_WIDTH),
                .TAG_SEL_IDX(0),
                .ARBITER    ("P"), // icache first, DXA last
                .REQ_OUT_BUF(3),
                .RSP_OUT_BUF(3)
            ) mem_arb (
                .clk        (clk),
                .reset      (reset),
                .bus_in_if  (socket_arb_in_if),
                .bus_out_if (socket_arb_out_if)
            );

            wire [SOCKET_MEM_ARB_REQS-1:0] arb_in_fire;
            for (genvar j = 0; j < SOCKET_MEM_ARB_REQS; ++j) begin : g_arb_in_fire
                assign arb_in_fire[j] = socket_arb_in_if[j].req_valid && socket_arb_in_if[j].req_ready;
            end
            VX_mem_req_pending #(
                .NUM_INPUTS  (SOCKET_MEM_ARB_REQS),
                .NUM_OUTPUTS (1)
            ) mem_arb_pending (
                .clk      (clk),
                .reset    (reset),
                .in_fire  (arb_in_fire),
                .out_fire (socket_arb_out_if[0].req_valid && socket_arb_out_if[0].req_ready),
                .empty    (mem_arb_empty)
            );

            VX_mem_bus_connect mem_bus_0_connect (
                .bus_in_if  (socket_arb_out_if[0]),
                .bus_out_if (mem_bus_if[0])
            );
        end else begin : g_i
            VX_mem_bus_if #(
                .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
                .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
            ) l1_mem_arb_bus_if();

        `ifdef VX_CFG_EXT_DXA_ENABLE
            if (i < DXA_LANES) begin : g_dxa_lane
                // DXA lane i shares the port behind dcache bank i: a fixed-
                // priority 2:1 arbiter with no buffer, so a dcache request
                // passes in the cycle it comes, as without the lane, and the
                // lane takes the cycles the bank leaves. The response returns
                // by the arbiter's tag bit.
                VX_mem_bus_if #(
                    .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
                    .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
                ) lane_arb_in_if[2]();
                VX_mem_bus_if #(
                    .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
                    .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH + 1)
                ) lane_arb_out_if[1]();
                VX_mem_bus_connect lane_dcache_connect (
                    .bus_in_if  (dcache_mem_bus_if[i]),
                    .bus_out_if (lane_arb_in_if[0])
                );
            `ifdef SOCKET_UNIT_MMU_ENABLE
                VX_mem_bus_connect lane_dxa_connect (
                    .bus_in_if  (dxa_phys_bus_if[i]),
                    .bus_out_if (lane_arb_in_if[1])
                );
            `else
                VX_mem_bus_connect lane_dxa_connect (
                    .bus_in_if  (dxa_gmem_bus_if[i]),
                    .bus_out_if (lane_arb_in_if[1])
                );
            `endif
                VX_mem_bus_arb #(
                    .NUM_INPUTS (2),
                    .NUM_OUTPUTS(1),
                    .DATA_SIZE  (`VX_CFG_L1_LINE_SIZE),
                    .TAG_WIDTH  (SOCKET_MEM_TAG_WIDTH),
                    .TAG_SEL_IDX(0),
                    .ARBITER    ("P"), // dcache first
                    .REQ_OUT_BUF(0),
                    .RSP_OUT_BUF(0)
                ) lane_arb (
                    .clk        (clk),
                    .reset      (reset),
                    .bus_in_if  (lane_arb_in_if),
                    .bus_out_if (lane_arb_out_if)
                );
                VX_mem_bus_connect lane_out_connect (
                    .bus_in_if  (lane_arb_out_if[0]),
                    .bus_out_if (l1_mem_arb_bus_if)
                );
            end else begin : g_dcache
                VX_mem_bus_connect l1_mem_arb_bus_connect (
                    .bus_in_if  (dcache_mem_bus_if[i]),
                    .bus_out_if (l1_mem_arb_bus_if)
                );
            end
        `else
            VX_mem_bus_connect l1_mem_arb_bus_connect (
                .bus_in_if  (dcache_l2_bus_if[i]),
                .bus_out_if (l1_mem_arb_bus_if)
            );
        `endif
            VX_mem_bus_connect mem_bus_connect (
                .bus_in_if  (l1_mem_arb_bus_if),
                .bus_out_if (mem_bus_if[i])
            );
        end
    end

    ///////////////////////////////////////////////////////////////////////////

    // Per dcache lane: none of its requests is held between its core and the
    // dcache, in the dMMU or on the link.
    wire [`VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS-1:0] dcache_path_idle;
`ifdef VX_CFG_VM_ENABLE
    assign dcache_path_idle = dmmu_lane_idle & dcache_link_empty;
`else
    assign dcache_path_idle = dcache_link_empty;
`endif

    wire [`VX_CFG_SOCKET_SIZE-1:0] per_core_busy;
    wire [`VX_CFG_SOCKET_SIZE-1:0][`VX_CFG_NUM_LSU_BLOCKS-1:0] per_core_lsu_busy;
`ifdef EXT_GFX_ANY_ENABLE
    // Core flush requests fan out to the socket-local gfx caches (tcache,
    // rtcache) and up to the cluster (rcache, ocache); each leg's done is
    // level-held (VX_dcr_flush) so the AND below is race-free.
    VX_dcr_flush_if per_core_cluster_flush_if [`VX_CFG_SOCKET_SIZE]();
    wire [`VX_CFG_SOCKET_SIZE-1:0] per_core_cluster_flush_req;
    wire socket_flush_req = (| per_core_cluster_flush_req);
    assign cluster_flush_if.req = socket_flush_req;

    wire tcache_flush_done_w;
    wire rtcache_flush_done_w;
`ifdef SOCKET_UNIT_MMU_ENABLE
    // The unit caches are virtually tagged: the SATP commit invalidates them too.
    wire unit_cache_flush_req = ucache_flush_if.req;
    assign ucache_flush_if.done = tcache_flush_done_w && rtcache_flush_done_w;
`else
    wire unit_cache_flush_req = 1'b0;
`endif
`ifndef VX_CFG_EXT_TEX_ENABLE
`ifndef VX_CFG_EXT_RTU_ENABLE
    `UNUSED_VAR (unit_cache_flush_req) // no socket-resident unit cache
`endif
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    assign tcache_flush_if.req = socket_flush_req || unit_cache_flush_req;
    assign tcache_flush_done_w = tcache_flush_if.done;
    assign tex_desc_flush = tcache_flush_if.req;
`else
    assign tcache_flush_done_w = 1'b1;
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    assign rtcache_flush_if.req = socket_flush_req || unit_cache_flush_req;
    assign rtcache_flush_done_w = rtcache_flush_if.done;
`else
    assign rtcache_flush_done_w = 1'b1;
`endif

    for (genvar c = 0; c < `VX_CFG_SOCKET_SIZE; ++c) begin : g_per_core_cluster_flush
        assign per_core_cluster_flush_req[c]      = per_core_cluster_flush_if[c].req;
        assign per_core_cluster_flush_if[c].done  = cluster_flush_if.done & tcache_flush_done_w & rtcache_flush_done_w;
    end
`endif

`ifdef VX_CFG_CLOCK_GATING_ENABLE
    // A core is gated only when this socket sees every port it has: the scope
    // bus and the extension buses are not watched, so a core with one runs free.
    localparam CORE_CG_ENABLE = 1
    `ifdef SCOPE
        && 0
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        && 0
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        && 0
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        && 0
    `endif
    `ifdef EXT_GFX_ANY_ENABLE
        && 0
    `endif
        ;
    wire [`VX_CFG_SOCKET_SIZE-1:0] per_core_cg_busy;
`endif

    // Generate all cores
    for (genvar core_id = 0; core_id < `VX_CFG_SOCKET_SIZE; ++core_id) begin : g_cores
    `ifdef VX_CFG_CLOCK_GATING_ENABLE
        // The core's clock runs while it is busy, while a valid is on any of its
        // ports in either direction (so a waiting handshake completes on both
        // sides), and for the gate's linger after that.
        wire core_clk;
        if (CORE_CG_ENABLE) begin : g_cg
            localparam NUM_WAKE = 2 * DCACHE_NUM_REQS + 2 * ICACHE_NUM_REQS + 5;
            wire [NUM_WAKE-1:0] wake;
            for (genvar j = 0; j < DCACHE_NUM_REQS; ++j) begin : g_dcache
                assign wake[2*j+0] = per_core_dcache_bus_if[core_id * DCACHE_NUM_REQS + j].req_valid;
                assign wake[2*j+1] = per_core_dcache_bus_if[core_id * DCACHE_NUM_REQS + j].rsp_valid;
            end
            for (genvar j = 0; j < ICACHE_NUM_REQS; ++j) begin : g_icache
                assign wake[2*DCACHE_NUM_REQS+2*j+0] = per_core_icache_bus_if[core_id * ICACHE_NUM_REQS + j].req_valid;
                assign wake[2*DCACHE_NUM_REQS+2*j+1] = per_core_icache_bus_if[core_id * ICACHE_NUM_REQS + j].rsp_valid;
            end
            assign wake[NUM_WAKE-5] = per_core_dcr_bus_if[core_id].req_valid;
            assign wake[NUM_WAKE-4] = per_core_dcr_bus_if[core_id].rsp_valid;
            assign wake[NUM_WAKE-3] = per_core_kmu_bus_if[core_id].valid;
            assign wake[NUM_WAKE-2] = per_core_gbar_bus_if[core_id].req_valid;
            assign wake[NUM_WAKE-1] = per_core_gbar_bus_if[core_id].rsp_valid;

            wire clk_en;
            VX_idle_clockgate core_cg (
                .clk_in  (clk),
                .reset   (reset),
                .active  (per_core_cg_busy[core_id] || (| wake)),
                .clk_en  (clk_en),
                .clk_out (core_clk)
            );

            // Each port is checked on its own, so a port missing from wake fires.
            for (genvar j = 0; j < DCACHE_NUM_REQS; ++j) begin : g_dcache_check
                `RUNTIME_ASSERT(clk_en || ~per_core_dcache_bus_if[core_id * DCACHE_NUM_REQS + j].req_valid,
                    ("%t: %s core%0d clock gated with a dcache request", $time, INSTANCE_ID, core_id))
                `RUNTIME_ASSERT(clk_en || ~per_core_dcache_bus_if[core_id * DCACHE_NUM_REQS + j].rsp_valid,
                    ("%t: %s core%0d clock gated with a dcache response", $time, INSTANCE_ID, core_id))
            end
            for (genvar j = 0; j < ICACHE_NUM_REQS; ++j) begin : g_icache_check
                `RUNTIME_ASSERT(clk_en || ~per_core_icache_bus_if[core_id * ICACHE_NUM_REQS + j].req_valid,
                    ("%t: %s core%0d clock gated with an icache request", $time, INSTANCE_ID, core_id))
                `RUNTIME_ASSERT(clk_en || ~per_core_icache_bus_if[core_id * ICACHE_NUM_REQS + j].rsp_valid,
                    ("%t: %s core%0d clock gated with an icache response", $time, INSTANCE_ID, core_id))
            end
            `RUNTIME_ASSERT(clk_en || ~per_core_dcr_bus_if[core_id].req_valid,
                ("%t: %s core%0d clock gated with a DCR request", $time, INSTANCE_ID, core_id))
            `RUNTIME_ASSERT(clk_en || ~per_core_dcr_bus_if[core_id].rsp_valid,
                ("%t: %s core%0d clock gated with a DCR response", $time, INSTANCE_ID, core_id))
            `RUNTIME_ASSERT(clk_en || ~per_core_kmu_bus_if[core_id].valid,
                ("%t: %s core%0d clock gated with a KMU beat", $time, INSTANCE_ID, core_id))
            `RUNTIME_ASSERT(clk_en || ~per_core_gbar_bus_if[core_id].req_valid,
                ("%t: %s core%0d clock gated with a barrier request", $time, INSTANCE_ID, core_id))
            `RUNTIME_ASSERT(clk_en || ~per_core_gbar_bus_if[core_id].rsp_valid,
                ("%t: %s core%0d clock gated with a barrier response", $time, INSTANCE_ID, core_id))
        end else begin : g_no_cg
            assign core_clk = clk;
            `UNUSED_VAR (per_core_cg_busy[core_id])
        end
    `endif

        VX_core #(
            .INSTANCE_ID (`SFORMATF(("%s-core%0d", INSTANCE_ID, core_id)))
        ) core (
            `SCOPE_IO_BIND  (scope_core + core_id)

            .clk            (`GATED_CLK(clk, core_clk)),
            .reset          (reset),
            .core_id        (CORE_ID_WIDTH'(socket_id * `VX_CFG_SOCKET_SIZE) + CORE_ID_WIDTH'(core_id)),

        `ifdef PERF_ENABLE
            .sysmem_perf    (sysmem_perf_tmp),
        `endif

            .dcr_bus_if     (per_core_dcr_bus_if[core_id]),

            .dcache_bus_if  (per_core_dcache_bus_if[core_id * DCACHE_NUM_REQS +: DCACHE_NUM_REQS]),

            .icache_bus_if  (per_core_icache_bus_if[core_id * ICACHE_NUM_REQS +: ICACHE_NUM_REQS]),

        `ifdef VX_CFG_EXT_DXA_ENABLE
            .dxa_req_bus_if (per_core_dxa_req_bus_if[core_id]),
            .dxa_lmem_bus_if(per_core_dxa_lmem_bus_if[core_id]),
        `endif

        `ifdef VX_CFG_EXT_TEX_ENABLE
            .tex_bus_if     (per_core_tex_bus_if[core_id]),
        `endif

        `ifdef VX_CFG_EXT_OM_ENABLE
        `endif

        `ifdef VX_CFG_EXT_RASTER_ENABLE
        `endif

        `ifdef VX_CFG_EXT_RTU_ENABLE
            .rtu_bus_if     (per_core_rtu_bus_if[core_id]),
        `endif

            .dcache_path_drained (& dcache_path_idle[core_id * DCACHE_NUM_REQS +: DCACHE_NUM_REQS]),

        `ifdef EXT_GFX_ANY_ENABLE
            .cluster_flush_if (per_core_cluster_flush_if[core_id]),
        `endif

            .kmu_bus_if     (per_core_kmu_bus_if[core_id]),

            .gbar_bus_if    (per_core_gbar_bus_if[core_id]),

        `ifdef VX_CFG_CLOCK_GATING_ENABLE
            .cg_busy        (per_core_cg_busy[core_id]),
        `endif
            .lsu_busy       (per_core_lsu_busy[core_id]),
            .busy           (per_core_busy[core_id])
        );
    end

    // Launch liveness: a request is covered by its issuer, so busy has no path from
    // the socket's inputs. The cluster covers the launch and DCR beats it presents
    // here; this socket covers the beats resident in its per-core output skids and
    // the cycle a core accepts one, which the core leaves out of its busy. With a
    // single core, the skid is a wire from the input and the cluster covers it.
    localparam BUSY_REG = (`VX_CFG_SOCKET_SIZE > 1);
    wire [`VX_CFG_SOCKET_SIZE-1:0] per_core_kmu_valid;
    wire [`VX_CFG_SOCKET_SIZE-1:0] per_core_kmu_fire;
    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE; ++i) begin : g_kmu_link_valid
        assign per_core_kmu_valid[i] = per_core_kmu_bus_if[i].valid;
        assign per_core_kmu_fire[i]  = per_core_kmu_bus_if[i].valid && per_core_kmu_bus_if[i].ready;
    end
`ifdef VX_CFG_VM_ENABLE
    wire mmu_busy = ~socket_mmu_drained || ~unit_mmu_drained || (| dmmu_in_valid) || (| immu_in_valid);
`else
    wire mmu_busy = 1'b0;
`endif
    // Stores are ack-less, so the cores go idle with their last requests still
    // on the way out; the socket stays busy until none is held on the link to
    // the dcache or in its caches' uncached paths or arbiters.
`ifndef VX_CFG_EXT_TEX_ENABLE
    assign tcache_req_empty = 1'b1;
`endif
`ifndef VX_CFG_EXT_RTU_ENABLE
    assign rtcache_req_empty = 1'b1;
`endif
    wire mem_req_empty = icache_req_empty && dcache_req_empty && tcache_req_empty
                      && rtcache_req_empty && mem_arb_empty;
    wire issued_busy = BUSY_REG ? (dcr_bus_if.req_valid | (| per_core_kmu_fire)) : 1'b0;
    wire skid_busy   = BUSY_REG ? (| per_core_kmu_valid) : 1'b0;
    wire busy_r;
`ifdef VX_CFG_EXT_DXA_S2G_ENABLE
    // a DXA tensor store's posted writes still owed to memory
    `BUFFER_EX(busy_r, (|per_core_busy) | (|per_core_lsu_busy) | dcache_link_busy | ~mem_req_empty | mmu_busy | issued_busy | dxa_busy, 1'b1, 1, BUSY_REG);
`else
    `BUFFER_EX(busy_r, (|per_core_busy) | (|per_core_lsu_busy) | dcache_link_busy | ~mem_req_empty | mmu_busy | issued_busy, 1'b1, 1, BUSY_REG);
`endif
    assign busy = busy_r | skid_busy;

endmodule
