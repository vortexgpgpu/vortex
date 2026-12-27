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

// Standalone MMU-network synthesis sandbox.
//
// Reproduces one cluster's address-translation subsystem exactly as
// VX_socket/VX_cluster wire it, with the cores, caches and graphics removed:
//
//   per socket (NUM_SOCKETS, from config):
//     VX_mmu_snoop  -> vm_active + L1 TLB flush (from the DCR / satp.MODE)
//     VX_mmu dmmu   : translation lanes on the request stream of the L1 dcache
//     VX_mmu immu   : instruction-side translation for the L1 icache (INCLUDE_IMMU)
//     VX_mmu ummu   : the socket unit MMU (SOCKET_UNIT_MMU_ENABLE): the tcache,
//                     rtcache and DXA ports, its misses on the third tlb_bus
//     VX_tlb_bus_arb : folds the MMUs' miss ports into the cluster fabric
//   per cluster:
//     VX_tlb_bus_arb : folds all sockets' miss ports -> the L2 TLB client bus (one arb per lookup port)
//     VX_tlb_l2      : shared L2 TLB
//   at the device (topologically identical at one cluster):
//     VX_tlb_bus_arb : folds the clusters' L2-TLB miss buses -> the walker
//     VX_ptw         : device-level page-table walker (fed satp; PTE reads on
//                      a dedicated LLC-client port)
//
// Each MMU's physical side, which enters an L1 in the GPU, and the walker's
// LLC-client port exit to top-level ports. The caches are the cache and llc
// builds'.
//
// Fidelity: every MMU/PTW timing boundary is present; requests reach each MMU
// from a registered buffer, as from a core. What is removed (cores, caches,
// graphics) holds no MMU state. All widths follow the production VX_gpu_pkg
// localparams so structure matches the real RTL.
//
// No component may be optimized out: every DUT input is driven by a top-level
// port (no constant folding of satp / requests / flush) and every DUT output is
// observed at a top-level port (no dangling-net removal).

module VX_vm_top import VX_gpu_pkg::*, VX_tlb_pkg::*; #(
    parameter `STRING INSTANCE_ID = "vm_top",
    parameter INCLUDE_IMMU = 1,
    // Derived port geometry (do not override).
    parameter DMMU_REQS     = NUM_SOCKETS * `VX_CFG_SOCKET_SIZE * DCACHE_NUM_REQS,
    parameter IMMU_REQS     = NUM_SOCKETS * `VX_CFG_SOCKET_SIZE,
    parameter IC_MEM_PORTS  = NUM_SOCKETS,
    parameter DC_ADDR_W     = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DCACHE_WORD_SIZE),
    parameter IC_ADDR_W     = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(ICACHE_L1_WORD_SIZE),
    parameter IC_MEM_ADDR_W = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(ICACHE_SECTOR_SIZE),
    parameter L2_MEM_ADDR_W = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L2_SECTOR_SIZE),
    // an MMU's physical request and response: its L1's core bus
    parameter DPHYS_REQ_W   = 1 + DC_ADDR_W + DCACHE_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + DCACHE_TAG_WIDTH,
    parameter DPHYS_RSP_W   = DCACHE_WORD_SIZE * 8 + DCACHE_TAG_WIDTH,
    parameter IPHYS_REQ_W   = 1 + IC_ADDR_W + ICACHE_L1_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + ICACHE_L1_TAG_WIDTH,
    parameter IPHYS_RSP_W   = ICACHE_L1_WORD_SIZE * 8 + ICACHE_L1_TAG_WIDTH
`ifdef SOCKET_UNIT_MMU_ENABLE
    ,
    parameter UMMU_REQS     = NUM_SOCKETS * UMMU_NUM_REQS,
    parameter UMMU_REQ_W    = 1 + (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(`VX_CFG_L2_WORD_SIZE))
                            + `VX_CFG_L2_WORD_SIZE * 9 + `UP(MEM_ATTR_WIDTH) + SOCKET_MEM_TAG_WIDTH,
    parameter UMMU_RSP_W    = `VX_CFG_L2_WORD_SIZE * 8 + SOCKET_MEM_TAG_WIDTH
`endif
) (
    input  wire clk,
    input  wire reset,

    // -----------------------------------------------------------------------
    // Translation config
    // -----------------------------------------------------------------------
    input  wire [`VX_CFG_XLEN-1:0]      satp,

    // DCR write stream feeding every socket's MMU-snoop (satp.MODE => vm_active
    // + TLB flush). Broadcast to all sockets, as the cluster DCR arb does.
    input  wire                         dcr_req_valid,
    input  dcr_req_t                    dcr_req_data,
    output wire                         dcr_rsp_valid,   // observed: keeps snoop live

    // Cluster TLB + walker flush handshake
    input  wire                         mmu_flush_req,
    output wire                         mmu_flush_done,

    // -----------------------------------------------------------------------
    // dTLB translation request stream (slave), all sockets flattened
    // -----------------------------------------------------------------------
    input  wire [DMMU_REQS-1:0]                          dmmu_req_valid,
    input  wire [DMMU_REQS-1:0]                          dmmu_req_rw,
    input  wire [DMMU_REQS-1:0][DCACHE_WORD_SIZE-1:0]    dmmu_req_byteen,
    input  wire [DMMU_REQS-1:0][DC_ADDR_W-1:0]           dmmu_req_addr,
    input  wire [DMMU_REQS-1:0][MEM_ATTR_WIDTH-1:0]      dmmu_req_attr,
    input  wire [DMMU_REQS-1:0][DCACHE_WORD_SIZE*8-1:0]  dmmu_req_data,
    input  wire [DMMU_REQS-1:0][DCACHE_TAG_WIDTH-1:0]    dmmu_req_tag,
    output wire [DMMU_REQS-1:0]                          dmmu_req_ready,

    output wire [DMMU_REQS-1:0]                          dmmu_rsp_valid,
    output wire [DMMU_REQS-1:0][DCACHE_WORD_SIZE*8-1:0]  dmmu_rsp_data,
    output wire [DMMU_REQS-1:0][DCACHE_TAG_WIDTH-1:0]    dmmu_rsp_tag,
    input  wire [DMMU_REQS-1:0]                          dmmu_rsp_ready,

    // -----------------------------------------------------------------------
    // iTLB translation request stream (slave), all sockets flattened
    // -----------------------------------------------------------------------
    input  wire [IMMU_REQS-1:0]                          immu_req_valid,
    input  wire [IMMU_REQS-1:0][IC_ADDR_W-1:0]           immu_req_addr,
    input  wire [IMMU_REQS-1:0][ICACHE_L1_TAG_WIDTH-1:0]    immu_req_tag,
    output wire [IMMU_REQS-1:0]                          immu_req_ready,

    output wire [IMMU_REQS-1:0]                          immu_rsp_valid,
    output wire [IMMU_REQS-1:0][ICACHE_L1_WORD_SIZE*8-1:0]  immu_rsp_data,
    output wire [IMMU_REQS-1:0][ICACHE_L1_TAG_WIDTH-1:0]    immu_rsp_tag,
    input  wire [IMMU_REQS-1:0]                          immu_rsp_ready,

    // -----------------------------------------------------------------------
    // Each MMU's physical side (an L1's core bus in the GPU), all sockets
    // flattened
    // -----------------------------------------------------------------------
    output wire [DMMU_REQS-1:0]                          dmmu_mem_req_valid,
    output wire [DMMU_REQS-1:0][DPHYS_REQ_W-1:0]         dmmu_mem_req_data,
    input  wire [DMMU_REQS-1:0]                          dmmu_mem_req_ready,
    input  wire [DMMU_REQS-1:0]                          dmmu_mem_rsp_valid,
    input  wire [DMMU_REQS-1:0][DPHYS_RSP_W-1:0]         dmmu_mem_rsp_data,
    output wire [DMMU_REQS-1:0]                          dmmu_mem_rsp_ready,

    output wire [IMMU_REQS-1:0]                          immu_mem_req_valid,
    output wire [IMMU_REQS-1:0][IPHYS_REQ_W-1:0]         immu_mem_req_data,
    input  wire [IMMU_REQS-1:0]                          immu_mem_req_ready,
    input  wire [IMMU_REQS-1:0]                          immu_mem_rsp_valid,
    input  wire [IMMU_REQS-1:0][IPHYS_RSP_W-1:0]         immu_mem_rsp_data,
    output wire [IMMU_REQS-1:0]                          immu_mem_rsp_ready,

    // -----------------------------------------------------------------------
    // Device walker LLC-client port (master): PTE fetches exit here, at the
    // boundary where production attaches per_cluster_mem_bus_if[L3_PTW_IDX]
    // -----------------------------------------------------------------------
    output wire                                          ptw_mem_req_valid,
    output wire                                          ptw_mem_req_rw,
    output wire [L2_SECTOR_SIZE-1:0]                     ptw_mem_req_byteen,
    output wire [L2_MEM_ADDR_W-1:0]                      ptw_mem_req_addr,
    output wire [L3_TAG_WIDTH-1:0]                       ptw_mem_req_tag,
    output wire [L2_SECTOR_SIZE*8-1:0]                   ptw_mem_req_data,
    input  wire                                          ptw_mem_req_ready,

    input  wire                                          ptw_mem_rsp_valid,
    input  wire [L2_SECTOR_SIZE*8-1:0]                   ptw_mem_rsp_data,
    input  wire [L3_TAG_WIDTH-1:0]                       ptw_mem_rsp_tag,
    output wire                                          ptw_mem_rsp_ready,

    // -----------------------------------------------------------------------
    // Page-fault sideband (from the walker) + drain
    // -----------------------------------------------------------------------
`ifdef SOCKET_UNIT_MMU_ENABLE
    // -----------------------------------------------------------------------
    // Socket unit MMU (tcache/rtcache misses, DXA gmem reads), all sockets
    // flattened: the units' virtual requests in, physical requests out to
    // the socket memory arbiter
    // -----------------------------------------------------------------------
    input  wire [UMMU_REQS-1:0]                          ummu_req_valid,
    input  wire [UMMU_REQS-1:0][UMMU_REQ_W-1:0]          ummu_req_data,
    output wire [UMMU_REQS-1:0]                          ummu_req_ready,
    output wire [UMMU_REQS-1:0]                          ummu_rsp_valid,
    output wire [UMMU_REQS-1:0][UMMU_RSP_W-1:0]          ummu_rsp_data,
    input  wire [UMMU_REQS-1:0]                          ummu_rsp_ready,

    output wire [UMMU_REQS-1:0]                          ummu_mem_req_valid,
    output wire [UMMU_REQS-1:0][UMMU_REQ_W-1:0]          ummu_mem_req_data,
    input  wire [UMMU_REQS-1:0]                          ummu_mem_req_ready,
    input  wire [UMMU_REQS-1:0]                          ummu_mem_rsp_valid,
    input  wire [UMMU_REQS-1:0][UMMU_RSP_W-1:0]          ummu_mem_rsp_data,
    output wire [UMMU_REQS-1:0]                          ummu_mem_rsp_ready,
`endif

    output wire                         fault_valid,
    output wire [`VX_CFG_XLEN-1:0]      fault_va,
    output wire [1:0]                   fault_access,
    output wire                         fault_amo,

    output wire                         empty
);
    localparam NS       = NUM_SOCKETS;
    localparam SS       = `VX_CFG_SOCKET_SIZE;
    localparam D_LANES  = SS * DCACHE_NUM_REQS;  // dmmu lanes per socket
    localparam I_LANES  = SS;                    // immu lanes per socket

    // ------------------------------------------------------------------------
    // Config / snoop plumbing (one DCR bus per socket; write stream broadcast)
    // ------------------------------------------------------------------------
    VX_dcr_bus_if dcr_in_if [NS] ();
    wire [NS-1:0] dcr_out_valid;
    wire [NS-1:0] dcr_in_rsp_valid;

    VX_tlb_flush_if l2_flush_if ();
    VX_tlb_flush_if ptw_flush_if ();
    assign l2_flush_if.req  = mmu_flush_req;
    assign ptw_flush_if.req = mmu_flush_req;
    assign mmu_flush_done   = l2_flush_if.done && ptw_flush_if.done;

    // ------------------------------------------------------------------------
    // Per-socket miss ports into the cluster fabric
    // ------------------------------------------------------------------------
    VX_tlb_bus_if #(.ID_WIDTH (TLB_SOCKET_ID_WIDTH))
        per_socket_tlb_bus_if [NS] ();


    wire [NS-1:0] dmmu_empty, immu_empty, ummu_empty;

    // ========================================================================
    // Per-socket MMU + L1 caches
    // ========================================================================
    for (genvar s = 0; s < NS; ++s) begin : g_sockets

        // --- request-stream buses (virtual, from top ports) ---
        VX_mem_bus_if #(
            .DATA_SIZE (DCACHE_WORD_SIZE),
            .TAG_WIDTH (DCACHE_TAG_WIDTH)
        ) dmmu_core_if [D_LANES] ();

        VX_mem_bus_if #(
            .DATA_SIZE (DCACHE_WORD_SIZE),
            .TAG_WIDTH (DCACHE_TAG_WIDTH)
        ) dmmu_phys_if [D_LANES] ();   // translated, to L1 dcache

        // A core's requests leave its LSU through a registered output buffer,
        // so each lane's request reaches the MMU from one here: the lookup's
        // accept loop is timed as in a GPU, not from unconstrained ports.
        for (genvar i = 0; i < D_LANES; ++i) begin : g_dmmu_bind
            localparam g = s * D_LANES + i;
            wire [1 + DC_ADDR_W + DCACHE_WORD_SIZE * 9 + MEM_ATTR_WIDTH + DCACHE_TAG_WIDTH - 1:0] dmmu_req;
            VX_elastic_buffer #(
                .DATAW   ($bits(dmmu_req)),
                .SIZE    (2),
                .OUT_REG (1)
            ) req_out_buf (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (dmmu_req_valid[g]),
                .ready_in  (dmmu_req_ready[g]),
                .data_in   ({dmmu_req_rw[g], dmmu_req_addr[g], dmmu_req_data[g], dmmu_req_byteen[g],
                             dmmu_req_attr[g], dmmu_req_tag[g]}),
                .data_out  (dmmu_req),
                .valid_out (dmmu_core_if[i].req_valid),
                .ready_out (dmmu_core_if[i].req_ready)
            );
            assign dmmu_core_if[i].req_data = dmmu_req;
            assign dmmu_rsp_valid[g]               = dmmu_core_if[i].rsp_valid;
            assign dmmu_rsp_data[g]                = dmmu_core_if[i].rsp_data.data;
            assign dmmu_rsp_tag[g]                 = dmmu_core_if[i].rsp_data.tag;
            assign dmmu_core_if[i].rsp_ready       = dmmu_rsp_ready[g];
        end

        // --- snoop: DCR -> vm_active + L1 TLB flush ---
        wire vm_active;
        VX_dcr_bus_if   socket_dcr_out_if ();
        VX_tlb_flush_if dmmu_flush_if ();
        VX_tlb_flush_if immu_flush_if ();
    `ifdef SOCKET_UNIT_MMU_ENABLE
        VX_tlb_flush_if ummu_flush_if ();
        VX_dcr_flush_if ucache_flush_if ();
        // no unit cache here to invalidate
        assign ucache_flush_if.done = 1'b1;
        `UNUSED_VAR (ucache_flush_if.req)
    `endif
        VX_mmu_fault_if dmmu_fault_if ();

        assign dcr_in_if[s].req_valid = dcr_req_valid;
        assign dcr_in_if[s].req_data  = dcr_req_data;
        assign dcr_in_rsp_valid[s]    = dcr_in_if[s].rsp_valid;
        `UNUSED_VAR (dcr_in_if[s].rsp_data)

        VX_mmu_snoop mmu_snoop (
            .clk            (clk),
            .reset          (reset),
            .dcr_bus_in_if  (dcr_in_if[s]),
            .dcr_bus_out_if (socket_dcr_out_if),
            .vm_active      (vm_active),
            .dmmu_flush_if  (dmmu_flush_if),
        `ifdef SOCKET_UNIT_MMU_ENABLE
            .ummu_flush_if  (ummu_flush_if),
            .ucache_flush_if (ucache_flush_if),
        `endif
            .immu_flush_if  (immu_flush_if)
        );
        assign dcr_out_valid[s] = socket_dcr_out_if.req_valid;
        assign socket_dcr_out_if.rsp_valid = 1'b0;
        assign socket_dcr_out_if.rsp_data  = '0;
        `UNUSED_VAR (socket_dcr_out_if.req_data)

        // --- socket miss ports (dTLB, iTLB) into the socket arbiter ---
        VX_tlb_bus_if #(.ID_WIDTH (L1_TLB_ID_WIDTH))
            socket_tlb_bus_if [SOCKET_NUM_MMUS] ();

        VX_mmu #(
            .INSTANCE_ID ("dmmu"),
            .NUM_REQS    (D_LANES),
            .TLB_SIZE    (`VX_CFG_DTLB_SIZE),
            .EXEC_SIDE   (0),
            .DATA_SIZE   (DCACHE_WORD_SIZE),
            .TAG_WIDTH   (DCACHE_TAG_WIDTH_BASE)
        ) dmmu (
            .clk         (clk),
            .reset       (reset),
            .vm_active   (vm_active),
            .core_bus_if (dmmu_core_if),
            .mem_bus_if  (dmmu_phys_if),
            .tlb_bus_if  (socket_tlb_bus_if[0]),
            .flush_if    (dmmu_flush_if),
            .fault_if    (dmmu_fault_if),
            `UNUSED_PIN (lane_idle),
            .empty       (dmmu_empty[s])
        );

        // L1 MMU faults are sunk here, matching VX_socket (the walker reports the
        // authoritative fault to the top-level fault ports).
        `UNUSED_VAR (dmmu_fault_if.valid)
        `UNUSED_VAR (dmmu_fault_if.va)
        `UNUSED_VAR (dmmu_fault_if.access)
        `UNUSED_VAR (dmmu_fault_if.amo)

        for (genvar i = 0; i < D_LANES; ++i) begin : g_dmmu_mem
            localparam g = s * D_LANES + i;
            assign dmmu_mem_req_valid[g]      = dmmu_phys_if[i].req_valid;
            assign dmmu_mem_req_data[g]       = dmmu_phys_if[i].req_data;
            assign dmmu_phys_if[i].req_ready  = dmmu_mem_req_ready[g];
            assign dmmu_phys_if[i].rsp_valid  = dmmu_mem_rsp_valid[g];
            assign dmmu_phys_if[i].rsp_data   = dmmu_mem_rsp_data[g];
            assign dmmu_mem_rsp_ready[g]      = dmmu_phys_if[i].rsp_ready;
        end

        if (INCLUDE_IMMU != 0) begin : g_immu
            VX_mem_bus_if #(
                .DATA_SIZE (ICACHE_L1_WORD_SIZE),
                .TAG_WIDTH (ICACHE_L1_TAG_WIDTH)
            ) immu_core_if [I_LANES] ();

            VX_mem_bus_if #(
                .DATA_SIZE (ICACHE_L1_WORD_SIZE),
                .TAG_WIDTH (ICACHE_L1_TAG_WIDTH)
            ) immu_phys_if [I_LANES] ();

            for (genvar i = 0; i < I_LANES; ++i) begin : g_immu_bind
                localparam g = s * I_LANES + i;
                // fetch requests leave a registered buffer too (see g_dmmu_bind)
                wire [IC_ADDR_W-1:0]        immu_addr;
                wire [ICACHE_L1_TAG_WIDTH-1:0]  immu_tag;
                VX_elastic_buffer #(
                    .DATAW   (IC_ADDR_W + ICACHE_L1_TAG_WIDTH),
                    .SIZE    (2),
                    .OUT_REG (1)
                ) req_out_buf (
                    .clk       (clk),
                    .reset     (reset),
                    .valid_in  (immu_req_valid[g]),
                    .ready_in  (immu_req_ready[g]),
                    .data_in   ({immu_req_addr[g], immu_req_tag[g]}),
                    .data_out  ({immu_addr, immu_tag}),
                    .valid_out (immu_core_if[i].req_valid),
                    .ready_out (immu_core_if[i].req_ready)
                );
                if (ICACHE_L1_WORD_SIZE != ICACHE_WORD_SIZE) begin : g_fetch_req
                    // a core's fetch port drives an instruction-wide request;
                    // its L0 widens it to the L1 word
                    VX_vm_fetch_req #(
                        .FETCH_SIZE (ICACHE_WORD_SIZE),
                        .L1_SIZE    (ICACHE_L1_WORD_SIZE),
                        .ATTR_WIDTH (`UP(MEM_ATTR_WIDTH))
                    ) fetch_req (
                        .rw_in      (1'b0),
                        .data_in    ('0),
                        .byteen_in  ('0),
                        .attr_in    ('0),
                        .rw_out     (immu_core_if[i].req_data.rw),
                        .data_out   (immu_core_if[i].req_data.data),
                        .byteen_out (immu_core_if[i].req_data.byteen),
                        .attr_out   (immu_core_if[i].req_data.attr)
                    );
                end else begin : g_no_fetch_req
                    assign immu_core_if[i].req_data.rw     = 1'b0;
                    assign immu_core_if[i].req_data.byteen = '0;
                    assign immu_core_if[i].req_data.attr   = '0;
                    assign immu_core_if[i].req_data.data   = '0;
                end
                assign immu_core_if[i].req_data.addr   = immu_addr;
                assign immu_core_if[i].req_data.tag    = immu_tag;
                assign immu_rsp_valid[g]               = immu_core_if[i].rsp_valid;
                assign immu_rsp_data[g]                = immu_core_if[i].rsp_data.data;
                assign immu_rsp_tag[g]                 = immu_core_if[i].rsp_data.tag;
                assign immu_core_if[i].rsp_ready       = immu_rsp_ready[g];
            end

            VX_mmu_fault_if immu_fault_if ();


            VX_mmu #(
                .INSTANCE_ID ("immu"),
                .NUM_REQS    (I_LANES),
                .TLB_SIZE    (`VX_CFG_ITLB_SIZE),
                .EXEC_SIDE   (1),
                .DATA_SIZE   (ICACHE_L1_WORD_SIZE),
                .TAG_WIDTH   (ICACHE_L1_TAG_WIDTH)
            ) immu (
                .clk         (clk),
                .reset       (reset),
                .vm_active   (vm_active),
                .core_bus_if (immu_core_if),
                .mem_bus_if  (immu_phys_if),
                .tlb_bus_if  (socket_tlb_bus_if[1]),
                .flush_if    (immu_flush_if),
                .fault_if    (immu_fault_if),
                `UNUSED_PIN (lane_idle),
                .empty       (immu_empty[s])
            );

            `UNUSED_VAR (immu_fault_if.valid)
            `UNUSED_VAR (immu_fault_if.va)
            `UNUSED_VAR (immu_fault_if.access)
            `UNUSED_VAR (immu_fault_if.amo)

            for (genvar i = 0; i < I_LANES; ++i) begin : g_immu_mem
                localparam g = s * I_LANES + i;
                assign immu_mem_req_valid[g]     = immu_phys_if[i].req_valid;
                assign immu_mem_req_data[g]      = immu_phys_if[i].req_data;
                assign immu_phys_if[i].req_ready = immu_mem_req_ready[g];
                assign immu_phys_if[i].rsp_valid = immu_mem_rsp_valid[g];
                assign immu_phys_if[i].rsp_data  = immu_mem_rsp_data[g];
                assign immu_mem_rsp_ready[g]     = immu_phys_if[i].rsp_ready;
            end
        end else begin : g_no_immu
            // Keep the socket arbiter at the package's width (so
            // TLB_SOCKET_ID_WIDTH matches) with the iTLB port idle.
            assign socket_tlb_bus_if[1].req_valid = 1'b0;
            assign socket_tlb_bus_if[1].req_data  = '0;
            assign socket_tlb_bus_if[1].rsp_ready = 1'b0;
            `UNUSED_VAR (socket_tlb_bus_if[1].req_ready)
            `UNUSED_VAR (socket_tlb_bus_if[1].rsp_valid)
            `UNUSED_VAR (socket_tlb_bus_if[1].rsp_data)
            assign immu_empty[s] = 1'b1;
            for (genvar i = 0; i < I_LANES; ++i) begin : g_immu_tie
                localparam g = s * I_LANES + i;
                assign immu_req_ready[g] = 1'b0;
                assign immu_rsp_valid[g] = 1'b0;
                assign immu_rsp_data[g]  = '0;
                assign immu_rsp_tag[g]   = '0;
                `UNUSED_VAR (immu_req_valid[g])
                `UNUSED_VAR (immu_req_addr[g])
                `UNUSED_VAR (immu_req_tag[g])
                `UNUSED_VAR (immu_rsp_ready[g])
            end
            for (genvar i = 0; i < I_LANES; ++i) begin : g_immu_mem_tie
                localparam g = s * I_LANES + i;
                assign immu_mem_req_valid[g] = 1'b0;
                assign immu_mem_req_data[g]  = '0;
                assign immu_mem_rsp_ready[g] = 1'b0;
                `UNUSED_VAR (immu_mem_req_ready[g])
                `UNUSED_VAR (immu_mem_rsp_valid[g])
                `UNUSED_VAR (immu_mem_rsp_data[g])
            end
        end

    `ifdef SOCKET_UNIT_MMU_ENABLE
        // --- the socket unit MMU, as VX_socket builds it: the third tlb_bus ---
        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
            .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
        ) unit_mem_bus_if [UMMU_NUM_REQS] ();

        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L2_WORD_SIZE),
            .TAG_WIDTH (SOCKET_MEM_TAG_WIDTH)
        ) unit_phys_bus_if [UMMU_NUM_REQS] ();

        for (genvar i = 0; i < UMMU_NUM_REQS; ++i) begin : g_ummu_bind
            localparam g = s * UMMU_NUM_REQS + i;
            assign unit_mem_bus_if[i].req_valid  = ummu_req_valid[g];
            assign unit_mem_bus_if[i].req_data   = ummu_req_data[g];
            assign ummu_req_ready[g]             = unit_mem_bus_if[i].req_ready;
            assign ummu_rsp_valid[g]             = unit_mem_bus_if[i].rsp_valid;
            assign ummu_rsp_data[g]              = unit_mem_bus_if[i].rsp_data;
            assign unit_mem_bus_if[i].rsp_ready  = ummu_rsp_ready[g];

            assign ummu_mem_req_valid[g]         = unit_phys_bus_if[i].req_valid;
            assign ummu_mem_req_data[g]          = unit_phys_bus_if[i].req_data;
            assign unit_phys_bus_if[i].req_ready = ummu_mem_req_ready[g];
            assign unit_phys_bus_if[i].rsp_valid = ummu_mem_rsp_valid[g];
            assign unit_phys_bus_if[i].rsp_data  = ummu_mem_rsp_data[g];
            assign ummu_mem_rsp_ready[g]         = unit_phys_bus_if[i].rsp_ready;
        end

        VX_mmu_fault_if ummu_fault_if ();

        VX_mmu #(
            .INSTANCE_ID  ("ummu"),
            .NUM_REQS     (UMMU_NUM_REQS),
            .TLB_SIZE     (`VX_CFG_UTLB_SIZE),
            .EXEC_SIDE    (0),
            .WRITE_ENABLE (`VX_CFG_EXT_RTU_ENABLED),
            .FLUSH_ORDER  (0),
            .RSP_OUT_BUF  (2),
            .ALWAYS_JOIN  (1),
            .DATA_SIZE    (`VX_CFG_L2_WORD_SIZE),
            .TAG_WIDTH    (SOCKET_MEM_TAG_WIDTH)
        ) ummu (
            .clk         (clk),
            .reset       (reset),
            .vm_active   (vm_active),
            .core_bus_if (unit_mem_bus_if),
            .mem_bus_if  (unit_phys_bus_if),
            .tlb_bus_if  (socket_tlb_bus_if[2]),
            .flush_if    (ummu_flush_if),
            .fault_if    (ummu_fault_if),
            `UNUSED_PIN (lane_idle),
            .empty       (ummu_empty[s])
        );

        `UNUSED_VAR (ummu_fault_if.valid)
        `UNUSED_VAR (ummu_fault_if.va)
        `UNUSED_VAR (ummu_fault_if.access)
        `UNUSED_VAR (ummu_fault_if.amo)
    `else
        assign ummu_empty[s] = 1'b1;
    `endif

        // --- socket TLB arbiter: {dTLB, iTLB[, unit]} -> cluster fabric ---
        VX_tlb_bus_arb #(
            .NUM_INPUTS  (SOCKET_NUM_MMUS),
            .ID_WIDTH_IN (L1_TLB_ID_WIDTH),
            .OUT_BUF     (3)
        ) tlb_socket_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (socket_tlb_bus_if),
            .bus_out_if (per_socket_tlb_bus_if[s])
        );
    end

    assign dcr_rsp_valid = (| dcr_out_valid) | (| dcr_in_rsp_valid);

    // ========================================================================
    // Cluster TLB + walker tail
    // ========================================================================
    VX_tlb_bus_if #(.ID_WIDTH (TLB_CLUSTER_ID_WIDTH)) l2_client_if [L2_TLB_NUM_PORTS] ();
    // one cluster's L2-TLB miss bus, as the device arb's input array
    VX_tlb_bus_if #(.ID_WIDTH (L2_TLB_SLOT_WIDTH))    dev_ptw_in_if [1] ();

    if (L2_TLB_NUM_PORTS == 1) begin : g_tlb_arb
        VX_tlb_bus_arb #(
            .NUM_INPUTS  (NS),
            .ID_WIDTH_IN (TLB_SOCKET_ID_WIDTH),
            .OUT_BUF     (3)
        ) tlb_cluster_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (per_socket_tlb_bus_if),
            .bus_out_if (l2_client_if[0])
        );
    end else begin : g_tlb_port_arbs
        // As VX_cluster: lookup port p arbitrates sockets p, p + L2_TLB_NUM_PORTS, ...
        for (genvar p = 0; p < L2_TLB_NUM_PORTS; ++p) begin : g_port
            VX_tlb_bus_if #(.ID_WIDTH (TLB_SOCKET_ID_WIDTH))
                port_tlb_bus_if [L2_TLB_PORT_INPUTS] ();
            for (genvar j = 0; j < L2_TLB_PORT_INPUTS; ++j) begin : g_in
                localparam CLIENT = j * L2_TLB_NUM_PORTS + p;
                if (CLIENT < NS) begin : g_client
                    assign port_tlb_bus_if[j].req_valid = per_socket_tlb_bus_if[CLIENT].req_valid;
                    assign port_tlb_bus_if[j].req_data  = per_socket_tlb_bus_if[CLIENT].req_data;
                    assign per_socket_tlb_bus_if[CLIENT].req_ready = port_tlb_bus_if[j].req_ready;
                    assign per_socket_tlb_bus_if[CLIENT].rsp_valid = port_tlb_bus_if[j].rsp_valid;
                    assign per_socket_tlb_bus_if[CLIENT].rsp_data  = port_tlb_bus_if[j].rsp_data;
                    assign port_tlb_bus_if[j].rsp_ready = per_socket_tlb_bus_if[CLIENT].rsp_ready;
                end else begin : g_idle
                    assign port_tlb_bus_if[j].req_valid = 1'b0;
                    assign port_tlb_bus_if[j].req_data  = '0;
                    assign port_tlb_bus_if[j].rsp_ready = 1'b1;
                    `UNUSED_VAR (port_tlb_bus_if[j].req_ready)
                    `UNUSED_VAR (port_tlb_bus_if[j].rsp_valid)
                    `UNUSED_VAR (port_tlb_bus_if[j].rsp_data)
                end
            end
            VX_tlb_bus_arb #(
                .NUM_INPUTS  (L2_TLB_PORT_INPUTS),
                .ID_WIDTH_IN (TLB_SOCKET_ID_WIDTH),
                .OUT_BUF     (3)
            ) tlb_port_arb (
                .clk        (clk),
                .reset      (reset),
                .bus_in_if  (port_tlb_bus_if),
                .bus_out_if (l2_client_if[p])
            );
        end
    end

    wire l2tlb_empty, ptw_empty;

    VX_tlb_l2 #(
        .INSTANCE_ID (`SFORMATF(("%s-l2tlb", INSTANCE_ID))),
        .ID_WIDTH    (TLB_CLUSTER_ID_WIDTH)
    ) l2tlb (
        .clk       (clk),
        .reset     (reset),
        .client_if (l2_client_if),
        .ptw_if    (dev_ptw_in_if[0]),
        .flush_if  (l2_flush_if),
        .empty     (l2tlb_empty)
    );

    // Device-level walker tail: the arb is a passthrough at one cluster but
    // keeps the production boundary (and its ID growth) in the netlist.
    VX_tlb_bus_if #(.ID_WIDTH (TLB_DEV_ID_WIDTH)) dev_ptw_bus_if ();

    VX_tlb_bus_arb #(
        .NUM_INPUTS  (1),
        .ID_WIDTH_IN (L2_TLB_SLOT_WIDTH),
        .OUT_BUF     (3)
    ) tlb_dev_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (dev_ptw_in_if),
        .bus_out_if (dev_ptw_bus_if)
    );

    VX_mmu_fault_if ptw_fault_if ();
    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L3_TAG_WIDTH)
    ) ptw_mem_if ();

    VX_ptw #(
        .ID_WIDTH      (TLB_DEV_ID_WIDTH),
        .DATA_SIZE     (L2_SECTOR_SIZE),
        .MEM_TAG_WIDTH (L3_TAG_WIDTH)
    ) ptw (
        .clk        (clk),
        .reset      (reset),
        .satp       (satp),
        .miss_if    (dev_ptw_bus_if),
        .mem_bus_if (ptw_mem_if),
        .flush_if   (ptw_flush_if),
        .fault_if   (ptw_fault_if),
        .empty      (ptw_empty)
    );

    assign ptw_mem_req_valid        = ptw_mem_if.req_valid;
    assign ptw_mem_req_rw           = ptw_mem_if.req_data.rw;
    assign ptw_mem_req_byteen       = ptw_mem_if.req_data.byteen;
    assign ptw_mem_req_addr         = ptw_mem_if.req_data.addr;
    assign ptw_mem_req_tag          = ptw_mem_if.req_data.tag;
    assign ptw_mem_req_data         = ptw_mem_if.req_data.data;
    assign ptw_mem_if.req_ready     = ptw_mem_req_ready;
    assign ptw_mem_if.rsp_valid     = ptw_mem_rsp_valid;
    assign ptw_mem_if.rsp_data.data = ptw_mem_rsp_data;
    assign ptw_mem_if.rsp_data.tag  = ptw_mem_rsp_tag;
    assign ptw_mem_rsp_ready        = ptw_mem_if.rsp_ready;
    `UNUSED_VAR (ptw_mem_if.req_data.attr)

    assign fault_valid  = ptw_fault_if.valid;
    assign fault_va     = ptw_fault_if.va;
    assign fault_access = ptw_fault_if.access;
    assign fault_amo    = ptw_fault_if.amo;


    assign empty = (& dmmu_empty) && (& immu_empty) && (& ummu_empty) && l2tlb_empty && ptw_empty;

endmodule
