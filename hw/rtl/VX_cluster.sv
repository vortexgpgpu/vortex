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

module VX_cluster import VX_gpu_pkg::*;
`ifdef VX_CFG_EXT_DXA_ENABLE
    import VX_dxa_pkg::*;
`endif
`ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
    import VX_dtcu_pkg::*;
`endif
#(
    parameter CLUSTER_ID = 0,
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    // Clock
    input  wire                 clk,
    input  wire                 reset,

`ifdef PERF_ENABLE
    input sysmem_perf_t         sysmem_perf,
`endif

    // DCRs
    VX_dcr_bus_if.slave         dcr_bus_if,

    // Memory
    VX_mem_bus_if.master        mem_bus_if [L2_MEM_PORTS],

    // KMU bus
    VX_kmu_bus_if.slave         kmu_bus_if[1],

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // Delegated draw launch (device KMU → raster engines)
    VX_raster_launch_if.slave   raster_launch_if[1],
`endif

    // Status
    output wire                 busy
);

`ifdef SCOPE
    localparam scope_socket = 0;
    `SCOPE_IO_SWITCH (NUM_SOCKETS);
`endif

`ifdef PERF_ENABLE
    cache_perf_t l2_perf;
    sysmem_perf_t sysmem_perf_tmp;
`ifdef VX_CFG_EXT_DXA_ENABLE
    dxa_perf_t dxa_core_perf;
`endif
`ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
    dtcu_perf_t dtcu_cluster_perf;
`endif
`ifdef VX_CFG_EXT_TEX_ENABLE
    tex_perf_t   gfx_tex_perf;
    cache_perf_t gfx_tcache_perf;
`endif
`ifdef VX_CFG_EXT_RASTER_ENABLE
    raster_perf_t gfx_raster_perf;
    cache_perf_t  gfx_rcache_perf;
`endif
`ifdef VX_CFG_EXT_OM_ENABLE
    om_perf_t    gfx_om_perf;
    cache_perf_t gfx_ocache_perf;
`endif
    always @(*) begin
        sysmem_perf_tmp = sysmem_perf;
        sysmem_perf_tmp.l2cache = l2_perf;
    `ifdef VX_CFG_EXT_DXA_ENABLE
        sysmem_perf_tmp.dxa = dxa_core_perf;
    `endif
    `ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
        sysmem_perf_tmp.dtcu_cluster = dtcu_cluster_perf;
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        sysmem_perf_tmp.tex    = gfx_tex_perf;
        sysmem_perf_tmp.tcache = gfx_tcache_perf;
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        sysmem_perf_tmp.raster = gfx_raster_perf;
        sysmem_perf_tmp.rcache = gfx_rcache_perf;
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        sysmem_perf_tmp.om     = gfx_om_perf;
        sysmem_perf_tmp.ocache = gfx_ocache_perf;
    `endif
    end
`endif

    VX_kmu_bus_if per_socket_kmu_bus_if[NUM_SOCKETS]();

    VX_kmu_arb #(
        .NUM_INPUTS (1),
        .NUM_OUTPUTS (NUM_SOCKETS),
        .OUT_BUF    ((NUM_SOCKETS > 1) ? 3 : 0)
    ) kmu_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (kmu_bus_if),
        .bus_out_if (per_socket_kmu_bus_if)
    );

    VX_gbar_bus_if per_socket_gbar_bus_if[NUM_SOCKETS]();
    VX_gbar_bus_if gbar_bus_if();

    VX_gbar_arb #(
        .NUM_REQS (NUM_SOCKETS),
        .REQ_OUT_BUF ((NUM_SOCKETS > 1) ? 3 : 0),
        .RSP_OUT_BUF ((NUM_SOCKETS > 1) ? 3 : 0)
    ) gbar_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_socket_gbar_bus_if),
        .bus_out_if (gbar_bus_if)
    );

    VX_gbar_unit #(
        .INSTANCE_ID (`SFORMATF(("gbar%0d", CLUSTER_ID)))
    ) gbar_unit (
        .clk         (clk),
        .reset       (reset),
        .gbar_bus_if (gbar_bus_if)
    );

    // L2 input buses (post-arb tag width when DXA enabled)
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) per_socket_mem_bus_if[L2_NUM_REQS]();

    // Socket L1 output buses (pre-arb, original tag width)
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L1_MEM_ARB_TAG_WIDTH)
    ) socket_mem_bus_if[L2_SOCKET_REQS]();

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (TEX_REQ_ARB1_TAG_WIDTH)
    ) per_socket_tex_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) tcache_l2_bus_if();
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    VX_raster_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES)
    ) per_socket_raster_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) rcache_l2_bus_if();
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
    VX_om_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES)
    ) per_socket_om_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) ocache_l2_bus_if();
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if #(
        .NUM_LANES (`VX_CFG_NUM_SFU_LANES),
        .TAG_WIDTH (RTU_REQ_ARB1_TAG_WIDTH)
    ) per_socket_rtu_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) rtcache_l2_bus_if();
`endif

`ifdef VX_CFG_EXT_DXA_ENABLE
    import VX_dxa_pkg::*;
    VX_dxa_req_bus_if per_socket_dxa_req_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L1_MEM_ARB_TAG_WIDTH)
    ) dxa_gmem_bus_if[DXA_L2_GMEM_PORTS]();
    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) dxa_lmem_bus_if[1]();
    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) per_socket_dxa_lmem_bus_if[NUM_SOCKETS]();
`endif

`ifdef VX_CFG_EXT_DTCU_ENABLE
    // DTCU start requests of the sockets that name the cluster engine
    VX_dtcu_bus_if #(
        .TAG_WIDTH (DTCU_SOCKET_START_TAG_WIDTH)
    ) per_socket_dtcu_bus_if[NUM_SOCKETS]();
`endif

`ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
    // memory port of the cluster DTCU
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (DTCU_MEM_TAG_WIDTH)
    ) dtcu_cluster_mem_bus_if();
`endif

`ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
    // read ports of the socket DTCUs and the one bus they are funnelled into
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (DTCU_MEM_TAG_WIDTH)
    ) per_socket_dtcu_mem_bus_if[NUM_SOCKETS]();
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (DTCU_FUNNEL_TAG_WIDTH)
    ) dtcu_funnel_bus_if[1]();
`endif

    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L2_MEM_TAG_WIDTH)
    ) l2_mem_bus_if[L2_MEM_PORTS]();

    VX_cache_wrap #(
        .INSTANCE_ID    (`SFORMATF(("%s-l2cache", INSTANCE_ID))),
        .CACHE_SIZE     (`VX_CFG_L2_SIZE),
        .LINE_SIZE      (`VX_CFG_L2_LINE_SIZE),
        .SECTOR_SIZE    (L2_SECTOR_SIZE),
        .NUM_BANKS      (L2_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_L2_NUM_WAYS),
        .WORD_SIZE      (L2_WORD_SIZE),
        .NUM_REQS       (L2_NUM_REQS),
        .MEM_PORTS      (L2_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_L2_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_L2_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_L2_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_L2_MREQ_SIZE),
        .LATENCY        (`VX_CFG_L2_LATENCY),
        .TAG_WIDTH      (L2_TAG_WIDTH),
        .WRITE_ENABLE   (1),
        .WRITEBACK      (`VX_CFG_L2_WRITEBACK),
        .DIRTY_BYTES    (`VX_CFG_L2_DIRTYBYTES),
        .REPL_POLICY    (`VX_CFG_L2_REPL_POLICY),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3),
        .NC_ENABLE      (1),
        .PASSTHRU       (!`VX_CFG_L2_ENABLED),
        .IS_LLC         (L2_IS_LLC),
        .AMO_ENABLE     (`VX_CFG_EXT_A_ENABLED)
    ) l2cache (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .cache_perf     (l2_perf),
    `endif
        .core_bus_if    (per_socket_mem_bus_if),
        .mem_bus_if     (l2_mem_bus_if)
    );

    // Cluster DCR distribution — declared before its consumers (DXA/sockets/gfx).
`ifdef EXT_GFX_ANY_ENABLE
    localparam NUM_DCR_GFX = 1;
    localparam DCR_GFX_IDX = NUM_SOCKETS + `VX_CFG_EXT_DXA_ENABLED;
`else
    localparam NUM_DCR_GFX = 0;
`endif
    localparam NUM_DCR_REQS = NUM_SOCKETS + `VX_CFG_EXT_DXA_ENABLED + NUM_DCR_GFX;
    VX_dcr_bus_if per_socket_dcr_bus_if[NUM_DCR_REQS]();
    VX_dcr_arb #(
        .NUM_REQS    (NUM_DCR_REQS),
        .REQ_OUT_BUF ((NUM_DCR_REQS > 1) ? 1 : 0)
    ) dcr_socket_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (dcr_bus_if),
        .bus_out_if (per_socket_dcr_bus_if)
    );

`ifdef VX_CFG_EXT_DXA_ENABLE
    // Alias the DXA's DCR array element onto a scalar interface via signal
    // assigns. A constant array index in a modport binding is rejected by
    // sv2v; aliasing moves the index out of that context. Pure net joins.
    VX_dcr_bus_if dxa_dcr_bus_if();
    assign dxa_dcr_bus_if.req_valid                     = per_socket_dcr_bus_if[NUM_SOCKETS].req_valid;
    assign dxa_dcr_bus_if.req_data                      = per_socket_dcr_bus_if[NUM_SOCKETS].req_data;
    assign per_socket_dcr_bus_if[NUM_SOCKETS].rsp_valid = dxa_dcr_bus_if.rsp_valid;
    assign per_socket_dcr_bus_if[NUM_SOCKETS].rsp_data  = dxa_dcr_bus_if.rsp_data;

    VX_dxa_core #(
        .INSTANCE_ID      (`SFORMATF(("%s-dxa-core", INSTANCE_ID))),
        .NUM_REQS     (NUM_SOCKETS),
        .GMEM_OUT_PORTS   (DXA_L2_GMEM_PORTS)
    ) dxa_core (
        .clk              (clk),
        .reset            (reset),
    `ifdef PERF_ENABLE
        .dxa_perf         (dxa_core_perf),
    `endif
        .dcr_bus_if       (dxa_dcr_bus_if),
        .req_bus_if       (per_socket_dxa_req_bus_if),
        .smem_bus_if      (dxa_lmem_bus_if),
        .gmem_bus_if      (dxa_gmem_bus_if),
        `UNUSED_PIN (busy)
    );

    // Route DXA lmem requests to per-socket buses using core_id from tag.
    // Tag value layout: {core_id[NC_BITS-1:0], engine_value[0]}
    // socket_id = core_id[CORE_LOCAL_BITS +: SOCKET_SEL_BITS]
    localparam DXA_LMEM_CORE_LOCAL_BITS = `CLOG2(`VX_CFG_SOCKET_SIZE);
    localparam DXA_LMEM_SOCKET_SEL_BITS = `CLOG2(NUM_SOCKETS);
    wire [`UP(DXA_LMEM_SOCKET_SEL_BITS)-1:0] dxa_lmem_socket_sel;
    if (NUM_SOCKETS > 1) begin : g_dxa_lmem_sel
        assign dxa_lmem_socket_sel = dxa_lmem_bus_if[0].req_data.tag.value[1 + DXA_LMEM_CORE_LOCAL_BITS +: DXA_LMEM_SOCKET_SEL_BITS];
    end else begin : g_dxa_lmem_sel
        assign dxa_lmem_socket_sel = '0;
    end

    VX_mem_bus_switch #(
        .NUM_INPUTS  (1),
        .NUM_OUTPUTS (NUM_SOCKETS),
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_OUT_TAG_W),
        .ATTR_WIDTH  (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) dxa_lmem_socket_switch (
        .clk        (clk),
        .reset      (reset),
        .bus_sel    (dxa_lmem_socket_sel),
        .bus_in_if  (dxa_lmem_bus_if),
        .bus_out_if (per_socket_dxa_lmem_bus_if)
    );

`ifndef VX_CFG_EXT_DTCU_ENABLE
    // LSU+DXA arb: LSU gets priority ("P") to prevent DXA bulk traffic from
    // starving core icache/dcache at L2 and the shared memory bus.
    // Lower index = higher priority, so LSU is bound first.
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (L1_MEM_ARB_TAG_WIDTH)
    ) l2_arb_in_if[2 * L2_SOCKET_REQS]();

    // Bind LSU ports first (high priority, indices 0..L2_SOCKET_REQS-1)
    for (genvar i = 0; i < L2_SOCKET_REQS; ++i) begin : g_lsu_l2_bind
        `ASSIGN_VX_MEM_BUS_IF (l2_arb_in_if[i], socket_mem_bus_if[i]);
    end

    // Bind DXA gmem ports second (low priority, indices L2_SOCKET_REQS+..)
    for (genvar i = 0; i < DXA_L2_GMEM_PORTS; ++i) begin : g_dxa_l2_bind
        `ASSIGN_VX_MEM_BUS_IF (l2_arb_in_if[L2_SOCKET_REQS + i], dxa_gmem_bus_if[i]);
    end

    // Tie off unused DXA slots
    for (genvar i = DXA_L2_GMEM_PORTS; i < L2_SOCKET_REQS; ++i) begin : g_dxa_l2_tieoff
        assign l2_arb_in_if[L2_SOCKET_REQS + i].req_valid = 1'b0;
        assign l2_arb_in_if[L2_SOCKET_REQS + i].req_data  = '0;
        assign l2_arb_in_if[L2_SOCKET_REQS + i].rsp_ready = 1'b1;
    end

    VX_mem_bus_arb #(
        .NUM_INPUTS  (2 * L2_SOCKET_REQS),
        .NUM_OUTPUTS (L2_SOCKET_REQS),
        .DATA_SIZE   (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH   (L1_MEM_ARB_TAG_WIDTH),
        .TAG_SEL_IDX (0),
        .ARBITER     ("P"),
        // RSP_OUT_BUF=1: ensures the DXA port's buffer is empty (ready=1)
        // after DXA completes, preventing stale sel_in from backpressuring
        // the L2 bank when no response is pending.
        .RSP_OUT_BUF (1)
    ) dxa_l2_priority_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (l2_arb_in_if),
        // Drive only the socket ports; the upper indices of per_socket_mem_bus_if
        // are the graphics cache ports, bound separately below.
        .bus_out_if (per_socket_mem_bus_if[0 +: L2_SOCKET_REQS])
    );
`endif // !VX_CFG_EXT_DTCU_ENABLE

`else
`ifndef VX_CFG_EXT_DTCU_ENABLE
    // No DXA: direct socket → L2
    for (genvar i = 0; i < L2_SOCKET_REQS; ++i) begin : g_no_dxa_l2
        `ASSIGN_VX_MEM_BUS_IF (per_socket_mem_bus_if[i], socket_mem_bus_if[i]);
    end
`endif
`endif

`ifdef VX_CFG_EXT_DTCU_ENABLE

    ///////////////////////////////////////////////////////////////////////////
    // Disaggregated tensor cores

    // Start requests for the cluster engine, from all sockets.
    VX_dtcu_bus_if #(
        .TAG_WIDTH (DTCU_CLUSTER_START_TAG_WIDTH)
    ) dtcu_cluster_start_bus_if();

    VX_dtcu_bus_arb #(
        .NUM_INPUTS  (NUM_SOCKETS),
        .TAG_WIDTH   (DTCU_SOCKET_START_TAG_WIDTH),
        .ARBITER     ("R"),
        .OUT_BUF_REQ ((NUM_SOCKETS > 1) ? 3 : 0),
        .OUT_BUF_RSP ((NUM_SOCKETS > 1) ? 3 : 0)
    ) dtcu_start_arb (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_socket_dtcu_bus_if),
        .bus_out_if (dtcu_cluster_start_bus_if)
    );

    wire dtcu_busy;

`ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
    `STATIC_ASSERT (`VX_CFG_L2_ENABLED != 0, ("the cluster DTCU needs the L2 cache: it stores D and the done flag there"))

    // the cluster engine has no D port: everything goes through its one port
    VX_mem_bus_if #(
        .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH (DTCU_MEM_TAG_WIDTH)
    ) dtcu_cluster_d_bus_if();
    `UNUSED_VX_MEM_BUS_IF (dtcu_cluster_d_bus_if)

    VX_dtcu_wrap #(
        .INSTANCE_ID     (`SFORMATF(("%s-dtcu", INSTANCE_ID))),
        .ENGINE          (DTCU_ENGINE_CLUSTER),
        .START_TAG_WIDTH (DTCU_CLUSTER_START_TAG_WIDTH)
    ) dtcu_cluster (
        .clk          (clk),
        .reset        (reset),
        .start_bus_if (dtcu_cluster_start_bus_if),
        .mem_bus_if   (dtcu_cluster_mem_bus_if),
        .d_bus_if     (dtcu_cluster_d_bus_if),
    `ifdef PERF_ENABLE
        .dtcu_perf    (dtcu_cluster_perf),
    `endif
        .busy         (dtcu_busy)
    );
`else
    VX_dtcu_bus_nak #(
        .TAG_WIDTH (DTCU_CLUSTER_START_TAG_WIDTH)
    ) dtcu_cluster_nak (
        .clk    (clk),
        .reset  (reset),
        .bus_if (dtcu_cluster_start_bus_if)
    );
    assign dtcu_busy = 1'b0;
`endif

`ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
    // The read ports of all socket engines share one row of L2 lane 0.
    VX_mem_bus_arb #(
        .NUM_INPUTS  (NUM_SOCKETS),
        .NUM_OUTPUTS (1),
        .DATA_SIZE   (`VX_CFG_L1_LINE_SIZE),
        .TAG_WIDTH   (DTCU_MEM_TAG_WIDTH),
        .TAG_SEL_IDX (0),
        .ARBITER     ("R"),
        .REQ_OUT_BUF ((NUM_SOCKETS > 1) ? 3 : 0),
        .RSP_OUT_BUF ((NUM_SOCKETS > 1) ? 3 : 0)
    ) dtcu_funnel (
        .clk        (clk),
        .reset      (reset),
        .bus_in_if  (per_socket_dtcu_mem_bus_if),
        .bus_out_if (dtcu_funnel_bus_if)
    );
`endif

    // Every L2 request lane has its own fixed-priority arbiter. The rows of
    // a lane, highest priority first: the L1 of its socket, its DXA port,
    // and on lane 0 the cluster DTCU and the funnel of the socket DTCUs.
    // The cores come first so that bulk traffic of an engine cannot starve
    // them, but at most DTCU_BYPASS_LIMIT of their requests go ahead of a
    // waiting request of any other row. RSP_OUT_BUF=1 keeps a row that has
    // gone quiet from holding the response path of the lane (see the DXA-only
    // arbiter above).
    for (genvar i = 0; i < L2_SOCKET_REQS; ++i) begin : g_l2_lane
        localparam HAS_DXA   = (i < DXA_L2_GMEM_PORTS) ? 1 : 0;
        localparam HAS_DTCUC = (i == 0) ? `VX_CFG_EXT_DTCU_CLUSTER_ENABLED : 0;
        localparam HAS_DTCUS = (i == 0) ? `VX_CFG_EXT_DTCU_SOCKET_ENABLED : 0;
        localparam ROWS      = 1 + HAS_DXA + HAS_DTCUC + HAS_DTCUS;
        localparam LANE_TAG_WIDTH = L2_ARB_IN_TAG_WIDTH + `CLOG2(ROWS);

        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH (L2_ARB_IN_TAG_WIDTH)
        ) row_bus_if[ROWS]();

        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH (LANE_TAG_WIDTH)
        ) lane_bus_if[1]();

        `ASSIGN_VX_MEM_BUS_IF_EX (row_bus_if[0], socket_mem_bus_if[i], L2_ARB_IN_TAG_WIDTH, L1_MEM_ARB_TAG_WIDTH, UUID_WIDTH);

    `ifdef VX_CFG_EXT_DXA_ENABLE
        if (HAS_DXA != 0) begin : g_dxa
            `ASSIGN_VX_MEM_BUS_IF_EX (row_bus_if[1], dxa_gmem_bus_if[i], L2_ARB_IN_TAG_WIDTH, L1_MEM_ARB_TAG_WIDTH, UUID_WIDTH);
        end
    `endif

    `ifdef VX_CFG_EXT_DTCU_CLUSTER_ENABLE
        if (HAS_DTCUC != 0) begin : g_dtcuc
            `ASSIGN_VX_MEM_BUS_IF_EX (row_bus_if[1 + HAS_DXA], dtcu_cluster_mem_bus_if, L2_ARB_IN_TAG_WIDTH, DTCU_MEM_TAG_WIDTH, UUID_WIDTH);
        end
    `endif

    `ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
        if (HAS_DTCUS != 0) begin : g_dtcus
            `ASSIGN_VX_MEM_BUS_IF_EX (row_bus_if[1 + HAS_DXA + HAS_DTCUC], dtcu_funnel_bus_if[0], L2_ARB_IN_TAG_WIDTH, DTCU_FUNNEL_TAG_WIDTH, UUID_WIDTH);
        end
    `endif

        VX_mem_bus_prio_arb #(
            .NUM_INPUTS   (ROWS),
            .DATA_SIZE    (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH    (L2_ARB_IN_TAG_WIDTH),
            .TAG_SEL_IDX  (0),
            .BYPASS_LIMIT (DTCU_BYPASS_LIMIT),
            .RSP_OUT_BUF  ((ROWS > 1) ? 1 : 0)
        ) lane_arb (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (row_bus_if),
            .bus_out_if (lane_bus_if)
        );

        `ASSIGN_VX_MEM_BUS_IF_EX (per_socket_mem_bus_if[i], lane_bus_if[0], L2_TAG_WIDTH, LANE_TAG_WIDTH, UUID_WIDTH);
    end

`endif // VX_CFG_EXT_DTCU_ENABLE

    for (genvar i = 0; i < L2_MEM_PORTS; ++i) begin : g_l2_mem_out
        `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[i], l2_mem_bus_if[i]);
    end

    ///////////////////////////////////////////////////////////////////////////

    wire [NUM_SOCKETS-1:0] per_socket_busy;

`ifdef EXT_GFX_ANY_ENABLE
    // OR all socket flush reqs together; broadcast .done to every socket.
    // Sockets fire their reqs sequentially; the shared resource flushes
    // once per req (subsequent reqs see an already-empty cache).
    VX_dcr_flush_if cluster_flush_if();
    VX_dcr_flush_if per_socket_cluster_flush_if [NUM_SOCKETS]();
    wire [NUM_SOCKETS-1:0] per_socket_cluster_flush_req;
    for (genvar s = 0; s < NUM_SOCKETS; ++s) begin : g_per_socket_cluster_flush
        assign per_socket_cluster_flush_req[s]    = per_socket_cluster_flush_if[s].req;
        assign per_socket_cluster_flush_if[s].done = cluster_flush_if.done;
    end
    assign cluster_flush_if.req = (| per_socket_cluster_flush_req);
`endif

    for (genvar socket_id = 0; socket_id < NUM_SOCKETS; ++socket_id) begin : g_sockets

        VX_socket #(
            .SOCKET_ID ((CLUSTER_ID * NUM_SOCKETS) + socket_id),
            .INSTANCE_ID (`SFORMATF(("%s-socket%0d", INSTANCE_ID, socket_id)))
        ) socket (
            `SCOPE_IO_BIND  (scope_socket+socket_id)

            .clk            (clk),
            .reset          (reset),

        `ifdef PERF_ENABLE
            .sysmem_perf    (sysmem_perf_tmp),
        `endif

            .dcr_bus_if     (per_socket_dcr_bus_if[socket_id]),

            .mem_bus_if     (socket_mem_bus_if[socket_id * L1_MEM_PORTS +: L1_MEM_PORTS]),

        `ifdef VX_CFG_EXT_DXA_ENABLE
            .dxa_req_bus_if (per_socket_dxa_req_bus_if[socket_id]),
            .dxa_lmem_bus_if(per_socket_dxa_lmem_bus_if[socket_id +: 1]),
        `endif

        `ifdef VX_CFG_EXT_DTCU_ENABLE
            .dtcu_bus_if    (per_socket_dtcu_bus_if[socket_id]),
        `endif

        `ifdef VX_CFG_EXT_DTCU_SOCKET_ENABLE
            .dtcu_mem_bus_if (per_socket_dtcu_mem_bus_if[socket_id]),
        `endif

        `ifdef VX_CFG_EXT_TEX_ENABLE
            .per_socket_tex_bus_if (per_socket_tex_bus_if[socket_id]),
        `endif

        `ifdef VX_CFG_EXT_OM_ENABLE
            .per_socket_om_bus_if (per_socket_om_bus_if[socket_id]),
        `endif

        `ifdef VX_CFG_EXT_RASTER_ENABLE
            .per_socket_raster_bus_if (per_socket_raster_bus_if[socket_id]),
        `endif

        `ifdef VX_CFG_EXT_RTU_ENABLE
            .per_socket_rtu_bus_if (per_socket_rtu_bus_if[socket_id]),
        `endif

        `ifdef EXT_GFX_ANY_ENABLE
            .cluster_flush_if (per_socket_cluster_flush_if[socket_id]),
        `endif

            .kmu_bus_if     (per_socket_kmu_bus_if[socket_id +: 1]),

            .gbar_bus_if    (per_socket_gbar_bus_if[socket_id]),

            .busy           (per_socket_busy[socket_id])
        );
    end

    ///////////////////////////////////////////////////////////////////////////
    // Graphics extensions cluster integration
    ///////////////////////////////////////////////////////////////////////////

`ifdef EXT_GFX_ANY_ENABLE
    // Producer busy from the graphics block (raster engine out-of-band drain).
    wire gfx_busy;

    // Alias the graphics block's dedicated DCR array element onto a scalar
    // interface (same rationale as the DXA binding above): a constant array
    // index in a modport binding is rejected by sv2v. Pure net joins, zero cost.
    VX_dcr_bus_if gfx_dcr_bus_if();
    assign gfx_dcr_bus_if.req_valid                     = per_socket_dcr_bus_if[DCR_GFX_IDX].req_valid;
    assign gfx_dcr_bus_if.req_data                      = per_socket_dcr_bus_if[DCR_GFX_IDX].req_data;
    assign per_socket_dcr_bus_if[DCR_GFX_IDX].rsp_valid = gfx_dcr_bus_if.rsp_valid;
    assign per_socket_dcr_bus_if[DCR_GFX_IDX].rsp_data  = gfx_dcr_bus_if.rsp_data;

    VX_graphics #(
        .CLUSTER_ID (CLUSTER_ID)
    ) graphics (
        .clk        (clk),
        .reset      (reset),
    `ifdef PERF_ENABLE
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_perf                 (gfx_tex_perf),
        .tcache_perf              (gfx_tcache_perf),
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        .raster_perf              (gfx_raster_perf),
        .rcache_perf              (gfx_rcache_perf),
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        .om_perf                  (gfx_om_perf),
        .ocache_perf              (gfx_ocache_perf),
    `endif
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .per_socket_tex_bus_if    (per_socket_tex_bus_if),
        .tcache_mem_bus_if        (tcache_l2_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        .per_socket_raster_bus_if (per_socket_raster_bus_if),
        .rcache_mem_bus_if        (rcache_l2_bus_if),
        .raster_launch_if         (raster_launch_if),
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        .per_socket_om_bus_if     (per_socket_om_bus_if),
        .ocache_mem_bus_if        (ocache_l2_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        .per_socket_rtu_bus_if    (per_socket_rtu_bus_if),
        .rtcache_mem_bus_if       (rtcache_l2_bus_if),
    `endif
        .dcr_bus_if               (gfx_dcr_bus_if),
        .cluster_flush_if         (cluster_flush_if),
        .busy                     (gfx_busy)
    );

`ifdef VX_CFG_EXT_TEX_ENABLE
    `ASSIGN_VX_MEM_BUS_IF (per_socket_mem_bus_if[L2_GFX_TEX_IDX], tcache_l2_bus_if);
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    `ASSIGN_VX_MEM_BUS_IF (per_socket_mem_bus_if[L2_GFX_RASTER_IDX], rcache_l2_bus_if);
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
    `ASSIGN_VX_MEM_BUS_IF (per_socket_mem_bus_if[L2_GFX_OM_IDX], ocache_l2_bus_if);
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    `ASSIGN_VX_MEM_BUS_IF (per_socket_mem_bus_if[L2_GFX_RTU_IDX], rtcache_l2_bus_if);
`endif

`endif // EXT_GFX_ANY_ENABLE

    // A block on its way to a socket (see VX_socket): offered at this
    // cluster's input or waiting in the dispatch arbiter's output buffers.
    wire [NUM_SOCKETS-1:0] per_socket_kmu_valid;
    for (genvar i = 0; i < NUM_SOCKETS; ++i) begin : g_per_socket_kmu_valid
        assign per_socket_kmu_valid[i] = per_socket_kmu_bus_if[i].valid;
    end
    wire kmu_pending = kmu_bus_if[0].valid | (| per_socket_kmu_valid);

    wire busy_r;
    wire engines_busy;
`ifdef VX_CFG_EXT_DTCU_ENABLE
    // a GEMM runs on after the instruction that submitted it has retired
    assign engines_busy = dtcu_busy;
`else
    assign engines_busy = 1'b0;
`endif
`ifdef EXT_GFX_ANY_ENABLE
    `BUFFER_EX(busy_r, dcr_bus_if.req_valid | (|per_socket_busy) | kmu_pending | gfx_busy | engines_busy, 1'b1, 1, (NUM_SOCKETS > 1));
`else
    `BUFFER_EX(busy_r, dcr_bus_if.req_valid | (|per_socket_busy) | kmu_pending | engines_busy, 1'b1, 1, (NUM_SOCKETS > 1));
`endif
    assign busy = busy_r | dcr_bus_if.req_valid;

endmodule
