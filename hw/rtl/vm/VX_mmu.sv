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

// Per-client MMU: lookup (delegated to VX_tlb_l1) + address translation. Each
// lane probes the TLB in parallel, and on a hit this module splices the PPN
// with the page offset and checks permissions in place (N lanes translate
// per cycle). The lookup is pipelined over two cycles: a request's TLB tag
// compare runs as it enters the lane's input stage, and the hit select,
// translation and dispatch run from that stage's registers a cycle later. Misses park in the TLB's miss station and the lane keeps going
// (hit-under-miss); the fill replays the parked requests, which this module
// re-splices. A bypass request (BARE mode, flush/IO/OM attr) skips
// translation entirely. The MMU owns the tlb_bus to the shared walker and the
// fault sideband; VX_tlb_l1 owns the entry array + miss station.
module VX_mmu import VX_gpu_pkg::*, VX_tlb_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_REQS    = DCACHE_NUM_REQS,
    parameter TLB_SIZE     = `VX_CFG_DTLB_SIZE,
    parameter MSHR_SIZE    = `VX_CFG_L1_TLB_MSHR_SIZE,
    parameter REPLAY_DEPTH = 2,
    parameter EXEC_SIDE    = 0,
    // 0: the clients only read (a parked request's write data and byte enables
    // are don't-care).
    parameter WRITE_ENABLE = 1,
    // 1: a flush token holds behind its lane's parked requests (see g_parked).
    // 0: no client forwards a flush token, so none can overtake a parked write.
    parameter FLUSH_ORDER  = WRITE_ENABLE,
    // Response stage per lane toward the client (TO_OUT_BUF encoding). Keeps
    // the injected-response select off the client's response cone.
    parameter RSP_OUT_BUF  = 0,
    // Strict same-page order (the unit MMUs): a request to a page with a live
    // miss-station entry always joins it, rather than only while its lane has
    // requests parked.
    parameter ALWAYS_JOIN  = 0,
    parameter DATA_SIZE    = DCACHE_WORD_SIZE,
    parameter TAG_WIDTH    = DCACHE_TAG_WIDTH_BASE,
    parameter ADDR_WIDTH   = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DATA_SIZE),
    parameter ATTR_WIDTH   = MEM_ATTR_WIDTH,
    parameter ID_WIDTH     = `CLOG2(MSHR_SIZE)
) (
    input wire clk,
    input wire reset,

    input wire vm_active,

`ifdef PERF_ENABLE
    output mmu_perf_t    mmu_perf,
`endif

    VX_mem_bus_if.slave   core_bus_if [NUM_REQS],
    VX_mem_bus_if.master  mem_bus_if  [NUM_REQS],
    VX_tlb_bus_if.master  tlb_bus_if,
    VX_tlb_flush_if.slave  flush_if,

    VX_mmu_fault_if.master fault_if,
    // Per lane: nothing of the lane's is in the MMU's stages or parked in the
    // miss station (without lane order, any parked request holds every lane).
    output wire [NUM_REQS-1:0] lane_idle,
    output wire            empty
);
    `UNUSED_PARAM (INSTANCE_ID)

    localparam DATA_WIDTH    = DATA_SIZE * 8;

    // The client's bus as the MMU drives it: responses through an optional
    // MMU-owned stage (RSP_OUT_BUF); requests straight to the input stage.
    VX_mem_bus_if #(
        .DATA_SIZE  (DATA_SIZE),
        .TAG_WIDTH  (TAG_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .ATTR_WIDTH (ATTR_WIDTH)
    ) req_if [NUM_REQS] ();

    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_lane_bus
        VX_mem_bus_slice #(
            .DATA_SIZE   (DATA_SIZE),
            .TAG_WIDTH   (TAG_WIDTH),
            .ADDR_WIDTH  (ADDR_WIDTH),
            .ATTR_WIDTH  (ATTR_WIDTH),
            .REQ_OUT_BUF (0),
            .RSP_OUT_BUF (RSP_OUT_BUF)
        ) rsp_buf (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (core_bus_if[l]),
            .bus_out_if (req_if[l])
        );
    end
    localparam LANE_W        = `UP(`CLOG2(NUM_REQS));
    localparam PAGE_OFFSET_W = `VX_VM_PAGE_LOG2_SIZE - `CLOG2(DATA_SIZE);

    // Packed request payload (parked on miss, forwarded on hit/bypass).
    localparam F_TAG_LO    = 0;
    localparam F_ATTR_LO   = F_TAG_LO + TAG_WIDTH;
    localparam F_BYTEEN_LO = F_ATTR_LO + ATTR_WIDTH;
    localparam F_DATA_LO   = F_BYTEEN_LO + DATA_SIZE;
    localparam F_ADDR_LO   = F_DATA_LO + DATA_WIDTH;
    localparam F_RW_LO     = F_ADDR_LO + ADDR_WIDTH;
    localparam FIELDS_W    = F_RW_LO + 1;
    // Held fields (input stage, miss station): a read-only client's drop
    // {data, byteen}, which are don't-care on a read below the L1; such a
    // request leaves as a full-line read.
    localparam PFIELDS_W   = (WRITE_ENABLE != 0) ? FIELDS_W : (FIELDS_W - DATA_WIDTH - DATA_SIZE);
    localparam P_ADDR_LO   = (WRITE_ENABLE != 0) ? F_ADDR_LO : F_BYTEEN_LO;
    localparam PAYLOAD_W   = LANE_W + PFIELDS_W;

    function automatic logic [FIELDS_W-1:0] full_fields (input logic [PFIELDS_W-1:0] p);
        if (WRITE_ENABLE != 0) begin
            full_fields = FIELDS_W'(p);
        end else begin
            full_fields = FIELDS_W'({p[PFIELDS_W-1:F_BYTEEN_LO], DATA_WIDTH'(0), {DATA_SIZE{1'b1}},
                                     p[F_BYTEEN_LO-1:0]});
        end
    endfunction

    function automatic tlb_access_e access_of (input logic rw);
        access_of = (EXEC_SIDE != 0) ? TLB_ACC_EX : (rw ? TLB_ACC_WR : TLB_ACC_RD);
    endfunction

    // ---------------------------------------------------------------------
    // Per-lane request decode
    // ---------------------------------------------------------------------
    wire [NUM_REQS-1:0][PFIELDS_W-1:0]     req_pfields;
    wire [NUM_REQS-1:0][FIELDS_W-1:0]      req_fields;
    wire [NUM_REQS-1:0][ADDR_WIDTH-1:0]    req_addr;
    wire [NUM_REQS-1:0][ATTR_WIDTH-1:0]    req_attr;
    wire [NUM_REQS-1:0]                    req_rw;
    wire [NUM_REQS-1:0]                    req_valid;
    wire [NUM_REQS-1:0]                    req_bypass;
    wire [NUM_REQS-1:0][TLB_VPN_WIDTH-1:0] req_vpn;
    tlb_access_e                            req_acc [NUM_REQS];
    wire [NUM_REQS-1:0]                    req_amo;

    wire [NUM_REQS-1:0][TLB_VPN_WIDTH-1:0]   cam_vpn;
    wire [NUM_REQS-1:0]                      cam_hit;
    wire [NUM_REQS-1:0][TLB_PPN_WIDTH-1:0]   cam_ppn;
    wire [NUM_REQS-1:0][$bits(tlb_access_e)-1:0] cam_acc;
    wire [NUM_REQS-1:0]                      cam_perm;
    wire [NUM_REQS-1:0]                      cam_access_hit;
    wire [NUM_REQS-1:0]                      mshr_order;
    wire [NUM_REQS-1:0]                      mshr_join;

    // ---------------------------------------------------------------------
    // Input stage: each lane's requests enter a 2-entry queue. Its ready is a
    // register, so the client's accept does not wait on the TLB lookup, and
    // the TLB tag compare runs on the way in: the lookup a cycle later starts
    // from the registered match vector. An install or flush that lands while
    // a request waits is applied to its vector (the replaced entry no longer
    // matches, the new one may), so the vector always describes the current
    // entries.
    // ---------------------------------------------------------------------
    localparam VICTIM_W = `UP(`CLOG2(TLB_SIZE));

    wire [NUM_REQS-1:0][TLB_VPN_WIDTH-1:0] probe_vpn;
    wire [NUM_REQS-1:0][TLB_SIZE-1:0]      probe_match;
    wire [NUM_REQS-1:0][TLB_SIZE-1:0]      s1_match;
    wire [NUM_REQS-1:0]                    s1_deq;
    wire                                   install_fire;
    wire [VICTIM_W-1:0]                    install_victim;
    tlb_entry_t                            install_data;
    wire                                   flush_clear;
    wire [NUM_REQS-1:0]                    s1_busy;
    `UNUSED_VAR ({install_data.ppn, install_data.flags})

    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_in
        wire [PFIELDS_W-1:0] fields_in;
        if (WRITE_ENABLE != 0) begin : g_wr
            assign fields_in = {
                req_if[l].req_data.rw,
                req_if[l].req_data.addr,
                req_if[l].req_data.data,
                req_if[l].req_data.byteen,
                req_if[l].req_data.attr[ATTR_WIDTH-1:0],
                req_if[l].req_data.tag[TAG_WIDTH-1:0]
            };
        end else begin : g_ro
            assign fields_in = {
                req_if[l].req_data.rw,
                req_if[l].req_data.addr,
                req_if[l].req_data.attr[ATTR_WIDTH-1:0],
                req_if[l].req_data.tag[TAG_WIDTH-1:0]
            };
            `UNUSED_VAR ({req_if[l].req_data.data, req_if[l].req_data.byteen})
            `RUNTIME_ASSERT (reset || ~req_if[l].req_valid || ~req_if[l].req_data.rw,
                             ("%t: *** %s read-only MMU got a write, lane=%0d addr=0x%0h", $time, INSTANCE_ID,
                              l, req_if[l].req_data.addr))
        end
        assign probe_vpn[l] = req_if[l].req_data.addr[PAGE_OFFSET_W +: TLB_VPN_WIDTH];

        reg [1:0]                v_r;
        reg [1:0][PFIELDS_W-1:0] d_r;
        reg [1:0][TLB_SIZE-1:0]  m_r;
        reg                      rd_r, wr_r;

        wire in_ready = ~(& v_r);
        wire enq = req_if[l].req_valid && in_ready;
        assign req_if[l].req_ready = in_ready;

        always @(posedge clk) begin
            for (integer e = 0; e < 2; ++e) begin
                if (install_fire) begin
                    m_r[e][install_victim] <= tlb_vpn_match(install_data.vpn, install_data.level,
                                                            d_r[e][P_ADDR_LO + PAGE_OFFSET_W +: TLB_VPN_WIDTH]);
                end
                if (flush_clear) begin
                    m_r[e] <= '0;
                end
            end
            if (enq) begin
                d_r[wr_r] <= fields_in;
                m_r[wr_r] <= flush_clear ? '0 : probe_match[l];
            end
            if (reset) begin
                v_r  <= '0;
                rd_r <= 1'b0;
                wr_r <= 1'b0;
            end else begin
                if (enq) begin
                    v_r[wr_r] <= 1'b1;
                    wr_r <= ~wr_r;
                end
                if (s1_deq[l]) begin
                    v_r[rd_r] <= 1'b0;
                    rd_r <= ~rd_r;
                end
            end
        end

        assign req_valid[l]  = v_r[rd_r];
        assign req_pfields[l] = d_r[rd_r];
        assign req_fields[l]  = full_fields(d_r[rd_r]);
        assign s1_match[l]   = m_r[rd_r];
        assign s1_busy[l]    = (| v_r);
    end

    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_decode
        assign req_rw[l]    = req_fields[l][F_RW_LO];
        assign req_addr[l]  = req_fields[l][F_ADDR_LO +: ADDR_WIDTH];
        assign req_attr[l]  = req_fields[l][F_ATTR_LO +: ATTR_WIDTH];
        assign req_bypass[l] = ~vm_active
                            || req_attr[l][MEM_ATTR_FLUSH_OFFS]
                            || req_attr[l][MEM_ATTR_IO_OFFS]
                            || req_attr[l][MEM_ATTR_OM_OFFS];
        assign req_vpn[l] = req_addr[l][PAGE_OFFSET_W +: TLB_VPN_WIDTH];
        assign req_acc[l] = access_of(req_rw[l]);
        assign req_amo[l] = req_attr[l][MEM_ATTR_AMO_OFFS];
        assign cam_vpn[l] = req_vpn[l];
    end

    // ---------------------------------------------------------------------
    // TLB storage (lookup + miss station)
    // ---------------------------------------------------------------------
    wire                       park_valid;
    wire [TLB_VPN_WIDTH-1:0]   park_vpn;
    tlb_access_e               park_access;
    wire                       park_amo;
    wire [LANE_W-1:0]          park_lane;
    wire [NUM_REQS-1:0]        park_sel;
    wire [PAYLOAD_W-1:0]       park_payload;
    wire                       park_ready;

    wire                       replay_valid;
    wire [PAYLOAD_W-1:0]       replay_payload;
    wire [TLB_PPN_WIDTH-1:0]   replay_ppn;
    wire [TLB_LEVEL_WIDTH-1:0] replay_level;
    wire [TLB_FLAGS_WIDTH-1:0] replay_flags;
    wire                       replay_ready;

    wire                       kill_valid;
    wire                       kill_ready;

    wire                       mshr_fault_valid;
    wire [TLB_VPN_WIDTH-1:0]   mshr_fault_vpn;
    tlb_access_e               mshr_fault_access;
    wire                       tlb_empty;

    VX_tlb_l1 #(
        .NUM_REQS    (NUM_REQS),
        .TLB_SIZE     (TLB_SIZE),
        .MSHR_SIZE    (MSHR_SIZE),
        .REPLAY_DEPTH (REPLAY_DEPTH),
        .PAYLOAD_W    (PAYLOAD_W),
        .ID_WIDTH     (ID_WIDTH)
    ) tlb (
        .clk           (clk),
        .reset         (reset),
    `ifdef PERF_ENABLE
        .mmu_perf      (mmu_perf),
    `endif
        .probe_vpn     (probe_vpn),
        .probe_match   (probe_match),
        .lookup_match  (s1_match),
        .install_fire  (install_fire),
        .install_victim(install_victim),
        .install_data  (install_data),
        .lookup_vpn    (cam_vpn),
        .lookup_hit    (cam_hit),
        .lookup_ppn    (cam_ppn),
        .lookup_acc    (cam_acc),
        .lookup_amo    (req_amo),
        .lookup_perm   (cam_perm),
        .access_hit    (cam_access_hit),
        .mshr_order    (mshr_order),
        .mshr_join     (mshr_join),
        .park_valid    (park_valid),
        .park_vpn      (park_vpn),
        .park_access   (park_access),
        .park_amo      (park_amo),
        .park_sel      (park_sel),
        .park_payload  (park_payload),
        .park_ready    (park_ready),
        .replay_valid  (replay_valid),
        .replay_payload(replay_payload),
        .replay_ppn    (replay_ppn),
        .replay_level  (replay_level),
        .replay_flags  (replay_flags),
        .replay_ready  (replay_ready),
        .kill_valid    (kill_valid),
        .kill_ready    (kill_ready),
        .mshr_fault_valid  (mshr_fault_valid),
        .mshr_fault_vpn    (mshr_fault_vpn),
        .mshr_fault_access (mshr_fault_access),
        .tlb_bus_if    (tlb_bus_if),
        .flush         (flush_clear),
        .empty         (tlb_empty)
    );

    // ---------------------------------------------------------------------
    // Per-lane request category (mutually exclusive, by priority)
    // ---------------------------------------------------------------------
    wire [NUM_REQS-1:0] cat_bypass;
    wire [NUM_REQS-1:0] cat_park;
    wire [NUM_REQS-1:0] cat_hit;
    wire [NUM_REQS-1:0] cat_pfault;
    wire [NUM_REQS-1:0] pfault_fire;
    wire [NUM_REQS-1:0] pf_busy;       // a teardown's response is owed on the lane
    wire [NUM_REQS-1:0] lane_parked;   // the lane has requests in the miss station
    localparam LANE_ORDER = (EXEC_SIDE == 0) && (WRITE_ENABLE != 0)
                         && ((FLUSH_ORDER != 0) || (ALWAYS_JOIN == 0));

    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_cat
        wire xlat = req_valid[l] && !req_bypass[l];
        // A hit joins its page's live entry only to stay behind the lane's own
        // parked requests (per-lane program order). Joining otherwise would
        // funnel every access to a hot page through the one-per-cycle miss
        // station drain, and a page whose entry is joined every cycle would
        // never free. A fetch needs no order (one request in flight per warp).
        assign mshr_order[l] = (EXEC_SIDE == 0) && ((ALWAYS_JOIN != 0) || lane_parked[l]);
        assign cam_acc[l]    = req_acc[l];
        // A flush token holds behind its lane's parked requests (see g_parked).
        wire flush_hold = (FLUSH_ORDER != 0) && req_attr[l][MEM_ATTR_FLUSH_OFFS] && lane_parked[l];
        assign cat_bypass[l] = req_valid[l] && req_bypass[l] && !flush_hold;
        assign cat_park[l]   = xlat && (mshr_join[l] || !cam_hit[l]);
        assign cat_hit[l]    = xlat && !mshr_join[l] && cam_hit[l] && cam_perm[l];
        assign cat_pfault[l] = xlat && !mshr_join[l] && cam_hit[l] && !cam_perm[l];
    end

    // Park arbitration: at most one lane parks a miss per cycle, in rotating
    // priority, so a stream of misses on some lanes cannot starve another.
    // The parked fields are taken with a one-hot select straight off the lane
    // categories; the encoded lane only rides in the payload.
    localparam PARK_W = TLB_VPN_WIDTH + $bits(tlb_access_e) + 1 + PFIELDS_W;

    wire [NUM_REQS-1:0] park_requests;
    wire                grant_valid;
    wire                grant_ready;
    if (NUM_REQS > 1) begin : g_reserve
        // The arbiter selects among the preceding cycle's misses, off the
        // translation lookup; the winner parks once it still misses (a fill
        // may have turned it into a hit), and holds its reservation across
        // backpressure.
        reg [NUM_REQS-1:0] requests_r;
        always @(posedge clk) begin
            if (reset) begin
                requests_r <= '0;
            end else if (grant_ready) begin
                requests_r <= cat_park;
            end
        end
        assign park_requests = requests_r;
        assign park_valid  = (| (cat_park & park_sel));
        assign grant_ready = !park_valid || park_ready;
        `UNUSED_VAR (grant_valid)
    end else begin : g_select
        assign park_requests = cat_park;
        assign park_valid  = grant_valid;
        assign grant_ready = park_ready;
    end
    VX_rr_arbiter #(
        .NUM_REQS (NUM_REQS)
    ) park_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (park_requests),
        .grant_onehot (park_sel),
        .grant_index  (park_lane),
        .grant_valid  (grant_valid),
        .grant_ready  (grant_ready)
    );

    wire [NUM_REQS-1:0][PARK_W-1:0] park_src;
    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_park_src
        assign park_src[l] = {req_vpn[l], req_acc[l], req_amo[l], req_pfields[l]};
    end
    wire [PARK_W-1:0] park_out;
    VX_onehot_mux #(
        .DATAW (PARK_W),
        .N     (NUM_REQS)
    ) park_mux (
        .data_in  (park_src),
        .sel_in   (park_sel),
        .data_out (park_out)
    );
    assign park_vpn     = park_out[PARK_W-1 -: TLB_VPN_WIDTH];
    assign park_access  = tlb_access_e'(park_out[PFIELDS_W+1 +: $bits(tlb_access_e)]);
    assign park_amo     = park_out[PFIELDS_W];
    assign park_payload = {park_lane, park_out[PFIELDS_W-1:0]};

    // ---------------------------------------------------------------------
    // Replay decode + translation splice
    // ---------------------------------------------------------------------
    wire [LANE_W-1:0]      replay_lane   = replay_payload[PFIELDS_W +: LANE_W];
    wire [FIELDS_W-1:0]    replay_fields = full_fields(replay_payload[PFIELDS_W-1:0]);
    wire                   replay_rw     = replay_fields[F_RW_LO];
    wire [ADDR_WIDTH-1:0]  replay_raddr  = replay_fields[F_ADDR_LO +: ADDR_WIDTH];
    wire [ATTR_WIDTH-1:0]  replay_rattr  = replay_fields[F_ATTR_LO +: ATTR_WIDTH];

    wire [TLB_VPN_WIDTH-1:0] replay_vpn = replay_raddr[PAGE_OFFSET_W +: TLB_VPN_WIDTH];
    // Translation replaces the page number with the PPN, so any VA bits above
    // the VPN (the Sv39 sign-extension region) do not reach the physical addr.
    if (ADDR_WIDTH > PAGE_OFFSET_W + TLB_VPN_WIDTH) begin : g_replay_va_hi
        `UNUSED_VAR (replay_raddr[ADDR_WIDTH-1 : PAGE_OFFSET_W + TLB_VPN_WIDTH])
    end
    wire [TLB_VPN_WIDTH-1:0] replay_low = replay_vpn & ~tlb_vpn_mask(replay_level);
    wire [TLB_PPN_WIDTH-1:0] replay_ppn_sp = replay_ppn | TLB_PPN_WIDTH'(replay_low);
    wire [ADDR_WIDTH-1:0]    replay_taddr = {replay_ppn_sp, replay_raddr[PAGE_OFFSET_W-1:0]};

    tlb_access_e replay_acc;
    assign replay_acc = access_of(replay_rw);
    wire         replay_amo = replay_rattr[MEM_ATTR_AMO_OFFS];
    wire         replay_perm = tlb_perm_ok(replay_flags, replay_acc, replay_amo);

    // A null translation (an unbound sparse page) is never installed at this
    // level, so it reaches the lanes only as a replay: it is torn down like a
    // fault, without the report.
    wire replay_null = replay_flags[TLB_FLAG_N];
    wire replay_push = replay_valid && replay_perm && !replay_null; // forwards into a lane
    wire replay_drop = replay_valid && !replay_perm;  // permission fault
    wire replay_void = replay_valid && replay_perm && replay_null;

    // Kill teardown: a faulting access — a structural fault drained from the
    // miss station (kill_valid) or a permission fault caught re-checking a
    // replay (replay_drop) — or an access to an unbound page (replay_void)
    // still owes the pipeline a response. A data-side load or atomic is
    // answered with zeroed data; a plain store and every fetch retire
    // silently. `kill_*` reuse the replay decode.
    wire                  kill_any     = kill_valid || replay_drop || replay_void;
    wire [TAG_WIDTH-1:0]  kill_tag     = replay_fields[F_TAG_LO +: TAG_WIDTH];
    if (EXEC_SIDE != 0) begin : g_no_kill_rsp
        // A fetch teardown is answered by the fault report alone.
        `UNUSED_VAR (kill_tag)
    end
    wire                  kill_needs_rsp = (EXEC_SIDE == 0) && (!replay_rw || replay_amo);
    wire [NUM_REQS-1:0]  kill_to_lane;
    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_kill_sel
        assign kill_to_lane[l] = kill_any && kill_needs_rsp && (replay_lane == LANE_W'(l));
    end
    wire [NUM_REQS-1:0]  core_rsp_ready;
    wire [NUM_REQS-1:0]  kill_buf_ready;
    assign kill_ready = kill_needs_rsp ? kill_buf_ready[replay_lane] : 1'b1;

    wire [FIELDS_W-1:0] replay_out_fields = {
        replay_rw, replay_taddr,
        replay_fields[F_DATA_LO +: DATA_WIDTH],
        replay_fields[F_BYTEEN_LO +: DATA_SIZE],
        replay_rattr,
        replay_fields[F_TAG_LO +: TAG_WIDTH]
    };

    wire [NUM_REQS-1:0] replay_to_lane;
    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_replay_sel
        assign replay_to_lane[l] = replay_push && (replay_lane == LANE_W'(l));
    end

    // ---------------------------------------------------------------------
    // Per-lane output pipeline (bypass / hit / replay -> registered stage)
    // ---------------------------------------------------------------------
    wire [NUM_REQS-1:0] pipe_ready;

    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_pipe
        wire [TLB_PPN_WIDTH-1:0] hit_ppn = cam_ppn[l];
        wire [ADDR_WIDTH-1:0]    hit_taddr = {hit_ppn, req_addr[l][PAGE_OFFSET_W-1:0]};

        wire [FIELDS_W-1:0] new_fields = cat_bypass[l]
            ? req_fields[l]
            : { req_rw[l], hit_taddr,
                req_fields[l][F_DATA_LO +: DATA_WIDTH],
                req_fields[l][F_BYTEEN_LO +: DATA_SIZE],
                req_attr[l],
                req_fields[l][F_TAG_LO +: TAG_WIDTH] };

        wire forward_new = (cat_bypass[l] || cat_hit[l]) && !replay_to_lane[l];

        wire                pipe_valid_in = replay_to_lane[l] || forward_new;
        wire [FIELDS_W-1:0] pipe_data_in  = replay_to_lane[l] ? replay_out_fields : new_fields;

        // SIZE=2/OUT_REG=1 registers this stage's outgoing request onto
        // mem_bus_if and presents a registered ready_in (pipe_ready), keeping the
        // accept cone shallow; a DEPTH=1 pipe would leave ready_in combinational.
        VX_elastic_buffer #(
            .DATAW   (FIELDS_W),
            .SIZE    (2),
            .OUT_REG (1)
        ) out_pipe (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (pipe_valid_in),
            .ready_in  (pipe_ready[l]),
            .data_in   (pipe_data_in),
            .data_out  (mem_bus_if[l].req_data),
            .ready_out (mem_bus_if[l].req_ready),
            .valid_out (mem_bus_if[l].req_valid)
        );

        assign cam_access_hit[l] = cat_hit[l] && !replay_to_lane[l] && pipe_ready[l];

        // A permission fault caught on a hit is torn down like one caught on
        // a replay: a load or atomic still owes the pipeline its (zeroed)
        // response. The request leaves into a per-lane slot that answers from
        // the next cycle, when no replay teardown holds the lane: the hit and
        // permission decode stays off the client's response cone, which loops
        // back through the client's response ready into the drain pop.
        wire                 pf_accept;
        wire                 pf_rsp_valid;
        wire [TAG_WIDTH-1:0] pf_rsp_tag;
        wire                 kill_rsp_valid;
        wire [TAG_WIDTH-1:0] kill_rsp_tag;
        if (EXEC_SIDE == 0) begin : g_pf_rsp
            // A teardown's response waits in a registered buffer and is
            // answered from the next cycle, so the replay decode that picks
            // its lane stays off the client's response path.
            VX_elastic_buffer #(
                .DATAW   (TAG_WIDTH),
                .SIZE    (2),
                .OUT_REG (1)
            ) kill_buf (
                .clk       (clk),
                .reset     (reset),
                .valid_in  (kill_to_lane[l]),
                .ready_in  (kill_buf_ready[l]),
                .data_in   (kill_tag),
                .data_out  (kill_rsp_tag),
                .valid_out (kill_rsp_valid),
                .ready_out (core_rsp_ready[l])
            );

            wire pf_needs_rsp = !req_rw[l] || req_amo[l];
            reg                 pf_rsp_valid_r;
            reg [TAG_WIDTH-1:0] pf_rsp_tag_r;
            wire pf_rsp_fire = pf_rsp_valid_r && !kill_rsp_valid && core_rsp_ready[l];
            always @(posedge clk) begin
                if (reset) begin
                    pf_rsp_valid_r <= 1'b0;
                end else if (pf_rsp_valid_r) begin
                    pf_rsp_valid_r <= ~pf_rsp_fire;
                end else begin
                    pf_rsp_valid_r <= cat_pfault[l] && pf_needs_rsp;
                end
            end
            // An empty slot loads unconditionally so the tag's enable stays
            // off the lookup cone; only the valid bit depends on the fault.
            always @(posedge clk) begin
                if (~pf_rsp_valid_r) begin
                    pf_rsp_tag_r <= req_fields[l][F_TAG_LO +: TAG_WIDTH];
                end
            end
            assign pf_accept    = !(pf_needs_rsp && pf_rsp_valid_r);
            assign pf_rsp_valid = pf_rsp_valid_r;
            assign pf_rsp_tag   = pf_rsp_tag_r;
        end else begin : g_pf_no_rsp
            // A fetch is answered by the fault report alone.
            assign pf_accept         = 1'b1;
            assign pf_rsp_valid      = 1'b0;
            assign pf_rsp_tag        = '0;
            assign kill_buf_ready[l] = 1'b1;
            assign kill_rsp_valid    = 1'b0;
            assign kill_rsp_tag      = '0;
            `UNUSED_VAR (kill_to_lane[l])
            `UNUSED_VAR (core_rsp_ready[l])
        end
        assign pf_busy[l] = pf_rsp_valid || kill_rsp_valid;

        // The input stage's head leaves.
        assign s1_deq[l] =
              cat_bypass[l] ? (!replay_to_lane[l] && pipe_ready[l])
            : cat_hit[l]    ? (!replay_to_lane[l] && pipe_ready[l])
            : cat_park[l]   ? (park_sel[l] && park_ready)
            : cat_pfault[l] ? pf_accept
            : 1'b0;
        assign pfault_fire[l] = cat_pfault[l] && s1_deq[l];

        // Response path wires straight back, except a teardown injects a
        // zeroed response ahead of the cache reply for its lane. The injected
        // tag is chosen ahead of the one select on the reply.
        wire                 inj_rsp = kill_rsp_valid || pf_rsp_valid;
        wire [TAG_WIDTH-1:0] inj_tag = kill_rsp_valid ? kill_rsp_tag : pf_rsp_tag;
        assign core_rsp_ready[l] = req_if[l].rsp_ready;
        assign req_if[l].rsp_valid     = inj_rsp || mem_bus_if[l].rsp_valid;
        assign req_if[l].rsp_data.data = inj_rsp ? '0 : mem_bus_if[l].rsp_data.data;
        assign req_if[l].rsp_data.tag  = inj_rsp ? inj_tag : mem_bus_if[l].rsp_data.tag;
        assign mem_bus_if[l].rsp_ready = req_if[l].rsp_ready && ~inj_rsp;
    end

    assign replay_ready = replay_valid && (replay_push ? pipe_ready[replay_lane] : kill_ready);

    // ---------------------------------------------------------------------
    // Per-lane parked count, up on a park, down on the replay or kill that
    // drains it. It orders the lane's same-page hits behind its parked
    // requests (mshr_order, unless ALWAYS_JOIN), and under FLUSH_ORDER a flush
    // token, which bypasses translation, behind all of them: the token reaches
    // the cache behind every earlier request of its lane, which a
    // FLUSH_FORWARD cache relies on to forward it behind that port's writes.
    // Only a data-side MMU with writing clients counts, and only when one of
    // those two needs it: a read or fetch overtaken by a hit or a token is
    // still answered
    // correctly.
    // ---------------------------------------------------------------------
    localparam PCNT_W = `CLOG2(MSHR_SIZE * REPLAY_DEPTH + 2);
    wire park_take  = park_valid && park_ready;
    wire drain_take = replay_ready || (kill_valid && kill_ready);

    if (LANE_ORDER) begin : g_lane_order
        for (genvar l = 0; l < NUM_REQS; ++l) begin : g_parked
            // The park and drain events are registered and folded into the
            // count a cycle later, keeping the count's adder off their cones
            // (a kill's drain waits on its lane's response buffer). The lane
            // is parked while the count with the pending events applied is
            // non-zero: a token cannot drain in the cycle it parks, so with a
            // pending park it is.
            reg [PCNT_W-1:0] parked_cnt_r;
            reg              inc_r, dec_r;
            wire inc = park_take && (park_lane == LANE_W'(l));
            wire dec = drain_take && (replay_lane == LANE_W'(l));
            always @(posedge clk) begin
                if (reset) begin
                    parked_cnt_r <= '0;
                    inc_r <= 1'b0;
                    dec_r <= 1'b0;
                end else begin
                    parked_cnt_r <= parked_cnt_r + PCNT_W'(inc_r) - PCNT_W'(dec_r);
                    inc_r <= inc;
                    dec_r <= dec;
                end
            end
            assign lane_parked[l] = inc_r || (parked_cnt_r != PCNT_W'(dec_r));
            `RUNTIME_ASSERT (reset || ~dec || lane_parked[l],
                             ("%t: *** %s lane %0d drained more than it parked", $time, INSTANCE_ID, l))
        end
    end else begin : g_no_lane_order
        assign lane_parked = '0;
        `UNUSED_VAR (park_take)
        `UNUSED_VAR (drain_take)
    end

    // ---------------------------------------------------------------------
    // Fault sideband to the fault-latch surface. Structural faults come from
    // the walker via the MSHR; permission faults are detected here on hits
    // and replays.
    // ---------------------------------------------------------------------
    wire perm_fault_any = (| pfault_fire) || replay_drop;
    reg [TLB_VPN_WIDTH-1:0] perm_fault_vpn;
    reg                     perm_fault_amo;
    always @(*) begin
        perm_fault_vpn = replay_vpn;
        perm_fault_amo = replay_amo;
        for (int l = NUM_REQS-1; l >= 0; --l) begin
            if (pfault_fire[l]) begin
                perm_fault_vpn = req_vpn[l];
                perm_fault_amo = req_amo[l];
            end
        end
    end

    wire [TLB_VPN_WIDTH-1:0] fault_vpn_sel = mshr_fault_valid ? mshr_fault_vpn : perm_fault_vpn;

    assign fault_if.valid  = mshr_fault_valid || perm_fault_any;
    // faulting page's base virtual address (VPN placed at the page boundary)
    assign fault_if.va     = `VX_CFG_XLEN'(fault_vpn_sel) << `VX_VM_PAGE_LOG2_SIZE;
    assign fault_if.access = mshr_fault_valid ? mshr_fault_access
                           : (EXEC_SIDE != 0) ? TLB_ACC_EX : TLB_ACC_WR;
    // a structural fault leaves the miss station without its AMO intent
    assign fault_if.amo    = mshr_fault_valid ? 1'b0 : perm_fault_amo;

    // ---------------------------------------------------------------------
    // Flush: invalidate the CAM and miss station once outstanding walks drain.
    // ---------------------------------------------------------------------
    assign flush_clear = flush_if.req && tlb_empty;
    assign flush_if.done = flush_if.req && tlb_empty;

    // ---------------------------------------------------------------------
    // Drain status
    // ---------------------------------------------------------------------
    // The MMU holds no request when its input and output stages are empty and
    // the TLB miss station is idle. `empty` is state only: a request still
    // waiting at the input belongs to its client, which covers it (each client
    // waits for its own incoming request, so one client's drain does not wait
    // on another's).
    wire [NUM_REQS-1:0] pipe_busy;
    for (genvar l = 0; l < NUM_REQS; ++l) begin : g_busy
        assign pipe_busy[l] = s1_busy[l] || mem_bus_if[l].req_valid || pf_busy[l];
    end
    assign empty = ~(| pipe_busy) && tlb_empty;
    // A lane is idle when none of its own requests is held: with lane order
    // the miss station's share is the lane's parked count, so another lane's
    // walks never hold it; without it, the whole miss station counts.
    if (LANE_ORDER) begin : g_lane_idle
        assign lane_idle = ~pipe_busy & ~lane_parked;
    end else begin : g_shared_idle
        assign lane_idle = ~pipe_busy & {NUM_REQS{tlb_empty}};
    end

endmodule
