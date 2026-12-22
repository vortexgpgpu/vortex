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

// DTCU control unit.
//
// Runs one GEMM descriptor at a time: reads it, walks its output tiles
// (columns inner, rows outer) and, inside an output tile, its K tiles. Three
// workers do the work. Each is started with a kick and reports the end of that
// kick with a pulse:
//   - the loader fetches the operands of one K tile into one of the two
//     operand buffers and, with the first K tile of an output tile, C into one
//     accumulator half;
//   - the array computes one K tile from a loaded buffer;
//   - the store writes one accumulator half to D.
//
// The work overlaps. While the array computes K tile j the loader fills the
// other buffer with K tile j+1. During the last K tile of an output tile the
// loader already fetches the first K tile of the next output tile, into the
// other accumulator half, and the finished tile is stored in the background.
// On the last output tile the next queued descriptor is read ahead and its
// first K tile is fetched the same way, so descriptors follow each other
// without a gap. A descriptor with NO_TMA runs without any of this overlap.
//
// Decisions use only this unit's own registers: one busy bit per worker (set
// by the kick, cleared by the worker's done pulse) and, per operand buffer,
// "loaded" (rdy) and "in the array" (act). The workers' ready outputs take
// part in the kick transfer only.

module VX_dtcu_ctrl import VX_gpu_pkg::*, VX_tcu_pkg::*, VX_dtcu_pkg::*; #(
    parameter ENGINE         = DTCU_ENGINE_SOCKET,
    parameter LOOKAHEAD      = 1, // read the next queued descriptor during the last output tile
    parameter DONE_LOAD_GATE = 0  // 1: no operand line is issued while a done flag is pending
) (
    input wire clk,
    input wire reset,

    // descriptor queue
    input  wire                         q_valid,
    input  wire [DTCU_ADDR_W-1:0]       q_addr,
    output wire                         q_pop,

    // descriptor read; the decoder sits between the response and this unit
    output wire                         dr_valid,
    input  wire                         dr_ready,
    output wire [DTCU_LINE_AW-1:0]      dr_line,
    input  wire                         dr_rsp_valid,
    output wire [DTCU_ADDR_W-1:0]       dd_addr,
    input  wire dtcu_desc_t             dd_desc,
    input  wire [DTCU_ERR_BITS-1:0]     dd_err,

    // done flag store
    output wire                         df_valid,
    input  wire                         df_ready,
    output wire [DTCU_ADDR_W-1:0]       df_addr,
    output wire [31:0]                  df_value,

    // loader
    output wire                         ld_valid,
    input  wire                         ld_ready,
    output wire dtcu_ld_kick_t          ld_kick,
    input  wire                         ld_done,
    output wire                         ld_gate,
    output wire                         opw_block,
    output wire                         accw_block,

    // array
    output wire                         arr_start_valid,
    input  wire                         arr_start_ready,
    output wire                         arr_start_buf,
    output wire                         arr_start_half,
    output wire                         arr_start_first_k,
    output wire                         arr_start_zero_acc,
    output wire [TCU_FMT_WIDTH-1:0]     arr_start_fmt_s,
    output wire [DTCU_N_BITS-1:0]       arr_start_tile_n,
    output wire [DTCU_M_BITS-1:0]       arr_start_m_valid,
    output wire [DTCU_N_BITS-1:0]       arr_start_n_valid,
    output wire [3:0]                   arr_start_k_valid,
    input  wire                         arr_ktile_done,

    // store
    output wire                         st_valid,
    input  wire                         st_ready,
    output wire dtcu_st_kick_t          st_kick,
    input  wire                         st_done,
    input  wire [1:0]                   st_rd_lock,

    // status
    output wire                         ctrl_busy,
    output wire                         ev_desc_wait,
    output wire                         ev_k0_lock_wait
);
    localparam TILE_M = (ENGINE == DTCU_ENGINE_CLUSTER) ? DTCU_CLUSTER_TILE_M : DTCU_SOCKET_TILE_M;
    localparam KIDXW  = DTCU_KIDX_BITS;

    // main state
    localparam S_IDLE        = 4'd0;
    localparam S_DESC_REQ    = 4'd1; // descriptor read request pending
    localparam S_DESC_WAIT   = 4'd2; // descriptor read outstanding
    localparam S_TILE_LOAD   = 4'd3; // waiting to start the first K tile of an output tile
    localparam S_COMPUTE     = 4'd4; // the K tiles of the output tile pass through the array
    localparam S_TILE_STORE  = 4'd5; // handing the finished output tile to the store
    localparam S_STORE_BLOCK = 4'd6; // NO_TMA: waiting for that store to finish
    localparam S_FINAL       = 4'd7; // last output tile handed off, or descriptor invalid
    localparam S_DONE_WAIT   = 4'd8; // waiting for this descriptor's done flag to leave

    // next-descriptor (lookahead) state
    localparam N_NONE  = 2'd0;
    localparam N_REQ   = 2'd1; // read request pending
    localparam N_WAIT  = 2'd2; // read outstanding
    localparam N_READY = 2'd3; // decoded, waiting to be adopted

    ///////////////////////////////////////////////////////////////////////////
    // Registers

    reg [3:0]               state;

    // current descriptor and the origin of its current output tile
    reg [DTCU_ADDR_W-1:0]   cur_addr;
    dtcu_desc_t             cur;
    reg [DTCU_ERR_BITS-1:0] cur_err;
    reg [15:0]              m0, n0;

    reg                     cb;     // buffer of the K tile last kicked into the array, or of the next first K tile
    reg                     half;   // accumulator half of the current output tile
    reg [KIDXW-1:0]         arr_k;  // K tile last kicked into the array
    reg [1:0]               infl;   // K tiles in the array (kicked, ktile_done not seen)
    reg [1:0]               rdy;    // per buffer: completely loaded, not yet kicked into the array
    reg [1:0]               act;    // per buffer: belongs to a K tile in the array

    // load channel
    reg                     lk_valid;
    dtcu_ld_kick_t          lk;
    reg                     ld_busy;         // from the kick written to lk until its ld_done
    reg                     ld_buf, ld_half; // targets of the kick last handed to the loader

    reg                     st_busy;         // from a store kick until its st_done

    // the first K tile of the next output tile (of this or of the next
    // descriptor) is already being fetched, into buffer k0_buf
    reg                     k0_issued;
    reg                     k0_buf;

    // looked-ahead descriptor
    reg [1:0]               nd_state;
    reg [DTCU_ADDR_W-1:0]   nd_addr;
    dtcu_desc_t             nd;
    reg [DTCU_ERR_BITS-1:0] nd_err;

    // pending done flag
    reg                     dp_valid;
    reg                     dp_armed; // every store of the flagged descriptor has finished
    reg [DTCU_ADDR_W-1:0]   dp_addr;
    reg [31:0]              dp_value;

    ///////////////////////////////////////////////////////////////////////////
    // Geometry of the current output tile. The number of output tiles is never
    // computed: the last tile of a row and the last row are found by comparison.

    function automatic logic [DTCU_M_BITS-1:0] rows_in (
        input logic [15:0] dim, // M
        input logic [15:0] org  // first row of the tile, org < dim
    );
        logic [15:0] left;
        left = dim - org;
        return (left >= 16'(TILE_M)) ? DTCU_M_BITS'(TILE_M) : left[DTCU_M_BITS-1:0];
    endfunction

    function automatic logic [DTCU_N_BITS-1:0] cols_in (
        input logic [15:0]            dim, // N
        input logic [15:0]            org, // first column of the tile, org < dim
        input logic [DTCU_N_BITS-1:0] tile_n
    );
        logic [15:0] left;
        left = dim - org;
        return (left >= 16'(tile_n)) ? tile_n : left[DTCU_N_BITS-1:0];
    endfunction

    // K words of K tile k that lie inside the matrix
    function automatic logic [3:0] kwords_in (
        input logic [KIDXW-1:0] k,
        input logic [KIDXW-1:0] k_last,
        input logic [3:0]       kw_last
    );
        return (k == k_last) ? kw_last : 4'(DTCU_TILE_K_WORDS);
    endfunction

    wire [16:0] m0_end = 17'(m0) + 17'(TILE_M);
    wire [16:0] n0_end = 17'(n0) + 17'(cur.tile_n);
    wire last_m   = (m0_end >= 17'(cur.M));
    wire last_n   = (n0_end >= 17'(cur.N));
    wire has_next = ~(last_m && last_n);

    wire [15:0] next_m0 = last_n ? m0_end[15:0] : m0;
    wire [15:0] next_n0 = last_n ? 16'd0 : n0_end[15:0];

    wire [DTCU_M_BITS-1:0] cur_m_valid = rows_in(cur.M, m0);
    wire [DTCU_N_BITS-1:0] cur_n_valid = cols_in(cur.N, n0, cur.tile_n);

    ///////////////////////////////////////////////////////////////////////////
    // Events

    wire in_tile_load = (state == S_TILE_LOAD);
    wire in_compute   = (state == S_COMPUTE);
    wire in_final     = (state == S_FINAL);

    wire arr_fire = arr_start_valid && arr_start_ready;
    wire st_fire  = st_valid && st_ready;
    wire ld_fire  = lk_valid && ld_ready;
    wire df_fire  = df_valid && df_ready;

    // one descriptor read is outstanding at a time: its response belongs to
    // whichever of the two state machines is waiting
    wire dr_rsp_main = (state == S_DESC_WAIT) && dr_rsp_valid;
    wire dr_rsp_nd   = (nd_state == N_WAIT) && dr_rsp_valid;

    // a descriptor that was not read ahead starts from the queue
    wire start_pop = q_valid && ((state == S_IDLE) || ((state == S_DONE_WAIT) && ~dp_valid));

    // COMPUTE: K tile arr_k is the youngest one in the array
    wire more_k = (arr_k != cur.k_last);
    wire [KIDXW-1:0] arr_k_p1 = arr_k + KIDXW'(1);
    wire [KIDXW-1:0] arr_k_p2 = arr_k + KIDXW'(2);

    // next K tile into the array; with the overlap its successor is fetched
    // into the buffer this kick leaves behind
    wire kick_next_k = in_compute && arr_fire;

    // NO_TMA: the next K tile is fetched only when the array is empty
    wire fetch_on_empty = in_compute && cur.no_tma && more_k && (infl == 0) && ~rdy[~cb] && ~ld_busy;

    // The last K tile is in the array and the load channel is free: fetch the
    // first K tile of the next output tile, or of the looked-ahead descriptor.
    wire nd_usable   = (nd_state == N_READY) && (nd_err == 0);
    wire fetch_ahead = in_compute && ~cur.no_tma && ~more_k && ~k0_issued && ~ld_busy
                    && (has_next || nd_usable);

    // Last output tile: take the next descriptor out of the queue and read it.
    // This frees a queue slot before the current descriptor has finished.
    wire read_ahead = in_compute && (LOOKAHEAD != 0) && ~cur.no_tma && ~has_next
                   && (nd_state == N_NONE) && q_valid;

    // ktile_done belongs to the oldest K tile in the array; the output tile
    // is complete when its last K tile leaves
    wire k_leave   = in_compute && arr_ktile_done;
    wire last_done = k_leave && ~more_k && (infl == 2'd1);

    // the store took the finished tile (NO_TMA: and has finished it): next tile
    wire next_tile_act = ((state == S_TILE_STORE) && st_fire && ~cur.no_tma)
                      || ((state == S_STORE_BLOCK) && ~st_busy);
    wire tile_switch   = next_tile_act && has_next;

    // FINAL, first match:
    //   the looked-ahead descriptor is decoded and no older flag is pending:
    //     retire this descriptor and continue with the next one at once;
    //   the last store still runs: wait;
    //   a descriptor read is outstanding or an older flag is pending: wait;
    //   otherwise retire this descriptor.
    wire adopt           = in_final && (nd_state == N_READY) && ~dp_valid;
    wire final_desc_wait = in_final && ~adopt && ~st_busy && (nd_state != N_NONE);
    wire retire_plain    = in_final && ~st_busy && (nd_state == N_NONE) && ~dp_valid;

    wire retire    = adopt || retire_plain;
    wire adopt_run = adopt && (nd_err == 0); // an invalid descriptor only gets its flag

    ///////////////////////////////////////////////////////////////////////////
    // Load kick. One of seven events writes it; the load channel is free at
    // each of them, so the loader takes the kick in the next cycle.

    wire lkw_desc  = dr_rsp_main && (dd_err == 0);                                 // K tile 0 of tile (0,0)
    wire lkw_k1    = in_tile_load && arr_fire && ~cur.no_tma && (cur.k_last != 0); // K tile 1
    wire lkw_next  = kick_next_k && ~cur.no_tma && (arr_k_p1 != cur.k_last);       // K tile arr_k + 2
    wire lkw_empty = fetch_on_empty;                                               // K tile arr_k + 1
    wire lkw_ahead = fetch_ahead;                                                  // K tile 0, fetched ahead
    wire lkw_tile  = tile_switch && ~k0_issued;                                    // K tile 0 of the next tile
    wire lkw_adopt = adopt_run && ~k0_issued;                                      // K tile 0 of the adopted descriptor

    wire lk_wr = lkw_desc || lkw_k1 || lkw_next || lkw_empty || lkw_ahead || lkw_tile || lkw_adopt;

    // descriptor, output tile, K tile, buffer and half the kick is for
    wire lk_of_dd    = lkw_desc;
    wire lk_of_nd    = lkw_adopt || (lkw_ahead && ~has_next);
    wire lk_org_zero = lk_of_dd || lk_of_nd;
    wire lk_org_next = lkw_tile || (lkw_ahead && has_next);

    dtcu_desc_t lk_d;
    always @(*) begin
        if (lk_of_dd) begin
            lk_d = dd_desc;
        end else if (lk_of_nd) begin
            lk_d = nd;
        end else begin
            lk_d = cur;
        end
    end

    wire [15:0] lk_m0 = lk_org_zero ? 16'd0 : (lk_org_next ? next_m0 : m0);
    wire [15:0] lk_n0 = lk_org_zero ? 16'd0 : (lk_org_next ? next_n0 : n0);

    wire [KIDXW-1:0] lk_k = lkw_k1    ? KIDXW'(1) :
                            lkw_next  ? arr_k_p2 :
                            lkw_empty ? arr_k_p1 :
                                        KIDXW'(0);

    // K tiles of one output tile alternate between the two buffers; a first K
    // tile that is fetched ahead goes to the buffer the last K tile does not use
    wire lk_buf  = (lkw_k1 || lkw_empty || lkw_ahead) ? ~cb : cb;
    wire lk_half = (lkw_ahead || lkw_tile || lkw_adopt) ? ~half : half;

    dtcu_ld_kick_t lk_n;
    always @(*) begin
        lk_n.buf_sel   = lk_buf;
        lk_n.half      = lk_half;
        lk_n.first_k   = (lk_k == 0);
        lk_n.zero_acc  = lk_d.zero_acc;
        lk_n.ptrA      = lk_d.ptrA;
        lk_n.ptrB      = lk_d.ptrB;
        lk_n.ptrC      = lk_d.ptrC;
        lk_n.ldmA      = lk_d.ldmA;
        lk_n.ldmB      = lk_d.ldmB;
        lk_n.ldmC      = lk_d.ldmC;
        lk_n.m0        = lk_m0;
        lk_n.n0        = lk_n0;
        lk_n.k_idx     = lk_k;
        lk_n.m_valid   = rows_in(lk_d.M, lk_m0);
        lk_n.n_valid   = cols_in(lk_d.N, lk_n0, lk_d.tile_n);
        lk_n.k_valid   = kwords_in(lk_k, lk_d.k_last, lk_d.kw_last);
        lk_n.k_partial = (lk_k == lk_d.k_last) && lk_d.k_odd;
    end

    `UNUSED_VAR ({lk_d.ptrD, lk_d.ldmD, lk_d.K, lk_d.no_tma})

    ///////////////////////////////////////////////////////////////////////////
    // Operand buffer bookkeeping. A buffer is loaded (rdy) from the ld_done of
    // its load kick until it is kicked into the array, and in the array (act)
    // from that kick until the ktile_done of its K tile: the buffer of the
    // oldest K tile in the array.

    wire rel_buf = (infl == 2'd2) ? ~cb : cb;

    // a buffer handed to the loader is not loaded before that kick's ld_done
    wire [1:0] kick_sel = {2{arr_fire}} & {arr_start_buf, ~arr_start_buf};
    wire [1:0] rdy_set  = {2{ld_done}} & {ld_buf, ~ld_buf};
    wire [1:0] rdy_clr  = kick_sel | ({2{lk_wr}} & {lk_buf, ~lk_buf});
    wire [1:0] act_set  = kick_sel;
    wire [1:0] act_clr  = {2{k_leave}} & {rel_buf, ~rel_buf};

    ///////////////////////////////////////////////////////////////////////////
    // State

    always @(posedge clk) begin
        if (reset) begin
            state     <= S_IDLE;
            nd_state  <= N_NONE;
            cb        <= 0;
            half      <= 0;
            arr_k     <= '0;
            infl      <= '0;
            rdy       <= '0;
            act       <= '0;
            lk_valid  <= 0;
            ld_busy   <= 0;
            ld_buf    <= 0;
            ld_half   <= 0;
            st_busy   <= 0;
            k0_issued <= 0;
            k0_buf    <= 0;
            dp_valid  <= 0;
            dp_armed  <= 0;
        end else begin
            case (state)
            S_IDLE: begin
                if (q_valid) begin
                    state <= S_DESC_REQ;
                end
            end
            S_DESC_REQ: begin
                if (dr_ready) begin
                    state <= S_DESC_WAIT;
                end
            end
            S_DESC_WAIT: begin
                if (dr_rsp_valid) begin
                    state <= (dd_err != 0) ? S_FINAL : S_TILE_LOAD;
                end
            end
            S_TILE_LOAD: begin
                if (arr_fire) begin
                    state <= S_COMPUTE;
                end
            end
            S_COMPUTE: begin
                if (last_done) begin
                    state <= S_TILE_STORE;
                end
            end
            S_TILE_STORE: begin
                if (st_fire) begin
                    state <= cur.no_tma ? S_STORE_BLOCK : (has_next ? S_TILE_LOAD : S_FINAL);
                end
            end
            S_STORE_BLOCK: begin
                if (~st_busy) begin
                    state <= has_next ? S_TILE_LOAD : S_FINAL;
                end
            end
            S_FINAL: begin
                if (adopt) begin
                    // an invalid adopted descriptor only gets its flag
                    state <= (nd_err != 0) ? S_FINAL : S_TILE_LOAD;
                end else if (retire_plain) begin
                    state <= S_DONE_WAIT;
                end
            end
            S_DONE_WAIT: begin
                if (~dp_valid) begin
                    state <= q_valid ? S_DESC_REQ : S_IDLE;
                end
            end
            default: begin
                state <= S_IDLE;
            end
            endcase

            // The lookahead runs beside the main state machine from the
            // moment it is engaged.
            case (nd_state)
            N_NONE: begin
                if (read_ahead) begin
                    nd_state <= N_REQ;
                end
            end
            N_REQ: begin
                if (dr_ready) begin
                    nd_state <= N_WAIT;
                end
            end
            N_WAIT: begin
                if (dr_rsp_valid) begin
                    nd_state <= N_READY;
                end
            end
            N_READY: begin
                if (adopt) begin
                    nd_state <= N_NONE;
                end
            end
            endcase

            // buffer and half of the output tile
            if (start_pop) begin
                cb   <= 0;
                half <= 0;
            end
            if (kick_next_k) begin
                cb <= ~cb;
            end
            if (tile_switch || adopt) begin
                half <= ~half;
            end
            if ((tile_switch || adopt_run) && k0_issued) begin
                cb <= k0_buf;
            end

            if (fetch_ahead) begin
                k0_issued <= 1;
                k0_buf    <= ~cb;
            end else if (tile_switch || adopt_run) begin
                k0_issued <= 0;
            end

            // K tiles in the array
            if (in_tile_load && arr_fire) begin
                arr_k <= '0;
                infl  <= 2'd1;
            end else if (in_compute) begin
                if (kick_next_k) begin
                    arr_k <= arr_k_p1;
                end
                infl <= infl + 2'(kick_next_k) - 2'(k_leave);
            end

            rdy <= (rdy | rdy_set) & ~rdy_clr;
            act <= (act | act_set) & ~act_clr;

            // load channel
            if (lk_wr) begin
                lk_valid <= 1;
            end else if (ld_fire) begin
                lk_valid <= 0;
            end
            if (lk_wr) begin
                ld_busy <= 1;
            end else if (ld_done) begin
                ld_busy <= 0;
            end
            if (ld_fire) begin
                ld_buf  <= lk.buf_sel;
                ld_half <= lk.half;
            end

            // store channel
            if (st_fire) begin
                st_busy <= 1;
            end else if (st_done) begin
                st_busy <= 0;
            end

            // Done flag. It is requested only once the stores of its
            // descriptor have finished: st_busy is still 1 in the cycle a
            // descriptor is retired right behind the kick of its last tile.
            if (retire) begin
                dp_valid <= 1;
                dp_armed <= ~st_busy;
            end else if (dp_valid) begin
                dp_armed <= dp_armed || ~st_busy;
                if (df_fire) begin
                    dp_valid <= 0;
                end
            end
        end

        // current descriptor
        if (start_pop) begin
            cur_addr <= q_addr;
        end
        if (dr_rsp_main) begin
            cur     <= dd_desc;
            cur_err <= dd_err;
            m0      <= '0;
            n0      <= '0;
        end
        if (tile_switch) begin
            m0 <= next_m0;
            n0 <= next_n0;
        end
        if (adopt) begin
            cur_addr <= nd_addr;
            cur      <= nd;
            cur_err  <= nd_err;
            m0       <= '0;
            n0       <= '0;
        end

        // looked-ahead descriptor
        if (read_ahead) begin
            nd_addr <= q_addr;
        end
        if (dr_rsp_nd) begin
            nd     <= dd_desc;
            nd_err <= dd_err;
        end

        if (lk_wr) begin
            lk <= lk_n;
        end

        // The flag is the 32-bit word at byte 60 of the descriptor: 1, or the
        // error code with bit 31 set.
        if (retire) begin
            dp_addr  <= (cur_addr + DTCU_ADDR_W'(DTCU_DONE_OFFSET)) & ~DTCU_ADDR_W'(3);
            dp_value <= (cur_err != 0) ? (32'h8000_0000 | 32'(cur_err)) : 32'd1;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Outputs

    assign q_pop = start_pop || read_ahead;

    assign dr_valid = (state == S_DESC_REQ) || (nd_state == N_REQ);
    assign dr_line  = (nd_state == N_REQ) ? nd_addr[DTCU_ADDR_W-1:DTCU_LINE_OFFW]
                                          : cur_addr[DTCU_ADDR_W-1:DTCU_LINE_OFFW];
    assign dd_addr  = (nd_state == N_WAIT) ? nd_addr : cur_addr;

    assign df_valid = dp_valid && dp_armed;
    assign df_addr  = dp_addr;
    assign df_value = dp_value;

    assign ld_valid = lk_valid;
    assign ld_kick  = lk;
    assign ld_gate  = (DONE_LOAD_GATE != 0) && dp_valid;

    // The loader may be kicked for a buffer whose K tile is still leaving the
    // array: its operand writes wait for that K tile's ktile_done.
    assign opw_block = act[ld_buf];

    // C is not written into a half the store still reads.
    assign accw_block = st_rd_lock[ld_half];

    // The first K tile of an output tile overwrites its accumulator half, so
    // it also waits for the store of the tile that used this half before.
    wire k0_ready = in_tile_load && rdy[cb];

    assign arr_start_valid    = (k0_ready && ~st_rd_lock[half]) || (in_compute && more_k && rdy[~cb]);
    assign arr_start_buf      = in_tile_load ? cb : ~cb;
    assign arr_start_half     = half;
    assign arr_start_first_k  = in_tile_load;
    assign arr_start_zero_acc = cur.zero_acc;
    assign arr_start_fmt_s    = TCU_FMT_WIDTH'(TCU_FP16_ID);
    assign arr_start_tile_n   = cur.tile_n;
    assign arr_start_m_valid  = cur_m_valid;
    assign arr_start_n_valid  = cur_n_valid;
    assign arr_start_k_valid  = kwords_in(in_tile_load ? KIDXW'(0) : arr_k_p1, cur.k_last, cur.kw_last);

    // One store at a time. Unless loads are gated instead, no tile is handed
    // to the store while an older descriptor's done flag is pending, so that
    // flag waits for the stores of its own descriptor only.
    assign st_valid = (state == S_TILE_STORE) && ~st_busy && ~((DONE_LOAD_GATE == 0) && dp_valid);

    assign st_kick.half    = half;
    assign st_kick.ptrD    = cur.ptrD;
    assign st_kick.ldmD    = cur.ldmD;
    assign st_kick.m0      = m0;
    assign st_kick.n0      = n0;
    assign st_kick.m_valid = cur_m_valid;
    assign st_kick.n_valid = cur_n_valid;

    assign ctrl_busy = (state != S_IDLE) || q_valid || dp_valid;

    // cycles in which the engine has nothing to do but wait for a descriptor
    assign ev_desc_wait = (state == S_DESC_REQ)
                       || ((state == S_DESC_WAIT) && ~dr_rsp_valid)
                       || final_desc_wait;

    assign ev_k0_lock_wait = k0_ready && st_rd_lock[half];

    ///////////////////////////////////////////////////////////////////////////
    // Invariants

    `RUNTIME_ASSERT (~(| (rdy_set & rdy_clr)), ("%t: operand buffer set ready and cleared in the same cycle", $time))
    `RUNTIME_ASSERT (~(| (act_set & act_clr)), ("%t: operand buffer enters and leaves the array in the same cycle", $time))
    `RUNTIME_ASSERT (~(| (rdy & act)), ("%t: operand buffer both loaded and in the array", $time))
    `RUNTIME_ASSERT (~(arr_fire && (infl == 2'd2)), ("%t: third K tile kicked into the array", $time))
    `RUNTIME_ASSERT (~(in_tile_load && arr_fire && (infl != 0)), ("%t: first K tile kicked while the array still holds a K tile", $time))
    `RUNTIME_ASSERT (~(arr_ktile_done && ~(in_compute && (infl != 0))), ("%t: ktile_done without a K tile in the array", $time))

    `RUNTIME_ASSERT (~(lk_wr && (ld_busy || lk_valid)), ("%t: load kick written while the load channel is in use", $time))
    `RUNTIME_ASSERT (~(lk_wr && rdy[lk_buf]), ("%t: load kick targets a loaded operand buffer", $time))
    `RUNTIME_ASSERT ($onehot0({lkw_desc, lkw_k1, lkw_next, lkw_empty, lkw_ahead, lkw_tile, lkw_adopt}), ("%t: two load kicks in the same cycle", $time))
    `RUNTIME_ASSERT (~(ld_done && ~(ld_busy && ~lk_valid)), ("%t: ld_done without a load in progress", $time))
    `RUNTIME_ASSERT (~(st_done && ~st_busy), ("%t: st_done without a store in progress", $time))

    `RUNTIME_ASSERT (~(((state == S_DESC_REQ) || (state == S_DESC_WAIT)) && ((nd_state == N_REQ) || (nd_state == N_WAIT))),
        ("%t: two descriptor reads at the same time", $time))
    `RUNTIME_ASSERT (~(dr_rsp_valid && ~((state == S_DESC_WAIT) || (nd_state == N_WAIT))), ("%t: descriptor response without a read", $time))

endmodule
