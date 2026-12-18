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

// VX_kmu_bus_arb — merges launch masters onto the device launch stream and fans
// it back out across the hierarchy (device -> clusters -> sockets -> cores).
//
// The unit of arbitration is a MESSAGE, not a beat (see VX_kmu_bus_if). Both
// directions therefore LOCK an input->output pair at the header and hold it to
// `eop`, so a multi-beat fragment launch cannot be interleaved with another
// master's header, nor sprayed across two cores.
//
// The lock keys on `eop`, deliberately NOT on `valid` falling. A stream arbiter's
// usual "sticky until the request drops" rule is wrong on this bus: VX_kmu holds
// `valid` high continuously while it has CTAs left to issue, so a valid-keyed
// lock would never release and would starve every other master forever.
//
// Fan-out picks the output by kind:
//   FRAGMENT — routed by `dest`, this level's digit (dest / DEST_DIV) % NUM_OUTPUTS.
//              Fragment work is bin->core affine; load-balancing it would break
//              same-pixel blend order.
//   COMPUTE  — round-robin over the ready outputs. A `tail` message (one of
//              the grid's last CTAs) binds late: only to an output whose skid is
//              empty and whose consumer's ready, sampled while nothing was
//              presented to it, was high. An idle consumer's ready says whether
//              it would take a new launch, so the last CTAs go to cores with a
//              free slot and none queues behind a busy core while another idles.
//              With nothing presented this router's own ready says the same of
//              its outputs (an idle link reads `tail` set), so the rule holds at
//              every level. The router acts on `tail` as registered a cycle
//              earlier, which keeps its ready a function of its own registers;
//              `tail` only rises within a launch, so the lag moves the boundary
//              by one CTA.

module VX_kmu_bus_arb import VX_gpu_pkg::*; #(
    parameter NUM_INPUTS  = 1,
    parameter NUM_OUTPUTS = 1,
    parameter DEST_DIV    = 1,   // cores below each output: this level's digit of `dest`
    parameter OUT_BUF     = 0,
    parameter `STRING ARBITER = "R"
) (
    input wire              clk,
    input wire              reset,

    // Stateless elastic launch router: pure fan-in/fan-out, no liveness side-channel.
    // A launch beat resident in an output skid is observed by each hierarchy level
    // folding the launch-link `valid` into its own busy (see VX_socket/VX_cluster/
    // Vortex/VX_graphics), so the transport itself carries no busy or occupancy state.
    VX_kmu_bus_if.slave  bus_in_if [NUM_INPUTS],
    VX_kmu_bus_if.master bus_out_if [NUM_OUTPUTS],

    // Enabled cores below each output. Static for a launch: the core mask is
    // written between launches through the KMU's DCRs.
    input wire [NUM_OUTPUTS-1:0][`CLOG2(DEST_DIV+1)-1:0] out_cores,
    input wire mask_active
);
    // Single-stage router only: a merge (N->1) or a distribute (1->M), never a
    // crossbar. A genuine N->M would chain the fan-in arbiter and the fan-out mux
    // with no register between them, so the slave-port `ready` would cross both
    // stages combinationally (violating the "register outgoing interface" rule).
    // Compose two instances for N->M so the boundary between them is a registered,
    // busy-visible launch link (see VX_cluster raster merge/distribute).
    `STATIC_ASSERT((NUM_INPUTS == 1) || (NUM_OUTPUTS == 1),
        ("VX_kmu_bus_arb is single-stage (N->1 or 1->M); compose two for N->M"))

    // packed beat: {kind, eop, tail, dest, data}
    localparam PW    = 1 + 1 + 1 + KMU_DEST_W + KMU_DATAW;
    localparam LOG_I = `CLOG2(NUM_INPUTS);
    localparam LOG_O = `CLOG2(NUM_OUTPUTS);
    localparam SEL_I = `UP(LOG_I);
    localparam SEL_O = `UP(LOG_O);
`ifdef VX_CFG_KMU_CORE_MASK_ENABLE
    localparam CORES_W = `CLOG2(DEST_DIV+1);
`else
    `UNUSED_VAR ({out_cores, mask_active})
`endif

    // field offsets within a packed beat
    localparam PW_DEST = KMU_DATAW;
    localparam PW_TAIL = KMU_DATAW + KMU_DEST_W;
    localparam PW_EOP  = KMU_DATAW + KMU_DEST_W + 1;
    localparam PW_KIND = KMU_DATAW + KMU_DEST_W + 2;

    wire [NUM_INPUTS-1:0]           bus_valid;
    wire [NUM_INPUTS-1:0][PW-1:0]   bus_data;
    wire [NUM_INPUTS-1:0]           bus_ready;

    wire [NUM_INPUTS-1:0]           in_valid;
    wire [NUM_INPUTS-1:0][PW-1:0]   in_data;
    wire [NUM_INPUTS-1:0]           in_ready;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        assign bus_valid[i] = bus_in_if[i].valid;
        assign bus_data[i]  = {bus_in_if[i].kind,
                               bus_in_if[i].eop,
                               bus_in_if[i].tail,
                               bus_in_if[i].dest,
                               bus_in_if[i].data};
        assign bus_in_if[i].ready = bus_ready[i];
    end

    // Stateless input: the fan-in grant is presented straight to each master. The
    // grant terminates at the producer's own registered output, so back-pressure
    // never crosses more than one arb between registers -- the skid belongs to the
    // producing endpoint, not this router (a transport module owns no liveness).
    assign in_valid  = bus_valid;
    assign in_data   = bus_data;
    assign bus_ready = in_ready;

    // ── fan-in: NUM_INPUTS masters -> one merged message stream ────────────
    wire            m_valid;
    wire [PW-1:0]   m_data;
    wire            m_ready;

    if (NUM_INPUTS > 1) begin : g_fanin

        // Message lock: once a header has been granted, only that input may
        // drive the merged stream until its `eop` goes through.
        reg             lock_v;
        reg [SEL_I-1:0] lock_sel;

        wire [NUM_INPUTS-1:0] lock_mask =
            lock_v ? (NUM_INPUTS'(1) << lock_sel) : {NUM_INPUTS{1'b1}};

        wire [NUM_INPUTS-1:0] arb_valid_in = in_valid & lock_mask;
        wire [NUM_INPUTS-1:0] arb_ready_in;
        wire [0:0][SEL_I-1:0] arb_sel_out;

        // Ready must be masked too: an ungranted input whose valid we gated off
        // would otherwise see ready high and believe its beat was taken.
        assign in_ready = arb_ready_in & lock_mask;

        VX_stream_arb #(
            .NUM_INPUTS  (NUM_INPUTS),
            .NUM_OUTPUTS (1),
            .DATAW       (PW),
            .ARBITER     (ARBITER),
            .OUT_BUF     (0)
        ) fanin_arb (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (arb_valid_in),
            .ready_in  (arb_ready_in),
            .data_in   (in_data),
            .data_out  (m_data),
            .sel_out   (arb_sel_out),
            .valid_out (m_valid),
            .ready_out (m_ready)
        );

        wire m_fire = m_valid && m_ready;
        always @(posedge clk) begin
            if (reset) begin
                lock_v   <= 1'b0;
                lock_sel <= '0;
            end else if (m_fire) begin
                lock_v   <= ~m_data[PW_EOP];
                lock_sel <= arb_sel_out[0];
            end
        end

    end else begin : g_fanin_1

        assign m_valid    = in_valid[0];
        assign m_data     = in_data[0];
        assign in_ready[0] = m_ready;

    end

    // ── fan-out: one merged stream -> NUM_OUTPUTS ──────────────────────────
    wire [NUM_OUTPUTS-1:0]         out_valid;
    wire [NUM_OUTPUTS-1:0][PW-1:0] out_data;
    wire [NUM_OUTPUTS-1:0]         out_ready;

    if (NUM_OUTPUTS > 1) begin : g_fanout

        // The bind test reads each output's skid valid: a registered skid
        // (valid_out a cycle after the push) keeps it off the select path and
        // shows a pushed CTA before the consumer's next idle sample.
        `STATIC_ASSERT((`TO_OUT_BUF_SIZE(OUT_BUF) != 0) && (`TO_OUT_BUF_REG(OUT_BUF) <= 1),
            ("invalid parameter: a fan-out needs a registered output skid, OUT_BUF=%0d", OUT_BUF))

        reg             lock_v;
        reg [SEL_O-1:0] lock_sel;
        reg [SEL_O-1:0] rr_ptr;

        // A new COMPUTE message binds to any ready output; in the tail (late
        // binding) only to one whose skid is empty and whose consumer's ready
        // was high while its output was idle. The kind is decoded without
        // `valid`, which keeps the master's valid off this ready, and `tail` is
        // the registered copy. With nothing presented, ready then reports
        // whether a tail CTA could bind, unless the idle data reads as a
        // FRAGMENT: only a raster build's launch data can, and a router above
        // that samples it then binds one CTA early, which waits.
        wire is_frag = (m_data[PW_KIND] == KMU_KIND_FRAGMENT);
        reg  tail_r;
        reg [NUM_OUTPUTS-1:0] idle_ready_r;
        wire [NUM_OUTPUTS-1:0] bind_ok;
        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_bind_ok
            assign bind_ok[o] = ~tail_r || (idle_ready_r[o] && ~bus_out_if[o].valid);
        end
        wire do_bind = ~lock_v && ~is_frag;
    `ifdef VX_CFG_KMU_CORE_MASK_ENABLE
        reg [NUM_OUTPUTS-1:0][CORES_W-1:0] credit;
        reg weighted;
        always @(*) begin
            weighted = 1'b0;
            for (integer i = 0; i < NUM_OUTPUTS; ++i) begin
                for (integer j = i + 1; j < NUM_OUTPUTS; ++j) begin
                    if ((out_cores[i] != '0) && (out_cores[j] != '0) && (out_cores[i] != out_cores[j])) begin
                        weighted = 1'b1;
                    end
                end
            end
        end

        // The counts and the weighted select are registered to keep the
        // popcounts and comparisons out of the ready path. They change only on
        // a mask DCR write, which precedes the launch it applies to by many
        // cycles, so no CTA sees the cycle of lag.
        reg [NUM_OUTPUTS-1:0][CORES_W-1:0] cores_r;
        reg weighted_r;
        reg mask_active_r;
        always @(posedge clk) begin
            if (reset) begin
                cores_r       <= {NUM_OUTPUTS{CORES_W'(DEST_DIV)}};
                weighted_r    <= 1'b0;
                mask_active_r <= 1'b0;
            end else begin
                cores_r       <= out_cores;
                weighted_r    <= weighted;
                mask_active_r <= mask_active;
            end
        end
        wire cores_changed = (out_cores != cores_r);
        wire mask_activated = mask_active && !mask_active_r;

        wire [NUM_OUTPUTS-1:0] out_enabled;
        wire [NUM_OUTPUTS-1:0] has_credit;
        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_enabled
            assign out_enabled[o] = (cores_r[o] != '0);
            assign has_credit[o]  = (credit[o] != '0);
        end

        wire [NUM_OUTPUTS-1:0] elig        = out_ready & out_enabled & bind_ok;
        wire [NUM_OUTPUTS-1:0] elig_credit = elig & has_credit;
        wire use_credit = (DEST_DIV > 1) && weighted_r && (elig_credit != '0);

        wire [NUM_OUTPUTS-1:0] rr_open = use_credit ? elig_credit : elig;
    `else
        wire [NUM_OUTPUTS-1:0] rr_open = out_ready & bind_ok;
    `endif

        wire [SEL_O-1:0] dest_sel = SEL_O'((32'(m_data[PW_DEST +: KMU_DEST_W]) / DEST_DIV) % NUM_OUTPUTS);

        // Round-robin over the ready outputs: the first ready output at or after
        // rr_ptr (cyclically), else rr_ptr. One masked and one plain LSB priority
        // encoder (the ready outputs at or after rr_ptr first, then any): linear
        // in NUM_OUTPUTS, where a scan of the N rotations is quadratic.
        wire [SEL_O-1:0] rr_base = (32'(rr_ptr) >= NUM_OUTPUTS) ? SEL_O'(32'(rr_ptr) - NUM_OUTPUTS) : rr_ptr;
        wire [NUM_OUTPUTS-1:0] rr_upper;
        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_rr_upper
            if (o == (1 << SEL_O) - 1) begin : g_last  // at or after any rr_base
                assign rr_upper[o] = rr_open[o];
            end else begin : g_cmp
                assign rr_upper[o] = rr_open[o] && (rr_base <= SEL_O'(o));
            end
        end
        wire [SEL_O-1:0] rr_upper_idx, rr_any_idx;
        wire rr_upper_valid, rr_any_valid;

        VX_priority_encoder #(
            .N (NUM_OUTPUTS)
        ) rr_upper_pe (
            .data_in    (rr_upper),
            `UNUSED_PIN (onehot_out),
            .index_out  (rr_upper_idx),
            .valid_out  (rr_upper_valid)
        );

        VX_priority_encoder #(
            .N (NUM_OUTPUTS)
        ) rr_any_pe (
            .data_in    (rr_open),
            `UNUSED_PIN (onehot_out),
            .index_out  (rr_any_idx),
            .valid_out  (rr_any_valid)
        );

        wire [SEL_O-1:0] rr_sel = rr_upper_valid ? rr_upper_idx
                                : (rr_any_valid ? rr_any_idx : rr_ptr);

        wire [SEL_O-1:0] sel_new = is_frag ? dest_sel : rr_sel;
        wire [SEL_O-1:0] sel = lock_v ? lock_sel : sel_new;

        // A binding header enters only a skid that can bind it: with no output
        // open, sel falls back to rr_ptr and nothing moves.
        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_sel
        `ifdef VX_CFG_KMU_CORE_MASK_ENABLE
            assign out_valid[o] = m_valid && (sel == SEL_O'(o)) && (~do_bind || (bind_ok[o] && out_enabled[o]));
        `else
            assign out_valid[o] = m_valid && (sel == SEL_O'(o)) && (~do_bind || bind_ok[o]);
        `endif
            assign out_data[o]  = m_data;
            `RUNTIME_ASSERT(~(out_valid[o] && out_ready[o]) || m_ready,
                ("%t: launch beat pushed to output %0d without leaving the input", $time, o))
        end
        assign m_ready = do_bind ? rr_open[sel] : out_ready[sel];

        wire m_fire = m_valid && m_ready;
    `ifdef VX_CFG_KMU_CORE_MASK_ENABLE
        // Encode the successor directly from the accepted output so a mask
        // change need not share a path with a variable-width increment.
        reg [SEL_O-1:0] rr_next;
        always @(*) begin
            rr_next = '0;
            for (integer o = 0; o < NUM_OUTPUTS - 1; ++o) begin
                if (out_valid[o] && out_ready[o]) begin
                    rr_next |= SEL_O'(o + 1);
                end
            end
        end

    `else
        wire [SEL_O-1:0] rr_next = (sel == SEL_O'(NUM_OUTPUTS - 1)) ? '0 : (sel + SEL_O'(1));
    `endif
    `ifdef VX_CFG_KMU_CORE_MASK_ENABLE
        // A message takes one credit at its header; the granted output is
        // enabled, so a reload leaves it at least one to take.
        wire credit_fire = (DEST_DIV > 1) && m_fire && ~lock_v && ~is_frag && weighted_r;

        always @(posedge clk) begin
            if (reset) begin
                lock_v   <= 1'b0;
                lock_sel <= '0;
                rr_ptr   <= '0;
                credit   <= '0;
            end else begin
                if (m_fire) begin
                    lock_v   <= ~m_data[PW_EOP];
                    lock_sel <= sel;
                    if (m_data[PW_EOP]) begin
                        rr_ptr <= rr_next;
                    end
                    if (credit_fire) begin
                        for (integer o = 0; o < NUM_OUTPUTS; ++o) begin
                            credit[o] <= (use_credit ? credit[o] : cores_r[o])
                                       - CORES_W'(sel == SEL_O'(o));
                        end
                    end
                end
                if (mask_activated) begin
                    rr_ptr <= '0;
                end
                if (mask_activated || cores_changed) begin
                    credit <= '0;
                end
            end
        end
    `else
        always @(posedge clk) begin
            if (reset) begin
                lock_v   <= 1'b0;
                lock_sel <= '0;
                rr_ptr   <= '0;
            end else if (m_fire) begin
                lock_v   <= ~m_data[PW_EOP];
                lock_sel <= sel;
                if (m_data[PW_EOP]) begin
                    rr_ptr <= rr_next;
                end
            end
        end
    `endif

        always @(posedge clk) begin
            if (reset) begin
                tail_r <= 1'b1;
            end else begin
                tail_r <= m_data[PW_TAIL];
            end
        end

        // Sampled only while the output presents nothing: a presented launch's
        // ready is its own admission, and the cycle after one is taken the
        // sample shows the consumer busy with it.
        for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_idle_ready
            always @(posedge clk) begin
                if (reset) begin
                    idle_ready_r[o] <= 1'b0;
                end else begin
                    idle_ready_r[o] <= ~bus_out_if[o].valid && bus_out_if[o].ready;
                end
            end
        end

    end else begin : g_fanout_1

    `ifdef VX_CFG_KMU_CORE_MASK_ENABLE
        `UNUSED_VAR(mask_active)
        // Registered as at a wider level. The mask is static for a launch, so
        // gating each compute beat gates whole messages.
        reg enabled_r;
        always @(posedge clk) begin
            if (reset) begin
                enabled_r <= 1'b1;
            end else begin
                enabled_r <= (out_cores[0] != '0);
            end
        end
        wire sel_ok = (m_data[PW_KIND] == KMU_KIND_FRAGMENT) || enabled_r;
        assign out_valid[0] = m_valid && sel_ok;
        assign out_data[0]  = m_data;
        assign m_ready      = out_ready[0] && sel_ok;
    `else
        assign out_valid[0] = m_valid;
        assign out_data[0]  = m_data;
        assign m_ready      = out_ready[0];
    `endif

    end

    // ── output buffering ───────────────────────────────────────────────────
    // A per-output elastic buffer is FIFO, so it preserves the beat order of a
    // locked message.
    for (genvar o = 0; o < NUM_OUTPUTS; ++o) begin : g_out
        wire [PW-1:0] buf_data;

        VX_elastic_buffer #(
            .DATAW   (PW),
            .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
            .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
            .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
        ) out_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (out_valid[o]),
            .ready_in  (out_ready[o]),
            .data_in   (out_data[o]),
            .data_out  (buf_data),
            .valid_out (bus_out_if[o].valid),
            .ready_out (bus_out_if[o].ready)
        );

        assign bus_out_if[o].kind = buf_data[PW_KIND];
        assign bus_out_if[o].eop  = buf_data[PW_EOP];
        // An empty buffer reads `tail` set (see VX_kmu_bus_if). Its valid is a
        // register; a pass-through output forwards its master's idle `tail`.
        if (`TO_OUT_BUF_SIZE(OUT_BUF) != 0) begin : g_tail_idle
            assign bus_out_if[o].tail = buf_data[PW_TAIL] || ~bus_out_if[o].valid;
        end else begin : g_tail
            assign bus_out_if[o].tail = buf_data[PW_TAIL];
        end
        assign bus_out_if[o].dest = buf_data[PW_DEST +: KMU_DEST_W];
        assign bus_out_if[o].data = buf_data[KMU_DATAW-1:0];
    end

endmodule
