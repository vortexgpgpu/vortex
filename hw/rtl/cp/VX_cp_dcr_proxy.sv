// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_define.vh"

// ============================================================================
// VX_cp_dcr_proxy — DCR request/response gateway between the CP and Vortex.
// Owned by the DCR resource arbiter.
//
// For CMD_DCR_WRITE (cmd.arg0 = dcr_addr, cmd.arg1 = dcr_value):
//   IDLE → REQ (drive dcr_req with rw=1) → DONE → IDLE.
//
// For CMD_DCR_READ (cmd.arg0 = dcr_addr):
//   IDLE → REQ (drive dcr_req with rw=0) → WAIT_RSP (latch dcr_rsp_data
//        when valid) → DONE → IDLE.
//
// For CMD_CACHE_FLUSH (cmd.arg0 = number of cores):
//   IDLE → START (DCR write to VX_DCR_BASE_CACHE_FLUSH, which every core
//   receives and starts flushing on; its value is the acquire-release fence
//   operation, system-scope when the command's is) → then REQ/WAIT_RSP once
//   per core: a DCR read of VX_DCR_BASE_CACHE_FLUSH answered when that core's
//   flush has completed (see VX_dcr_data). The cores flush concurrently, so
//   their dcache flushes reach the shared caches together and share one walk;
//   the reads are serial because the DCR response bus cannot carry two at
//   once. The command retires once the last core reports and, for a
//   system-scope flush, once Vortex busy drops: busy covers every write until memory acknowledges it,
//   so a DMA after the flush cannot overtake the write-backs. This is the ACQUIRE_MEM
//   model: a single command in the ring, executed by the CP across all cores,
//   that the host posts after CMD_LAUNCH so it sees coherent results. The
//   host fills cmd.arg0 from VX_CAPS_NUM_CORES.
//
// The most-recent read response is published on `last_rsp_data` and is
// also exposed on the AXI-Lite regfile so the host can poll it after
// observing the seqnum advance.
// ============================================================================

module VX_cp_dcr_proxy
  import VX_cp_pkg::*;
(
  input  wire clk,
  input  wire reset,

  input  wire  grant,
  // verilator lint_off UNUSED
  // Only cmd.hdr.opcode/flags, cmd.arg0, and cmd.arg1 are read here. arg2 and
  // profile_slot pass through untouched on the way to the engine; the
  // top-level instantiation hands us the full struct.
  input  cmd_t cmd,
  // verilator lint_on UNUSED
  output logic done,
  output logic idle,

  // Most recent CMD_DCR_READ response value (valid while `done` is high
  // after a read; tied to 0 after writes). Engine snapshots this when it
  // observes done for a read command.
  output logic [`VX_DCR_DATA_BITS-1:0] last_rsp_data,

  // Vortex DCR port (driven through VX_cp_gpu_if by VX_cp_core).
  output logic                         dcr_req_valid,
  output logic                         dcr_req_rw,
  output logic [`VX_DCR_ADDR_BITS-1:0] dcr_req_addr,
  output logic [`VX_DCR_DATA_BITS-1:0] dcr_req_data,
  input  wire                          dcr_rsp_valid,
  input  wire  [`VX_DCR_DATA_BITS-1:0] dcr_rsp_data,

  input  wire                          gpu_busy
);

  typedef enum logic [2:0] {
    S_IDLE,
    S_START,         // CMD_CACHE_FLUSH: broadcast write starting every core
    S_REQ,           // hold dcr_req_valid until consumed (single cycle here)
    S_WAIT_RSP,      // read commands only
    S_DONE
  } state_e;

  // Width of the per-core sweep counter for CMD_CACHE_FLUSH. The flush
  // targets `mpm_target_cid` in dcr_req_data[15:0] (see VX_dcr_data).
  localparam int CIDW = 16;

  state_e state;
  logic   pending_is_read;
  logic   pending_is_flush;
  logic   pending_sys;
  // cmd fields are only valid for one cycle (grant pulse); capture on IDLE → REQ.
  logic [`VX_DCR_ADDR_BITS-1:0]  pending_addr;
  logic [`VX_DCR_DATA_BITS-1:0]  pending_data;
  logic [`VX_DCR_DATA_BITS-1:0]  rsp_data_r;
  logic [CIDW-1:0]               flush_total;  // cores remaining + done
  logic [CIDW-1:0]               flush_cid;    // core currently flushing

  wire                          is_read    = (cmd.hdr.opcode == 8'(CMD_DCR_READ));
  wire                          is_flush   = (cmd.hdr.opcode == 8'(CMD_CACHE_FLUSH));
  wire [`VX_DCR_ADDR_BITS-1:0]  cmd_addr   = cmd.arg0[`VX_DCR_ADDR_BITS-1:0];
  wire [`VX_DCR_DATA_BITS-1:0]  cmd_data   = cmd.arg1[`VX_DCR_DATA_BITS-1:0];
  wire [CIDW-1:0]               cmd_ncores = cmd.arg0[CIDW-1:0];

  wire                          cmd_flush_sys = cmd.hdr.flags[`VX_CP_FLUSH_OP_SHIFT + $clog2(`VX_FENCE_SYS)];

  // The last-level cache forwards a system-scope token behind its write-backs,
  // so they are already counted in busy when the last core reports. A
  // device-scope flush writes nothing back past the last-level cache.
  wire flush_drain = pending_is_flush && pending_sys && gpu_busy;

  // A cache flush always writes back and invalidates; the command sets its scope.
  wire [`VX_FENCE_OP_BITS-1:0] flush_dcr_op = `VX_FENCE_ACQ | `VX_FENCE_REL | (pending_sys ? `VX_FENCE_SYS : '0);

  wire [`VX_FENCE_OP_BITS-1:0] cmd_flush_op = cmd.hdr.flags[`VX_CP_FLUSH_OP_SHIFT +: `VX_FENCE_OP_BITS];
  // a flush over no core issues no write, so only a real one is checked
  `RUNTIME_ASSERT (~(grant && is_flush && (cmd_ncores != 0))
                   || ((cmd_flush_op | `VX_FENCE_SYS) == (`VX_FENCE_ACQ | `VX_FENCE_REL | `VX_FENCE_SYS)),
                   ("%t: CMD_CACHE_FLUSH fence operation 0x%0h is not ACQ|REL[|SYS]", $time, cmd_flush_op))
  `UNUSED_VAR (cmd_flush_op)

  // The command may leave the instruction caches valid (ICACHE_LAUNCH_KEEP):
  // the bit above the fence operation in the start write.
  logic pending_keep;
  if (`VX_CFG_ICACHE_LAUNCH_KEEP != 0) begin : g_keep
    always_ff @(posedge clk) begin
      if (reset) begin
        pending_keep <= 1'b0;
      end else if ((state == S_IDLE) && grant) begin
        pending_keep <= cmd.hdr.flags[`VX_CP_FLUSH_KEEP_ICACHE_BIT];
      end
    end
  end else begin : g_no_keep
    assign pending_keep = 1'b0;
  end

  always_ff @(posedge clk) begin
    if (reset) begin
      state            <= S_IDLE;
      pending_is_read  <= 1'b0;
      pending_is_flush <= 1'b0;
      pending_sys      <= 1'b0;
      pending_addr     <= '0;
      pending_data     <= '0;
      rsp_data_r       <= '0;
      flush_total      <= '0;
      flush_cid        <= '0;
    end else begin
      case (state)
        S_IDLE: begin
          if (grant) begin
            pending_is_read  <= is_read;
            pending_is_flush <= is_flush;
            pending_sys      <= cmd_flush_sys;
            pending_addr     <= cmd_addr;
            pending_data     <= cmd_data;
            if (is_flush) begin
              flush_total <= cmd_ncores;
              flush_cid   <= '0;
              // a 0-core flush (degenerate) retires immediately
              state       <= (cmd_ncores == '0) ? S_DONE : S_START;
            end else begin
              state <= S_REQ;
            end
          end
        end
        S_START: begin
          state <= S_REQ;
        end
        S_REQ: begin
          // The Vortex DCR bus consumes the request in a single cycle
          // (req_valid handshakes combinationally; no req_ready backpressure).
          if (pending_is_read || pending_is_flush)
            state <= S_WAIT_RSP;
          else
            state <= S_DONE;
        end
        S_WAIT_RSP: begin
          if (dcr_rsp_valid) begin
            rsp_data_r <= dcr_rsp_data;
            if (pending_is_flush && ((flush_cid + CIDW'(1)) < flush_total)) begin
              // this core flushed; advance the sweep to the next core
              flush_cid <= flush_cid + CIDW'(1);
              state     <= S_REQ;
            end else begin
              state <= S_DONE;
            end
          end
        end
        S_DONE: begin
          if (!flush_drain) begin
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  always_comb begin
    dcr_req_valid = (state == S_START) || (state == S_REQ);
    if (pending_is_flush) begin
      // the START write reaches every core; each per-core read carries the
      // target core index in the low 16 bits of dcr_req_data.
      dcr_req_rw   = (state == S_START);
      dcr_req_addr = `VX_DCR_ADDR_BITS'(`VX_DCR_BASE_CACHE_FLUSH);
      dcr_req_data = (state == S_START) ? ((`VX_DCR_DATA_BITS'(pending_keep) << `VX_DCR_FLUSH_KEEP_ICACHE_BIT)
                                           | `VX_DCR_DATA_BITS'(flush_dcr_op))
                                        : `VX_DCR_DATA_BITS'(flush_cid);
    end else begin
      dcr_req_rw   = !pending_is_read;
      dcr_req_addr = pending_addr;
      dcr_req_data = pending_data;
    end
    done          = (state == S_DONE) && !flush_drain;
    idle          = (state == S_IDLE);
    last_rsp_data = rsp_data_r;
  end

endmodule : VX_cp_dcr_proxy
