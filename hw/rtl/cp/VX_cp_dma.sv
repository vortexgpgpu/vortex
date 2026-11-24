// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_define.vh"

// ============================================================================
// VX_cp_dma — dual-port burst DMA engine for CMD_MEM_WRITE / CMD_MEM_READ /
// CMD_MEM_COPY. Owned by the DMA resource arbiter.
//
// Command encoding:
//   arg0 = dst address
//   arg1 = src address
//   arg2 = transfer size in bytes (any size, any alignment)
//
// Dual port: XRT pins each kernel AXI master to exactly one memory resource
// (an HBM/DDR bank or HOST[0]), so the CP carries two masters — axi_host for
// host memory (the command ring lives there and it is one end of every
// upload/download) and axi_dev for device memory. The opcode selects the
// read-source and write-destination port:
//   CMD_MEM_WRITE : src = host,   dst = device   (upload)
//   CMD_MEM_READ  : src = device, dst = host     (download)
//   CMD_MEM_COPY  : src = device, dst = device   (device-local copy)
//
// Transfers are streamed in <=4 KB chunks; each chunk is one AXI INCR burst
// (up to MAX_BURST 512-bit beats) so no burst crosses a 4 KB address
// boundary. A chunk is read fully into chunk_buf, then written out — sequential,
// not pipelined.
//
// Byte granular, as a CUDA/Vulkan copy engine: a chunk is the bytes up to
// the nearer 4 KB boundary of src and dst. It reads the source lines those
// bytes touch, each beat funnel-shifted with the previous one by the
// operands' offset difference into chunk_buf at its destination line, and
// writes the destination lines they touch, with the first and last beats'
// strobes limited to the copied bytes. A line-granular copy moved whole lines from the aligned addresses:
// an unaligned source (a texture row at base + pitch) read the wrong bytes,
// and the bytes around an unaligned destination were overwritten.
//
// FSM:
//   S_IDLE   : grant -> latch op/dst/src/size                 -> S_XLATE_AR
//              (no device operand to translate)               -> S_SETUP
//   S_XLATE_AR/S_XLATE_R : page-table walk of each device operand, one PTE
//              read per level on the device port; the leaf rewrites the
//              operand with its physical address              -> S_SETUP
//   S_SETUP  : size 0 -> S_DONE; else size the chunk in bytes -> S_SIZE
//   S_SIZE   : the chunk's read and write beat counts         -> S_REQ_AR
//   S_REQ_AR : drive AR on the read port; arready             -> S_READ
//   S_READ   : capture rdata beats, each realigned into chunk_buf
//              the next cycle; last beat                      -> S_TAIL
//   S_TAIL/S_DRAIN : the last beat's line, then the line after
//              it (its lower bytes from the last beat)        -> S_REQ_AW
//   S_REQ_AW : drive AW on the write port; awready            -> S_WRITE
//   S_WRITE  : drive W beats from chunk_buf; last beat        -> S_WAIT_B
//   S_WAIT_B : bvalid -> host-direction: validate the chunk   -> S_FLUSH_AR
//              device-direction: advance chunk                -> S_SETUP
//   S_FLUSH_AR/S_FLUSH_R : host-direction only -- read back the last line of
//              the chunk just written and COMPARE it against the copy still
//              held in chunk_buf; mismatch re-issues the read -> S_SETUP
//   S_DONE   : pulse `done` for one cycle                     -> S_IDLE
//
// WHY THE VALIDATING FLUSH EXISTS. On the V80's HBM host path, a write's
// BRESP does not mean the data is visible to another master: the response
// can be issued upstream of the memory controller while the beats are still
// in flight, and the host's QDMA reads (a different master, and the CP's
// completion writer a different AXI ID) have no ordering against them. The
// only proof of commitment is a read of the written address RETURNING THE
// WRITTEN DATA: HBM serializes per address, so a matching read-back means
// the write reached the controller, and every earlier write on this ID to
// the same destination is ordered before it. Each chunk lives inside one
// 4 KB page (see beats_to_4k), so its beats share one destination and the
// chunk's last line vouches for the whole chunk. A stale read-back simply
// retries -- the write is in flight and lands within microseconds. Only
// after every chunk has validated does `done` (and therefore the retire the
// host polls, and the completion line that follows it) fire.
// Device-direction writes don't need this: nothing reads them through a
// foreign port on the strength of Q_SEQNUM alone.
//
// VIRTUAL MEMORY. With a page-table root in CP_SATP, a device operand is a
// virtual address, as on a GPU copy engine. Every allocation maps to one
// contiguous physical range, so translating the operand's base covers the
// whole transfer. Commands flagged F_MEM_PHYSICAL (the page tables
// themselves) skip the walk.
// ============================================================================

module VX_cp_dma
  import VX_cp_pkg::*;
#(
  parameter int ID_W = VX_CP_AXI_TID_WIDTH_C,
  parameter logic [ID_W-1:0] TID_PREFIX = '0
)(
  input  wire                       clk,
  input  wire                       reset,

  input  wire                       grant,
  input  cmd_t                      cmd,
  output logic                      done,

  // CP_SATP: page-table root for the device operands (0 or bare: physical).
  input  wire [63:0]                satp,

  // Host-memory AXI master (command-ring side / upload source / download dst).
  VX_mem_axi_if.master             axi_host,
  // Device-memory AXI master.
  VX_mem_axi_if.master             axi_dev
);

  localparam int MAX_BURST = 64;          // 64 x 64 B = 4 KB max per burst
  localparam int BIDX_W    = 6;           // beat index 0..63
  localparam int BCNT_W    = 7;           // chunk length 1..64

  typedef enum logic [3:0] {
    S_IDLE, S_XLATE_AR, S_XLATE_R, S_SETUP, S_SIZE, S_REQ_AR, S_READ, S_TAIL, S_DRAIN, S_REQ_AW,
    S_WRITE, S_WAIT_B, S_FLUSH_AR, S_FLUSH_R, S_DONE
  } state_e;

  // Page-table geometry: Sv32 at XLEN=32, Sv39 at XLEN=64.
  localparam int PAGE_LOG2  = `VX_VM_PAGE_LOG2_SIZE;
  localparam int PT_LEVELS  = `VX_VM_PT_LEVEL;
  localparam int LEVEL_BITS = `CLOG2(`VX_VM_PT_SIZE / `VX_VM_PTE_SIZE);
  localparam int PTE_BITS   = `VX_VM_PTE_SIZE * 8;
  localparam int PTE_SHIFT  = `CLOG2(`VX_VM_PTE_SIZE);
  localparam int PTE_SEL_W  = 6 - PTE_SHIFT;
  localparam int PPN_W      = (PTE_BITS == 32) ? 22 : 44;
  localparam int LVL_W      = `UP(`CLOG2(PT_LEVELS));

  state_e               state;
  logic [7:0]           op_r;             // latched opcode (host/dev routing)
  logic [63:0]          dst_r, src_r;
  localparam int CLEN_W    = 13;          // chunk length 1..4096 bytes

  logic [63:0]          rem_bytes;        // bytes still to move
  logic [CLEN_W-1:0]    chunk_len;        // bytes in the current chunk
  logic [BCNT_W-1:0]    rd_beats;         // source lines the chunk touches
  logic [BCNT_W-1:0]    wr_beats;         // destination lines it touches
  logic [5:0]           shift_r;          // (src - dst) mod 64, in bytes
  logic [5:0]           wr_first_r;       // first copied byte of the first write beat
  logic [5:0]           wr_last_r;        // last copied byte of the last write beat
  logic [BIDX_W-1:0]    beat_idx;         // read beat
  logic [BIDX_W-1:0]    wbeat_idx;        // write beat: chunk_buf's read address stays off the R channel
  logic [BCNT_W-1:0]    widx_r;           // destination line the next read beat completes ('1: none)
  logic [CL_BITS-1:0]   cur_r, prev_r;    // the last two read beats
  logic                 cur_new;          // cur_r was captured last cycle: realign it

  // Next chunk length = min(rem_bytes, src 4K span, dst 4K span), and
  // min(4K - s, 4K - d) == 4K - max(s, d): one 12-bit compare and a subtract.
  logic [CLEN_W-1:0] next_chunk;
  always_comb begin
    logic [11:0]       pg_max;
    logic [CLEN_W-1:0] lim;
    pg_max = (src_r[11:0] > dst_r[11:0]) ? src_r[11:0] : dst_r[11:0];
    lim    = CLEN_W'(4096) - CLEN_W'(pg_max);
    if (rem_bytes < 64'(lim))
      next_chunk = CLEN_W'(rem_bytes);
    else
      next_chunk = lim;
  end

  // Lines a chunk touches from a byte offset in its first line: at most 64,
  // since it stays inside one 4 KB page.
  function automatic logic [BCNT_W-1:0] lines_of(input logic [5:0] off, input logic [CLEN_W-1:0] len);
    logic [CLEN_W:0] end_b;
    end_b = (CLEN_W+1)'(off) + (CLEN_W+1)'(len) + (CLEN_W+1)'(63);
    return BCNT_W'(end_b >> 6);
  endfunction

  // Read-source / write-destination port selection from the latched opcode.
  wire rd_from_host = (cp_opcode_e'(op_r) == CMD_MEM_WRITE);  // upload: read host
  wire wr_to_host   = (cp_opcode_e'(op_r) == CMD_MEM_READ);   // download: write host

  // ---- Page-table walk of the device operands ----
`ifdef VX_VM_ADDR_MODE_SV32
  wire             satp_on  = satp[31];
  wire [PPN_W-1:0] satp_ppn = satp[PPN_W-1:0];
  `UNUSED_VAR (satp[63:32])
  `UNUSED_VAR (satp[30:PPN_W])
`else
  wire             satp_on  = (satp[63:60] != '0);
  wire [PPN_W-1:0] satp_ppn = satp[PPN_W-1:0];
  `UNUSED_VAR (satp[59:PPN_W])
`endif

  wire cmd_is_mem   = (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_WRITE)
                   || (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_READ)
                   || (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_COPY);
  wire cmd_xlate    = (`VX_CFG_VM_ENABLED != 0) && satp_on && cmd_is_mem
                   && ~cmd.hdr.flags[F_MEM_PHYSICAL];
  wire cmd_xl_dst   = cmd_xlate && (cp_opcode_e'(cmd.hdr.opcode) != CMD_MEM_READ);
  wire cmd_xl_src   = cmd_xlate && (cp_opcode_e'(cmd.hdr.opcode) != CMD_MEM_WRITE);

  logic             xl_dst_r, xl_src_r;   // operands still to translate (dst first)
  logic [LVL_W-1:0] xl_level_r;
  logic [PPN_W-1:0] xl_ppn_r;             // table base at the current level

  wire [63:0]           xl_va     = xl_dst_r ? dst_r : src_r;
  wire [LEVEL_BITS-1:0] xl_vpn    = xl_va[PAGE_LOG2 + xl_level_r * LEVEL_BITS +: LEVEL_BITS];
  wire [63:0]           pte_addr  = (64'(xl_ppn_r) << PAGE_LOG2) | (64'(xl_vpn) << PTE_SHIFT);
  wire [PTE_SEL_W-1:0]  pte_sel   = pte_addr[5:PTE_SHIFT];
  wire [PTE_BITS-1:0]   pte       = axi_dev.rdata[pte_sel * PTE_BITS +: PTE_BITS];
  wire [PPN_W-1:0]      pte_ppn   = pte[10 +: PPN_W];
  wire                  pte_v     = pte[0];
  wire                  pte_leaf  = pte[1] | pte[2] | pte[3];   // R | W | X
  // A leaf above level 0 is a superpage: the VA supplies its low bits.
  wire [63:0]           off_mask  = (64'(1) << (PAGE_LOG2 + xl_level_r * LEVEL_BITS)) - 64'(1);
  wire [63:0]           leaf_pa   = ((64'(pte_ppn) << PAGE_LOG2) & ~off_mask) | (xl_va & off_mask);
  // An unmapped or leafless walk leaves the address as it is, as the
  // functional model does.
  wire                  xl_last   = ~pte_v || pte_leaf || (xl_level_r == '0);
  wire [63:0]           xl_result = (pte_v && pte_leaf) ? leaf_pa : xl_va;
  if (PTE_BITS > 10 + PPN_W) begin : g_pte_unused
    `UNUSED_VAR (pte[PTE_BITS-1:10+PPN_W])
  end
  `UNUSED_VAR (pte[9:4])

  // Last beat of the current chunk's read and write bursts.
  wire last_rbeat = (BCNT_W'({1'b0, beat_idx}) == (rd_beats - BCNT_W'(1)));
  wire last_wbeat = (BCNT_W'({1'b0, wbeat_idx}) == (wr_beats - BCNT_W'(1)));


  // ---- Logical read channel ----
  wire               rd_arvalid = (state == S_REQ_AR);
  wire               rd_rready  = (state == S_READ);
  wire               rd_arready = rd_from_host ? axi_host.arready : axi_dev.arready;
  wire               rd_rvalid  = rd_from_host ? axi_host.rvalid  : axi_dev.rvalid;
  wire [CL_BITS-1:0] rd_rdata   = rd_from_host ? axi_host.rdata   : axi_dev.rdata;

  // ---- Logical write channel ----
  wire               wr_awvalid = (state == S_REQ_AW);
  wire               wr_wvalid  = (state == S_WRITE);
  wire               wr_bready  = (state == S_WAIT_B);
  wire               wr_awready = wr_to_host ? axi_host.awready : axi_dev.awready;
  wire               wr_wready  = wr_to_host ? axi_host.wready  : axi_dev.wready;
  wire               wr_bvalid  = wr_to_host ? axi_host.bvalid  : axi_dev.bvalid;

  // Destination line k holds source bytes [64 k + shift, 64 k + shift + 64)
  // counted from line -1 when the source offset is below the destination's,
  // else from line 0: the upper bytes of one read beat and the lower bytes of
  // the next. Read beat r completes line r - 1, or line r from line -1, the
  // cycle after it is captured (the realignment stays off the read channel),
  // and S_TAIL the line after the last beat. Bytes outside the copy come from
  // beats the chunk did not read, and their strobes are off.
  wire                 rd_fire = (state == S_READ) && rd_rvalid && rd_rready;
  wire [2*CL_BITS-1:0] rd_pair = {cur_r, prev_r};
  wire                 buf_we  = cur_new && (widx_r < wr_beats);
`ifdef VX_DBG_CP_DMA_LINE
  // Known-bad control: whole lines from the aligned source, all strobes on.
  wire [CL_BITS-1:0]   buf_wdata = cur_r;
  wire [CL_BYTES-1:0]  wr_strb = {CL_BYTES{1'b1}};
  `UNUSED_VAR ({wr_first_r, wr_last_r, shift_r, rd_pair})
`else
  wire [CL_BITS-1:0]   buf_wdata = CL_BITS'(rd_pair >> {shift_r, 3'b000});
  wire [CL_BYTES-1:0]  wr_strb_lo = (wbeat_idx == '0) ? ({CL_BYTES{1'b1}} << wr_first_r) : {CL_BYTES{1'b1}};
  wire [CL_BYTES-1:0]  wr_strb_hi = last_wbeat ? ({CL_BYTES{1'b1}} >> (6'd63 - wr_last_r)) : {CL_BYTES{1'b1}};
  wire [CL_BYTES-1:0]  wr_strb    = wr_strb_lo & wr_strb_hi;
`endif

  wire [CL_BITS-1:0]   wr_data;
  // The chunk buffer holds the realigned destination lines; it is read at the
  // write beat (and, in S_FLUSH_R, at the last one).
  VX_dp_ram #(
    .DATAW (CL_BITS),
    .SIZE  (MAX_BURST)
  ) chunk_buf (
    .clk   (clk),
    .reset (reset),
    .read  (1'b1),
    .write (~reset && buf_we),
    .wren  (1'b1),
    .waddr (BIDX_W'(widx_r)),
    .wdata (buf_wdata),
    .raddr (wbeat_idx),
    .rdata (wr_data)
  );

  // The flush read-back against the bytes the chunk's last beat wrote
  // (wbeat_idx stays on the last beat).
  wire [CL_BYTES-1:0] flush_diff;
  for (genvar i = 0; i < CL_BYTES; ++i) begin : g_flush_diff
    assign flush_diff[i] = wr_strb[i] && (axi_host.rdata[i*8 +: 8] != wr_data[i*8 +: 8]);
  end

  // ---- FSM ----
  always_ff @(posedge clk) begin
    if (reset) begin
      state       <= S_IDLE;
      op_r        <= '0;
      dst_r       <= '0;
      src_r       <= '0;
      rem_bytes   <= '0;
      chunk_len   <= '0;
      rd_beats    <= '0;
      wr_beats    <= '0;
      shift_r     <= '0;
      wr_first_r  <= '0;
      wr_last_r   <= '0;
      beat_idx    <= '0;
      wbeat_idx   <= '0;
      xl_dst_r    <= 1'b0;
      xl_src_r    <= 1'b0;
      xl_level_r  <= '0;
      xl_ppn_r    <= '0;
    end else begin
      case (state)
        S_IDLE: begin
          if (grant) begin
            op_r       <= cmd.hdr.opcode;
            dst_r      <= cmd.arg0;
            src_r      <= cmd.arg1;
            rem_bytes  <= cmd.arg2;
            xl_dst_r   <= cmd_xl_dst;
            xl_src_r   <= cmd_xl_src;
            xl_level_r <= LVL_W'(PT_LEVELS - 1);
            xl_ppn_r   <= satp_ppn;
            state      <= (cmd_xl_dst || cmd_xl_src) ? S_XLATE_AR : S_SETUP;
          end
        end
        S_XLATE_AR: begin
          if (axi_dev.arvalid && axi_dev.arready) begin
            state <= S_XLATE_R;
          end
        end
        S_XLATE_R: begin
          if (axi_dev.rvalid && axi_dev.rready) begin
            if (xl_last) begin
              if (xl_dst_r) begin
                dst_r    <= xl_result;
                xl_dst_r <= 1'b0;
              end else begin
                src_r    <= xl_result;
                xl_src_r <= 1'b0;
              end
              xl_level_r <= LVL_W'(PT_LEVELS - 1);
              xl_ppn_r   <= satp_ppn;
              state      <= (xl_dst_r && xl_src_r) ? S_XLATE_AR : S_SETUP;
            end else begin
              xl_level_r <= xl_level_r - LVL_W'(1);
              xl_ppn_r   <= pte_ppn;
              state      <= S_XLATE_AR;
            end
          end
        end
        S_SETUP: begin
          if (rem_bytes == 64'd0) begin
            // Every host-direction chunk validated inline (S_WAIT_B ->
            // S_FLUSH_*), so nothing is left to prove here.
            state <= S_DONE;
          end else begin
            chunk_len <= next_chunk;
            state     <= S_SIZE;
          end
        end
        S_SIZE: begin
          rd_beats   <= lines_of(src_r[5:0], chunk_len);
          wr_beats   <= lines_of(dst_r[5:0], chunk_len);
          shift_r    <= src_r[5:0] - dst_r[5:0];
          wr_first_r <= dst_r[5:0];
          wr_last_r  <= dst_r[5:0] + 6'(chunk_len - CLEN_W'(1));
          beat_idx   <= '0;
          state      <= S_REQ_AR;
        end
        S_REQ_AR: begin
          if (rd_arvalid && rd_arready) begin
            beat_idx <= '0;
            state    <= S_READ;
          end
        end
        S_READ: begin
          if (rd_rvalid && rd_rready) begin
            if (last_rbeat) begin
              beat_idx <= '0;
              state    <= S_TAIL;
            end else begin
              beat_idx <= beat_idx + BIDX_W'(1);
            end
          end
        end
        S_TAIL: begin
          state <= S_DRAIN;
        end
        S_DRAIN: begin
          state <= S_REQ_AW;
        end
        S_REQ_AW: begin
          if (wr_awvalid && wr_awready) begin
            wbeat_idx <= '0;
            state     <= S_WRITE;
          end
        end
        S_WRITE: begin
          if (wr_wvalid && wr_wready) begin
            if (last_wbeat) begin
              state <= S_WAIT_B;
            end else begin
              wbeat_idx <= wbeat_idx + BIDX_W'(1);
            end
          end
        end
        S_WAIT_B: begin
          if (wr_bvalid && wr_bready) begin
            src_r     <= src_r + 64'(chunk_len);
            dst_r     <= dst_r + 64'(chunk_len);
            rem_bytes <= rem_bytes - 64'(chunk_len);
            // Host-direction: prove this chunk committed before moving on.
            // (dst_r advances this cycle, so the flush address computed in
            // S_FLUSH_AR, the line of dst_r - 1, is this chunk's last line.)
            state     <= wr_to_host ? S_FLUSH_AR : S_SETUP;
          end
        end
        S_FLUSH_AR: begin
          if (axi_host.arvalid && axi_host.arready) begin
            state <= S_FLUSH_R;
          end
        end
        S_FLUSH_R: begin
          if (axi_host.rvalid && axi_host.rready) begin
            // Validate: the read-back must equal the bytes the last beat
            // wrote. Stale data means the write has not reached the memory
            // controller yet -- re-issue the read until it has.
            state <= (flush_diff == '0) ? S_SETUP : S_FLUSH_AR;
          end
        end
        S_DONE: begin
          state <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  // S_TAIL shifts the last beat down as if one more had arrived.
  always_ff @(posedge clk) begin
    if (rd_fire) begin
      cur_r <= rd_rdata;
    end
    if (rd_fire || state == S_TAIL) begin
      prev_r <= cur_r;
    end
  end

  always_ff @(posedge clk) begin
    if (reset) begin
      cur_new <= 1'b0;
      widx_r  <= '0;
    end else begin
      cur_new <= rd_fire || (state == S_TAIL);
      if (state == S_SIZE) begin
`ifdef VX_DBG_CP_DMA_LINE
        widx_r <= '0;
`else
        widx_r <= (src_r[5:0] < dst_r[5:0]) ? '0 : '1;
`endif
      end else if (cur_new) begin
        widx_r <= widx_r + BCNT_W'(1);
      end
    end
  end

  wire [63:0] flush_addr = {(dst_r[63:6] - (dst_r[5:0] == 6'd0 ? 58'd1 : 58'd0)), 6'd0};

  wire [7:0] rd_len = 8'({1'b0, rd_beats - BCNT_W'(1)});
  wire [7:0] wr_len = 8'({1'b0, wr_beats - BCNT_W'(1)});

  // The read-ready decode drives the clock enable of every bit of the stream
  // buffer feeding this engine -- 264 enables that the placer spreads well
  // away from this FSM. At 300 MHz that path is the design's critical one:
  // three logic levels carrying 0.267ns of logic behind 2.008ns of route.
  // Replicating the decode lets each copy enable a nearby group. Logically
  // identical to inlining these expressions; affects implementation only.
  (* MAX_FANOUT = 32 *) wire host_rready = (rd_rready & rd_from_host) || (state == S_FLUSH_R);
  (* MAX_FANOUT = 32 *) wire dev_rready  = (rd_rready & ~rd_from_host) || (state == S_XLATE_R);

  // ---- Drive both AXI masters; only the routed port asserts valid ----
  always_comb begin
    // ----- axi_host -----
    axi_host.arvalid = (rd_arvalid & rd_from_host) || (state == S_FLUSH_AR);
    axi_host.araddr  = (state == S_FLUSH_AR) ? flush_addr : {src_r[63:6], 6'd0};
    axi_host.arid    = TID_PREFIX;
    axi_host.arlen   = (state == S_FLUSH_AR) ? 8'd0 : rd_len;
    axi_host.arsize  = 3'd6;                 // 64 bytes per beat
    axi_host.arburst = 2'b01;                // INCR
    axi_host.rready  = host_rready;

    axi_host.awvalid = wr_awvalid &  wr_to_host;
    axi_host.awaddr  = {dst_r[63:6], 6'd0};
    axi_host.awid    = TID_PREFIX;
    axi_host.awlen   = wr_len;
    axi_host.awsize  = 3'd6;
    axi_host.awburst = 2'b01;
    axi_host.wvalid  = wr_wvalid  &  wr_to_host;
    axi_host.wdata   = wr_data;
    axi_host.wstrb   = wr_strb;
    axi_host.wlast   = last_wbeat;
    axi_host.bready  = wr_bready  &  wr_to_host;

    // ----- axi_dev -----
    axi_dev.arvalid  = (rd_arvalid & ~rd_from_host) || (state == S_XLATE_AR);
    axi_dev.araddr   = (state == S_XLATE_AR) ? {pte_addr[63:6], 6'd0} : {src_r[63:6], 6'd0};
    axi_dev.arid     = TID_PREFIX;
    axi_dev.arlen    = (state == S_XLATE_AR) ? 8'd0 : rd_len;
    axi_dev.arsize   = 3'd6;
    axi_dev.arburst  = 2'b01;
    axi_dev.rready   = dev_rready;

    axi_dev.awvalid  = wr_awvalid & ~wr_to_host;
    axi_dev.awaddr   = {dst_r[63:6], 6'd0};
    axi_dev.awid     = TID_PREFIX;
    axi_dev.awlen    = wr_len;
    axi_dev.awsize   = 3'd6;
    axi_dev.awburst  = 2'b01;
    axi_dev.wvalid   = wr_wvalid  & ~wr_to_host;
    axi_dev.wdata    = wr_data;
    axi_dev.wstrb    = wr_strb;
    axi_dev.wlast    = last_wbeat;
    axi_dev.bready   = wr_bready  & ~wr_to_host;

    done = (state == S_DONE);
  end

  // Sanity / unused.
  `UNUSED_VAR (cmd.hdr.flags)
  `UNUSED_VAR (pte_addr[5:0])
  `UNUSED_VAR (cmd.hdr.reserved)
  `UNUSED_VAR (cmd.profile_slot)
  `UNUSED_VAR (axi_host.bid)
  `UNUSED_VAR (axi_host.bresp)
  `UNUSED_VAR (axi_host.rid)
  `UNUSED_VAR (axi_host.rlast)
  `UNUSED_VAR (axi_host.rresp)
  `UNUSED_VAR (axi_dev.bid)
  `UNUSED_VAR (axi_dev.bresp)
  `UNUSED_VAR (axi_dev.rid)
  `UNUSED_VAR (axi_dev.rlast)
  `UNUSED_VAR (axi_dev.rresp)

endmodule : VX_cp_dma
