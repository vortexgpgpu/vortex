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

`ifndef VX_GPU_PKG_VH
`define VX_GPU_PKG_VH

`include "VX_define.vh"

`IGNORE_UNUSED_BEGIN

package VX_gpu_pkg;

    localparam NC_BITS = `CLOG2(`VX_CFG_NUM_CORES);
    localparam NW_BITS = `CLOG2(`VX_CFG_NUM_WARPS);
    localparam NT_BITS = `CLOG2(`VX_CFG_NUM_THREADS);
    localparam NB_BITS = `CLOG2(`VX_CFG_NUM_BARRIERS);

    localparam NC_WIDTH = `UP(NC_BITS);
    localparam NW_WIDTH = `UP(NW_BITS);
    localparam NT_WIDTH = `UP(NT_BITS);
    localparam NB_WIDTH = `UP(NB_BITS);

    // Select bits an arbiter appends to a tag to route a response from one of
    // num_outputs outputs back to one of num_inputs inputs.
    function automatic integer arb_sel_bits(input integer num_inputs, input integer num_outputs);
        return (num_inputs > num_outputs) ? `CLOG2(`CDIV(num_inputs, num_outputs)) : 0;
    endfunction

    // A unit of num_lanes lanes, narrower than a SIMD slice too wide to fan
    // out in one stage, gets its packets through the lane dispatcher's output
    // register.
    function automatic logic lane_dispatch_out_reg(input integer num_lanes);
        return (num_lanes != `VX_CFG_SIMD_WIDTH)
            && (`VX_CFG_SIMD_WIDTH > (`MAX_FANOUT + `MAX_FANOUT / 2));
    endfunction

    // Warp id of a request in block block_idx of block_size warps: the low bits
    // that select the block come from block_idx.
    function automatic logic [NW_WIDTH-1:0] blocked_wid(input logic [NW_WIDTH-1:0] wid,
                                                        input logic [NW_WIDTH-1:0] block_idx,
                                                        input integer block_size);
        logic [NW_WIDTH-1:0] mask;
        mask = NW_WIDTH'((1 << `CLOG2(block_size)) - 1);
        return (wid & ~mask) | (block_idx & mask);
    endfunction

    // Memory-side tag widths of VX_cache, of its bypass path, and of
    // VX_cache_cluster, which adds the select bits of its core and memory
    // arbiters.
    function automatic integer cache_mem_tag_width(input integer mshr_size, input integer num_banks,
                                                   input integer mem_ports, input integer uuid_width);
        return uuid_width + `CLOG2(mshr_size) + `CLOG2(`CDIV(num_banks, mem_ports));
    endfunction

    function automatic integer cache_bypass_tag_width(input integer num_reqs, input integer mem_ports,
                                                      input integer line_size, input integer word_size,
                                                      input integer tag_width);
        return `CLOG2(`CDIV(num_reqs, mem_ports)) + `CLOG2(line_size / word_size) + tag_width;
    endfunction

    function automatic integer cache_nc_mem_tag_width(input integer mshr_size, input integer num_banks,
                                                      input integer num_reqs, input integer mem_ports,
                                                      input integer line_size, input integer word_size,
                                                      input integer tag_width, input integer uuid_width);
        return `MAX(cache_mem_tag_width(mshr_size, num_banks, mem_ports, uuid_width),
                    cache_bypass_tag_width(num_reqs, mem_ports, line_size, word_size, tag_width)) + 1;
    endfunction

    function automatic integer cache_cluster_mem_tag_width(input integer mshr_size, input integer num_banks,
                                                           input integer mem_ports, input integer num_caches,
                                                           input integer uuid_width);
        return cache_mem_tag_width(mshr_size, num_banks, mem_ports, uuid_width)
             + arb_sel_bits(`UP(num_caches), 1);
    endfunction

    function automatic integer cache_cluster_bypass_mem_tag_width(input integer num_reqs, input integer mem_ports,
                                                                  input integer line_size, input integer word_size,
                                                                  input integer tag_width, input integer num_inputs,
                                                                  input integer num_caches);
        return cache_bypass_tag_width(num_reqs, mem_ports, line_size, word_size,
                                      tag_width + arb_sel_bits(num_inputs, `UP(num_caches)))
             + arb_sel_bits(`UP(num_caches), 1);
    endfunction

    function automatic integer cache_cluster_nc_mem_tag_width(input integer mshr_size, input integer num_banks,
                                                              input integer num_reqs, input integer mem_ports,
                                                              input integer line_size, input integer word_size,
                                                              input integer tag_width, input integer num_inputs,
                                                              input integer num_caches, input integer uuid_width);
        return cache_nc_mem_tag_width(mshr_size, num_banks, num_reqs, mem_ports, line_size, word_size,
                                      tag_width + arb_sel_bits(num_inputs, `UP(num_caches)), uuid_width)
             + arb_sel_bits(`UP(num_caches), 1);
    endfunction

    // core index across all clusters
    localparam CORE_ID_BITS  = `CLOG2(`VX_CFG_NUM_CLUSTERS * `VX_CFG_NUM_CORES);
    localparam CORE_ID_WIDTH = `UP(CORE_ID_BITS);
    localparam CLUSTER_ID_WIDTH = `LOG2UP(`VX_CFG_NUM_CLUSTERS);

    localparam NUM_CTA_MAX = `VX_CFG_NUM_WARPS;
    localparam NCTA_BITS  = `CLOG2(NUM_CTA_MAX);
    localparam NCTA_WIDTH = `UP(NCTA_BITS);

    localparam XLENB    = `VX_CFG_XLEN / 8;
    localparam XLENB_W  = `CLOG2(XLENB);
    // A result's byte select: {byte count - 1, byte offset} within its
    // register. With register groups it also carries, above them, the
    // instruction's destination group: its log2 register count (0, 1 or 2)
    // and the phase of the result, the part of the warp's threads it completes.
`ifdef WB_GROUP_ENABLE
    localparam WB_CNT_BITS   = 2;
    localparam WB_PHASE_BITS = `CLOG2(16 / XLENB);
    localparam WB_GRP_BITS   = WB_CNT_BITS + WB_PHASE_BITS;
`else
    localparam WB_GRP_BITS   = 0;
`endif
    localparam BYTESEL_BITS = (XLENB_W + XLENB_W + WB_GRP_BITS);
    localparam [BYTESEL_BITS-1:0] BYTESEL_DEFAULT = BYTESEL_BITS'({XLENB_W'(XLENB-1), XLENB_W'(0)});
`ifdef WB_GROUP_ENABLE
    // the group's log2 register count
    function automatic logic [WB_CNT_BITS-1:0] bytesel_grp(input logic [BYTESEL_BITS-1:0] bytesel);
        return bytesel[2 * XLENB_W +: WB_CNT_BITS];
    endfunction
`endif

    // Registers per thread; above 32 they are reached through register windows.
    localparam RV_REGS = `VX_CFG_NUM_RV_REGS;
    localparam RV_REGS_BITS = `CLOG2(RV_REGS);
    // window bits per operand field: the high register-number bits above the
    // 5-bit field; 0 at 32 registers, which have no windows
    localparam RWIN_BITS = RV_REGS_BITS - 5;
    // Register windows are built (vx_rwin, vx_rpfx): above 32 registers. At 32
    // the front end has no window state and both instructions are illegal.
    localparam RWIN_EN = (RWIN_BITS != 0);

    localparam RV_RD  = 0;
    localparam RV_RS1 = 1;
    localparam RV_RS2 = 2;
    localparam RV_RS3 = 3;

    // Zfinx: FP operands are x registers, so there is one register type.
    localparam REG_TYPE_I = 0;
    // Zdinx needs a 64-bit x register: the RV32 register pairs are not built.
    `PACKAGE_ASSERT(`VX_CFG_FLEN <= `VX_CFG_XLEN)

    // A warp's set in the GPR banks holds its x registers.
    localparam GPR_SET_REGS = RV_REGS;

    localparam REG_TYPES = 1;

    localparam NUM_REGS = (REG_TYPES * RV_REGS);

    // The scoreboard's in-flight table (VX_scoreboard_table): entries per warp
    // and registers per entry, an aligned sector. Up to 128 registers the
    // entries cover every register, so the table is the direct-mapped in-use
    // bits. Above, 12 entries: the regression suite holds at most 10 sectors
    // of a warp in flight at 256 registers and 12 at 128 (4 to 64 warps, 8 and
    // 32 threads), so the table never fills; at 128 registers a 12-entry table
    // costs more than the bits.
    localparam SB_TABLE_SIZE   = (RV_REGS <= 128) ? (RV_REGS / 8) : 12;
    localparam SB_TABLE_SECTOR = 8;

    localparam REG_TYPE_BITS = `LOG2UP(REG_TYPES);

    localparam NUM_REGS_BITS = `CLOG2(NUM_REGS);

    // Register-file layout of the running kernel: a warp's set is size4 * 4
    // rows of x registers (VX_DCR_KMU_NUM_REGS).
    localparam GPR_SET_W = `CLOG2(GPR_SET_REGS / 4 + 1);
    // A warp's set is allocated in units of GPR_ALIGN registers: a whole row
    // of every register bank, and at least a register group of 4. A set then
    // starts at a bank-row boundary, so a register's bank is its number's low
    // bits whatever the set's base.
    localparam GPR_ALIGN = (`VX_CFG_NUM_GPR_BANKS > 4) ? `VX_CFG_NUM_GPR_BANKS : 4;
    typedef struct packed {
        logic [GPR_SET_W-1:0] size4;
    } gpr_layout_t;

    // A launch's register count as the KMU latches it from
    // VX_DCR_KMU_NUM_REGS: the x registers per thread of its kernel,
    // 1..NUM_RV_REGS. The DCR's 0 means every register, and a count above
    // NUM_RV_REGS (which the runtime refuses) saturates to every register:
    // never fewer rows than the kernel names.
    localparam KMU_NUM_REGS_BITS = `CLOG2(GPR_SET_REGS + 1);
    function automatic logic [KMU_NUM_REGS_BITS-1:0] kmu_num_regs(input logic [31:0] dcr);
        return ((dcr == 0) || (dcr > 32'(GPR_SET_REGS))) ? KMU_NUM_REGS_BITS'(GPR_SET_REGS)
                                                          : KMU_NUM_REGS_BITS'(dcr);
    endfunction

    // Generic shadow-register namespace. Each bit is a slot that any
    // instruction class may claim for RAW/WAR hazard tracking via the
    // scoreboard's wr_xregs / rd_xregs masks. The decoder maps specific
    // semantics (fflags, frm, future TCU_LD metadata slots, etc.) to
    // these bits.
    localparam XREG_0      = 0;
    localparam XREG_1      = 1;
    localparam XREG_2      = 2;
    // The last slot is a count, not an exclusive bit: FP ops that OR into
    // fflags write it without ordering among themselves, and a reader waits
    // until the warp has none in flight.
    localparam XREG_FFLAGS_ACC = 3;
    localparam NUM_XREGS   = 4;

    localparam DV_STACK_SIZE = `UP(`VX_CFG_NUM_THREADS-1);
    localparam DV_STACK_SIZEW = `LOG2UP(DV_STACK_SIZE);

    localparam PERF_CTR_BITS = 44;

    localparam SIMD_COUNT = `VX_CFG_NUM_THREADS / `VX_CFG_SIMD_WIDTH;
    localparam SIMD_IDX_BITS = `CLOG2(SIMD_COUNT);
    localparam SIMD_IDX_W = `UP(SIMD_IDX_BITS);

    localparam NUM_OPCS_BITS = `CLOG2(`VX_CFG_NUM_OPCS);
    localparam NUM_OPCS_W = `UP(NUM_OPCS_BITS);

    localparam BAR_ADDR_BITS = NW_BITS + NB_BITS;
    localparam BAR_ADDR_W = `UP(BAR_ADDR_BITS);
    localparam BAR_ID_SHIFT = 8;

    // The arrival count - 1 of a local barrier: with UMMA a tc.commit can
    // arrive beside every warp, one more than a warp ID can represent.
    localparam BAR_LOCAL_W = `VX_CFG_TCU_UMMA_ENABLED ? `CLOG2(`VX_CFG_NUM_WARPS + 1) : NW_WIDTH;
    localparam BAR_SIZE_W = `MAX(`MAX(BAR_LOCAL_W, CORE_ID_WIDTH), `CLOG2(`VX_CFG_MAX_BAR_EVENTS));

    localparam UOP_PACKLD = 0;
    localparam UOP_TCU = UOP_PACKLD + 1;
    // One graphics expander slot, not two. Each slot costs a full ibuffer_t input
    // on the sequencer's output mux (uop_out_data[UOP_MAX]) plus a bit of its
    // priority encoder, so the OM export shares the graphics expander rather than
    // owning one: the two are combinational rewrites of ibuf_in with mutually
    // exclusive selects (EX_LSU + export_mask vs EX_SFU + INST_SFU_RTUW).
    localparam UOP_GFX = UOP_TCU + `VX_CFG_EXT_TCU_ENABLED;
    // atomics with .aq/.rl expand into fences around the atomic
    localparam UOP_AMO = UOP_GFX + `EXT_GFX_ANY_ENABLED;
    localparam UOP_MAX = UOP_AMO + `VX_CFG_EXT_A_ENABLED;
    localparam UOP_CTR_W = 8;

    localparam CTA_TID_WIDTH = `UP(NW_BITS + NT_BITS);

`ifndef NDEBUG
    localparam UUID_WIDTH = 44;
`elsif SCOPE
    localparam UUID_WIDTH = 44;
`else
    localparam UUID_WIDTH = 1;
`endif

`ifndef NDEBUG
    localparam PC_BITS = `VX_CFG_XLEN;
    function automatic logic [`VX_CFG_XLEN-1:0] to_fullPC(input logic[PC_BITS-1:0] pc);
        to_fullPC = `VX_CFG_XLEN'(pc);
    endfunction
    function automatic logic [PC_BITS-1:0] from_fullPC(input logic[`VX_CFG_XLEN-1:0] pc);
        from_fullPC = pc;
    endfunction
`elsif VX_CFG_EXT_C_ENABLE
    // With the compressed extension, branch targets and warp PCs may be 2-byte aligned.
    localparam PC_BITS = (`VX_CFG_XLEN-1);
    function automatic logic [`VX_CFG_XLEN-1:0] to_fullPC(input logic[PC_BITS-1:0] pc);
        to_fullPC = `VX_CFG_XLEN'({pc, 1'b0});
    endfunction
    function automatic logic [PC_BITS-1:0] from_fullPC(input logic[`VX_CFG_XLEN-1:0] pc);
        from_fullPC = PC_BITS'(pc >> 1);
    endfunction
`else
    localparam PC_BITS = (`VX_CFG_XLEN-2);
    function automatic logic [`VX_CFG_XLEN-1:0] to_fullPC(input logic[PC_BITS-1:0] pc);
        to_fullPC = `VX_CFG_XLEN'({pc, 2'b0});
    endfunction
    function automatic logic [PC_BITS-1:0] from_fullPC(input logic[`VX_CFG_XLEN-1:0] pc);
        from_fullPC = PC_BITS'(pc >> 2);
    endfunction
`endif

    localparam NUM_SRC_OPDS = 3;
    localparam SRC_OPD_BITS = `CLOG2(NUM_SRC_OPDS);
    localparam SRC_OPD_WIDTH = `UP(SRC_OPD_BITS);
    localparam NUM_SOCKETS = `UP(`VX_CFG_NUM_CORES / `VX_CFG_SOCKET_SIZE);

    // Per-thread stack window: one stack per hardware thread below the stack base.
    localparam NUM_STACKS = `VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * `VX_CFG_SOCKET_SIZE * `VX_CFG_NUM_WARPS * `VX_CFG_NUM_THREADS;
    localparam [`VX_CFG_XLEN-1:0] STACK_WINDOW_TOP    = `VX_CFG_XLEN'(`VX_MEM_STACK_BASE_ADDR);
    localparam [`VX_CFG_XLEN-1:0] STACK_WINDOW_SPAN   = `VX_CFG_XLEN'(NUM_STACKS) << `VX_MEM_STACK_LOG2_SIZE;
    localparam [`VX_CFG_XLEN-1:0] STACK_WINDOW_BOTTOM = STACK_WINDOW_TOP - STACK_WINDOW_SPAN;

    // The I/O window takes no atomic: an atomic other than LR with an active
    // lane there traps with a store/AMO access fault (VX_alu_int's atomic
    // check) and performs nothing (VX_lsu_block).
    // The window lies below 2^IO_WIN_BITS: the address's bits from there up
    // are tested for zero and only its low IO_WIN_BITS bits are compared with
    // the bounds (the upper one drops out when it is 2^IO_WIN_BITS). Each
    // lane of the check and of the LSU tests it, and a full-width compare
    // would cost a carry chain per lane.
    localparam IO_WIN_BITS = `CLOG2(`VX_MEM_IO_END_ADDR);
    localparam [`VX_CFG_XLEN-1:0] IO_WIN_BASE = `VX_CFG_XLEN'(`VX_MEM_IO_BASE_ADDR);
    localparam [`VX_CFG_XLEN-1:0] IO_WIN_END  = `VX_CFG_XLEN'(`VX_MEM_IO_END_ADDR);
    function automatic logic in_io_window(input logic [`VX_CFG_XLEN-1:0] addr);
        logic [IO_WIN_BITS-1:0] lo;
        lo = addr[IO_WIN_BITS-1:0];
        return (addr[`VX_CFG_XLEN-1:IO_WIN_BITS] == '0)
            && (lo >= IO_WIN_BITS'(IO_WIN_BASE))
            && ((IO_WIN_END == (`VX_CFG_XLEN'(1) << IO_WIN_BITS)) || (lo < IO_WIN_BITS'(IO_WIN_END)));
    endfunction


    // ===== AMO (RVA) sideband =====================================
    // Fields are only meaningful when amo_valid==1; the bank's reservation
    // table keys on hart_id = make_hart_id(cid, wid, tid).
    // MINU/MAXU collapse into MIN/MAX + amo_unsigned.

    // make_hart_id(cid, wid, tid) — packed concatenation, low bits = tid; cid is
    // device-wide, so harts of different clusters stay distinct at a shared LLC.
    localparam HART_ID_BITS = CORE_ID_BITS + NW_BITS + NT_BITS;
    localparam HART_ID_WIDTH = `UP(HART_ID_BITS);

    // ───────────────────────────────────────────────────────────────────────
    // `mem_bus_attr_t` — single attr type shared by every memory bus.
    // VX_lsu_mem_if carries it per-lane via req_data.user.
    // VX_mem_bus_if carries one scalar mem_bus_attr_t per request via req_data.attr.
    //
    // Field order is LOAD-BEARING: MEM_ATTR_*_OFFS localparams depend
    // on it. Don't reorder without updating offsets.
    // ───────────────────────────────────────────────────────────────────────

    // Typed AMO opcode enum. Defined unconditionally so AMO_ENABLE can be a
    // parameter (not ifdef) on the cache hierarchy. When EXT_A_ENABLE is
    // undefined, the struct bits are still allocated in the attr field but
    // the cache's AMO logic is generated away by AMO_ENABLE=0.
    typedef enum logic [3:0] {
        AMO_OP_LR    = 4'h0,
        AMO_OP_SC    = 4'h1,
        AMO_OP_ADD   = 4'h2,
        AMO_OP_SWAP  = 4'h3,
        AMO_OP_XOR   = 4'h4,
        AMO_OP_OR    = 4'h5,
        AMO_OP_AND   = 4'h6,
        AMO_OP_MIN   = 4'h7,
        AMO_OP_MAX   = 4'h8,
        // MINU/MAXU collapse into MIN/MAX + amo_unsigned bit.
        AMO_OP_CAS   = 4'h9
    } amo_op_e;

    // Slim AMO sideband. width derives from byteen popcount at the cache
    // bank; rhs is read from the request's data field. Includes scalar
    // hart_id for the LLC reservation table.
    // Compare-and-swap needs a third operand, and the request's single data
    // word already carries the swap value, so the comparand travels here. It
    // must reach wherever the read-modify-write commits, which is the local
    // bank for shared memory and the last-level bank for global memory.
    // A 64-bit atomic on a 32-bit hart (AMO64) carries its operand on two
    // adjacent lanes, low word first, that the dcache coalescer fuses into one
    // 8-byte request and the local memory serves as one; amo_wide marks both
    // lanes. Its comparand is 64 bits, so the sideband widens with it.
`ifdef VX_CFG_EXT_AMO64_ENABLE
    localparam AMO_CMP_BITS = 64;
    `PACKAGE_ASSERT(`VX_CFG_XLEN == 32)
    `PACKAGE_ASSERT(`VX_CFG_EXT_A_ENABLED != 0)
    // The LSU tells a pair atomic by its 8-byte operation type, which no
    // other access of a 32-bit hart has (Zdinx is XLEN 64 only).
    `PACKAGE_ASSERT(`VX_CFG_FLEN == 32)
`else
    localparam AMO_CMP_BITS = `VX_CFG_XLEN;
`endif
    typedef struct packed {
        logic [HART_ID_WIDTH-1:0]   hart_id;
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        logic [AMO_CMP_BITS-1:0]     amo_cmp;
    `endif
    `ifdef VX_CFG_EXT_AMO64_ENABLE
        logic                        amo_wide;
    `endif
        logic                        amo_unsigned;
        amo_op_e                     amo_op;
        logic                        amo_valid;
    } amo_req_t;
    localparam AMO_REQ_BITS = $bits(amo_req_t);

    // Cross-cache mem-bus attr — FIXED OFFSETS so arbitration is clean.
    // Shared by every VX_mem_bus_if instance that carries attr.
    // is_flush at LSB so dcr_flush can drive it deterministically.
    // is_addr_om is appended ABOVE amo, deliberately: the amo field is cast by
    // offset (VX_cache_bank), so inserting a bit below it would silently shift
    // MEM_ATTR_AMO_OFFS and reinterpret the AMO sideband. is_noalloc sits above
    // amo for the same reason: a write that misses a write-around cache goes to
    // memory instead of allocating.
    typedef struct packed {
    `ifdef VX_MEM_WRSP_ENABLE
        // a write that asks for a response once performed (the L2, or memory
        // without one)
        logic                        is_wrsp;       // MEM_ATTR_WRSP_OFFS
    `endif
        logic                        is_noalloc;    // MEM_ATTR_NOALLOC_OFFS
        amo_req_t                    amo;           // MEM_ATTR_AMO_OFFS   = 4
        logic                        is_addr_om;    // MEM_ATTR_OM_OFFS    = 3
        logic                        is_addr_local; // MEM_ATTR_LOCAL_OFFS = 2
        logic                        is_addr_io;    // MEM_ATTR_IO_OFFS    = 1
        logic                        is_flush;      // MEM_ATTR_FLUSH_OFFS = 0
    } mem_bus_attr_t;

    localparam MEM_ATTR_FLUSH_OFFS  = 0;
    localparam MEM_ATTR_IO_OFFS     = 1;
    localparam MEM_ATTR_LOCAL_OFFS  = 2;
    localparam MEM_ATTR_OM_OFFS     = 3;
    localparam MEM_ATTR_AMO_OFFS    = 4;
    localparam MEM_ATTR_NOALLOC_OFFS = MEM_ATTR_AMO_OFFS + AMO_REQ_BITS;
    localparam MEM_ATTR_WRSP_OFFS   = MEM_ATTR_NOALLOC_OFFS + 1;

    // Total width of the mem-bus attr field. Use this as the parameter
    // default for VX_mem_bus_if's ATTR_WIDTH parameter and as the
    // wire/reg sizing for any per-cache plumbing.
    localparam MEM_ATTR_WIDTH = $bits(mem_bus_attr_t);

    // Whether the attr field has is_wrsp. A cache reads and clears the bit in
    // generate branches on this, so every branch resolves its names in every
    // build and a build without the bit has none of that logic.
    localparam MEM_ATTR_WRSP = (MEM_ATTR_WIDTH > MEM_ATTR_WRSP_OFFS);

    // Fence operation (VX_FENCE_*): what a fence orders and how far.
    typedef struct packed {
        logic io;   // VX_FENCE_IO
        logic sys;  // VX_FENCE_SYS
        logic rel;  // VX_FENCE_REL
        logic acq;  // VX_FENCE_ACQ
    } fence_op_t;
    `PACKAGE_ASSERT($bits(fence_op_t) == `VX_FENCE_OP_BITS)
    `PACKAGE_ASSERT((`VX_FENCE_ACQ == 1) && (`VX_FENCE_REL == 2) && (`VX_FENCE_SYS == 4) && (`VX_FENCE_IO == 8))

    // a flush of every level, down to memory
    localparam fence_op_t FENCE_OP_FULL = '{io: 1'b0, sys: 1'b1, rel: 1'b1, acq: 1'b1};

    // A flush token never carries an atomic, so its fence operation rides in
    // the atomic's operation field, with amo_valid clear.
    `PACKAGE_ASSERT($bits(fence_op_t) == $bits(amo_op_e))

    function automatic mem_bus_attr_t mem_flush_attr(input fence_op_t op);
        mem_bus_attr_t attr;
        attr = '0;
        attr.is_flush   = 1'b1;
        attr.amo.amo_op = amo_op_e'(op);
        return attr;
    endfunction

    function automatic fence_op_t mem_attr_fence_op(input mem_bus_attr_t attr);
        return fence_op_t'(attr.amo.amo_op);
    endfunction

    // Cache bank-select hash: XORed into the raw bank bits, a function of the
    // line address above them, so XORing it again restores the raw bits. IPOLY
    // for 16 and 32 banks (Rau, ISCA 1991: conflict-free for power-of-two
    // strides); an XOR fold of the bits above the bank field otherwise.
    function automatic logic [7:0] cache_bank_hash(input logic [31:0] hi, input integer bits);
        logic [7:0] f;
        f = '0;
        if (bits == 4) begin
            f[0] = hi[11] ^ hi[10] ^ hi[9] ^ hi[8] ^ hi[6] ^ hi[4] ^ hi[3] ^ hi[0];
            f[1] = hi[12] ^ hi[8]  ^ hi[7] ^ hi[6] ^ hi[5] ^ hi[3] ^ hi[1] ^ hi[0];
            f[2] = hi[9]  ^ hi[8]  ^ hi[7] ^ hi[6] ^ hi[4] ^ hi[2] ^ hi[1];
            f[3] = hi[10] ^ hi[9]  ^ hi[8] ^ hi[7] ^ hi[5] ^ hi[3] ^ hi[2];
        end else if (bits == 5) begin
            f[0] = hi[13] ^ hi[12] ^ hi[11] ^ hi[10] ^ hi[9] ^ hi[6] ^ hi[5] ^ hi[3] ^ hi[0];
            f[1] = hi[14] ^ hi[13] ^ hi[12] ^ hi[11] ^ hi[10] ^ hi[7] ^ hi[6] ^ hi[4] ^ hi[1];
            f[2] = hi[14] ^ hi[10] ^ hi[9]  ^ hi[8]  ^ hi[7]  ^ hi[6] ^ hi[3] ^ hi[2] ^ hi[0];
            f[3] = hi[11] ^ hi[10] ^ hi[9]  ^ hi[8]  ^ hi[7]  ^ hi[4] ^ hi[3] ^ hi[1];
            f[4] = hi[12] ^ hi[11] ^ hi[10] ^ hi[9]  ^ hi[8]  ^ hi[5] ^ hi[4] ^ hi[2];
        end else if (bits > 0 && bits <= 8) begin
            for (integer i = 0; i < 15; ++i) begin
                if ((i % bits) == 0) begin
                    f = f ^ (8'(hi >> i) & 8'((1 << bits) - 1));
                end
            end
        end
        return f;
    endfunction

    // The channel field folds only bits retained in the local address.
    function automatic logic [63:0] l2_slice_fold(input logic [63:0] high, input integer channel_bits);
        logic [63:0] taps, folded;
        folded = '0;
        if (channel_bits != 0) begin
            for (integer i = 0; i < 64; ++i) begin
                taps[i] = ((i % channel_bits) == 0);
            end
            for (integer i = 0; i < 64; ++i) begin
                if (i < channel_bits) begin
                    folded[i] = ^(high & (taps << i));
                end
            end
        end
        return folded;
    endfunction

    // Keep the bit just above the first channel selector in the local address.
    function automatic logic [63:0] l2_slice_swap_bits(input logic [63:0] addr, input integer granule_bits);
        logic [63:0] differs;
        differs = ((addr >> granule_bits) ^ (addr >> (granule_bits + 1))) & 64'd1;
        return addr ^ ((differs | (differs << 1)) << granule_bits);
    endfunction

    function automatic logic [63:0] l2_slice_channel(input logic [63:0] addr, input integer granule_bits, input integer channel_bits);
        logic [63:0] swapped;
        if (channel_bits == 0) begin
            return '0;
        end
        swapped = l2_slice_swap_bits(addr, granule_bits);
        return ((swapped >> (granule_bits + 1)) & ((64'd1 << channel_bits) - 1))
             ^ l2_slice_fold(addr >> (granule_bits + channel_bits + 1), channel_bits);
    endfunction

    function automatic logic [63:0] l2_slice_local_addr(input logic [63:0] addr, input integer granule_bits, input integer channel_bits);
        logic [63:0] swapped;
        if (channel_bits == 0) begin
            return addr;
        end
        swapped = l2_slice_swap_bits(addr, granule_bits);
        return ((addr >> (granule_bits + channel_bits + 1)) << (granule_bits + 1))
             | (swapped & ((64'd1 << (granule_bits + 1)) - 1));
    endfunction

    function automatic logic [63:0] l2_slice_physical_addr(
        input logic [63:0] local_addr,
        input logic [63:0] channel,
        input integer granule_bits,
        input integer channel_bits
    );
        logic [63:0] high, swapped;
        if (channel_bits == 0) begin
            return local_addr;
        end
        high = local_addr >> (granule_bits + 1);
        swapped = (high << (granule_bits + channel_bits + 1))
                | ((channel ^ l2_slice_fold(high, channel_bits)) << (granule_bits + 1))
                | (local_addr & ((64'd1 << (granule_bits + 1)) - 1));
        return l2_slice_swap_bits(swapped, granule_bits);
    endfunction

    // Cache set-index hash: XORed into the raw set bits, an XOR fold of the
    // line's tag, so a power-of-two stride that keeps the raw set fixed walks
    // the sets instead. The tag is stored unchanged, so XORing the same fold
    // again restores the raw set bits.
    function automatic logic [15:0] cache_set_hash(input logic [31:0] tag, input integer bits);
        logic [15:0] f;
        f = '0;
        if (bits > 0 && bits <= 16) begin
            for (integer i = 0; i < 32; ++i) begin
                if ((i % bits) == 0) begin
                    f = f ^ (16'(tag >> i) & 16'((1 << bits) - 1));
                end
            end
        end
        return f;
    endfunction

    localparam VX_DCR_ADDR_WIDTH = `VX_DCR_ADDR_BITS;
    localparam VX_DCR_DATA_WIDTH = `VX_DCR_DATA_BITS;

`ifdef VX_DBG_STALL_TIMEOUT
    localparam STALL_TIMEOUT = `VX_DBG_STALL_TIMEOUT;
`else
    localparam STALL_TIMEOUT = (100000 * (1 << (`VX_CFG_L2_ENABLED + `VX_CFG_L3_ENABLED))
                                * `MAX(1, (`VX_CFG_NUM_CLUSTERS * `VX_CFG_NUM_CORES * `VX_CFG_NUM_WARPS) / 64));
`endif

    ///////////////////////////////////////////////////////////////////////////

    localparam EX_ALU = 0;
    localparam EX_LSU = 1;
    localparam EX_SFU = 2;
    localparam EX_FPU = (EX_SFU + `VX_CFG_EXT_F_ENABLED);
    localparam EX_TCU = (EX_FPU + `VX_CFG_EXT_TCU_ENABLED);

    localparam NUM_EX_UNITS = EX_TCU + 1;

    // An ALU or FPU with fewer lanes than SIMD_WIDTH issues an instruction in
    // lane batches through a registered lane-dispatch buffer; LSU, SFU and TCU
    // always have one.
    localparam ALU_PARTIAL_BW = (`VX_CFG_NUM_ALU_LANES != `VX_CFG_SIMD_WIDTH);
    localparam FPU_PARTIAL_BW = (`VX_CFG_NUM_FPU_LANES != `VX_CFG_SIMD_WIDTH);

    localparam EX_BITS = `CLOG2(NUM_EX_UNITS);
    localparam EX_WIDTH = `UP(EX_BITS);

    localparam SFU_BITS = `CLOG2(2);
    localparam SFU_WIDTH = `UP(SFU_BITS);

    localparam SFU_CSRS = 0;
    localparam SFU_WCTL = 1;

    localparam NUM_SFU_UNITS = (2);

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_LUI =        7'b0110111;
    localparam INST_AUIPC =      7'b0010111;
    localparam INST_JAL =        7'b1101111;
    localparam INST_JALR =       7'b1100111;
    localparam INST_B =          7'b1100011; // branch instructions
    localparam INST_L =          7'b0000011; // load instructions
    localparam INST_S =          7'b0100011; // store instructions
    localparam INST_I =          7'b0010011; // immediate instructions
    localparam INST_R =          7'b0110011; // register instructions
    localparam INST_V =          7'b1010111; // vector instructions
    localparam INST_FENCE =      7'b0001111; // Fence instructions
    localparam INST_AMO =        7'b0101111; // RVA atomic memory operations
    localparam INST_SYS =        7'b1110011; // system instructions

    // RV64I instruction specific opcodes (for any W instruction)
    localparam INST_I_W =        7'b0011011; // W type immediate instructions
    localparam INST_R_W =        7'b0111011; // W type register instructions

    localparam INST_FL =         7'b0000111; // float load instruction
    localparam INST_FS =         7'b0100111; // float store  instruction
    localparam INST_FMADD =      7'b1000011;
    localparam INST_FMSUB =      7'b1000111;
    localparam INST_FNMSUB =     7'b1001011;
    localparam INST_FNMADD =     7'b1001111;
    localparam INST_FCI =        7'b1010011; // float common instructions

    // Custom extension opcodes
    localparam INST_EXT1 =       7'b0001011; // 0x0B
    localparam INST_EXT2 =       7'b0101011; // 0x2B
    localparam INST_EXT3 =       7'b1011011; // 0x5B
    localparam INST_EXT4 =       7'b1111011; // 0x7B

    // Opcode extensions
    localparam INST_R_F7_MUL =   7'b0000001;
    localparam INST_R_F7_ZICOND= 7'b0000111;

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_FRM_RNE =    3'b000;  // round to nearest even
    localparam INST_FRM_RTZ =    3'b001;  // round to zero
    localparam INST_FRM_RDN =    3'b010;  // round to -inf
    localparam INST_FRM_RUP =    3'b011;  // round to +inf
    localparam INST_FRM_RMM =    3'b100;  // round to nearest max magnitude
    localparam INST_FRM_DYN =    3'b111;  // dynamic mode
    localparam INST_FRM_BITS =   3;

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_OP_BITS =    4;
    localparam INST_FMT_BITS =   2;

    // Float formats (RISC-V fmt encoding).
    localparam INST_FMT_S =      2'b00;
    localparam INST_FMT_D =      2'b01;
    localparam INST_FMT_H =      2'b10;
    // Integer side of a conversion: RISC-V rs2 width bit; signedness is in the opcode.
    localparam INST_FMT_W =      2'b00;
    localparam INST_FMT_L =      2'b10;

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_ALU_ADD =    4'b0000;
    //localparam INST_ALU_UNUSED=4'b0001;
    localparam INST_ALU_LUI =    4'b0010;
    localparam INST_ALU_AUIPC =  4'b0011;
    localparam INST_ALU_SLTU =   4'b0100;
    localparam INST_ALU_SLT =    4'b0101;
    //localparam INST_ALU_UNUSED=4'b0110;
    localparam INST_ALU_SUB =    4'b0111;
    localparam INST_ALU_SRL =    4'b1000;
    localparam INST_ALU_SRA =    4'b1001;
    localparam INST_ALU_CZEQ =   4'b1010;
    localparam INST_ALU_CZNE =   4'b1011;
    localparam INST_ALU_AND =    4'b1100;
    localparam INST_ALU_OR =     4'b1101;
    localparam INST_ALU_XOR =    4'b1110;
    localparam INST_ALU_SLL =    4'b1111;
    localparam INST_ALU_BITS =   4;

    localparam ALU_TYPE_BITS =   2;
    localparam ALU_TYPE_ARITH =  0;
    localparam ALU_TYPE_BRANCH = 1;
    localparam ALU_TYPE_MULDIV = 2;
    localparam ALU_TYPE_OTHER =  3;

    function automatic logic [1:0] inst_alu_class(input logic [INST_ALU_BITS-1:0] op);
        return op[3:2];
    endfunction

    function automatic logic inst_alu_signed(input logic [INST_ALU_BITS-1:0] op);
        return op[0];
    endfunction

    function automatic logic inst_alu_is_sub(input logic [INST_ALU_BITS-1:0] op);
        return op[1];
    endfunction

    function automatic logic inst_alu_is_czero(input logic [INST_ALU_BITS-1:0] op);
        return (op[3:1] == 3'b101);
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_BR_BEQ =     4'b0000;
    // An atomic's alignment check (VX_uop_amo): a store/AMO (AMOCHK) or load
    // (LRCHK) address-misaligned trap when an active lane's rs1 is not aligned
    // to the access size. It targets PC + 4, and its br_args.is_rvc bit says
    // the access is 8 bytes (an atomic is never compressed).
    localparam INST_BR_AMOCHK =  4'b0001;
    localparam INST_BR_LRCHK =   4'b0011;
    localparam INST_BR_BNE =     4'b0010;
    localparam INST_BR_BLTU =    4'b0100;
    localparam INST_BR_BGEU =    4'b0110;
    localparam INST_BR_BLT =     4'b0101;
    localparam INST_BR_BGE =     4'b0111;
    localparam INST_BR_JAL =     4'b1000;
    localparam INST_BR_JALR =    4'b1001;
    localparam INST_BR_ECALL =   4'b1010;
    localparam INST_BR_EBREAK =  4'b1011;
    localparam INST_BR_URET =    4'b1100;
    localparam INST_BR_SRET =    4'b1101;
    localparam INST_BR_MRET =    4'b1110;
    localparam INST_BR_ILLEGAL = 4'b1111;
    localparam INST_BR_BITS =    4;

    function automatic logic [1:0] inst_br_class(input logic [INST_BR_BITS-1:0] op);
        return {1'b0, ~op[3]};
    endfunction

    function automatic logic inst_br_is_neg(input logic [INST_BR_BITS-1:0] op);
        return op[1];
    endfunction

    function automatic logic inst_br_is_less(input logic [INST_BR_BITS-1:0] op);
        return op[2];
    endfunction

    function automatic logic inst_br_is_static(input logic [INST_BR_BITS-1:0] op);
        return op[3];
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    // Shuffle & Vote Extension

    localparam INST_VOTE_ALL =   2'b00;
    localparam INST_VOTE_ANY =   2'b01;
    localparam INST_VOTE_UNI =   2'b10;
    localparam INST_VOTE_BAL =   2'b11;

    localparam INST_SHFL_UP =    2'b00;
    localparam INST_SHFL_DOWN =  2'b01;
    localparam INST_SHFL_BFLY =  2'b10;
    localparam INST_SHFL_IDX =   2'b11;

    localparam INST_VOTE_BITS =  2;
    localparam INST_SHFL_BITS =  2;

    function automatic logic inst_is_shfl(input logic [INST_ALU_BITS-1:0] op, input logic [ALU_TYPE_BITS-1:0] xtype);
        return (xtype == ALU_TYPE_OTHER) && (op[3:2] == 2'b01);
    endfunction

    // SHFL reaches every lane of the warp. An ALU narrower than the warp gets
    // the warp in packets: when the warp is one SIMD slice, dispatch holds all
    // of it and the lane dispatch shuffles as it cuts the packets; otherwise
    // the ALU collects the packets first.
    localparam SHFL_AT_DISPATCH = (SIMD_COUNT == 1) && ALU_PARTIAL_BW;
    localparam SHFL_COLLECT     = (SIMD_COUNT != 1);

    typedef struct packed {
        logic                in_bounds;
        logic [NT_WIDTH-1:0] lane;
    } shfl_src_t;

    // A lane index wider than 6 bits would make the select operand's fields
    // overlap.
    `PACKAGE_ASSERT(NT_BITS <= 6)

    // The lane a thread's SHFL reads, by mode within the thread's segment, and
    // whether it is in bounds. sel packs {mask, cval, bval} at 6-bit strides.
    function automatic shfl_src_t shfl_src(input logic [NT_WIDTH-1:0] lane_id,
                                           input logic [INST_SHFL_BITS-1:0] op,
                                           input logic [`VX_CFG_XLEN-1:0] sel);
        logic [NT_WIDTH-1:0] bval, cval, mask, min_lane, max_lane, lane;
        logic [NT_WIDTH:0] lane_up, lane_down;
        logic in_bounds;
        bval = sel[0 +: NT_WIDTH];
        cval = sel[6 +: NT_WIDTH];
        mask = sel[12 +: NT_WIDTH];
        min_lane = lane_id & mask;
        max_lane = min_lane | (cval & ~mask);
        lane_up   = {1'b0, lane_id} - {1'b0, bval};
        lane_down = {1'b0, lane_id} + {1'b0, bval};
        case (op)
            INST_SHFL_UP: begin
                lane      = lane_up[NT_WIDTH-1:0];
                in_bounds = ($signed(lane_up) >= $signed({1'b0, min_lane}));
            end
            INST_SHFL_DOWN: begin
                lane      = lane_down[NT_WIDTH-1:0];
                in_bounds = (lane_down <= {1'b0, max_lane});
            end
            default: begin // INST_SHFL_BFLY, INST_SHFL_IDX
                lane      = (op == INST_SHFL_BFLY) ? (lane_id ^ bval) : (min_lane | (bval & ~mask));
                in_bounds = (lane <= max_lane);
            end
        endcase
        return {in_bounds, lane};
    endfunction

    // Warp-Level Lane Gather Extension
    localparam INST_WGATHER =    4'h8; // ALU_TYPE_OTHER, alu_op[3]=1

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_M_MUL =      3'b000;
    localparam INST_M_MULHU =    3'b001;
    localparam INST_M_MULH =     3'b010;
    localparam INST_M_MULHSU =   3'b011;
    localparam INST_M_DIV =      3'b100;
    localparam INST_M_DIVU =     3'b101;
    localparam INST_M_REM =      3'b110;
    localparam INST_M_REMU =     3'b111;
    localparam INST_M_BITS =     3;

    function automatic logic inst_m_signed(input logic [INST_M_BITS-1:0] op);
        return (~op[0]);
    endfunction

    function automatic logic inst_m_is_mulx(input logic [INST_M_BITS-1:0] op);
        return (~op[2]);
    endfunction

    function automatic logic inst_m_is_mulh(input logic [INST_M_BITS-1:0] op);
        return (op[1:0] != 0);
    endfunction

    function automatic logic inst_m_signed_a(input logic [INST_M_BITS-1:0] op);
        return (op[1:0] != 1);
    endfunction

    function automatic logic inst_m_is_rem(input logic [INST_M_BITS-1:0] op);
        return op[1];
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    localparam LSU_FMT_B =       3'b000;
    localparam LSU_FMT_H =       3'b001;
    localparam LSU_FMT_W =       3'b010;
    localparam LSU_FMT_D =       3'b011;
    localparam LSU_FMT_BU =      3'b100;
    localparam LSU_FMT_HU =      3'b101;
    localparam LSU_FMT_WU =      3'b110;

    localparam INST_LSU_LB =     4'b0000;
    localparam INST_LSU_LH =     4'b0001;
    localparam INST_LSU_LW =     4'b0010;
    localparam INST_LSU_LD =     4'b0011; // new for RV64I LD
    localparam INST_LSU_LBU =    4'b0100;
    localparam INST_LSU_LHU =    4'b0101;
    localparam INST_LSU_LWU =    4'b0110; // new for RV64I LWU
    localparam INST_LSU_SB =     4'b1000;
    localparam INST_LSU_SH =     4'b1001;
    localparam INST_LSU_SW =     4'b1010;
    localparam INST_LSU_SD =     4'b1011; // new for RV64I SD
    localparam INST_LSU_FENCE =  4'b1111;
    localparam INST_LSU_BITS =   4;

    localparam INST_FENCE_BITS = 1;
    localparam INST_FENCE_D =    1'h0;
    localparam INST_FENCE_I =    1'h1;

    function automatic logic [2:0] inst_lsu_fmt(input logic [INST_LSU_BITS-1:0] op);
        return op[2:0];
    endfunction

    function automatic logic [1:0] inst_lsu_wsize(input logic [INST_LSU_BITS-1:0] op);
        return op[1:0];
    endfunction

    function automatic logic inst_lsu_is_fence(input logic [INST_LSU_BITS-1:0] op);
        return (op[3:1] == 3'b111);
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_FPU_ADD =    4'b0000; // SUB=op_mod
    localparam INST_FPU_MUL =    4'b0001;
    localparam INST_FPU_MADD =   4'b0010; // MSUB=op_mod
    localparam INST_FPU_NMADD =  4'b0011; // NMSUB=op_mod
    localparam INST_FPU_DIV =    4'b0100;
    localparam INST_FPU_SQRT =   4'b0101;
    localparam INST_FPU_F2I =    4'b1000; // src_fmt: float, dst_fmt: integer
    localparam INST_FPU_F2U =    4'b1001; // src_fmt: float, dst_fmt: integer
    localparam INST_FPU_I2F =    4'b1010; // src_fmt: integer, dst_fmt: float
    localparam INST_FPU_U2F =    4'b1011; // src_fmt: integer, dst_fmt: float
    localparam INST_FPU_CMP =    4'b1100; // frm: LE=0, LT=1, EQ=2
    localparam INST_FPU_F2F =    4'b1101; // src_fmt: float, dst_fmt: float
    localparam INST_FPU_MISC =   4'b1110; // frm: SGNJ=0, SGNJN=1, SGNJX=2, CLASS=3, MVXW=4, MVWX=5, FMIN=6, FMAX=7
    localparam INST_FPU_BITS =   4;

    function automatic logic inst_fpu_is_class(input logic [INST_FPU_BITS-1:0] op, input logic [INST_FRM_BITS-1:0] frm);
        return (op == INST_FPU_MISC && frm == 3);
    endfunction

    function automatic logic inst_fpu_is_mvxw(input logic [INST_FPU_BITS-1:0] op, input logic [INST_FRM_BITS-1:0] frm);
        return (op == INST_FPU_MISC && frm == 4);
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    localparam INST_SFU_TMC =    4'h0;
    localparam INST_SFU_WSPAWN = 4'h1;
    localparam INST_SFU_SPLIT =  4'h2;
    localparam INST_SFU_JOIN =   4'h3;
    localparam INST_SFU_BAR =    4'h4;
    localparam INST_SFU_PRED =   4'h5;
    localparam INST_SFU_CSRRW =  4'h6;
    localparam INST_SFU_CSRRS =  4'h7;
    localparam INST_SFU_CSRRC =  4'h8;
`ifdef VX_CFG_EXT_DXA_ENABLE
    localparam INST_SFU_DXA =    4'h9;
`endif
    localparam INST_SFU_WSYNC =  4'hA;
`ifdef VX_CFG_EXT_TEX_ENABLE
    localparam INST_SFU_TEX =    4'hB;
`endif
`ifdef VX_CFG_EXT_OM_ENABLE
    localparam INST_SFU_OM =     4'hC;
`endif
`ifdef VX_CFG_EXT_RASTER_ENABLE
    localparam INST_SFU_RASTER = 4'hD;
`endif
`ifdef EXT_GFX_ANY_ENABLE
    localparam INST_SFU_RTUW =   4'hE;  // RTU hit window (GETW/GETWF) + trace ops
`endif
`ifdef VX_CFG_EXT_TFU_ENABLE
    localparam INST_SFU_TFU =    4'hF;
`endif
    localparam INST_SFU_BITS =   4;

    function automatic logic [3:0] inst_sfu_csr(input logic [2:0] funct3);
        return (4'h6 + 4'(funct3[1:0]) - 4'h1);
    endfunction

    function automatic logic inst_sfu_is_wctl(input logic [INST_SFU_BITS-1:0] op);
        return (op == INST_SFU_TMC)
            || (op == INST_SFU_WSPAWN)
            || (op == INST_SFU_SPLIT)
            || (op == INST_SFU_JOIN)
            || (op == INST_SFU_BAR)
            || (op == INST_SFU_PRED)
            || (op == INST_SFU_WSYNC)
        `ifdef VX_CFG_EXT_RASTER_ENABLE
            || (op == INST_SFU_RASTER)
        `endif
            ;
    endfunction

    function automatic logic inst_sfu_is_csr(input logic [INST_SFU_BITS-1:0] op);
        return (op >= 6 && op <= 8);
    endfunction

`ifdef VX_CFG_EXT_TFU_ENABLE
    localparam INST_TFU_RCP =   3'h0;
    localparam INST_TFU_RSQRT = 3'h1;
    localparam INST_TFU_EX2 =   3'h2;
    localparam INST_TFU_LG2 =   3'h3;
    localparam INST_TFU_SINPI = 3'h4;
    localparam INST_TFU_COSPI = 3'h5;
    localparam INST_TFU_TANH =  3'h6;
    localparam INST_TFU_BITS =  3;
`endif

    // The value a CSR instruction writes: CSRRW replaces, CSRRS sets and
    // CSRRC clears the source bits of the current value.
    function automatic logic [`VX_CFG_XLEN-1:0] csr_rmw(
        input logic [INST_SFU_BITS-1:0] op,
        input logic [`VX_CFG_XLEN-1:0]  value,
        input logic [`VX_CFG_XLEN-1:0]  src
    );
        case (op)
            INST_SFU_CSRRW: csr_rmw = src;
            INST_SFU_CSRRS: csr_rmw = value | src;
            default:        csr_rmw = value & ~src; // INST_SFU_CSRRC
        endcase
    endfunction

    /////////////////////////////// Issue parameters //////////////////////////

    localparam ISSUE_ISW_BITS = `CLOG2(`VX_CFG_ISSUE_WIDTH);
    localparam ISSUE_ISW_SIZEW = `CLOG2(`VX_CFG_ISSUE_WIDTH + 1);
    localparam ISSUE_ISW_W = `UP(ISSUE_ISW_BITS);
    localparam PER_ISSUE_WARPS = `VX_CFG_NUM_WARPS / `VX_CFG_ISSUE_WIDTH;
    localparam ISSUE_WIS_BITS = `CLOG2(PER_ISSUE_WARPS);
    localparam ISSUE_WIS_W = `UP(ISSUE_WIS_BITS);

    // Per-warp machine-mode trap CSRs, held by the warp schedulers: the return
    // PC, the cause and the mstatus interrupt-enable stack and FS, which
    // concurrent traps and FP code in different warps need. Every warp runs
    // the same trap handler, so mtvec is one per core, held by the core
    // scheduler.
    localparam NUM_TRAP_CSRS    = 3;
    localparam TRAP_CSR_MEPC    = 0;
    localparam TRAP_CSR_MCAUSE  = 1;
    localparam TRAP_CSR_MSTATUS = 2;
    // mcause holds only the exception codes the core raises.
    localparam TRAP_CAUSE_BITS = 4;

    localparam DISPATCH_QSIZE = `VX_CFG_DISPATCH_QUEUE_SIZE;
    // the ALU's and the FPU's dispatch credits, which may exceed their queue depth
    localparam DISPATCH_ALU_CREDITS = `VX_CFG_DISPATCH_ALU_CREDITS;
    localparam DISPATCH_FPU_CREDITS = `VX_CFG_DISPATCH_FPU_CREDITS;
    `PACKAGE_ASSERT(DISPATCH_ALU_CREDITS >= DISPATCH_QSIZE)
    `PACKAGE_ASSERT(!`VX_CFG_EXT_F_ENABLED || (DISPATCH_FPU_CREDITS >= DISPATCH_QSIZE))

    localparam PER_OPC_WARPS = `CDIV(PER_ISSUE_WARPS, `VX_CFG_NUM_OPCS);
    localparam PER_OPC_NW_BITS = `CLOG2(PER_OPC_WARPS);
    localparam PER_OPC_NW_W = `UP(PER_OPC_NW_BITS);

    function automatic logic [NW_WIDTH-1:0] wis_to_wid(
        input logic [ISSUE_WIS_W-1:0] wis,
        input logic [ISSUE_ISW_W-1:0] isw
    );
        if (ISSUE_WIS_BITS == 0) begin
            wis_to_wid = NW_WIDTH'(isw);
        end else if (ISSUE_ISW_BITS == 0) begin
            wis_to_wid = NW_WIDTH'(wis);
        end else begin
            wis_to_wid = NW_WIDTH'({wis, isw});
        end
    endfunction

    function automatic logic [ISSUE_ISW_W-1:0] wid_to_isw(
        input logic [NW_WIDTH-1:0] wid
    );
        if (ISSUE_ISW_BITS != 0) begin
            wid_to_isw = wid[ISSUE_ISW_W-1:0];
        end else begin
            wid_to_isw = 0;
        end
    endfunction

    function automatic logic [ISSUE_WIS_W-1:0] wid_to_wis(
        input logic [NW_WIDTH-1:0] wid
    );
        if (ISSUE_WIS_BITS != 0) begin
            wid_to_wis = ISSUE_WIS_W'(wid >> ISSUE_ISW_BITS);
        end else begin
            wid_to_wis = 0;
        end
    endfunction

    // Frontend slice f schedules and fetches the warps with wid mod FETCH_WIDTH == f,
    // naming them by their local id wfs = wid / FETCH_WIDTH.
    localparam FETCH_FSW_BITS  = `CLOG2(`VX_CFG_FETCH_WIDTH);
    localparam FETCH_FSW_W     = `UP(FETCH_FSW_BITS);
    localparam PER_FETCH_WARPS = `VX_CFG_NUM_WARPS / `VX_CFG_FETCH_WIDTH;
    localparam FETCH_WFS_BITS  = `CLOG2(PER_FETCH_WARPS);
    localparam FETCH_WFS_W     = `UP(FETCH_WFS_BITS);

    function automatic logic [NW_WIDTH-1:0] wfs_to_wid(
        input logic [FETCH_WFS_W-1:0] wfs,
        input logic [FETCH_FSW_W-1:0] fsw
    );
        if (FETCH_WFS_BITS == 0) begin
            wfs_to_wid = NW_WIDTH'(fsw);
        end else if (FETCH_FSW_BITS == 0) begin
            wfs_to_wid = NW_WIDTH'(wfs);
        end else begin
            wfs_to_wid = NW_WIDTH'({wfs, fsw});
        end
    endfunction

    function automatic logic [FETCH_FSW_W-1:0] wid_to_fsw(
        input logic [NW_WIDTH-1:0] wid
    );
        if (FETCH_FSW_BITS != 0) begin
            wid_to_fsw = wid[FETCH_FSW_W-1:0];
        end else begin
            wid_to_fsw = 0;
        end
    endfunction

    // FU block ports per frontend slice: a unit with B blocks serves warps with
    // wid mod B == b, so B >= FETCH_WIDTH gives each frontend slice B / FETCH_WIDTH
    // blocks and B < FETCH_WIDTH shares each block among FETCH_WIDTH / B slices.
    localparam FETCH_ALU_PORTS = (`VX_CFG_NUM_ALU_BLOCKS > `VX_CFG_FETCH_WIDTH) ? (`VX_CFG_NUM_ALU_BLOCKS / `VX_CFG_FETCH_WIDTH) : 1;
    localparam FETCH_SFU_PORTS = (`VX_CFG_NUM_SFU_BLOCKS > `VX_CFG_FETCH_WIDTH) ? (`VX_CFG_NUM_SFU_BLOCKS / `VX_CFG_FETCH_WIDTH) : 1;

    function automatic logic [FETCH_WFS_W-1:0] wid_to_wfs(
        input logic [NW_WIDTH-1:0] wid
    );
        if (FETCH_WFS_BITS != 0) begin
            wid_to_wfs = FETCH_WFS_W'(wid >> FETCH_FSW_BITS);
        end else begin
            wid_to_wfs = 0;
        end
    endfunction

    // A unit with B blocks serves, in block b, exactly the warps with wid mod B == b
    // (lane dispatch maps issue slot {batch, block} and isw = wid mod ISSUE_WIDTH),
    // so a block's warp state is indexed by the remaining high wid bits.
    localparam SFU_BLOCK_BITS  = `CLOG2(`VX_CFG_NUM_SFU_BLOCKS);
    localparam SFU_BLOCK_W     = `UP(SFU_BLOCK_BITS);
    localparam SFU_BLOCK_WARPS = `VX_CFG_NUM_WARPS / `VX_CFG_NUM_SFU_BLOCKS;
    localparam SFU_BLOCK_NW_BITS = `CLOG2(SFU_BLOCK_WARPS);
    localparam SFU_BLOCK_NW_W  = `UP(SFU_BLOCK_NW_BITS);

    // Data-path drain status bits a core hands its warp-control units, two
    // per LSU block (at [2*b +: 2]): none of the requests the fence waits on
    // is at the core's dcache ports, and the path past them holds none (the
    // core's whole path, where it is fenced, and the block's stores in the
    // dcache's request stages). A barrier reads its own warp's blocks only.
    localparam MMU_EMPTY_W = 2 * `VX_CFG_NUM_LSU_BLOCKS;

    function automatic logic [SFU_BLOCK_W-1:0] wid_to_sfu_block(
        input logic [NW_WIDTH-1:0] wid
    );
        if (SFU_BLOCK_BITS != 0) begin
            wid_to_sfu_block = wid[SFU_BLOCK_W-1:0];
        end else begin
            wid_to_sfu_block = 0;
        end
    endfunction

    function automatic logic [SFU_BLOCK_NW_W-1:0] wid_to_sfu_local(
        input logic [NW_WIDTH-1:0] wid
    );
        if (SFU_BLOCK_NW_BITS != 0) begin
            wid_to_sfu_local = SFU_BLOCK_NW_W'(wid >> SFU_BLOCK_BITS);
        end else begin
            wid_to_sfu_local = 0;
        end
    endfunction

    function automatic logic [NW_WIDTH-1:0] sfu_local_to_wid(
        input logic [SFU_BLOCK_NW_W-1:0] lid,
        input logic [SFU_BLOCK_W-1:0]    block
    );
        if (SFU_BLOCK_NW_BITS == 0) begin
            sfu_local_to_wid = NW_WIDTH'(block);
        end else if (SFU_BLOCK_BITS == 0) begin
            sfu_local_to_wid = NW_WIDTH'(lid);
        end else begin
            sfu_local_to_wid = NW_WIDTH'({lid, block});
        end
    endfunction

    // The core structure follows from the widths. When every execution unit has
    // one block per issue slice, the back end is ISSUE_WIDTH backend slices
    // (VX_backend_slice: issue, execute, commit); otherwise it is stage-sliced.
    // When the fetch width matches too, each backend slice and its frontend slice
    // form one compute slice (VX_compute_slice), with no frontend crossbar.
    localparam BACKEND_SLICES = (`VX_CFG_NUM_ALU_BLOCKS == `VX_CFG_ISSUE_WIDTH)
                             && (`VX_CFG_NUM_LSU_BLOCKS == `VX_CFG_ISSUE_WIDTH)
                             && (`VX_CFG_NUM_SFU_BLOCKS == `VX_CFG_ISSUE_WIDTH)
                             && (!`VX_CFG_EXT_F_ENABLED || (`VX_CFG_NUM_FPU_BLOCKS == `VX_CFG_ISSUE_WIDTH))
                             && (!`VX_CFG_EXT_TCU_ENABLED || (`VX_CFG_NUM_TCU_BLOCKS == `VX_CFG_ISSUE_WIDTH));
    localparam COMPUTE_SLICES = BACKEND_SLICES && (`VX_CFG_FETCH_WIDTH == `VX_CFG_ISSUE_WIDTH);
    // A compute slice whose warp-control requests are arbitrated with other
    // slices' retires its own warps when its exit request is granted. With a
    // sole requester, the core retires them from its registered request.
    localparam SLICE_RETIRE = COMPUTE_SLICES && (`VX_CFG_NUM_SFU_BLOCKS > 1);

    ///////////////////////////// MATRIX FRAGMENTS ////////////////////////////

    // A warp's matrix tile holds 8 words per lane for each operand and is
    // computed in blocks of one word per lane; tile and block split their
    // capacity over M and N, M taking the larger half of an odd power of two.
    localparam MTX_NT           = `VX_CFG_NUM_THREADS;
    localparam MTX_NR           = 8;

    localparam MTX_TILE_CAP     = MTX_NT * MTX_NR;
    localparam MTX_LG_TILE_CAP  = $clog2(MTX_TILE_CAP);
    localparam MTX_TILE_EN      = MTX_LG_TILE_CAP / 2;
    localparam MTX_TILE_EM      = MTX_LG_TILE_CAP - MTX_TILE_EN;
    localparam MTX_TILE_M       = 1 << MTX_TILE_EM;
    localparam MTX_TILE_N       = 1 << MTX_TILE_EN;
    localparam MTX_TILE_K       = MTX_TILE_CAP / ((MTX_TILE_M > MTX_TILE_N) ? MTX_TILE_M : MTX_TILE_N);

    localparam MTX_BLOCK_CAP    = MTX_NT;
    localparam MTX_LG_BLOCK_CAP = $clog2(MTX_BLOCK_CAP);
    localparam MTX_BLOCK_EN     = MTX_LG_BLOCK_CAP / 2;
    localparam MTX_BLOCK_EM     = MTX_LG_BLOCK_CAP - MTX_BLOCK_EN;
    localparam MTX_TC_M         = 1 << MTX_BLOCK_EM;
    localparam MTX_TC_N         = 1 << MTX_BLOCK_EN;
    localparam MTX_TC_K         = MTX_BLOCK_CAP / ((MTX_TC_M > MTX_TC_N) ? MTX_TC_M : MTX_TC_N);

    localparam MTX_M_STEPS      = MTX_TILE_M / MTX_TC_M;
    localparam MTX_N_STEPS      = MTX_TILE_N / MTX_TC_N;
    localparam MTX_K_STEPS      = MTX_TILE_K / MTX_TC_K;
    localparam MTX_B_SUB_BLOCKS = MTX_BLOCK_CAP / (MTX_TC_K * MTX_TC_N);
    localparam MTX_NRB          = (MTX_TILE_N * MTX_TILE_K) / MTX_NT;
    localparam MTX_SYM_SPARSE   = (MTX_BLOCK_EM == MTX_BLOCK_EN);

    localparam MTX_LG_M         = $clog2(MTX_M_STEPS);
    localparam MTX_LG_N         = $clog2(MTX_N_STEPS);
    localparam MTX_LG_K         = $clog2(MTX_K_STEPS);
    localparam MTX_LG_B_SB      = $clog2(MTX_B_SUB_BLOCKS);

    // Matrix fragment load/store (vx_ldm/vx_stm) shapes, imm[2:0]; imm[11:3]
    // is a byte offset, so the K tiles of an unrolled loop, 8 bytes apart at
    // the narrowest (a sparse A at NT=2 and 4), fold into it.
    // Uop e moves element e of the fragment, column by column, between
    // its register and x[rs1 | grp] + (imm[11:3] | col).
    localparam MTX_LDM_IDX_A    = 3'd0; // A, row-major
    localparam MTX_LDM_IDX_A_SP = 3'd1; // sparse A, row-major
    localparam MTX_LDM_IDX_B    = 3'd2; // B, col-major
    localparam MTX_LDM_IDX_B_SP = 3'd3; // symmetric sparse B, col-major
    localparam MTX_LDM_IDX_C    = 3'd4; // C, row-major
    localparam MTX_LDM_IDX_WG_C = 3'd5; // warp-group C, row-major, one 8-register chunk

    // Byte strides between the words a lane holds along a fragment row
    localparam MTX_LDM_LG_CS_K  = $clog2(MTX_TC_K * 4);
    localparam MTX_LDM_LG_CS_N  = $clog2(MTX_TC_N * 4);
    localparam MTX_LDM_LG_K_SP  = (MTX_LG_K > 0) ? (MTX_LG_K - 1) : 0;
    localparam MTX_LDM_COL_W    = MTX_LDM_LG_CS_K + 4;

    localparam MTX_LDM_LG_B_ROWS = MTX_LG_N - MTX_LG_B_SB;

    typedef struct packed {
        logic [1:0]           grp;
        logic [MTX_LDM_COL_W-1:0] col;
        logic [2:0]           reg_off;
    } mtx_ldm_uop_t;

    // At XLEN 64 a dense MMA fragment register holds two 32-bit words (word 0
    // in bits 31:0), so a fragment takes half the registers. Where a B
    // register holds two B sub-blocks (NT 2, 8, 32) a WMMA pairs its two words
    // along K, elsewhere and for the MX formats along M; a WGMMA pairs along M.
    // Sparse fragments keep one word a register.
    localparam MTX_PACKED   = (`VX_CFG_XLEN == 64);
    localparam MTX_KPAIR_OK = (MTX_LG_B_SB == 1);
    localparam MTX_LG_MP    = (MTX_LG_M > 0) ? (MTX_LG_M - 1) : 0;
    localparam MTX_LDM_IDX_AM = 3'd6; // packed, two B sub-blocks: M-paired A (MX formats)
    localparam MTX_LDM_IDX_BM = 3'd7; // packed, two B sub-blocks: M-paired B (MX formats)

    function automatic logic mtx_ldm_valid(input logic [2:0] idx);
        case (idx)
            MTX_LDM_IDX_A,
            MTX_LDM_IDX_A_SP,
            MTX_LDM_IDX_B,
            MTX_LDM_IDX_C,
            MTX_LDM_IDX_WG_C: return 1'b1;
            MTX_LDM_IDX_B_SP: return 1'(MTX_SYM_SPARSE);
            MTX_LDM_IDX_AM,
            MTX_LDM_IDX_BM:   return 1'(MTX_PACKED && MTX_KPAIR_OK);
            default:          return 1'b0;
        endcase
    endfunction

    function automatic int unsigned mtx_ldm_count(input logic [2:0] idx);
        case (idx)
            MTX_LDM_IDX_A_SP: return 4;
            MTX_LDM_IDX_B,
            MTX_LDM_IDX_B_SP: return MTX_NRB;
            default:      return 8;
        endcase
    endfunction

    function automatic logic mtx_ldm_is8(input logic [2:0] idx);
        return (mtx_ldm_count(idx) == 8);
    endfunction

    // Register offsets of the A, B and C fragments' elements at MMA step (m, n, k),
    // permuted so the three operands of a step never share a register bank.
    //   one B sub-block:   A={m[0],~m[hi],k}, B={n^k,~k}, C={m[0],~m[hi],XNOR(m[hi],n)}
    //   two B sub-blocks:  A={k[0],~m,m^k[hi]}, B={k[0],k[hi]^np,~np}, C={n[0],~m,n[hi]}
    //   asymmetric sparse: B={n[hi],~(n[0]^k),~k}, C={n[hi],m,~(m^n[0])}
    function automatic logic [2:0] mtx_ra_off(input logic [`UP(MTX_LG_M)-1:0] m,
                                              input logic [`UP(MTX_LG_K)-1:0] k);
        if (MTX_LG_B_SB == 0) begin
            return 3'({m[0], ~m[`UP(MTX_LG_M)-1], k[0]});
        end else begin
            return 3'({k[0], ~m[0], m[0] ^ k[`UP(MTX_LG_K)-1]});
        end
    endfunction

    function automatic logic [2:0] mtx_rb_off(input logic [`UP(MTX_LG_N)-1:0] n,
                                              input logic [`UP(MTX_LG_K)-1:0] k);
        if (MTX_LG_B_SB == 0) begin
            return 3'({n[0] ^ k[0], ~k[0]});
        end else begin
            return 3'({k[0], k[`UP(MTX_LG_K)-1] ^ n[`UP(MTX_LG_N)-1], ~n[`UP(MTX_LG_N)-1]});
        end
    endfunction

    function automatic logic [2:0] mtx_rc_off(input logic [`UP(MTX_LG_M)-1:0] m,
                                              input logic [`UP(MTX_LG_N)-1:0] n);
        if (MTX_LG_B_SB == 0) begin
            return 3'({m[0], ~m[`UP(MTX_LG_M)-1], ~(m[`UP(MTX_LG_M)-1] ^ n[0])});
        end else begin
            return 3'({n[0], ~m[0], n[`UP(MTX_LG_N)-1]});
        end
    endfunction

    function automatic logic [2:0] mtx_rb_off_sp(input logic [`UP(MTX_LG_N)-1:0] n,
                                                 input logic [`UP(MTX_LG_K)-1:0] k);
        return 3'({n[`UP(MTX_LG_N)-1], ~(n[0] ^ k[0]), ~k[0]});
    endfunction

    function automatic logic [2:0] mtx_rc_off_sp(input logic [`UP(MTX_LG_M)-1:0] m,
                                                 input logic [`UP(MTX_LG_N)-1:0] n);
        return 3'({n[`UP(MTX_LG_N)-1], m[0], ~(m[0] ^ n[0])});
    endfunction

    // Uop e moves the element at row group grp and column col of the fragment,
    // column by column, the order the MMA's K-outer steps read them, so its
    // first steps find their operands loaded first; its register is the
    // forward permutation above. mtx_ldm_reg checks the register at elaboration.
    function automatic mtx_ldm_uop_t mtx_ldm_uop(input logic [2:0] idx, input logic [2:0] e);
        mtx_ldm_uop_t u;
        logic [2:0] m, n, k;
        u = '0;
        case (idx)
            MTX_LDM_IDX_A: begin
                m = e & 3'((1 << MTX_LG_M) - 1);
                k = 3'(e >> MTX_LG_M);
                u.grp = 2'(m);
                u.col = MTX_LDM_COL_W'(k) << MTX_LDM_LG_CS_K;
                u.reg_off = mtx_ra_off(`UP(MTX_LG_M)'(m), `UP(MTX_LG_K)'(k));
            end
            // registers in element order {m, k} over half the K steps
            MTX_LDM_IDX_A_SP: begin
                m = e & 3'((1 << MTX_LG_M) - 1);
                k = 3'(e >> MTX_LG_M);
                u.grp = 2'(m);
                u.col = MTX_LDM_COL_W'(k) << MTX_LDM_LG_CS_K;
                u.reg_off = 3'((m << MTX_LDM_LG_K_SP) | k);
            end
            // a col-major B row is one of its columns (a pair with two sub-blocks)
            MTX_LDM_IDX_B: begin
                n = e & 3'((1 << MTX_LDM_LG_B_ROWS) - 1);
                k = 3'(e >> MTX_LDM_LG_B_ROWS);
                u.grp = 2'(n);
                u.col = MTX_LDM_COL_W'(k) << MTX_LDM_LG_CS_K;
                u.reg_off = mtx_rb_off(`UP(MTX_LG_N)'(n << MTX_LG_B_SB), `UP(MTX_LG_K)'(k));
            end
            // symmetric sparse: one row per register
            MTX_LDM_IDX_B_SP: begin
                u.grp = 2'(e);
                u.reg_off = e;
            end
            MTX_LDM_IDX_C: begin
                m = e & 3'((1 << MTX_LG_M) - 1);
                n = 3'(e >> MTX_LG_M);
                u.grp = 2'(m);
                u.col = MTX_LDM_COL_W'(n) << MTX_LDM_LG_CS_N;
                u.reg_off = mtx_rc_off(`UP(MTX_LG_M)'(m), `UP(MTX_LG_N)'(n));
            end
            // n-major registers {n, m}, two row groups
            default: begin
                u.grp = 2'(e[0]);
                u.col = MTX_LDM_COL_W'(e[2:1]) << MTX_LDM_LG_CS_N;
                u.reg_off = e;
            end
        endcase
        return u;
    endfunction

    // The register uop e moves. A check at elaboration reads it through this
    // rather than mtx_ldm_uop(...).reg_off: Vivado does not resolve a member
    // of a function's result to a constant (Synth 8-279).
    function automatic logic [2:0] mtx_ldm_uop_reg(input logic [2:0] idx, input logic [2:0] e);
        mtx_ldm_uop_t u;
        u = mtx_ldm_uop(idx, e);
        return u.reg_off;
    endfunction

    // The register holding element (grp, col) of a fragment, through the forward
    // permutations; -1 when (grp, col) is not an element of the fragment.
    function automatic int mtx_ldm_reg(input logic [2:0] idx, input mtx_ldm_uop_t u);
        int unsigned g, c, ck, cn;
        g  = int'(u.grp);
        c  = int'(u.col);
        ck = c >> MTX_LDM_LG_CS_K;
        cn = c >> MTX_LDM_LG_CS_N;
        case (idx)
            MTX_LDM_IDX_A: begin
                if ((ck << MTX_LDM_LG_CS_K) != c || g >= MTX_M_STEPS || ck >= MTX_K_STEPS) begin
                    return -1;
                end
                return int'(mtx_ra_off(`UP(MTX_LG_M)'(g), `UP(MTX_LG_K)'(ck)));
            end
            MTX_LDM_IDX_A_SP: begin
                if ((ck << MTX_LDM_LG_CS_K) != c || g >= MTX_M_STEPS || ck >= (1 << MTX_LDM_LG_K_SP)) begin
                    return -1;
                end
                return int'((g << MTX_LDM_LG_K_SP) | ck);
            end
            MTX_LDM_IDX_B: begin
                if ((ck << MTX_LDM_LG_CS_K) != c || (g << MTX_LG_B_SB) >= `MAX(MTX_N_STEPS, 1 << MTX_LG_B_SB) || ck >= MTX_K_STEPS) begin
                    return -1;
                end
                return int'(mtx_rb_off(`UP(MTX_LG_N)'(g << MTX_LG_B_SB), `UP(MTX_LG_K)'(ck)));
            end
            MTX_LDM_IDX_B_SP: begin
                if (c != 0 || g >= MTX_NRB) begin
                    return -1;
                end
                return int'(g);
            end
            MTX_LDM_IDX_C: begin
                if ((cn << MTX_LDM_LG_CS_N) != c || g >= MTX_M_STEPS || cn >= MTX_N_STEPS) begin
                    return -1;
                end
                return int'(mtx_rc_off(`UP(MTX_LG_M)'(g), `UP(MTX_LG_N)'(cn)));
            end
            default: begin
                if ((cn << MTX_LDM_LG_CS_N) != c || g >= 2 || cn >= 4) begin
                    return -1;
                end
                return int'((cn << 1) | g);
            end
        endcase
    endfunction

    // Packed register offsets (XLEN 64), the operands of a packed MMA step:
    //   M pairing: A {m', k}, B {k', nb} (nb the B register's row), C per shape;
    //              word p of A and C is m-step 2m'+p, word q of B k-step 2k'+q.
    //   K pairing: A {m, k'}, B {n'} + k' + 1, C {m, n' ^ m}; word q of A and B
    //              is k-step 2k'+q, word s of C n-step 2n'+s.
    // An operation's three operands meet at most two in one of the four GPR
    // banks (A at 2 mod 4, B and C at 0 mod 4), and never with K pairing.
    function automatic logic [2:0] mtx_pa_off_m(input logic [1:0] mp, input logic [1:0] k);
        return 3'((3'(mp) << MTX_LG_K) + 3'(k));
    endfunction

    function automatic logic [2:0] mtx_pb_off_m(input logic [1:0] nb, input logic [1:0] kp);
        return 3'(3'(nb) + (3'(kp) << MTX_LDM_LG_B_ROWS));
    endfunction

    function automatic logic [2:0] mtx_pc_off_m(input logic [1:0] mp, input logic [1:0] n);
        if (MTX_KPAIR_OK) begin
            return 3'(n); // the warp-group C chunk's layout, so one shape moves both
        end else begin
            return 3'({mp[0], ~(mp[0] ^ n[0])});
        end
    endfunction

    function automatic logic [2:0] mtx_pa_off_k(input logic [1:0] m, input logic [1:0] kp);
        return 3'((3'(m) << (MTX_LG_K - 1)) + 3'(kp));
    endfunction

    function automatic logic [2:0] mtx_pb_off_k(input logic [1:0] np, input logic [1:0] kp);
        return 3'(2'((2'(np) << (MTX_LG_K - 1)) + 2'(kp) + 2'd1));
    endfunction

    function automatic logic [2:0] mtx_pc_off_k(input logic [1:0] m, input logic [1:0] np);
        return 3'({m[0], np[0] ^ m[0]});
    endfunction

    // A packed fragment's vx_ldm/vx_stm uop (XLEN 64). A K-paired register
    // (B at every NT; A and C with two B sub-blocks), whose two words the
    // library's interleave puts side by side, moves whole (`dw`: LD/SD); every
    // other packed register moves one word a uop (`part`: LW/SW of word
    // `word`, at the address the unpacked word had), all first words before
    // any second word. The sparse shapes move one word a register, as
    // unpacked (neither). Shape 6 with imm[3] (AMh) is the WGMMA RS-mode A
    // fragment, two k-steps; its byte offset is imm[11:4].
    typedef struct packed {
        logic                     dw;
        logic                     part;
        logic                     word;
        logic [1:0]               grp;
        logic [MTX_LDM_COL_W-1:0] col;
        logic [2:0]               reg_off;
    } mtx_ldm_puop_t;

    function automatic logic mtx_ldm_amh(input logic [3:0] imm);
        return 1'(MTX_PACKED && MTX_KPAIR_OK) && (imm[2:0] == MTX_LDM_IDX_AM) && imm[3];
    endfunction

    function automatic logic mtx_ldm_whole(input logic [2:0] idx);
        return 1'(MTX_PACKED) && ((idx == MTX_LDM_IDX_B)
            || (1'(MTX_KPAIR_OK) && ((idx == MTX_LDM_IDX_A) || (idx == MTX_LDM_IDX_C))));
    endfunction

    function automatic int unsigned mtx_ldm_count_pk(input logic amh, input logic [2:0] idx);
        int unsigned words;
        case (idx)
            MTX_LDM_IDX_A,
            MTX_LDM_IDX_AM:   words = amh ? (2 * MTX_M_STEPS) : (MTX_M_STEPS * MTX_K_STEPS);
            MTX_LDM_IDX_A_SP: words = 4;
            MTX_LDM_IDX_B,
            MTX_LDM_IDX_B_SP,
            MTX_LDM_IDX_BM:   words = MTX_NRB;
            default:          words = 8;
        endcase
        return mtx_ldm_whole(idx) ? (words / 2) : words;
    endfunction

    // The bytesel offset decode gives a fragment access: its uop count, with
    // bit 1 set (VX_uop_packld): {1, 8 uops} unpacked; {2 uops, 1, 8 uops}
    // packed.
    function automatic logic [XLENB_W-1:0] mtx_ldm_cnt_sel(input logic amh, input logic [2:0] idx);
        if (MTX_PACKED) begin
            return XLENB_W'({mtx_ldm_count_pk(amh, idx) == 2, 1'b1, mtx_ldm_count_pk(amh, idx) == 8});
        end else begin
            return XLENB_W'({1'b1, mtx_ldm_is8(idx)});
        end
    endfunction

    function automatic mtx_ldm_puop_t mtx_ldm_uop_pk(input logic amh, input logic [2:0] idx, input logic [2:0] e);
        mtx_ldm_puop_t u;
        mtx_ldm_uop_t v;
        logic [2:0] i, ha;
        logic w;
        u = '0;
        if (idx == MTX_LDM_IDX_A_SP || idx == MTX_LDM_IDX_B_SP) begin
            v = mtx_ldm_uop(idx, e);
            u.grp     = v.grp;
            u.col     = v.col;
            u.reg_off = v.reg_off;
        end else if (mtx_ldm_whole(idx)) begin
            u.dw = 1'b1;
            case (idx)
                // e = {k', m}
                MTX_LDM_IDX_A: begin
                    i  = e & 3'((1 << MTX_LG_M) - 1);
                    ha = 3'(e >> MTX_LG_M);
                    u.grp     = 2'(i);
                    u.col     = MTX_LDM_COL_W'(ha) << (MTX_LDM_LG_CS_K + 1);
                    u.reg_off = mtx_pa_off_k(2'(i), 2'(ha));
                end
                // e = {k', n}, n the register's row of B
                MTX_LDM_IDX_B: begin
                    i  = e & 3'((1 << MTX_LDM_LG_B_ROWS) - 1);
                    ha = 3'(e >> MTX_LDM_LG_B_ROWS);
                    u.grp     = 2'(i);
                    u.col     = MTX_LDM_COL_W'(ha) << (MTX_LDM_LG_CS_K + 1);
                    u.reg_off = MTX_KPAIR_OK ? mtx_pb_off_k(2'(i), 2'(ha)) : mtx_pb_off_m(2'(i), 2'(ha));
                end
                // C, e = {n', m}
                default: begin
                    i  = e & 3'((1 << MTX_LG_M) - 1);
                    ha = 3'(e >> MTX_LG_M);
                    u.grp     = 2'(i);
                    u.col     = MTX_LDM_COL_W'(ha) << (MTX_LDM_LG_CS_N + 1);
                    u.reg_off = mtx_pc_off_k(2'(i), 2'(ha));
                end
            endcase
        end else begin
            // word w = e / (count / 2), then i = e % (count / 2)
            u.part = 1'b1;
            if (mtx_ldm_count_pk(amh, idx) == 8) begin
                w = e[2];
                i = {1'b0, e[1:0]};
            end else if (mtx_ldm_count_pk(amh, idx) == 4) begin
                w = e[1];
                i = {2'b0, e[0]};
            end else begin
                w = e[0];
                i = '0;
            end
            u.word = w;
            case (idx)
                // A: i = {k, m'}, m = 2m' + w; K interleaved but for shape 6
                MTX_LDM_IDX_A,
                MTX_LDM_IDX_AM: begin
                    ha = 3'(i >> MTX_LG_MP);
                    i  = i & 3'((1 << MTX_LG_MP) - 1);
                    u.grp     = 2'({i[0], w});
                    u.col     = (idx == MTX_LDM_IDX_A)
                              ? ((MTX_LDM_COL_W'(ha >> 1) << (MTX_LDM_LG_CS_K + 1)) | (MTX_LDM_COL_W'(ha[0]) << 2))
                              : (MTX_LDM_COL_W'(ha) << MTX_LDM_LG_CS_K);
                    u.reg_off = mtx_pa_off_m(2'(i), 2'(ha));
                end
                // BM: i = {k', n}, k = 2k' + w
                MTX_LDM_IDX_BM: begin
                    ha = 3'(i >> MTX_LDM_LG_B_ROWS);
                    i  = i & 3'((1 << MTX_LDM_LG_B_ROWS) - 1);
                    u.grp     = 2'(i);
                    u.col     = MTX_LDM_COL_W'({ha[1:0], w}) << MTX_LDM_LG_CS_K;
                    u.reg_off = mtx_pb_off_m(2'(i), 2'(ha));
                end
                // C: i = {n, m'}, m = 2m' + w
                MTX_LDM_IDX_C: begin
                    ha = 3'(i >> MTX_LG_MP);
                    i  = i & 3'((1 << MTX_LG_MP) - 1);
                    u.grp     = 2'({i[0], w});
                    u.col     = MTX_LDM_COL_W'(ha) << MTX_LDM_LG_CS_N;
                    u.reg_off = mtx_pc_off_m(2'(i), 2'(ha));
                end
                // warp-group C, i = n: register n holds rows 0 and 1
                default: begin
                    u.grp     = 2'(w);
                    u.col     = MTX_LDM_COL_W'(i) << MTX_LDM_LG_CS_N;
                    u.reg_off = i;
                end
            endcase
        end
        return u;
    endfunction

    /////////////////////////////// TENSOR UNIT ///////////////////////////////

`ifdef VX_CFG_EXT_TCU_ENABLE
    localparam INST_TCU_WMMA       = 4'h0;
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam INST_TCU_WGMMA      = 4'h1;
`endif
`ifdef VX_CFG_TCU_SPARSE_ENABLE
    localparam INST_TCU_WMMA_SP    = 4'h3;
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    localparam INST_TCU_WGMMA_SP   = 4'h4;
`endif
`endif
`ifdef TCU_META_ENABLE
    // TCU_LD — warp-level load into a metadata SRAM namespace.
    localparam INST_TCU_LD         = 4'h5;
`endif
`ifdef VX_CFG_TCU_WGMMA_ENABLE
    // WG_COMMIT: a barrier arrival once the warp's earlier WGMMAs have read their operands
    localparam INST_TCU_WG_COMMIT  = 4'h6;
`endif
`ifdef VX_CFG_TCU_UMMA_ENABLE
    // TMEM transfers (one uop per register), allocation and tcgen05-style ops.
    // op_args.tcu: fmt_s = register count - 1 (macro), fmt_d = register index
    // (uop), a_from_smem = the transfer shape (fragment, else one lane per
    // thread).
    localparam INST_TCU_TMEM_LD    = 4'h9;
    localparam INST_TCU_TMEM_ST    = 4'h7;
    localparam INST_TCU_TC_CP      = 4'h8;
    localparam INST_TCU_TMEM_ALLOC   = 4'hA;
    localparam INST_TCU_TMEM_DEALLOC = 4'hB;
    localparam INST_TCU_TC_MMA       = 4'hC;
    localparam INST_TCU_TC_COMMIT    = 4'hD;
`endif
    localparam INST_TCU_BITS = 4;
`endif

    ///////////////////////////////////////////////////////////////////////////

    typedef struct packed {
        logic [`VX_CFG_NUM_THREADS-1:0] tmask;
    } tmc_t;

    typedef struct packed {
        logic [`VX_CFG_NUM_WARPS-1:0]  wmask;
        logic [PC_BITS-1:0]     pc;
    } wspawn_t;

    typedef struct packed {
        logic                   is_dvg;
        logic [`VX_CFG_NUM_THREADS-1:0] then_tmask;
        logic [`VX_CFG_NUM_THREADS-1:0] else_tmask;
        logic [PC_BITS-1:0]     next_pc;
    } split_t;

    typedef struct packed {
        logic [`VX_CFG_NUM_THREADS-1:0] tmask;
        logic [DV_STACK_SIZEW-1:0] stack_ptr;
    } join_t;

    typedef struct packed {
        logic [NB_WIDTH-1:0]    id;
        logic                   is_event;
        logic                   is_global;
        logic                   is_arrive;
        logic                   is_sync;
        logic                   phase;
        logic [BAR_SIZE_W-1:0]  size_m1;
    `ifdef VX_BAR_ARRIVE_TX_ENABLE
        logic [BAR_LOCAL_W-1:0] arrive_m1; // an arriving expect_tx: the arrival count - 1
    `endif
    } barrier_t;

    // Core-wide warp-control requests (barrier, wspawn, warp exit, primitive
    // order wait/release), one per SFU block, served by VX_warp_shared_unit;
    // the primitive-order kinds are posted for VX_frag_order_unit, which
    // watches the requests the shared unit accepts.
`ifdef VX_CFG_EXT_RASTER_ENABLE
    localparam WSH_KIND_BITS = 3;
`else
    localparam WSH_KIND_BITS = 2;
`endif
    localparam WSH_BAR      = WSH_KIND_BITS'(0);
    localparam WSH_WSPAWN   = WSH_KIND_BITS'(1);
    localparam WSH_EXIT     = WSH_KIND_BITS'(2);
`ifdef VX_CFG_EXT_RASTER_ENABLE
    localparam WSH_FWAIT    = WSH_KIND_BITS'(3);
    localparam WSH_FRELEASE = WSH_KIND_BITS'(4);
`endif

    typedef struct packed {
        logic [WSH_KIND_BITS-1:0] kind;
        logic                   has_rsp;    // the requester waits for its completion
        logic [NW_WIDTH-1:0]    wid;
        barrier_t               bar;
        logic [BAR_ADDR_W-1:0]  bar_addr;
        wspawn_t                wspawn;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] mscratch;  // spawning warp's, inherited by the spawned warps
    } warp_shared_req_t;

    typedef struct packed {
        logic [NB_WIDTH-1:0] id;
        logic [CORE_ID_WIDTH-1:0] size_m1;
        logic [CORE_ID_WIDTH-1:0] core_id;
    } gbar_req_t;

    typedef struct packed {
        logic [NB_WIDTH-1:0] id;
    } gbar_rsp_t;

    typedef struct packed {
        logic [BAR_ADDR_W-1:0] addr;
        logic                  is_done;
        logic                  is_arrive; // an arrival, not a transaction event
        logic                  phase;     // arrival: the phase the program expects
        logic [BAR_SIZE_W-1:0] size_m1;   // arrival: participants - 1
    } txbar_t;

    typedef struct packed {
        logic                         rw;
        logic [VX_DCR_ADDR_WIDTH-1:0] addr;
        logic [VX_DCR_DATA_WIDTH-1:0] data;
    } dcr_req_t;

    typedef struct packed {
        logic [VX_DCR_DATA_WIDTH-1:0] data;
    } dcr_rsp_t;

    // Per-quad fragment stamp, delivered inside the launch (see VX_raster_launch)
    // and read back as the FRAG_* CSRs. Same layout as raster_stamp_t; spelled
    // from the VX_types macros because VX_raster_pkg is compiled after this one.
    // Each pixel of the quad carries its 4-bit sample coverage, and with early-Z
    // built, above the position the 4 samples of it that passed early-Z.
`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    localparam FRAG_ZMASK_BITS = 4 * 4;
`else
    localparam FRAG_ZMASK_BITS = 0;
`endif
    localparam FRAG_STAMP_BITS = FRAG_ZMASK_BITS + 2 * (`VX_RASTER_DIM_BITS - 1) + 4 * 4 + `VX_RASTER_PID_BITS;

    // A pixel quad occupies four adjacent lanes, so its four lanes share ONE
    // stamp: lane l holds slice (l & 3) of its quad's stamp and the CSR read
    // gathers the four back. Storing a full copy per lane would cost 4x the
    // width for the same bits.
    localparam FRAG_QUAD_LANES = 4;
    localparam FRAG_LANE_BITS  = FRAG_STAMP_BITS / FRAG_QUAD_LANES;

    // Width of the CTA descriptor's fields, computed arithmetically so the
    // assertion under the typedef pins the two together.
    localparam KMU_COMPUTE_BITS = 3*32                    // grid_dim
                                + 3*32                    // block_idx
                                + 3*(CTA_TID_WIDTH+1)     // block_dim
                                + (CTA_TID_WIDTH+1)       // block_size
                                + 3*CTA_TID_WIDTH         // warp_step
                                + (NW_WIDTH+1)            // cluster_size
                                + 1;                      // is_first_of_cluster

    // Every launch is a CTA: a GPGPU kernel's, a graphics frame's geometry stage,
    // or a degenerate one-warp CTA a launch master encodes itself (grid 1, block 0,
    // block_dim {n,1,1}, cluster 1).
    typedef struct packed {
        logic [2:0][31:0]              grid_dim;
        logic [2:0][31:0]              block_idx;
        logic [2:0][CTA_TID_WIDTH:0]   block_dim;
        logic [CTA_TID_WIDTH:0]        block_size;
        logic [2:0][CTA_TID_WIDTH-1:0] warp_step;
        logic [NW_WIDTH:0]             cluster_size;
        logic                          is_first_of_cluster;
    } kmu_compute_args_t;
    `PACKAGE_ASSERT($bits(kmu_compute_args_t) == KMU_COMPUTE_BITS)

    // Primitive-order merge footprint of a fragment warp (VX_frag_order): the
    // bounding box of its packed quads and an S x S-quad periodic occupancy
    // signature, S = 2^FRAG_SIG_LOG = 8. Two warps that share a pixel
    // share a quad, which lies in both boxes and sets the same signature bit, so
    // their footprints always overlap; disjoint footprints prove disjoint warps.
    // Defined in every build so VX_frag_order
    // elaborates on its own; only a RASTER build instantiates it.
    localparam FRAG_QPOS_BITS = `VX_RASTER_DIM_BITS - 1;
    localparam FRAG_SIG_LOG   = 3;
    localparam FRAG_SIG_DIM   = 1 << FRAG_SIG_LOG;
    localparam FRAG_SIG_BITS  = FRAG_SIG_DIM * FRAG_SIG_DIM;
    `PACKAGE_ASSERT(FRAG_SIG_BITS <= 64)

    typedef struct packed {
        logic [FRAG_SIG_BITS-1:0]  sig;
        logic [FRAG_QPOS_BITS-1:0] x0, x1, y0, y1;   // quad bounding box, inclusive
    } frag_fp_t;

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // A fragment launch carries one quad per four lanes; its header's block_dim.x
    // is the packed lane count, so its covered-quad count fits this field.
    localparam FRAG_QUADS          = `VX_CFG_NUM_THREADS / FRAG_QUAD_LANES;
    localparam KMU_FRAG_COUNT_BITS = `UP(`CLOG2(FRAG_QUADS + 1));

    // The footprint of a fragment launch: quad q's stamp is the four lane words
    // of lanes 4q..4q+3 (raster_stamp_t: {zmask, pos_x, pos_y, mask, pid}); only the
    // first `count` quads are packed -- the slots past them are padding whose
    // positions are stale.
    // The bounding box is one compare per pair of quads, all in parallel: a
    // packed quad is the minimum (maximum) when no other packed quad lies below
    // (above) it, ties going to the lower (higher) index so exactly one quad
    // wins, and a one-hot select takes its coordinate. One compare deep, not
    // log2 FRAG_QUADS compares in a row; no packed quad leaves the box zero.
    localparam FRAG_FP_N = `UP(FRAG_QUADS);
    function automatic frag_fp_t frag_footprint(
        input logic [`VX_CFG_NUM_THREADS-1:0][FRAG_LANE_BITS-1:0] stamps,
        input logic [KMU_FRAG_COUNT_BITS-1:0] count
    );
        frag_fp_t fp;
        logic [FRAG_STAMP_BITS-1:0] st;
        logic [FRAG_FP_N-1:0] qv;
        logic [FRAG_FP_N-1:0][FRAG_QPOS_BITS-1:0] qx, qy;
        logic [FRAG_FP_N-1:0][FRAG_FP_N-1:0] x_le, y_le;   // [i][j], i < j: quad i <= quad j
        logic [FRAG_FP_N-1:0] w_x0, w_x1, w_y0, w_y1;
        integer bit_idx;
        fp = '0;
        qv = '0; qx = '0; qy = '0; x_le = '0; y_le = '0;
        w_x0 = '0; w_x1 = '0; w_y0 = '0; w_y1 = '0;
        for (integer q = 0; q < FRAG_QUADS; ++q) begin
            for (integer k = 0; k < FRAG_QUAD_LANES; ++k) begin
                st[k * FRAG_LANE_BITS +: FRAG_LANE_BITS] = stamps[q * FRAG_QUAD_LANES + k];
            end
            qy[q] = st[`VX_RASTER_PID_BITS + 16 +: FRAG_QPOS_BITS];
            qx[q] = st[`VX_RASTER_PID_BITS + 16 + FRAG_QPOS_BITS +: FRAG_QPOS_BITS];
            qv[q] = (32'(q) < 32'(count));
            bit_idx = (32'(qy[q]) % FRAG_SIG_DIM) * FRAG_SIG_DIM + (32'(qx[q]) % FRAG_SIG_DIM);
            if (qv[q]) begin
                fp.sig[bit_idx] = 1'b1;
            end
        end
        for (integer i = 0; i < FRAG_QUADS; ++i) begin
            for (integer j = i + 1; j < FRAG_QUADS; ++j) begin
                x_le[i][j] = (qx[i] <= qx[j]);
                y_le[i][j] = (qy[i] <= qy[j]);
            end
        end
        for (integer i = 0; i < FRAG_QUADS; ++i) begin
            w_x0[i] = qv[i]; w_x1[i] = qv[i]; w_y0[i] = qv[i]; w_y1[i] = qv[i];
            for (integer j = 0; j < FRAG_QUADS; ++j) begin
                if (j > i) begin
                    w_x0[i] = w_x0[i] && (~qv[j] || x_le[i][j]);
                    w_x1[i] = w_x1[i] && (~qv[j] || ~x_le[i][j]);
                    w_y0[i] = w_y0[i] && (~qv[j] || y_le[i][j]);
                    w_y1[i] = w_y1[i] && (~qv[j] || ~y_le[i][j]);
                end else if (j < i) begin
                    w_x0[i] = w_x0[i] && (~qv[j] || ~x_le[j][i]);
                    w_x1[i] = w_x1[i] && (~qv[j] || x_le[j][i]);
                    w_y0[i] = w_y0[i] && (~qv[j] || ~y_le[j][i]);
                    w_y1[i] = w_y1[i] && (~qv[j] || y_le[j][i]);
                end
            end
        end
        for (integer i = 0; i < FRAG_QUADS; ++i) begin
            fp.x0 = fp.x0 | (qx[i] & {FRAG_QPOS_BITS{w_x0[i]}});
            fp.x1 = fp.x1 | (qx[i] & {FRAG_QPOS_BITS{w_x1[i]}});
            fp.y0 = fp.y0 | (qy[i] & {FRAG_QPOS_BITS{w_y0[i]}});
            fp.y1 = fp.y1 | (qy[i] & {FRAG_QPOS_BITS{w_y1[i]}});
        end
        return fp;
    endfunction
`endif

    // Launch context: the KMU numbers every launch, compute or draw.
    localparam KMU_CTX_ID_BITS = 8;

    // A launch that supplies its lanes' launch words (KMU_LANE_PAYLOAD_ENABLE):
    // its one warp's lanes start with these words in place of computed thread
    // indices. Its header sets has_lane_payload and is followed, inside the same
    // message, by one payload beat holding the words, KMU_LANE_PAYLOAD_BITS per
    // lane.
`ifdef KMU_LANE_PAYLOAD_ENABLE
    localparam KMU_LANE_PAYLOAD_BITS = `KMU_LANE_PAYLOAD_BITS;
`else
    localparam KMU_LANE_PAYLOAD_BITS = 0;
`endif
`ifdef VX_CFG_EXT_RASTER_ENABLE
    // A fragment launch's lane words are raster stamps.
    `PACKAGE_ASSERT(KMU_LANE_PAYLOAD_BITS == FRAG_LANE_BITS)
`endif

    typedef struct packed {
        logic [PC_BITS-1:0]                PC;
        logic [PC_BITS-1:0]                entry;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] param;
        logic [KMU_CTX_ID_BITS-1:0]        ctx_id;
        logic [`VX_CFG_LMEM_LOG_SIZE:0]    aligned_lmem_size;
        logic [`VX_CFG_NUM_WARPS-1:0]      lmem_slots; // see lmem_slots_fit (and the TMEM budget)
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        logic                              tmem;   // TMEM can further restrict CTA admission
    `endif
        logic [KMU_NUM_REGS_BITS-1:0]      num_regs;  // x registers per thread, 1..NUM_RV_REGS (kmu_num_regs)
        kmu_compute_args_t                 args;
    `ifdef KMU_LANE_PAYLOAD_ENABLE
        logic                              has_lane_payload;
    `endif
    } kmu_req_t;

    // The CTA slots whose LMEM partition fits, as a thermometer: bit m-1 is set
    // iff m CTAs of `stride` bytes fit, tested as stride <= floor(LMEM_SIZE/m),
    // a constant per m. All fit when stride is 0, and slot 0 always does: a CTA
    // larger than the capacity still makes progress, at the cost of writing
    // past its slot.
    function automatic logic [`VX_CFG_NUM_WARPS-1:0] lmem_slots_fit(input logic [`VX_CFG_LMEM_LOG_SIZE:0] stride);
        for (integer m = 1; m <= `VX_CFG_NUM_WARPS; ++m) begin
            lmem_slots_fit[m-1] = (m == 1) || (stride == '0)
                || ((`VX_CFG_LMEM_LOG_SIZE+NW_WIDTH+2)'(stride) <= (`VX_CFG_LMEM_LOG_SIZE+NW_WIDTH+2)'(`VX_CFG_LMEM_SIZE / m));
        end
    endfunction

    function automatic logic kmu_slots_valid(input kmu_req_t req);
        logic [`VX_CFG_NUM_WARPS-1:0] slots;
        slots = lmem_slots_fit(req.aligned_lmem_size);
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        // The TMEM budget can only narrow the slots the LMEM footprint fits.
        if (req.tmem) begin
            return (req.lmem_slots & ~slots) == '0;
        end
    `endif
        return req.lmem_slots == slots;
    endfunction

    // ── KMU launch messages ──────────────────────────────────────────────
    // A header beat is a kmu_req_t. A COMPUTE message spans one header per
    // cluster member (see VX_kmu_bus_if), and a header with a lane payload is
    // followed by its payload beat; `eop` delimits the message, not the beat
    // count. The bus is as wide as the wider of the two beats.
    localparam KMU_LANE_PAYLOAD_DATAW = `VX_CFG_NUM_THREADS * KMU_LANE_PAYLOAD_BITS;
    localparam KMU_DATAW = `MAX($bits(kmu_req_t), KMU_LANE_PAYLOAD_DATAW);

    localparam KMU_KIND_COMPUTE  = 1'b0;   // a cluster; its first member picks any ready core
    localparam KMU_KIND_FRAGMENT = 1'b1;   // one wave, routed by `dest`
    localparam KMU_KIND_BITS     = 1;

    // Placement hint: the global index of the core a fragment launch must land
    // on. Fragment work is bin->core affine (that is what makes same-pixel blend
    // order safe), so a fragment message cannot be load-balanced like a compute
    // CTA. Each fan-out level picks its output as (dest / DIV) % NUM_OUTPUTS,
    // where DIV is the number of cores below each of its outputs: core-in-socket,
    // then socket-in-cluster, then cluster (see KMU_DEST_DIV_*).
    // Device-wide, so the hint can name any core: VX_CFG_NUM_CORES is per-cluster.
    // `UP` so a single-core build still has a 1-bit (unused) hint rather than a
    // zero-width vector.
    localparam KMU_DEST_W = `UP(`CLOG2(`VX_CFG_NUM_CLUSTERS * `VX_CFG_NUM_CORES));

    localparam KMU_DEST_DIV_SOCKET  = 1;
    localparam KMU_DEST_DIV_CLUSTER = `VX_CFG_SOCKET_SIZE;
    localparam KMU_DEST_DIV_DEVICE  = KMU_DEST_DIV_CLUSTER * NUM_SOCKETS;

    typedef struct packed {
        logic [NCTA_WIDTH-1:0] cta_id;
        logic [NW_WIDTH-1:0] cta_rank;
        logic [NW_WIDTH:0] cta_size;
        logic [2:0][31:0] block_idx;
        logic [2:0][CTA_TID_WIDTH:0] block_dim;
        logic [2:0][31:0] grid_dim;
        logic [PC_BITS-1:0] entry;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] param;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] lmem_addr;
        logic [31:0] cluster_size;
    } cta_csrs_t;

    typedef struct packed {
        logic [NW_WIDTH:0]              cta_size;
        logic [2:0][31:0]               block_idx;
        logic [2:0][CTA_TID_WIDTH:0]    block_dim;
        logic [2:0][31:0]               grid_dim;
        logic [PC_BITS-1:0]             entry;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] param;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] lmem_addr;
        logic [31:0]                    cluster_size;
    } cta_ctx_t;

    // ── the per-lane launch record ─────────────────────────────────────────
    // A lane starts with EITHER its expanded {x,y,z} thread index (read as the
    // CTA_THREAD_ID_* CSRs) OR the launch word its launch supplied (a launch with
    // a lane payload computes no thread index). The two are alternatives, so the
    // record is their overlay, not their concatenation: this RAM is only 32
    // entries deep, so it is width-bound in BRAM and the lane width is what
    // costs area.
    localparam CTA_TID_LANE_BITS = 3 * CTA_TID_WIDTH;
    localparam LANE_LAUNCH_BITS = (KMU_LANE_PAYLOAD_BITS > CTA_TID_LANE_BITS)
                                ? KMU_LANE_PAYLOAD_BITS : CTA_TID_LANE_BITS;

    // Both views sit in the low bits and the narrower one leaves the high bits
    // unused. A packed union cannot express the overlay (its members must be
    // equal-width, and either view may be the wider one), so the record is the
    // raw vector and each reader takes its own slice.
    typedef logic [LANE_LAUNCH_BITS-1:0] cta_lane_t;

    typedef struct packed {
        logic [NW_WIDTH-1:0]                     cta_rank;
        cta_lane_t [`VX_CFG_NUM_THREADS-1:0]     lane_launch;
    } cta_warp_t;

    // CTA dispatcher state broadcast to the CTA-CSR stores that serve CSR reads:
    // the per-CTA context, shared by every launch lane.
    typedef struct packed {
        logic                   ctx_write;
        logic [NCTA_WIDTH-1:0]  ctx_waddr;
        cta_ctx_t               ctx_wdata;
    } cta_bcast_t;

    // One launch lane's per-warp state: the warp's rank/lane record and CTA id.
    typedef struct packed {
        logic                   warp_write;
        logic [NW_WIDTH-1:0]    warp_waddr;
        cta_warp_t              warp_wdata;
        logic                   id_write;
        logic [NW_WIDTH-1:0]    id_wid;
        logic [NCTA_WIDTH-1:0]  id_cta;
    } cta_lane_bcast_t;

    // Scheduler traffic between an FU block and the frontend slice owning the warp,
    // addressed by core-wide wid.

    // ALU branch resolution
    typedef struct packed {
        logic                   valid;
        logic [NW_WIDTH-1:0]    wid;
        logic                   taken;
        logic [PC_BITS-1:0]     dest;
        logic                   is_trap;
        logic                   is_mret;
        logic [TRAP_CAUSE_BITS-1:0] trap_cause;
    } sched_branch_t;

    // SFU warp control
    typedef struct packed {
        logic                   tmc_valid;
        logic                   split_valid;
        logic                   sjoin_valid;
        logic                   wsync_valid;
        logic [NW_WIDTH-1:0]    wid;
        tmc_t                   tmc;
        split_t                 split;
        join_t                  sjoin;
    } sched_wctl_t;

    // SFU CSR writes to per-warp state
    typedef struct packed {
        logic                   valid;
        logic [NW_WIDTH-1:0]    wid;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] data;
        logic [NUM_TRAP_CSRS-1:0] trap_valid;
        logic [`VX_CFG_XLEN-1:0] trap_data;
    } sched_csr_wr_t;

    // SFU CSR reads of per-warp state, selected by the read wid and CTA id
    typedef struct packed {
        logic [`VX_CFG_NUM_THREADS-1:0] thread_mask;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] mscratch;
        logic [`VX_CFG_XLEN-1:0] mstatus;
        logic [`VX_CFG_XLEN-1:0] mepc;
        logic [`VX_CFG_XLEN-1:0] mcause;
        logic [NW_WIDTH-1:0]    cta_rank;
        cta_lane_t [`VX_CFG_NUM_THREADS-1:0] cta_lane;
    } sched_csr_rd_t;

    //////////////////////// instruction arguments ////////////////////////////

    // tcu_args_t at 27 bits = 1+1+1+2+5+5+4+4+4. Sparse variants are distinct opcodes.
    localparam INST_ARGS_BITS = 3 + ALU_TYPE_BITS + 20 + 2;

    typedef struct packed {
        logic __padding;
        logic is_sub;       // the ALU adder subtracts (SUB*, SLT*); set by the decoder
        logic use_PC;
        logic use_imm;
        logic is_w;
        logic [ALU_TYPE_BITS-1:0] xtype;
        logic [19:0] imm20;
    } alu_args_t;
    `PACKAGE_ASSERT($bits(alu_args_t) == INST_ARGS_BITS)

    // Branch instructions (JAL/JALR/B/SYS) execute on the ALU pipeline.
    typedef struct packed {
        logic __padding;
        logic is_sub;       // the ALU adder subtracts (conditional branch compare); set by the decoder
        logic use_PC;
        logic use_imm;
        logic is_rvc;
        logic [ALU_TYPE_BITS-1:0] xtype;
        logic [19:0] imm20;   // with use_PC, in halfwords: the ALU appends a zero bit
    } br_args_t;
    `PACKAGE_ASSERT($bits(br_args_t) == $bits(alu_args_t))
    `PACKAGE_ASSERT($bits(br_args_t) == INST_ARGS_BITS)

    // src_fmt/dst_fmt: operand and result formats, equal except for a conversion.
    // op_mod: negates the addend of ADD, MADD and NMADD (SUB, MSUB, NMSUB).
    typedef struct packed {
        logic [(INST_ARGS_BITS-INST_FRM_BITS-2*INST_FMT_BITS-1)-1:0] __padding;
        logic                     op_mod;
        logic [INST_FMT_BITS-1:0] src_fmt;
        logic [INST_FRM_BITS-1:0] frm;
        logic [INST_FMT_BITS-1:0] dst_fmt;
    } fpu_args_t;
    `PACKAGE_ASSERT($bits(fpu_args_t) == INST_ARGS_BITS)

    // lsu_args_t carries AMO sideband when EXT_A_ENABLE.
    // amo_valid / amo_op are inspected only when amo_valid==1; for plain
    // loads/stores they're zero. aq/rl order the AMO with the hart's other
    // accesses (fence uops around it). A fence carries its fence_op_t in
    // amo_op, with amo_valid clear. amo_unsigned distinguishes the
    // U-variants of MIN/MAX.
    // export_mask marks a vx_om_export (OM fragment export) and says which
    // words of the aperture record the shader is writing:
    //   bit 0 = colour (record + 0), bit 1 = depth (record + 4)
    // A fragment shader may emit colour only (the common case -- early-Z owns the
    // depth test AND the depth write), depth only (z-prepass / shadow map, no
    // colour target at all), or both (gl_FragDepth). So the record is 1 or 2
    // words, and VX_gfx_uops emits one uop per set bit.
    // Zero = not an export. Read ONLY by VX_gfx_uops; the LSU never sees it set
    // (the expander clears it), so the LSU stays a general-purpose unit.
    // Spends two of the struct's spare padding bits -- INST_ARGS_BITS is
    // unchanged (the PACKAGE_ASSERT below proves it).
    // amo_pair marks the companion uops of a register-pair atomic (AMO64,
    // VX_uop_amo): with is_store, the comparand stage (rd/rd+1 ride rs2/rs3
    // and are held for the atomic); without, the high-half uop that reserves
    // rd+1 and retires with the atomic's response. Neither sends a memory
    // request. It spends the struct's last spare bit.
    typedef struct packed {
        logic                       amo_pair;
        logic [1:0]                 export_mask;
        logic                       amo_valid;
        logic                       amo_unsigned;
        amo_op_e                    amo_op;
        logic                       amo_aq;
        logic                       amo_rl;
        logic [1:0]                 pack;
        logic                       is_store;
        logic                       is_float;
        logic [11:0]                offset;
    } lsu_args_t;
    `PACKAGE_ASSERT($bits(lsu_args_t) == INST_ARGS_BITS)

    typedef struct packed {
        logic [(INST_ARGS_BITS-1-`VX_CSR_ADDR_BITS-5)-1:0] __padding;
        logic use_imm;
        logic [`VX_CSR_ADDR_BITS-1:0] addr;
        logic [4:0] imm5;
    } csr_args_t;
    `PACKAGE_ASSERT($bits(csr_args_t) == INST_ARGS_BITS)

    typedef struct packed {
    `ifdef VX_CFG_TCU_WGMMA_ENABLE
        logic [(INST_ARGS_BITS-4)-1:0] __padding;
        logic no_drain; // WG_WAIT: a barrier wait that leaves earlier instructions in flight
    `else
        logic [(INST_ARGS_BITS-3)-1:0] __padding;
    `endif
        logic is_cond_neg;
        logic is_sync_bar;
        logic is_bar_arrive;
    } wctl_args_t;
    `PACKAGE_ASSERT($bits(wctl_args_t) == INST_ARGS_BITS)

`ifdef VX_CFG_EXT_DXA_ENABLE
    typedef struct packed {
        logic [INST_ARGS_BITS-1:0] __padding;
    } dxa_args_t;
    `PACKAGE_ASSERT($bits(dxa_args_t) == INST_ARGS_BITS)
`endif

`ifdef VX_CFG_EXT_TCU_ENABLE
    typedef struct packed {
        logic is_last_uop;    // WGMMA: set on last sub-uop of an expansion
        logic is_first_uop;   // WGMMA: set on first sub-uop of an expansion
        logic a_from_smem;    // 0=register, 1=shared memory (B is always smem)
        logic [1:0] cd_nregs; // 0=8, 1=16, 2=32 C/D registers
        logic [4:0] fmt_d;
        logic [4:0] fmt_s;
        logic [3:0] step_k;
        logic [3:0] step_n;
        logic [3:0] step_m;
    } tcu_args_t;
    `PACKAGE_ASSERT($bits(tcu_args_t) == INST_ARGS_BITS)
`endif

`ifdef VX_CFG_EXT_TFU_ENABLE
    typedef struct packed {
        logic [INST_ARGS_BITS-INST_TFU_BITS-1:0] __padding;
        logic [INST_TFU_BITS-1:0]                fn;
    } tfu_args_t;
    `PACKAGE_ASSERT($bits(tfu_args_t) == INST_ARGS_BITS)
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    // Texture sample op args (vx_tex, CUSTOM1 funct3=5, R4-type): u/v/lod ride
    // rs1/rs2/rs3, the texel lands in rd, and `stage` (funct2) selects the
    // sampler/image state. That is the whole op — TEX does not touch the graphics
    // window, so there is no slot base and no writeback slot to encode.
    // TEX stage-select width — used here in the core op-args encoding, so it is
    // owned by the core package (not VX_tex_pkg, which the core cannot import).
    localparam TEX_STAGE_BITS = `CLOG2(`VX_TEX_STAGE_COUNT);
    // A texture descriptor's address (VX_CSR_TEX_DESC, the request's handle): a
    // device address, as wide as the memory the tcache reads.
    localparam TEX_HANDLE_BITS = `VX_CFG_MEM_ADDR_WIDTH;
    // `cmp` is vx_tex_cmp (funct3=1): rs3 carries an f32 depth reference
    // instead of the lod operand, whose fields ride above u and v.
    // `desc` (descriptor mode, funct2[1] of vx_tex, and of vx_tex_cmp with
    // TEX_DESC_CMP): the texture is the warp's VX_CSR_TEX_DESC descriptor, not
    // DCR stage `stage`.
    typedef struct packed {
        logic [INST_ARGS_BITS-TEX_STAGE_BITS-3:0] __padding;
        logic                                     desc;
        logic                                     cmp;
        logic [TEX_STAGE_BITS-1:0]                stage;
    } tex_args_t;
    `PACKAGE_ASSERT($bits(tex_args_t) == INST_ARGS_BITS)
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
    typedef struct packed {
        logic [INST_ARGS_BITS-1:0] __padding;
    } om_args_t;
    `PACKAGE_ASSERT($bits(om_args_t) == INST_ARGS_BITS)
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    typedef struct packed {
        logic [INST_ARGS_BITS-1:0] __padding;
    } raster_args_t;
    `PACKAGE_ASSERT($bits(raster_args_t) == INST_ARGS_BITS)
`endif

`ifdef EXT_GFX_ANY_ENABLE
    // Graphics-window op args (op_args.rtuw). `op` is the window op selector
    // (VX_rtu_pkg RTUW_OP_*). `slot` is the start regfile slot (get/
    // getwf/getw) or the per-uop target slot stamped by the macro-op expander
    // (trace). `count` is the GETWF/GETW window length. `uop` carries the
    // per-uop role/index filled by the sequencer's VX_gfx_uops expander (0 for
    // non-macro ops). `pl` marks a TRACE whose scene/flags/cull are per lane.
    // Literal widths here avoid a VX_rtu_pkg dependency.
    typedef struct packed {
        logic [INST_ARGS_BITS-17-1:0] __padding;
        logic                        pl;
        logic [2:0]                  uop;
        logic [3:0]                  count;
        logic [4:0]                  slot;
        logic [3:0]                  op;       // RTUW_OP_BITS (VX_rtu_pkg) = 4
    } rtuw_args_t;
    `PACKAGE_ASSERT($bits(rtuw_args_t) == INST_ARGS_BITS)
`endif

    typedef union packed {
        alu_args_t  alu;
        br_args_t   br;
        fpu_args_t  fpu;
        lsu_args_t  lsu;
        csr_args_t  csr;
        wctl_args_t wctl;
    `ifdef VX_CFG_EXT_DXA_ENABLE
        dxa_args_t  dxa;
    `endif
    `ifdef VX_CFG_EXT_TCU_ENABLE
        tcu_args_t  tcu;
    `endif
    `ifdef VX_CFG_EXT_TFU_ENABLE
        tfu_args_t tfu;
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        tex_args_t  tex;
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        om_args_t   om;
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        raster_args_t raster;
    `endif
    `ifdef EXT_GFX_ANY_ENABLE
        rtuw_args_t rtuw;
    `endif
    } op_args_t;
    `PACKAGE_ASSERT($bits(op_args_t) == INST_ARGS_BITS)

    //////////////////////////// Pipeline Data Types //////////////////////////

    typedef struct packed {
        logic [UUID_WIDTH-1:0]  uuid;
        logic [NW_WIDTH-1:0]    wid;
        logic [NCTA_WIDTH-1:0]  cta_id;
        logic [`VX_CFG_NUM_THREADS-1:0] tmask;
        logic [PC_BITS-1:0]     PC;
        logic [31:0]            instr;
    `ifdef VX_CFG_EXT_C_ENABLE
        logic                   is_rvc;
    `else
        logic [31:0]            instr2; // the fetch word's upper half; decode reads it when PC is the lower half
        logic                   rwin2;  // instr2 is a window write (predecoded)
    `endif
        logic                   rwin;   // instr is a window write (predecoded; 0 without register windows)
    } fetch_t;

    // A window write: vx_rwin (custom-2, funct7 1) or vx_rpfx (funct7 2). The
    // front end predecodes each 32-bit slot of a fill with it and the L0 keeps
    // the bit with the line (ICACHE_PD_WIDTH), so whether decode pushes a word
    // into the instruction buffer is one early bit on the push.
    function automatic logic is_rwin_instr(input logic [31:0] instr);
        return (instr[6:0] == INST_EXT3) && ((instr[31:25] == 7'h01) || (instr[31:25] == 7'h02));
    endfunction

    typedef struct packed {
        logic [UUID_WIDTH-1:0]      uuid;
        logic [NW_WIDTH-1:0]        wid;
        logic [NCTA_WIDTH-1:0]      cta_id;
        logic [`VX_CFG_NUM_THREADS-1:0]    tmask;
        logic [PC_BITS-1:0]         PC;
        logic [EX_BITS-1:0]         ex_type;
        logic [INST_OP_BITS-1:0]    op_type;
        op_args_t                   op_args;
        logic                       wb;
        logic [NUM_XREGS-1:0]       rd_xregs;
        logic [NUM_XREGS-1:0]       wr_xregs;
        logic [NUM_SRC_OPDS-1:0]    used_rs;
        logic [NUM_REGS_BITS-1:0]   rd;
        logic [BYTESEL_BITS-1:0]    bytesel;
        logic [NUM_REGS_BITS-1:0]   rs1;
        logic [NUM_REGS_BITS-1:0]   rs2;
        logic [NUM_REGS_BITS-1:0]   rs3;
    } decode_t;

    typedef struct packed {
        logic [UUID_WIDTH-1:0]      uuid;
        logic [NW_WIDTH-1:0]        wid;
        logic [NCTA_WIDTH-1:0]      cta_id;
        logic [`VX_CFG_NUM_THREADS-1:0]    tmask;
        logic [PC_BITS-1:0]         PC;
        logic [EX_BITS-1:0]         ex_type;
        logic [INST_OP_BITS-1:0]    op_type;
        op_args_t                   op_args;
        logic                       wb;
        logic [NUM_XREGS-1:0]       rd_xregs;
        logic [NUM_XREGS-1:0]       wr_xregs;
        logic [NUM_SRC_OPDS-1:0]    used_rs;
        logic [NUM_REGS_BITS-1:0]   rd;
        logic [BYTESEL_BITS-1:0]    bytesel;
        logic [NUM_REGS_BITS-1:0]   rs1;
        logic [NUM_REGS_BITS-1:0]   rs2;
        logic [NUM_REGS_BITS-1:0]   rs3;
        logic                       fu_lock;
        logic                       fu_unlock;
    } ibuffer_t;

    // The uop sequencer's issue hint: fu_lock on a sequence's first uop,
    // fu_unlock on its last, both on a lone instruction. A uop with neither
    // continues a sequence: while its warp holds the issue lock it keeps it,
    // and while the lock is open it hands the next issue cycle to another warp
    // that also continues one (UOP_ISSUE_YIELD_ENABLE).
    function automatic logic uop_hint_continue(input logic fu_lock, input logic fu_unlock);
        return ~fu_lock && ~fu_unlock;
    endfunction

    typedef struct packed {
        logic [UUID_WIDTH-1:0]      uuid;
        logic [ISSUE_WIS_W-1:0]     wis;
        logic [NCTA_WIDTH-1:0]      cta_id;
        logic [`VX_CFG_NUM_THREADS-1:0]    tmask;
        logic [PC_BITS-1:0]         PC;
        logic [EX_BITS-1:0]         ex_type;
        logic [INST_OP_BITS-1:0]    op_type;
        op_args_t                   op_args;
        logic                       wb;
        logic [NUM_XREGS-1:0]       wr_xregs;
        logic [NUM_SRC_OPDS-1:0]    used_rs;
        logic [NUM_REGS_BITS-1:0]   rd;
        logic [BYTESEL_BITS-1:0]    bytesel;
        logic [NUM_REGS_BITS-1:0]   rs1;
        logic [NUM_REGS_BITS-1:0]   rs2;
        logic [NUM_REGS_BITS-1:0]   rs3;
    } scoreboard_t;

    typedef struct packed {
        logic [UUID_WIDTH-1:0]              uuid;
        logic [ISSUE_WIS_W-1:0]             wis;
        logic [NCTA_WIDTH-1:0]              cta_id;
        logic [SIMD_IDX_W-1:0]              sid;
        logic [`VX_CFG_SIMD_WIDTH-1:0]             tmask;
        logic [PC_BITS-1:0]                 PC;
        logic [EX_BITS-1:0]                 ex_type;
        logic [INST_OP_BITS-1:0]            op_type;
        op_args_t                           op_args;
        logic                               wb;
        logic [NUM_XREGS-1:0]               wr_xregs;
        logic [NUM_REGS_BITS-1:0]           rd;
        logic [BYTESEL_BITS-1:0]            bytesel;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs1_data;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs2_data;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs3_data;
        logic                               sop;
        logic                               eop;
    } operands_t;

    // INVARIANT: do not reorder fields without updating VX_dispatch and VX_lane_dispatch.
    typedef struct packed {
        logic [UUID_WIDTH-1:0]              uuid;
        logic [ISSUE_WIS_W-1:0]             wis;
        logic [NCTA_WIDTH-1:0]              cta_id;
        logic [SIMD_IDX_W-1:0]              sid;
        logic [`VX_CFG_SIMD_WIDTH-1:0]             tmask;
        logic [PC_BITS-1:0]                 PC;
        logic                               wb;
        logic [NUM_XREGS-1:0]               wr_xregs;
        logic [NUM_REGS_BITS-1:0]           rd;
        logic [BYTESEL_BITS-1:0]            bytesel;
        logic [INST_OP_BITS-1:0]            op_type;
        op_args_t                           op_args;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs1_data;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs2_data;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  rs3_data;
        logic                               sop;
        logic                               eop;
    } dispatch_t;

    typedef struct packed {
        logic [UUID_WIDTH-1:0]              uuid;
        logic [NW_WIDTH-1:0]                wid;
        logic [NCTA_WIDTH-1:0]              cta_id;
        logic [SIMD_IDX_W-1:0]              sid;
        logic [`VX_CFG_SIMD_WIDTH-1:0]             tmask;
        logic [PC_BITS-1:0]                 PC;
        logic                               wb;
        logic [NUM_XREGS-1:0]               wr_xregs;
        logic [NUM_REGS_BITS-1:0]           rd;
        logic [BYTESEL_BITS-1:0]            bytesel;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  data;
        logic                               sop;
        logic                               eop;
    } commit_t;

    typedef struct packed {
        logic [UUID_WIDTH-1:0]              uuid;
        logic [ISSUE_WIS_W-1:0]             wis;
        logic [PER_ISSUE_WARPS-1:0]         eop_wis; // one-hot wis, set on eop
        logic [NCTA_WIDTH-1:0]              cta_id;
        logic [SIMD_IDX_W-1:0]              sid;
        logic [`VX_CFG_SIMD_WIDTH-1:0]             tmask;
        logic [PC_BITS-1:0]                 PC;
        logic                               wb;
        logic [NUM_XREGS-1:0]               wr_xregs;
        logic [NUM_REGS_BITS-1:0]           rd;
        logic [`VX_CFG_SIMD_WIDTH-1:0][XLENB-1:0]  byteen;
        logic [`VX_CFG_SIMD_WIDTH-1:0][`VX_CFG_XLEN-1:0]  data;
    `ifdef WB_GROUP_ENABLE
        // a register group: registers rd .. rd + 2^count - 1 of the phase's
        // threads (see VX_opc_unit)
        logic [WB_GRP_BITS-1:0]             grp;
    `endif
        logic                               sop;
        logic                               eop;
    } writeback_t;

    typedef struct packed {
        logic [UUID_WIDTH-1:0]              uuid;
        logic [NW_WIDTH-1:0]                wid;
        logic [NCTA_WIDTH-1:0]              cta_id;
        logic [`VX_CFG_NUM_THREADS-1:0]            tmask;
        logic [PC_BITS-1:0]                 PC;
    } schedule_t;

    // Payload widths of VX_execute_if and VX_result_if for a lane count, for
    // flat ports that cannot name an interface type; each interface checks its
    // data_t against them.
    function automatic integer exec_header_bits(input integer lanes);
        return UUID_WIDTH + NW_WIDTH + NCTA_WIDTH + lanes
             + `LOG2UP(`VX_CFG_NUM_THREADS / lanes) + 2 + PC_BITS + 1
             + NUM_XREGS + NUM_REGS_BITS + BYTESEL_BITS;
    endfunction

    function automatic integer execute_data_bits(input integer lanes);
        return exec_header_bits(lanes) + INST_OP_BITS + $bits(op_args_t)
             + 3 * lanes * `VX_CFG_XLEN;
    endfunction

    function automatic integer result_data_bits(input integer lanes);
        return exec_header_bits(lanes) + lanes * `VX_CFG_XLEN;
    endfunction

    //////////////////////////// Perf counter types ///////////////////////////

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] reads;
        logic [PERF_CTR_BITS-1:0] writes;
        logic [PERF_CTR_BITS-1:0] read_misses;
        logic [PERF_CTR_BITS-1:0] write_misses;
        logic [PERF_CTR_BITS-1:0] evictions;
        logic [PERF_CTR_BITS-1:0] bank_stalls;
        logic [PERF_CTR_BITS-1:0] mshr_stalls;
        logic [PERF_CTR_BITS-1:0] mem_stalls;
        logic [PERF_CTR_BITS-1:0] crsp_stalls;
    } cache_perf_t;

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] reads;
        logic [PERF_CTR_BITS-1:0] writes;
        logic [PERF_CTR_BITS-1:0] bank_stalls;
        logic [PERF_CTR_BITS-1:0] crsp_stalls;
        logic [PERF_CTR_BITS-1:0] pass_rows;        // rows the LSU passes got
        logic [PERF_CTR_BITS-1:0] pass_dma_stalls;  // cycles: a pass held off by a DMA request
        logic [PERF_CTR_BITS-1:0] dma_wr_rows;      // DXA row writes
        logic [PERF_CTR_BITS-1:0] dma_wr_stalls;    // cycles: a row write losing to a row read
        logic [PERF_CTR_BITS-1:0] dma_rd_rows;      // TCU row reads
        logic [PERF_CTR_BITS-1:0] dma_rd_stalls;    // cycles: a row read losing to a row write
    } lmem_perf_t;

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] misses;
    } coalescer_perf_t;

// Declared unconditionally, because its references do not agree on a guard:
// the ports of VX_mmu and VX_tlb_l1 and the signals in VX_socket are gated on
// PERF_ENABLE, while the field in sysmem_perf_t is gated on VM. Gating the
// declaration on either one alone breaks the other combination -- VM without
// PERF, or PERF without VM. The latter is what failed here: Vivado elaborates
// every file in the source list whether or not the module is ever instantiated,
// so VX_mmu.sv was compiled in a VM-disabled build and found no such type.
// The Verilator flow hides the mismatch, because its library search compiles
// only what is reachable. A typedef with no instances costs no hardware.
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] tlb_reads;
        logic [PERF_CTR_BITS-1:0] tlb_hits;
        logic [PERF_CTR_BITS-1:0] tlb_misses;
        logic [PERF_CTR_BITS-1:0] tlb_evictions;
        logic [PERF_CTR_BITS-1:0] ptw_walks;
        logic [PERF_CTR_BITS-1:0] ptw_latency;
    } mmu_perf_t;

`ifdef VX_CFG_EXT_TCU_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] lmem_reads;        // LMEM read transactions issued by tile buffer
        logic [PERF_CTR_BITS-1:0] tbuf_cache_hits;   // B tile reuse hits from tile buffer cache
        logic [PERF_CTR_BITS-1:0] wgmma_stalls;      // cycles: WGMMA valid but stalled (tbuf or mdata)
        logic [PERF_CTR_BITS-1:0] wgmma_instrs;      // WGMMA µops executed
        logic [PERF_CTR_BITS-1:0] tbuf_stalls;         // cycles: WGMMA valid but stalled (uop cannot enter TCU core because tbuf data not ready)
    `ifdef VX_CFG_TCU_UMMA_ENABLE
        logic [PERF_CTR_BITS-1:0] mma_busy;          // block-cycles a tensor-op MMA step fired
        logic [PERF_CTR_BITS-1:0] opnd_waits;        // cycles a running tensor op waits on operands
        logic [PERF_CTR_BITS-1:0] job_other;         // cycles of op drain or tc.cp only
        logic [PERF_CTR_BITS-1:0] idle;              // cycles with no tensor-op work
        logic [PERF_CTR_BITS-1:0] tmem_xfers;        // tmem.ld/st transfers
    `endif
    } tcu_perf_t;
`endif

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] reads;
        logic [PERF_CTR_BITS-1:0] writes;
        logic [PERF_CTR_BITS-1:0] latency;
    } mem_perf_t;

`ifdef VX_CFG_EXT_DXA_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] transfers;
        logic [PERF_CTR_BITS-1:0] gmem_reads;
        logic [PERF_CTR_BITS-1:0] gmem_dedup;
        logic [PERF_CTR_BITS-1:0] lmem_writes;
        logic [PERF_CTR_BITS-1:0] gmem_latency;
        logic [PERF_CTR_BITS-1:0] noslot_stalls;
        logic [PERF_CTR_BITS-1:0] active;
        logic [PERF_CTR_BITS-1:0] port_stalls;
        logic [PERF_CTR_BITS-1:0] drain_stalls;
        logic [PERF_CTR_BITS-1:0] outstanding;
    } dxa_perf_t;
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] mem_reads;
        logic [PERF_CTR_BITS-1:0] mem_latency;
        logic [PERF_CTR_BITS-1:0] stall_cycles;
    } tex_perf_t;
`endif

`ifdef VX_CFG_EXT_RASTER_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] mem_reads;
        logic [PERF_CTR_BITS-1:0] mem_latency;
        logic [PERF_CTR_BITS-1:0] stall_cycles;
        logic [PERF_CTR_BITS-1:0] earlyz_culled;
    } raster_perf_t;
`endif

`ifdef VX_CFG_EXT_OM_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] mem_reads;
        logic [PERF_CTR_BITS-1:0] mem_writes;
        logic [PERF_CTR_BITS-1:0] mem_latency;
        logic [PERF_CTR_BITS-1:0] stall_cycles;
    } om_perf_t;
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] rays;
        logic [PERF_CTR_BITS-1:0] hits;
        logic [PERF_CTR_BITS-1:0] box_tests;
        logic [PERF_CTR_BITS-1:0] tri_tests;
        logic [PERF_CTR_BITS-1:0] callbacks;
        logic [PERF_CTR_BITS-1:0] busy;
        logic [PERF_CTR_BITS-1:0] evictions;  // parked traces spilled to make room
        logic [PERF_CTR_BITS-1:0] restores;   // spilled traces brought back
        logic [PERF_CTR_BITS-1:0] refetches;  // records written again for a later WAIT
        logic [PERF_CTR_BITS-1:0] leaks;      // open traces flushed when their warp started over
    } rtu_perf_t;
`endif

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] idles;
        logic [PERF_CTR_BITS-1:0] active_warps;
        logic [PERF_CTR_BITS-1:0] stalled_warps;
        logic [PERF_CTR_BITS-1:0] issued_warps;
        logic [PERF_CTR_BITS-1:0] issued_threads;
        logic [PERF_CTR_BITS-1:0] branches;
        logic [PERF_CTR_BITS-1:0] divergence;
    } sched_perf_t;

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // primitive-order merge (VX_frag_order_unit)
    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] waits;   // FRAG_WAITs
        logic [PERF_CTR_BITS-1:0] skips;   //   granted while an older ticket was held
    } frag_perf_t;
`endif

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] stalls;
    } fetch_perf_t;

    typedef struct packed {
        logic [PERF_CTR_BITS-1:0] ibf_stalls;
        logic [PERF_CTR_BITS-1:0] scb_stalls;
        logic [PERF_CTR_BITS-1:0] opd_stalls;
        logic [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] dispatch_stalls;
        logic [NUM_EX_UNITS-1:0][PERF_CTR_BITS-1:0] dispatch_instrs;
    } issue_perf_t;

    typedef struct packed {
        cache_perf_t icache;
        cache_perf_t dcache;
        cache_perf_t l2cache;
        cache_perf_t l3cache;
        lmem_perf_t  lmem;
        coalescer_perf_t coalescer;
        mem_perf_t   mem;
    `ifdef VX_CFG_VM_ENABLE
        mmu_perf_t   mmu;   // TLB counters per socket, walker counters per device
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        dxa_perf_t   dxa;
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        tex_perf_t   tex;
        cache_perf_t tcache;
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        raster_perf_t raster;
        cache_perf_t  rcache;
    `endif
    `ifdef VX_CFG_EXT_OM_ENABLE
        om_perf_t    om;
        cache_perf_t ocache;
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        rtu_perf_t   rtu;
        cache_perf_t rtcache;
    `endif
    } sysmem_perf_t;

    typedef struct packed {
        sched_perf_t              sched;
        fetch_perf_t              fetch;
        issue_perf_t              issue;
    `ifdef VX_CFG_EXT_TCU_ENABLE
        tcu_perf_t                tcu;
    `endif
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        frag_perf_t               frag;
    `endif
        logic [PERF_CTR_BITS-1:0] ifetches;
        logic [PERF_CTR_BITS-1:0] loads;
        logic [PERF_CTR_BITS-1:0] stores;
        logic [PERF_CTR_BITS-1:0] ifetch_latency;
        logic [PERF_CTR_BITS-1:0] load_latency;
   } pipeline_perf_t;

    ///////////////////////// LSU memory Parameters ///////////////////////////

    localparam LSU_WORD_SIZE        = XLENB;
    localparam LSU_ADDR_WIDTH       = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(LSU_WORD_SIZE));
    localparam LSU_MEM_BATCHES      = 1;
    localparam LSU_TAG_ID_BITS      = (`CLOG2(`VX_CFG_LSU_PENDING_SIZE) + `CLOG2(LSU_MEM_BATCHES));
`ifdef TCU_META_ENABLE
    localparam LSU_CID_BITS         = 1;
`else
    localparam LSU_CID_BITS         = 0;
`endif
    // The LSU tag's section the memory scheduler passes through (TAG_PASS_WIDTH):
    // the UUID, its client id and the packet slot, which the D-cache coalescer
    // then keeps in its index table. Without a coalescer the D-cache carries the
    // LSU tag itself, so there the scheduler keeps the client id and slot.
    localparam LSU_COALESCING       = (`VX_CFG_NUM_LSU_LANES > 1) && (`VX_CFG_DCACHE_WORD_SIZE > LSU_WORD_SIZE);
    localparam LSU_PASS_WIDTH       = LSU_COALESCING ? (LSU_CID_BITS + UUID_WIDTH + `LOG2UP(`VX_CFG_LSU_PENDING_SIZE)) : UUID_WIDTH;
    localparam LSU_TAG_WIDTH        = (LSU_PASS_WIDTH + LSU_TAG_ID_BITS);
    localparam LSU_NUM_REQS	        = `VX_CFG_NUM_LSU_BLOCKS * `VX_CFG_NUM_LSU_LANES;

    // Mem-side queue depth: derived, not a config knob. Its CLOG2 sets the
    // dcache-facing tag-id width (DCACHE_TAG_ID_BITS) and the word-coalescer's
    // slot count, so it must cover both the outstanding pool and one LSU
    // line's worth of words; sizing it below either would truncate slot ids
    // (response aliasing) or cap MLP at the coalescer.
    localparam LSU_QUEUE_OUT_SIZE   = `MAX(`VX_CFG_LSU_PENDING_SIZE, `VX_CFG_LSU_LINE_SIZE / LSU_WORD_SIZE);
    localparam LMEM_TAG_WIDTH_BASE  = LSU_TAG_WIDTH + `CLOG2(`VX_CFG_NUM_LSU_BLOCKS);
    localparam LMEM_TAG_WIDTH       = LMEM_TAG_WIDTH_BASE;

    // Width of the tag carried over VX_lsu_sched_if: lsu_header + op_type
    // + per-lane align + packet allocator addr + fence flag (matches the
    // local TAG_WIDTH built inside VX_lsu_block).
    localparam LSU_CLIENT_TAG_WIDTH = exec_header_bits(`VX_CFG_NUM_LSU_LANES) + INST_LSU_BITS
                                    + (`VX_CFG_NUM_LSU_LANES * `CLOG2(LSU_WORD_SIZE))
                                    + `LOG2UP(`VX_CFG_LSU_PENDING_SIZE) + 1;

    // Request/response payloads for VX_lsu_sched_if. Valid/ready live on
    // the interface, never in the payload (Vortex elastic-idiom rule).
    typedef struct packed {
        logic                                                       rw;
        logic [`VX_CFG_NUM_LSU_LANES-1:0]                           mask;
        logic [`VX_CFG_NUM_LSU_LANES-1:0][LSU_WORD_SIZE-1:0]        byteen;
        logic [`VX_CFG_NUM_LSU_LANES-1:0][LSU_ADDR_WIDTH-1:0]       addr;
        logic [`VX_CFG_NUM_LSU_LANES-1:0][MEM_ATTR_WIDTH-1:0]       attr;
        logic [`VX_CFG_NUM_LSU_LANES-1:0][(LSU_WORD_SIZE*8)-1:0]    data;
        logic [LSU_CLIENT_TAG_WIDTH-1:0]                            tag;
    } lsu_req_data_t;

    typedef struct packed {
        logic [`VX_CFG_NUM_LSU_LANES-1:0]                           mask;
        logic [`VX_CFG_NUM_LSU_LANES-1:0][(LSU_WORD_SIZE*8)-1:0]    data;
        logic [LSU_CLIENT_TAG_WIDTH-1:0]                            tag;
        logic                                                       sop;
        logic                                                       eop;
    } lsu_rsp_data_t;

    // DXA lmem tag and attr widths on the LMEM DMA row-write port.
    localparam DXA_LMEM_DONE_W = (BAR_ADDR_W + 1);
    localparam DXA_LMEM_ENGINE_TAG_W = UUID_WIDTH + 1;
    localparam DXA_LMEM_TAG_W = DXA_LMEM_ENGINE_TAG_W + NC_BITS;
    localparam DXA_LMEM_OUT_TAG_W = DXA_LMEM_TAG_W + arb_sel_bits(`VX_CFG_NUM_DXA_CORES, 1);

    // TCU lmem tag and attr widths for DMA arb.
    // Masters into the TCU LMEM port: BLOCK_SIZE abufs + 1 shared bbuf, and
    // the tensor-job copy engine in UMMA builds.
    localparam TCU_LMEM_ATTR_W = 1;
    localparam TCU_LMEM_BLK_TAG_W = UUID_WIDTH + 1;
    localparam TCU_LMEM_NUM_MASTERS = `VX_CFG_NUM_TCU_BLOCKS + 1 + `VX_CFG_TCU_UMMA_ENABLED;
    localparam TCU_LMEM_TAG_W = TCU_LMEM_BLK_TAG_W + arb_sel_bits(TCU_LMEM_NUM_MASTERS, 1);

    // LMEM DMA port parameters. (The raster FWD needs no LMEM DMA agent —
    // the raster stamp rides the launch itself.)
    localparam LMEM_DMA_EN         = (`VX_CFG_EXT_DXA_ENABLED + `VX_CFG_TCU_WGMMA_ENABLED) != 0;
    localparam LMEM_DMA_DATA_SIZE  = `VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE;
    localparam LMEM_DMA_ADDR_WIDTH = `VX_CFG_LMEM_LOG_SIZE - `CLOG2(`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE);
    localparam DXA_LMEM_PARTS      = (`VX_CFG_EXT_DXA_ENABLED && (`VX_CFG_DXA_LMEM_ROW != 0)
                                      && (LMEM_DMA_DATA_SIZE > `VX_CFG_MEM_BLOCK_SIZE))
                                   ? (LMEM_DMA_DATA_SIZE / `VX_CFG_MEM_BLOCK_SIZE) : 1;
    localparam DXA_LMEM_ATTR_W     = DXA_LMEM_DONE_W + (DXA_LMEM_PARTS - 1) * LMEM_DMA_ADDR_WIDTH;
    localparam LMEM_DMA_ATTR_W     = `MAX(DXA_LMEM_ATTR_W, TCU_LMEM_ATTR_W);
    localparam LMEM_DMA_WR_TAG_W   = DXA_LMEM_OUT_TAG_W;  // DXA row writes
    localparam LMEM_DMA_RD_TAG_W   = TCU_LMEM_TAG_W;      // TCU row reads

    // Swizzled WGMMA operands: the K-slices (one row of a dense micro-op, in
    // bytes) side by side in an LMEM bank row. One column leaves nothing to
    // permute: the extension is off, a slice fills the bank row, or a slice is
    // narrower than a bank word.
`ifdef VX_CFG_TCU_FEDP2K
    localparam TCU_SWZ_SLICE_SIZE = 2 * MTX_TC_K * 4;
`else
    localparam TCU_SWZ_SLICE_SIZE = MTX_TC_K * 4;
`endif
    localparam TCU_SWZ_COLS       = (`VX_CFG_TCU_SWIZZLE_ENABLED
                                  && (TCU_SWZ_SLICE_SIZE >= LSU_WORD_SIZE)
                                  && (TCU_SWZ_SLICE_SIZE < LMEM_DMA_DATA_SIZE))
                                  ? (LMEM_DMA_DATA_SIZE / TCU_SWZ_SLICE_SIZE) : 1;

    // Alignment of every CTA's LMEM slot, and so of its LMEM base. A DMA agent
    // moves whole bank rows: a block-major WGMMA operand must start one, and
    // DXA multicast steps receivers by whole rows. The swizzle's permutation
    // repeats every TCU_SWZ_COLS bank rows, so every slot starts its period.
    localparam LMEM_SLOT_ALIGN = LMEM_DMA_EN ? `MAX(`VX_CFG_MEM_BLOCK_SIZE, LMEM_DMA_DATA_SIZE * TCU_SWZ_COLS)
                                             : `VX_CFG_MEM_BLOCK_SIZE;

    ////////////////////////// Icache Parameters //////////////////////////////

    // The fetch side: VX_fetch's word, in bytes, and its word address
    // With register windows and without C the word is 8 bytes, so a vx_rwin
    // or vx_rpfx and the instruction after it in the same aligned pair reach
    // decode together. The word is one cache line at most: an L1 line under
    // 8 bytes keeps the 4-byte word, and every window write is alone, as with C.
    localparam RWIN_FUSED_FETCH     = RWIN_EN && !`VX_CFG_EXT_C_ENABLED && (`VX_CFG_L1_LINE_SIZE >= 8);
    localparam ICACHE_WORD_SIZE     = RWIN_FUSED_FETCH ? 8 : 4;
    // Predecode bits per fetch word, one per 32-bit slot: the slot holds a
    // window write (is_rwin_instr). The front end computes them as a line comes
    // in and the L0 keeps them with the line, so the bit decode drops a window
    // write on reaches it from a register, not from the instruction's bits.
    // Without register windows there are none.
    localparam ICACHE_PD_WIDTH      = RWIN_EN ? (ICACHE_WORD_SIZE / 4) : 0;
    localparam ICACHE_ADDR_WIDTH	= (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(ICACHE_WORD_SIZE));

    // Block size in bytes
    localparam ICACHE_LINE_SIZE	    = `VX_CFG_L1_LINE_SIZE;
    // Sector = mem transaction granule (= line when 1 sector/line)
    localparam ICACHE_SECTOR_SIZE   = `VX_CFG_L1_SECTOR_SIZE;

    // Lines in each fetch slice's L0
`ifdef VX_CFG_ICACHE_L0_ENABLE
    localparam ICACHE_L0_LINES      = `VX_CFG_ICACHE_L0_LINES;
`else
    localparam ICACHE_L0_LINES      = 0;
`endif

    // Request ports per core: one per frontend slice, each fetching its own
    // warps; with the L0, one that the slices' L0s share
    localparam ICACHE_NUM_REQS  = (ICACHE_L0_LINES != 0) ? 1 : `VX_CFG_FETCH_WIDTH;
    localparam ICACHE_NUM_BANKS = `VX_CFG_ICACHE_NUM_BANKS;

    // Core request tag Id bits: the PC's 32-bit slot in the fetch word (its
    // half of a fused 8-byte word) and the warp id local to the requesting
    // frontend slice
    localparam ICACHE_TAG_ID_BITS = `CLOG2(ICACHE_WORD_SIZE / 4) + FETCH_WFS_W;

    // Core request tag bits as VX_fetch writes them (UUID + the Id bits).
    localparam ICACHE_FETCH_TAG_WIDTH = (UUID_WIDTH + ICACHE_TAG_ID_BITS);

    // A frontend slice's request tag: VX_fetch's, and below it the select bit
    // of the core's flush arbiter.
    localparam ICACHE_TAG_WIDTH = (ICACHE_FETCH_TAG_WIDTH + 1);

    // An L0 line is filled in beats of one L1 word each, 8 bytes: the L1's
    // response path stays two instructions wide, and the L0's data RAM a row
    // of two per beat. The L0 needs two or more beats: lines under 16 bytes
    // build with VX_CFG_ICACHE_L0_DISABLE.
    localparam ICACHE_L0_BEATS      = `MAX(ICACHE_LINE_SIZE / 8, 1);
    `PACKAGE_ASSERT((ICACHE_L0_LINES == 0) || (ICACHE_LINE_SIZE >= 16))

    // The L1 side, where it differs from the fetch side: with the L0, the L1
    // word is a fill beat, and the tag carries the L0's set and way, the
    // fetch's word in the line and whether the beat answers the fetch, then the
    // index of the slice whose L0 shares the port. The iMMU forwards the
    // translated tag unchanged: ITLB misses are walked by the shared per-core
    // walker, whose PTE fetches ride the dcache port, so the icache stream
    // carries no MMU arbitration bit.
    localparam ICACHE_L1_WORD_SIZE  = (ICACHE_L0_LINES != 0) ? (ICACHE_LINE_SIZE / ICACHE_L0_BEATS) : ICACHE_WORD_SIZE;
    localparam ICACHE_L1_ADDR_WIDTH = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(ICACHE_L1_WORD_SIZE));
    localparam ICACHE_L0_TAG_WIDTH  = (ICACHE_L0_LINES != 0) ? (ICACHE_TAG_WIDTH + `CLOG2(ICACHE_L0_LINES)
                                                                + `CLOG2(ICACHE_LINE_SIZE / ICACHE_WORD_SIZE) + 1) : ICACHE_TAG_WIDTH;
    localparam ICACHE_ARB_SEL_BITS  = (ICACHE_NUM_REQS < `VX_CFG_FETCH_WIDTH) ? `CLOG2(`VX_CFG_FETCH_WIDTH) : 0;
    localparam ICACHE_L1_TAG_WIDTH  = (ICACHE_L0_TAG_WIDTH + ICACHE_ARB_SEL_BITS);

    // Memory request data bits
    localparam ICACHE_MEM_DATA_WIDTH = (ICACHE_SECTOR_SIZE * 8);

    // Memory request tag bits
`ifdef VX_CFG_ICACHE_ENABLE
    localparam ICACHE_MEM_TAG_WIDTH = cache_cluster_mem_tag_width(`VX_CFG_ICACHE_MSHR_SIZE, ICACHE_NUM_BANKS, 1, `VX_CFG_NUM_ICACHES, UUID_WIDTH);
`else
    localparam ICACHE_MEM_TAG_WIDTH = cache_cluster_bypass_mem_tag_width(ICACHE_NUM_REQS, 1, ICACHE_SECTOR_SIZE, ICACHE_L1_WORD_SIZE, ICACHE_L1_TAG_WIDTH, `VX_CFG_SOCKET_SIZE, `VX_CFG_NUM_ICACHES);
`endif

    ////////////////////////// Dcache Parameters //////////////////////////////

    // Word size in bytes (coalescer output granule; decoupled from LSU_LINE_SIZE
    // via VX_CFG_DCACHE_WORD_SIZE so channels/ports/banks scale independently of
    // the LSU pipe count — see Feature A. Default = LSU_LINE_SIZE.)
    localparam DCACHE_WORD_SIZE	    = `VX_CFG_DCACHE_WORD_SIZE;
    localparam DCACHE_ADDR_WIDTH	= (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DCACHE_WORD_SIZE));

    // Block size in bytes
    localparam DCACHE_LINE_SIZE 	= `VX_CFG_DCACHE_LINE_SIZE;
    // Sector = mem transaction granule (= line when 1 sector/line). The mem-side
    // datapath (mem bus, fill/writeback beats, mem tag) is sized on the sector;
    // the cache line is an internal multiple of it.
    localparam DCACHE_SECTOR_SIZE   = `VX_CFG_DCACHE_SECTOR_SIZE;

    // Input request size (using coalesced memory blocks)
    localparam DCACHE_CHANNELS      = `VX_CFG_DCACHE_CHANNELS;
    localparam DCACHE_NUM_REQS	    = `VX_CFG_DCACHE_NUM_REQS;
    localparam DCACHE_NUM_BANKS     = `VX_CFG_DCACHE_NUM_BANKS;
    localparam L1_MEM_PORTS         = `VX_CFG_L1_MEM_PORTS;

    // Core request tag Id bits
    localparam DCACHE_MERGED_REQS   = (`VX_CFG_NUM_LSU_LANES * LSU_WORD_SIZE) / DCACHE_WORD_SIZE;
    localparam DCACHE_MEM_BATCHES   = `CDIV(DCACHE_MERGED_REQS, DCACHE_CHANNELS);
    localparam DCACHE_TAG_ID_BITS   = (`CLOG2(LSU_QUEUE_OUT_SIZE) + `CLOG2(DCACHE_MEM_BATCHES));

    // Core request tag bits
    localparam DCACHE_CORE_TAG_WIDTH = (UUID_WIDTH + DCACHE_TAG_ID_BITS);

    // Core request tag bits on dcache_bus_if port of VX_core (+1 for flush-arb sel bit)
    // Pre-MMU width (an LSU block's D-cache port, including the flush sel bit).
    // When VM_ENABLE is on, the dMMU widens this by DCACHE_TLB_SOURCE_BITS
    // for its internal bypass/TLB/PTW arbiter, so the cache cluster sees
    // the wider DCACHE_TAG_WIDTH below.
    localparam DCACHE_TAG_WIDTH_BASE = (DCACHE_CORE_TAG_WIDTH + 1);
    // The dMMU translates each lane in place (no serialize/deserialize). The
    // shared walker lives at the cluster and fetches PTEs through the L2 cache,
    // so the dcache tag is the base width in every mode.
    localparam DCACHE_TAG_WIDTH       = DCACHE_TAG_WIDTH_BASE;

    // Memory request data bits (mem transacts in sectors)
    localparam DCACHE_MEM_DATA_WIDTH = (DCACHE_SECTOR_SIZE * 8);

    // Memory request tag bits (computed with DCACHE_TAG_WIDTH since
    // VX_cache_cluster sees the post-arb tag width). The bypass tag encodes the
    // in-block offset at the mem granule, so it uses the sector, not the line.
`ifdef VX_CFG_DCACHE_ENABLE
    localparam DCACHE_MEM_TAG_WIDTH = cache_cluster_nc_mem_tag_width(`VX_CFG_DCACHE_MSHR_SIZE, DCACHE_NUM_BANKS, DCACHE_NUM_REQS, L1_MEM_PORTS, DCACHE_SECTOR_SIZE, DCACHE_WORD_SIZE, DCACHE_TAG_WIDTH, `VX_CFG_SOCKET_SIZE, `VX_CFG_NUM_DCACHES, UUID_WIDTH);
`else
    localparam DCACHE_MEM_TAG_WIDTH = cache_cluster_bypass_mem_tag_width(DCACHE_NUM_REQS, L1_MEM_PORTS, DCACHE_SECTOR_SIZE, DCACHE_WORD_SIZE, DCACHE_TAG_WIDTH, `VX_CFG_SOCKET_SIZE, `VX_CFG_NUM_DCACHES);
`endif

    // L1 dcache is the LLC iff neither L2 nor L3 is enabled.
    localparam DCACHE_IS_LLC        = !`VX_CFG_L2_ENABLED && !`VX_CFG_L3_ENABLED;
    // It is the point of coherence between kernels only as the one dcache,
    // shared by every core of the one socket, with no other memory client
    // beside it (the texture, ray-tracing and DXA ports join below it, the
    // raster and OM caches beside it).
    localparam DCACHE_SHARED_LLC    = DCACHE_IS_LLC && (`VX_CFG_NUM_CLUSTERS == 1)
                                   && (`VX_CFG_NUM_CORES == `VX_CFG_SOCKET_SIZE) && (`VX_CFG_NUM_DCACHES == 1)
                                   && !`VX_CFG_EXT_TEX_ENABLED && !`VX_CFG_EXT_RTU_ENABLED
                                   && !`VX_CFG_EXT_RASTER_ENABLED && !`VX_CFG_EXT_OM_ENABLED
                                   && !`VX_CFG_EXT_DXA_ENABLED;

    ////////////////////////// Tex / Tcache Parameters ////////////////////////
`ifdef VX_CFG_EXT_TEX_ENABLE
    // tex unit: per-request queue + per-request tag
    localparam TEX_REQ_TAG_WIDTH      = (UUID_WIDTH + `LOG2UP(`VX_CFG_TEX_REQ_QUEUE_SIZE));
    // core-level arb: SFU blocks -> the core's texture bus
    localparam TEX_CORE_TAG_WIDTH     = (TEX_REQ_TAG_WIDTH + arb_sel_bits(`VX_CFG_NUM_SFU_BLOCKS, 1));
    // Single socket-level arb: socket cores -> per-socket TEX units
    localparam TEX_REQ_ARB1_TAG_WIDTH = (TEX_CORE_TAG_WIDTH + arb_sel_bits(`VX_CFG_SOCKET_SIZE, `VX_CFG_NUM_TEX_CORES));

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
    // TEX format extension: a tap reads the 16-byte word holding its texel or
    // 4x4 block; the decoder at the tcache response turns it into a tap word.
    localparam TCACHE_WORD_SIZE     = 16;
`else
    localparam TCACHE_WORD_SIZE     = 4;
`endif
    localparam TCACHE_ADDR_WIDTH    = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(TCACHE_WORD_SIZE));
    localparam TCACHE_LINE_SIZE     = `VX_CFG_L2_WORD_SIZE;
    localparam TCACHE_NUM_REQS      = `VX_CFG_TCACHE_NUM_BANKS;

    // Mip levels a pass reads: one. A mip-linear sample runs as two passes of
    // the one bilinear datapath (VX_tex_core's pass replay), and the sampler
    // blends the second with the first, which waits in its hold RAM.
    localparam TEX_NUM_LEVELS       = 1;

    // Per-tex-unit memory port count (4 bilinear taps × levels × NUM_SFU_LANES)
    localparam TEX_MEM_REQS         = (4 * TEX_NUM_LEVELS * `VX_CFG_NUM_SFU_LANES);

    localparam TCACHE_BATCH_SEL_BITS = arb_sel_bits(TEX_MEM_REQS, TCACHE_NUM_REQS);
    // A descriptor fill reads the texstate's first 100 bytes as tcache words:
    // 7 of 16 bytes (an 8-byte aligned handle), or 25 of 4 bytes.
    localparam TEX_DESC_FILL_WORDS  = (TCACHE_WORD_SIZE == 16) ? 7 : 25;
    localparam TEX_DESC_FILL_K_BITS = `CLOG2(TEX_DESC_FILL_WORDS);
    // VX_tex_mem's request ids; the tcache tag adds a top id bit that marks a
    // descriptor fill's word read (its word index in the low bits)
    localparam TEX_MEM_ID_BITS    = (`LOG2UP(`VX_CFG_TEX_MEM_QUEUE_SIZE) + TCACHE_BATCH_SEL_BITS);
    localparam TCACHE_TAG_ID_BITS    = (`MAX(TEX_MEM_ID_BITS, TEX_DESC_FILL_K_BITS) + 1);
    // Core-side (tex_core's cache_bus_if) tag width.
    localparam TCACHE_TAG_WIDTH      = (UUID_WIDTH + TCACHE_TAG_ID_BITS);
    // VX_tex_mem's side of the TEX core's tcache port
    localparam TEX_MEM_CACHE_TAG_WIDTH = (UUID_WIDTH + TEX_MEM_ID_BITS);
    // Cache-side tag width = core-side + 1 bit reserved by VX_dcr_flush, so
    // a flush token can be injected without aliasing real requests.
    localparam TCACHE_BUS_TAG_WIDTH  = (TCACHE_TAG_WIDTH + 1);
    localparam TCACHE_MEM_DATA_WIDTH = (TCACHE_LINE_SIZE * 8);
    localparam TCACHE_MEM_PORTS      = 1;
    // Cache-enabled (NC_ENABLE=0, PASSTHRU=0) tag width = cache_cluster's
    // CACHE_MEM_TAG_WIDTH + per-cache arb-sel bits.
    localparam TCACHE_MEM_TAG_WIDTH  = cache_cluster_mem_tag_width(
        `VX_CFG_TCACHE_MSHR_SIZE, `VX_CFG_TCACHE_NUM_BANKS, TCACHE_MEM_PORTS, `VX_CFG_NUM_TCACHES, UUID_WIDTH);
`endif

    ////////////////////////// Raster / Rcache Parameters /////////////////////
`ifdef VX_CFG_EXT_RASTER_ENABLE
    localparam RCACHE_WORD_SIZE      = 4;
    localparam RCACHE_ADDR_WIDTH     = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(RCACHE_WORD_SIZE));
    localparam RCACHE_LINE_SIZE      = `VX_CFG_L2_WORD_SIZE;
    localparam RCACHE_NUM_REQS       = `VX_CFG_RCACHE_NUM_BANKS;

    // Per-raster-unit primitive-fetch port count: the primitive's scissor
    // rectangle (2 words) then 9 = 3 vertices × 3 attributes (edge coefficients).
    // With early-Z the record also carries the screen-space depth plane
    // {A',B',C'} that follows the 9 edge words, so the fetch is widened to 14
    // words; without early-Z it stays 11. The early-Z committed-depth read is
    // coherent with the ROP and thus goes through the OM's ocache, never the
    // rcache — so the rcache carries a single requester (the fetch unit) in
    // either build.
`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    localparam RASTER_MEM_REQS       = 14;
`else
    localparam RASTER_MEM_REQS       = 11;
`endif

    localparam RCACHE_BATCH_SEL_BITS = arb_sel_bits(RASTER_MEM_REQS, RCACHE_NUM_REQS);
    localparam RCACHE_TAG_ID_BITS    = (`LOG2UP(`VX_CFG_RASTER_MEM_QUEUE_SIZE) + RCACHE_BATCH_SEL_BITS);

    // The primitive/tile fetch unit owns a VX_mem_scheduler whose memory-side tag
    // width is UUID + CLOG2(queue_size) + batch-select bits. The scheduler runs
    // un-coalesced (LINE_SIZE defaults to WORD_SIZE), so each request is its own
    // batch: mem-tag width = UUID + CLOG2(queue_size) + arb_sel_bits(reqs,
    // channels). This matches the scheduler's internal MEM_TAG_WIDTH.
    localparam RCACHE_FETCH_TAG_WIDTH  = (UUID_WIDTH + `LOG2UP(`VX_CFG_RASTER_MEM_QUEUE_SIZE) + arb_sel_bits(RASTER_MEM_REQS, RCACHE_NUM_REQS));
    // The rcache carries only the fetch requester (early-Z reads the ocache).
    localparam RCACHE_TAG_WIDTH      = RCACHE_FETCH_TAG_WIDTH;
    // Cache-side bus width (raster_core → flush wrapper → rcache).
    localparam RCACHE_BUS_TAG_WIDTH  = (RCACHE_TAG_WIDTH + 1);
    localparam RCACHE_MEM_DATA_WIDTH = (RCACHE_LINE_SIZE * 8);
    localparam RCACHE_MEM_PORTS      = 1;
    localparam RCACHE_MEM_TAG_WIDTH  = cache_cluster_mem_tag_width(
        `VX_CFG_RCACHE_MSHR_SIZE, `VX_CFG_RCACHE_NUM_BANKS, RCACHE_MEM_PORTS, `VX_CFG_NUM_RCACHES, UUID_WIDTH);
`endif

    ////////////////////////// OM / Ocache Parameters /////////////////////////
`ifdef VX_CFG_EXT_OM_ENABLE
    localparam OCACHE_WORD_SIZE      = 4;
    localparam OCACHE_ADDR_WIDTH     = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(OCACHE_WORD_SIZE));
    localparam OCACHE_LINE_SIZE      = `VX_CFG_L2_WORD_SIZE;
    localparam OCACHE_NUM_REQS       = `VX_CFG_OCACHE_NUM_BANKS;

    // OM cores are beat-serial: the ingress emits one fragment per request and
    // the ocache drains at bank rate, so per-fragment lane width buys no fill
    // rate. Fill rate scales with NUM_OM_CORES x OCACHE_NUM_BANKS instead.
    localparam OM_CORE_LANES         = 1;

    // Per-OM-unit memory port count (3 ports × OM_CORE_LANES: depth, colour,
    // and the stencil word of a D32F_S8 texel)
    localparam OM_MEM_REQS           = (3 * OM_CORE_LANES);

    localparam OCACHE_BATCH_SEL_BITS = arb_sel_bits(OM_MEM_REQS, OCACHE_NUM_REQS);
    localparam OCACHE_TAG_ID_BITS    = (`LOG2UP(`VX_CFG_OM_MEM_QUEUE_SIZE) + OCACHE_BATCH_SEL_BITS);
    localparam OCACHE_TAG_WIDTH      = (UUID_WIDTH + OCACHE_TAG_ID_BITS);

    // Early-Z committed-depth read shares the ocache so it is coherent with the
    // OM's write-through depth stores. Each raster engine attaches one early-Z
    // depth-read requester as an additional ocache NUM_INPUTS group (OCACHE_NUM_REQS
    // ports), mirroring how OM cores attach. The reader owns a VX_mem_scheduler
    // whose mem-side tag = UUID + CLOG2(RASTER_MEM_QUEUE_SIZE) + batch-select bits;
    // the ocache cluster's internal core arbiter appends the input-select bits, so
    // the shared per-input bus tag is the wider of the OM and early-Z requesters
    // (a narrower requester zero-pads via _EX).
`ifdef VX_CFG_RASTER_EARLYZ_ENABLE
    localparam OCACHE_EARLYZ_REQS      = (4 * `VX_CFG_NUM_THREADS);
    // Per-slice reader scheduler tag (one committed-depth word per covered pixel).
    localparam OCACHE_EARLYZ_REQ_TAG_WIDTH = (UUID_WIDTH + `LOG2UP(`VX_CFG_RASTER_MEM_QUEUE_SIZE) + arb_sel_bits(OCACHE_EARLYZ_REQS, OCACHE_NUM_REQS));
    // A raster engine merges its NUM_SLICES readers onto its single ocache input
    // group; the intra-core arbiter adds slice-select bits above the reader tag.
    localparam OCACHE_EARLYZ_SLICE_SEL = `CLOG2(`VX_CFG_RASTER_NUM_SLICES);
    localparam OCACHE_EARLYZ_TAG_WIDTH = (OCACHE_EARLYZ_REQ_TAG_WIDTH + OCACHE_EARLYZ_SLICE_SEL);
    localparam OCACHE_REQ_TAG_WIDTH    = `MAX(OCACHE_TAG_WIDTH, OCACHE_EARLYZ_TAG_WIDTH);
    // OM cores + one early-Z depth reader group per raster engine.
    localparam OCACHE_NUM_INPUTS       = (`VX_CFG_NUM_OM_CORES + `VX_CFG_NUM_RASTER_CORES);
`else
    localparam OCACHE_REQ_TAG_WIDTH    = OCACHE_TAG_WIDTH;
    localparam OCACHE_NUM_INPUTS       = `VX_CFG_NUM_OM_CORES;
`endif
    // Cache-side bus width (om_core / early-Z reader → flush wrapper → ocache).
    localparam OCACHE_BUS_TAG_WIDTH  = (OCACHE_REQ_TAG_WIDTH + 1);
    localparam OCACHE_MEM_DATA_WIDTH = (OCACHE_LINE_SIZE * 8);
    localparam OCACHE_MEM_PORTS      = 1;
    localparam OCACHE_MEM_TAG_WIDTH  = cache_cluster_mem_tag_width(
        `VX_CFG_OCACHE_MSHR_SIZE, `VX_CFG_OCACHE_NUM_BANKS, OCACHE_MEM_PORTS, `VX_CFG_NUM_OCACHES, UUID_WIDTH);
`endif

    ////////////////////////// RTU / RTcache Parameters ///////////////////////
`ifdef VX_CFG_EXT_RTU_ENABLE
    localparam RTU_REQ_QUEUE_SIZE     = 4;
    localparam RTU_REQ_TAG_WIDTH      = (UUID_WIDTH + `CLOG2(RTU_REQ_QUEUE_SIZE));
    // core-level arb: SFU blocks -> the core's RTU bus
    localparam RTU_CORE_TAG_WIDTH     = (RTU_REQ_TAG_WIDTH + arb_sel_bits(`VX_CFG_NUM_SFU_BLOCKS, 1));
    // Single socket-level arb: socket cores -> per-socket RTU units
    localparam RTU_REQ_ARB1_TAG_WIDTH = (RTU_CORE_TAG_WIDTH + arb_sel_bits(`VX_CFG_SOCKET_SIZE, `VX_CFG_NUM_RTU_CORES));

    // The RTU fetches a whole CW-BVH node (one 64 B cache line) per request,
    // so its cache is line-granular: word size == line size, one port/core.
    localparam RTCACHE_WORD_SIZE     = `VX_CFG_L2_WORD_SIZE;
    localparam RTCACHE_ADDR_WIDTH    = (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(RTCACHE_WORD_SIZE));
    localparam RTCACHE_LINE_SIZE     = `VX_CFG_L2_WORD_SIZE;
    localparam RTCACHE_NUM_REQS      = 1;
    // the RTU core tags each node fetch with its context, and each spill-record
    // access with its row and, for a row wider than a line, its part (above them)
    localparam RTCACHE_SPILL_PART_BITS = `CLOG2(`MAX(1, (`VX_CFG_NUM_THREADS * 4) / RTCACHE_LINE_SIZE));
    localparam RTCACHE_TAG_ID_BITS   = 1 + `MAX(`UP(`CLOG2(`VX_CFG_RTU_NUM_CTX)),
                                            `CLOG2(`VX_RT_SPILL_ROWS) + RTCACHE_SPILL_PART_BITS);
    localparam RTCACHE_TAG_WIDTH     = (UUID_WIDTH + RTCACHE_TAG_ID_BITS);
    localparam RTCACHE_BUS_TAG_WIDTH = (RTCACHE_TAG_WIDTH + 1);
    localparam RTCACHE_MEM_DATA_WIDTH= (RTCACHE_LINE_SIZE * 8);
    localparam RTCACHE_MEM_PORTS     = 1;
    localparam RTCACHE_MEM_TAG_WIDTH = cache_cluster_mem_tag_width(
        `VX_CFG_RTCACHE_MSHR_SIZE, `VX_CFG_RTCACHE_NUM_BANKS, RTCACHE_MEM_PORTS, `VX_CFG_NUM_RTCACHES, UUID_WIDTH);
`endif

    /////////////////////////////// L1 Parameters /////////////////////////////

    // An L1 sector narrower than the L2 word rides it in a slot whose index
    // the tag carries (VX_mem_bus_widen).
    localparam L1_MEM_SLOT_BITS     = `CLOG2(`VX_CFG_L2_WORD_SIZE / `VX_CFG_L1_SECTOR_SIZE);
    localparam L1_MEM_TAG_WIDTH     = `MAX(ICACHE_MEM_TAG_WIDTH, DCACHE_MEM_TAG_WIDTH) + L1_MEM_SLOT_BITS;

    // Socket L2-facing arb (mem port 0): icache and dcache arbitrate with the
    // socket-resident units' memory ports (tcache, rtcache, DXA gmem) as peers.
    localparam ICACHE_MEM_ARB_IDX   = 0;
    localparam DCACHE_MEM_ARB_IDX   = ICACHE_MEM_ARB_IDX + 1;
    localparam TCACHE_MEM_ARB_IDX   = DCACHE_MEM_ARB_IDX + 1;
    localparam RTCACHE_MEM_ARB_IDX  = TCACHE_MEM_ARB_IDX + `VX_CFG_EXT_TEX_ENABLED;
    localparam DXA_MEM_ARB_IDX      = RTCACHE_MEM_ARB_IDX + `VX_CFG_EXT_RTU_ENABLED;
    localparam SOCKET_MEM_ARB_REQS  = 2 + `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_RTU_ENABLED + `VX_CFG_EXT_DXA_ENABLED;

    // Socket unit MMU ports (SOCKET_UNIT_MMU_ENABLE), in socket arb order.
    localparam UMMU_TCACHE_IDX      = 0;
    localparam UMMU_RTCACHE_IDX     = UMMU_TCACHE_IDX + `VX_CFG_EXT_TEX_ENABLED;
    localparam UMMU_DXA_IDX         = UMMU_RTCACHE_IDX + `VX_CFG_EXT_RTU_ENABLED;
    localparam UMMU_NUM_REQS        = `VX_CFG_EXT_TEX_ENABLED + `VX_CFG_EXT_RTU_ENABLED + `VX_CFG_EXT_DXA_ENABLED * `VX_CFG_DXA_MEM_PORTS;

`ifdef VX_CFG_EXT_DXA_ENABLE
    // A DXA read's tag says where its line lands (VX_dxa_pkg::dxa_line_tag_t:
    // its LMEM place, the offset and length of its bytes in the line) under
    // its transfer context, above the worker select of the DXA's memory port.
    localparam DXA_GMEM_TAG_WIDTH   = UUID_WIDTH + `VX_CFG_LMEM_LOG_SIZE + 2 * `CLOG2(`VX_CFG_L2_WORD_SIZE)
                                    + `LOG2UP(`VX_CFG_DXA_CONTEXTS)
                                    + arb_sel_bits(`VX_CFG_NUM_DXA_CORES, `VX_CFG_DXA_MEM_PORTS);
`else
    localparam DXA_GMEM_TAG_WIDTH   = 0;
`endif

    // Widest tag among the socket arb inputs
`ifdef VX_CFG_EXT_TEX_ENABLE
    localparam SOCKET_MEM_TAG_W1    = `MAX(L1_MEM_TAG_WIDTH, TCACHE_MEM_TAG_WIDTH);
`else
    localparam SOCKET_MEM_TAG_W1    = L1_MEM_TAG_WIDTH;
`endif
`ifdef VX_CFG_EXT_RTU_ENABLE
    localparam SOCKET_MEM_TAG_W2    = `MAX(SOCKET_MEM_TAG_W1, RTCACHE_MEM_TAG_WIDTH);
`else
    localparam SOCKET_MEM_TAG_W2    = SOCKET_MEM_TAG_W1;
`endif
    localparam SOCKET_MEM_TAG_WIDTH = `MAX(SOCKET_MEM_TAG_W2, DXA_GMEM_TAG_WIDTH);
    localparam SOCKET_MEM_ARB_TAG_WIDTH = (SOCKET_MEM_TAG_WIDTH + `CLOG2(SOCKET_MEM_ARB_REQS));

    /////////////////////////////// L2 Parameters /////////////////////////////

    // Word size in bytes
    localparam L2_WORD_SIZE         = `VX_CFG_L2_WORD_SIZE;

    // Sector = mem transaction granule (= line when 1 sector/line)
    localparam L2_SECTOR_SIZE       = `VX_CFG_L2_SECTOR_SIZE;
    // A bank serves one word per clock, a word never spans two sectors, and
    // every transfer fits the memory block that carries its data.
    `PACKAGE_ASSERT((`VX_CFG_L1_SECTOR_SIZE <= L2_WORD_SIZE) && (L2_WORD_SIZE <= L2_SECTOR_SIZE)
                 && (L2_SECTOR_SIZE <= `VX_CFG_MEM_BLOCK_SIZE) && (`VX_CFG_L3_SECTOR_SIZE <= `VX_CFG_MEM_BLOCK_SIZE))

    // Input request size — sockets (TEX/RTU/DXA traffic rides the socket ports)
    localparam SOCKET_MEM_PORTS     = NUM_SOCKETS * L1_MEM_PORTS;

    // SM groups (VX_CFG_NOC_GROUP_SIZE != 0): each group's ports reach the L2
    // through its switch, on the group's uplink lanes
    localparam NOC_GROUP_PORTS      = `VX_CFG_NOC_GROUP_SIZE * L1_MEM_PORTS;
    localparam NOC_NUM_GROUPS       = (`VX_CFG_NOC_GROUP_SIZE != 0) ? (NUM_SOCKETS / `UP(`VX_CFG_NOC_GROUP_SIZE)) : 0;
    localparam NOC_PORT_BITS        = (`VX_CFG_NOC_GROUP_SIZE != 0) ? `CLOG2(NOC_GROUP_PORTS) : 0;

    // Input request size — the sockets' ports, or their groups' lanes
    localparam L2_SOCKET_REQS       = (`VX_CFG_NOC_GROUP_SIZE != 0) ? (NOC_NUM_GROUPS * `VX_CFG_NOC_UPLINK_PORTS) : SOCKET_MEM_PORTS;

    // Cluster-resident graphics caches add dedicated L2 input slots
    // (and the geometry front end's line port, VX_CFG_EXT_GEOM_ENABLE)
    localparam L2_GFX_REQS          = `VX_CFG_EXT_RASTER_ENABLED + `VX_CFG_EXT_OM_ENABLED + `VX_CFG_EXT_GEOM_ENABLED;
    localparam L2_GFX_RASTER_IDX    = L2_SOCKET_REQS;
    localparam L2_GFX_OM_IDX        = L2_GFX_RASTER_IDX + `VX_CFG_EXT_RASTER_ENABLED;
    localparam L2_GFX_GEOM_IDX      = L2_GFX_OM_IDX + `VX_CFG_EXT_OM_ENABLED;

    // Cluster unit MMU ports (CLUSTER_UNIT_MMU_ENABLE), in L2 client order.
    localparam CMMU_RCACHE_IDX      = 0;
    localparam CMMU_OCACHE_IDX      = CMMU_RCACHE_IDX + `VX_CFG_EXT_RASTER_ENABLED;
    localparam CMMU_GEOM_IDX        = CMMU_OCACHE_IDX + `VX_CFG_EXT_OM_ENABLED;
    localparam CMMU_NUM_REQS        = `VX_CFG_EXT_RASTER_ENABLED + `VX_CFG_EXT_OM_ENABLED + `VX_CFG_EXT_GEOM_ENABLED;

    // With one cluster, an L2 and no L3, that L2 is the LLC: the device
    // walker's PTE fetches ride it through a dedicated client slot, so a
    // leaf-PTE miss is a cache lookup rather than a DRAM round trip. In
    // every other topology the walker attaches at the device (see L3_PTW_IDX).
    localparam PTW_ON_L2            = ((`VX_CFG_VM_ENABLED != 0)
                                    && (`VX_CFG_NUM_CLUSTERS == 1)
                                    && (`VX_CFG_L2_ENABLED != 0)
                                    && (`VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
    localparam L2_PTW_REQS          = PTW_ON_L2;
    localparam L2_PTW_IDX           = L2_SOCKET_REQS + L2_GFX_REQS;

    localparam L2_BANK_REQS         = SOCKET_MEM_PORTS + L2_GFX_REQS + L2_PTW_REQS;
    localparam L2_NUM_REQS          = L2_SOCKET_REQS + L2_GFX_REQS + L2_PTW_REQS;

    // The command processor's DMA enters the shared LLC on one more client
    // slot (VX_CFG_CP_ON_LLC): the cluster L2 when it is the LLC of a single
    // cluster, the L3 otherwise. The slot does not size the banks, so
    // L2_NUM_REQS / L3_NUM_REQS exclude it and *_CACHE_REQS count it.
    localparam CP_ON_L2             = ((`VX_CFG_CP_ON_LLC != 0)
                                    && (`VX_CFG_NUM_CLUSTERS == 1)
                                    && (`VX_CFG_L2_ENABLED != 0)
                                    && (`VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
    localparam CP_ON_L3             = ((`VX_CFG_CP_ON_LLC != 0) && (`VX_CFG_L3_ENABLED != 0)) ? 1 : 0;
    localparam L2_CP_IDX            = L2_NUM_REQS;
    localparam L2_CACHE_REQS        = L2_NUM_REQS + CP_ON_L2;

    localparam L2_NUM_BANKS         = `VX_CFG_L2_NUM_BANKS;
    localparam L2_MEM_PORTS         = `VX_CFG_L2_MEM_PORTS;

    // Core request tag bits (socket arb output width)
    localparam L2_SLICE_BIND        = (`VX_CFG_L2_SLICE_BIND != 0);
    localparam L2_SLICE_GRANULE     = `VX_CFG_L2_SLICE_GRANULE;
    localparam L2_TAG_WIDTH         = SOCKET_MEM_ARB_TAG_WIDTH + NOC_PORT_BITS;

    // TLB miss/fill fabric id widths. The id starts as the L1 miss-station slot
    // and each arb level prepends its grant index so fills route back exactly.
    localparam L1_TLB_ID_WIDTH       = `CLOG2(`VX_CFG_L1_TLB_MSHR_SIZE);
    // A socket exposes two L1 MMUs (dtlb + itlb), regardless of SOCKET_SIZE, plus
    // the unit MMU when present, each driving one bus into the socket TLB arbiter.
`ifdef SOCKET_UNIT_MMU_ENABLE
    localparam SOCKET_NUM_MMUS       = 3;
`else
    localparam SOCKET_NUM_MMUS       = 2;
`endif
    localparam TLB_SOCKET_ID_WIDTH   = L1_TLB_ID_WIDTH + arb_sel_bits(SOCKET_NUM_MMUS, 1);
    // The cluster TLB's clients: every socket, plus the cluster unit MMU.
`ifdef CLUSTER_UNIT_MMU_ENABLE
    localparam CLUSTER_NUM_TLB_PORTS = NUM_SOCKETS + 1;
`else
    localparam CLUSTER_NUM_TLB_PORTS = NUM_SOCKETS;
`endif
    // Socket s (the cluster unit MMU at s = NUM_SOCKETS) feeds cluster TLB
    // lookup port s % L2_TLB_NUM_PORTS, through that port's arbiter.
    localparam L2_TLB_NUM_PORTS      = `VX_CFG_L2_TLB_NUM_PORTS;
    localparam L2_TLB_PORT_INPUTS    = `CDIV(CLUSTER_NUM_TLB_PORTS, L2_TLB_NUM_PORTS);
    localparam TLB_CLUSTER_ID_WIDTH  = TLB_SOCKET_ID_WIDTH + arb_sel_bits(L2_TLB_PORT_INPUTS, 1);
    localparam L2_TLB_SLOT_WIDTH     = `CLOG2(`VX_CFG_L2_TLB_MSHR_SIZE);
    // Device-level walker: cluster L2-TLB miss buses arb into one walker.
    localparam TLB_DEV_ID_WIDTH      = L2_TLB_SLOT_WIDTH + arb_sel_bits(`VX_CFG_NUM_CLUSTERS, 1);

    // Memory request data bits (mem transacts in sectors)
    localparam L2_MEM_DATA_WIDTH	= (L2_SECTOR_SIZE * 8);

    // Memory request tag bits
`ifdef VX_CFG_L2_ENABLE
    localparam L2_MEM_TAG_WIDTH     = `MAX(cache_mem_tag_width(`VX_CFG_L2_MSHR_SIZE, L2_NUM_BANKS, L2_MEM_PORTS, UUID_WIDTH), cache_bypass_tag_width(L2_CACHE_REQS, (L2_SLICE_BIND ? 1 : L2_MEM_PORTS), L2_SECTOR_SIZE, L2_WORD_SIZE, L2_TAG_WIDTH)) + 1;
`else
    localparam L2_MEM_TAG_WIDTH     = cache_bypass_tag_width(L2_CACHE_REQS, L2_MEM_PORTS, L2_SECTOR_SIZE, L2_WORD_SIZE, L2_TAG_WIDTH);
`endif

    // L2 is the LLC iff L2 is enabled and L3 is not.
    localparam L2_IS_LLC            = `VX_CFG_L2_ENABLED && !`VX_CFG_L3_ENABLED;
    // Every memory client of a cluster reaches memory through its L2.
    localparam L2_SHARED_LLC        = L2_IS_LLC && (`VX_CFG_NUM_CLUSTERS == 1);
    // The level below the dcache is the point of coherence unless it is an L2
    // that is not the shared LLC: replicated, or above an L3 (an L3 always is;
    // memory always is).
    localparam DCACHE_NEXT_IS_POC   = !`VX_CFG_L2_ENABLED || L2_SHARED_LLC;

    /////////////////////////////// L3 Parameters /////////////////////////////

    // Word size in bytes (= L2 mem transaction granule = L2 sector)
    localparam L3_WORD_SIZE	        = L2_SECTOR_SIZE;

    // Sector = mem transaction granule (= line when 1 sector/line)
    localparam L3_SECTOR_SIZE       = `VX_CFG_L3_SECTOR_SIZE;

    // Input request size
    // The device-level walker attaches its PTE fetches as one more LLC
    // client on the last requestor slot, unless a single cluster's L2 is
    // the LLC (PTW_ON_L2) and carries them instead.
    localparam L3_PTW_IDX           = `VX_CFG_NUM_CLUSTERS * L2_MEM_PORTS;
    localparam L3_NUM_REQS	        = `VX_CFG_NUM_CLUSTERS * L2_MEM_PORTS
                                    + ((`VX_CFG_VM_ENABLED != 0) && (PTW_ON_L2 == 0) ? 1 : 0);
    localparam L3_CP_IDX            = L3_NUM_REQS;
    localparam L3_CACHE_REQS        = L3_NUM_REQS + CP_ON_L3;
    localparam L3_NUM_BANKS         = `VX_CFG_L3_NUM_BANKS;
    localparam L3_MEM_PORTS         = `VX_CFG_L3_MEM_PORTS;

    // Core request tag bits
    localparam L3_TAG_WIDTH	        = L2_MEM_TAG_WIDTH;

    // Memory request data bits (mem transacts in sectors)
    localparam L3_MEM_DATA_WIDTH	= (L3_SECTOR_SIZE * 8);

    // Memory request tag bits
`ifdef VX_CFG_L3_ENABLE
    localparam L3_MEM_TAG_WIDTH     = cache_nc_mem_tag_width(`VX_CFG_L3_MSHR_SIZE, L3_NUM_BANKS, L3_CACHE_REQS, L3_MEM_PORTS, L3_SECTOR_SIZE, L3_WORD_SIZE, L3_TAG_WIDTH, UUID_WIDTH);
`else
    localparam L3_MEM_TAG_WIDTH     = cache_bypass_tag_width(L3_CACHE_REQS, L3_MEM_PORTS, L3_SECTOR_SIZE, L3_WORD_SIZE, L3_TAG_WIDTH);
`endif
    // L3 is the LLC whenever it is enabled.
    localparam L3_IS_LLC            = `VX_CFG_L3_ENABLED;
    localparam L3_SHARED_LLC        = L3_IS_LLC;

    // CP DMA port into the LLC client slot: one LLC word per request. The
    // slot tag carries the port's tag plus a fence marker.
    localparam CP_MEM_DATA_SIZE     = (CP_ON_L2 != 0) ? L2_WORD_SIZE : L3_WORD_SIZE;
    localparam CP_MEM_ADDR_WIDTH    = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(CP_MEM_DATA_SIZE);
    localparam CP_SLOT_TAG_WIDTH    = (CP_ON_L2 != 0) ? L2_TAG_WIDTH : L3_TAG_WIDTH;
    localparam CP_MEM_TAG_WIDTH     = CP_SLOT_TAG_WIDTH - UUID_WIDTH - 1;

    ///////////////////////////////////////////////////////////////////////////

    localparam VX_MEM_PORTS =           L3_MEM_PORTS;
    localparam VX_MEM_BYTEEN_WIDTH =    L3_SECTOR_SIZE;
    localparam VX_MEM_ADDR_WIDTH =      (`VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L3_SECTOR_SIZE));
    localparam VX_MEM_DATA_WIDTH =      (L3_SECTOR_SIZE * 8);
    localparam VX_MEM_TAG_WIDTH =       L3_MEM_TAG_WIDTH;

    ///////////////////////// Miscaellaneous functions ////////////////////////

    function automatic logic [SFU_WIDTH-1:0] op_to_sfu_type(
        input logic [INST_OP_BITS-1:0] op_type
    );
        case (op_type)
            INST_SFU_CSRRW,
            INST_SFU_CSRRS,
            INST_SFU_CSRRC: op_to_sfu_type = SFU_CSRS;
            default: op_to_sfu_type = SFU_WCTL;
        endcase
    endfunction

    function automatic logic [NUM_REGS_BITS-1:0] make_reg_num(input logic [REG_TYPE_BITS-1:0] rtype, logic [RV_REGS_BITS-1:0] idx);
        return (NUM_REGS_BITS'(rtype) << RV_REGS_BITS) | NUM_REGS_BITS'(idx);
    endfunction

    function automatic logic [REG_TYPE_BITS-1:0] get_reg_type(input logic [NUM_REGS_BITS-1:0] reg_num);
        return REG_TYPE_BITS'(reg_num >> RV_REGS_BITS);
    endfunction

    function automatic logic [RV_REGS_BITS-1:0] get_reg_idx(input logic [NUM_REGS_BITS-1:0] reg_num);
        return reg_num[RV_REGS_BITS-1:0];
    endfunction

    function automatic logic [UUID_WIDTH-1:0] get_uop_uuid(input logic [UUID_WIDTH-1:0] uuid, input logic [UOP_CTR_W-1:0] uop_idx);
    `ifdef UUID_ENABLE
        logic [31:0] uuid_lo = {uop_idx[0 +: UOP_CTR_W], uuid[0 +: (32 - UOP_CTR_W)]};
        return {uuid[UUID_WIDTH-1:32], uuid_lo};
    `else
        return uuid;
    `endif
    endfunction

endpackage

`IGNORE_UNUSED_END

`endif // VX_GPU_PKG_VH
