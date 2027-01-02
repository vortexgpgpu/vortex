# Vortex Microarchitecture

### Vortex GPGPU Execution Model

Vortex uses the SIMT (Single Instruction, Multiple Threads) execution model with a single warp issued per cycle.

- **Threads**
  - Smallest unit of computation
  - Each thread has its own register file: 32 x registers, which hold integer
    and FP values (the FPU is Zfinx: there are no f registers); 64, 128 or 256
    with [register windows](register_windows.md) (`VX_CFG_NUM_RV_REGS`)
  - Threads execute in parallel
- **Warps**
  - A logical cluster of threads
  - Each thread in a warp execute the same instruction
    - The PC is shared; maintain thread mask for Writeback
  - Warp's execution is time-multiplexed at log steps
    - Ex. warp 0 executes at cycle 0, warp 1 executes at cycle 1

### Base ISA

- RV32IM or RV64IM, with A (`VX_CFG_EXT_A_ENABLE`) and C
  (`VX_CFG_EXT_C_ENABLE`) optional
- Floating point is Zfinx (Zdinx at XLEN 64, Zhinxmin for half conversions):
  FP values live in the x registers. The F and D extensions are not
  implemented: there are no f registers, FP loads and stores, or FP-integer
  moves, and those encodings raise an illegal-instruction exception
  ([floating_point_unit.md](floating_point_unit.md)). Kernels build for
  `rv32ima_zfinx`/`ilp32` or `rv64ima_zdinx`/`lp64`.
- 32 x registers per thread, or 64, 128 or 256 through register windows (below)

### Vortex RISC-V ISA Extension

- **Thread Mask Control**
  - Control the number of warps to activate during execution
  - `TMC` *count*: activate count threads
- **Warp Scheduling**
  - Control the number of warps to activate during execution
  - `WSPAWN` *count, addr*: activate count warps and jump to addr location
- **Control-Flow Divergence**
  - Control threads activation when a branch diverges
    - `SPLIT` *taken, predicate*: apply predicate thread mask and save current state into IPDOM stack
    - `JOIN`: pop IPDOM stack to restore thread mask
    - `PRED` *predicate, restore_mask*: thread predicate instruction
- **Warp Synchronization**
  - `BAR` *id, count*: stall warps entering barrier *id* until count is reached ([Barrier Unit](barrier_unit.md))
- **Register Windows** (every build with `VX_CFG_NUM_RV_REGS` 64, 128 or 256; none at 32, [register_windows.md](register_windows.md))
  - `vx_rwin` *wd, ws1, ws2, ws3*: set the warp's window per register field; a field `f` under window `w` names `x(32w + f)`
  - `vx_rpfx` *wd, ws1, ws2, ws3*: the same for the warp's next instruction only
- **Tensor core** (`VX_CFG_EXT_TCU_ENABLE`, [tensor_core_wgmma_engine.md](tensor_core_wgmma_engine.md))
  - `vx_wmma` *rd, rs1, rs2*: warp MMA on the register groups its fields name (C/D, A, B)
  - `vx_wgmma` *rd, flags*: warpgroup MMA into the accumulator group `rd` names, A and B from shared memory or A from `x56`–`x59`
- The other custom instructions, by opcode: [custom_accelerator_isa_extensions.md](custom_accelerator_isa_extensions.md#opcode-map)

### Vortex Pipeline/Datapath

![Image of Vortex Microarchitecture](../assets/img/vortex_microarchitecture.png)

Vortex has a 6-stage pipeline:

- **Schedule**
  - Warp Scheduler
    - Schedule the next PC into the pipeline
    - Track stalled, active warps
  - IPDOM Stack
    - Save split/join states for divergent threads
  - Inflight Tracker
    - Track in-flight instructions

- **Fetch**
  - Retrieve instructions from memory
  - Handle I-cache requests/responses
  - Hit in a per-slice fetch L0 (`VX_CFG_ICACHE_L0_ENABLE`) before the I-cache
  - With register windows and no C extension, fetch an aligned 8-byte word, so decode can take a window write and the instruction after it together ([register_windows.md](register_windows.md))
- **Decode**
  - Decode fetched instructions
  - Notify warp scheduler on control instructions
  - With register windows, apply the warp's windows to the register fields and consume window writes, which never reach the IBuffer
- **Issue**
  - IBuffer
    - Store decoded instructions in separate per-warp queues
  - Scoreboard
    - Track each warp's registers with a write in flight: a busy bit per
      register up to 128 registers, a 12-entry table of 8-register sectors at
      256 ([register_file.md](register_file.md))
    - Check register use for decoded instructions
  - Operands Collector
    - Fetch the operands for issued instructions from the register file
    - Each collector holds `VX_CFG_GPR_ROWS` warp-register rows; the warps
      resident are those whose register sets fit at the kernel's register
      count ([register_file.md](register_file.md))
    - Zero the register file after reset, before the first instruction
      ([register_file.md](register_file.md))
  - Dispatch credits

    ![The scoreboard takes a dispatch credit at issue; an ALU op past its 4-entry queue waits in the slice's collector output register, holding the slice's later ops; the unit returns the credit when it takes an op from its queue](../assets/img/dispatch_credits.svg)

    - The scoreboard issues to a unit only while it holds a credit; the unit
      returns it when it takes the op from its dispatch queue
      (`VX_CFG_DISPATCH_QUEUE_SIZE` entries); a unit narrower than a SIMD
      slice of more than 12 lanes takes the op as its last packet enters
      the lane dispatcher's output register, or a cycle later for an op of
      one packet. The LSU, SFU and TCU hold one credit per entry.
    - The ALU and the FPU hold `VX_CFG_DISPATCH_ALU_CREDITS` and
      `VX_CFG_DISPATCH_FPU_CREDITS`: 8 with 8 or more warps per issue slice,
      else the queue depth. The credits past the queue cover the operand read
      between issue and the queue. An op past its queue's depth waits in the
      slice's one collector output register until its queue frees an entry;
      the slice's later ops, for every unit, wait behind it.
    - Snapshot, 2026-12-09 (rtlsim, 1 core, 16 warps, 18 kernels at 4 and 16
      threads, against credits equal to the queue depth): 6.7% fewer cycles on
      geomean (madmax -41%, softmax -21%, stencil3d -20%); worst sgemv-nt16
      +5.3% (+5.4% at `VX_CFG_L1_LINK_LATENCY=1`, -1.2% at 2) and sgemmx-nt16
      +4.3%. `asic_gate` `core` (8 threads, 8 warps): cell area +0.004%, Fmax
      988 vs 980 MHz.
- **Execute**
  - ALU Unit
    - Handle arithmetic and branch operations
    - Votes and shuffles span the warp, also with fewer ALU lanes than threads
      (a warp of `NUM_THREADS / NUM_ALU_LANES` packets):
      - a vote's packets are held until the last one completes the result;
      - a shuffle (SHFL) on a warp of one SIMD slice is done at dispatch, where
        the warp is whole: `VX_dispatcher` turns each thread's select operand
        into its source lane ahead of the ALU's queue, and `VX_lane_dispatch`
        reads `rs1` from that lane as it cuts each packet, so a shuffle costs
        the cycles of any other ALU operation. The thread mask, the source
        lanes and `rs1` leave the queue from an output register, which keeps
        the network out of the queue's read path;
      - with `SIMD_WIDTH < NUM_THREADS` the slices arrive one by one, and the
        ALU holds a shuffle's packets as it does a vote's.

    ![One SIMD slice: the dispatcher resolves each thread's source lane and the lane dispatch reads rs1 from it as it cuts the packets; several slices: the ALU collects the packets and replays them shuffled](../assets/img/shfl_warp_reach.svg)
  - FPU Unit
    - Handle floating-point operations on the x registers (Zfinx, Zdinx,
      Zhinxmin); see [floating_point_unit.md](floating_point_unit.md)
  - LSU Unit
    - Handle load/store operations
  - SFU Unit
    - Handle warp control operations
    - Handle Control Status Registers (CSRs) operations
  - TCU Unit
    - Execute warp and warpgroup matrix instructions or [UMMA with tensor memory](tensor_memory.md)
    - See [tensor_core_wgmma_engine.md](tensor_core_wgmma_engine.md); its
      dot-product unit is in
      [tensor_core_fused_dot_product_unit.md](tensor_core_fused_dot_product_unit.md)
  - Packet contiguity: an instruction is dispatched as one packet per SIMD
    slice or pass (`sop` through `eop`). Each execution unit's dispatch port
    receives an instruction's packets back to back and in order, with no other
    instruction's packets between them; operand collection and lane dispatch
    guarantee it, and a simulation assertion at lane dispatch's outputs checks
    it. A unit may therefore keep one open instruction per block.
- **Commit**
  - Write result back to the register file and update the Scoreboard.
  - One writeback beat per issue slice per cycle, granted by fixed priority:
    FPU, ALU, LSU, SFU, TCU. The FPU goes first because each of its results
    holds one of its few tags until it commits.
  - A unit with fewer lanes than a SIMD slice (`NUM_*_LANES` < `SIMD_WIDTH`)
    runs each slice of an instruction in several passes; its lane gather holds
    the earlier passes and commits the slice in one writeback beat, with the
    pass that completes it.

### Core partitioning

The core splits its warps among parallel pipelines by warp id:
`VX_CFG_FETCH_WIDTH` frontend slices (`wid mod FW`), `VX_CFG_ISSUE_WIDTH` issue
slices (`wid mod IW`), and B blocks per execution unit (`wid mod B`). The
widths select the structure: IW compute slices when every width is equal, FW
frontend slices behind a combinational frontend crossbar otherwise, and a
stage-sliced issue/execute/commit when some unit has fewer blocks than issue
slices. CTA launch, barriers, warp retirement, the shared SFU/TCU services and
the memory system stay core-wide. See
[core_partitioning.md](core_partitioning.md).

### Vortex clustering architecture
- Sockets
  - Grouping multiple cores sharing L1 cache
- Clusters
  - Grouping of sockets sharing L2 cache

### Vortex Cache Subsystem
More details about the cache subsystem are provided [here](cache_subsystem.md).
