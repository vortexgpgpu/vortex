# Timing, area and the IP library

### V-TA-1 · SHOULD · Moderate logic depth
- Keep combinational depth moderate, balancing latency with synthesis portability.
- Fmax is estimated on the ASIC flow first (the `asic` platform of `ci/testcases/logic_gate.yaml`). The U55C test board at 300 MHz is the secondary bar: a path must still close there for the design to be tested.
- When a cross-module path fails timing, the register goes in the module that owns the interface ([V-IF-2](interfaces.md)).

Why: the deepest path anyone adds sets Fmax for every configuration.
Check: Beacon ([X-EV-4](../shared/evidence.md)); `asic_gate` and `fpga_gate` nightly.

### V-TA-2 · SHOULD · FPU IP latency moves as one
- On `FPU_TYPE_DSP`, a Vivado floating-point IP's `C_Latency` (`hw/scripts/xilinx_ip_gen.tcl`), the matching `VX_CFG_*_LATENCY` and the SimX timing change together; the `STATIC_ASSERT`s in `hw/rtl/fpu/VX_f*_unit.sv` check the first two.
- Every IP is already at Vivado's maximum latency (FMA 16, div 28, sqrt 28, mul 8, add 11); only FMA with `Full_Usage` (19, more DSPs) has headroom.

Why: a latency moved on one side only is a cycle mismatch or an elaboration failure.
Check: the `STATIC_ASSERT`s; `sim_gate`.

### V-LIB-1 · SHOULD · Reuse the hardware IP library
- Before writing new RTL, consult [hw/rtl/libs/](../../../hw/rtl/libs/) and its reference [hardware_library.md](../../hardware_library.md):
  - elastic buffers and flow control;
  - arbiters;
  - mux/demux;
  - stream fork, join, pack and dispatch;
  - crossbars and interconnect;
  - encoders and decoders;
  - arithmetic;
  - RAM and FIFO primitives;
  - memory adapters;
  - bit manipulation.
- Instantiate an existing module rather than hand-rolling equivalent logic.
- If a primitive is genuinely missing, add it to the library rather than embedding a one-off in a block.

Why: the library carries consistent valid/ready semantics and FPGA/ASIC support and is already verified; re-implementation invites subtle handshake and timing bugs.

### V-LIB-2 · MUST · Memories go through `VX_dp_ram` / `VX_sp_ram`
- Never hand-write a RAM array.
- Choose the read form the design needs. A combinational read (`OUT_REG=0`) of a block-RAM-sized `VX_dp_ram` becomes block RAM through the synthesis flows' RAM fold, which computes its address one cycle early from the registers that feed it, wherever they are.
- Keep that address computable:
  - drive it from registers on the RAM's clock, through assigns, ports, interfaces and functions;
  - not from a top-level input or an `always_comb` block;
  - connect the modules on its path by name;
  - give a RAM whose read form is a parameter one instantiation per form, since the fold edits the instantiation every instance shares.
- `<src>/ram_fold.rpt` names every RAM the fold kept and why. See [Block RAM and asynchronous reads](../../hardware_library.md#block-ram-and-asynchronous-reads).

Why: a hand-written array or an uncomputable address leaves block RAM and costs thousands of LUTs.
Check: review; the RAM-fold report; Beacon's memory placement in `beacon_area.txt`.

### V-LIB-3 · MUST · A library change keeps every existing user correct
- A change under `hw/rtl/libs/` comes with an equivalence argument for every existing user, or adds a parameter whose default keeps the old behaviour.
- `VX_dp_ram` and `VX_sp_ram` evolve together.

Why: a library module is instantiated across the whole design; a local improvement can break a distant user.
Check: review; Beacon on the DUTs that instantiate it.

### V-LIB-4 · SHOULD · One RAM port where one access a cycle is enough
Use `VX_sp_ram` unless the design needs a read and a write in the same cycle.

Why: a second port is free in an FPGA block RAM, but nearly doubles the macro on an ASIC (`hw/syn/yosys/sram_cost.py`).
Check: `sram_area_um2` of `ci/logic_gate.py --tool beacon_asic`.
