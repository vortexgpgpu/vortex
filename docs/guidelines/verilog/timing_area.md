# Timing, area and the IP library

### V-TA-1 · SHOULD · Moderate logic depth
- Keep combinational depth moderate, balancing latency with synthesis portability.
- The timing-closure baseline is the U55C prototyping board at 300 MHz; paths must stay short enough to meet it.
- When a cross-module path fails timing, the register goes in the module that owns the interface ([V-IF-2](interfaces.md)).

Why: the deepest path anyone adds sets Fmax for every configuration.
Check: Beacon ([X-EV-4](../shared/evidence.md)); `fpga_gate` nightly.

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
Check: review.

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
