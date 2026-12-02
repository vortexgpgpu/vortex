# Clocks, resets and power

Vortex below the AFU is one clock domain with a synchronous reset, and no gated clock is live. These rules keep it that way where it matters, and keep clock gating, power gating and a second clock possible later without a retrofit. The change-impact classifier raises any new clock, gated clock, latch, negative edge or asynchronous reset to R3 (`clocking`).

## Reset

### V-CRP-1 · MUST · Synchronous, active-high reset named `reset`
- State registers reset synchronously: `always @(posedge clk)` with `if (reset)`.
- No asynchronous reset below the platform boundary. An asynchronous reset that arrives from the platform is synchronized there, through a library primitive.

Why: one reset style keeps every flow's timing and reset analysis simple, and matches the whole existing design.
Check: the `clocking` detector (`posedge reset`); review.

### V-CRP-2 · SHOULD · Reset control state, not the datapath
- Reset what decides behaviour: valid bits, FSM state, counters, credits, pointers.
- Do not reset datapath registers whose content is qualified by a valid bit.
- A partial reset is stated where the register is declared (for example `RESETW` on `VX_pipe_register`).

Why: datapath reset costs area and reset-net routing, most of all on ASIC, and buys nothing when a valid bit already guards the data.
Check: review (rtl-review: every state register that gates `valid` resets).

### V-CRP-3 · SHOULD · Reset fan-out goes through `VX_reset_relay`
A reset that fans out across a hierarchy boundary, or to many registers, goes through `VX_reset_relay` (or the `RESET_RELAY` macro), not a raw wire.

Why: a raw high-fan-out reset becomes the critical path at large configurations.
Check: review; Beacon or synthesis when the reset net shows up as a deep path.

### V-CRP-4 · SHOULD · A unit that needs more than one reset cycle says so
A unit that needs several reset cycles (RAM initialisation, a relay chain, a multi-stage pipeline reset) states its minimum reset length. The top-level reset length covers the maximum.

Why: a reset that is too short leaves state undefined only in the configurations that are large enough to need the relay.
Check: review; a `STATIC_ASSERT` where the length is a parameter.

## Clocks and clock gating

### V-CRP-5 · MUST · No logic on a clock
- RTL never builds a clock from logic: no AND, OR or MUX on `clk`, no divided or derived clock, no clock used as data.
- The one way to gate a clock is `VX_clockgate`, under V-CRP-7.

Why: a logic-driven clock creates skew and timing paths that no flow analyses correctly; on FPGA it is not even a clock net.
Check: the `clocking` detector; review.

### V-CRP-6 · SHOULD · Write enables as enables
Write a register that loads only under a condition as `if (en) q <= d;`, not as `q <= en ? d : q;` spread across logic. ASIC flows turn such enables into clock-gating cells automatically, and FPGA flows map them to clock-enable pins.

Why: this is fine-grain clock gating for free, with no clock in the RTL.
Check: review.

### V-CRP-7 · MUST · Coarse clock gating is functionally invisible and off by default
A whole unit, core or cluster gated through `VX_clockgate` follows all of these:
1. **Behind a knob that defaults off.** With the knob off, `VX_clockgate` is not instantiated, and the design is identical ([X-CFG-4](../shared/configuration.md)).
2. **The parent owns the enable.** The enable is computed in the parent, from the unit's registered `busy` output and the registered `valid`s of its input interfaces, never from the unit's internals. Reset forces the enable on.
3. **Nothing is lost while the clock is off.** Every interface into the gated unit backpressures, or its owner holds, until the clock is back; no request is dropped or duplicated.
4. **The wake latency is stated.** If it is more than zero cycles, SimX models it ([X-EV-3](../shared/evidence.md)).
5. **It is tested under traffic.** One case gates and wakes the unit while requests arrive. An assertion checks that no `valid` enters the unit's interfaces while its enable is low.

Why: a gated unit that misses a request hangs or corrupts only under the idle timing that tests rarely produce.
Check: review; the gating test case; Beacon with the knob off (identity) and on (the enable path's depth).

### V-CRP-8 · MUST · Every flow converts gated clocks, or refuses them
- An FPGA flow that builds a design with clock gating enables gated-clock conversion, so the enable moves onto the clock-enable pins of the registers, RAMs and DSPs it drives. It also runs a pre-opt check that fails the build if any clock is still driven by logic. The FireSim flow (`FireSimFabricClockGate`, [firesim_integration.md](../../designs/firesim_integration.md)) is the reference.
- An ASIC flow declares clock-gating checks in its constraints.
- A flow that can do neither rejects the clock-gating knob.

Why: without conversion, the latch and AND of `VX_clockgate` become a logic-driven clock on FPGA (V-CRP-5).
Check: the pre-opt check in each flow; review of the flow scripts.

### V-CRP-9 · MUST · One clock below the AFU; a second clock only through a library CDC primitive
- Everything below the AFU runs on `clk`.
- A second clock is added only at a platform boundary, through a clock-domain-crossing primitive in `hw/rtl/libs/`:
  - a two-flop synchronizer for one control bit;
  - an asynchronous FIFO or a handshake for a bus.
- No logic sits between the source domain and the first synchronizer flop.
- The primitive ships with its constraints (`ASYNC_REG`, `set_max_delay -datapath_only`, clock groups).
- No such primitive exists yet. It is added to the library, with its constraints and a test, before its first use.

Why: an unsynchronized crossing fails rarely and only in silicon or on the board; the library primitive is the one place it is done right.
Check: the `clocking` detector; review.

## Power domains

### V-CRP-10 · SHOULD · Units that may be power-gated stay power-gating ready
There is no power-domain intent today (no UPF, no isolation cells). A unit that is a candidate for power gating keeps these properties so that one can be added without a redesign:
- **Candidates:** an extension unit (TCU, RTU, DXA, raster, OM, TEX) or a whole core.
- **Registered outputs:** every output is registered at the unit's boundary ([V-IF-2](interfaces.md), [V-ISO-4](pipeline_isolation.md)), so an isolation clamp never sits on a combinational path.
- **Quiesce handshake:** a registered `busy`/idle output, and a drain sequence the parent can drive (the same handshake V-CRP-7 needs).
- **Private state:** no other unit reads its state combinationally.
- **Its own reset:** the unit can be re-initialised alone.
- **Reloadable configuration:** its DCR/CSR state is re-programmable after power-up, or held outside the domain.

UPF, isolation and retention belong in the ASIC flow (`hw/syn/synopsys`), never in RTL, when a tapeout target needs them.

Why: retrofitting a quiesce handshake or removing a combinational read across a unit boundary is expensive once other units depend on it.
Check: review.
