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

### V-CRP-7 · MUST · Coarse clock gating is functionally invisible and off by default
A unit, core or cluster gated through `VX_clockgate`:
1. sits behind a knob that defaults off; with it off, `VX_clockgate` is not instantiated ([X-CFG-4](../shared/configuration.md));
2. gets its enable from the parent, built from the unit's registered `busy` and its inputs' registered `valid`s; reset forces it on;
3. loses nothing while gated: every input backpressures or holds;
4. states its wake latency, which SimX models ([X-EV-3](../shared/evidence.md));
5. has a case that gates and wakes it under traffic, and an assertion that no `valid` enters while the enable is low.

Why: a gated unit that misses a request fails only under idle timing that tests rarely produce.
Check: the gating case; Beacon with the knob off (identity) and on.

### V-CRP-8 · MUST · Every flow converts gated clocks, or refuses them
An FPGA flow converts gated clocks onto clock-enable pins and fails if a logic-driven clock remains (reference: `FireSimFabricClockGate`, [firesim_integration.md](../../designs/firesim_integration.md)); an ASIC flow declares clock-gating checks; any other flow rejects the knob.

Why: unconverted, `VX_clockgate` is a logic-driven clock on FPGA (V-CRP-5).
Check: each flow's pre-opt check.

### V-CRP-9 · MUST · One clock below the AFU; a second clock only through a library CDC primitive
Everything below the AFU runs on `clk`. A second clock enters only at a platform boundary, through a `hw/rtl/libs/` crossing primitive (two-flop synchronizer for a bit, asynchronous FIFO or handshake for a bus) that ships with its constraints and a test; no logic sits before its first flop. None exists yet; it is added before its first use.

Why: an unsynchronized crossing fails rarely, and only on the board or in silicon.
Check: the `clocking` detector.

## Power domains

### V-CRP-10 · SHOULD · Units that may be power-gated stay power-gating ready
An extension unit (TCU, RTU, DXA, raster, OM, TEX) or a core keeps: registered outputs ([V-IF-2](interfaces.md)), a registered `busy` with a parent-driven drain (as V-CRP-7), no combinational reads of its state by other units, its own reset, and re-programmable DCR/CSR state. UPF, isolation and retention go in the ASIC flow, never in RTL.

Why: retrofitting a quiesce handshake or removing a combinational read across a unit boundary is expensive once other units depend on it.
