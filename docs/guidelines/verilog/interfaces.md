# Interfaces and handshakes

### V-IF-1 · SHOULD · Interface shapes
- **With backpressure:** use `valid`, `data` and `ready`. The master drives `valid` and `data`; the slave drives `ready`.
- **Without backpressure:** use `valid` and `data` only.

```verilog
interface VX_dispatch_if ();
    logic      valid;
    dispatch_t data;
    logic      ready;
    modport master (output valid, output data, input  ready);
    modport slave  (input  valid, input  data, output ready);
endinterface
```

Why: one protocol shape lets the library's buffers, arbiters and slices connect to any unit.

### V-IF-2 · MUST · The owner registers its own interface; no other module does
- **Who owns a signal.** A module owns the signals it drives on an interface (a master port's `valid`/`data`, a slave port's `ready`) if and only if it contains the combinational logic that produces them. Combinationally routing a sub-module's port onward (a `VX_mem_bus_connect`, a rename, a passthrough wire) does not transfer ownership.
- **The owner registers.** The owner exports every signal it drives fully registered at its own output boundary: through its own `*_OUT_BUF` knob at a registered depth, a `VX_elastic_buffer`, or a `VX_*_bus_slice` on its own output.
- **Nobody else registers.** It is illegal for any other module to register (slice or buffer) an interface it does not own. That forbids a `.slave` consumer re-registering its incoming bus, and a parent inserting a slice on a sub-module's port it merely routes.
- **Timing fixes follow ownership.** When a path off an interface fails timing, the register belongs in the owning module's output: raise its `*_OUT_BUF`, or add the slice inside it.

Why: registering another module's signals desynchronizes that endpoint from every other endpoint of a shared broadcast or fork, breaking the delivery contract, and hides the retiming from the module that owns the route.
Check: review (rtl-review skill); Beacon shows the cross-module depth.

### V-IF-3 · SHOULD · A new component lives in its owner
- It sits in the smallest block that contains all its clients and its private state, on an interface that block already has.
- None of its per-cycle paths crosses a slice or partition boundary that placing it inside that block would avoid.

Why: a component placed above its owner sends its per-cycle traffic out of the slice and back, which costs timing on the boundaries that partitioning and pblocks cut.
Check: review (rtl-review skill).

### V-HS-1 · MUST · `valid` never depends combinationally on `ready` of the same interface
Why: a ready→valid path forms a combinational loop across modules as soon as the other side does the reverse, and it makes the master's output timing depend on the consumer.
Check: review; Verilator loop warnings when a loop closes.

### V-HS-2 · MUST · A stalled transfer holds
- While `valid && !ready`, `valid` stays high and `data` stays stable.
- A transfer fires only on `valid && ready`; nothing is dropped or duplicated on a stall.
- Look for a fire condition that ignores `ready`.

Why: every library buffer and arbiter assumes this; one violation corrupts data far from its source.
Check: review; protocol assertions where the owner has them ([V-AS-1](#v-as-1--should--assertion-macros)).

### V-HS-3 · SHOULD · Arbiters are fair and hold their grant while the winner is stalled
- An arbiter cannot starve a requester that keeps its request held.
- Its grant does not change while the winner is stalled, unless the protocol explicitly allows it.

Why: starvation and mid-transfer grant changes are the usual source of hangs and of interleaved packets.

### V-HS-4 · MUST · Tags cover every outstanding request
A response tag or ID is wide enough for every request that can be outstanding (MSHR, bank, port index), on both read and write paths.

Why: an aliased tag returns data to the wrong requester.
Check: review; a `STATIC_ASSERT` on the width where it is derived.

### V-AS-1 · SHOULD · Assertion macros
- `` `RUNTIME_ASSERT(cond, ("%t: invalid a; a=0x%0h", $time, a)) `` checks a run-time invariant. It expands to its own `always` block.
- `` `STATIC_ASSERT(cond, ("invalid parameter: N=%0d", N)) `` checks a parameter or localparam.
- A `STATIC_ASSERT` holds in synthesis too: there it is an elaboration-time `$error`, so a configuration the RTL does not support fails the Vivado, Yosys and Beacon builds (Design Compiler reports `ELAB-2051`). Its condition and message arguments are elaboration-time constants, and it appears only where a generate block may.
- Size interface data by the interface's type (`typedef bus_if.req_data_t req_t;` then `$bits(req_t)`) or parameter (`bus_if.SRC_WIDTH`), never by `$bits(bus_if.req_data)`: that is a hierarchical reference, which Yosys's slang front end rejects.
- A run-time assertion qualifies on `valid`, so that X or idle data cannot fire it.

Why: assertions turn silent corruption into a located failure.

### V-AS-2 · SHOULD · What to assert
Assert the invariants a failure would otherwise hide, at the module that owns them:
- **Protocol:** on an interface the module owns, `valid` and `data` stay stable while stalled (V-HS-2), and nothing fires without `valid`.
- **Grants:** a grant vector that must be one-hot is one-hot.
- **Queues:** a FIFO, credit counter or table never overflows or underflows, unless a library primitive already asserts it.
- **Holds:** the contract of a lock, hold or reservation ([V-FP-1](forward_progress.md)), for example "packets between `sop` and `eop` share their `uuid`".
- **Parameters:** every parameter combination the module does not support fails a `STATIC_ASSERT`, so an unsupported configuration cannot elaborate.

Run-time assertions are simulation-only and cost no area; a `STATIC_ASSERT` only stops elaboration. Show that a new assertion fires on a known-bad tree before relying on it.

Why: an invariant that is asserted fails where it breaks, not three units later.
