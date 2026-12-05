# Verilator UNISIM models

Zero-delay models of the Xilinx UNISIM primitives that a Vivado `write_verilog -mode funcsim`
netlist instantiates, so the post-route netlist can be simulated with Verilator for netlist-level
SAIF power analysis (`netlist-saif` / `netlist-power` in `hw/syn/xilinx/dut`, see
[docs/synthesis_analysis.md](../../../docs/synthesis_analysis.md#netlist-level-saif)).

Vivado's own UNISIM sources do not build under Verilator (`FDRE` uses Verilog-1995
`assign`/`deassign`; `DSP48E2` has tristate ports). These models keep the functional behavior,
including `INIT`, the `IS_*_INVERTED` attributes and the global set/reset (`glbl.GSR`), and
drop timing checks.

| Primitive | Coverage |
|---|---|
| `LUT1`..`LUT6`, `MUXF7`..`MUXF9`, `GND`, `VCC` | full |
| `FDRE`, `FDSE`, `FDCE`, `FDPE` | full |
| `CARRY8` | `SINGLE_CY8` and `DUAL_CY4` |
| `SRL16E`, `SRLC32E` | full (no `Q15`/cascade on `SRL16E`) |
| `DSP48E2` | multiplier `A*B` with no input pipeline (`AREG`=`BREG`=`MREG`=0), no pre-adder (`INMODE`=0), `ALUMODE`=0, no carry-in; optional `CREG`/`PREG`; `OPMODE` X/Y/Z/W selects. `PCIN` is modeled; the other cascade pins, carry-out, pattern detect and `XOROUT` are not. Any other configuration stops the simulation with a fatal error naming the instance, and `saif_netlist.py shorten` refuses a netlist in which an unmodeled output drives a net or an unmodeled cascade input is not tied to 0. |

Checked against the Vivado 2024.2 UNISIM models in xsim: 200k cycles of random stimulus on every
model (both `CARRY8` modes, inverted-pin variants, the `DSP48E2` modes above with random
`CEP`/`CEC`/`RSTP`/`RSTC`), with no mismatches.

A netlist that uses another primitive (block RAM, `RAM32M`, cascaded or pipelined DSPs, ...) fails
to build with `Cannot find file containing module`; add a model here for it.
