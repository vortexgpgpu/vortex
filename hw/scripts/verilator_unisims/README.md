# Verilator UNISIM models

Zero-delay models of the Xilinx UNISIM primitives that a Vivado `write_verilog -mode funcsim`
netlist instantiates, so the post-route netlist can be simulated with Verilator for netlist-level
SAIF power analysis (`power` and `gate-saif` in `hw/syn/xilinx/dut`, see
[docs/synthesis_analysis.md](../../../docs/synthesis_analysis.md#netlist-level-saif)).

Vivado's own UNISIM sources do not build under Verilator (`FDRE` uses Verilog-1995
`assign`/`deassign`; `DSP48E2` has tristate ports; the block RAMs rely on `#` delays and
event-ordered collision checks). These models keep the functional behavior, including `INIT`,
the `IS_*_INVERTED` attributes and the global set/reset (`glbl.GSR`), and drop timing checks.

| Primitive | Coverage |
|---|---|
| `LUT1`..`LUT6`, `MUXF7`..`MUXF9`, `GND`, `VCC` | full |
| `FDRE`, `FDSE`, `FDCE`, `FDPE` | full |
| `CARRY8` | `SINGLE_CY8` and `DUAL_CY4` |
| `SRL16E`, `SRLC32E` | full (no `Q15`/cascade on `SRL16E`) |
| `RAM32M`, `RAM32M16`, `RAM64M`, `RAM32X1D`, `RAM64X1D`, `RAM128X1D` | full |
| `RAMB18E2`, `RAMB36E2` | true and simple dual-port modes at every port width, `WRITE_FIRST`/`READ_FIRST`/`NO_CHANGE`, the output registers (`DOA_REG`/`DOB_REG`, `REGCE`, `RSTREG`, `RSTREG_PRIORITY`), `RSTRAM`, `INIT_xx`/`INITP_xx` contents, `INIT_A/B`, `SRVAL_A/B`. Not modeled: cascading, ECC, the address enables, `INIT_FILE`, `SLEEP`. Both share `unisim_bram_core.v`. |
| `DSP48E2` | the multiply-add datapath: `AREG`/`BREG` 0-2 with `INMODE` A1/B1 selection and operand zeroing, `CREG`, `MREG`, `PREG`, registered or direct `OPMODE`/`ALUMODE`/`INMODE`/`CARRYINSEL`/`CARRYIN`, the X/Y/Z/W muxes with `PCIN` and the 17-bit shifts, `RND`, `CARRYIN`, `USE_MULT` `MULTIPLY`/`NONE`, the `A`/`B` cascade (`A_INPUT`/`B_INPUT` = `CASCADE`, `ACOUT`/`BCOUT` with `ACASCREG`/`BCASCREG`). Not modeled: the pre-adder and `D` port (`AMULTSEL`/`BMULTSEL` = `AD`), `ALUMODE` other than `Z+W+X+Y+CIN`, carry-in sources other than `CARRYIN`, SIMD, the carry and sign cascades, pattern detect and `XOROUT`. `PCIN`/`PCOUT` are modeled. |

A configuration outside these limits is refused, never simulated wrong: an unsupported parameter
stops the simulation at start-up with a fatal error naming the instance, an unsupported control
value (`DSP48E2` `ALUMODE`, `CARRYINSEL`, an `OPMODE` that selects M in only one of X/Y or feeds
back P without `PREG`) or a driven cascade input at the first clock edge it is in use, block RAM
`SLEEP` when it is high, and `saif_netlist.py shorten` refuses a netlist in which an unmodeled
output (`DSP48E2` carry-out, `CARRYCASCOUT`, `MULTSIGNOUT`, pattern detect, `XOROUT`; block RAM
`CASDOUT*` and ECC outputs) drives a net or an unmodeled `DSP48E2` cascade input is not tied to 0.
A netlist that uses a primitive with no model here fails to build with
`Cannot find file containing module`; add a model for it.

Where Vivado's model returns X, these models return a value: on a block RAM, a read of one port
at the address the other port writes on the same clock edge returns the old data (Vivado's model
returns X, except in simple dual-port `READ_FIRST` mode, where it also returns the old data), and
two writes of the same byte on one edge leave one of the two values.

## Checking the models against UNISIM

`check_models.py` runs every model against Vivado's UNISIM primitive in xsim: one testbench per
case instantiates both with the same parameters, drives them with the same random inputs (held in
the modeled range: `DSP48E2` carry and sign cascade inputs at 0, `ALUMODE` 0, `OPMODE` from the accepted set;
block RAM addresses within a small window, so reads hit written words and the ports collide), and
compares every modeled output half a cycle after each rising edge. Output bits UNISIM leaves X (a
collision, an unused high data bit of a narrow port) are not compared; the count of cycles with
such bits is reported.

```bash
source <Vivado>/settings64.sh
hw/scripts/verilator_unisims/check_models.py --work ~/tmp/check_models          # every case, 200k cycles
hw/scripts/verilator_unisims/check_models.py --cycles 5000 --list RAMB DSP      # list matching cases
hw/scripts/verilator_unisims/check_models.py --cycles 5000 RAMB36E2_sdp72        # one case
```

It prints one line per case and exits non-zero on any mismatch. Add a case for every new model or
newly modeled configuration. Checked against Vivado 2024.2: 200k cycles per case, no mismatches.
