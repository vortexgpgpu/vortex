# Verilator UNISIM models

Zero-delay models of the Xilinx UNISIM primitives that a Vivado `write_verilog -mode funcsim`
netlist instantiates, so the post-route netlist can be simulated with Verilator for netlist-level
SAIF power analysis (`power` and `gate-saif` in `hw/syn/xilinx/dut`, see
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
| `BUFGCE` | full: `CE_TYPE` `SYNC`/`ASYNC`/`HARDSYNC`, `STARTUP_SYNC`, `IS_*_INVERTED`, GSR (Vivado inserts it on high-fanout nets of a routed design) |
| `SRL16E`, `SRLC32E` | full (no `Q15`/cascade on `SRL16E`) |
| `RAM32M`, `RAM32M16`, `RAM64M`, `RAM64M8` | full: asynchronous reads on every port, one write address (`ADDRD`/`ADDRH`) for all ports, `INIT_*`, `IS_WCLK_INVERTED`; like the UNISIM model, unaffected by GSR |
| `RAM32X1S`, `RAM64X1S`, `RAM128X1S`, `RAM256X1S`, `RAM512X1S`, `RAM32X1D`, `RAM64X1D`, `RAM128X1D`, `RAM256X1D` | full |
| `RAMB18E2`, `RAMB36E2` | True dual port and simple dual port (`READ_WIDTH_A`/`WRITE_WIDTH_B` 72 on `RAMB36E2`, 36 on `RAMB18E2`), every legal `READ_WIDTH_*`/`WRITE_WIDTH_*` including asymmetric ports; `WRITE_MODE_*` `WRITE_FIRST`/`READ_FIRST`/`NO_CHANGE`; byte-wide `WEA`/`WEBWE` and parity bits; `ENARDEN`/`ENBWREN`; `DOA_REG`/`DOB_REG` with `REGCE*`, `RSTREG*` (both `RSTREG_PRIORITY_*`) and `RSTRAM*`; `INIT_A`/`INIT_B`, `SRVAL_A`/`SRVAL_B`, `INIT_xx`/`INITP_xx`; shared or independent clocks; every `IS_*_INVERTED` attribute; GSR (as in the UNISIM model, the output registers also load when GSR is released). A port reading a word the other port writes on the same edge gets the old data, which is what UNISIM returns with `SIM_COLLISION_CHECK="NONE"` (with checks on it drives X unless the writing port is `READ_FIRST`); `SIM_COLLISION_CHECK` is otherwise ignored. Writes from both ports to the same bits on the same edge are undefined in hardware (UNISIM drives X); the model keeps whichever the simulator schedules last, so the equivalence tests never issue them. Output bits above the read width, which UNISIM drives X, carry don't-care data. The cascade and ECC outputs read 0. Fatal at time 0: `CASCADE_ORDER_A`/`B` other than `NONE`, `EN_ECC_READ`/`EN_ECC_WRITE`/`EN_ECC_PIPE` `TRUE`, `ENADDRENA`/`B` `TRUE`, `RDADDRCHANGEA`/`B` `TRUE`, `INIT_FILE`, illegal widths or attribute values. Fatal at run time: `SLEEP` high, or any cascade (`CAS*`), ECC (`ECCPIPECE`, `INJECT*BITERR`) or `ADDRENA`/`ADDRENB` pin changing after GSR is released. |
| `DSP48E2` | `USE_SIMD="ONE48"` with the pattern detector and wide XOR off, cycle-exact: direct or cascaded A/B inputs with every `AREG`/`BREG`/`ACASCREG`/`BCASCREG` setting and `ACOUT`/`BCOUT`; D port, pre-adder (`INMODE`, `AMULTSEL`/`BMULTSEL`/`PREADDINSEL`, `DREG`/`ADREG`/`INMODEREG`); 27x18 multiplier (`USE_MULT` `MULTIPLY`/`DYNAMIC`/`NONE`, `MREG`); C port and `CREG`; all `OPMODE` W/X/Y/Z selects including `PCIN`, `P`, the 17-bit shifts, `RND` and `MULTSIGNIN`; all 16 `ALUMODE` values (arithmetic and logic); all 8 `CARRYINSEL` sources; `PREG`, `PCOUT`, `CARRYOUT[3]`, `CARRYCASCOUT`, `MULTSIGNOUT`; every `CE*`/`RST*` pin, `IS_*_INVERTED` attribute and the control-register options. Fatal at time 0: `USE_SIMD` `TWO24`/`FOUR12`, `USE_PATTERN_DETECT="PATDET"`, `USE_WIDEXOR="TRUE"`, `AUTORESET_PATDET` other than `NO_RESET`, illegal attribute combinations. Fatal at run time: modes UG579 or the UNISIM DRCs call illegal (X and Y not selecting M together, M with `USE_MULT="NONE"` or `CARRYINSEL=010`, X=A:B with `USE_MULT="MULTIPLY"` and too few registers, P feedback with `PREG`=0). `OVERFLOW`, `UNDERFLOW` and `CARRYOUT[2:0]` are undefined in this mode and read 0; `XOROUT` reads 0 and `PATTERNDETECT`/`PATTERNBDETECT` read 1 (after the first `CEP` with `PREG`=1), as in the UNISIM model with those features off. |

## Equivalence checks

`equiv/run.sh` checks the models against Vivado's UNISIM library in xsim. Each `equiv/<test>.sv`
instantiates the UNISIM primitive and the model (renamed `VXM_<PRIM>`) with the same parameters,
drives both with the same pseudo-random stimulus, compares every output after GSR is released and
prints `EQUIV <test> cycles=<n> mismatches=<m>`. The script exits nonzero if any test mismatches
or fails to run.

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh
hw/scripts/verilator_unisims/equiv/run.sh [-o <workdir>] [-c <cycles>] [test ...]
```

The defaults are every test, 200000 cycles and `./equiv_work`. A new model needs a test there.

A netlist that uses another primitive (cascaded or ECC block RAM, UltraRAM, ...) fails
to build with `Cannot find file containing module`; add a model here for it.
