# Escaped bugs

A bug found after the change that introduced it merged. One line each, newest first. [maintaining_the_policy.md §3](maintaining_the_policy.md#3-feedback) explains how this log feeds the rules.

- **introduced:** the commit or PR that introduced the bug.
- **found by:** a CI gate, a test, a user report or a later review.
- **should have caught it:** the rule ID or check that should have caught it at review time, or "none".
- **action:** what changed so it cannot escape again (a new rule, detector, assertion or test, or "none needed").

| date | bug | introduced | found by | should have caught it | action |
|---|---|---|---|---|---|
| 2026-12-23 | With UMMA on, the KMU built each CTA slot's TMEM fit from six chained 32-bit compare-and-double steps, a multiply and a compare, so one path ran from the TMEM-columns DCR to the slot register: 49 logic levels on the one-SM h200s GPU top and in the KMU alone. | #777 (3596d8b7b) | maintainer review of #777 (#823, #824) | V-TA-1 with X-EV-4: an h200s `logic_gate` entry (Beacon, UMMA on) | Each slot compares the requested columns with a constant per slot; the KMU's deepest path is 14 levels in the h200s GPU top and 10 in the KMU alone, the slot register's 8. The h200s gate entries are #824's first item. |
| 2026-12-23 | With DXA row packing on, the LMEM write arbiter's grant fed every worker's ready, so one path ran from a worker's drain through the partner search into another worker's multicast replay: 51 logic levels on the one-SM h200s GPU top, 50 on its DXA unit. | #779 (0b2cc089c) | maintainer review of #779 (#824) | V-TA-1 with X-EV-4: an h200s `logic_gate` entry (Beacon, row packing on) | Each worker registers its writes and the arbiter packs within fixed groups of four; the DXA unit's deepest path is 16 levels in the h200s GPU top, the arbiter's 10 on the h200s DXA unit. The h200s gate entries are #824's first item. |
| 2026-12-23 | Turning socket grouping on also swapped the SimX and rtlsim DRAM front end (`VX_USE_DRAM_ADAPTER` read `NOC_GROUP_SIZE`), so a grouping on/off comparison mixed two memory models | #779 (90270e9ca) | post-merge review (#824) | X-CFG-4 | adapter selected by DRAM-side settings only |
| 2026-12-23 | DXA builds without a TCU lost the WG_COMMIT phase check, which #777 had moved under the WGMMA flag to exempt UMMA's tc.commit | #777 | Maintainer's #823 list | X-CFG-4: a change made for UMMA altered builds without UMMA | #823 follow-up: the check is back in every build without UMMA |
| 2026-12-23 | A block's tc.mma could wait for another block's whole tc.mma stream: the UMMA scalar port always granted the lowest block, and 1,024 back-to-back ops tripped the stall watchdog | #777 | Maintainer's #823 list | V-HS-3: the port's arbiter was a fixed-priority encoder | #823 follow-up: the port takes the blocks in turn in RTL and SimX; umma_ops-contend |
| 2026-12-22 | SimX tc.cp wrote zeros for half of its rows with the tensor read port and 32-byte bank rows | #779 | Maintainer review in #823 | X-CFG-5: no case built the tensor read port with two bank rows per memory block (RV32) | #833 fixes SimX and adds umma_ops-cp-rdport |
| 2026-12-22 | A UMMA tc.commit that arrives beside every warp of a core overflowed the barrier arrival count, so warps left the barrier early and read wrong results | #777 | CI regression:isa-2 on RTL | a UMMA case with four warps | #830 widens the count; #813 covers the remaining widths |
| 2026-12-22 | A hierarchical load probe blocked synthesis of the UMMA test wrapper | #777 | Beacon left LLHD operations in the DUT | logic_gate on tcu_umma | #808 excludes the simulation probe from synthesis |
| 2026-12-21 | The default UMMA GEMM pipeline needed ten barriers on an eight-barrier core | #777 | Default app build failed its barrier assertion | make tests without a PIPE_N override | #792 derives the default stage count from the barrier budget |
| 2026-12-21 | UMMA called size_class before its declaration | #777 | Foldsim rejected both UMMA sim_variants builds | fsim elaboration | #786 moves the function before its first call |
