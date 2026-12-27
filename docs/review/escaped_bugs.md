# Escaped bugs

A bug found after the change that introduced it merged. One line each, newest first. [maintaining_the_policy.md §3](maintaining_the_policy.md#3-feedback) explains how this log feeds the rules.

- **introduced:** the commit or PR that introduced the bug.
- **found by:** a CI gate, a test, a user report or a later review.
- **should have caught it:** the rule ID or check that should have caught it at review time, or "none".
- **action:** what changed so it cannot escape again (a new rule, detector, assertion or test, or "none needed").

| date | bug | introduced | found by | should have caught it | action |
|---|---|---|---|---|---|
| 2026-12-24 | A WGMMA after a barrier read local memory before the last pass of an earlier bank-conflicting store; DXA writes and release fences had the same gap | #436 or earlier: the DMA port beside the LSU queue is in the first VX_lmem_unit.sv (earlier history not traced) | Maintainer review in #824 (item 14) | none: no rule or case ordered the LSU queue against a DMA port | #905 drains local writes at barriers and release fences and adds tensor_wg:sgemm_tcu_wg-column-store, -column-store-2blk and dxa:sgemm_tcu_wg-dxa-late-column |
| 2026-12-24 | Without VM, a barrier on a core that shares its D-cache waited until no request of the whole core was valid at the D-cache ports, so a workgroup reading without a pause on other LSU blocks held it until the issue watchdog stopped the run | #832 (516a25ab2) | follow-up work on #824 item 18 | V-FP-1 (no wait cycle): the wait said other warps could hold the release for as long as they kept sending and that none of them waited on the barrier, but software can wait on it through memory (a flag the barrier's warps set after it); no case ran a barrier beside another workgroup that never stops reading | the barrier waits for its warp's LSU blocks only; regression:bar-vis-block-stream |
| 2026-12-23 | Turning socket grouping on also swapped the SimX and rtlsim DRAM front end (`VX_USE_DRAM_ADAPTER` read `NOC_GROUP_SIZE`), so a grouping on/off comparison mixed two memory models | #779 (90270e9ca) | post-merge review (#824) | X-CFG-4 | adapter selected by DRAM-side settings only |
| 2026-12-23 | DXA builds without a TCU lost the WG_COMMIT phase check, which #777 had moved under the WGMMA flag to exempt UMMA's tc.commit | #777 | Maintainer's #823 list | X-CFG-4: a change made for UMMA altered builds without UMMA | #823 follow-up: the check is back in every build without UMMA |
| 2026-12-23 | A block's tc.mma could wait for another block's whole tc.mma stream: the UMMA scalar port always granted the lowest block, and 1,024 back-to-back ops tripped the stall watchdog | #777 | Maintainer's #823 list | V-HS-3: the port's arbiter was a fixed-priority encoder | #823 follow-up: the port takes the blocks in turn in RTL and SimX; umma_ops-contend |
| 2026-12-22 | SimX tc.cp wrote zeros for half of its rows with the tensor read port and 32-byte bank rows | #779 | Maintainer review in #823 | X-CFG-5: no case built the tensor read port with two bank rows per memory block (RV32) | #833 fixes SimX and adds umma_ops-cp-rdport |
| 2026-12-22 | A UMMA tc.commit that arrives beside every warp of a core overflowed the barrier arrival count, so warps left the barrier early and read wrong results | #777 | CI regression:isa-2 on RTL | a UMMA case with four warps | #830 widens the count; #813 covers the remaining widths |
| 2026-12-22 | A hierarchical load probe blocked synthesis of the UMMA test wrapper | #777 | Beacon left LLHD operations in the DUT | logic_gate on tcu_umma | #808 excludes the simulation probe from synthesis |
| 2026-12-21 | The default UMMA GEMM pipeline needed ten barriers on an eight-barrier core | #777 | Default app build failed its barrier assertion | make tests without a PIPE_N override | #792 derives the default stage count from the barrier budget |
| 2026-12-21 | UMMA called size_class before its declaration | #777 | Foldsim rejected both UMMA sim_variants builds | fsim elaboration | #786 moves the function before its first call |
