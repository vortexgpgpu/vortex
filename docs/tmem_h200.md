# Tensor memory and H200 profiles

`feature/tmem-h200-profiles` builds on Vortex master (`ed5d790c7`). Its first commit adds per-core tensor memory (TMEM). Later commits scale cores and memory for two H200 profiles. The measurements below were taken before the branch was rebased onto this master, which changed only profiles and documentation. The generated configuration headers of the default, `h200s` and `h200g2` builds are identical before and after the rebase. Later changes on the branch touch configuration checks and compile-time MX scale checks only.

Each core models one streaming multiprocessor (SM). The kernel management unit (KMU) places thread blocks. The DXA copy engine moves tiles from global memory to shared local memory (LMEM).

The tensor core unit (TCU) reuses warp-group matrix multiply-accumulate (WGMMA) buffers for TMEM. With TMEM enabled, issue `tc.mma` from one thread. Warp-issued WGMMA is invalid. Wait for completion before reading results with `tmem.ld`. [Free TMEM](designs/tensor_memory.md) before the block exits.

## Quick start

Use a fresh checkout with submodules. Load the Vortex environment and set `TOOLDIR` to the toolchain root. Export `PROFILE` before configuration.

```sh
export VORTEX_VM_MEGAPAGE_HEAP=1
for PROFILE in h200s h200g2; do
  export PROFILE
  mkdir "build-$PROFILE"
  (
    cd "build-$PROFILE"
    ../configure --xlen=64 --tooldir="$TOOLDIR"
    make -s -C ../third_party ramulator
    make -s -C sw/kernel
    make -s -C sw/runtime/stub
    if [ "$PROFILE" = h200s ]; then
      ./ci/blackbox.sh --profile=h200s --cores=1 --driver=simx --app=ldstream --args="-t2048 -b8 -u8 -m1 -a -l"
    else
      ./ci/blackbox.sh --profile=h200g2 --driver=simx --app=ldstream --args="-t2048 -b8 -u8 -m1 -a -l -g32"
    fi
  )
done
```

Expect `PASSED!` twice. For register-transfer level simulation (rtlsim), repeat the one-SM build in a fresh directory with `--driver=rtlsim`.

## Profiles

- `h200s` models 22 SMs sharing one high-bandwidth memory (HBM) stack. `--cores=1` retains the memory system.
- `h200g2` extends `h200s` to two groups of 16 SMs. Each group shares 32 uplink lanes. Each level-two cache (L2) slice serves one channel.

### Default behavior

The comparison uses RV64 and leaves the added controls at their defaults. It compares the TMEM commit with the branch. The DXA copy test enables DXA and the second matrix multiplication test uses 16 threads.

All 14 runs matched the TMEM commit in retired instructions and cycles within each simulator. Both revisions produced the figures below.

|Test and arguments|Instructions|SimX cycles|rtlsim cycles|
|---|---:|---:|---:|
|vecadd -n256|1,824|4,800|4,812|
|sgemm -n32|47,392|82,579|82,591|
|dotproduct -n256|6,544|20,750|20,732|
|sort -n64|2,890,784|6,307,820|6,307,832|
|mstress|14,972|25,581|25,593|
|dxa_copy -d2|41,820|111,050|110,942|
|sgemm2 -n32 (16 threads)|20,576|51,547|51,509|

Beacon reported the same maximum logic depth for both revisions on all ten reference designs. We used the same DUT definitions on both sides, including the older whole-GPU configurations. These are logic levels before routing. The RTL used for Beacon is unchanged in the later commits.

|DUT|Maximum logic levels on both revisions|
|---|---:|
|core|14|
|cache|11|
|dxa|15|
|lmem|9|
|tcu|16|
|tcuw_tmem|19|
|tensor|16|
|gpu32_full|24|
|gpu_h100|31|
|gpu_rtx5080|26|

## Options

Keys omit `VX_CFG_`. Values assume 64-bit registers (RV64) and no overrides, with the standard FPU and no `SV_DPI` define.

### Added by this branch

|Option|RV64 default|h200s|h200g2|Effect|
|---|---:|---:|---:|---|
|KMU_CORE_MASK_ENABLE|0|1|1|Mask cores and schedule by active count|
|LANE_DISPATCH_INDEPENDENT|0|1|1|Advance blocks independently in SimX single batches|
|BAR_DRAIN_SCOPE|0|1|1|Wait for request acceptance instead of all read responses in the selected LSU blocks on blocking barriers|
|FETCH_INFLIGHT|1|4|4|Outstanding fetches per warp|
|FETCH_REQ_BUF|1|0|0|Register fetch selection|
|FLUSH_REQ_BUF|1|0|0|Buffer instruction cache flush arbitration|
|BRANCH_REG|1|0|0|Register branch redirects|
|OPC_MERGE_BUF|1|0|0|Register merged operand reads|
|DCACHE_CHANNELS|2|2|2|Channels per load/store unit (LSU) block|
|CACHE_QUEUE_MODEL|0|1|1|Model finite bank and response queues in SimX|
|CACHE_NC_ARB|0|1|1|Arbitrate cached and bypass replies in SimX|
|CACHE_LAZY_FAIR|0|1|1|Alternate regular fills and deferred refetches|
|LMEM_WR_MERGE|0|1|1|Merge disjoint byte stores within a word|
|LMEM_WR_ROW|0|1|1|Store a row per block engine|
|LMEM_RD_ROW|0|1|1|Load a row per block engine|
|LMEM_TCU_RDPORT|0|1|1|Give tensor reads a separate port|
|LMEM_DMA_RD_OVERLAP|0|1|1|Allow LSU reads during DXA writes to other rows|
|DXA_GMEM_PORTS|1|2|2|Global read ports per socket|
|DXA_LMEM_ROW|0|1|1|Combine worker writes into a bank row|
|DXA_LINE_PER_CYCLE|0|1|1|Allow a single-context worker to refill its pending line as it loads the fill buffer|
|DXA_PREFER_IDLE|0|1|1|Prefer idle workers for new transfers|
|TCU_WMMA_ENABLE|1|1|1|Enable register-based warp operations|
|TCU_TMEM_ENABLE|0|1|1|Enable tensor memory|
|TCU_TMEM_COLS|128|1024|1024|32-bit columns per lane|
|TCU_TMEM_B_AHEAD|0|2|2|Prefetch blocks of dense K-major B along N|
|TCU_TMEM_A_BANKROW|0|1|1|Combine A rows within one LMEM bank row|
|NOC_GROUP_SIZE|0|0|16|Sockets per switch (zero disables grouping)|
|NOC_UPLINK_PORTS|1|1|32|Lanes per active switch|
|L2_SLICE_BIND|0|0|1|Wire slices directly to channels|
|L2_SLICE_GRANULE|256|256|256|Slice selection unit in bytes|
|PLATFORM_MEMORY_BANK_GROUPS|4|8|8|Bank groups per HBM pseudo-channel|
|PLATFORM_MEMORY_SCHED_WINDOW|32|256|256|Bursts per read or write queue|
|PLATFORM_MEMORY_INTERLEAVE_SIZE|64|1024|1024|Channel interleave in bytes unless bound|

### Existing Vortex settings

|Option|RV64 default|h200s|h200g2|Effect|
|---|---:|---:|---:|---|
|NUM_CORES|1|22|32|SMs per cluster|
|SOCKET_SIZE|1|1|1|SMs per socket|
|EXT_TCU_ENABLE|0|1|1|Enable tensor operations|
|EXT_DXA_ENABLE|0|1|1|Enable tile copies|
|L2_ENABLE|0|1|1|Enable L2|
|NUM_WARPS|4|64|64|Warps per SM|
|NUM_THREADS|4|32|32|Threads per warp|
|ISSUE_WIDTH|1|4|4|Issue slots|
|DISPATCH_QUEUE_SIZE|4|8|8|Dispatch slots per unit|
|NUM_GPR_BANKS|4|8|8|Register banks|
|FPU_QUEUE_SIZE|14|16|16|Floating-point queue depth|
|DTLB_SIZE|16|256|256|Data translation entries per core|
|L2_TLB_MEGA_SIZE|8|256|256|Large-page translation entries per cluster|
|NUM_LSU_LANES|4|8|8|Lanes per LSU block|
|LSU_PENDING_LIMIT|32|512|512|Cap pending queue sizing|
|LSU_PENDING_SIZE|8|512|512|Pending slots per LSU block|
|L1_MEM_PORTS|1|4|4|First-level cache memory ports|
|L1_SECTOR_SIZE|64|64|64|First-level cache sector bytes|
|DCACHE_WORD_SIZE|16|64|64|Data cache word bytes|
|DCACHE_MSHR_SIZE|16|512|512|Miss slots per bank|
|DCACHE_CRSQ_SIZE|0|16|16|Response slots per port|
|LMEM_MULTI_REQ_ENABLE|0|0|0|Serve two LSU blocks in one shared engine|
|LMEM_SIZE|16384|233472|233472|Shared bytes per SM|
|NUM_DXA_CORES|1|16|16|Copy workers per socket|
|TCU_SWIZZLE_ENABLE|0|0|0|Gather swizzled WGMMA operands by bank|
|TCU_WGMMA_ENABLE|0|1|1|Build warp-group buffers|
|TCU_FEDP2K|0|1|1|Double dense dot-product width|
|L2_SIZE|1048576|8650752|20971520|Capacity in bytes|
|L2_NUM_BANKS|1|16|32|L2 banks|
|L2_NUM_WAYS|8|33|20|Ways per set|
|L2_MSHR_SIZE|16|256|256|Miss slots per bank|
|L2_REPL_POLICY|1|2|2|Oldest first (1) or tree-based recency (2)|
|PLATFORM_MEMORY_TYPE|HBM2|HBM3E|HBM3E|Memory technology|
|PLATFORM_MEMORY_NUM_BANKS|2|16|32|Channels|
|PLATFORM_MEMORY_DATA_RATE|800|6250|6250|Million transfers per second per pin|
|PLATFORM_MEMORY_PEAK_BW|460000|800000|1600000|Nominal MB/s|
|PLATFORM_MEMORY_LATENCY|0|304|174|Added read latency in cycles|

### Valid combinations

`configure` checks these rules.

- Choose either `LMEM_MULTI_REQ_ENABLE` or `LMEM_WR_ROW`, or leave both disabled. The shared engine handles up to two requests together. Row mode gives each LSU block its own engine. Both H200 variants here use row mode.
- Disable `TCU_SWIZZLE_ENABLE` when using `TCU_TMEM_ENABLE`. The swizzled WGMMA layout uses per-bank addresses. Thread-issued TMEM operations use a different descriptor and K-major B layout. The `h100` and `h200` profiles enable swizzling. The `h200s` profile turns it off and `h200g2` inherits that choice. Bank-row reads of A and B lookahead remain available for TMEM.
- Fetch depth must be positive. Above one, disable compressed instructions and set `ICACHE_L0_FETCH_GROUP=1`.
- Word size and channel count must be positive. Words must divide the bytes across LSU lanes. Channels must divide the lane count. Use one channel per lane for a single lane or words no wider than a register.
- With TCU and TMEM enabled, `TCU_FEDP2K` requires a power-of-two thread count with an odd exponent. Try 8 or 32 threads.

Additional build rules apply.

- WGMMA RTL also requires a doubled-K B block to fit one buffer row. SimX can gather a wider block, including the four-thread swizzle case.

- Use power-of-two fetch depths. Fit cache words within a sector.
- Row loads need row stores. Read overlap needs row loads. DXA ports cannot exceed workers or `L1_MEM_PORTS`. Memory backpressure limits outstanding DXA reads.
- TMEM needs TCU, WGMMA buffers, DXA, `TCU_PE_RATIO=1` and equal fetch and issue widths. Use 32–1,024 columns in steps of 32. B lookahead must fit the N index. Only TMEM builds may disable warp matrix multiply-accumulate (WMMA).
- Group size must divide the socket count when enabled. Use power-of-two uplinks. Disable rasterization and output merging.
- Bind slices with one cluster, L2 on and level three (L3) off. Match L2 banks and L2/L3 ports to the channel count (power of two ≤64). The power-of-two granule must cover a line and a beat. Match sector and block sizes to the power-of-two memory beat.

## How close is the model to H200?

One SM, measured in SimX. The model clock is 1.98 GHz.

|Quantity|H200 hardware|This model|Model / hardware|
|---|---:|---:|---:|
|Plain loads from memory|239 GB/s|177.7 GB/s|74%|
|Tensor rate|4,096 FLOP per cycle|2,013 FLOP per cycle|49%|

- Loads. The hardware number uses 16-byte loads in two blocks of 1,024 threads. The model number is `ldstream -t2048 -b8 -u8 -m16 -a -l`: 8-byte loads in one block of 2,048 threads. It reads 16 MiB in 186,898 cycles inside the timed loop, or 89.77 bytes per cycle. The two workloads are not identical.
- Tensor. The hardware number is the tensor core limit of one SM. The model number is `tmem_roof -n512 -i8`, which runs eight operations in 4,167 cycles.
- The Quick start run reads only 1 MiB and reaches 96.6 GB/s in 21,491 cycles. It is too short to show the sustained rate.

Nothing in the model was tuned to reach a hardware number. Differences are reported as measured.

## Known limits

- One L2 cannot represent traffic between H200’s two partitions.
- These profiles target simulation. Only SimX was checked at 32 SMs.
- Single-context tiled DXA copies with `DXA_LINE_PER_CYCLE=1` may accept a response earlier in SimX than in RTL while the destination address is being computed. Both profiles use two contexts.

## Tests

The focused suite covers local memory, DXA, tensor operations, hardware profiles and the added checks. It includes 23 shared profile builds and two more on this branch. Each profile runs `vecadd` and `sgemm` on SimX. The `h200g2` build uses 32 cores to keep both groups intact. All 25 profiles passed, including `h100`, `h200`, `h200s` and `h200g2`. Both revisions passed all seven multi-request checks. The branch passed all 35 shared swizzle checks and two more for DXA row writes with swizzled reads.

|Focused checks|Pass|Fail|Expected failure|Skipped|
|---|---:|---:|---:|---:|
|Upstream master|833|1|0|0|
|Same checks on this branch|833|1|0|0|
|Added checks including H200|324|1|4|0|

The common failure is a duplicate `VX_CFG_PLATFORM_MEMORY_INTERLEAVE` definition in the RV32 Kria build of `sgemm_tcu`. The four expected failures cover RV64 barrier visibility, warp arithmetic rate and VM barrier arrival. The totals include reruns of the affected configuration and MX checks after the two validation changes.

The four-core, two-port DXA parity check retired 23,360 instructions in both simulators. SimX took 15,578 cycles and rtlsim took 15,808 cycles, a 1.45% gap. The RV32 TMEM performance gate still reports an improvement outside its two-percent window and a changed configuration hash. The run took 35,727 RTL cycles against a reference of 41,898. The reference is unchanged.

### H200 checks

Run each line in the indicated Quick start build.

```sh
# build-h200s
PROFILE=h200s VX_XLEN=64 pytest -q ci/test_runner.py -m 'h200 and long' -k h200s
# build-h200g2
PROFILE=h200g2 VX_XLEN=64 pytest -q ci/test_runner.py -m 'h200 and long' -k h200g2
```

All eight profile checks passed. Retired instructions matched in all five paired runs. Each gap is the absolute difference in cycles divided by the rtlsim cycle count.

|Test (one h200s SM unless marked)|Instructions|SimX cycles|rtlsim cycles|Gap|
|---|---:|---:|---:|---:|
|fetch_squash|972|9,122|9,122|0.00%|
|ldstream|27,604|26,284|25,192|4.33%|
|smem_rate|31,320|30,942|31,177|0.75%|
|bwstream_dxa (-n4)|1,785|8,851|8,712|1.60%|
|gemm_block|2,152|8,356|8,550|2.27%|
|tmem_roof (-i4)|8,879|57,686|—|—|
|h200g2 ldstream|883,328|104,271|—|—|
|h200g2 bwstream_dxa|17,760|7,340|—|—|

The last three cases run only on SimX. In `smem_rate -k22 -w64 -i2 -f150`, the timed loop took 9,618.50 cycles per iteration per SM on SimX and 9,661.50 on rtlsim.

In a separate one-SM check, `bwstream_dxa -e4096 -n32 -d2 -c0` retired 9,625 instructions on each model and took 47,977 SimX cycles and 43,704 rtlsim cycles, a 9.78% gap. This longer stream exceeds the 5% tolerance used by the four-iteration test.
