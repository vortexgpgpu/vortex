# Source-tree layering

Vortex's source tree separates the **software stack** (`sw/`) from the **hardware** (`hw/`) and the **simulators** (`sim/`).

### X-LAY-1 · MUST · `sw/{kernel,runtime}` and `hw/`, `sim/` never reference each other
- Files under `sw/kernel/` and `sw/runtime/` do not `#include` or otherwise reference anything in `hw/*` or `sim/*`.
- Files under `sim/*` and `hw/*` do not reference anything in `sw/kernel/` or `sw/runtime/`.
- The build-system equivalents are equally forbidden: no `sim/*/Makefile` or `hw/*/Makefile` adds `-I.../sw/kernel/include` or `-I.../sw/runtime/include`.

```cpp
// FORBIDDEN: sw/runtime reaching into sim/
#include "../sim/simx/processor.h"
// FORBIDDEN: sw/kernel reaching into hw/
#include "../hw/rtl/VX_config.vh"
// FORBIDDEN: sim/ reaching into sw/kernel/include/ or sw/runtime/include/
#include "vx_graphics.h"
```

Why: the layers ship and evolve separately; a cross reference couples their releases.
Check: `ci/check_sw_sim_boundary.sh` (CI `boundaries` job). It scans `sim/` sources for references to `sw/{kernel,runtime}/include/` and the reverse; every `#include` in `sw/{kernel,runtime}/include/*.h` must resolve under those two directories (after install) or the standard library, and no `-I` flag in `sim/*/Makefile` may point at `sw/{kernel,runtime}/`.

### X-LAY-2 · SHOULD · Shared code goes through `sw/common/`
`sw/common/` is the Vortex-internal layer every other layer may use. It is never installed and never visible to downstream consumers.

| Need | Location |
|---|---|
| On-wire ABI structs (host writes, hardware reads) | `sw/common/` |
| Host-side hardware mirror models | `sw/common/` |
| Shared host-side helpers (mem_alloc, bitmanip, …) | `sw/common/` |
| Generated build configuration | `build/sw/VX_types.h` (also shared) |

Why: one shared home keeps X-LAY-1 possible without duplicating definitions.
Check: review.

### X-LAY-3 · MUST · Installed headers stay self-contained
The installed include directories (`sw/kernel/include/` and `sw/runtime/include/`) do not pull anything, directly or transitively, from `sw/common/`, `hw/*` or `sim/*`: only the standard library, the generated `VX_types.h` and sibling Vortex public headers. The `sw/common` headers that `Makefile.in` installs (`SW_COMMON_PUBLIC`) are part of the installed surface.

Why: PoCL, Mesa, chipStar and applications build against the installed tree alone.
Check: `ci/check_sw_sim_boundary.sh`; the `installed-api` detector.

### X-LAY-4 · MUST · `RTL_PKGS` lists `VX_*_pkg.sv` packages only
Verilog interfaces are illegal in `RTL_PKGS`. If an interface is not being discovered, fix the include path or the file naming.

Why: packages and interfaces elaborate differently; an interface in `RTL_PKGS` breaks some flows silently.
Check: review.
