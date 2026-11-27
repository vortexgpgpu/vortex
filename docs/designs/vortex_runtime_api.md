# Vortex Runtime API (`vortex2.h`) — Design

**Scope:** the shape and design philosophy of the `vortex2.h` async
runtime API — the locked v1 surface, its handle/function set, and the
three "shape-lock" features (timeline events, module/kernel handles,
raw-pointer UVA args). Covers
[`sw/runtime/include/vortex2.h`](../../sw/runtime/include/vortex2.h) and
the common implementation in
[`sw/runtime/common/`](../../sw/runtime/common/).

The CP submit path that backs this API is in
[`command_processor.md`](command_processor.md) §9; this
document is about the **API shape** itself.

---

## 1. Design philosophy

`vortex2.h` is a minimal, Vulkan/CUDA-style core: a small set of opaque
handles and functions, with complexity pushed to upper-layer translators
(PoCL, chipStar, vortexpipe) and per-block helpers rather than into the
core runtime. The governing rule is **additive vs. shape-breaking**: the
v1 surface is locked, and future capability is added without changing the
existing handle/function shapes.

Handles ([`vortex2.h:47-53`](../../sw/runtime/include/vortex2.h#L47)):
`vx_device_h`, `vx_buffer_h`, `vx_queue_h`, `vx_event_h`, `vx_module_h`,
`vx_kernel_h`.

---

## 2. The three shape-lock features

### 2.1 Timeline events

`vx_event` is a host-side refcounted struct with a `std::atomic` monotonic
counter + condvar
([`sw/runtime/common/event.cpp:55-64`](../../sw/runtime/common/event.cpp#L55)).
API: `vx_event_create/signal/get_value/wait_value/wait_values`, plus
`vx_enqueue_signal`/`vx_enqueue_wait_value` and
`vx_event_{retain,release,get_profiling}`
([`vortex2.h:446-484`](../../sw/runtime/include/vortex2.h#L446)). A
device-side counter-slot mirror is present so the CP's `CMD_EVENT_WAIT`
sees host signals (the optional perf path). This replaced the legacy
`vx_user_event_*` / `vx_event_status` / `vx_event_wait_all` entry points
(all removed).

### 2.2 Module + kernel handles

`vx_module_load_file/bytes` parse a `.vxbin` (with its `VXSYMTAB` footer),
`vx_module_get_kernel(name)` returns a `vx_kernel_h`, with
`vx_module/kernel_{retain,release}` and `vx_kernel_get_max_block_size`
([`vortex2.h:293-308`](../../sw/runtime/include/vortex2.h#L293)). Legacy
single-entry binaries fall back to a single `"main"` entry. The on-disk
format and dispatch are in
[`kernel_entry_and_dispatch.md`](kernel_entry_and_dispatch.md).

### 2.3 Raw-pointer (UVA) args

`vx_launch_info_t` carries a `vx_kernel_h kernel` plus
`const void* args_host` / `size_t args_size`
([`vortex2.h:179-202`](../../sw/runtime/include/vortex2.h#L179)) — a host
blob that the runtime stages into a per-device scratch slot
(`args_slot_get/release`,
[`queue.cpp:289-359`](../../sw/runtime/common/queue.cpp#L289)) and programs
into the KMU ARG DCRs. The caller never allocates an args buffer. A
`kernel == NULL` (and `args_host == NULL`, `ndim == 0`) "legacy escape
hatch" lets a caller pre-program the KMU PC/ARG DCRs directly.

---

## 3. Additive surface: display

Added without changing any existing shape (§1), for devices that report
`VX_CAPS_DISPLAY` (a display engine; see [`kria_port.md`](kria_port.md) §3, §5):

| Entry point | What it does |
|---|---|
| `vx_display_set_mode(q, mode, format, …)` | One queue-ordered CP batch: disable, program a DRM-style `vx_display_mode_t`, enable with `VX_DISPLAY_FORMAT_XRGB8888` or `_RGB565`; `mode == NULL` turns the output off |
| `vx_enqueue_present(q, buf, offset, pitch, flags, …)` | One queue-ordered CP batch: a system-scope cache flush, then `FLIP_CTRL` and the scanout DCRs; the flip takes effect at the next vblank, so a frame is never shown before the queue's prior work has written it. With `VX_PRESENT_FLAG_IMMEDIATE` it takes effect at the next line the engine fetches (a tearing flip, KMS `DRM_MODE_PAGE_FLIP_ASYNC`), keeping the pitch; with no frame being fetched it waits for the vblank |
| `vx_display_get_status(q, &status)` | Frame count, active address, the CRC of the last frame, the underflow count, and the `vblank_cycle` and `flip_cycle` timestamps, read after the queue's prior work as one snapshot (a pass that a vblank splits is read again) |
| `vx_display_crc(pixels, w, h, pitch, format)` | The CRC the engine reports for those pixels, computed on the host |
| `vx_display_standard_mode(w, h, &mode)` | The CEA/VESA 60 Hz timing of 640x480, 1280x720 or 1920x1080 |

The status CRC is the display analogue of a pipe CRC (KMS/IGT): a test renders,
presents, and compares the engine's CRC with `vx_display_crc` of the same
buffer, on every target, without capturing video. After an immediate flip, the
frame it tore has no host-side CRC; a test checks the first frame scanned whole
after it (the frame after a vblank with no flip in it).

The timestamps are device cycles: the command processor's free-running
`CP_CYCLE` counter (`VX_CAPS_CLOCK_RATE` MHz), sampled when the engine sees the
event. `vblank_cycle` is the last vblank; `flip_cycle` is when the frame at
`active_addr` took effect, the latching vblank's cycle for a vblank flip or the
tear line's for an immediate one (0 before the first flip after a mode set).
Successive vblanks are `htotal × vtotal` pixel clocks apart, i.e. that many
device cycles times the device-to-pixel clock ratio, as KMS reports vblank
times for frame pacing and latency measurement.

A **swap chain** (`vx_swapchain_h`, after Vulkan's) owns the engine and a ring
of framebuffers:

| Entry point | What it does |
|---|---|
| `vx_swapchain_create(q, info, &sc)` | Allocates `image_count` (≥ 2) images of the mode's size (pitch rounded to 64 bytes) and a vblank record, points the engine's `VBLANK_ADDR` at the record, sets the mode |
| `vx_swapchain_get_images(sc, &count, images, &pitch)` | The images, owned by the swap chain |
| `vx_swapchain_acquire(sc, &index, …)` | The next image, round robin; queues `CMD_EVENT_WAIT(record.active NE image)`, so work enqueued after it never touches the image on screen. Refuses (`VX_ERR_TIMEOUT`) an image still held or presented last, which could never leave the screen |
| `vx_swapchain_present(sc, index, …)` | `FIFO`: `CMD_EVENT_WAIT(record.active EQ previous image)`, then the present batch, so every image is shown for at least a frame, in order. `MAILBOX`: the present batch alone; a newer flip replaces one not yet shown. `IMMEDIATE`: the present batch alone with `VX_PRESENT_FLAG_IMMEDIATE`, so the image appears at once, possibly tearing |
| `vx_swapchain_release(sc)` | Waits for its presents, turns the output off, clears `VBLANK_ADDR`, frees the images |

The engine writes the 32-byte record `{FRAME_COUNT, active base, VBLANK_CYCLE,
FLIP_CYCLE}` at every vblank, so the waits run on the device and need no host
round trip; they cannot stall the ring for good, since the engine advances on
its own. The record is written only at vblank, so with `IMMEDIATE` an image torn
off the screen stays held by acquire's wait until a vblank shows another image,
since its upper lines remain visible until then.

---

## 4. Proposed but not yet implemented

The API ships the locked post-removal shape directly (no deprecation-shim
transition window was used). Deferred, out-of-scope-by-design:

1. **Memory/event pools, indirect dispatch, host functions, SVM, command
   buffers, per-arg setters** — explicitly deferred (the "additive"
   surface for a future v2).
2. **Risk-register items** worth preserving as forward guidance: waiter
   wakeup-storm mitigation; buffer-pointer width marshalling (a proposed
   `vx_kernel_get_pointer_size` helper — only `get_max_block_size`
   shipped); scratch-pool growth/sizing; and external-client shim timing.

**Superseded directions** (recorded to avoid revival): a phased
dual-API / deprecated-shim rollout — the API shipped
the final shape directly; and the kernel-handle disambiguation *tag* on
`vx_launch_info_t.kernel` — replaced by the simpler `NULL` escape hatch.

The `vortex2.h` API additions needed by the PoCL backend (event callbacks
`vx_event_set_callback` and `vx_kernel_set_arg`/`set_local_arg`) are
**not** in the header yet.
