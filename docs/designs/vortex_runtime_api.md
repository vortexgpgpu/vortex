# Vortex Runtime API (`vortex2.h`)

**Scope:** the host runtime every Vortex client calls: its handles, its
asynchronous queues and timeline events, kernel launch, and the backend
interface below it. Sources:
[`sw/runtime/include/vortex2.h`](../../sw/runtime/include/vortex2.h),
[`sw/runtime/common/`](../../sw/runtime/common/) (the library),
[`sw/runtime/stub/`](../../sw/runtime/stub/) (the backend loader) and
[`sw/runtime/common/callbacks.h`](../../sw/runtime/common/callbacks.h) (the
backend contract). Siblings: the command processor that executes the
submitted commands, [command_processor.md](command_processor.md); the image
format and kernel entry, [kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md);
the clients, [opencl_on_vortex.md](opencl_on_vortex.md),
[hip_on_vortex_chipstar.md](hip_on_vortex_chipstar.md) and
[vortexpipe_architecture.md](vortexpipe_architecture.md).
Hub: [docs/index.md](../index.md#design-documents).

![Runtime: one launch](../assets/img/runtime_architecture.svg)

## 1. What does it do

`vortex2.h` is a small C API in the style of CUDA's driver API and Vulkan:
opaque handles, versioned info structs, and asynchronous enqueue calls that
return events. Language runtimes (PoCL, chipStar, vortexpipe) translate onto
it. The library builds command-processor (CP) commands and hands them to a
backend that only moves bytes and registers.

- **Queue:** an in-order stream of commands, run by one worker thread.
- **Timeline event:** a 64-bit counter that only grows; a command's
  completion event goes from 0 to 1.
- **Backend:** `libvortex-<driver>.so`, chosen by `VORTEX_DRIVER` (default
  `simx`); it provides device open/close, CP register access and CP-visible
  host memory.

![Runtime layers: clients, common runtime, backends](../assets/img/runtime_system.svg)

## 2. How do you use it

| Handle | Created by | Used for |
|---|---|---|
| `vx_device_h` | `vx_device_open` | capabilities (`vx_device_query`, `VX_CAPS_*`), memory info, performance counters |
| `vx_buffer_h` | `vx_buffer_create`, `vx_buffer_reserve`, `vx_buffer_import` | device memory; `vx_buffer_address` gives the device address passed in arguments |
| `vx_module_h`, `vx_kernel_h` | `vx_module_load_file/bytes`, `vx_module_get_kernel` | a loaded image and a kernel in it |
| `vx_queue_h` | `vx_queue_create` | every `vx_enqueue_*` call |
| `vx_event_h` | an enqueue's `out_event`, or `vx_event_create` | completion, timeline values, profiling |

Every handle has `_retain` and `_release`. Every enqueue takes a wait list
and may return an event.

`vx_buffer_import(dev, host_ptr, size, flags, out)` makes a buffer whose
storage is the caller's page-aligned host range, so the device reads and
writes it in place. The older form, `vx_buffer_create` with
`VX_MEM_IMPORT_HOST` and the host address passed in through `*out`, still
works and is deprecated. Both go through `Device::mem_import`; backends that
cannot reach host memory return `VX_ERR_NOT_SUPPORTED`.

| Enqueue | Does |
|---|---|
| `vx_enqueue_launch` | one kernel launch (`vx_launch_info_t`) |
| `vx_enqueue_commands` | an ordered list of launches and DCR writes as one ring batch |
| `vx_enqueue_draw` | the same list as one device-resident draw descriptor ([command_processor.md](command_processor.md)) |
| `vx_enqueue_read/write/copy[_rect]`, `_fill_buffer`, `_map/_unmap` | DMA and host access |
| `vx_enqueue_barrier`, `vx_enqueue_dcr_write/read` | ordering and device configuration |
| `vx_enqueue_signal`, `vx_enqueue_wait_value` | set or wait for an event value in queue order |

`vx_launch_info_t` (`vortex2.h`):

| Field | Meaning |
|---|---|
| `struct_size` | `sizeof(vx_launch_info_t)`, for versioning |
| `kernel` | from `vx_module_get_kernel`; `NULL` if the caller programmed the KMU PC DCRs itself |
| `args_host`, `args_size` | the argument block as host bytes; the runtime stages it (§3.3) |
| `ndim`, `grid_dim[3]`, `block_dim[3]`, `cluster_dim[3]` | launch shape; `ndim` 0 if the caller programmed the shape DCRs |
| `lmem_size` | local memory per CTA |
| `next` | extension chain; each extension starts `{struct_size, next, type}` |

The one extension is `vx_launch_indirect_t`
(`VX_STRUCT_TYPE_LAUNCH_INDIRECT`, needs `VX_CAPS_CP_INDIRECT`, else the
launch returns `VX_ERR_NOT_SUPPORTED`). The CP reads a grid record and a
predicate from device memory and skips the launch, and `skip_count` following
commands, when it does not run. Its fields and semantics are in `vortex2.h`;
its execution is `CMD_LAUNCH_INDIRECT` in
[command_processor.md](command_processor.md).

## 3. How does it work

The figure at the top shows one launch, from the caller through the queue worker to the command processor; the steps below walk it.

### 3.1 ① Enqueue

The call copies the argument blob, retains the kernel, creates the completion event at value 0, and pushes a command onto the
queue's FIFO. It returns without waiting.

### 3.2 ② Wait for dependencies

The queue's worker thread takes commands in order. Before running one it
waits on each event of its wait list, on the host. `vx_enqueue_wait_value`
also waits on the host: the CP has one in-order ring shared by every queue,
so a device-side wait at its head would block another queue's signal and
deadlock.

### 3.3 ③ Stage the arguments

A blob of up to 4,096 bytes (`ARGS_SLOT_SIZE`) goes into a pooled slot; a
larger one gets a one-off allocation. The blob is written with `dev_write`
(through the CP's DMA on backends without direct device access) before the
launch's commands are appended. Slot choice is in §4.2.

### 3.4 ④ Submit

The worker writes the DCR writes (image base, kernel entry, argument pointer,
grid, block, local memory) and the launch into the CP ring in CP-visible host
memory, as 64-byte commands, then rings the doorbell: the new tail into
`Q_TAIL_LO/HI`. A cache flush is inserted ahead of a command only when that
command needs it (§4.1). DCR addresses are in
[kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md#2-how-do-you-use-it).

### 3.5 ⑤ Execute and complete

The CP runs the ring in order and drains each launch before the next command.
The runtime reads the retired sequence number (`Q_SEQNUM`) and completes the
command's event, with an error status if the command failed.

### 3.6 ⑥ Wait

`vx_event_wait_value` and `vx_queue_finish` block on the event's condition
variable until the counter reaches the value, the event fails, or the timeout
expires. `vx_event_get_profiling` returns the queued, submit, start and end
times when the queue was created with `VX_QUEUE_PROFILING_ENABLE`.

## 4. How is it made fast and efficient

### 4.1 Lazy cache flushes

**Problem.** A kernel's results may sit dirty in the L1s or the last-level
cache (LLC). Flushing the whole hierarchy after every launch costs a walk of
every cache per launch, even when the next command does not read the results.

**Mechanism.** At submit (④) the device tracks two flags, L1 dirty and LLC
dirty ([`device.cpp`](../../sw/runtime/common/device.cpp), `cp_ring_append_`).
It inserts a flush only in front of the command that needs one: a
device-scope flush before the next launch while the L1s are dirty, and before
a DMA command that touches device memory; a system-scope flush, which also
walks the LLC, only when that DMA reaches device memory beneath a dirty LLC.
A draw descriptor ends on its own flush. A write into an argument slot that
the LLC holds no line of needs no flush at all (§4.2).

**Gain.** The device-scope launch flush:
[mlp_optimizations.md](mlp_optimizations.md#device-scope-flush-between-launches)
(snapshot: flush cycles per launch 2,750 → 180 at 4 cores + L2).

**Cost.** Two flags and an epoch counter under the ring lock; every command
pays one opcode check.

### 4.2 Pooled, clean argument slots

**Problem.** Uploading each launch's arguments into ordinary device memory
dirties the LLC, which forces a system-scope flush before the next transfer.

**Mechanism.** Staging (③) reuses 4,096-byte slots. Each released slot
records the LLC flush epoch; the pool hands out first a slot released before
the last system-scope flush, whose upload then needs no flush
(`args_slot_acquire` in [`device.cpp`](../../sw/runtime/common/device.cpp)).

**Gain.** [mlp_optimizations.md](mlp_optimizations.md#launch-argument-slots)
(snapshot: multikernel −7.5% on rtlsim at 4 cores + L2).

**Cost.** Device memory for the slots in flight, 4 KiB each; blobs above
4 KiB take the slow path.

### 4.3 One doorbell per command list

**Problem.** Each doorbell is two CP register writes over the backend's
transport (PCIe on a card) and each completion a poll of `Q_SEQNUM`.

**Mechanism.** `vx_enqueue_commands` and `vx_enqueue_draw` append the whole
list under one lock (`cp_batch_begin`), write the tail once and poll once
(`cp_batch_end`) at submit (④).

**Gain.** n commands cost one doorbell and one poll instead of n each. Not
measured.

**Cost.** Other queues wait for the ring lock while a list is appended.

### 4.4 Asynchronous queues

**Problem.** A caller that blocked on every launch could not overlap host
work with the device.

**Mechanism.** Enqueue (①) only copies the arguments and pushes a command; a
worker thread per queue does ②–④.

**Gain.** The caller returns after a copy and a FIFO push. Not measured.

**Cost.** One thread per queue and one hand-off per command.

### 4.5 Performance model

| Cost | Per |
|---|---|
| argument copy, FIFO push, thread hand-off | command (①) |
| host-side waits on the wait list | command (②) |
| 64-byte ring writes, 2 doorbell register writes, 1 `Q_SEQNUM` poll | command, or once per list (④) |
| device-scope flush | launch after a launch (§4.1) |
| system-scope flush | DMA after a launch, when the CP's DMA is not an LLC client |

The device runs the ring in order, one launch at a time (⑤), so a queue's
throughput is bounded by the slowest of its kernels and the ring. No gate
entry measures host overhead or launch latency.

## 5. What are its limits

- One device per backend: `vx_device_open` accepts index 0 only.
- Timeline waits and signals are resolved on the host; the CP's
  `CMD_EVENT_SIGNAL`/`CMD_EVENT_WAIT` are not used.
- Not provided: memory or event pools, host callbacks, shared virtual memory,
  reusable command buffers, and per-argument setters (`vx_kernel_set_arg`);
  clients pass one argument blob.

## 6. How is it checked and configured

Every regression and OpenCL test runs through this API on simx and rtlsim
([testing.md](../testing.md)); the backends are listed in
[simulation.md](../simulation.md).
Invariant: no DMA command that touches device memory is appended while a
cache that it could read stale or overwrite is dirty (an assertion in
`cp_ring_append_`).

| Setting | Default | Meaning |
|---|---|---|
| `VORTEX_DRIVER` (env) | `simx` | backend library |
| `VX_QUEUE_PROFILING_ENABLE` (queue flag) | off | record event times |
| `VORTEX_MODULE_FORCE_RELOC` (env) | unset | see [kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md) |
