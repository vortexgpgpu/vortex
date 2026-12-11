// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// User/kernel interface of the Vortex Kria driver (/dev/vortex-kria<N>).
//
// The device's AXI masters sit behind the PS SMMU in one IOMMU domain the
// driver owns. Device addresses [0, 4 GiB) are IOVAs the runtime chooses and
// asks the driver to back (VXK_IOC_MAP); CP-visible host memory (the command
// ring and DMA staging) is allocated by the driver above 4 GiB and mapped into
// the process. mmap offset 0 is the AFU register window; a device range maps
// into the process at VXK_MMAP_DEV + its device address, for a device that
// reaches its memory only through its AXI masters (no DMA engine of its own).

#ifndef VORTEX_KRIA_UAPI_H
#define VORTEX_KRIA_UAPI_H

#ifdef __KERNEL__
#include <linux/ioctl.h>
#include <linux/types.h>
#else
#include <stdint.h>
#include <sys/ioctl.h>
typedef uint32_t __u32;
typedef uint64_t __u64;
#endif

#define VXK_UAPI_VERSION        2

// IOVA window of CP-visible host memory, above the device address space.
#define VXK_HOST_IOVA_BASE      0x100000000ull
#define VXK_HOST_IOVA_SIZE      0x40000000ull

// mmap offset of the AFU register window.
#define VXK_MMAP_REGS           0x0ull
// mmap offset of the device range at dev_addr (VXK_INFO_DEV_MMAP): the
// mapping starts at the range's first byte and spans at most its size.
// Mapped non-cacheable, like host memory.
#define VXK_MMAP_DEV            0x10000000000ull

struct vxk_info {
    __u32 version;          // VXK_UAPI_VERSION
    __u32 flags;            // VXK_INFO_*
    __u64 regs_size;        // bytes of the AFU register window
    __u64 clock_hz;         // the AFU's kernel clock (the overlay's
                            // clock-frequency); 0 if the image does not say
};

#define VXK_INFO_IOMMU          0x1   // device addresses are translated
#define VXK_INFO_DEV_MMAP       0x2   // device ranges map at VXK_MMAP_DEV

// Back [dev_addr, dev_addr + size) with zeroed system memory; both page
// aligned. Unmap takes the dev_addr a map returned for.
struct vxk_map {
    __u64 dev_addr;
    __u64 size;
};

// CP-visible host memory: `size` in, `cp_addr` (the device-side address) and
// `mmap_offset` (to map it into the process) out. Free takes cp_addr.
struct vxk_host_alloc {
    __u64 size;
    __u64 cp_addr;
    __u64 mmap_offset;
};

// Block until the AFU interrupt has fired more than `seen` times, or
// `timeout_ns` elapses; returns the current count in `count`.
struct vxk_wait_irq {
    __u64 timeout_ns;
    __u64 seen;
    __u64 count;
};

#define VXK_IOC_MAGIC           'V'
#define VXK_IOC_INFO            _IOR (VXK_IOC_MAGIC, 0, struct vxk_info)
#define VXK_IOC_MAP             _IOW (VXK_IOC_MAGIC, 1, struct vxk_map)
#define VXK_IOC_UNMAP           _IOW (VXK_IOC_MAGIC, 2, __u64)
#define VXK_IOC_HOST_ALLOC      _IOWR(VXK_IOC_MAGIC, 3, struct vxk_host_alloc)
#define VXK_IOC_HOST_FREE       _IOW (VXK_IOC_MAGIC, 4, __u64)
#define VXK_IOC_WAIT_IRQ        _IOWR(VXK_IOC_MAGIC, 5, struct vxk_wait_irq)

#endif // VORTEX_KRIA_UAPI_H
