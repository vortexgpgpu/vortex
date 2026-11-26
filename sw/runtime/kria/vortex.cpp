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

// ============================================================================
// Kria (Zynq UltraScale+) backend transport HAL. Exposes:
//   * device lifecycle       — init() / ~vx_device()
//   * CP register channel    — cp_reg_read / cp_reg_write
//   * CP-visible host memory — host_mem_alloc / host_mem_free
//   * device-address backing — dev_mem_map / dev_mem_unmap
//
// The device shares system memory with the host and reaches it through the
// SMMU: device addresses are IOVAs that must be backed before the device
// touches them. The kernel driver (/dev/vortex-kria<N>) owns the IOMMU domain;
// this backend asks it to back each device range and to allocate host memory
// the CP can reach. Under kriasim the same calls go to the in-process model.
// ============================================================================

#include <common.h>

#ifdef SCOPE
#include "scope.h"
#endif

#ifdef KRIASIM
#include <kria_c.h>
#else
#include <vortex_kria_uapi.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifndef __aarch64__
#error "TARGET=hw drives the Kria A53 host; build it with HOST_ARCH=aarch64"
#endif
#endif

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <util.h>
#include <vector>

using namespace vortex;

#define MMIO_CTL_ADDR 0x00
#define MMIO_SCP_ADDR 0x28

#define CTL_AP_IDLE     (1 << 2)
#define CTL_AP_RESET    (1 << 4)
// Set when the AFU refused the last reset because an AXI master would not
// drain. Sticky until the next reset request.
#define CTL_RESET_ERROR (1 << 5)

// Host addresses 0x1000..0x1FFF of the AFU register window reach the CP
// regfile. Callers pass the CP-internal offset; cp_reg_* add this base.
#define CP_BASE 0x1000

#define CP_REG_CTRL    0x000
#define CP_REG_STATUS  0x004
#define CP_Q_CONTROL   0x11C
#define CP_STATUS_BUSY 0x1

// Bound on the entry drain poll: long enough to outlast a kernel launch left
// running by a process that died mid-flight.
#define CP_DRAIN_POLLS 100000

#define DEFAULT_DEVICE_PATH "/dev/vortex-kria0"

// Granule of device-address backing: the SMMU maps whole pages.
#define DEV_PAGE_SIZE 4096ull

///////////////////////////////////////////////////////////////////////////////

class vx_device {
public:
  vx_device() {}

  ~vx_device() {
  #ifdef SCOPE
    vx_scope_stop(this);
  #endif
    // Driver-side state (mappings, host memory) is released when the
    // device file closes; the sim model releases its own on close.
  #ifdef KRIASIM
    if (dev_) {
      kria_close(dev_);
    }
  #else
    for (auto& it : host_mems_) {
      munmap(it.second.ptr, it.second.size);
    }
    if (regs_) {
      munmap((void*)regs_, regs_size_);
    }
    if (fd_ >= 0) {
      close(fd_);
    }
  #endif
  }

  int init() {
    const char* path = getenv("VORTEX_KRIA_DEV");
    if (path == nullptr) {
      path = DEFAULT_DEVICE_PATH;
    }

  #ifdef KRIASIM
    dev_ = kria_open(path);
    if (dev_ == nullptr) {
      printf("[VXDRV] Error: cannot open the kria device model\n");
      return -1;
    }
  #else
    fd_ = open(path, O_RDWR | O_CLOEXEC);
    if (fd_ < 0) {
      printf("[VXDRV] Error: cannot open %s: %s\n", path, strerror(errno));
      return -1;
    }
    vxk_info info;
    if (ioctl(fd_, VXK_IOC_INFO, &info) != 0) {
      printf("[VXDRV] Error: VXK_IOC_INFO failed: %s\n", strerror(errno));
      return -1;
    }
    if (info.version != VXK_UAPI_VERSION) {
      printf("[VXDRV] Error: driver interface version %u, runtime expects %u\n",
             info.version, VXK_UAPI_VERSION);
      return -1;
    }
    if (info.regs_size < CP_BASE + 0x1000) {
      printf("[VXDRV] Error: register window of %llu bytes cannot hold the CP regfile\n",
             (unsigned long long)info.regs_size);
      return -1;
    }
    regs_size_ = info.regs_size;
    void* regs = mmap(nullptr, regs_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, VXK_MMAP_REGS);
    if (regs == MAP_FAILED) {
      printf("[VXDRV] Error: cannot map the register window: %s\n", strerror(errno));
      return -1;
    }
    regs_ = reinterpret_cast<volatile uint32_t*>(regs);
  #endif

    // A process that crashed or was killed left the device running. Park the
    // CP and let in-flight commands drain before resetting, since a master
    // must not be reset with transactions outstanding.
    CHECK_ERR(this->write_register(CP_BASE + CP_Q_CONTROL, 0), {
      return err;
    });
    CHECK_ERR(this->write_register(CP_BASE + CP_REG_CTRL, 0), {
      return err;
    });
    {
      uint32_t status = 0;
      for (int i = 0; i < CP_DRAIN_POLLS; ++i) {
        CHECK_ERR(this->read_register(CP_BASE + CP_REG_STATUS, &status), {
          return err;
        });
        if ((status & CP_STATUS_BUSY) == 0) {
          break;
        }
      }
      if (status & CP_STATUS_BUSY) {
        printf("[VXDRV] Error: the CP is still busy from a previous run and "
               "will not retire; reload the AFU to reset it.\n");
        return -1;
      }
    }

    CHECK_ERR(this->write_register(MMIO_CTL_ADDR, CTL_AP_RESET), {
      return err;
    });
    {
      uint32_t ctl = 0;
      for (int retry = 0; retry < 1000; ++retry) {
        CHECK_ERR(this->read_register(MMIO_CTL_ADDR, &ctl), {
          return err;
        });
        if (ctl & CTL_AP_IDLE) {
          break;
        }
      }
      if (ctl & CTL_RESET_ERROR) {
        printf("[VXDRV] Error: the device refused the reset -- an AXI master "
               "did not drain. Reload the AFU to recover.\n");
        return -1;
      }
      if ((ctl & CTL_AP_IDLE) == 0) {
        printf("[VXDRV] Error: device reset timeout!\n");
        return -1;
      }
    }

  #ifdef SCOPE
    {
      scope_callback_t callback;
      callback.registerWrite = [](vx_device_h hdevice, uint64_t value) -> int {
        auto device = (vx_device*)hdevice;
        CHECK_ERR(device->write_register(MMIO_SCP_ADDR, (uint32_t)value), {
          return err;
        });
        CHECK_ERR(device->write_register(MMIO_SCP_ADDR + 4, (uint32_t)(value >> 32)), {
          return err;
        });
        return 0;
      };
      callback.registerRead = [](vx_device_h hdevice, uint64_t* value) -> int {
        auto device = (vx_device*)hdevice;
        uint32_t value_lo, value_hi;
        CHECK_ERR(device->read_register(MMIO_SCP_ADDR, &value_lo), {
          return err;
        });
        CHECK_ERR(device->read_register(MMIO_SCP_ADDR + 4, &value_hi), {
          return err;
        });
        *value = (((uint64_t)value_hi) << 32) | value_lo;
        return 0;
      };
      CHECK_ERR(vx_scope_start(&callback, this, -1, -1), {
        return err;
      });
    }
  #endif

    return 0;
  }

  // ----- CP register channel -----
  int cp_reg_write(uint32_t off, uint32_t value) {
    return this->write_register(CP_BASE + off, value);
  }

  int cp_reg_read(uint32_t off, uint32_t* value) {
    return this->read_register(CP_BASE + off, value);
  }

  // ----- CP-visible host memory (command ring + DMA staging) -----
  // The CP's host port is I/O-coherent, so the region needs no sync.
  int host_mem_alloc(uint64_t size, void** host_ptr, uint64_t* cp_addr) {
    uint64_t asize = aligned_size(size, DEV_PAGE_SIZE);
  #ifdef KRIASIM
    return kria_host_alloc(dev_, asize, host_ptr, cp_addr);
  #else
    vxk_host_alloc req = {};
    req.size = asize;
    if (ioctl(fd_, VXK_IOC_HOST_ALLOC, &req) != 0) {
      printf("[VXDRV] Error: VXK_IOC_HOST_ALLOC(%llu) failed: %s\n",
             (unsigned long long)asize, strerror(errno));
      return -1;
    }
    void* ptr = mmap(nullptr, asize, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, req.mmap_offset);
    if (ptr == MAP_FAILED) {
      printf("[VXDRV] Error: cannot map host memory: %s\n", strerror(errno));
      ioctl(fd_, VXK_IOC_HOST_FREE, &req.cp_addr);
      return -1;
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      host_mems_[req.cp_addr] = {ptr, asize};
    }
    *host_ptr = ptr;
    *cp_addr  = req.cp_addr;
    return 0;
  #endif
  }

  int host_mem_free(uint64_t cp_addr) {
  #ifdef KRIASIM
    return kria_host_free(dev_, cp_addr);
  #else
    host_mem_t hm;
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = host_mems_.find(cp_addr);
      if (it == host_mems_.end()) {
        return -1;
      }
      hm = it->second;
      host_mems_.erase(it);
    }
    munmap(hm.ptr, hm.size);
    if (ioctl(fd_, VXK_IOC_HOST_FREE, &cp_addr) != 0) {
      printf("[VXDRV] Error: VXK_IOC_HOST_FREE failed: %s\n", strerror(errno));
      return -1;
    }
    return 0;
  #endif
  }

  int host_mem_pull(uint64_t /*cp_addr*/) {
    return 0;
  }

  int host_mem_push(uint64_t /*cp_addr*/) {
    return 0;
  }

  // ----- Device-address backing -----
  // Device allocations are cache-line granular, so two of them can share a
  // page. Pages are counted per range that covers them; a backing range is
  // only released once none of its pages is still in use.
  int dev_mem_map(uint64_t addr, uint64_t size) {
    if (size == 0) {
      return -1;
    }
    std::lock_guard<std::mutex> g(mu_);
    if (ranges_.count(addr) != 0) {
      printf("[VXDRV] Error: device range 0x%llx is already mapped\n",
             (unsigned long long)addr);
      return -1;
    }
    uint64_t first = addr / DEV_PAGE_SIZE;
    uint64_t last  = (addr + size + DEV_PAGE_SIZE - 1) / DEV_PAGE_SIZE;
    // Back every maximal run of pages nobody holds yet.
    std::vector<uint64_t> added;
    uint64_t p = first;
    while (p < last) {
      if (pages_.count(p) != 0) {
        ++p;
        continue;
      }
      uint64_t q = p;
      while (q < last && pages_.count(q) == 0) {
        ++q;
      }
      CHECK_ERR(this->backing_map(p * DEV_PAGE_SIZE, (q - p) * DEV_PAGE_SIZE), {
        for (auto b : added) {
          this->drop_backing(b);
        }
        return err;
      });
      backings_[p] = {q - p, 0};
      for (uint64_t i = p; i < q; ++i) {
        pages_[i] = {0, p};
      }
      added.push_back(p);
      p = q;
    }
    for (uint64_t i = first; i < last; ++i) {
      this->acquire_page(i);
    }
    ranges_[addr] = {first, last};
    return 0;
  }

  int dev_mem_unmap(uint64_t addr) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = ranges_.find(addr);
    if (it == ranges_.end()) {
      return -1;
    }
    auto r = it->second;
    ranges_.erase(it);
    return this->release_pages(r.first, r.last);
  }

private:

  struct page_t {
    uint32_t refs;
    uint64_t backing;   // first page of the backing range holding it
  };

  struct backing_t {
    uint64_t pages;
    uint64_t live;      // pages of the range with refs > 0
  };

  struct range_t {
    uint64_t first;
    uint64_t last;
  };

  void acquire_page(uint64_t p) {
    auto& pg = pages_.at(p);
    if (pg.refs++ == 0) {
      ++backings_.at(pg.backing).live;
    }
  }

  int release_pages(uint64_t first, uint64_t last) {
    int ret = 0;
    for (uint64_t i = first; i < last; ++i) {
      auto pit = pages_.find(i);
      if (pit == pages_.end() || pit->second.refs == 0) {
        continue;
      }
      if (--pit->second.refs != 0) {
        continue;
      }
      uint64_t b = pit->second.backing;
      if (--backings_.at(b).live != 0) {
        continue;
      }
      if (this->drop_backing(b) != 0) {
        ret = -1;
      }
    }
    return ret;
  }

  int drop_backing(uint64_t b) {
    auto it = backings_.find(b);
    for (uint64_t j = b; j < b + it->second.pages; ++j) {
      pages_.erase(j);
    }
    backings_.erase(it);
    return this->backing_unmap(b * DEV_PAGE_SIZE);
  }

  int backing_map(uint64_t addr, uint64_t size) {
  #ifdef KRIASIM
    return kria_map(dev_, addr, size);
  #else
    vxk_map req = {addr, size};
    if (ioctl(fd_, VXK_IOC_MAP, &req) != 0) {
      printf("[VXDRV] Error: VXK_IOC_MAP(0x%llx, 0x%llx) failed: %s\n",
             (unsigned long long)addr, (unsigned long long)size, strerror(errno));
      return -1;
    }
    return 0;
  #endif
  }

  int backing_unmap(uint64_t addr) {
  #ifdef KRIASIM
    return kria_unmap(dev_, addr);
  #else
    if (ioctl(fd_, VXK_IOC_UNMAP, &addr) != 0) {
      printf("[VXDRV] Error: VXK_IOC_UNMAP(0x%llx) failed: %s\n",
             (unsigned long long)addr, strerror(errno));
      return -1;
    }
    return 0;
  #endif
  }

  int write_register(uint32_t addr, uint32_t value) {
  #ifdef KRIASIM
    return kria_reg_write(dev_, addr, value);
  #else
    // Order earlier stores to host memory (the ring) before the doorbell.
    __asm__ __volatile__("dmb oshst" ::: "memory");
    regs_[addr / 4] = value;
    return 0;
  #endif
  }

  int read_register(uint32_t addr, uint32_t* value) {
  #ifdef KRIASIM
    return kria_reg_read(dev_, addr, value);
  #else
    *value = regs_[addr / 4];
    // Order the status read before later loads of what the device wrote.
    __asm__ __volatile__("dmb oshld" ::: "memory");
    return 0;
  #endif
  }

#ifdef KRIASIM
  kria_device_h dev_ = nullptr;
#else
  struct host_mem_t {
    void*    ptr;
    uint64_t size;
  };
  int                          fd_ = -1;
  volatile uint32_t*           regs_ = nullptr;
  uint64_t                     regs_size_ = 0;
  std::map<uint64_t, host_mem_t> host_mems_;
#endif
  std::mutex                   mu_;
  std::map<uint64_t, page_t>    pages_;
  std::map<uint64_t, backing_t> backings_;
  std::map<uint64_t, range_t>   ranges_;
};

#include <callbacks.inc>
