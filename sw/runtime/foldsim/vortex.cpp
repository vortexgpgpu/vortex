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
// foldsim backend — a pure transport HAL (see callbacks.h): the target
// carries no Command Processor, so the regfile surface comes from the
// functional CommandProcessor model, and its hooks reach the foldsim
// simulator. Device memory is the simulator's, in device memory at
// FOLDSIM_REG_MEM_BASE; the target's DCR, start and busy are its command queue
// and status (Foldsim's shell, include/foldsim_regs.h).
//
// TARGET=hw runs the image on its card (card.mk): on the V80 through VRT
// (registers over AXI4-Lite, device memory over a QDMA queue), on an XRT card
// (FOLDSIM_XRT: the U55C, ...) through XRT (xrt::ip registers, the target's
// memory one xrt::bo), on a Kria SoM (FOLDSIM_KRIA: the KV260) through
// vortex-kria.ko (registers and device memory mapped into the process, the
// target's addresses IOVAs the driver backs). TARGET=avedsim simulates the
// same kernel in-process (sim/foldsim).
//
// Every transport gives the device address of target address 0 (mem_base,
// written to MEM_BASE), moves bytes of the target's memory (mem_read,
// mem_write) and of device memory past it (dev_alloc, dev_write), and places
// copies of the virtual memories' region for masters that reach other banks
// (place_windows: an XRT card's region masters, each on an HBM pseudo-channel
// of its own). kParkAtExit: the last drain-then-reset of the process parks
// the kernel (its masters isolated) for whatever image is loaded next.
// ============================================================================

#include <VX_types.h>
#include <common.h>

#include <cmd_processor.h>
#include <dram_timing.h>
#include <foldsim_regs.h>
#include <util.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdint.h>
#include <stdlib.h>
#include <string>
#include <thread>
#include <vector>

#include <functional>

#if defined(FOLDSIM_EMUL)
#include <foldsim_emul.h>
#elif defined(FOLDSIM_KRIA)
#include <cerrno>
#include <dev_backing.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vortex_kria_uapi.h>
#elif defined(FOLDSIM_XRT)
#include <xrt/experimental/xrt_ip.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <slash/uapi/slash_interface.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <v80_pcie.h>
#include <vrt/device.hpp>
#include <vrt/kernel.hpp>
#include <vrtd/device.hpp>
#include <vrtd/session.hpp>
#endif

using namespace vortex;

namespace {

// Where target address 0 is in device memory: the start of HBM, which the
// kernel's memory port reaches through the MEM tag (hw/syn/xilinx/platforms/
// v80.toml). The target's 4 GB lie in HBM0..HBM7, which nothing else uses.
constexpr uint64_t kMemBase = 0x4000000000ull;
constexpr uint64_t kTargetBytes = 4ull << 30;

// A master's window (FOLDSIM_REG_MWIN(i)), for place_windows.
using window_writer_t = std::function<int(uint32_t master, uint64_t window)>;

#if defined(FOLDSIM_EMUL)

class transport_t {
public:
  // The kernel advances while it is accessed.
  static constexpr bool kRunsOnItsOwn = false;
  static constexpr bool kParkAtExit = false;
  int init() { return sim_.init(); }
  uint64_t mem_base() const { return kMemBase; }
  // Every master reaches the one device memory.
  int place_windows(uint64_t, uint64_t, uint32_t, const window_writer_t&) { return 0; }
  int reg_write(uint32_t off, uint32_t v) { return sim_.reg_write(off, v); }
  int reg_read(uint32_t off, uint32_t* v) { return sim_.reg_read(off, v); }
  int mem_write(uint64_t addr, const void* src, uint64_t n) {
    return sim_.mem_write(kMemBase + addr, src, n);
  }
  int mem_read(uint64_t addr, void* dst, uint64_t n) {
    return sim_.mem_read(kMemBase + addr, dst, n);
  }
  // Device memory past the target's, for the simulator's own use: here
  // nothing else is there.
  int dev_alloc(uint64_t n, uint64_t *dev_addr) {
    (void)n;
    *dev_addr = kMemBase + kTargetBytes;
    return 0;
  }
  int dev_write(uint64_t dev_addr, const void *src, uint64_t n) {
    return sim_.mem_write(dev_addr, src, n);
  }

private:
  foldsim::foldsim_emul sim_;
};

#elif defined(FOLDSIM_KRIA)

// A Kria SoM (sw/driver/kria): the kernel is the AFU vortex-kria.ko binds
// (VORTEX_KRIA_DEV, default /dev/vortex-kria0), its register window mapped
// into the process. Its masters reach system memory through the SMMU, where
// the device address is the IOVA: target address 0 is IOVA 0 (MEM_BASE 0),
// and the runtime backs the target's allocations as the native Kria runtime
// does (dev_mem_map, dev_backing.h), each backing also mapped into the process
// (VXK_MMAP_DEV) for mem_read and mem_write, since the kernel has no DMA
// engine. The virtual memories' region is host memory of the driver's, above
// the target's 4 GiB. No port snoops the CPU caches: the driver maps every
// page non-cacheable on both sides, and the register accesses order the
// process's memory accesses against the kernel's.
class transport_t {
public:
  // The kernel runs in the PL whether or not the host looks.
  static constexpr bool kRunsOnItsOwn = true;
  // The driver frees the device's pages when the process closes it: the
  // kernel must make no access after.
  static constexpr bool kParkAtExit = true;

  ~transport_t() {
    for (auto& kv : maps_)
      munmap(kv.second.ptr, kv.second.size);
    for (auto& kv : host_)
      munmap(kv.second.ptr, kv.second.size);
    if (regs_ != nullptr)
      munmap((void*)regs_, regs_size_);
    if (fd_ >= 0)
      close(fd_);   // the driver releases every range and buffer
  }

  int init() {
    const char* path = getenv("VORTEX_KRIA_DEV");
    if (path == nullptr || path[0] == '\0')
      path = "/dev/vortex-kria0";
    fd_ = open(path, O_RDWR | O_CLOEXEC);
    if (fd_ < 0) {
      fprintf(stderr, "[VXDRV] cannot open %s: %s\n", path, strerror(errno));
      return -1;
    }
    vxk_info info = {};
    if (ioctl(fd_, VXK_IOC_INFO, &info) != 0) {
      fprintf(stderr, "[VXDRV] VXK_IOC_INFO failed: %s\n", strerror(errno));
      return -1;
    }
    if (info.version != VXK_UAPI_VERSION || (info.flags & VXK_INFO_DEV_MMAP) == 0) {
      fprintf(stderr, "[VXDRV] %s: driver interface version %u, flags 0x%x; this runtime needs version %u "
              "with VXK_INFO_DEV_MMAP (load this tree's vortex-kria.ko)\n",
              path, info.version, info.flags, VXK_UAPI_VERSION);
      return -1;
    }
    void* regs = mmap(nullptr, info.regs_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, VXK_MMAP_REGS);
    if (regs == MAP_FAILED) {
      fprintf(stderr, "[VXDRV] cannot map the register window: %s\n", strerror(errno));
      return -1;
    }
    regs_ = reinterpret_cast<volatile uint32_t*>(regs);
    regs_size_ = info.regs_size;
    printf("[VXDRV] foldsim on %s: registers 0x%lx bytes\n", path, (unsigned long)regs_size_);
    return 0;
  }

  uint64_t mem_base() const { return 0; }
  // Every master reaches the one system memory.
  int place_windows(uint64_t, uint64_t, uint32_t, const window_writer_t&) { return 0; }

  int reg_write(uint32_t off, uint32_t v) {
    if (uint64_t(off) + 4 > regs_size_)
      return -1;
    // Order earlier stores to device memory before the register write.
    __asm__ __volatile__("dmb oshst" ::: "memory");
    regs_[off / 4] = v;
    return 0;
  }

  int reg_read(uint32_t off, uint32_t* v) {
    if (uint64_t(off) + 4 > regs_size_)
      return -1;
    *v = regs_[off / 4];
    // Order the read before later loads of what the kernel wrote.
    __asm__ __volatile__("dmb oshld" ::: "memory");
    return 0;
  }

  int mem_write(uint64_t addr, const void* src, uint64_t n) {
    return copy(addr, const_cast<void*>(src), n, true);
  }

  int mem_read(uint64_t addr, void* dst, uint64_t n) {
    return copy(addr, dst, n, false);
  }

  // The target's device addresses, backed on demand (the runtime's callbacks).
  int dev_mem_map(uint64_t addr, uint64_t size) { return backing_.map(addr, size); }
  int dev_mem_unmap(uint64_t addr) { return backing_.unmap(addr); }

  // Device memory past the target's (the virtual memories' region): host
  // memory of the driver's, above the target's IOVAs.
  int dev_alloc(uint64_t n, uint64_t* dev_addr) {
    vxk_host_alloc req = {};
    req.size = (n + dev_backing_t::kPageSize - 1) & ~(dev_backing_t::kPageSize - 1);
    if (ioctl(fd_, VXK_IOC_HOST_ALLOC, &req) != 0) {
      fprintf(stderr, "[VXDRV] VXK_IOC_HOST_ALLOC(%lu) failed: %s\n", (unsigned long)req.size, strerror(errno));
      return -1;
    }
    void* ptr = mmap(nullptr, req.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, req.mmap_offset);
    if (ptr == MAP_FAILED) {
      fprintf(stderr, "[VXDRV] cannot map host memory: %s\n", strerror(errno));
      ioctl(fd_, VXK_IOC_HOST_FREE, &req.cp_addr);
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    host_[req.cp_addr] = {ptr, req.size};
    *dev_addr = req.cp_addr;
    return 0;
  }

  int dev_write(uint64_t dev_addr, const void* src, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = host_.upper_bound(dev_addr);
    if (it == host_.begin() || dev_addr + n > std::prev(it)->first + std::prev(it)->second.size) {
      fprintf(stderr, "[VXDRV] device memory [0x%lx, +%lu) is in no buffer of this process\n",
              (unsigned long)dev_addr, (unsigned long)n);
      return -1;
    }
    --it;
    memcpy(static_cast<uint8_t*>(it->second.ptr) + (dev_addr - it->first), src, n);
    return 0;
  }

private:
  struct mapping_t {
    void*    ptr;
    uint64_t size;
  };

  // A backing range: the driver backs it and maps it into the process.
  int backing_map(uint64_t addr, uint64_t size) {
    vxk_map req = {addr, size};
    if (ioctl(fd_, VXK_IOC_MAP, &req) != 0) {
      fprintf(stderr, "[VXDRV] VXK_IOC_MAP(0x%lx, 0x%lx) failed: %s\n",
              (unsigned long)addr, (unsigned long)size, strerror(errno));
      return -1;
    }
    void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, VXK_MMAP_DEV + addr);
    if (ptr == MAP_FAILED) {
      fprintf(stderr, "[VXDRV] cannot map device range 0x%lx: %s\n", (unsigned long)addr, strerror(errno));
      ioctl(fd_, VXK_IOC_UNMAP, &addr);
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    maps_[addr] = {ptr, size};
    return 0;
  }

  int backing_unmap(uint64_t addr) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = maps_.find(addr);
      if (it != maps_.end()) {
        munmap(it->second.ptr, it->second.size);
        maps_.erase(it);
      }
    }
    if (ioctl(fd_, VXK_IOC_UNMAP, &addr) != 0) {
      fprintf(stderr, "[VXDRV] VXK_IOC_UNMAP(0x%lx) failed: %s\n", (unsigned long)addr, strerror(errno));
      return -1;
    }
    return 0;
  }

  // Copies between the process and target memory, across the backing ranges
  // that hold [addr, addr + n); every byte must be backed.
  int copy(uint64_t addr, void* buf, uint64_t n, bool to_device) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* p = static_cast<uint8_t*>(buf);
    while (n != 0) {
      auto it = maps_.upper_bound(addr);
      if (it == maps_.begin() || addr >= std::prev(it)->first + std::prev(it)->second.size) {
        fprintf(stderr, "[VXDRV] target memory at 0x%lx is not allocated\n", (unsigned long)addr);
        return -1;
      }
      --it;
      const uint64_t off = addr - it->first;
      const uint64_t k = std::min<uint64_t>(n, it->second.size - off);
      uint8_t* dev = static_cast<uint8_t*>(it->second.ptr) + off;
      if (to_device)
        memcpy(dev, p, k);
      else
        memcpy(p, dev, k);
      addr += k;
      p += k;
      n -= k;
    }
    return 0;
  }

  int fd_ = -1;
  volatile uint32_t* regs_ = nullptr;
  uint64_t regs_size_ = 0;
  std::mutex mutex_;
  std::map<uint64_t, mapping_t> maps_;   // backing ranges, by device address
  std::map<uint64_t, mapping_t> host_;   // host memory, by device address
  dev_backing_t backing_{
    [this](uint64_t addr, uint64_t size) { return this->backing_map(addr, size); },
    [this](uint64_t addr) { return this->backing_unmap(addr); }};
};

#elif defined(FOLDSIM_XRT)

// The kernel's compute unit, as Foldsim's xrt-link names it (nk=foldsim_afu:1:foldsim_afu_1).
#define XRT_CU_NAME "foldsim_afu:foldsim_afu_1"

// XRT throws; nothing may cross the callbacks' C boundary.
#define XRT_TRY() try {
#define XRT_CATCH(_ret)                                                        \
  }                                                                            \
  catch (const std::exception& _e) {                                           \
    fprintf(stderr, "[VXDRV] XRT exception: %s\n", _e.what());                 \
    return _ret;                                                               \
  }

// An XRT card (Foldsim's docs/cards.md): the image is the xclbin XCLBIN_PATH
// names, loaded on device XRT_DEVICE_INDEX (default 0), as the native xrt
// runtime takes them. Its registers are the compute unit's (xrt::ip). Each
// master m_axi_mem_<i> reaches the memory the link bound it to, which the
// xclbin lists as the compute unit's argument of that port (package_xo.tcl
// declares one per master): the memory ports' masters the banks that hold the
// target's memory, one xrt::bo whose address is MEM_BASE; each region master a
// bank of its own, where place_windows puts its copy of the region.
class transport_t {
public:
  // The kernel runs on the card whether or not the host looks.
  static constexpr bool kRunsOnItsOwn = true;
  static constexpr bool kParkAtExit = true;

  int init() {
    const char* path = getenv("XCLBIN_PATH");
    if (path == nullptr || path[0] == '\0') {
      fprintf(stderr, "[VXDRV] XCLBIN_PATH must name the foldsim .xclbin\n");
      return -1;
    }
    const char* index_s = getenv("XRT_DEVICE_INDEX");
    const unsigned index = (index_s != nullptr && index_s[0] != '\0') ? unsigned(atoi(index_s)) : 0u;
    XRT_TRY()
      device_ = xrt::device(index);
      const xrt::xclbin xclbin{std::string(path)};
      const xrt::uuid uuid = device_.load_xclbin(xclbin);
      ip_ = xrt::ip(device_, uuid, XRT_CU_NAME);
      for (const auto& ip : xclbin.get_ips()) {
        if (ip.get_name() != XRT_CU_NAME)
          continue;
        for (const auto& arg : ip.get_args()) {
          const auto mems = arg.get_mems();
          if (!mems.empty())
            groups_[arg.get_port()] = mems.front().get_index();
        }
      }
      auto g = groups_.find("m_axi_mem_0");
      if (g == groups_.end()) {
        fprintf(stderr, "[VXDRV] %s: no memory bound to %s.m_axi_mem_0\n", path, XRT_CU_NAME);
        return -1;
      }
      // The first region master (MWIN_INFO: after the memory ports'), whose bank holds the region.
      const uint32_t info = ip_.read_register(FOLDSIM_REG_MWIN_INFO);
      if (FOLDSIM_MWIN_REGION(info) != 0)
        region_first_ = FOLDSIM_MWIN_PORTS(info);
      target_ = xrt::bo(device_, kTargetBytes, xrt::bo::flags::normal, g->second);
      base_ = target_.address();
      printf("[VXDRV] foldsim on XRT device %u: %s, target memory at 0x%lx (memory %d)\n", index, path,
             (unsigned long)base_, g->second);
    XRT_CATCH(-1)
    return 0;
  }

  uint64_t mem_base() const { return base_; }

  int reg_write(uint32_t off, uint32_t v) {
    XRT_TRY()
      ip_.write_register(off, v);
    XRT_CATCH(-1)
    return 0;
  }

  int reg_read(uint32_t off, uint32_t* v) {
    XRT_TRY()
      *v = ip_.read_register(off);
    XRT_CATCH(-1)
    return 0;
  }

  int mem_write(uint64_t addr, const void* src, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    XRT_TRY()
      target_.write(src, n, addr);
      target_.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, addr);
    XRT_CATCH(-1)
    return 0;
  }

  int mem_read(uint64_t addr, void* dst, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    XRT_TRY()
      target_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n, addr);
      target_.read(dst, n, addr);
    XRT_CATCH(-1)
    return 0;
  }

  // Device memory past the target's (the virtual memories' region): a buffer
  // in the bank of the first region master, the master after the memory
  // ports' (else the target's memory group, when no master has a bank of its
  // own). Its window then stays 0, and place_windows copies it for the rest.
  int dev_alloc(uint64_t n, uint64_t* dev_addr) {
    std::lock_guard<std::mutex> lock(mutex_);
    XRT_TRY()
      int group = groups_.at("m_axi_mem_0");
      auto g = groups_.find("m_axi_mem_" + std::to_string(region_first_));
      if (region_first_ != 0 && g != groups_.end())
        group = g->second;
      own_.emplace_back(device_, n, xrt::bo::flags::normal, group);
      *dev_addr = own_.back().address();
    XRT_CATCH(-1)
    return 0;
  }

  int dev_write(uint64_t dev_addr, const void* src, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& bo : own_) {
      const uint64_t a = bo.address();
      if (dev_addr >= a && dev_addr + n <= a + bo.size()) {
        XRT_TRY()
          bo.write(src, n, dev_addr - a);
          bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, dev_addr - a);
        XRT_CATCH(-1)
        return 0;
      }
    }
    fprintf(stderr, "[VXDRV] device memory [0x%lx, +%lu) is in no buffer of this process\n",
            (unsigned long)dev_addr, (unsigned long)n);
    return -1;
  }

  // The region masters (MWIN_INFO: after the memory ports') that the link put
  // in another bank than the region's get a copy of it there, cleared, and
  // the window that moves their addresses onto it.
  int place_windows(uint64_t base, uint64_t bytes, uint32_t info, const window_writer_t& write_window) {
    const uint32_t first = FOLDSIM_MWIN_PORTS(info), region = FOLDSIM_MWIN_REGION(info);
    int base_group = -1;
    for (auto& bo : own_) {
      if (bo.address() == base)
        base_group = bo.get_memory_group();
    }
    const std::vector<uint8_t> zeros(std::min<uint64_t>(bytes, 1ull << 20), 0);
    for (uint32_t i = first; i < first + region; ++i) {
      auto g = groups_.find("m_axi_mem_" + std::to_string(i));
      if (g == groups_.end() || g->second == base_group)
        continue;
      uint64_t copy = 0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        XRT_TRY()
          own_.emplace_back(device_, bytes, xrt::bo::flags::normal, g->second);
          copy = own_.back().address();
        XRT_CATCH(-1)
      }
      for (uint64_t off = 0; off < bytes; off += zeros.size()) {
        if (dev_write(copy + off, zeros.data(), std::min<uint64_t>(zeros.size(), bytes - off)) != 0)
          return -1;
      }
      if (write_window(i, copy - base) != 0)
        return -1;
      printf("[VXDRV] region master %u: its copy at 0x%lx (memory %d)\n", i, (unsigned long)copy, g->second);
    }
    return 0;
  }

private:
  xrt::device device_;
  xrt::ip ip_;
  xrt::bo target_;
  std::vector<xrt::bo> own_;
  std::map<std::string, int> groups_;
  uint64_t base_ = 0;
  uint32_t region_first_ = 0;
  std::mutex mutex_;
};

#else

#define KERNEL_NAME "foldsim_afu_0"

// VRT throws; nothing may cross the callbacks' C boundary.
#define VRT_TRY() try {
#define VRT_CATCH(_ret)                                                        \
  }                                                                            \
  catch (const std::exception& _e) {                                           \
    fprintf(stderr, "[VXDRV] VRT exception: %s\n", _e.what());                 \
    return _ret;                                                               \
  }

class transport_t {
public:
  // The kernel runs on the card whether or not the host looks.
  static constexpr bool kRunsOnItsOwn = true;
  // (VRT programs the image when the next process opens the card: this one
  // leaves its kernel reset and running, as it always has.)
  static constexpr bool kParkAtExit = false;
  uint64_t mem_base() const { return kMemBase; }
  // Every master reaches the one 32 GB window.
  int place_windows(uint64_t, uint64_t, uint32_t, const window_writer_t&) { return 0; }
  int init() {
    const char* vbin = getenv("VRT_VBIN_PATH");
    if (vbin == nullptr || vbin[0] == '\0') {
      fprintf(stderr, "[VXDRV] VRT_VBIN_PATH must name the foldsim .vbin\n");
      return -1;
    }
    const char* bdf_env = getenv("VRT_DEVICE_BDF");
    std::string bdf = (bdf_env != nullptr) ? bdf_env : "";
    if (bdf.empty()) {
      bdf = discover_v80_bdf();
      if (bdf.empty()) {
        fprintf(stderr, "[VXDRV] no V80 found on the bus; set VRT_DEVICE_BDF\n");
        return -1;
      }
    }
    VRT_TRY()
      device_ = std::make_unique<vrt::Device>(bdf, vbin, /*program=*/true);
      // Clock the kernel at the rate the image was timed for, or lower if
      // VORTEX_FOLDSIM_CLOCK_HZ locks it there.
      const uint64_t timed_hz = device_->getMaxFrequency();
      uint64_t want_hz = timed_hz;
      if (const char* s = getenv("VORTEX_FOLDSIM_CLOCK_HZ")) {
        const uint64_t hz = strtoull(s, nullptr, 0);
        if (hz == 0 || hz > timed_hz) {
          fprintf(stderr, "[VXDRV] VORTEX_FOLDSIM_CLOCK_HZ=%s: must be in (0, %lu]\n",
                  s, (unsigned long)timed_hz);
          park_clock();
          return -1;
        }
        want_hz = hz;
      }
      // The wizard settles on the nearest rate its dividers reach, which can
      // be a step above the request: lower the request below that step.
      const uint64_t limit_hz = want_hz;
      uint64_t clk_hz = 0;
      for (int i = 0; i < 8; ++i) {
        device_->setFrequency(want_hz);
        clk_hz = device_->getFrequency();
        if (clk_hz == 0 || clk_hz <= limit_hz)
          break;
        want_hz -= (clk_hz - want_hz) + limit_hz / 100;
      }
      if (clk_hz == 0 || clk_hz > limit_hz) {
        fprintf(stderr, "[VXDRV] user clock reads %lu Hz, image is timed for %lu Hz\n",
                (unsigned long)clk_hz, (unsigned long)timed_hz);
        park_clock();
        return -1;
      }
      printf("[VXDRV] foldsim kernel clock %lu Hz\n", (unsigned long)clk_hz);
      kernel_ = std::make_unique<vrt::Kernel>(*device_, KERNEL_NAME);
      // The clock the kernel really runs at: its host-cycle counter, which
      // counts every kernel clock cycle, over a wall-clock interval. The
      // clock driver's read-back only echoes the dividers it wrote.
      // WORKAROUND: vrtd's lock check reads a divider register, not the clock
      // wizard's lock status, so a reconfiguration that did not take reads
      // back as done: set the rate again until the kernel runs at it.
      // Proper fix: vrtd waits on the wizard's lock status.
      int tries = 0;
      while (measure_clock(clk_hz, tries) != 0) {
        if (++tries == 4) {
          park_clock();
          return -1;
        }
        device_->setFrequency(want_hz);
        clk_hz = device_->getFrequency();
      }
      // A QDMA queue for device memory: the buffer's own memory is the
      // smallest allocation, outside the target's 4 GB, and only its queue is
      // used, at the target's addresses.
      session_ = std::make_unique<vrtd::Session>();
      auto vdev = session_->getDeviceByBdf(bdf);
      dma_ = std::make_unique<vrtd::Buffer>(vdev.openHbmBuffer(kDmaRegion, kDmaChunk));
      fd_ = dma_->getFd();
      bdf_ = bdf;
    } catch (const std::exception& e) {
      fprintf(stderr, "[VXDRV] VRT exception: %s\n", e.what());
      park_clock();
      return -1;
    }
    // The host side of the transfers: a kernel DMA buffer, mapped.
    struct slash_qdma_buf_create create = {};
    create.size = sizeof(create);
    create.flags = O_CLOEXEC;
    create.length = kStaging;
    staging_fd_ = ioctl(fd_, SLASH_QDMA_IOCTL_BUF_CREATE, &create);
    if (staging_fd_ < 0) {
      fprintf(stderr, "[VXDRV] cannot create a QDMA buffer: %s\n", strerror(errno));
      return -1;
    }
    void* p = mmap(nullptr, kStaging, PROT_READ | PROT_WRITE, MAP_SHARED, staging_fd_, 0);
    if (p == MAP_FAILED) {
      fprintf(stderr, "[VXDRV] cannot map the QDMA buffer: %s\n", strerror(errno));
      return -1;
    }
    staging_ = static_cast<uint8_t*>(p);
    return 0;
}

int
measure_clock(uint64_t want_hz, int attempt) {
  auto host = [&]() {
    uint32_t l = 0, h = 0, h2 = 0;
    do {
      h = kernel_->read(FOLDSIM_REG_HCYCLES_HI);
      l = kernel_->read(FOLDSIM_REG_HCYCLES_LO);
      h2 = kernel_->read(FOLDSIM_REG_HCYCLES_HI);
    } while (h != h2);
    return (uint64_t(h) << 32) | l;
  };
  // An MMCM relocks within about 100 us of a reconfiguration; 5 ms is past
  // it. 50 ms of counting is 2.5 M cycles at 50 MHz: the register reads
  // around it (microseconds) move the rate far less than the 2 % band.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t c0 = host();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const uint64_t c1 = host();
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double hz = double(c1 - c0) / dt;
  printf("[VXDRV] kernel clock measured %.0f Hz over %.3f s (driver reports %lu Hz, attempt %d)\n", hz,
         dt, (unsigned long)want_hz, attempt + 1);
  // A 2 % band: the read latencies around the interval are far below it;
  // a clock left at another rate is far outside it.
  if (hz < 0.98 * double(want_hz) || hz > 1.02 * double(want_hz)) {
    fprintf(stderr, "[VXDRV] the kernel clock is not the rate the clock driver reports%s\n",
            attempt < 3 ? ": setting it again" : "");
    return -1;
  }
  return 0;
}

  // A design that fails to come up stays loaded: leave it clocked below any
  // image's timing so it cannot disturb the shell before the next load.
  void park_clock() noexcept {
    constexpr uint64_t kSafeHz = 50000000;
    if (!device_)
      return;
    try {
      device_->setFrequency(kSafeHz);
      fprintf(stderr, "[VXDRV] kernel clock parked at %lu Hz\n",
              (unsigned long)device_->getFrequency());
    } catch (...) {
    }
  }

  ~transport_t() {
    if (staging_ != nullptr)
      munmap(staging_, kStaging);
    if (staging_fd_ >= 0)
      close(staging_fd_);
  }

  int reg_write(uint32_t off, uint32_t v) {
    VRT_TRY()
      kernel_->write(off, v);
    VRT_CATCH(-1)
    return 0;
  }

  int reg_read(uint32_t off, uint32_t* v) {
    VRT_TRY()
      *v = kernel_->read(off);
    VRT_CATCH(-1)
    return 0;
  }

  // QDMA moves any byte range: only the offset into the staging buffer must
  // be page aligned, not the device address or the length. A write is the
  // bytes it writes, with no read of the pages around them.
  int mem_write(uint64_t addr, const void* src, uint64_t n) {
    return dev_write(kMemBase + addr, src, n);
  }

  // Device memory past the target's, for the simulator's own use, outside the
  // target's 4 GB (HBM regions 0-7), as one vrtd buffer: one contiguous device
  // address range, within one 512 MiB region up to a region's size, across
  // consecutive regions above it. What fits beside the transfers' buffer
  // takes its region (kDmaRegion), as it always has; anything larger starts
  // at the next region's base and runs through the regions after it.
  int dev_alloc(uint64_t n, uint64_t *dev_addr) {
    const uint32_t region = (n <= kRegionBytes - kDmaChunk) ? kDmaRegion : kDmaRegion + 1;
    try {
      auto vdev = session_->getDeviceByBdf(bdf_);
      own_.push_back(std::make_unique<vrtd::Buffer>(vdev.openHbmBuffer(region, n)));
    } catch (const std::exception &e) {
      fprintf(stderr, "[VXDRV] vrtd refused %lu bytes of HBM from region %u: %s%s\n",
              (unsigned long)n, region, e.what(),
              n > kRegionBytes ? " (a buffer over one 512 MiB region needs vrtd's multi-region "
                                 "allocation, SLASH vrtd-multi-region)"
                               : "");
      return -1;
    }
    const uint64_t addr = own_.back()->getPhysAddr();
    if (own_.back()->getSize() < n) {
      fprintf(stderr, "[VXDRV] vrtd returned %lu bytes at 0x%lx for a request of %lu\n",
              (unsigned long)own_.back()->getSize(), (unsigned long)addr, (unsigned long)n);
      own_.pop_back();
      return -1;
    }
    if (n > kRegionBytes) {
      printf("[VXDRV] %lu bytes of device memory at 0x%lx (HBM regions %lu-%lu, one buffer)\n",
             (unsigned long)n, (unsigned long)addr, (unsigned long)((addr - kMemBase) / kRegionBytes),
             (unsigned long)((addr + n - 1 - kMemBase) / kRegionBytes));
    }
    *dev_addr = addr;
    return 0;
  }

  int dev_write(uint64_t dev_addr, const void *src, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* bytes = static_cast<const uint8_t*>(src);
    while (n != 0) {
      const uint64_t span = std::min<uint64_t>(kDmaChunk, n);
      std::memcpy(staging_, bytes, span);
      if (dma(dev_addr, staging_, span, true) != 0) {
        return -1;
      }
      dev_addr += span;
      bytes += span;
      n -= span;
    }
    return 0;
  }

  int mem_read(uint64_t addr, void* dst, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* bytes = static_cast<uint8_t*>(dst);
    while (n != 0) {
      const uint64_t span = std::min<uint64_t>(kDmaChunk, n);
      if (dma(kMemBase + addr, staging_, span, false) != 0) {
        return -1;
      }
      std::memcpy(bytes, staging_, span);
      addr += span;
      bytes += span;
      n -= span;
    }
    return 0;
  }

private:
  static constexpr uint64_t kDmaChunk = 64ull << 20;
  static constexpr uint64_t kStaging = kDmaChunk;
  // vrtd's HBM regions (allocator.h REGION_SIZE): the target's 4 GB are
  // regions 0-7; the transfers' buffer is in kDmaRegion.
  static constexpr uint64_t kRegionBytes = 512ull << 20;
  static constexpr uint32_t kDmaRegion = 8;

  // `len` bytes at device address `dev_addr`, from or to `host` in the
  // staging buffer, page aligned.
  int dma(uint64_t dev_addr, uint8_t *host, uint64_t len, bool to_device) {
    struct slash_qdma_transfer xfer = {};
    xfer.size = sizeof(xfer);
    xfer.count = 1;
    xfer.xfers[0].qpair_index = 0;
    xfer.xfers[0].direction = to_device ? SLASH_QDMA_XFER_H2C : SLASH_QDMA_XFER_C2H;
    xfer.xfers[0].buf_fd = staging_fd_;
    xfer.xfers[0].buf_offset = static_cast<uint64_t>(host - staging_);
    xfer.xfers[0].dev_addr = dev_addr;
    xfer.xfers[0].length = len;
    const int n = ioctl(fd_, SLASH_QDMA_QPAIR_IOCTL_TRANSFER, &xfer);
    if (n < 0 || static_cast<uint64_t>(n) != len) {
      fprintf(stderr, "[VXDRV] QDMA %s of %lu bytes at 0x%lx failed: %s\n",
              to_device ? "write" : "read", (unsigned long)len,
              (unsigned long)dev_addr, n < 0 ? strerror(errno) : "short");
      return -1;
    }
    return 0;
  }

  std::unique_ptr<vrt::Device> device_;
  std::unique_ptr<vrt::Kernel> kernel_;
  std::unique_ptr<vrtd::Session> session_;
  std::unique_ptr<vrtd::Buffer> dma_;
  std::vector<std::unique_ptr<vrtd::Buffer>> own_;
  std::string bdf_;
  int fd_ = -1;
  int staging_fd_ = -1;
  uint8_t* staging_ = nullptr;
  std::mutex mutex_;
};

#endif

// What the host spent on the transport: register accesses, and device-memory
// transfers, with their wall time.
struct transport_stats_t {
  uint64_t reads = 0, writes = 0, dma_bytes = 0;
  double reg_s = 0, dma_s = 0;
};

class timer_t {
public:
  explicit timer_t(double& total) : total_(total), start_(std::chrono::steady_clock::now()) {}
  ~timer_t() {
    total_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  }

private:
  double& total_;
  std::chrono::steady_clock::time_point start_;
};

// The transport, counted.
class counted_transport_t : public transport_t {
public:
  int reg_write(uint32_t off, uint32_t v) {
    timer_t t(stats.reg_s);
    ++stats.writes;
    return transport_t::reg_write(off, v);
  }
  int reg_read(uint32_t off, uint32_t* v) {
    timer_t t(stats.reg_s);
    ++stats.reads;
    return transport_t::reg_read(off, v);
  }
  int mem_write(uint64_t addr, const void* src, uint64_t n) {
    timer_t t(stats.dma_s);
    stats.dma_bytes += n;
    return transport_t::mem_write(addr, src, n);
  }
  int mem_read(uint64_t addr, void* dst, uint64_t n) {
    timer_t t(stats.dma_s);
    stats.dma_bytes += n;
    return transport_t::mem_read(addr, dst, n);
  }
  int dev_write(uint64_t dev_addr, const void *src, uint64_t n) {
    timer_t t(stats.dma_s);
    stats.dma_bytes += n;
    return transport_t::dev_write(dev_addr, src, n);
  }
  transport_stats_t stats;
};

} // namespace

class vx_device {
public:
  vx_device() : cp_(make_cp_hooks()) {}

  ~vx_device() {
    if (open_)
      report();
    // The kernel left reset and quiet (its virtual memories' `zero` low): the
    // shell resets it again when vrtd parks the clock on our exit, and the next
    // process loads its design over it.
    if (rst_present_) {
      drain_reset("close", transport_t::kParkAtExit ? FOLDSIM_RST_PARK : FOLDSIM_RST_GO);
    }
    for (auto& kv : host_regions_)
      free(reinterpret_cast<void*>(kv.first));
    host_regions_.clear();
  }

  int init() {
    if (transport_.init() != 0)
      return -1;
    // The kernel's drain-then-reset, before anything else
    // drives the kernel: on images that have it, a sequence must end DONE (its
    // masters drained, the kernel reset, the masters back on the
    // interconnect), or the device is not used. Images without it read
    // FOLDSIM_ID at that register.
    uint32_t rst_id = 0;
    if (transport_.reg_read(FOLDSIM_REG_RST_ID, &rst_id) != 0) {
      return -1;
    }
    rst_present_ = (rst_id == FOLDSIM_RST_ID);
    if (!rst_present_) {
      printf("[VXDRV] DRAIN-RESET open: none in this image (0x%08x at 0x%x)\n", rst_id, FOLDSIM_REG_RST_ID);
    } else if (drain_reset("open") != 0) {
      return -1;
    }
    uint32_t id = 0, version = 0;
    if (transport_.reg_read(FOLDSIM_REG_ID, &id) != 0 || id != FOLDSIM_ID) {
      fprintf(stderr, "[VXDRV] the kernel is not a foldsim simulator (id 0x%08x)\n", id);
      return -1;
    }
    if (transport_.reg_read(FOLDSIM_REG_VERSION, &version) != 0 || version != FOLDSIM_VERSION) {
      fprintf(stderr, "[VXDRV] the kernel's register map is version %u, this runtime's %u\n",
              version, FOLDSIM_VERSION);
      return -1;
    }
    // The memory model: the platform memory's DRAM, as the bank model times
    // it. VORTEX_DRAM_REFRESH=off|bank|all: its refresh, as the
    // simulators' bank model takes it.
    const char* refresh = getenv("VORTEX_DRAM_REFRESH");
    const std::string refresh_name = (refresh != nullptr) ? refresh : "";
    if (refresh_name == "bank") {
      refresh_ = FOLDSIM_MEM_REFRESH_BANK;
    } else if (refresh_name == "all") {
      refresh_ = FOLDSIM_MEM_REFRESH_ALL;
    } else if (!refresh_name.empty() && refresh_name != "off") {
      fprintf(stderr, "[VXDRV] VORTEX_DRAM_REFRESH must be off, bank or all (got '%s')\n", refresh);
      return -1;
    }
    if (this->setup_bank_model() != 0)
      return -1;
    // VORTEX_FOLDSIM_BUBBLE=<percent>: idle slots in the simulator's frames, which
    // must not change what the target does, only the host cycles it takes.
    const char *bubble = getenv("VORTEX_FOLDSIM_BUBBLE");
    if (bubble != nullptr) {
      const int percent = atoi(bubble);
      const uint32_t rate = uint32_t(percent) * 256u / 100u;
      uint32_t got = 0;
      if (percent < 0 || percent > 99) {
        fprintf(stderr, "[VXDRV] VORTEX_FOLDSIM_BUBBLE must be 0 to 99 (got '%s')\n", bubble);
        return -1;
      }
      if (reg_write(FOLDSIM_REG_BUBBLE, rate) != 0 || transport_.reg_read(FOLDSIM_REG_BUBBLE, &got) != 0) {
        return -1;
      }
      if (got != rate) {
        fprintf(stderr, "[VXDRV] VORTEX_FOLDSIM_BUBBLE: this simulator takes no idle slots (built without --bubbles)\n");
        return -1;
      }
    }
    const uint64_t mem_base = transport_.mem_base();
    if (reg_write(FOLDSIM_REG_MEM_BASE_LO, uint32_t(mem_base)) != 0 ||
        reg_write(FOLDSIM_REG_MEM_BASE_HI, uint32_t(mem_base >> 32)) != 0 ||
        reg_write(FOLDSIM_REG_CTRL, 1) != 0)
      return -1;
    if (this->setup_vmem() != 0) {
      return -1;
    }
    // A target left running by an earlier process is reset, as a card's
    // native driver resets its device on open: Vortex counts VX_CFG_RESET_DELAY
    // cycles of reset before it takes a request. The reset also clears a
    // memory error that process left, so only the state after it counts, and
    // starts the memory model with its settings and refresh.
    uint32_t s = 0;
    if (command(FOLDSIM_CMD_RESET, refresh_, 64) != 0 || wait_idle(false) != 0 || status(&s) != 0)
      return -1;
    if (mem_error(s))
      return -1;
    if (this->settle() != 0) {
      return -1;
    }
    // The virtual memories' telemetry counts from the kernel's reset: this process's share is from here.
    vmem_tel_base_ = vmem_tel();
    open_ = true;
    return 0;
  }

  // The virtual memories' controllers' telemetry counters (FOLDSIM_REG_VMEM_TEL), since the kernel's reset; none on
  // images without them. Controllers past the simulator's plain virtual memories are its page engines and link
  // streams, in the order the kernel numbers its controllers.
  std::vector<std::vector<uint64_t>> vmem_tel() {
    std::vector<std::vector<uint64_t>> t;
    uint32_t caps = 0;
    if (transport_.reg_read(FOLDSIM_REG_VMEM_TEL_SEL, &caps) != 0 || caps == 0) {
      return t;
    }
    const uint32_t n = caps & 0xffff, counters = std::min<uint32_t>((caps >> 16) & 0xff, FOLDSIM_VMEM_NUM_TEL);
    for (uint32_t k = 0; k < n; ++k) {
      transport_.reg_write(FOLDSIM_REG_VMEM_TEL_SEL, k);
      // The kernel registers the pick twice before the counters: a read of the count first.
      transport_.reg_read(FOLDSIM_REG_VMEM_TEL_SEL, &caps);
      std::vector<uint64_t> c(FOLDSIM_VMEM_NUM_TEL, 0);
      for (uint32_t i = 0; i < counters; ++i) {
        c[i] = read64(FOLDSIM_REG_VMEM_TEL(i));
      }
      t.push_back(c);
    }
    return t;
  }

  // After a reset Vortex's caches invalidate their lines, a set per cycle,
  // and hold every request until they have. The host's next command comes as
  // many target cycles later as the simulator runs in the host's time: fewer
  // the slower it simulates (bubbles, a large II, state off chip), so a
  // kernel started inside the invalidation would wait for it and its cycles
  // would depend on the host. The target first runs past it:
  // VORTEX_FOLDSIM_SETTLE=<target cycles>, by default twice the most sets a
  // cache of this machine has in a bank plus the reset's spread.
  static uint64_t cache_sets(uint64_t size, uint64_t line, uint64_t ways, uint64_t banks) {
    const uint64_t d = line * ways * banks;
    return d ? size / d : 0;
  }
  static uint64_t settle_default() {
    uint64_t sets = 0;
#if defined(VX_CFG_ICACHE_SIZE) && defined(VX_CFG_ICACHE_NUM_WAYS) && defined(VX_CFG_ICACHE_NUM_BANKS) && defined(VX_CFG_L1_LINE_SIZE)
    sets = std::max(sets, cache_sets(VX_CFG_ICACHE_SIZE, VX_CFG_L1_LINE_SIZE, VX_CFG_ICACHE_NUM_WAYS,
                                     VX_CFG_ICACHE_NUM_BANKS));
#endif
#if defined(VX_CFG_DCACHE_SIZE) && defined(VX_CFG_DCACHE_NUM_WAYS) && defined(VX_CFG_DCACHE_NUM_BANKS) && defined(VX_CFG_DCACHE_LINE_SIZE)
    sets = std::max(sets, cache_sets(VX_CFG_DCACHE_SIZE, VX_CFG_DCACHE_LINE_SIZE, VX_CFG_DCACHE_NUM_WAYS,
                                     VX_CFG_DCACHE_NUM_BANKS));
#endif
#if defined(VX_CFG_L2_ENABLE) && defined(VX_CFG_L2_SIZE) && defined(VX_CFG_L2_NUM_WAYS) && defined(VX_CFG_L2_NUM_BANKS) && defined(VX_CFG_L2_LINE_SIZE)
    sets = std::max(sets, cache_sets(VX_CFG_L2_SIZE, VX_CFG_L2_LINE_SIZE, VX_CFG_L2_NUM_WAYS,
                                     VX_CFG_L2_NUM_BANKS));
#endif
#if defined(VX_CFG_L3_ENABLE) && defined(VX_CFG_L3_SIZE) && defined(VX_CFG_L3_NUM_WAYS) && defined(VX_CFG_L3_NUM_BANKS) && defined(VX_CFG_L3_LINE_SIZE)
    sets = std::max(sets, cache_sets(VX_CFG_L3_SIZE, VX_CFG_L3_LINE_SIZE, VX_CFG_L3_NUM_WAYS,
                                     VX_CFG_L3_NUM_BANKS));
#endif
    return sets ? 2 * sets + 256 : 4096;
  }
  int settle() {
    uint64_t cycles = settle_default();
    if (const char *e = getenv("VORTEX_FOLDSIM_SETTLE")) {
      char *end = nullptr;
      cycles = strtoull(e, &end, 0);
      if (e[0] == '\0' || *end != '\0') {
        fprintf(stderr, "[VXDRV] VORTEX_FOLDSIM_SETTLE must be a count of target cycles (got '%s')\n", e);
        return -1;
      }
    }
    const uint64_t from = read64(FOLDSIM_REG_TCYCLES_LO);
    uint64_t last = from;
    auto last_progress = std::chrono::steady_clock::now();
    for (;;) {
      if (failed_) {
        return -1;
      }
      const uint64_t now = read64(FOLDSIM_REG_TCYCLES_LO);
      if (now - from >= cycles) {
        poll_backoff(false);
        return 0;
      }
      if (now != last) {
        last = now;
        last_progress = std::chrono::steady_clock::now();
      } else if (elapsed_s(last_progress) > control_timeout_s_) {
        return fail("the target stopped advancing while it settled after its reset", true);
      }
      poll_backoff(true);
    }
  }

  // ----- CP register channel -----
  // No hardware CP: the functional model answers, ticked around each access.
  // The model's hooks return no status: a device error they hit fails every
  // access from then on, so the command that hit it does not complete as a
  // success.
  int cp_reg_write(uint32_t off, uint32_t value) {
    cp_.mmio_write(off, value);
    for (int i = 0; i < 256 && cp_.busy(); ++i)
      cp_.tick();
    return failed_ ? -1 : 0;
  }

  int cp_reg_read(uint32_t off, uint32_t* value) {
    for (int i = 0; i < 256 && cp_.busy(); ++i)
      cp_.tick();
    *value = cp_.mmio_read(off);
    return failed_ ? -1 : 0;
  }

  // ----- CP-visible host memory -----
  // The CP model reads host memory directly; only device memory crosses the
  // transport.
  int host_mem_alloc(uint64_t size, void** host_ptr, uint64_t* cp_addr) {
    uint64_t asize = aligned_size(size, CACHE_BLOCK_SIZE);
    void* ptr = aligned_alloc(CACHE_BLOCK_SIZE, asize);
    if (ptr == nullptr)
      return -1;
    std::lock_guard<std::mutex> g(host_mu_);
    host_regions_[reinterpret_cast<uint64_t>(ptr)] = asize;
    *host_ptr = ptr;
    *cp_addr = reinterpret_cast<uint64_t>(ptr);
    return 0;
  }

  int host_mem_free(uint64_t cp_addr) {
    {
      std::lock_guard<std::mutex> g(host_mu_);
      auto it = host_regions_.find(cp_addr);
      if (it == host_regions_.end())
        return -1;
      host_regions_.erase(it);
    }
    free(reinterpret_cast<void*>(cp_addr));
    return 0;
  }

  int host_mem_pull(uint64_t /*cp_addr*/) { return 0; }
  int host_mem_push(uint64_t /*cp_addr*/) { return 0; }

#if defined(FOLDSIM_KRIA)
  // Device addresses are IOVAs the driver backs on demand, as for the native
  // Kria runtime (callbacks.inc's dev_mem_map).
  int dev_mem_map(uint64_t addr, uint64_t size) { return transport_.dev_mem_map(addr, size); }
  int dev_mem_unmap(uint64_t addr) { return transport_.dev_mem_unmap(addr); }
#endif

private:
  int reg_write(uint32_t off, uint32_t v) { return transport_.reg_write(off, v); }

#define FOLDSIM_STR_(x) #x
#define FOLDSIM_STR(x) FOLDSIM_STR_(x)

  // The bank model's settings: the platform memory this runtime was built for
  // (VX_CFG_PLATFORM_MEMORY_*), its data-sheet timings in DRAM clocks as
  // dram_sim derives them, and dram_sim's controller queues and write
  // watermarks; every port's channel takes the same. They take effect at the
  // target reset that follows. The image fixes the structure: a channel per
  // memory port of the target it was built for.
  int setup_bank_model() {
    uint32_t caps = 0;
    if (transport_.reg_read(FOLDSIM_REG_MEM_CAPS, &caps) != 0)
      return -1;
    mem_ports_ = FOLDSIM_MEM_CAPS_PORTS(caps);
    if (mem_ports_ == 0) {
      fprintf(stderr, "[VXDRV] this foldsim image reports no memory ports\n");
      return -1;
    }
    dram_timing::Standard standard;
    try {
      standard = dram_timing::parse_standard(FOLDSIM_STR(VX_CFG_PLATFORM_MEMORY_TYPE));
    } catch (const std::exception& e) {
      fprintf(stderr, "[VXDRV] %s\n", e.what());
      return -1;
    }
    const uint32_t rate = VX_CFG_PLATFORM_MEMORY_DATA_RATE;
    const uint32_t clock = VX_CFG_PLATFORM_CLOCK_RATE;
    const auto t = dram_timing::clocks(standard, rate);
    const auto g = dram_timing::geometry(standard);
    const uint32_t v[FOLDSIM_MEM_NUM_TIMINGS] = {
      t.BL, t.CCDS, t.CCDL, t.CL, t.CWL, t.RCDRD, t.RCDWR, t.RP, t.RAS, t.RC,
      t.RTP, t.WR, t.RRDS, t.RRDL, t.FAW, t.WTRS, t.WTRL, g.rtw_extra};
    const uint32_t time_max = (1u << FOLDSIM_MEM_CAPS_TIME_W(caps)) - 1;
    for (uint32_t x : v) {
      if (x > time_max) {
        fprintf(stderr, "[VXDRV] a DRAM timing of %u clocks exceeds the image's %u\n", x, time_max);
        return -1;
      }
    }
    // The image places ACTs under tRRD and the per-bank timings; tFAW it
    // leaves to tRRD, which covers it wherever four tRRD_S span a tFAW.
    if (4 * t.RRDS < t.FAW) {
      fprintf(stderr, "[VXDRV] the bank model of this image does not model tFAW, which %s at "
              "%u MT/s needs (tRRD_S %u, tFAW %u clocks)\n",
              FOLDSIM_STR(VX_CFG_PLATFORM_MEMORY_TYPE), rate, t.RRDS, t.FAW);
      return -1;
    }
    if (rate > 0xffff || clock > 0xffff || VX_CFG_PLATFORM_MEMORY_LATENCY > 0xffff
     || VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE > 0xffff) {
      fprintf(stderr, "[VXDRV] the platform memory's settings exceed the bank model's registers\n");
      return -1;
    }
    const uint32_t geom = g.log2_pcs | (g.log2_bgs << 2) | (g.log2_banks << 4)
                        | (g.log2_row_bursts << 6) | (g.log2_visit << 10)
                        | (uint32_t(g.two_clock_act) << 12);
    const uint32_t queue = VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE | (32u << 16) | (32u << 24);
    const uint32_t wmark = 26u | (7u << 8);
    if (reg_write(FOLDSIM_REG_MEM_CLOCK, rate | (clock << 16)) != 0 ||
        reg_write(FOLDSIM_REG_MEM_LATENCY, VX_CFG_PLATFORM_MEMORY_LATENCY) != 0 ||
        reg_write(FOLDSIM_REG_MEM_QUEUE, queue) != 0 ||
        reg_write(FOLDSIM_REG_MEM_GEOM, geom) != 0 ||
        reg_write(FOLDSIM_REG_MEM_WMARK, wmark) != 0)
      return -1;
    for (uint32_t i = 0; i < FOLDSIM_MEM_NUM_TIMINGS; ++i) {
      if (reg_write(FOLDSIM_REG_MEM_TIMING(i), v[i]) != 0)
        return -1;
    }
    // Refresh as the bank model takes it (DramBankModel::Config::set_refresh).
    if (refresh_ != 0) {
      const auto r = dram_timing::refresh(standard, rate);
      const uint32_t banks = 1u << (g.log2_pcs + g.log2_bgs + g.log2_banks);
      const bool all = (refresh_ == FOLDSIM_MEM_REFRESH_ALL);
      const uint32_t refi = all ? r.REFI : r.REFI / banks;
      const uint32_t rfc = all ? r.RFC : r.RFCPB;
      if (refi > 0xffff || rfc > 0xffff) {
        fprintf(stderr, "[VXDRV] the refresh timings exceed the bank model's registers\n");
        return -1;
      }
      if (reg_write(FOLDSIM_REG_MEM_REFI, refi) != 0 || reg_write(FOLDSIM_REG_MEM_RFC, rfc) != 0)
        return -1;
      // A bank refreshing beyond the reservations' reach holds every request
      // behind one to it at the channel's ingress: refresh then costs more
      // than it would with the reach to place them.
      const uint32_t horizon = FOLDSIM_MEM_CAPS_HORIZON(caps) - 64;
      if (rfc >= horizon) {
        fprintf(stderr, "[VXDRV] warning: a refresh keeps its bank %u DRAM clocks, past this image's "
                "%u-clock horizon: refresh costs more here than it would in a channel that could "
                "place the requests behind it\n", rfc, horizon);
      }
    }
    return 0;
  }

  // The simulator's virtual memories (foldsim --virtual-memories): device
  // memory of their own, cleared as an on-chip RAM starts, and placed before
  // the simulator takes a step; the kernel is told it is clear, so its
  // controllers answer rows nobody has written on chip. A kernel without them
  // reads 0 bytes. The region is placed (VMEM_BASE_LO) before it is cleared:
  // the move has the controllers finish what an earlier process left them and
  // write its rows back to its own region, which may be this one, so the
  // clear waits for that (STATUS VMEM_MOVE; a kernel without moves never sets it).
  int setup_vmem() {
    // The space's size is 64-bit: VMEM_BYTES_HI is its high word for a space
    // of 4 GiB or more, and reads 0 in kernels without the register.
    uint32_t bytes = 0, bytes_hi = 0;
    if (transport_.reg_read(FOLDSIM_REG_VMEM_BYTES, &bytes) != 0 ||
        transport_.reg_read(FOLDSIM_REG_VMEM_BYTES_HI, &bytes_hi) != 0) {
      return -1;
    }
    vmem_bytes_ = (uint64_t(bytes_hi) << 32) | bytes;
    if (vmem_bytes_ == 0) {
      return 0;
    }
    if (transport_.dev_alloc(vmem_bytes_, &vmem_base_) != 0) {
      fprintf(stderr, "[VXDRV] cannot allocate %lu bytes of device memory for the virtual memories\n",
              (unsigned long)vmem_bytes_);
      return -1;
    }
    // The memories' regions are 4 KiB aligned within the space, and so must
    // the space be.
    if ((vmem_base_ & 0xfff) != 0) {
      fprintf(stderr, "[VXDRV] the virtual memories' device memory at 0x%lx is not 4 KiB aligned\n",
              (unsigned long)vmem_base_);
      return -1;
    }
    // Masters that reach another bank than the region's get a copy there and
    // the window onto it, before the region is placed.
    uint32_t mwin_info = 0;
    if (transport_.reg_read(FOLDSIM_REG_MWIN_INFO, &mwin_info) != 0 ||
        transport_.place_windows(vmem_base_, vmem_bytes_, mwin_info, [this](uint32_t i, uint64_t w) {
          return (reg_write(FOLDSIM_REG_MWIN(i), uint32_t(w)) != 0 ||
                  reg_write(FOLDSIM_REG_MWIN(i) + 4, uint32_t(w >> 32)) != 0) ? -1 : 0;
        }) != 0) {
      return -1;
    }
    if (reg_write(FOLDSIM_REG_VMEM_BASE_LO, uint32_t(vmem_base_)) != 0 ||
        poll([](uint32_t s) { return !(s & FOLDSIM_STATUS_VMEM_MOVE); }, false,
             "moved its virtual memories") != 0) {
      return -1;
    }
    const std::vector<uint8_t> zeros(std::min<uint64_t>(vmem_bytes_, 1ull << 20), 0);
    for (uint64_t off = 0; off < vmem_bytes_; off += zeros.size()) {
      if (transport_.dev_write(vmem_base_ + off, zeros.data(),
                               std::min<uint64_t>(zeros.size(), vmem_bytes_ - off)) != 0) {
        return -1;
      }
    }
    if (reg_write(FOLDSIM_REG_VMEM_ZERO, 1) != 0 ||
        reg_write(FOLDSIM_REG_VMEM_BASE_HI, uint32_t(vmem_base_ >> 32)) != 0) {
      return -1;
    }
    return 0;
  }

  uint64_t read64(uint32_t lo) {
    uint32_t l = 0, h = 0, h2 = 0;
    do {
      transport_.reg_read(lo + 4, &h);
      transport_.reg_read(lo, &l);
      transport_.reg_read(lo + 4, &h2);
    } while (h != h2);
    return (uint64_t(h) << 32) | l;
  }

  // How fast the simulator ran since the kernel's reset: target cycles, the
  // kernel clock's cycles, and those a target cycle waited for device memory.
  void report() {
    const uint64_t target = read64(FOLDSIM_REG_TCYCLES_LO);
    const uint64_t host = read64(FOLDSIM_REG_HCYCLES_LO);
    const uint64_t stall = read64(FOLDSIM_REG_MSTALL_LO);
    fprintf(stderr,
            "[foldsim] target cycles=%lu host cycles=%lu host/target=%.2f memory waits=%lu\n",
            (unsigned long)target, (unsigned long)host,
            target ? double(host) / double(target) : 0.0, (unsigned long)stall);
    if (vmem_bytes_ != 0) {
      fprintf(stderr, "[foldsim] virtual memories: %lu bytes of device memory at 0x%lx\n",
              (unsigned long)vmem_bytes_, (unsigned long)vmem_base_);
    }
    // Each controller's telemetry, this process's share.
    {
      const auto now = vmem_tel();
      uint64_t sum[FOLDSIM_VMEM_NUM_TEL] = {};
      for (size_t k = 0; k < now.size(); ++k) {
        uint64_t d[FOLDSIM_VMEM_NUM_TEL];
        for (int i = 0; i < FOLDSIM_VMEM_NUM_TEL; ++i) {
          d[i] = now[k][i] - (k < vmem_tel_base_.size() ? vmem_tel_base_[k][i] : 0);
          sum[i] += d[i];
        }
        fprintf(stderr,
                "[foldsim] vmem %zu: %lu reads (%lu on chip, %lu row fetches), %lu writes, %lu write-backs; "
                "%lu host cycles without room, %lu with a read on AXI\n",
                k, (unsigned long)d[FOLDSIM_VMEM_TEL_RD], (unsigned long)d[FOLDSIM_VMEM_TEL_LOCAL],
                (unsigned long)d[FOLDSIM_VMEM_TEL_FETCH], (unsigned long)d[FOLDSIM_VMEM_TEL_WR],
                (unsigned long)d[FOLDSIM_VMEM_TEL_WB], (unsigned long)d[FOLDSIM_VMEM_TEL_STALL],
                (unsigned long)d[FOLDSIM_VMEM_TEL_BUSY]);
      }
      if (!now.empty()) {
        fprintf(stderr, "[foldsim] vmem all %zu: %lu reads (%lu on chip, %lu row fetches), %lu writes, %lu write-backs\n",
                now.size(), (unsigned long)sum[FOLDSIM_VMEM_TEL_RD], (unsigned long)sum[FOLDSIM_VMEM_TEL_LOCAL],
                (unsigned long)sum[FOLDSIM_VMEM_TEL_FETCH], (unsigned long)sum[FOLDSIM_VMEM_TEL_WR],
                (unsigned long)sum[FOLDSIM_VMEM_TEL_WB]);
      }
    }
    // Each class finishes each of its threads once a target cycle, so its
    // finishes per host cycle is how busy its one physical copy is.
    uint32_t classes = 0;
    transport_.reg_read(FOLDSIM_REG_NUM_CLASSES, &classes);
    std::string line;
    for (uint32_t c = 0; c < classes && host != 0; ++c) {
      const uint64_t finishes = read64(FOLDSIM_REG_FINISH(c));
      char buf[64];
      snprintf(buf, sizeof(buf), " %u:%.1f%%", c, 100.0 * double(finishes) / double(host));
      line += buf;
    }
    if (!line.empty())
      fprintf(stderr, "[foldsim] class busy:%s\n", line.c_str());
    // The bank model's counters, per channel and, with several, in all.
    {
      uint64_t total[FOLDSIM_MEM_NUM_STATS] = {};
      for (uint32_t p = 0; p <= mem_ports_; ++p) {
        uint64_t st[FOLDSIM_MEM_NUM_STATS];
        const bool all = (p == mem_ports_);
        if (all && mem_ports_ == 1)
          break;
        for (uint32_t i = 0; i < FOLDSIM_MEM_NUM_STATS; ++i) {
          st[i] = all ? total[i] : read64(FOLDSIM_REG_MEM_STATS(p, i));
          total[i] += all ? 0 : st[i];
        }
        char who[32] = "bank model";
        if (!all && mem_ports_ > 1)
          snprintf(who, sizeof(who), "bank model, channel %u", p);
        const uint64_t reads = st[FOLDSIM_MEM_STAT_READS];
        fprintf(stderr,
                "[foldsim] %s: %lu reads, %lu writes; row hits %lu, misses %lu, conflicts %lu; "
                "mean read latency %.1f cycles; %lu refreshes; %lu cycles full\n",
                who, (unsigned long)reads, (unsigned long)st[FOLDSIM_MEM_STAT_WRITES],
                (unsigned long)st[FOLDSIM_MEM_STAT_HITS], (unsigned long)st[FOLDSIM_MEM_STAT_MISSES],
                (unsigned long)st[FOLDSIM_MEM_STAT_CONFLICTS],
                reads ? double(int64_t(st[FOLDSIM_MEM_STAT_LATENCY])) / double(reads) : 0.0,
                (unsigned long)st[FOLDSIM_MEM_STAT_REFRESHES], (unsigned long)st[FOLDSIM_MEM_STAT_FULL]);
      }
    }
    const auto& st = transport_.stats;
    fprintf(stderr,
            "[foldsim] host: %lu register reads, %lu writes in %.3f s; %lu bytes of device memory in %.3f s\n",
            (unsigned long)st.reads, (unsigned long)st.writes, st.reg_s,
            (unsigned long)st.dma_bytes, st.dma_s);
  }

  // Latches a device error: reported once, and every later access fails. A
  // timeout (the target or a launch stopped) also drains and resets the
  // kernel, so it holds no transaction in flight when the next design loads.
  int fail(const char *what, bool timed_out = false) {
    if (!failed_) {
      fprintf(stderr, "[VXDRV] %s\n", what);
      failed_ = true;
      if (timed_out && rst_present_) {
        drain_reset("timeout");
      }
    }
    return -1;
  }

  // One drain-then-reset sequence: started, then its outcome once its count
  // moved (FOLDSIM_REG_RST_STATUS). A line for the card's runner:
  // "[VXDRV] DRAIN-RESET <why>: DONE|REFUSED|UNSETTLED|FAILED ...". 0 on DONE.
  // The wait is bounded: VORTEX_FOLDSIM_DRAIN_WAIT_S seconds on the card
  // (default 2; a sequence takes milliseconds), a million register reads in
  // the emulator (which advances only as it is accessed).
  int drain_reset(const char *why, uint32_t ctrl = FOLDSIM_RST_GO) {
    uint32_t s0 = 0, s = 0;
    if (transport_.reg_read(FOLDSIM_REG_RST_STATUS, &s0) != 0 ||
        transport_.reg_write(FOLDSIM_REG_RST_CTRL, ctrl) != 0) {
      printf("[VXDRV] DRAIN-RESET %s: FAILED (the reset block does not answer)\n", why);
      return -1;
    }
    const char *w = getenv("VORTEX_FOLDSIM_DRAIN_WAIT_S");
    const double wait_s = (w != nullptr && w[0] != '\0') ? atof(w) : 2.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t n = 0;; ++n) {
      if (transport_.reg_read(FOLDSIM_REG_RST_STATUS, &s) != 0) {
        printf("[VXDRV] DRAIN-RESET %s: FAILED (its status does not answer)\n", why);
        return -1;
      }
      if (FOLDSIM_RST_STATUS_COUNT(s) != FOLDSIM_RST_STATUS_COUNT(s0) && !(s & FOLDSIM_RST_STATUS_BUSY)) {
        break;
      }
      if (transport_t::kRunsOnItsOwn ? (elapsed_s(t0) > wait_s) : (n > 1000000)) {
        printf("[VXDRV] DRAIN-RESET %s: FAILED (no outcome; status 0x%08x)\n", why, s);
        return -1;
      }
      if (transport_t::kRunsOnItsOwn) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }
    uint32_t busy = 0, refused = 0, cycles = 0;
    transport_.reg_read(FOLDSIM_REG_RST_BUSY, &busy);
    transport_.reg_read(FOLDSIM_REG_RST_REFUSED, &refused);
    transport_.reg_read(FOLDSIM_REG_RST_CYCLES, &cycles);
    const bool done = (s & FOLDSIM_RST_STATUS_DONE) != 0;
    const char *verdict = done                                 ? "DONE"
                          : (s & FOLDSIM_RST_STATUS_REFUSED)   ? "REFUSED"
                          : (s & FOLDSIM_RST_STATUS_UNSETTLED) ? "UNSETTLED"
                                                               : "FAILED";
    char not_drained[48] = "";
    if (s & FOLDSIM_RST_STATUS_REFUSED) {
      snprintf(not_drained, sizeof(not_drained), ", not drained 0x%x", refused);
    }
    printf("[VXDRV] DRAIN-RESET %s: %s (status 0x%08x, %u host cycles; masters busy 0x%x%s%s%s)\n", why, verdict, s,
           cycles, busy, not_drained, (s & FOLDSIM_RST_STATUS_ACTIVE) ? "; the kernel ran on after its reset" : "",
           (s & FOLDSIM_RST_STATUS_DIRTY) ? "; answers dropped or beats filled: load the image again before a run" : "");
    fflush(stdout);
    return done ? 0 : -1;
  }

  int status(uint32_t* value) {
    if (transport_.reg_read(FOLDSIM_REG_STATUS, value) != 0)
      return fail("cannot read the simulator's status");
    return 0;
  }

  // Polls the status until `done` holds of it. A memory error fails the wait
  // (unless `error_fails` is false), and so does a simulator whose target
  // cycles stop advancing for the control timeout. Progress, not wall time,
  // is the measure: in-process, a large target may legitimately take minutes
  // of wall time to answer a DCR read that flushes its caches.
  template <typename Done>
  int poll(Done done, bool error_fails, const char* what) {
    auto last_progress = std::chrono::steady_clock::now();
    uint32_t last_tcycles = 0;
    if (transport_.reg_read(FOLDSIM_REG_TCYCLES_LO, &last_tcycles) != 0)
      return fail("cannot read the simulator's target cycles");
    uint32_t s = 0;
    for (uint64_t n = 0;; ++n) {
      if (failed_ || status(&s) != 0 || (error_fails && mem_error(s)))
        return -1;
      if (done(s))
        break;
      // Checked only every so often: in-process, a status read is the cheap
      // part of a poll.
      if ((n & 0xff) == 0xff) {
        uint32_t tcycles = 0;
        if (transport_.reg_read(FOLDSIM_REG_TCYCLES_LO, &tcycles) != 0)
          return fail("cannot read the simulator's target cycles");
        if (tcycles != last_tcycles) {
          last_tcycles = tcycles;
          last_progress = std::chrono::steady_clock::now();
        } else if (elapsed_s(last_progress) > control_timeout_s_) {
          char msg[192];
          snprintf(msg, sizeof(msg), "the target has not %s, and has not advanced a cycle in "
                   "%.0f s (status 0x%x); the simulation is stopped", what, control_timeout_s_, s);
          return fail(msg, true);
        }
      }
    }
    return 0;
  }

  // Queues a command once the queue has room.
  int command(uint32_t op, uint32_t addr, uint32_t data) {
    if (poll([](uint32_t s) { return !(s & FOLDSIM_STATUS_FULL); }, true,
             "taken a command") != 0)
      return -1;
    if (reg_write(FOLDSIM_REG_CMD_ADDR, addr) != 0 || reg_write(FOLDSIM_REG_CMD_DATA, data) != 0 ||
        reg_write(FOLDSIM_REG_CMD, op) != 0)
      return fail("cannot queue a command");
    return 0;
  }

  int wait_idle(bool error_fails) {
    return poll([](uint32_t s) { return !(s & FOLDSIM_STATUS_BUSY); }, error_fails,
                "gone idle");
  }

  // The memory endpoint takes single-beat transactions; a target that makes a
  // burst stops the simulation there, busy for good.
  bool mem_error(uint32_t s) {
    if (!(s & FOLDSIM_STATUS_MEM_ERR))
      return false;
    fail("the target made a memory burst, which the memory model does not take; "
         "the simulation is stopped");
    return true;
  }

  static double elapsed_s(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
  }

  // The target runs on its own: once it has been busy for a while, polling it
  // back to back only spins a core, so the poll sleeps, longer the longer the
  // target stays busy (up to kMaxPollSleepUs).
  void poll_backoff(bool busy) {
    if (!transport_t::kRunsOnItsOwn)
      return;
    if (!busy) {
      busy_polls_ = 0;
      return;
    }
    if (++busy_polls_ <= kSpinPolls)
      return;
    const uint64_t us = std::min<uint64_t>(1ull << std::min<uint64_t>(busy_polls_ - kSpinPolls, 7),
                                           kMaxPollSleepUs);
    std::this_thread::sleep_for(std::chrono::microseconds(us));
  }

  // The host pointer behind a cp_addr this backend handed out (cp_addr is the
  // pointer). The CP reaches only those regions as host memory, so an access
  // outside them is a runtime bug.
  void* host_ptr(uint64_t addr, std::size_t bytes) {
    std::lock_guard<std::mutex> g(host_mu_);
    auto it = host_regions_.upper_bound(addr);
    if (it != host_regions_.begin()) {
      --it;
      if (addr >= it->first && addr + bytes <= it->first + it->second)
        return reinterpret_cast<void*>(addr);
    }
    std::fprintf(stderr, "error: CP host access [0x%llx, +%zu) outside every CP-visible host region\n",
                 (unsigned long long)addr, bytes);
    std::abort();
  }

  vortex::CommandProcessor::Hooks make_cp_hooks() {
    vortex::CommandProcessor::Hooks h;
    h.host_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
      std::memcpy(dst, this->host_ptr(addr, bytes), bytes);
    };
    h.host_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
      std::memcpy(this->host_ptr(addr, bytes), src, bytes);
    };
    h.dram_read = [this](uint64_t addr, void* dst, std::size_t bytes) {
      if (failed_ || transport_.mem_read(addr, dst, bytes) != 0) {
        fail("cannot read device memory");
        std::memset(dst, 0, bytes);
      }
    };
    h.dram_write = [this](uint64_t addr, const void* src, std::size_t bytes) {
      if (failed_ || transport_.mem_write(addr, src, bytes) != 0)
        fail("cannot write device memory");
    };
    h.vortex_dcr_write = [this](uint32_t addr, uint32_t value) {
      if (!failed_)
        command(FOLDSIM_CMD_DCR_WRITE, addr, value);
    };
    h.vortex_dcr_read = [this](uint32_t addr, uint32_t tag) -> uint32_t {
      return this->dcr_read(addr, tag);
    };
    h.vortex_start = [this]() {
      if (!failed_ && command(FOLDSIM_CMD_START, 0, 0) == 0) {
        launch_start_ = std::chrono::steady_clock::now();
        if (cmd_trace_) {
          trace_start_ = read64(FOLDSIM_REG_TCYCLES_LO);
          trace_open_ = true;
        }
      }
    };
    // A failed device reads idle, so the launch ends (busy_from_start below);
    // the access after it reports the failure.
    h.vortex_busy = [this]() -> bool {
      uint32_t s = 0;
      if (failed_ || status(&s) != 0 || mem_error(s))
        return false;
      const bool busy = (s & FOLDSIM_STATUS_BUSY) != 0;
      if (!busy && trace_open_)
        this->trace_launch();
      if (busy && launch_timeout_s_ > 0 && elapsed_s(launch_start_) > launch_timeout_s_) {
        char msg[128];
        snprintf(msg, sizeof(msg), "launch exceeded VORTEX_FOLDSIM_TIMEOUT_S=%.0f s; "
                 "the simulation is stopped", launch_timeout_s_);
        fail(msg, true);
        return false;
      }
      poll_backoff(busy);
      return busy;
    };
    // The shell's busy covers a queued start the target has not yet answered
    // with busy, so it holds from the command until the kernel is done. The
    // target runs between two status reads -- on the card while the host is
    // off the CPU or across a PCIe round trip, in-process for the kernel cycles
    // each register access costs -- and a short kernel can be done by the
    // first.
    h.busy_from_start = true;
#ifdef VX_CFG_VM_ENABLE
    h.mmu_fault_report = true;
#endif
    return h;
  }

  uint32_t dcr_read(uint32_t addr, uint32_t tag) {
    uint32_t value = 0;
    if (failed_ || command(FOLDSIM_CMD_DCR_READ, addr, tag) != 0 ||
        poll([](uint32_t s) { return (s & FOLDSIM_STATUS_RSP) != 0; }, true,
             "answered a DCR read") != 0)
      return 0;
    if (transport_.reg_read(FOLDSIM_REG_DCR_RSP, &value) != 0) {
      fail("cannot read a DCR response");
      return 0;
    }
    return value;
  }

  // VORTEX_CMD_TRACE=1: per launch, the target cycle read after its start
  // command and when the host first sees it idle, the gap since the previous
  // one, and core 0's MCYCLE and MINSTRET read after it (busy cycles and
  // retired instructions so far): the rtlsim runtime's line, to find the first
  // launch two simulators of one configuration disagree on. The reads run the
  // target (the host's accesses take target cycles).
  void trace_launch() {
    trace_open_ = false;
    const uint64_t end = read64(FOLDSIM_REG_TCYCLES_LO);
    auto mpm = [this](uint32_t csr) -> uint64_t {
      const uint32_t id = csr - VX_CSR_MPM_BASE;
      const uint32_t lo = this->dcr_read(VX_DCR_BASE_MPM_VALUE, id << 16);
      const uint32_t hi = this->dcr_read(VX_DCR_BASE_MPM_VALUE, (id + 32) << 16);
      return (uint64_t(hi) << 32) | lo;
    };
    const uint64_t mcycle = mpm(VX_CSR_MCYCLE), minstret = mpm(VX_CSR_MINSTRET);
    printf("[VXCMD] launch=%u start=%llu end=%llu dur=%llu gap=%llu mcycle=%llu minstret=%llu\n",
           trace_n_, (unsigned long long)trace_start_, (unsigned long long)end,
           (unsigned long long)(end - trace_start_), (unsigned long long)(trace_start_ - trace_prev_end_),
           (unsigned long long)mcycle, (unsigned long long)minstret);
    fflush(stdout);
    trace_prev_end_ = end;
    ++trace_n_;
  }
  static bool cmd_trace_env() {
    const char* v = getenv("VORTEX_CMD_TRACE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }
  const bool cmd_trace_ = cmd_trace_env();
  bool trace_open_ = false;
  uint32_t trace_n_ = 0;
  uint64_t trace_start_ = 0, trace_prev_end_ = 0;

  // Polls back to back before the first sleep: about a millisecond at a PCIe
  // round trip each.
  static constexpr uint64_t kSpinPolls = 1024;
  static constexpr uint64_t kMaxPollSleepUs = 100;

  // Wall-clock seconds a launch may run before the device is failed; 0, the
  // default, never. A command, DCR read or reset the target leaves unanswered
  // while it advances no cycle for that long fails it too, after 60 s when it
  // is unset.
  static double timeout_env() {
    const char* s = getenv("VORTEX_FOLDSIM_TIMEOUT_S");
    return (s != nullptr && s[0] != '\0') ? atof(s) : 0.0;
  }
  static constexpr double kControlTimeoutS = 60;

  counted_transport_t transport_;
  uint64_t busy_polls_ = 0;
  const double launch_timeout_s_ = timeout_env();
  const double control_timeout_s_ = (launch_timeout_s_ > 0) ? launch_timeout_s_ : kControlTimeoutS;
  std::chrono::steady_clock::time_point launch_start_;
  bool failed_ = false;
  bool open_ = false;
  bool rst_present_ = false;
  uint32_t refresh_ = 0;
  uint32_t mem_ports_ = 1;
  uint64_t vmem_bytes_ = 0, vmem_base_ = 0;
  std::vector<std::vector<uint64_t>> vmem_tel_base_;
  vortex::CommandProcessor cp_;
  std::mutex host_mu_;
  std::map<uint64_t, uint64_t> host_regions_;
};

#include <callbacks.inc>
