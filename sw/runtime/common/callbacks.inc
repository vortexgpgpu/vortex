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
// callbacks.inc — generic vx_dev_init template, included once at the bottom
// of each backend's vortex.cpp (after the vx_device class is declared).
//
// Each backend's class must provide methods with these signatures:
//
//   int init();
//   int cp_reg_write(uint32_t off, uint32_t value);
//   int cp_reg_read (uint32_t off, uint32_t* value);
//   int host_mem_alloc(uint64_t size, void** host_ptr, uint64_t* cp_addr);
//   int host_mem_free (uint64_t cp_addr);
//
// and, on a platform whose device addresses go through an IOMMU, optionally:
//
//   int dev_mem_map  (uint64_t addr, uint64_t size);
//   int dev_mem_unmap(uint64_t addr);
//
// and may provide, when its device reaches host memory directly:
//
//   int mem_import  (uint64_t dev_addr, void* host_ptr, uint64_t size);
//   int mem_unimport(uint64_t dev_addr, uint64_t size);
//
// and, when the device knows the clock it runs at:
//
//   int clock_rate(uint32_t* mhz);
//
// The backend is a pure transport HAL — device memory allocation, DMA and
// capability decoding all live in the common core (sw/runtime/common). The
// CP is the sole command + DMA engine; backends only expose the register
// channel and CP-visible host memory above.
// ============================================================================

#include <type_traits>

// A backend opts into device-address backing by defining dev_mem_map/unmap.
template <typename T, typename = void>
struct vx_has_dev_mem_map : std::false_type {};
template <typename T>
struct vx_has_dev_mem_map<T, std::void_t<decltype(std::declval<T&>().dev_mem_map(uint64_t(0), uint64_t(0))),
                                         decltype(std::declval<T&>().dev_mem_unmap(uint64_t(0)))>>
    : std::true_type {};

template <typename D>
void vx_set_dev_mem_map(callbacks_t* callbacks) {
  callbacks->dev_mem_map   = nullptr;
  callbacks->dev_mem_unmap = nullptr;
  if constexpr (vx_has_dev_mem_map<D>::value) {
    callbacks->dev_mem_map = [](void* dev_ctx, uint64_t addr, uint64_t size) -> int {
      if (nullptr == dev_ctx)
        return -1;
      return reinterpret_cast<D*>(dev_ctx)->dev_mem_map(addr, size);
    };
    callbacks->dev_mem_unmap = [](void* dev_ctx, uint64_t addr) -> int {
      if (nullptr == dev_ctx)
        return -1;
      return reinterpret_cast<D*>(dev_ctx)->dev_mem_unmap(addr);
    };
  }
}

template <typename D, typename = void>
struct vx_has_mem_import : std::false_type {};

template <typename D>
struct vx_has_mem_import<D, std::void_t<decltype(&D::mem_import),
                                        decltype(&D::mem_unimport)>>
    : std::true_type {};

template <typename D>
static void vx_dev_init_import(callbacks_t* callbacks) {
  if constexpr (vx_has_mem_import<D>::value) {
    callbacks->mem_import = [](void* dev_ctx, uint64_t dev_addr,
                               void* host_ptr, uint64_t size) -> int {
      if (nullptr == dev_ctx || nullptr == host_ptr || 0 == size) {
        return -1;
      }
      return reinterpret_cast<D*>(dev_ctx)->mem_import(dev_addr, host_ptr, size);
    };
    callbacks->mem_unimport = [](void* dev_ctx, uint64_t dev_addr,
                                 uint64_t size) -> int {
      if (nullptr == dev_ctx) {
        return -1;
      }
      return reinterpret_cast<D*>(dev_ctx)->mem_unimport(dev_addr, size);
    };
  } else {
    callbacks->mem_import   = nullptr;
    callbacks->mem_unimport = nullptr;
  }
}
// A backend whose device knows its clock defines clock_rate.
template <typename D, typename = void>
struct vx_has_clock_rate : std::false_type {};
template <typename D>
struct vx_has_clock_rate<D, std::void_t<decltype(std::declval<D&>().clock_rate((uint32_t*)nullptr))>>
    : std::true_type {};

template <typename D>
static void vx_dev_init_clock(callbacks_t* callbacks) {
  callbacks->clock_rate = nullptr;
  if constexpr (vx_has_clock_rate<D>::value) {
    callbacks->clock_rate = [](void* dev_ctx, uint32_t* out_mhz) -> int {
      if (nullptr == dev_ctx || nullptr == out_mhz)
        return -1;
      return reinterpret_cast<D*>(dev_ctx)->clock_rate(out_mhz);
    };
  }
}

extern "C" int vx_dev_init(callbacks_t* callbacks) {
  if (nullptr == callbacks)
    return -1;

  // ----- Device lifecycle -----
  callbacks->dev_open = [](void** out_dev_ctx) -> int {
    if (nullptr == out_dev_ctx)
      return -1;
    auto device = new vx_device();
    if (device == nullptr)
      return -1;
    CHECK_ERR(device->init(), {
      delete device;
      return err;
    });
    DBGPRINT("DEV_OPEN: ctx=%p\n", (void*)device);
    *out_dev_ctx = device;
    return 0;
  };

  callbacks->dev_close = [](void* dev_ctx) -> int {
    if (nullptr == dev_ctx)
      return -1;
    DBGPRINT("DEV_CLOSE: ctx=%p\n", dev_ctx);
    delete reinterpret_cast<vx_device*>(dev_ctx);
    return 0;
  };

  // ----- CP register channel -----
  callbacks->cp_reg_write = [](void* dev_ctx, uint32_t off,
                               uint32_t value) -> int {
    if (nullptr == dev_ctx)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)->cp_reg_write(off, value);
  };

  callbacks->cp_reg_read = [](void* dev_ctx, uint32_t off,
                              uint32_t* out_value) -> int {
    if (nullptr == dev_ctx || nullptr == out_value)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)->cp_reg_read(off, out_value);
  };

  // ----- CP-visible host memory -----
  callbacks->host_mem_alloc = [](void* dev_ctx, uint64_t size,
                                 void** out_host_ptr,
                                 uint64_t* out_cp_addr) -> int {
    if (nullptr == dev_ctx || nullptr == out_host_ptr ||
        nullptr == out_cp_addr || 0 == size)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)
              ->host_mem_alloc(size, out_host_ptr, out_cp_addr);
  };

  callbacks->host_mem_free = [](void* dev_ctx, uint64_t cp_addr) -> int {
    if (nullptr == dev_ctx)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)->host_mem_free(cp_addr);
  };

  callbacks->host_mem_pull = [](void* dev_ctx, uint64_t cp_addr) -> int {
    if (nullptr == dev_ctx)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)->host_mem_pull(cp_addr);
  };

  callbacks->host_mem_push = [](void* dev_ctx, uint64_t cp_addr) -> int {
    if (nullptr == dev_ctx)
      return -1;
    return reinterpret_cast<vx_device*>(dev_ctx)->host_mem_push(cp_addr);
  };

  vx_set_dev_mem_map<vx_device>(callbacks);
  vx_dev_init_import<vx_device>(callbacks);
  vx_dev_init_clock<vx_device>(callbacks);

  return 0;
}
