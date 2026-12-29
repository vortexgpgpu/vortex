// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// ============================================================================
// module.cpp
//
// Module = a loaded .vxbin (device-side image + parsed symbol table).
// Kernel = a named entry point inside a module, with its PC cached.
//
// The .vxbin layout is described in sw/common/vxbin.h. A relocatable image
// goes to its link address when that range is free and anywhere else in
// device memory otherwise, with its address words rebased for where it
// landed; a fixed image loads only at its link address.
// ============================================================================

#include "common.h" // CACHE_BLOCK_SIZE
#include "occupancy.h"
#include "vortex2_internal.h"
#include <lmem_slot.h> // vortex::lmem_slot_pitch

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace vx {

namespace {
// VORTEX_MODULE_FORCE_RELOC=1 places every relocatable image away from its
// link address, so a run exercises the rebased path that otherwise only a
// conflict reaches.
bool force_relocation() {
    static const bool force = [] {
        const char* s = std::getenv("VORTEX_MODULE_FORCE_RELOC");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return force;
}

// An image that names more x registers per thread than the device has would
// reach registers the device does not decode. One built for more than the
// device has but naming no more loads: its code fits, though its build flags
// do not match the device. A kernel whose symbol-table register count exceeds
// the device's is refused the same way: the launch would hand the dispatcher
// a count it has no rows for.
vx_result_t check_kernel_regs(Device *dev, const vortex::VxImage &img) {
  uint32_t sym_regs = 0;
  for (const auto &s : img.symbols) {
    sym_regs = std::max<uint32_t>(sym_regs, uint32_t(s.regs) * 4);
  }
  if (img.regs_named <= 32 && img.regs_built_for <= 32 && sym_regs <= 32) {
    return VX_SUCCESS;
  }
  uint64_t dev_regs = 0;
  auto r = dev->query_caps(VX_CAPS_NUM_RV_REGS, &dev_regs);
  if (r != VX_SUCCESS) {
    return r;
  }
  if (img.regs_named > dev_regs || sym_regs > dev_regs) {
    fprintf(stderr, "vortex: kernel needs %u registers per thread, device has %llu\n",
            std::max(img.regs_named, sym_regs), (unsigned long long)dev_regs);
    return VX_ERR_KERNEL_REGS;
  }
  if (img.regs_built_for > dev_regs) {
    fprintf(stderr, "vortex: warning: kernel built for %u registers per thread, device has %llu"
                    " (it names %u, so it runs)\n",
            img.regs_built_for, (unsigned long long)dev_regs, img.regs_named);
  }
  return VX_SUCCESS;
}

const char *fp_regs_name(vortex::VxFpRegs m) {
  switch (m) {
  case vortex::VxFpRegs::F:
    return "F/D (f registers)";
  case vortex::VxFpRegs::X:
    return "Zfinx (x registers)";
  case vortex::VxFpRegs::None:
    return "no FP";
  default:
    return "unknown";
  }
}

// Zfinx shares its encodings with F/D: an image of one model on a device of
// the other decodes its FP instructions against the wrong registers and
// computes wrong results, or traps on an f-register load. An image that
// records its model (vxbin.py, from the ELF's Tag_RISCV_arch) loads only on a
// device of that model (VX_ISA_EXT_ZFINX, else misa F); one without FP code
// loads anywhere, as does one written before the record.
vx_result_t check_kernel_fp_regs(Device *dev, const vortex::VxImage &img) {
  if (img.fp_regs != vortex::VxFpRegs::F && img.fp_regs != vortex::VxFpRegs::X) {
    return VX_SUCCESS;
  }
  uint64_t isa = 0;
  auto r = dev->query_caps(VX_CAPS_ISA_FLAGS, &isa);
  if (r != VX_SUCCESS) {
    return r;
  }
  const auto dev_fp = (isa & VX_ISA_EXT_ZFINX) ? vortex::VxFpRegs::X
                      : (isa & VX_ISA_STD_F)   ? vortex::VxFpRegs::F
                                               : vortex::VxFpRegs::None;
  if (img.fp_regs != dev_fp) {
    fprintf(stderr, "vortex: kernel was built for %s floating point, device has %s\n",
            fp_regs_name(img.fp_regs), fp_regs_name(dev_fp));
    return VX_ERR_KERNEL_ISA;
  }
  return VX_SUCCESS;
}
} // namespace

// ----------------------------------------------------------------------------
// Module
// ----------------------------------------------------------------------------

Module::Module(Device* dev, Buffer* image, uint64_t base_addr)
    : device_(dev), image_(image), base_addr_(base_addr) {
    device_->retain();
    // image_ ref was already created by Buffer::reserve.
}

Module::~Module() {
    // Cached kernels hold a ref on this module; once we're being deleted,
    // they're already gone (release order ensures kernels drop us first).
    if (image_) image_->release();
    if (device_) device_->release();
}

vx_result_t Module::load_file(Device* dev, const char* path, Module** out) {
    if (!dev || !path || !out) return VX_ERR_INVALID_VALUE;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return VX_ERR_INVALID_VALUE;
    ifs.seekg(0, ifs.end);
    auto file_sz = (size_t)ifs.tellg();
    ifs.seekg(0, ifs.beg);
    if (file_sz < 16) return VX_ERR_INVALID_VALUE;

    std::vector<uint8_t> all(file_sz);
    ifs.read(reinterpret_cast<char*>(all.data()), file_sz);
    if (!ifs) return VX_ERR_INVALID_VALUE;
    return load_bytes(dev, all.data(), all.size(), out);
}

vx_result_t Module::place_image(Device *dev, const vortex::VxImage &img,
                                Buffer **out_image, uint64_t *out_base,
                                vortex::VxTlsLayout *out_tls) {
  auto rc = check_kernel_regs(dev, img);
  if (rc == VX_SUCCESS) {
    rc = check_kernel_fp_regs(dev, img);
  }
  if (rc != VX_SUCCESS) {
    return rc;
  }
  // Each hart's TLS block follows the image's end, so the image owns them.
  uint64_t harts = 0, threads = 0;
  vortex::VxTlsLayout tls;
  uint64_t tls_bytes = 0;
  if (img.tls_block_size != 0) {
    uint64_t cores = 0, warps = 0;
    auto r = dev->query_caps(VX_CAPS_NUM_CORES, &cores);
    if (r == VX_SUCCESS) {
      r = dev->query_caps(VX_CAPS_NUM_WARPS, &warps);
    }
    if (r == VX_SUCCESS) {
      r = dev->query_caps(VX_CAPS_NUM_THREADS, &threads);
    }
    if (r != VX_SUCCESS) {
      return r;
    }
    harts = cores * warps * threads;
    if (img.host_tls) {
      // the blocks and the most their alignment can skip
      if (!vortex::vx_tls_layout(img.tls_block_size, 0, harts, uint32_t(threads), &tls)) {
        return VX_ERR_INVALID_VALUE;
      }
      tls_bytes = tls.span + (threads << tls.log2);
    } else {
      // a legacy image's startup sets tp = _end + mhartid * __tls_block_size
      tls_bytes = harts * img.tls_block_size;
    }
  }
  const uint64_t footprint = img.mem_size + tls_bytes;

  Buffer *image = nullptr;
  uint64_t base = img.link_base;
  vx_result_t r;
  if (img.relocatable) {
    // Room for an align-aligned base wherever the allocation lands.
    const uint64_t pad = (img.align > CACHE_BLOCK_SIZE) ? img.align - CACHE_BLOCK_SIZE : 0;
    // Writable: the image's data, bss and TLS blocks share the allocation.
    r = force_relocation()
            ? Buffer::create(dev, footprint + pad, VX_MEM_READ_WRITE, &image)
            : Buffer::place(dev, img.link_base, footprint + pad, VX_MEM_READ_WRITE, &image);
    if (r == VX_SUCCESS) {
      base = (image->dev_address() + img.align - 1) & ~uint64_t(img.align - 1);
    }
  } else {
    r = Buffer::reserve(dev, img.link_base, footprint, 0, &image);
  }
  if (r != VX_SUCCESS) {
    return r;
  }

  const uint64_t off = base - image->dev_address();
  r = image->access(off, img.bin_size, VX_MEM_READ);
  if (r == VX_SUCCESS && footprint > img.bin_size) {
    r = image->access(off + img.bin_size, footprint - img.bin_size, VX_MEM_READ_WRITE);
  }

  // Synchronously upload the rebased payload + zero the BSS region.
  // Routed via dev_write (the CP's DMA on a CP-only-DMA backend); still
  // synchronous, so Module stays a pure synchronous primitive — the
  // caller doesn't need a queue handy to load a module.
  std::vector<uint8_t> bin(img.bin, img.bin + img.bin_size);
  if (r == VX_SUCCESS) {
    vortex::relocate_vx_image(img, base, bin.data());
    r = dev->dev_write(base, bin.data(), bin.size());
  }
  if (r == VX_SUCCESS && img.mem_size > img.bin_size) {
    std::vector<uint8_t> zeros(img.mem_size - img.bin_size, 0);
    r = dev->dev_write(base + img.bin_size, zeros.data(), zeros.size());
  }
  if (r == VX_SUCCESS && img.host_tls) {
    // Every hart's block starts as the template: the initialized thread-locals
    // (.tdata, rebased with the image), then zeros (.tbss).
    vortex::vx_tls_layout(img.tls_block_size, base + img.mem_size, harts, uint32_t(threads), &tls);
    const uint64_t stride = uint64_t(1) << tls.log2;
    std::vector<uint8_t> blocks(harts * stride, 0);
    for (uint64_t h = 0; h < harts; ++h) {
      std::memcpy(blocks.data() + h * stride, bin.data() + img.tdata_off, img.tdata_size);
    }
    r = dev->dev_write(tls.base, blocks.data(), blocks.size());
  }
  if (r != VX_SUCCESS) {
    image->release();
    return r;
  }
  *out_image = image;
  *out_base = base;
  if (out_tls) {
    *out_tls = tls;
  }
  return VX_SUCCESS;
}

vx_result_t Module::load_bytes(Device* dev, const void* bytes, size_t size,
                               Module** out) {
    if (!dev || !bytes || !out) {
        return VX_ERR_INVALID_VALUE;
    }
    vortex::VxImage img;
    if (!vortex::parse_vx_image(static_cast<const uint8_t*>(bytes), size, &img)) {
        return VX_ERR_INVALID_VALUE;
    }

    Buffer* image = nullptr;
    uint64_t base = 0;
    vortex::VxTlsLayout tls;
    auto r = place_image(dev, img, &image, &base, &tls);
    if (r != VX_SUCCESS) {
        return r;
    }

    // Symbol table from the footer when present; otherwise a single "main"
    // entry at the image base, which runs with the registers the image names.
    const uint64_t delta = base - img.link_base;
    Module* m = new Module(dev, image, base);
    m->tls_ = tls;
    for (const auto& s : img.symbols) {
      // Rx in units of 4 registers (the parser refuses a field above 63),
      // to VX_DCR_KMU_NUM_REGS; 0 runs with every register
      const uint32_t num_regs = uint32_t(s.regs) * 4;
      m->symbols_.push_back({s.name, s.pc + delta, num_regs});
    }
    // A single-kernel vxbin (the regression tests) carries exactly one
    // entry stub. Expose "main" @ base too — the same launch entry used for
    // stub-less single-entry images — so callers using the conventional
    // entry name resolve it whether or not the compiler emitted a per-kernel
    // entry stub. Multi-kernel images keep their explicit names.
    if (m->symbols_.empty()) {
      m->symbols_.push_back({"main", base, img.regs_named});
    } else if (m->symbols_.size() == 1 && m->symbols_[0].name != "main") {
      m->symbols_.push_back({"main", base, m->symbols_[0].num_regs});
    }

    if (img.has_module_init) {
      // the constructors are the image's code: they run with the registers
      // the image names, as its kernels do
      r = m->run_init(base + img.module_init_off, img.regs_named);
      if (r != VX_SUCCESS) {
        m->release();
        return r;
      }
    }

    *out = m;
    return VX_SUCCESS;
}

vx_result_t Module::run_init(uint64_t init_pc, uint32_t num_regs) {
  Queue *q = device_->legacy_default_queue();
  if (!q) {
    return VX_ERR_OUT_OF_HOST_MEMORY;
  }
  Kernel *k = nullptr;
  auto r = Kernel::create(this, init_pc, num_regs, &k);
  if (r != VX_SUCCESS) {
    return r;
  }
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = to_handle(k);
  li.ndim = 1;
  li.grid_dim[0] = 1;
  li.block_dim[0] = 1;
  vx_event_h ev = nullptr;
  r = q->enqueue_launch(&li, 0, nullptr, &ev);
  k->release();
  if (r != VX_SUCCESS) {
    return r;
  }
  r = to_event(ev)->wait(VX_TIMEOUT_INFINITE);
  to_event(ev)->release();
  return r;
}

vx_result_t Module::get_kernel(const char* name, Kernel** out) {
    if (!name || !out) return VX_ERR_INVALID_VALUE;
    std::lock_guard<std::mutex> g(kcache_mu_);
    auto it = kernel_cache_.find(name);
    if (it != kernel_cache_.end()) {
        it->second->retain();
        *out = it->second;
        return VX_SUCCESS;
    }
    for (const auto& s : symbols_) {
        if (s.name == name) {
            Kernel* k = nullptr;
            auto r = Kernel::create(this, s.pc, s.num_regs, &k);
            if (r != VX_SUCCESS) return r;
            // Cache holds a non-owning reference — Kernel's destructor
            // removes itself from the cache.
            kernel_cache_[name] = k;
            // The kernel was created with refcount=1; return that ref to
            // the caller. The cache's "reference" is a raw pointer only.
            *out = k;
            return VX_SUCCESS;
        }
    }
    return VX_ERR_INVALID_VALUE;
}

// ----------------------------------------------------------------------------
// Kernel
// ----------------------------------------------------------------------------

Kernel::Kernel(Module *mod, uint64_t pc, uint32_t num_regs)
    : module_(mod)
    , pc_(pc)
    , num_regs_(num_regs) {
  module_->retain();
}

Kernel::~Kernel() {
    // Best-effort removal from the module's cache (in case some lookup
    // raced; the cache holds a weak ref so it's safe to leave a dangling
    // entry briefly, but cleaning up keeps the map size bounded over
    // many create/release cycles of the same kernel name).
    if (module_) {
        std::lock_guard<std::mutex> g(module_->kcache_mu_);
        for (auto it = module_->kernel_cache_.begin();
             it != module_->kernel_cache_.end(); ++it) {
            if (it->second == this) {
                module_->kernel_cache_.erase(it);
                break;
            }
        }
        module_->release();
    }
}

vx_result_t Kernel::create(Module *mod, uint64_t pc, uint32_t num_regs, Kernel **out) {
  if (!mod || !out)
    return VX_ERR_INVALID_VALUE;
  *out = new Kernel(mod, pc, num_regs);
  return VX_SUCCESS;
}

// The warps of this kernel whose registers the register file holds: the CTA
// dispatcher's rule (vx::gpr_fit_warps) at the kernel's register count, where
// 0 is every register the device has (VX_CAPS_NUM_RV_REGS).
vx_result_t Kernel::max_resident_warps(uint32_t *out) {
  if (!out)
    return VX_ERR_INVALID_VALUE;
  auto *dev = module_->device();
  uint64_t nw = 0, rows = 0, parts = 0, align = 0, set_regs = 0;
  vx_result_t r;
  if ((r = dev->query_caps(VX_CAPS_NUM_WARPS, &nw)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_REG_FILE_ROWS, &rows)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_REG_FILE_PARTS, &parts)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_REG_FILE_ALIGN, &align)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_NUM_RV_REGS, &set_regs)) != VX_SUCCESS)
    return r;
  *out = (uint32_t)gpr_fit_warps(nw, rows, parts, set_regs, align, num_regs_);
  return VX_SUCCESS;
}

vx_result_t Kernel::max_active_ctas(uint32_t block_size, uint32_t lmem_size, uint32_t *out) {
  if (!out || block_size == 0)
    return VX_ERR_INVALID_VALUE;
  auto *dev = module_->device();
  uint64_t nt = 0, nw = 0, lmem_cap = 0;
  vx_result_t r;
  if ((r = dev->query_caps(VX_CAPS_NUM_THREADS, &nt)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_NUM_WARPS, &nw)) != VX_SUCCESS)
    return r;
  if ((r = dev->query_caps(VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap)) != VX_SUCCESS)
    return r;
  uint32_t fit = 0;
  if ((r = this->max_resident_warps(&fit)) != VX_SUCCESS)
    return r;
  const uint64_t cta_warps = (block_size + nt - 1) / nt;
  uint64_t ctas = (cta_warps <= fit) ? fit / cta_warps : 0;
  // The dispatcher gives each CTA a fixed local-memory slot of this pitch
  // (the KMU's aligned footprint, SimX's CtaDispatcher).
  const uint64_t stride = vortex::lmem_slot_pitch(lmem_size);
  const uint64_t slots = (stride != 0) ? std::min<uint64_t>(nw, lmem_cap / stride) : nw;
  *out = (uint32_t)std::min(ctas, slots);
  return VX_SUCCESS;
}

// Like cudaOccupancyMaxPotentialBlockSize: the largest power-of-two block that
// keeps the most warps resident.
vx_result_t Kernel::max_occupancy_grid(uint32_t ndim, const uint32_t *global_dim,
                                       uint32_t lmem_size, uint32_t *grid_out,
                                       uint32_t *block_out) {
  if (ndim == 0 || ndim > 3 || !global_dim || !grid_out || !block_out)
    return VX_ERR_INVALID_VALUE;
  uint64_t nt = 0;
  vx_result_t r;
  if ((r = module_->device()->query_caps(VX_CAPS_NUM_THREADS, &nt)) != VX_SUCCESS)
    return r;
  uint32_t fit = 0;
  if ((r = this->max_resident_warps(&fit)) != VX_SUCCESS)
    return r;
  uint32_t best_occ = 0, warps = 0;
  for (uint32_t w = 1; w <= fit; w *= 2) {
    uint32_t ctas = 0;
    if ((r = this->max_active_ctas(w * (uint32_t)nt, lmem_size, &ctas)) != VX_SUCCESS)
      return r;
    if (ctas * w >= best_occ && ctas != 0) {
      best_occ = ctas * w;
      warps = w;
    }
  }
  if (warps == 0)
    return VX_ERR_INVALID_VALUE;
  uint32_t block[3];
  if (ndim == 1) {
    block[0] = warps * (uint32_t)nt;
    block[1] = 1;
    block[2] = 1;
  } else {
    block[0] = (uint32_t)nt;
    block[1] = warps;
    block[2] = 1;
  }
  for (uint32_t i = 0; i < ndim; ++i) {
    block_out[i] = block[i];
    grid_out[i] = (global_dim[i] + block[i] - 1) / block[i];
  }
  return VX_SUCCESS;
}

vx_result_t Kernel::get_max_block_size(uint32_t* x, uint32_t* y, uint32_t* z) {
    if (!x || !y || !z) return VX_ERR_INVALID_VALUE;
    uint64_t nt = 0;
    auto r = module_->device()->query_caps(VX_CAPS_NUM_THREADS, &nt);
    if (r != VX_SUCCESS) return r;
    uint32_t fit = 0;
    if ((r = this->max_resident_warps(&fit)) != VX_SUCCESS)
      return r;
    *x = (uint32_t)nt;
    *y = fit;
    *z = 1;
    return VX_SUCCESS;
}

} // namespace vx

// ============================================================================
// C entry points
// ============================================================================

using namespace vx;

extern "C" vx_result_t vx_module_load_file(vx_device_h dev, const char* path,
                                           vx_module_h* out) {
    VX_C_ENTRY_TRY
    if (!dev || !path || !out) return VX_ERR_INVALID_VALUE;
    Module* m = nullptr;
    auto r = Module::load_file(to_device(dev), path, &m);
    if (r != VX_SUCCESS) return r;
    *out = to_handle(m);
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_module_load_bytes(vx_device_h dev, const void* bytes,
                                            size_t size, vx_module_h* out) {
    VX_C_ENTRY_TRY
    if (!dev || !bytes || !out) return VX_ERR_INVALID_VALUE;
    Module* m = nullptr;
    auto r = Module::load_bytes(to_device(dev), bytes, size, &m);
    if (r != VX_SUCCESS) return r;
    *out = to_handle(m);
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_module_retain(vx_module_h mod) {
    if (!mod) return VX_ERR_INVALID_HANDLE;
    to_module(mod)->retain();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_module_release(vx_module_h mod) {
    if (!mod) return VX_ERR_INVALID_HANDLE;
    to_module(mod)->release();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_module_get_kernel(vx_module_h mod, const char* name,
                                            vx_kernel_h* out) {
    VX_C_ENTRY_TRY
    if (!mod || !name || !out) return VX_ERR_INVALID_VALUE;
    Kernel* k = nullptr;
    auto r = to_module(mod)->get_kernel(name, &k);
    if (r != VX_SUCCESS) return r;
    *out = to_handle(k);
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_kernel_address(vx_kernel_h k, uint64_t* out_addr) {
    if (!k || !out_addr) return VX_ERR_INVALID_VALUE;
    // The kernel's device function-entry PC (== VX_CSR_CTA_ENTRY at launch).
    // Used by the graphics RASTER fragment-dispatch descriptor (frag_entry).
    *out_addr = to_kernel(k)->pc();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_kernel_retain(vx_kernel_h k) {
    if (!k) return VX_ERR_INVALID_HANDLE;
    to_kernel(k)->retain();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_kernel_release(vx_kernel_h k) {
    if (!k) return VX_ERR_INVALID_HANDLE;
    to_kernel(k)->release();
    return VX_SUCCESS;
}

extern "C" vx_result_t vx_kernel_get_max_block_size(vx_kernel_h k,
                                                    uint32_t* x, uint32_t* y,
                                                    uint32_t* z) {
    if (!k) return VX_ERR_INVALID_HANDLE;
    return to_kernel(k)->get_max_block_size(x, y, z);
}

extern "C" vx_result_t vx_kernel_max_active_ctas(vx_kernel_h k, uint32_t block_size,
                                                 uint32_t lmem_size, uint32_t *out) {
  if (!k)
    return VX_ERR_INVALID_HANDLE;
  return to_kernel(k)->max_active_ctas(block_size, lmem_size, out);
}

extern "C" vx_result_t vx_kernel_max_occupancy_grid(vx_kernel_h k, uint32_t ndim,
                                                    const uint32_t *global_dim,
                                                    uint32_t lmem_size,
                                                    uint32_t *grid_out,
                                                    uint32_t *block_out) {
  if (!k)
    return VX_ERR_INVALID_HANDLE;
  return to_kernel(k)->max_occupancy_grid(ndim, global_dim, lmem_size, grid_out, block_out);
}
