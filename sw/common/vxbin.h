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

#pragma once

// .vxbin device image, as sw/kernel/scripts/vxbin.py writes it:
//
//   ['VXBIN\0'][version : u16][min_vma : u64][max_vma : u64]
//   [bin : initialized bytes, loaded at min_vma; bss runs on to max_vma]
//   [VXLAYOUT trailer]                                         optional
//     [relocs : N x u32 image offset][init_off : u32, with flags bit 2]
//     [tdata_off : u32][tdata_size : u32, with a tls_size]
//     [N : u32][tls_size : u32][align : u32][flags : u32]['VXLAYOUT']
//     flags: bit 0 relocatable, bit 1 relocated words are 8 bytes, bit 2 the
//     module needs its init launch, bit 3 the loader fills the TLS blocks,
//     bits 4-5 the registers the FP code computes on (VxFpRegs, from the
//     ELF's Tag_RISCV_arch); 0 in an image written before the field.
//   [VXSYMTAB trailer]                                         optional
//     [names][N x {name_off : u32, name_len : u16, regs : u16, pc : u64}]
//     regs: the kernel's x registers per thread in units of 4 ({Rx:6},
//     so at most 252); 0 = every register. A value above 63 is invalid.
//     [N : u32]['VXSYMTAB']
//   [VXREGS trailer]                                           optional
//     [named : u32][built_for : u32][version : u32]['VXREGS\0\0']
//
// An image without a VXLAYOUT trailer, or whose flags do not mark it
// relocatable, runs only at min_vma. The VXREGS trailer, from the compiler's
// .note.vortex, gives the x registers per thread the code names and the count
// it was built for; an image without it names x0-x31 only. An image with it
// is version 3, which a loader that predates the trailer refuses (an image
// without it is version 2). An image without the magic carries the earlier
// 16-byte header, [min_vma][max_vma]; the magic reads as a min_vma above any
// max_vma there, so a loader of that format refuses this one.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace vortex {

// The registers an image's FP code computes on. Zfinx shares its encodings
// with F/D, so an image of one model on a device of the other decodes and
// computes wrong results; the loader refuses the pair.
enum class VxFpRegs : uint8_t {
  Unknown = 0, // an image written before the field
  None = 1,    // no FP extension: runs on any device
  F = 2,       // F/D/Q: the f registers
  X = 3,       // Zfinx/Zdinx: the x registers
};

inline const char *vx_fp_regs_name(VxFpRegs m) {
  switch (m) {
  case VxFpRegs::F:
    return "F/D (f registers)";
  case VxFpRegs::X:
    return "Zfinx (x registers)";
  case VxFpRegs::None:
    return "no FP";
  default:
    return "unknown";
  }
}

// Whether an image of FP model `image` runs on a device of model `device`
// (Zfinx, else misa F, else no FP). An image that records F/D or Zfinx runs
// only on a device of that model; one without FP code runs anywhere, as does
// one written before the record. Every loader applies this rule.
inline bool vx_fp_regs_compatible(VxFpRegs image, VxFpRegs device) {
  return (image != VxFpRegs::F && image != VxFpRegs::X) || image == device;
}

struct VxImage {
  struct Symbol {
    std::string name;
    uint64_t    pc;
    uint16_t regs;
  };

  uint64_t link_base = 0;
  uint64_t mem_size = 0;
  const uint8_t* bin = nullptr;
  uint64_t bin_size = 0;
  bool     relocatable = false;
  uint32_t align = 64;
  uint32_t reloc_word = 4;
  // Each hart's TLS block, placed after the image. A KMU image's blocks
  // (host_tls) take the stride VX_CSR_TLS_PTR reads, and the loader fills each
  // from the template, the image's initialized thread-locals at tdata_off,
  // then zeros; a legacy image's are contiguous and its startup fills them.
  uint32_t tls_block_size = 0;
  bool host_tls = false;
  uint32_t tdata_off = 0;
  uint32_t tdata_size = 0;
  // The module's constructors (__vx_module_init), which the loader launches
  // once.
  bool has_module_init = false;
  uint32_t module_init_off = 0;
  // Image offsets of the reloc_word-sized words that hold link-time addresses.
  std::vector<uint32_t> relocs;
  std::vector<Symbol> symbols;
  // x registers per thread the code names, and the count it was built for.
  uint32_t regs_named = 32;
  uint32_t regs_built_for = 32;
  VxFpRegs fp_regs = VxFpRegs::Unknown;
};

namespace vxbin_detail {
template <typename T>
inline T load(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}
} // namespace vxbin_detail

inline bool parse_vx_image(const uint8_t* bytes, size_t size, VxImage* img) {
  using vxbin_detail::load;
  static const char kImageMagic[6]  = {'V','X','B','I','N','\0'};
  static const char kSymtabMagic[8] = {'V','X','S','Y','M','T','A','B'};
  static const char kLayoutMagic[8] = {'V','X','L','A','Y','O','U','T'};
  static const char kRegsMagic[8] = {'V', 'X', 'R', 'E', 'G', 'S', '\0', '\0'};
  constexpr uint16_t kVersion = 2;
  constexpr uint16_t kVersionRegs = 3;
  constexpr uint32_t kRegsVersion = 1;
  constexpr uint32_t kFlagRelocatable = 1u << 0;
  constexpr uint32_t kFlagReloc64     = 1u << 1;
  constexpr uint32_t kFlagModuleInit = 1u << 2;
  constexpr uint32_t kFlagHostTls = 1u << 3;
  constexpr uint32_t kFpRegsShift = 4;

  size_t header_size = 16;
  uint16_t version = 0;
  if (size >= 8 && std::memcmp(bytes, kImageMagic, 6) == 0) {
    version = load<uint16_t>(bytes + 6);
    if (version != kVersion && version != kVersionRegs) {
      return false;
    }
    header_size = 24;
  }
  if (size < header_size) {
    return false;
  }
  *img = VxImage();
  const uint64_t min_vma = load<uint64_t>(bytes + header_size - 16);
  const uint64_t max_vma = load<uint64_t>(bytes + header_size - 8);
  if (max_vma <= min_vma) {
    return false;
  }
  img->link_base = min_vma;
  img->mem_size  = max_vma - min_vma;

  size_t end = size;

  if (version == kVersionRegs) {
    if (end < header_size + 20 || std::memcmp(bytes + end - 8, kRegsMagic, 8) != 0 || load<uint32_t>(bytes + end - 12) != kRegsVersion) {
      return false;
    }
    img->regs_named = load<uint32_t>(bytes + end - 20);
    img->regs_built_for = load<uint32_t>(bytes + end - 16);
    if (img->regs_named < 32 || img->regs_built_for < 32) {
      return false;
    }
    end -= 20;
  }

  if (end >= header_size + 12 && std::memcmp(bytes + end - 8, kSymtabMagic, 8) == 0) {
    const uint32_t n_syms = load<uint32_t>(bytes + end - 12);
    const size_t entries_sz = size_t(n_syms) * 16;
    if (end < header_size + 12 + entries_sz) {
      return false;
    }
    const uint8_t* entries = bytes + end - 12 - entries_sz;
    size_t names_sz = 0;
    for (uint32_t i = 0; i < n_syms; ++i) {
      const uint8_t* e = entries + size_t(i) * 16;
      const size_t name_end = size_t(load<uint32_t>(e + 0)) + load<uint16_t>(e + 4);
      if (name_end > names_sz) {
        names_sz = name_end;
      }
    }
    const size_t footer_sz = names_sz + entries_sz + 12;
    if (footer_sz > end - header_size) {
      return false;
    }
    end -= footer_sz;
    const uint8_t* names = bytes + end;
    for (uint32_t i = 0; i < n_syms; ++i) {
      const uint8_t* e = entries + size_t(i) * 16;
      // a register count the field cannot hold, never read as another
      if (load<uint16_t>(e + 6) > 63) {
        return false;
      }
      img->symbols.push_back({std::string(reinterpret_cast<const char *>(names + load<uint32_t>(e + 0)),
                                          load<uint16_t>(e + 4)),
                              load<uint64_t>(e + 8),
                              load<uint16_t>(e + 6)});
    }
  }

  if (end >= header_size + 24 && std::memcmp(bytes + end - 8, kLayoutMagic, 8) == 0) {
    const uint32_t flags    = load<uint32_t>(bytes + end - 12);
    const uint32_t align    = load<uint32_t>(bytes + end - 16);
    const uint32_t tls_size = load<uint32_t>(bytes + end - 20);
    const uint32_t n_relocs = load<uint32_t>(bytes + end - 24);
    const bool has_init = (flags & kFlagModuleInit) != 0;
    const size_t tls_sz = (tls_size != 0) ? 8 : 0;
    const size_t trailer_sz = 24 + tls_sz + (has_init ? 4 : 0) + size_t(n_relocs) * 4;
    if (trailer_sz > end - header_size || align == 0 || (align & (align - 1)) != 0) {
      return false;
    }
    if (tls_size != 0) {
      img->tdata_off = load<uint32_t>(bytes + end - 32);
      img->tdata_size = load<uint32_t>(bytes + end - 28);
    }
    if (has_init) {
      img->has_module_init = true;
      img->module_init_off = load<uint32_t>(bytes + end - 28 - tls_sz);
    }
    end -= trailer_sz;
    img->relocatable    = (flags & kFlagRelocatable) != 0;
    img->reloc_word     = (flags & kFlagReloc64) ? 8 : 4;
    img->align          = align;
    img->tls_block_size = tls_size;
    img->host_tls = (flags & kFlagHostTls) != 0;
    img->fp_regs = VxFpRegs((flags >> kFpRegsShift) & 3);
    img->relocs.resize(n_relocs);
    if (n_relocs != 0) {
      std::memcpy(img->relocs.data(), bytes + end, size_t(n_relocs) * 4);
    }
  }

  img->bin      = bytes + header_size;
  img->bin_size = end - header_size;
  if (img->bin_size > img->mem_size) {
    return false;
  }
  if (img->has_module_init && img->module_init_off >= img->bin_size) {
    return false;
  }
  if (img->tdata_size > img->tls_block_size || uint64_t(img->tdata_off) + img->tdata_size > img->bin_size) {
    return false;
  }
  for (auto off : img->relocs) {
    if (uint64_t(off) + img->reloc_word > img->bin_size) {
      return false;
    }
  }
  return true;
}

// The thread-local storage the loader gives an image whose blocks start at or
// after `start`: hart h's block is at base + (h << log2), its stride the block
// size rounded up to a power of two, and the base aligned to `num_threads`
// blocks so the CSR unit concatenates a lane's offset. The device reads it
// from VX_DCR_BASE_TLS_LO/HI, which hold {base, log2} (dcr_value).
struct VxTlsLayout {
  static constexpr uint32_t kMaxLog2 = 15; // the 4-bit log2 field of TLS_LO

  uint64_t base = 0;
  uint32_t log2 = 0;
  // the bytes from `start` to the last block's end
  uint64_t span = 0;

  uint64_t dcr_value() const { return base | log2; }
};

// False when the block is larger than the largest stride.
inline bool vx_tls_layout(uint32_t tls_block_size, uint64_t start, uint64_t num_harts,
                          uint32_t num_threads, VxTlsLayout *out) {
  *out = VxTlsLayout();
  if (tls_block_size == 0) {
    return true;
  }
  uint32_t log2 = 4; // the base's low 4 bits hold log2
  while ((uint64_t(1) << log2) < tls_block_size) {
    ++log2;
  }
  if (log2 > VxTlsLayout::kMaxLog2) {
    return false;
  }
  const uint64_t align = uint64_t(num_threads) << log2;
  out->log2 = log2;
  out->base = (start + align - 1) / align * align;
  out->span = (out->base - start) + (num_harts << log2);
  return true;
}

// Rebases a copy of img.bin for an image placed at `base`.
inline void relocate_vx_image(const VxImage& img, uint64_t base, uint8_t* bin) {
  const uint64_t delta = base - img.link_base;
  for (auto off : img.relocs) {
    if (img.reloc_word == 8) {
      const uint64_t v = vxbin_detail::load<uint64_t>(bin + off) + delta;
      std::memcpy(bin + off, &v, 8);
    } else {
      const uint32_t v = vxbin_detail::load<uint32_t>(bin + off) + uint32_t(delta);
      std::memcpy(bin + off, &v, 4);
    }
  }
}

} // namespace vortex
