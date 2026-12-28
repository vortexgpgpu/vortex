// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

// ============================================================================
// test_module_kernel.cpp
//
// Exercises the vx_module_h / vx_kernel_h API:
//   - vx_module_load_file / load_bytes (loads a .vxbin into the device)
//   - vx_module_get_kernel by name (single-`main` fallback for existing .vxbins)
//   - vx_kernel_get_max_block_size (device-default hint)
//   - Refcount semantics: kernel keeps its module alive
//   - Error path: vx_module_get_kernel("nonexistent")
//   - Multi-symbol via in-memory .vxbin with synthetic VXSYMTAB footer
//   - Register counts out of range in that footer are refused
//   - The VXREGS trailer of a version-2 image (vxbin.py, from the linker's
//     register note): the image's own count loads, a count above the
//     device's is refused, one built for more but naming no more loads, and
//     a truncated or malformed trailer is invalid
//   - The FP register model in the VXLAYOUT flags (Zfinx or F/D): an image
//     of the device's model, of no FP or of no record loads; one of the
//     other model is refused with VX_ERR_KERNEL_ISA
//   - End-to-end launch via vx_enqueue_launch with launch_info.kernel
//     pointing at a vx_kernel_h
//
// Kernel path: defaults to $VORTEX_HOME/build/tests/regression/basic/kernel.vxbin
// (built in the standard regression run), overridable via -k <path> or env
// VX_TEST_VXBIN. The launch section is skipped with a warning if no .vxbin
// is found, so the API smoke tests still pass on a clean tree.
//
// PASS: all sections print [ OK ], exit code 0.
// ============================================================================

#include <vortex2.h>
#include <vxbin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define CHECK_VX(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        fprintf(stderr, "FAILED at %s:%d: '%s' returned %s\n", \
                __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        return 1; \
    } \
} while (0)

#define EXPECT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED at %s:%d: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

namespace {

std::string find_test_vxbin(const char* override_path) {
    if (override_path && *override_path) return override_path;
    if (const char* env = std::getenv("VX_TEST_VXBIN")) return env;
    const char* home = std::getenv("VORTEX_HOME");
    if (home) {
        std::string p = std::string(home) +
                        "/build/tests/regression/basic/kernel.vxbin";
        std::ifstream ifs(p);
        if (ifs.good()) return p;
    }
    return "";
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

// A version-2 image ends in its VXREGS trailer (20 bytes, after any symbol
// table). Returns the trailer and leaves the image without it in `body`, so
// a test can append a symbol table and then the trailer again; an image of
// another version has no trailer.
std::vector<uint8_t> take_regs_trailer(std::vector<uint8_t>* body) {
    static const char kImageMagic[6] = {'V','X','B','I','N','\0'};
    constexpr size_t kTrailer = 20;
    uint16_t version = 0;
    if (body->size() >= 8 && std::memcmp(body->data(), kImageMagic, 6) == 0) {
        std::memcpy(&version, body->data() + 6, 2);
    }
    if (version != 2 || body->size() < 24 + kTrailer) {
        return {};
    }
    std::vector<uint8_t> trailer(body->end() - kTrailer, body->end());
    body->resize(body->size() - kTrailer);
    return trailer;
}

// vx_module_load_file with single-`main` fallback.
// Loads a .vxbin (no symbol footer → fallback path), resolves "main",
// and verifies that a bogus name returns an error.
int test_module_load_file(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available; set VX_TEST_VXBIN)\n");
        return 0;
    }
    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_file(dev, vxbin.c_str(), &mod));
    EXPECT(mod != nullptr, "vx_module_load_file must populate the out handle");

    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "main", &k));
    EXPECT(k != nullptr, "default 'main' kernel must resolve in fallback mode");

    vx_kernel_h dummy = nullptr;
    auto r = vx_module_get_kernel(mod, "no_such_kernel", &dummy);
    EXPECT(r != VX_SUCCESS, "lookup of missing symbol must fail");

    CHECK_VX(vx_kernel_release(k));
    CHECK_VX(vx_module_release(mod));
    return 0;
}

// vx_module_load_bytes — load from an in-memory buffer (no file I/O).
int test_module_load_bytes(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    std::ifstream ifs(vxbin, std::ios::binary);
    ifs.seekg(0, ifs.end);
    auto sz = (size_t)ifs.tellg();
    ifs.seekg(0, ifs.beg);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);

    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_bytes(dev, buf.data(), buf.size(), &mod));
    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "main", &k));
    CHECK_VX(vx_kernel_release(k));
    CHECK_VX(vx_module_release(mod));
    return 0;
}

// Kernel refcount keeps module alive.
// Release the module while the kernel is still held; the module's underlying
// image must remain valid until the kernel is also released.
int test_refcount(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_file(dev, vxbin.c_str(), &mod));
    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "main", &k));

    // Caller drops the module ref. Kernel still holds an internal ref on
    // the module, so the module survives.
    CHECK_VX(vx_module_release(mod));

    // Use the kernel after releasing the module ref — should still work
    // because the kernel keeps the module alive.
    uint32_t bx = 0, by = 0, bz = 0;
    CHECK_VX(vx_kernel_get_max_block_size(k, &bx, &by, &bz));
    EXPECT(bx > 0 && by > 0 && bz > 0, "block-size hint must be positive");

    // Final release tears the kernel down → module → image → device.
    CHECK_VX(vx_kernel_release(k));
    return 0;
}

// Drops the VXSYMTAB footer an image ends with (one vxbin.py wrote from the
// kernel's entry symbols), so a test can append its own:
// [strings][N x 16-byte entries][N : u32]['VXSYMTAB'].
void drop_symtab(std::vector<uint8_t> *body) {
  static const char kSymtabMagic[8] = {'V', 'X', 'S', 'Y', 'M', 'T', 'A', 'B'};
  if (body->size() < 12 || std::memcmp(body->data() + body->size() - 8, kSymtabMagic, 8) != 0) {
    return;
  }
  uint32_t n = 0;
  std::memcpy(&n, body->data() + body->size() - 12, 4);
  const size_t entries = size_t(n) * 16;
  if (body->size() < 12 + entries) {
    return;
  }
  const uint8_t *e = body->data() + body->size() - 12 - entries;
  size_t strings = 0;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t off = 0;
    uint16_t len = 0;
    std::memcpy(&off, e + i * 16, 4);
    std::memcpy(&len, e + i * 16 + 4, 2);
    strings = std::max(strings, size_t(off) + len);
  }
  body->resize(body->size() - 12 - entries - strings);
}

// Synthetic multi-symbol footer.
// Appends a VXSYMTAB footer to an existing .vxbin, pointing at two named
// symbols. Verifies both resolve. Launching is not exercised here — only
// the loader's footer parser.
int test_multi_symbol_footer(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    std::ifstream ifs(vxbin, std::ios::binary);
    ifs.seekg(0, ifs.end);
    auto sz = (size_t)ifs.tellg();
    ifs.seekg(0, ifs.beg);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);

    vortex::VxImage img;
    EXPECT(vortex::parse_vx_image(buf.data(), buf.size(), &img), "basic .vxbin parses");
    const uint64_t min_vma = img.link_base;
    const std::vector<uint8_t> regs_trailer = take_regs_trailer(&buf);
    drop_symtab(&buf);

    // Append a synthetic VXSYMTAB footer with two entries:
    //   "alpha" -> min_vma     (same PC as default main, will produce same launch)
    //   "beta"  -> min_vma     (also same PC)
    //
    // The parser (sw/common/vxbin.h) computes the strings-blob length
    // as max(name_off + name_len) across all entries — names need NOT be
    // NUL-terminated since each entry carries an explicit length. Use
    // "alphabeta" (9 bytes) with name_off=0/len=5 for alpha and
    // name_off=5/len=4 for beta.
    //
    // Layout, in order:
    //   [strings : "alphabeta"            = 9 bytes]
    //   [entry alpha: name_off=0,  len=5,  pad=0, pc=min_vma  = 16 bytes]
    //   [entry beta:  name_off=5,  len=4,  pad=0, pc=min_vma  = 16 bytes]
    //   [n_symbols : 4 bytes = 2]
    //   [magic     : 8 bytes  'VXSYMTAB']
    const char strings[] = "alphabeta";
    const size_t strings_sz = sizeof(strings) - 1;  // exclude C string NUL
    buf.insert(buf.end(), strings, strings + strings_sz);

    auto pack_entry = [&](uint32_t name_off, uint16_t name_len, uint64_t pc) {
        uint8_t e[16] = {};
        std::memcpy(e + 0,  &name_off, 4);
        std::memcpy(e + 4,  &name_len, 2);
        // pad bytes 6..7 stay zero
        std::memcpy(e + 8,  &pc,       8);
        buf.insert(buf.end(), e, e + 16);
    };
    pack_entry(0, 5, min_vma);   // "alpha"
    pack_entry(5, 4, min_vma);   // "beta"

    const uint32_t n_syms = 2;
    const uint8_t* n_bytes = reinterpret_cast<const uint8_t*>(&n_syms);
    buf.insert(buf.end(), n_bytes, n_bytes + 4);

    const char magic[8] = {'V','X','S','Y','M','T','A','B'};
    buf.insert(buf.end(), magic, magic + 8);
    buf.insert(buf.end(), regs_trailer.begin(), regs_trailer.end());

    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_bytes(dev, buf.data(), buf.size(), &mod));

    vx_kernel_h k_alpha = nullptr, k_beta = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "alpha", &k_alpha));
    CHECK_VX(vx_module_get_kernel(mod, "beta",  &k_beta));

    // The fallback "main" entry should NOT exist when a footer is present.
    vx_kernel_h k_main = nullptr;
    auto r = vx_module_get_kernel(mod, "main", &k_main);
    EXPECT(r != VX_SUCCESS, "footer should override the single-`main` fallback");

    CHECK_VX(vx_kernel_release(k_alpha));
    CHECK_VX(vx_kernel_release(k_beta));
    CHECK_VX(vx_module_release(mod));
    return 0;
}

// Register counts out of range. A VXSYMTAB entry's regs field is the
// kernel's x registers per thread in units of 4 ({Rx:6}; 0 = every register).
// A field the encoding cannot hold (above 63) makes the image invalid, and a
// count above the device's registers (VX_CAPS_NUM_RV_REGS) is refused with
// VX_ERR_KERNEL_REGS: neither may load as some other count (a field of 64
// read modulo 64 would be 0, every register; a count past the dispatcher's
// width would wrap to 0 rows). The device's own count loads.
int test_footer_regs_range(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    std::vector<uint8_t> base = read_file(vxbin);
    vortex::VxImage img;
    EXPECT(vortex::parse_vx_image(base.data(), base.size(), &img), "basic .vxbin parses");
    uint64_t dev_regs = 0;
    CHECK_VX(vx_device_query(dev, VX_CAPS_NUM_RV_REGS, &dev_regs));
    const std::vector<uint8_t> regs_trailer = take_regs_trailer(&base);
    drop_symtab(&base);

    // the image with a one-entry footer, "k" at the image base
    auto with_regs = [&](uint16_t regs) {
        std::vector<uint8_t> buf = base;
        buf.push_back('k');
        uint8_t e[16] = {};
        const uint32_t name_off = 0;
        const uint16_t name_len = 1;
        std::memcpy(e + 0, &name_off, 4);
        std::memcpy(e + 4, &name_len, 2);
        std::memcpy(e + 6, &regs, 2);
        std::memcpy(e + 8, &img.link_base, 8);
        buf.insert(buf.end(), e, e + 16);
        const uint32_t n_syms = 1;
        const uint8_t* n_bytes = reinterpret_cast<const uint8_t*>(&n_syms);
        buf.insert(buf.end(), n_bytes, n_bytes + 4);
        const char magic[8] = {'V','X','S','Y','M','T','A','B'};
        buf.insert(buf.end(), magic, magic + 8);
        buf.insert(buf.end(), regs_trailer.begin(), regs_trailer.end());
        return buf;
    };
    auto load = [&](uint16_t regs, vx_module_h* mod) {
        auto buf = with_regs(regs);
        return vx_module_load_bytes(dev, buf.data(), buf.size(), mod);
    };

    vx_module_h mod = nullptr;
    auto r = load(64, &mod);
    printf("       regs field 64: %s\n", vx_result_string(r));
    EXPECT(r != VX_SUCCESS && mod == nullptr, "a regs field above 63 must not load");

    if (dev_regs < 252) {
        const uint16_t field = (uint16_t)(dev_regs / 4 + 1);
        mod = nullptr;
        r = load(field, &mod);
        printf("       %u registers on a %llu-register device: %s\n", field * 4,
               (unsigned long long)dev_regs, vx_result_string(r));
        EXPECT(r == VX_ERR_KERNEL_REGS && mod == nullptr,
               "a count above the device's registers must be refused");
    }

    // the device's own count, or the largest the field holds, loads
    const uint16_t ok_field = (uint16_t)((dev_regs < 252) ? dev_regs / 4 : 63);
    mod = nullptr;
    CHECK_VX(load(ok_field, &mod));
    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "k", &k));
    uint32_t bx = 0, by = 0, bz = 0;
    CHECK_VX(vx_kernel_get_max_block_size(k, &bx, &by, &bz));
    EXPECT(by >= 1, "a kernel within the device's registers fits a warp");
    CHECK_VX(vx_kernel_release(k));
    CHECK_VX(vx_module_release(mod));
    return 0;
}

// The VXREGS trailer of a version-2 image: [named : u32][built_for : u32]
// [version : u32]['VXREGS\0\0']. The image as vxbin.py wrote it loads, with
// the count it names; a named count above the device's registers is refused
// with VX_ERR_KERNEL_REGS, while one built for more but naming no more loads
// (the loader warns); a trailer cut short, of an unknown version, or
// naming fewer than x0-x31 makes the image invalid.
int test_regs_trailer(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    std::vector<uint8_t> image = read_file(vxbin);
    std::vector<uint8_t> body = image;
    std::vector<uint8_t> trailer = take_regs_trailer(&body);
    if (trailer.empty() && image.size() >= 24) {
      // A kernel built without a register note (the GNU-built basic test)
      // is a version-1 image: write it as vxbin.py does from a note naming
      // x0-x31 of 64, version 2 with the VXREGS trailer last.
      const uint16_t v2 = 2;
      std::memcpy(body.data() + 6, &v2, 2);
      const uint32_t words[3] = {32, 64, 1};
      trailer.resize(sizeof(words));
      std::memcpy(trailer.data(), words, sizeof(words));
      static const char kRegsMagic[8] = {'V', 'X', 'R', 'E', 'G', 'S', '\0', '\0'};
      trailer.insert(trailer.end(), kRegsMagic, kRegsMagic + 8);
      image = body;
      image.insert(image.end(), trailer.begin(), trailer.end());
    }
    EXPECT(!trailer.empty(), "the test image is a version-2 image with a VXREGS trailer");
    vortex::VxImage img;
    EXPECT(vortex::parse_vx_image(image.data(), image.size(), &img), "the image parses");
    uint32_t named = 0, built_for = 0;
    std::memcpy(&named, trailer.data(), 4);
    std::memcpy(&built_for, trailer.data() + 4, 4);
    EXPECT(img.regs_named == named && img.regs_built_for == built_for, "the parser reads the trailer's counts");
    EXPECT(named >= 32 && named <= built_for, "the image names x0-x31 at least, and no more than it was built for");
    uint64_t dev_regs = 0;
    CHECK_VX(vx_device_query(dev, VX_CAPS_NUM_RV_REGS, &dev_regs));
    printf("       image names %u of %u registers; device has %llu\n", named, built_for,
           (unsigned long long)dev_regs);

    // the image as built
    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_bytes(dev, image.data(), image.size(), &mod));
    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "main", &k));
    CHECK_VX(vx_kernel_release(k));
    CHECK_VX(vx_module_release(mod));

    // a trailer edited at `off` to `value`
    auto with_word = [&](size_t off, uint32_t value) {
        std::vector<uint8_t> buf = body;
        std::vector<uint8_t> t = trailer;
        std::memcpy(t.data() + off, &value, 4);
        buf.insert(buf.end(), t.begin(), t.end());
        return buf;
    };
    auto load = [&](const std::vector<uint8_t>& buf) {
        vx_module_h m = nullptr;
        auto r = vx_module_load_bytes(dev, buf.data(), buf.size(), &m);
        if (m) vx_module_release(m);
        return r;
    };

    // named above the device's registers (also above the build's count)
    if (dev_regs < 256) {
        const uint32_t over = (uint32_t)dev_regs + 32;
        auto buf = with_word(4, over);
        std::memcpy(buf.data() + body.size(), &over, 4);
        auto r = load(buf);
        printf("       named %u: %s\n", over, vx_result_string(r));
        EXPECT(r == VX_ERR_KERNEL_REGS, "an image naming more registers than the device has is refused");
    }
    // built for more registers than the device has, naming no more: it loads
    // (the loader only warns)
    {
      const uint32_t over = (uint32_t)dev_regs + 32;
      auto r = load(with_word(4, over));
      printf("       named %u, built for %u: %s\n", named, over, vx_result_string(r));
      EXPECT(r == VX_SUCCESS, "an image built for more registers than the device has, naming no more, loads");
    }
    // fewer than x0-x31
    auto r = load(with_word(0, 16));
    printf("       named 16: %s\n", vx_result_string(r));
    EXPECT(r == VX_ERR_INVALID_VALUE, "a trailer naming fewer than 32 registers is invalid");
    // an unknown trailer version
    r = load(with_word(8, 2));
    printf("       trailer version 2: %s\n", vx_result_string(r));
    EXPECT(r == VX_ERR_INVALID_VALUE, "a trailer of an unknown version is invalid");
    // cut short: the last 4 bytes gone, and a version-2 image with no trailer
    {
        std::vector<uint8_t> buf = image;
        buf.resize(buf.size() - 4);
        r = load(buf);
        printf("       truncated trailer: %s\n", vx_result_string(r));
        EXPECT(r == VX_ERR_INVALID_VALUE, "a truncated trailer is invalid");
        r = load(body);
        printf("       no trailer: %s\n", vx_result_string(r));
        EXPECT(r == VX_ERR_INVALID_VALUE, "a version-2 image without its trailer is invalid");
    }
    return 0;
}

// The FP register model, bits 2-3 of the VXLAYOUT flags (vxbin.py, from the
// ELF's Tag_RISCV_arch): 0 not recorded, 1 no FP, 2 F/D, 3 Zfinx. Zfinx shares
// its encodings with F/D, so an image of the other model than the device's
// (VX_ISA_EXT_ZFINX, else misa F) is refused with VX_ERR_KERNEL_ISA; the
// device's own, no FP and no record load.
int test_fp_regs(vx_device_h dev, const std::string &vxbin) {
  if (vxbin.empty()) {
    printf("       (skipped — no .vxbin available)\n");
    return 0;
  }
  std::vector<uint8_t> body = read_file(vxbin);
  const std::vector<uint8_t> trailer = take_regs_trailer(&body);
  drop_symtab(&body);
  static const char kLayoutMagic[8] = {'V', 'X', 'L', 'A', 'Y', 'O', 'U', 'T'};
  EXPECT(body.size() >= 24 + 24 && std::memcmp(body.data() + body.size() - 8, kLayoutMagic, 8) == 0,
         "the test image ends in a VXLAYOUT trailer");
  const size_t flags_off = body.size() - 12;
  uint32_t flags = 0;
  std::memcpy(&flags, body.data() + flags_off, 4);
  vortex::VxImage img;
  EXPECT(vortex::parse_vx_image(body.data(), body.size(), &img), "the image parses");
  EXPECT(uint32_t(img.fp_regs) == ((flags >> 2) & 3), "the parser reads the model from flags bits 2-3");

  uint64_t isa = 0;
  CHECK_VX(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  uint32_t dev_model = 1; // no FP
  if (isa & VX_ISA_EXT_ZFINX) {
    dev_model = 3;
  } else if (isa & VX_ISA_STD_F) {
    dev_model = 2;
  }
  printf("       image model %u, device model %u\n", (flags >> 2) & 3, dev_model);

  auto load = [&](uint32_t model) {
    std::vector<uint8_t> buf = body;
    const uint32_t f = (flags & ~(3u << 2)) | (model << 2);
    std::memcpy(buf.data() + flags_off, &f, 4);
    buf.insert(buf.end(), trailer.begin(), trailer.end());
    vx_module_h m = nullptr;
    auto r = vx_module_load_bytes(dev, buf.data(), buf.size(), &m);
    if (m)
      vx_module_release(m);
    printf("       model %u: %s\n", model, vx_result_string(r));
    return r;
  };
  EXPECT(load(0) == VX_SUCCESS, "an image without a model record loads");
  EXPECT(load(1) == VX_SUCCESS, "an image without FP code loads");
  if (dev_model != 1) {
    EXPECT(load(dev_model) == VX_SUCCESS, "an image of the device's model loads");
  }
  for (uint32_t model = 2; model <= 3; ++model) {
    if (model != dev_model) {
      EXPECT(load(model) == VX_ERR_KERNEL_ISA, "an image of another FP model is refused");
    }
  }
  return 0;
}

// End-to-end launch via vx_kernel_h.
// vx_enqueue_launch reads the entry PC from vx_launch_info_t.kernel.
// Verifies launch completes without error.
int test_launch_via_kernel_handle(vx_device_h dev, const std::string& vxbin) {
    if (vxbin.empty()) {
        printf("       (skipped — no .vxbin available)\n");
        return 0;
    }
    vx_module_h mod = nullptr;
    CHECK_VX(vx_module_load_file(dev, vxbin.c_str(), &mod));
    vx_kernel_h k = nullptr;
    CHECK_VX(vx_module_get_kernel(mod, "main", &k));

    vx_queue_info_t qi = {};
    qi.struct_size = sizeof(qi);
    vx_queue_h q = nullptr;
    CHECK_VX(vx_queue_create(dev, &qi, &q));

    // Kernel args are a host blob staged into a scratch slot by the runtime.
    // A zero-filled blob makes the basic regression kernel exit early;
    // we only verify the launch completes via vx_kernel_h dispatch.
    uint8_t args_blob[64] = {0};

    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel      = k;
    li.args_host   = args_blob;
    li.args_size   = sizeof(args_blob);
    li.ndim        = 1;
    li.grid_dim[0] = 1;
    li.block_dim[0] = 1;

    vx_event_h ev = nullptr;
    CHECK_VX(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
    CHECK_VX(vx_event_wait_value(ev, 1, 30ull * 1000 * 1000 * 1000));
    CHECK_VX(vx_event_release(ev));

    CHECK_VX(vx_queue_release(q));
    CHECK_VX(vx_kernel_release(k));
    CHECK_VX(vx_module_release(mod));
    return 0;
}

#define RUN(section)                                                     \
    do {                                                                  \
        printf("[RUN ] %s\n", #section);                                  \
        int rc = section(dev, vxbin);                                     \
        if (rc != 0) { printf("[FAIL] %s\n", #section); return rc; }      \
        printf("[ OK ] %s\n", #section);                                  \
    } while (0)

} // namespace

int main(int argc, char** argv) {
    const char* override_path = (argc >= 3 && std::strcmp(argv[1], "-k") == 0)
                                  ? argv[2] : nullptr;
    std::string vxbin = find_test_vxbin(override_path);
    if (vxbin.empty()) {
        printf("note: no .vxbin available; pass -k <path> or set VX_TEST_VXBIN.\n"
               "      Launch-dependent sections will be skipped.\n");
    } else {
        printf("using vxbin: %s\n", vxbin.c_str());
    }

    vx_device_h dev = nullptr;
    CHECK_VX(vx_device_open(0, &dev));

    RUN(test_module_load_file);
    RUN(test_module_load_bytes);
    RUN(test_refcount);
    RUN(test_multi_symbol_footer);
    RUN(test_footer_regs_range);
    RUN(test_regs_trailer);
    RUN(test_fp_regs);
    RUN(test_launch_via_kernel_handle);

    CHECK_VX(vx_device_release(dev));
    printf("PASSED\n");
    return 0;
}
