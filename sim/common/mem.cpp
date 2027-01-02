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

#include <VX_types.h>
#include "mem.h"
#include <vector>
#include <iostream>
#include <fstream>
#include <iterator>
#include <assert.h>
#include "util.h"
#include <vxbin.h>
#include <VX_config.h>
#include <bitset>

using namespace vortex;

#ifdef VX_CFG_VM_ENABLE
// #ifndef NDEBUG
// #define DBGPRINT(format, ...) do { printf("[VXDRV] " format "", ##__VA_ARGS__); } while (0)
// #else
#define DBGPRINT(format, ...) ((void)0)
// #endif
#endif


RamMemDevice::RamMemDevice(const char *filename, uint32_t wordSize)
  : wordSize_(wordSize) {
  std::ifstream input(filename);

  if (!input) {
    std::cout << "Error reading file \"" << filename << "\" into RamMemDevice.\n";
    std::abort();
  }

  do {
    contents_.push_back(input.get());
  } while (input);

  while (contents_.size() & (wordSize-1)) {
    contents_.push_back(0x00);
  }
}

RamMemDevice::RamMemDevice(uint64_t size, uint32_t wordSize)
  : contents_(size)
  , wordSize_(wordSize)
{}

void RamMemDevice::read(void* data, uint64_t addr, uint64_t size) {
  auto addr_end = addr + size;
  if ((addr & (wordSize_-1))
   || (addr_end & (wordSize_-1))
   || (addr_end > contents_.size())) {
    std::cout << "lookup of 0x" << std::hex << (addr_end-1) << std::dec << " failed.\n";
    throw BadAddress();
  }

  const uint8_t *s = contents_.data() + addr;
  for (uint8_t *d = (uint8_t*)data, *de = d + size; d != de;) {
    *d++ = *s++;
  }
}

void RamMemDevice::write(const void* data, uint64_t addr, uint64_t size) {
  auto addr_end = addr + size;
  if ((addr & (wordSize_-1))
   || (addr_end & (wordSize_-1))
   || (addr_end > contents_.size())) {
    std::cout << "lookup of 0x" << std::hex << (addr_end-1) << std::dec << " failed.\n";
    throw BadAddress();
  }

  const uint8_t *s = (const uint8_t*)data;
  for (uint8_t *d = contents_.data() + addr, *de = d + size; d != de;) {
    *d++ = *s++;
  }
}

///////////////////////////////////////////////////////////////////////////////

void RomMemDevice::write(const void* /*data*/, uint64_t /*addr*/, uint64_t /*size*/) {
  std::cout << "attempt to write to ROM.\n";
  std::abort();
}

///////////////////////////////////////////////////////////////////////////////

bool MemoryUnit::ADecoder::lookup(uint64_t addr, uint32_t wordSize, mem_accessor_t* ma) {
  uint64_t end = addr + (wordSize - 1);
  assert(end >= addr);
  for (auto iter = entries_.rbegin(), iterE = entries_.rend(); iter != iterE; ++iter) {
    if (addr >= iter->start && end <= iter->end) {
      ma->md   = iter->md;
      ma->addr = addr - iter->start;
      return true;
    }
  }
  return false;
}

void MemoryUnit::ADecoder::map(uint64_t start, uint64_t end, MemDevice &md) {
  assert(end >= start);
  entry_t entry{&md, start, end};
  entries_.emplace_back(entry);
}

void MemoryUnit::ADecoder::read(void* data, uint64_t addr, uint64_t size) {
  mem_accessor_t ma;
  if (!this->lookup(addr, size, &ma)) {
    std::cout << "lookup of 0x" << std::hex << addr << std::dec << " failed.\n";
    throw BadAddress();
  }
  ma.md->read(data, ma.addr, size);
}

void MemoryUnit::ADecoder::write(const void* data, uint64_t addr, uint64_t size) {
  mem_accessor_t ma;
  if (!this->lookup(addr, size, &ma)) {
    std::cout << "lookup of 0x" << std::hex << addr << std::dec << " failed.\n";
    throw BadAddress();
  }
  ma.md->write(data, ma.addr, size);
}

///////////////////////////////////////////////////////////////////////////////

MemoryUnit::MemoryUnit(uint64_t pageSize)
  : pageSize_(pageSize)
#ifndef VX_CFG_VM_ENABLE
  , enableVM_(pageSize != 0)
#endif
  , amo_reservation_({0x0, false})
#ifdef VX_CFG_VM_ENABLE
  , TLB_HIT(0)
  , TLB_MISS(0)
  , TLB_EVICT(0)
  , PTW(0)
  , satp_(NULL)
#endif
{
  tlb_.resize(VX_CFG_TLB_SIZE);
#ifndef VX_CFG_VM_ENABLE
  if (pageSize != 0) {
    // Bootstrap identity entry — preserves prior MemoryUnit behavior when
    // VM is compiled out but a non-zero pageSize is passed.
    tlb_[0] = TLBEntry(0, 0, 077);
  }
#endif
}

void MemoryUnit::attach(MemDevice &m, uint64_t start, uint64_t end) {
  decoder_.map(start, end, m);
}


#ifdef VX_CFG_VM_ENABLE
std::pair<bool, uint64_t> MemoryUnit::tlbLookup(uint64_t vAddr, ACCESS_TYPE type, uint64_t* size_bits) {
  // Linear scan over the fixed-size TLB array (typical VX_CFG_TLB_SIZE = 16-64 fits
  // in 1-2 cache lines, cheaper than a hash lookup).
  for (auto& entry : tlb_) {
    if (entry.valid && entry.vpn == (vAddr >> entry.size_bits)) {
      *size_bits = entry.size_bits;
      vAddr = vAddr >> (*size_bits);

      // Hit: set mru bit on this entry.
      entry.mru_bit = true;

      // If every valid entry is now MRU, clear them all and re-mark just
      // this one — keeps the eviction selector working.
      bool all_mru = true;
      for (const auto& e : tlb_) {
        if (e.valid && !e.mru_bit) {
          all_mru = false;
          break;
        }
      }
      if (all_mru) {
        for (auto& e : tlb_) {
          e.mru_bit = false;
        }
        entry.mru_bit = true;
      }

      // Permission check.
      if ((type == ACCESS_TYPE::FETCH) & ((entry.r == 0) | (entry.x == 0))) {
        throw Page_Fault_Exception("Page Fault : Incorrect permissions.");
      } else if ((type == ACCESS_TYPE::LOAD) & (entry.r == 0)) {
        throw Page_Fault_Exception("Page Fault : Incorrect permissions.");
      } else if ((type == ACCESS_TYPE::STORE) & (entry.w == 0)) {
        throw Page_Fault_Exception("Page Fault : Incorrect permissions.");
      }
      return std::make_pair(true, entry.pfn);
    }
  }
  // TLB miss.
  return std::make_pair(false, 0);
}
#else
MemoryUnit::TLBEntry MemoryUnit::tlbLookup(uint64_t vAddr, uint32_t flagMask) {
  uint64_t vpn = vAddr / pageSize_;
  for (const auto& entry : tlb_) {
    if (entry.valid && entry.vpn == vpn) {
      if (entry.flags & flagMask) {
        return entry;
      } else {
        throw PageFault(vAddr, false);
      }
    }
  }
  throw PageFault(vAddr, true);
}

uint64_t MemoryUnit::toPhyAddr(uint64_t addr, uint32_t flagMask) {
  uint64_t pAddr;
  if (enableVM_) {
    TLBEntry t = this->tlbLookup(addr, flagMask);
    pAddr = t.pfn * pageSize_ + addr % pageSize_;
  } else {
    pAddr = addr;
  }
  return pAddr;
}
#endif

#ifdef VX_CFG_VM_ENABLE
void MemoryUnit::read(void* data, uint64_t addr, uint32_t size, ACCESS_TYPE type) {
  DBGPRINT("  [MMU:read] 0x%lx, 0x%x, %u\n",addr,size,type);
  uint64_t pAddr;
  pAddr = vAddr_to_pAddr(addr, type);
  return decoder_.read(data, pAddr, size);
}
#else
void MemoryUnit::read(void* data, uint64_t addr, uint32_t size, bool sup) {
  uint64_t pAddr = this->toPhyAddr(addr, sup ? 8 : 1);
  return decoder_.read(data, pAddr, size);
}
#endif
#ifdef VX_CFG_VM_ENABLE
void MemoryUnit::write(const void* data, uint64_t addr, uint32_t size, ACCESS_TYPE type) {
  DBGPRINT("  [MMU:Write] 0x%lx, 0x%x, %u\n",addr,size,type);
  uint64_t pAddr;
  pAddr = vAddr_to_pAddr(addr, type);
  decoder_.write(data, pAddr, size);
  amo_reservation_.valid = false;
}
#else
void MemoryUnit::write(const void* data, uint64_t addr, uint32_t size, bool sup) {
  uint64_t pAddr = this->toPhyAddr(addr, sup ? 16 : 1);
  decoder_.write(data, pAddr, size);
  amo_reservation_.valid = false;
}
#endif

#ifdef VX_CFG_VM_ENABLE
void MemoryUnit::amo_reserve(uint64_t addr) {
  DBGPRINT("  [MMU:amo_reserve] 0x%lx\n",addr);
  uint64_t pAddr = this->vAddr_to_pAddr(addr,ACCESS_TYPE::LOAD);
  amo_reservation_.addr = pAddr;
  amo_reservation_.valid = true;
}
#else
void MemoryUnit::amo_reserve(uint64_t addr) {
  uint64_t pAddr = this->toPhyAddr(addr, 1);
  amo_reservation_.addr = pAddr;
  amo_reservation_.valid = true;
}
#endif

#ifdef VX_CFG_VM_ENABLE
bool MemoryUnit::amo_check(uint64_t addr) {
  DBGPRINT("  [MMU:amo_check] 0x%lx\n",addr);
  uint64_t pAddr = this->vAddr_to_pAddr(addr, ACCESS_TYPE::LOAD);
  return amo_reservation_.valid && (amo_reservation_.addr == pAddr);
}
#else
bool MemoryUnit::amo_check(uint64_t addr) {
  uint64_t pAddr = this->toPhyAddr(addr, 1);
  return amo_reservation_.valid && (amo_reservation_.addr == pAddr);
}
#endif


#ifdef VX_CFG_VM_ENABLE

void MemoryUnit::tlbAdd(uint64_t virt, uint64_t phys, uint32_t flags, uint64_t size_bits) {
  uint64_t vpn = virt / pageSize_;

  // 1. Take the first invalid slot if any.
  for (auto& entry : tlb_) {
    if (!entry.valid) {
      entry = TLBEntry(vpn, phys / pageSize_, flags, size_bits);
      return;
    }
  }

  // 2. All slots valid: evict the first non-MRU entry (HW pseudo-LRU).
  for (auto& entry : tlb_) {
    if (!entry.mru_bit) {
      entry = TLBEntry(vpn, phys / pageSize_, flags, size_bits);
      TLB_EVICT++;
      return;
    }
  }

  // 3. Fallback: every entry is MRU (lookup() should have cleared this).
  // Drop slot 0 deterministically rather than abort.
  tlb_[0] = TLBEntry(vpn, phys / pageSize_, flags, size_bits);
  TLB_EVICT++;
}
#else

void MemoryUnit::tlbAdd(uint64_t virt, uint64_t phys, uint32_t flags) {
  uint64_t vpn = virt / pageSize_;
  for (auto& entry : tlb_) {
    if (!entry.valid) {
      entry = TLBEntry(vpn, phys / pageSize_, flags);
      return;
    }
  }
  // Fallback eviction when full.
  tlb_[0] = TLBEntry(vpn, phys / pageSize_, flags);
}
#endif

void MemoryUnit::tlbRm(uint64_t va) {
  uint64_t vpn = va / pageSize_;
  for (auto& entry : tlb_) {
    if (entry.valid && entry.vpn == vpn) {
      entry.valid = false;
      break;
    }
  }
}

///////////////////////////////////////////////////////////////////////////////

void ACLManager::set(uint64_t addr, uint64_t size, int flags) {
  if (size == 0)
    return;

  uint64_t end = addr + size;

  // get starting interval
  auto it = acl_map_.lower_bound(addr);
  if (it != acl_map_.begin() && (--it)->second.end < addr) {
    ++it;
  }

  // Remove existing entries that overlap or are within the new range
  while (it != acl_map_.end() && it->first < end) {
    auto current = it++;
    uint64_t current_end = current->second.end;
    if (current_end <= addr)
      continue; // No overlap, no need to adjust

    // Adjust the current interval or erase it depending on overlap and flags
    if (current->first < addr) {
      if (current_end > end) {
        acl_map_[end] = {current_end, current->second.flags};
      }
      current->second.end = addr;
    } else {
      if (current_end > end) {
        acl_map_[end] = {current_end, current->second.flags};
      }
      acl_map_.erase(current);
    }
  }

  // Insert new range if flags are not zero
  if (flags != 0) {
    it = acl_map_.emplace(addr, acl_entry_t{end, flags}).first;
    // Merge adjacent ranges with the same flags
    auto prev = it;
    if (it != acl_map_.begin() && (--prev)->second.end == addr && prev->second.flags == flags) {
      prev->second.end = it->second.end;
      acl_map_.erase(it);
      it = prev;
    }
    auto next = std::next(it);
    if (next != acl_map_.end() && it->second.end == next->first && it->second.flags == next->second.flags) {
      it->second.end = next->second.end;
      acl_map_.erase(next);
    }
  }
}

bool ACLManager::check(uint64_t addr, uint64_t size, int flags) const {
  uint64_t end = addr + size;

  auto it = acl_map_.lower_bound(addr);
  if (it != acl_map_.begin() && (--it)->second.end < addr) {
    ++it;
  }

  while (it != acl_map_.end() && it->first < end) {
    if (it->second.end > addr) {
      if ((it->second.flags & flags) != flags) {
        std::cout << "Memory access violation from 0x" << std::hex << addr << " to 0x" << end << ", curent flags=" << it->second.flags << ", access flags=" << flags << std::dec << std::endl;
        return false; // Overlapping entry is missing at least one required flag bit
      }
      addr = it->second.end; // Move to the end of the current matching range
    }
    ++it;
  }

  return true;
}

///////////////////////////////////////////////////////////////////////////////

RAM::RAM(uint64_t capacity, uint32_t page_size)
  : capacity_(capacity)
  , page_bits_(log2ceil(page_size))
  , last_chunk_(nullptr)
  , last_chunk_index_(0)
  , check_acl_(false) {
  assert(ispow2(page_size));
  if (capacity != 0) {
    assert(ispow2(capacity));
    assert(page_size <= capacity);
    assert(0 == (capacity % page_size));
  }

  // Initialize the shared "0xbaadf00d" sentinel page once. Reads of
  // never-written addresses return a pointer into this page, so we never
  // grow the page set just to satisfy reads.
  zero_page_ = new uint8_t[page_size];
  for (uint32_t i = 0; i < page_size; ++i) {
    zero_page_[i] = (0xbaadf00d >> ((i & 0x3) * 8)) & 0xff;
  }
}

RAM::~RAM() {
  this->clear();
  delete[] zero_page_;
}

void RAM::clear() {
  for (auto& entry : chunks_) {
    for (int i = 0; i < CHUNK_SIZE; ++i) {
      const uint64_t page_index = (entry.first << CHUNK_BITS) | i;
      if (aliased_.count(page_index) == 0) {
      delete[] entry.second[i];
      }
    }
    delete[] entry.second;
  }
  chunks_.clear();
  aliased_.clear();
  last_chunk_ = nullptr;
}

void RAM::for_each_page(const std::function<void(uint64_t addr, const uint8_t* data)>& fn) const {
  for (const auto& entry : chunks_) {
    for (int i = 0; i < CHUNK_SIZE; ++i) {
      const uint8_t* page = entry.second[i];
      if (page) {
        fn(((entry.first << CHUNK_BITS) | uint64_t(i)) << page_bits_, page);
      }
    }
  }
}

uint8_t **RAM::chunk_of(uint64_t page_index) {
  const uint64_t chunk_index = page_index >> CHUNK_BITS;
  auto it = chunks_.find(chunk_index);
  if (it != chunks_.end()) {
    return it->second;
  }
  auto chunk = new uint8_t *[CHUNK_SIZE]();
  chunks_.emplace(chunk_index, chunk);
  return chunk;
}

void RAM::alias(uint64_t addr, uint64_t size, uint8_t *host) {
  const uint64_t page_size = uint64_t(1) << page_bits_;
  if (((addr | size | reinterpret_cast<uintptr_t>(host)) & (page_size - 1)) != 0) {
    throw BadAddress();
  }
  if (capacity_ != 0 && addr + size > capacity_) {
    throw OutOfRange();
  }
  for (uint64_t off = 0; off < size; off += page_size) {
    const uint64_t page_index = (addr + off) >> page_bits_;
    uint8_t **chunk = this->chunk_of(page_index);
    uint8_t *&page = chunk[page_index & (CHUNK_SIZE - 1)];
    if (aliased_.count(page_index) == 0) {
      delete[] page;
    }
    page = host + off;
    aliased_.insert(page_index);
  }
}

void RAM::unalias(uint64_t addr, uint64_t size) {
  const uint64_t page_size = uint64_t(1) << page_bits_;
  for (uint64_t off = 0; off < size; off += page_size) {
    const uint64_t page_index = (addr + off) >> page_bits_;
    if (aliased_.erase(page_index) == 0) {
      continue;
    }
    chunks_.at(page_index >> CHUNK_BITS)[page_index & (CHUNK_SIZE - 1)] = nullptr;
  }
}

uint64_t RAM::size() const {
  uint64_t allocated_pages = 0;
  for (const auto& entry : chunks_) {
    for (int i = 0; i < CHUNK_SIZE; ++i) {
      if (entry.second[i]) {
        allocated_pages++;
      }
    }
  }
  return allocated_pages << page_bits_;
}

uint8_t *RAM::get(uint64_t address, bool allocate) const {
  if (capacity_ != 0 && address >= capacity_) {
    throw OutOfRange();
  }
  uint32_t page_size   = 1 << page_bits_;
  uint32_t page_offset = address & (page_size - 1);
  uint64_t page_index  = address >> page_bits_;

  uint64_t chunk_index  = page_index >> CHUNK_BITS;
  uint32_t chunk_offset = page_index & (CHUNK_SIZE - 1);

  uint8_t** chunk;
  if (last_chunk_ && last_chunk_index_ == chunk_index) {
    chunk = last_chunk_;
  } else {
    auto it = chunks_.find(chunk_index);
    if (it != chunks_.end()) {
      chunk = it->second;
    } else {
      if (!allocate)
        return zero_page_ + page_offset;
      chunk = new uint8_t*[CHUNK_SIZE](); // zero-initialized chunk directory
      chunks_.emplace(chunk_index, chunk);
    }
    last_chunk_ = chunk;
    last_chunk_index_ = chunk_index;
  }

  uint8_t* page = chunk[chunk_offset];
  if (!page) {
    if (!allocate)
      return zero_page_ + page_offset;
    page = new uint8_t[page_size];
    for (uint32_t i = 0; i < page_size; ++i) {
      page[i] = (0xbaadf00d >> ((i & 0x3) * 8)) & 0xff;
    }
    chunk[chunk_offset] = page;
  }

  return page + page_offset;
}

void RAM::read(void* data, uint64_t addr, uint64_t size) {
  if (check_acl_ && acl_mngr_.check(addr, size, 0x1) == false) {
    throw BadAddress();
  }
  uint8_t* d = (uint8_t*)data;
  for (uint64_t i = 0; i < size; i++) {
    d[i] = *this->get(addr + i, false); // read-only — no allocation
  }
}

void RAM::write(const void* data, uint64_t addr, uint64_t size) {
  if (check_acl_ && acl_mngr_.check(addr, size, 0x2) == false) {
    throw BadAddress();
  }
  const uint8_t* d = (const uint8_t*)data;
  for (uint64_t i = 0; i < size; i++) {
    *this->get(addr + i, true) = d[i];
  }
}

void RAM::copy(uint64_t dest_addr, uint64_t src_addr, uint64_t size) {
  if (check_acl_) {
    if (acl_mngr_.check(src_addr, size, 0x1) == false ||
        acl_mngr_.check(dest_addr, size, 0x2) == false) {
      throw BadAddress();
    }
  }
  if (dest_addr > src_addr) {
    for (uint64_t i = size; i > 0; i--) {
      *this->get(dest_addr + i - 1, true) = *this->get(src_addr + i - 1, false);
    }
  } else if (dest_addr < src_addr) {
    for (uint64_t i = 0; i < size; i++) {
      *this->get(dest_addr + i, true) = *this->get(src_addr + i, false);
    }
  }
}

void RAM::set_acl(uint64_t addr, uint64_t size, int flags) {
  if (capacity_ != 0 && (addr + size)> capacity_) {
    throw OutOfRange();
  }
  acl_mngr_.set(addr, size, flags);
}

void RAM::loadBinImage(const char* filename, uint64_t destination) {
  std::ifstream ifs(filename);
  if (!ifs) {
    std::cerr << "Error: " << filename << " not found" << std::endl;
    std::abort();
  }

  ifs.seekg(0, ifs.end);
  size_t size = ifs.tellg();
  std::vector<uint8_t> content(size);
  ifs.seekg(0, ifs.beg);
  ifs.read((char*)content.data(), size);

  this->clear();
  this->write(content.data(), destination, size);
}

void RAM::loadVxImage(const char* filename) {
  std::ifstream ifs(filename, std::ios::binary);
  if (!ifs) {
    std::cerr << "Error: " << filename << " not found" << std::endl;
    std::abort();
  }
  std::vector<uint8_t> content((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
  VxImage img;
  if (!parse_vx_image(content.data(), content.size(), &img)) {
    std::cerr << "Error: " << filename << " is not a valid .vxbin image" << std::endl;
    std::abort();
  }
  if (img.regs_named > VX_CFG_NUM_RV_REGS) {
    std::cerr << "Error: " << filename << " needs " << img.regs_named
              << " registers per thread, the device has " << VX_CFG_NUM_RV_REGS << std::endl;
    std::abort();
  }
  // The device's FPU computes on the x registers (Zfinx; there are no f
  // registers), as the runtime's loader reads it from VX_ISA_EXT_ZFINX.
#ifdef VX_CFG_EXT_F_ENABLE
  const VxFpRegs dev_fp = VxFpRegs::X;
#else
  const VxFpRegs dev_fp = VxFpRegs::None;
#endif
  if (!vx_fp_regs_compatible(img.fp_regs, dev_fp)) {
    std::cerr << "Error: " << filename << " was built for " << vx_fp_regs_name(img.fp_regs)
              << " floating point, the device has " << vx_fp_regs_name(dev_fp) << std::endl;
    std::abort();
  }

  // A bare simulator runs the image at its link address, where a
  // relocatable image needs no rebasing either.
  this->clear();
  this->write(img.bin, img.link_base, img.bin_size);

  // zero BSS region (host-side equivalent of what the runtime stub does)
  if (img.mem_size > img.bin_size) {
    std::vector<uint8_t> zeros(img.mem_size - img.bin_size, 0);
    this->write(zeros.data(), img.link_base + img.bin_size, zeros.size());
  }
}

void RAM::loadHexImage(const char* filename) {
  auto hti = [&](char c)->uint32_t {
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    return c - '0';
  };

  auto hToI = [&](const char *c, uint32_t size)->uint32_t {
    uint32_t value = 0;
    for (uint32_t i = 0; i < size; i++) {
      value += hti(c[i]) << ((size - i - 1) * 4);
    }
    return value;
  };

  std::ifstream ifs(filename);
  if (!ifs) {
    std::cerr << "Error: " << filename << " not found" << std::endl;
    std::abort();
  }

  ifs.seekg(0, ifs.end);
  size_t size = ifs.tellg();
  std::vector<char> content(size);
  ifs.seekg(0, ifs.beg);
  ifs.read(content.data(), size);

  uint32_t offset = 0;
  char *line = content.data();

  this->clear();

  while (true) {
    if (line[0] == ':') {
      uint32_t byteCount = hToI(line + 1, 2);
      uint32_t nextAddr = hToI(line + 3, 4) + offset;
      uint32_t key = hToI(line + 7, 2);
      switch (key) {
      case 0:
        for (uint32_t i = 0; i < byteCount; i++) {
          uint32_t addr  = nextAddr + i;
          uint32_t value = hToI(line + 9 + i * 2, 2);
          *this->get(addr, true) = value;
        }
        break;
      case 2:
        offset = hToI(line + 9, 4) << 4;
        break;
      case 4:
        offset = hToI(line + 9, 4) << 16;
        break;
      default:
        break;
      }
    }
    while (*line != '\n' && size != 0) {
      ++line;
      --size;
    }
    if (size <= 1)
      break;
    ++line;
    --size;
  }
}

#ifdef VX_CFG_VM_ENABLE

uint64_t MemoryUnit::get_base_ppn()
{
  assert(satp_!= NULL);
  return satp_->get_base_ppn();
}

uint64_t MemoryUnit::get_satp()
{
  if (is_satp_unset())
    return 0;
  else
    return satp_->get_satp();
}

uint8_t MemoryUnit::is_satp_unset()
{
  return (satp_==NULL);
}

uint8_t MemoryUnit::get_mode()
{
  assert(satp_!= NULL);
  return satp_->get_mode();
}
void MemoryUnit::set_satp(uint64_t satp)
{
  // uint16_t asid = 0; // set asid for different process
  satp_ = new SATP_t (satp );
}

bool MemoryUnit::need_trans(uint64_t dev_pAddr)
  {
    (void)dev_pAddr;
    // System PA regions (IO, kernel image, page table, stack) are
    // identity-mapped at boot via VMManager::install_identity_map(), so
    // every post-SATP access walks the page table. The only path that
    // skips translation is one issued before SATP is set (BARE mode).
    if (is_satp_unset() || (get_mode() == BARE))
      return 0;
    return 1;
  }

uint64_t MemoryUnit::vAddr_to_pAddr(uint64_t vAddr, ACCESS_TYPE type)
{
    uint64_t pfn;
    uint64_t size_bits;
    DBGPRINT("  [MMU: V2P] vaddr = 0x%lx, type = 0x%u\n",vAddr,type);
    if (!need_trans(vAddr))
    {
        DBGPRINT("  [MMU: V2P] Translation is not needed.\n");
        return vAddr;
    }

    //First lookup TLB.
    std::pair<bool, uint64_t> tlb_access = tlbLookup(vAddr, type,  &size_bits);
    if (tlb_access.first)
    {

        pfn = tlb_access.second;
        TLB_HIT++;
    }
    else //Else walk the PT.
    {
        std::pair<uint64_t, uint8_t> ptw_access = page_table_walk(vAddr, type, &size_bits);
        tlbAdd(vAddr>>size_bits, ptw_access.first, ptw_access.second,size_bits);
        pfn = ptw_access.first; TLB_MISS++; PTW++;
        unique_translations.insert(vAddr>>size_bits);
        PERF_UNIQUE_PTW = unique_translations.size();

    }

    //Construct final address using pfn and offset.
    DBGPRINT("  [MMU: V2P] translated vAddr: 0x%lx to pAddr 0x%lx\n",vAddr,((pfn << size_bits) + (vAddr & ((1 << size_bits) - 1))));
    return (pfn << size_bits) + (vAddr & ((1 << size_bits) - 1));
}

uint64_t MemoryUnit::get_pte_address(uint64_t base_ppn, uint64_t vpn)
{
  return (base_ppn * VX_VM_PT_SIZE) + (vpn * VX_VM_PTE_SIZE);
}

std::pair<uint64_t, uint8_t> MemoryUnit::page_table_walk(uint64_t vAddr_bits, ACCESS_TYPE type, uint64_t *size_bits)
{
  DBGPRINT("  [MMU:PTW] Start: vaddr = 0x%lx, type = %u.\n", vAddr_bits, type);
  uint8_t level = VX_VM_PT_LEVEL;
  int i = level-1;
  vAddr_t vaddr(vAddr_bits);
  uint32_t flags =0;
  uint64_t pte_addr = 0, pte_bytes = 0;
  uint64_t cur_base_ppn = get_base_ppn();
  // Need to fix for super page
  *size_bits = 12;

  while (true)
  {
    // Read PTE.
    pte_addr = get_pte_address(cur_base_ppn, vaddr.vpn[i]);
    decoder_.read(&pte_bytes, pte_addr, VX_VM_PTE_SIZE);
    PTE_t pte(pte_bytes);
    DBGPRINT("  [MMU:PTW] Level[%u] pte_addr=0x%lx, pte_bytes =0x%lx, pte.ppn= 0x%lx, pte.flags = %u)\n", i, pte_addr, pte_bytes, pte.ppn, pte.flags);

    assert(((pte.pte_bytes & 0xFFFFFFFF) != 0xbaadf00d) && "ERROR: uninitialzed PTE\n" );

    // Check if it has invalid flag bits.
    if ((pte.v == 0) | ((pte.r == 0) & (pte.w == 1)))
    {
       assert(0);
      throw Page_Fault_Exception("  [MMU:PTW] Page Fault : Attempted to access invalid entry.");
    }

    if ((pte.r == 0) & (pte.w == 0) & (pte.x == 0))
    {
      // Not a leaf node as rwx == 000
      i--;
      if (i < 0)
      {
        assert(0);
        throw Page_Fault_Exception("  [MMU:PTW] Page Fault : No leaf node found.");
      }
      else
      {
        // Continue on to next level.
        cur_base_ppn= pte.ppn;
        DBGPRINT("  [MMU:PTW] next base_ppn: 0x%lx\n", cur_base_ppn);
        continue;
      }
    }
    else
    {
      // Leaf node found, finished walking.
      // Check RWX permissions according to access type.
      if ((type == ACCESS_TYPE::FETCH) & ((pte.r == 0) | (pte.x == 0)))
      {
        assert(0);
        throw Page_Fault_Exception("  [MMU:PTW] Page Fault : TYPE FETCH, Incorrect permissions.");
      }
      else if ((type == ACCESS_TYPE::LOAD) & (pte.r == 0))
      {
        assert(0);
        throw Page_Fault_Exception("  [MMU:PTW] Page Fault : TYPE LOAD, Incorrect permissions.");
      }
      else if ((type == ACCESS_TYPE::STORE) & (pte.w == 0))
      {
        assert(0);
        throw Page_Fault_Exception("  [MMU:PTW] Page Fault : TYPE STORE, Incorrect permissions.");
      }
      cur_base_ppn = pte.ppn;
      flags = pte.flags;
      break;
    }
  }
  return std::make_pair(cur_base_ppn, flags);
}

#endif
