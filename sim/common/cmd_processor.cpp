// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

#include "cmd_processor.h"

#include <cp_launch_abi.h>

#include <VX_config.h>     // VX_CFG_* device configuration
#include <VX_types.h>      // VX_ISA_IMPL_ID

#include <cstdio>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <vector>

namespace vortex {

// ============================================================================
// Static GPU capability words
//
// GPU_DEV_CAPS / GPU_DEV_CAPS_EXT / GPU_ISA_CAPS register values exposed as
// read-only MMIO.
// sw/runtime/common/vx_caps.h is the matching decoder.
// ============================================================================
namespace {
constexpr unsigned cp_clog2(uint64_t n) {
    unsigned r = 0;
    while ((uint64_t(1) << r) < n) ++r;
    return r;
}
uint64_t gpu_dev_caps() {
    const unsigned cluster_size = VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE;
    static_assert(VX_CFG_NUM_WARPS < 128 && VX_CFG_NUM_CLUSTERS < 128
               && VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE < 256,
                  "GPU_DEV_CAPS exact-count fields overflow");
    static_assert((VX_CFG_LMEM_SIZE % 4096) == 0 && (VX_CFG_LMEM_SIZE / 4096) < 256,
                  "GPU_DEV_CAPS carries LMEM_SIZE in 4 KB units");
    const unsigned bank_addr_w  = VX_CFG_PLATFORM_MEMORY_ADDR_WIDTH
                                - cp_clog2(VX_CFG_PLATFORM_MEMORY_NUM_BANKS);
    return  (uint64_t(VX_ISA_IMPL_ID) & 0xFF)
         | ((uint64_t(cp_clog2(VX_CFG_NUM_THREADS))  & 0x7)  << 8)
         | ((uint64_t(cp_clog2(VX_CFG_NUM_WARPS))    & 0x7)  << 11)
         | ((uint64_t(cp_clog2(VX_CFG_SOCKET_SIZE))  & 0x7)  << 14)
         | ((uint64_t(cp_clog2(cluster_size))        & 0x7)  << 17)
         | ((uint64_t(cp_clog2(VX_CFG_NUM_CLUSTERS)) & 0x7)  << 20)
         | ((uint64_t(cp_clog2(VX_CFG_ISSUE_WIDTH))  & 0x7)  << 23)
         | ((uint64_t(VX_CFG_LMEM_ENABLED ? (VX_CFG_LMEM_SIZE / 4096) : 0) & 0xFF) << 26)
         | ((uint64_t(cp_clog2(VX_CFG_PLATFORM_MEMORY_NUM_BANKS)) & 0x7) << 34)
         | ((uint64_t(bank_addr_w - 20) & 0x1F) << 37)
         | ((uint64_t(VX_CFG_NUM_WARPS)    & 0x7F) << 42)
         | ((uint64_t(cluster_size)        & 0xFF) << 49)
         | ((uint64_t(VX_CFG_NUM_CLUSTERS) & 0x7F) << 57);
}
uint32_t gpu_dev_caps_ext() {
    static_assert(VX_CFG_SOCKET_SIZE < 256, "GPU_DEV_CAPS_EXT socket size overflows");
#ifdef VX_CFG_EXT_RTU_ENABLE
    const unsigned rtu_trace_depth = VX_CFG_RTU_TRACE_DEPTH;
#else
    const unsigned rtu_trace_depth = 0;
#endif
    static_assert(VX_CFG_RTU_TRACE_DEPTH < 16, "GPU_DEV_CAPS_EXT holds the trace depth in 4 bits");
    uint32_t caps = uint32_t(VX_CFG_SOCKET_SIZE) | (uint32_t(rtu_trace_depth) << 8);
#ifdef VX_CFG_EXT_TCU_ENABLE
    static_assert(VX_CFG_NUM_TCU_BLOCKS < 128, "GPU_DEV_CAPS_EXT holds the TCU block count in 7 bits");
    caps |= uint32_t(VX_CFG_NUM_TCU_BLOCKS) << 23;
#ifdef VX_CFG_TCU_UMMA_ENABLE
    static_assert(VX_CFG_TCU_TMEM_COLS < 2048, "GPU_DEV_CAPS_EXT holds the TMEM column count in 11 bits");
    caps |= uint32_t(VX_CFG_TCU_TMEM_COLS) << 12;
#endif
#endif
    return caps;
}
uint32_t gpu_rf_caps() {
  constexpr uint32_t collectors = VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS;
  static_assert(VX_CFG_GPR_ROWS / 4 < 2048 && collectors < 128, "GPU_RF_CAPS fields overflow");
  // a warp's register set is allocated in whole rows of every bank, at
  // least 4 registers (VX_gpu_pkg GPR_ALIGN)
  constexpr uint32_t align = (VX_CFG_NUM_GPR_BANKS > 4) ? VX_CFG_NUM_GPR_BANKS : 4;
  uint32_t align_log2 = 0;
  while ((4u << align_log2) < align) {
    ++align_log2;
  }
  return (uint32_t(VX_CFG_GPR_ROWS / 4) & 0x7FF) | ((collectors & 0x7F) << 11) | ((align_log2 & 0xF) << 18);
}
uint64_t gpu_isa_caps() {
    return  (uint64_t(VX_CFG_MISA_EXT) << 32)
         | ((uint64_t(cp_clog2(VX_CFG_XLEN) - 4) & 0x3) << 30)
         |  uint64_t(VX_CFG_MISA_STD);
}
} // namespace

CommandProcessor::CommandProcessor(const Hooks& hooks)
    : hooks_(hooks) {}

bool CommandProcessor::enabled() const {
    return (cp_ctrl_ & 0x1) && (q0_.control & 0x1);
}

bool CommandProcessor::busy() const {
    return enabled() && (q0_.head < q0_.tail
                         || cl_loaded_
                         || eng_state_ != EngState::Idle
                         || launch_state_ != LaunchState::Idle);
}

// ============================================================================
// MMIO surface
// ============================================================================

void CommandProcessor::mmio_write(uint32_t off, uint32_t value) {
    // Globals
    switch (off) {
        case 0x000: cp_ctrl_ = value; return;
        // CP_SATP — page-table root for the CP DMA's MMU.
        case 0x028: satp_ = (satp_ & 0xFFFFFFFF00000000ULL) |  uint64_t(value);         return;
        case 0x02C: satp_ = (satp_ & 0x00000000FFFFFFFFULL) | (uint64_t(value) << 32);  return;
        // STATUS / DEV_CAPS / CYCLE / GPU caps are RO; ignore writes.
        case 0x004: case 0x008: case 0x00C: case 0x010: case 0x014:
        case 0x018:
        case 0x01C:
        case 0x020:
        case 0x024:
        case 0x038:
          return;
        }
    // Queue 0 (offsets 0x100..0x12F)
    if (off >= 0x100 && off < 0x140) {
        switch (off - 0x100) {
            case 0x00: q0_.ring_base   = (q0_.ring_base & 0xFFFFFFFF00000000ULL) | uint64_t(value);            return;
            case 0x04: q0_.ring_base   = (q0_.ring_base & 0x00000000FFFFFFFFULL) | (uint64_t(value) << 32);   return;
            case 0x08: q0_.head_addr   = (q0_.head_addr & 0xFFFFFFFF00000000ULL) | uint64_t(value);           return;
            case 0x0C: q0_.head_addr   = (q0_.head_addr & 0x00000000FFFFFFFFULL) | (uint64_t(value) << 32);   return;
            case 0x10: q0_.cmpl_addr   = (q0_.cmpl_addr & 0xFFFFFFFF00000000ULL) | uint64_t(value);           return;
            case 0x14: q0_.cmpl_addr   = (q0_.cmpl_addr & 0x00000000FFFFFFFFULL) | (uint64_t(value) << 32);   return;
            case 0x18: q0_.ring_log2   = uint8_t(value & 0xFF);                                                 return;
            case 0x1C: q0_.control     = value;                                                                 return;
            case 0x20: q0_.tail_lo_staging = value;                                                             return;
            case 0x24: {
                // Atomic tail commit: writing the HI word completes the 64-bit update.
                q0_.tail = (uint64_t(value) << 32) | uint64_t(q0_.tail_lo_staging);
                return;
            }
            // SEQNUM / ERROR are RO; ignore.
            case 0x28: case 0x2C: return;
        }
    }
    // Unknown offset — silently ignored.
}

uint32_t CommandProcessor::mmio_read(uint32_t off) const {
    switch (off) {
        case 0x000: return cp_ctrl_;
        case 0x004: return uint32_t(busy() ? 1 : 0);    // CP_STATUS bit0
        case 0x008: {
            // CP_DEV_CAPS: {DISPLAY:1 @bit30 | DMA_LLC_CLIENT:1 @bit29 |
            // SUPPORTS_INDIRECT:1 @bit28 | MMU_FAULT_REPORT:1 @bit27 |
            // SUPPORTS_QMD:1 @bit26 | SUPPORTS_DRAW:1 @bit25 |
            // VM_ENABLED:1 @bit24 | AXI_TID_W:8 | RING_LOG2:8 | NUM_QUEUES:8}.
            // Defaults: TID=6, RING_LOG2=16, NUM_QUEUES=1. VM_ENABLED reflects
            // the build-config so the config-agnostic libvortex.so can
            // discover VM at open. SUPPORTS_DRAW / SUPPORTS_QMD = 1: this
            // (Emulation) CP decodes CMD_DRAW (OP_DRAW) and CMD_LAUNCH_QMD;
            // the RTL CP advertises 0 until its mirrors are synth-validated,
            // so the runtime falls back to plain ring commands there.
            uint32_t vm_enabled = 0;
#ifdef VX_CFG_VM_ENABLE
            vm_enabled = 1u << 24;
#endif
            const uint32_t supports_draw = 1u << 25;
            const uint32_t supports_qmd  = 1u << 26;
            const uint32_t fault_report  = hooks_.mmu_fault_report ? (1u << 27) : 0;
            const uint32_t supports_indirect = 1u << 28;
            const uint32_t llc_client    = hooks_.dma_llc_client ? (1u << 29) : 0;
            const uint32_t display       = hooks_.display ? (1u << 30) : 0;
            return display | llc_client | supports_indirect | supports_qmd | supports_draw | vm_enabled | fault_report
                 | (uint32_t(6) << 16) | (uint32_t(16) << 8) | uint32_t(1);
        }
        case 0x00C: return gpu_dev_caps_ext();
        case 0x010: return uint32_t(cycle_counter_ & 0xFFFFFFFF);
        case 0x014: return uint32_t(cycle_counter_ >> 32);
        case 0x018: return uint32_t(gpu_dev_caps() & 0xFFFFFFFF);
        case 0x01C: return uint32_t(gpu_dev_caps() >> 32);
        case 0x020: return uint32_t(gpu_isa_caps() & 0xFFFFFFFF);
        case 0x024: return uint32_t(gpu_isa_caps() >> 32);
        case 0x028: return uint32_t(satp_ & 0xFFFFFFFF);
        case 0x02C: return uint32_t(satp_ >> 32);
        case 0x038:
          return gpu_rf_caps();
        }
    if (off >= 0x100 && off < 0x140) {
        switch (off - 0x100) {
            case 0x00: return uint32_t(q0_.ring_base & 0xFFFFFFFF);
            case 0x04: return uint32_t(q0_.ring_base >> 32);
            case 0x08: return uint32_t(q0_.head_addr & 0xFFFFFFFF);
            case 0x0C: return uint32_t(q0_.head_addr >> 32);
            case 0x10: return uint32_t(q0_.cmpl_addr & 0xFFFFFFFF);
            case 0x14: return uint32_t(q0_.cmpl_addr >> 32);
            case 0x18: return uint32_t(q0_.ring_log2);
            case 0x1C: return q0_.control;
            case 0x20: return q0_.tail_lo_staging;
            case 0x24: return uint32_t(q0_.tail >> 32);
            case 0x28: return uint32_t(q0_.seqnum & 0xFFFFFFFF);
            case 0x2C: return q0_.error;
            case 0x30: return last_dcr_rsp_;  // last CMD_DCR_READ response
        }
    }
    return 0xDEADBEEF;
}

// ============================================================================
// VM — page-table walk (the CP DMA is an MMU-aware copy engine)
// ============================================================================

bool CommandProcessor::cp_paged(bool physical) const {
#ifdef VX_CFG_VM_ENABLE
    return !physical && satp_ != 0 && SATP_t(satp_).get_mode() != BARE;
#else
    (void)physical;
    return false;
#endif
}

bool CommandProcessor::cp_translate_page(uint64_t vaddr, bool physical, uint64_t* paddr) const {
    *paddr = vaddr;
#ifdef VX_CFG_VM_ENABLE
    if (!cp_paged(physical)) {
        return true;
    }
    SATP_t satp(satp_);
    // Sv32/Sv39 walk — mirrors VMManager::page_table_walk so the CP DMA and
    // the host driver resolve addresses identically.
    int i = VX_VM_PT_LEVEL - 1;
    vAddr_t va(vaddr);
    uint64_t cur_base_ppn = satp.get_base_ppn();
    for (;;) {
        uint64_t pte_addr  = cur_base_ppn * VX_VM_PT_SIZE
                           + va.vpn[i] * VX_VM_PTE_SIZE;
        uint64_t pte_bytes = 0;
        if (hooks_.dram_read) {
            hooks_.dram_read(pte_addr, &pte_bytes, VX_VM_PTE_SIZE);
        }
        PTE_t pte(pte_bytes);
        if (pte.v == 0) {
            return true;             // unmapped — pass through (defensive)
        }
        if (pte.r == 0 && pte.w == 0 && pte.x == 0) {
            if (--i < 0) {
                return true;         // no leaf — pass through
            }
            cur_base_ppn = pte.ppn;
            continue;
        }
        if ((pte.tlb_flags() >> VX_VM_PTE_SPARSE_BIT) & 1) {
            return false;            // null translation
        }
        cur_base_ppn = pte.ppn;      // leaf found at level i
        break;
    }
    // Reconstruct the physical address. For a leaf found at level i > 0 (a
    // mega/gigapage) the low VX_VM_PAGE_LOG2_SIZE + i*VPN_BITS address bits
    // are the offset *within* the superpage and must come from the VA, not
    // from the (superpage-aligned) leaf PPN. For a 4 KB leaf (i == 0) this
    // reduces to the ordinary ppn<<12 | page-offset.
    constexpr unsigned VPN_BITS = cp_clog2(VX_VM_PT_SIZE / VX_VM_PTE_SIZE);
    const uint64_t off_mask =
        (uint64_t(1) << (VX_VM_PAGE_LOG2_SIZE + i * VPN_BITS)) - 1;
    *paddr = ((cur_base_ppn << VX_VM_PAGE_LOG2_SIZE) & ~off_mask)
           | (vaddr & off_mask);
    return true;
#else
    (void)physical;
    return true;
#endif
}

void CommandProcessor::cp_dev_read(uint64_t vaddr, void* dst, uint64_t size) const {
    constexpr uint64_t PAGE = uint64_t(1) << VX_VM_PAGE_LOG2_SIZE;
    auto out = static_cast<uint8_t*>(dst);
    const bool paged = cp_paged(false);
    for (uint64_t done = 0; done < size; ) {
        uint64_t n = size - done;
        if (paged) {
            n = std::min(n, PAGE - ((vaddr + done) & (PAGE - 1)));
        }
        uint64_t pa = 0;
        if (cp_translate_page(vaddr + done, false, &pa)) {
            hooks_.dram_read(pa, out + done, n);
        } else {
            std::fill(out + done, out + done + n, 0);
        }
        done += n;
    }
}

void CommandProcessor::cp_mem_copy(uint64_t dst, bool dst_dev, uint64_t src, bool src_dev,
                                   uint64_t size, bool physical) {
    constexpr uint64_t CHUNK = 64 * 1024;
    constexpr uint64_t PAGE = uint64_t(1) << VX_VM_PAGE_LOG2_SIZE;
    std::vector<uint8_t> buf(std::size_t(size < CHUNK ? size : CHUNK));
    const bool paged = cp_paged(physical);
    const bool no_alloc = hooks_.dma_no_alloc_min != 0 && size >= hooks_.dma_no_alloc_min;
    for (uint64_t done = 0; done < size; ) {
        uint64_t n = std::min(size - done, CHUNK);
        uint64_t dpa = dst + done;
        uint64_t spa = src + done;
        bool dst_bound = true;
        bool src_bound = true;
        // A translated operand is contiguous only to the end of its page.
        if (dst_dev) {
            dst_bound = cp_translate_page(dst + done, physical, &dpa);
            if (paged) {
                n = std::min(n, PAGE - ((dst + done) & (PAGE - 1)));
            }
        }
        if (src_dev) {
            src_bound = cp_translate_page(src + done, physical, &spa);
            if (paged) {
                n = std::min(n, PAGE - ((src + done) & (PAGE - 1)));
            }
        }
        if (!src_dev) {
            this->host_read_(spa, buf.data(), n);
        } else if (src_bound) {
            hooks_.dram_read(spa, buf.data(), n);
        } else {
            std::fill(buf.begin(), buf.begin() + n, 0);
        }
        if (!dst_dev) {
            this->host_write_(dpa, buf.data(), n);
        } else if (dst_bound) {
            if (hooks_.dma_write) {
                hooks_.dma_write(dpa, buf.data(), n, no_alloc);
            } else {
                hooks_.dram_write(dpa, buf.data(), n);
            }
        }
        done += n;
    }
}

// ============================================================================
// Fetch + unpack
// ============================================================================

void CommandProcessor::fetch_if_needed() {
    if (cl_loaded_) return;
    if (q0_.head >= q0_.tail) return;
    const uint64_t mask = (uint64_t(1) << q0_.ring_log2) - 1;
    const uint64_t off  = q0_.head & mask;
    if (!hooks_.host_read && !hooks_.dram_read) return;
    this->host_read_(q0_.ring_base + off, cl_buf_.data(), CL_BYTES);
    cl_loaded_   = true;
    cl_cmd_slot_ = 0;
    unpack_cl();
}

void CommandProcessor::host_read_(uint64_t addr, void* dst, std::size_t bytes) {
    if (hooks_.host_read) {
        hooks_.host_read(addr, dst, bytes);
    } else {
        hooks_.dram_read(addr, dst, bytes);
    }
}

void CommandProcessor::host_write_(uint64_t addr, const void* src, std::size_t bytes) {
    if (hooks_.host_write) {
        hooks_.host_write(addr, src, bytes);
    } else {
        hooks_.dram_write(addr, src, bytes);
    }
}

int CommandProcessor::decode_cmd(int off, Cmd& out) {
    return decode_cmd_bytes(cl_buf_.data(), int(CL_BYTES), off, out);
}

int CommandProcessor::decode_cmd_bytes(const uint8_t* buf, int len,
                                       int off, Cmd& out) {
    auto rd8 = [&](int o) -> uint8_t {
        return (o >= 0 && o < len) ? buf[o] : 0;
    };
    auto rd64 = [&](int o) -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i)
            v |= uint64_t(rd8(o + i)) << (8 * i);
        return v;
    };
    out.opcode   = rd8(off + 0);
    out.flags    = rd8(off + 1);
    out.reserved = uint16_t(rd8(off + 2)) | (uint16_t(rd8(off + 3)) << 8);
    out.arg0     = rd64(off + 4);
    out.arg1     = rd64(off + 12);
    out.arg2     = rd64(off + 20);
    // Command size in bytes by opcode.
    switch (out.opcode) {
        case OP_NOP:        return 4;
        case OP_LAUNCH:     return 12;
        case OP_LAUNCH_QMD: return 12;   // arg0 = QMD descriptor address
        case OP_DRAW:       return 12;   // arg0 = draw descriptor address
        case OP_LAUNCH_INDIRECT: return 12;  // arg0 = indirect launch descriptor address
        case OP_FENCE:      return 8;
        case OP_CACHE_FLUSH: return 12;
        case OP_DCR_WRITE:  return 20;
        case OP_DCR_READ:   return 20;
        case OP_EVENT_SIG:  return 20;
        case OP_EVENT_WAIT: return 28;
        case OP_MEM_WRITE:
        case OP_MEM_READ:
        case OP_MEM_COPY:   return 28;
        default:            return 4;
    }
}

void CommandProcessor::unpack_cl() {
    cl_cmd_count_ = 0;
    cl_cmd_slot_  = 0;
    int offset = 0;
    for (int slot = 0; slot < MAX_CMDS_PER_CL; ++slot) {
        if (offset + 4 > int(CL_BYTES)) break;
        const uint8_t opcode = cl_buf_[offset];
        const uint8_t flags  = cl_buf_[offset + 1];
        // Zero header = padding sentinel; stop.
        if (opcode == 0 && flags == 0) break;
        Cmd c;
        const int sz = decode_cmd(offset, c);
        if (offset + sz > int(CL_BYTES)) break;
        ++cl_cmd_count_;
        offset += sz;
    }
}

// ============================================================================
// Engine FSM
// ============================================================================

void CommandProcessor::publish_completion() {
    if ((!hooks_.host_write && !hooks_.dram_write) || q0_.cmpl_addr == 0) return;
    uint64_t seq = q0_.seqnum;
    this->host_write_(q0_.cmpl_addr, &seq, sizeof(seq));
}

// wait_op_e encoded in arg2[1:0].
bool CommandProcessor::event_wait_satisfied_() {
    if (!hooks_.dram_read) return true;   // no DRAM hook -> retire as NOP
    uint64_t cur = 0;
    hooks_.dram_read(cur_cmd_.arg0, &cur, sizeof(cur));
    const uint64_t target = cur_cmd_.arg1;
    const uint32_t op = uint32_t(cur_cmd_.arg2) & 0x3;
    switch (op) {
        case 0: return cur == target;   // WAIT_OP_EQ
        case 1: return cur >= target;   // WAIT_OP_GE
        case 2: return cur >  target;   // WAIT_OP_GT
        case 3: return cur != target;   // WAIT_OP_NE
        default: return true;
    }
}

// CMD_LAUNCH_QMD: read the KMU descriptor from device memory and replay it
// through the DCR-write hook. The descriptor is a {uint32 count, uint32
// reserved, then count × (uint32 dcr_addr, uint32 value)} list the host staged
// before submit (like a kernel-args blob). cp_translate matches the address the host's CMD_MEM_WRITE
// staged it at (VM walk when active, passthrough otherwise).
bool CommandProcessor::apply_qmd_(uint64_t qmd_addr) {
    if (qmd_addr % CP_LAUNCH_DESC_ALIGN != 0) {
        q0_.error |= CP_Q_ERROR_DESC_ALIGN;
        return false;
    }
    if (!hooks_.dram_read || !hooks_.vortex_dcr_write) {
        return true;
    }
    uint64_t addr = qmd_addr;
    uint32_t count = 0;
    cp_dev_read(addr, &count, sizeof(count));
    addr += CP_QMD_PAIRS_OFFSET;
    if (count > CP_LAUNCH_MAX_PAIRS) {
        count = CP_LAUNCH_MAX_PAIRS;   // backstop against a corrupt count
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pair[2] = {0, 0};          // {dcr_addr, value}
        cp_dev_read(addr, pair, sizeof(pair));
        addr += sizeof(pair);
        hooks_.vortex_dcr_write(pair[0] & 0xFFF, pair[1]);  // VX_DCR_ADDR_BITS=12
    }
    return true;
}

uint32_t CommandProcessor::read_dev32_(uint64_t vaddr) const {
    uint32_t v = 0;
    cp_dev_read(vaddr, &v, sizeof(v));
    return v;
}

CommandProcessor::IldAction CommandProcessor::apply_ild_(uint64_t ild_addr,
                                                         uint32_t* skip_n) {
    *skip_n = 0;
    if (ild_addr % CP_LAUNCH_DESC_ALIGN != 0) {
        q0_.error |= CP_Q_ERROR_DESC_ALIGN;
        return IldAction::Retire;
    }
    if (!hooks_.dram_read || !hooks_.vortex_dcr_write) {
        return IldAction::Retire;
    }
#ifndef NDEBUG
    if (unflushed_launch_) {
        std::fprintf(stderr, "[VXCP] Warning: indirect launch reads memory with "
                             "no cache flush since the previous launch\n");
    }
#endif
    cp_ild_header_t hdr;
    const uint64_t base = ild_addr;
    cp_dev_read(base, &hdr, sizeof(hdr));

    bool exec = true;
    if (hdr.ctl & CP_ILD_HAS_PRED) {
        const uint32_t p = read_dev32_(hdr.pred_addr);
        exec = (p > hdr.pred_ref) != ((hdr.ctl & CP_ILD_PRED_INV) != 0);
#ifdef VX_DBG_CP_ILD_FAULT
        exec = !exec;   // known-bad control (see below): the predicate inverted
#endif
    }
    uint32_t grid[3] = {1, 1, 1};
    const bool has_record = (hdr.ctl & CP_ILD_HAS_RECORD) != 0;
    if (exec && has_record) {
        for (int d = 0; d < 3; ++d) {
            const uint32_t sel = cp_ild_sel(hdr.ctl, d);
            uint64_t v = (sel == CP_ILD_SEL_ONE)
                       ? 1 : read_dev32_(hdr.record_addr + 4 * uint64_t(sel));
            if (d == 0) {
                v = (v > hdr.x_bias) ? (v - hdr.x_bias) : 0;
                if (hdr.x_div > 1) {
                    v /= hdr.x_div;
                }
            }
            const uint32_t sh = cp_ild_shift(hdr.ctl, d);
            grid[d] = uint32_t((v + (uint64_t(1) << sh) - 1) >> sh);
#ifdef VX_DBG_CP_ILD_FAULT
            // Known-bad control for CI negative cases: the record's x is
            // ignored -- every record-sized launch runs one workgroup wide, a
            // zero-sized one included -- and the predicate above is inverted.
            if (d == 0) {
                grid[d] = 1;
            }
#endif
            if (grid[d] == 0) {
                exec = false;
            }
        }
    }
    if (!exec) {
        *skip_n = hdr.skip_n;
        return IldAction::Skip;
    }
    if (hdr.ctl & CP_ILD_NO_LAUNCH) {
        return IldAction::Retire;
    }
    uint32_t count = hdr.qmd_count;
    if (count > CP_LAUNCH_MAX_PAIRS) {
        count = CP_LAUNCH_MAX_PAIRS;
    }
    uint64_t addr = base + CP_ILD_HEADER_BYTES;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pair[2] = {0, 0};   // {dcr_addr, value}
        cp_dev_read(addr, pair, sizeof(pair));
        addr += sizeof(pair);
        const uint32_t dcr = pair[0] & 0xFFF;
        uint32_t value = pair[1];
        if (has_record && dcr >= VX_DCR_KMU_GRID_DIM_X && dcr <= VX_DCR_KMU_GRID_DIM_Z) {
            value = grid[dcr - VX_DCR_KMU_GRID_DIM_X];
        }
        hooks_.vortex_dcr_write(dcr, value);
    }
    return IldAction::Launch;
}

// One DCR write to VX_DCR_BASE_CACHE_FLUSH reaches every core and starts its
// flush, so the cores flush concurrently and share one walk of the shared
// caches; the per-core reads, answered once that core's flush completes, are
// serial because the DCR response bus cannot carry two responses at once.
// A cache flush always writes back and invalidates; the command's fence
// operation sets only its scope.
void CommandProcessor::flush_cores_(uint32_t num_cores, uint8_t flags) {
    if (num_cores == 0 || !hooks_.vortex_dcr_read) {
        return;
    }
    uint32_t op = (flags >> VX_CP_FLUSH_OP_SHIFT) & ((1u << VX_FENCE_OP_BITS) - 1);
    assert((op | VX_FENCE_SYS) == (VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS));
    bool sys = (op & VX_FENCE_SYS) != 0;
    if (hooks_.vortex_dcr_write) {
        hooks_.vortex_dcr_write(VX_DCR_BASE_CACHE_FLUSH,
                                VX_FENCE_ACQ | VX_FENCE_REL | (sys ? VX_FENCE_SYS : 0));
    }
    for (uint32_t cid = 0; cid < num_cores; ++cid) {
        (void)hooks_.vortex_dcr_read(VX_DCR_BASE_CACHE_FLUSH, cid);
    }
    if (sys && hooks_.vortex_drain) {
        hooks_.vortex_drain();
    }
}

// Execute one draw-bundle step. Inline ops (DCR_WRITE/DCR_READ/CACHE_FLUSH)
// complete immediately and return false; a launch step (LAUNCH/LAUNCH_QMD)
// kicks the launch sub-FSM and returns true so the caller waits for the drain
// (the inter-stage barrier). Mirrors the per-opcode logic of the ring Bid path.
bool CommandProcessor::exec_inline_cmd_(const Cmd& c) {
    switch (c.opcode) {
        case OP_LAUNCH:
        case OP_LAUNCH_QMD:
            if (c.opcode == OP_LAUNCH_QMD && !apply_qmd_(c.arg0)) {
                return false;
            }
            launch_state_ = LaunchState::PulseStart;
            return true;
        case OP_DCR_WRITE:
            if (hooks_.vortex_dcr_write)
                hooks_.vortex_dcr_write(uint32_t(c.arg0 & 0xFFF),
                                        uint32_t(c.arg1 & 0xFFFFFFFF));
            return false;
        case OP_DCR_READ:
            if (hooks_.vortex_dcr_read)
                last_dcr_rsp_ = hooks_.vortex_dcr_read(
                    uint32_t(c.arg0 & 0xFFF), uint32_t(c.arg1 & 0xFFFFFFFF));
            return false;
        case OP_CACHE_FLUSH:
            this->flush_cores_(uint32_t(c.arg0 & 0xFFFFFFFF), c.flags);
            unflushed_launch_ = false;
            return false;
        default:
            // NOP / FENCE / unknown step — no-op (draws don't use MEM_*/EVENT_*).
            return false;
    }
}

// Read draw_step_'s 28-byte cmd record from the descriptor into draw_cmd_.
void CommandProcessor::draw_load_step_() {
    draw_cmd_ = Cmd{};
    if (!hooks_.dram_read) return;
    uint8_t buf[DRAW_STEP_BYTES] = {0};
    const uint64_t at = draw_addr_ + 4
                      + uint64_t(draw_step_) * DRAW_STEP_BYTES;
    cp_dev_read(at, buf, DRAW_STEP_BYTES);
    decode_cmd_bytes(buf, DRAW_STEP_BYTES, 0, draw_cmd_);
}

void CommandProcessor::tick_launch() {
    switch (launch_state_) {
        case LaunchState::Idle:        return;
        case LaunchState::PulseStart:
            if (hooks_.vortex_start) hooks_.vortex_start();
            // A backend busy from its start may be done by the next tick.
            launch_state_ = hooks_.busy_from_start ? LaunchState::WaitDrain
                                                   : LaunchState::WaitBusy;
            return;
        case LaunchState::WaitBusy:
            // Wait for Vortex to actually start.
            if (hooks_.vortex_busy && hooks_.vortex_busy())
                launch_state_ = LaunchState::WaitDrain;
            return;
        case LaunchState::WaitDrain:
            if (!hooks_.vortex_busy || !hooks_.vortex_busy()) {
                launch_state_ = LaunchState::Idle;
                unflushed_launch_ = true;
            }
            return;
    }
}

void CommandProcessor::tick_engine() {
    // Decode a single cmd at the current slot and walk it through the FSM.
    auto load_next_cmd = [this]() -> bool {
        if (!cl_loaded_) return false;
        if (cl_cmd_slot_ >= cl_cmd_count_) {
            // All commands in this CL consumed (or it was pure padding);
            // advance head and drop the CL.
            q0_.head   += CL_BYTES;
            cl_loaded_ = false;
            return false;
        }
        int off = 0;
        for (int s = 0; s < cl_cmd_slot_; ++s) {
            Cmd skip;
            off += decode_cmd(off, skip);
        }
        decode_cmd(off, cur_cmd_);
        cur_is_launch_ = (cur_cmd_.opcode == OP_LAUNCH ||
                          cur_cmd_.opcode == OP_LAUNCH_QMD ||
                          cur_cmd_.opcode == OP_LAUNCH_INDIRECT);
        switch (cur_cmd_.opcode) {
            case OP_NOP: case OP_FENCE:
                // No resource bid for these opcodes; retire as NOP.
                cur_is_no_resource_ = true;
                break;
            default:
                // LAUNCH, DCR_*, MEM_*, EVENT_SIG, EVENT_WAIT all bid a
                // resource.
                cur_is_no_resource_ = false;
                break;
        }
        return true;
    };

    switch (eng_state_) {
        case EngState::Idle:
            fetch_if_needed();
            if (load_next_cmd())
                eng_state_ = EngState::Decode;
            return;

        case EngState::Decode:
            if (skip_cnt_ != 0) {
                --skip_cnt_;
                eng_state_ = EngState::Retire;
            } else if (cur_is_no_resource_) {
                eng_state_ = EngState::Retire;
            } else {
                eng_state_ = EngState::Bid;
            }
            return;

        case EngState::Bid:
            // Dispatch to the resource. Single-queue means we always win
            // the arbiter, so transition immediately to WaitDone.
            if (cur_cmd_.opcode == OP_LAUNCH_INDIRECT) {
                uint32_t skip_n = 0;
                switch (apply_ild_(cur_cmd_.arg0, &skip_n)) {
                case IldAction::Launch:
                    launch_state_ = LaunchState::PulseStart;
                    eng_state_    = EngState::WaitDone;
                    break;
                case IldAction::Skip:
                    skip_cnt_  = skip_n;
                    eng_state_ = EngState::Retire;
                    break;
                case IldAction::Retire:
                    eng_state_ = EngState::Retire;
                    break;
                }
            } else if (cur_is_launch_) {
                // QMD launch: the KMU descriptor lives in memory as a
                // {count, (dcr_addr,value)...} list (NVIDIA QMD model). Apply
                // it through the DCR-write hook, then pulse start exactly like
                // a plain CMD_LAUNCH — collapsing ~18 ring DCR writes to one.
                if (cur_cmd_.opcode == OP_LAUNCH_QMD && !apply_qmd_(cur_cmd_.arg0)) {
                    eng_state_ = EngState::Retire;
                } else {
                    launch_state_ = LaunchState::PulseStart;
                    eng_state_    = EngState::WaitDone;
                }
            } else if (cur_cmd_.opcode == OP_DRAW) {
                // Device-orchestrated draw: arg0 → resident draw descriptor
                // {uint32 num_steps, steps[28 B]...}. Walk the embedded command
                // bundle (DrawStep), retiring the one OP_DRAW when drained.
                draw_addr_ = cur_cmd_.arg0;
                draw_num_steps_ = 0;
                if (hooks_.dram_read) {
                    cp_dev_read(draw_addr_, &draw_num_steps_,
                                sizeof(draw_num_steps_));
                }
                draw_step_ = 0;
                eng_state_ = EngState::DrawStep;
            } else if (cur_cmd_.opcode == OP_DCR_WRITE) {
                // Issue the DCR write through the hook and retire immediately.
                if (hooks_.vortex_dcr_write) {
                    uint32_t addr = uint32_t(cur_cmd_.arg0 & 0xFFF); // VX_DCR_ADDR_BITS=12
                    uint32_t val  = uint32_t(cur_cmd_.arg1 & 0xFFFFFFFF);
                    hooks_.vortex_dcr_write(addr, val);
                }
                eng_state_ = EngState::Retire;
            } else if (cur_cmd_.opcode == OP_DCR_READ) {
                // Issue the DCR read; latch the response into the regfile
                // slot so the host can grab it after polling Q_SEQNUM.
                if (hooks_.vortex_dcr_read) {
                    uint32_t addr = uint32_t(cur_cmd_.arg0 & 0xFFF);
                    uint32_t tag  = uint32_t(cur_cmd_.arg1 & 0xFFFFFFFF);
                    last_dcr_rsp_ = hooks_.vortex_dcr_read(addr, tag);
                }
                eng_state_ = EngState::Retire;
            } else if (cur_cmd_.opcode == OP_CACHE_FLUSH) {
                // arg0 carries num_cores.
                this->flush_cores_(uint32_t(cur_cmd_.arg0 & 0xFFFFFFFF), cur_cmd_.flags);
                unflushed_launch_ = false;
                eng_state_ = EngState::Retire;
            } else if (cur_cmd_.opcode == OP_EVENT_SIG) {
                // CMD_EVENT_SIGNAL: write arg1 (8-byte value) to arg0
                // (device counter slot).
                if (hooks_.dram_write) {
                    uint64_t v = cur_cmd_.arg1;
                    hooks_.dram_write(cur_cmd_.arg0, &v, sizeof(v));
                }
                eng_state_ = EngState::Retire;
            } else if (cur_cmd_.opcode == OP_EVENT_WAIT) {
                // CMD_EVENT_WAIT: poll arg0 until it satisfies the wait_op
                // (arg2[1:0]) comparison against arg1; retry each tick.
                if (event_wait_satisfied_()) {
                    eng_state_ = EngState::Retire;
                } else {
                    // Spin in Bid (no state change); re-checked each tick.
                }
            } else if (cur_cmd_.opcode == OP_MEM_WRITE ||
                       cur_cmd_.opcode == OP_MEM_READ  ||
                       cur_cmd_.opcode == OP_MEM_COPY) {
                // CMD_MEM_*: copy arg2 bytes from src (arg1) to dst (arg0).
                // The opcode names each operand's memory: MEM_WRITE reads
                // host memory and writes device memory, MEM_READ the
                // reverse, MEM_COPY is device to device. The CP DMA is an
                // MMU-aware copy engine: a device-side operand is a virtual
                // address, translated here by a page-table walk, page by
                // page; host-side operands and physical-flagged commands
                // pass through untranslated.
                if (hooks_.dram_read && hooks_.dram_write
                 && cur_cmd_.arg2 != 0) {
                    const bool physical =
                        (cur_cmd_.flags & MEM_FLAG_PHYSICAL) != 0;
                    cp_mem_copy(cur_cmd_.arg0, cur_cmd_.opcode != OP_MEM_READ,
                                cur_cmd_.arg1, cur_cmd_.opcode != OP_MEM_WRITE,
                                cur_cmd_.arg2, physical);
                }
                eng_state_ = EngState::Retire;
            } else {
                // Unknown opcode — retire as NOP.
                eng_state_ = EngState::Retire;
            }
            return;

        case EngState::WaitDone:
            // For LAUNCH: wait until the launch FSM is back in Idle.
            if (cur_is_launch_ && launch_state_ != LaunchState::Idle)
                return;
            eng_state_ = EngState::Retire;
            return;

        case EngState::DrawStep:
            // Walk the draw descriptor one step per tick. Inline ops apply now;
            // a launch step transitions to DrawLaunchWait until its kernel
            // drains (the inter-stage barrier).
            if (draw_step_ >= draw_num_steps_) {
                eng_state_ = EngState::Retire;
                return;
            }
            draw_load_step_();
            if (draw_cmd_.opcode == OP_LAUNCH_INDIRECT) {
                uint32_t skip_n = 0;
                switch (apply_ild_(draw_cmd_.arg0, &skip_n)) {
                case IldAction::Launch:
                    launch_state_ = LaunchState::PulseStart;
                    eng_state_    = EngState::DrawLaunchWait;
                    break;
                case IldAction::Skip:
                    draw_step_ += 1 + skip_n;
                    break;
                case IldAction::Retire:
                    ++draw_step_;
                    break;
                }
            } else if (exec_inline_cmd_(draw_cmd_)) {
                eng_state_ = EngState::DrawLaunchWait;
            } else {
                ++draw_step_;
            }
            return;

        case EngState::DrawLaunchWait:
            // tick_launch advances launch_state_; resume the walk on drain.
            if (launch_state_ != LaunchState::Idle)
                return;
            ++draw_step_;
            eng_state_ = EngState::DrawStep;
            return;

        case EngState::Retire:
            q0_.seqnum += 1;
            publish_completion();
            ++cl_cmd_slot_;
            eng_state_ = EngState::Idle;
            return;
    }
}

void CommandProcessor::tick() {
    ++cycle_counter_;
    if (!enabled()) return;
    tick_engine();
    tick_launch();
}

} // namespace vortex
