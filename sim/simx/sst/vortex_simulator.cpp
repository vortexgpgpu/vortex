#include "vortex_simulator.h"
#include <iostream>
#include <string>
#include <util.h>
#include <VX_config.h>
#include <VX_types.h>
#include "memory.h"
#include <sst/core/interfaces/stdMem.h>

namespace vortex {

VortexSimulator::VortexSimulator()
: ram_(0, VX_VM_PAGE_SIZE)
, proc_(std::make_unique<Processor>())
, halted_(true) {}

bool VortexSimulator::init(const std::string& kernelPath) {
    proc_->attach_ram(&ram_);

    // Prime KMU DCRs the same way main.cpp does — the KMU needs the
    // startup address and a 1×1×1 grid/block to launch a single CTA.
    const uint64_t startup_addr = 0x80000000;  // flat-image (vxbin/bin/hex) load address; the ELF path uses img.entry
    proc_->dcr_write(VX_DCR_KMU_STARTUP_ADDR0, startup_addr & 0xffffffff);
#if (VX_CFG_XLEN == 64)
    proc_->dcr_write(VX_DCR_KMU_STARTUP_ADDR1, startup_addr >> 32);
#endif
    proc_->dcr_write(VX_DCR_KMU_STARTUP_ARG0, 0);
    proc_->dcr_write(VX_DCR_KMU_STARTUP_ARG1, 0);
    proc_->dcr_write(VX_DCR_KMU_GRID_DIM_X,   1);
    proc_->dcr_write(VX_DCR_KMU_GRID_DIM_Y,   1);
    proc_->dcr_write(VX_DCR_KMU_GRID_DIM_Z,   1);
    proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_X,  1);
    proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_Y,  1);
    proc_->dcr_write(VX_DCR_KMU_BLOCK_DIM_Z,  1);
    proc_->dcr_write(VX_DCR_KMU_LMEM_SIZE,    0);
    proc_->dcr_write(VX_DCR_KMU_BLOCK_SIZE,   1);
    proc_->dcr_write(VX_DCR_KMU_WARP_STEP_X,  VX_CFG_NUM_THREADS);
    proc_->dcr_write(VX_DCR_KMU_WARP_STEP_Y,  0);
    proc_->dcr_write(VX_DCR_KMU_WARP_STEP_Z,  0);

    {
      std::string program_ext(fileExtension(kernelPath.c_str()));
      if (program_ext == "vxbin") {
        std::cout << "vortex_simulator: Loading vxbin image: " << kernelPath << std::endl;
        const uint64_t tls = ram_.loadVxImage(kernelPath.c_str(), uint64_t(VX_CFG_NUM_CLUSTERS) * VX_CFG_NUM_CORES * VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS, VX_CFG_NUM_THREADS);
        proc_->dcr_write(VX_DCR_BASE_TLS_LO, uint32_t(tls));
        proc_->dcr_write(VX_DCR_BASE_TLS_HI, uint32_t(tls >> 32));
      } else if (program_ext == "bin") {
        std::cout << "vortex_simulator: Loading binary image: " << kernelPath << std::endl;
        ram_.loadBinImage(kernelPath.c_str(), startup_addr);
      } else if (program_ext == "hex") {
        std::cout << "vortex_simulator: Loading hex image: " << kernelPath << std::endl;
        ram_.loadHexImage(kernelPath.c_str());
      } else {
        std::cerr << "Error: only *.vxbin, *.bin or *.hex images supported." << std::endl;
        return false;
      }
    }

    halted_ = false;
    return true;
}

bool VortexSimulator::cycle() {
    if (halted_) return false;
    bool running = proc_->cycle();
    halted_ = !running;
    return running;
}

bool VortexSimulator::isHalted() const {
    return halted_;
}

void VortexSimulator::set_sst_mem_iface(SST::Interfaces::StandardMem* iface) {
    if (iface == nullptr) {
        proc_->set_mem_telemetry_hook(nullptr);
        return;
    }
    // Forward each MemReq to SST memHierarchy for timing observability.
    // The local RAM owns the data; SST responses are not used for MemRsp.
    proc_->set_mem_telemetry_hook([iface](const MemReq& req) {
        using SST::Interfaces::StandardMem;
        StandardMem::Request* sst_req;
        const uint64_t size = VX_CFG_MEM_BLOCK_SIZE;
        const uint64_t addr = req.addr & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1);
        if (req.is_write()) {
            std::vector<uint8_t> data(size, 0);
            if (req.data) {
                for (uint32_t b = 0; b < size; ++b) {
                    if (req.byteen & (1ull << b)) data[b] = (*req.data)[b];
                }
            }
            sst_req = new StandardMem::Write(addr, size, std::move(data));
        } else {
            sst_req = new StandardMem::Read(addr, size);
        }
        iface->send(sst_req);
    });
}

} // namespace vortex
