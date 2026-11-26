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

// Display engine API: modeset, queue-ordered present, status. The engine is
// programmed entirely through its DCRs, so every call here is CP traffic.

#include "vortex2_internal.h"
#include <VX_types.h>

#include <cstring>

namespace vx {

namespace {

constexpr uint32_t DISP_CTRL_ENABLE      = 1u << 0;
constexpr uint32_t DISP_CTRL_FMT_SHIFT   = 1;
constexpr uint32_t DISP_CTRL_HSYNC_HIGH  = 1u << 3;
constexpr uint32_t DISP_CTRL_VSYNC_HIGH  = 1u << 4;

bool mode_valid(const vx_display_mode_t& m) {
    // A frame needs at least one blanking line: vblank is its first.
    return m.hdisplay > 0 && m.hdisplay <= m.hsync_start && m.hsync_start <= m.hsync_end
        && m.hsync_end <= m.htotal && m.htotal <= 0xFFFF
        && m.vdisplay > 0 && m.vdisplay <= m.vsync_start && m.vsync_start <= m.vsync_end
        && m.vsync_end <= m.vtotal && m.vdisplay < m.vtotal && m.vtotal <= 0xFFFF;
}

uint32_t pack16(uint32_t lo, uint32_t hi) {
    return (lo & 0xFFFF) | (hi << 16);
}

} // namespace

vx_result_t Queue::enqueue_display_mode(const vx_display_mode_t* mode,
                                        vx_display_format_e format,
                                        uint32_t nw, const vx_event_h* w,
                                        vx_event_h* out) {
    if (!device_->display_supported()) {
        return VX_ERR_NOT_SUPPORTED;
    }
    if (mode != nullptr && !mode_valid(*mode)) {
        return VX_ERR_INVALID_VALUE;
    }
    if (format != VX_DISPLAY_FORMAT_XRGB8888 && format != VX_DISPLAY_FORMAT_RGB565) {
        return VX_ERR_INVALID_VALUE;
    }
    const bool on = (mode != nullptr);
    const vx_display_mode_t m = on ? *mode : vx_display_mode_t{};
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, on, m, format](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        std::lock_guard<std::mutex> g(enqueue_mu_);
        // A modeset disables the output, programs the timing, then enables it.
        device_->cp_batch_begin();
        auto r = device_->cp_submit_dcr_write(VX_DCR_DISP_CTRL, 0);
        if (on) {
            const uint32_t ctrl = DISP_CTRL_ENABLE
                                | (uint32_t(format) << DISP_CTRL_FMT_SHIFT)
                                | ((m.flags & VX_DISPLAY_FLAG_HSYNC_HIGH) ? DISP_CTRL_HSYNC_HIGH : 0)
                                | ((m.flags & VX_DISPLAY_FLAG_VSYNC_HIGH) ? DISP_CTRL_VSYNC_HIGH : 0);
            const uint32_t regs[][2] = {
                {VX_DCR_DISP_HTIMING0, pack16(m.hdisplay, m.htotal)},
                {VX_DCR_DISP_HTIMING1, pack16(m.hsync_start, m.hsync_end)},
                {VX_DCR_DISP_VTIMING0, pack16(m.vdisplay, m.vtotal)},
                {VX_DCR_DISP_VTIMING1, pack16(m.vsync_start, m.vsync_end)},
                {VX_DCR_DISP_CTRL,     ctrl},
            };
            for (auto& reg : regs) {
                if (r != VX_SUCCESS) {
                    break;
                }
                r = device_->cp_submit_dcr_write(reg[0], reg[1]);
            }
        }
        auto r2 = device_->cp_batch_end();
        *e = now_ns();
        return (r != VX_SUCCESS) ? r : r2;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

vx_result_t Queue::enqueue_present(Buffer* buf, uint64_t offset, uint32_t pitch,
                                   const Device::CpWait* wait,
                                   uint32_t nw, const vx_event_h* w,
                                   vx_event_h* out) {
    if (!device_->display_supported()) {
        return VX_ERR_NOT_SUPPORTED;
    }
    if (!buf || (offset % 64) != 0 || pitch == 0 || (pitch % 64) != 0
     || offset >= buf->size()) {
        return VX_ERR_INVALID_VALUE;
    }
    const uint64_t addr = buf->dev_address() + offset;
    const bool has_wait = (wait != nullptr);
    const Device::CpWait wait_copy = has_wait ? *wait : Device::CpWait{};
    buf->retain();
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, buf, addr, pitch, has_wait, wait_copy](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        std::lock_guard<std::mutex> g(enqueue_mu_);
        auto r = device_->cp_submit_present(addr, pitch, has_wait ? &wait_copy : nullptr);
        *e = now_ns();
        buf->release();
        return r;
    };
    auto rc = this->enqueue(std::move(cmd), nw, w, out);
    if (rc != VX_SUCCESS) {
        buf->release();
    }
    return rc;
}

vx_result_t Queue::enqueue_event_wait(const Device::CpWait& wait,
                                      uint32_t nw, const vx_event_h* w,
                                      vx_event_h* out) {
    Command cmd;
    cmd.queued_ns = now_ns();
    cmd.work = [this, wait](uint64_t* s, uint64_t* e) {
        *s = now_ns();
        std::lock_guard<std::mutex> g(enqueue_mu_);
        auto r = device_->cp_submit_event_wait(wait);
        *e = now_ns();
        return r;
    };
    return this->enqueue(std::move(cmd), nw, w, out);
}

} // namespace vx

using namespace vx;

extern "C" vx_result_t vx_display_set_mode(vx_queue_h q,
                                           const vx_display_mode_t* mode,
                                           vx_display_format_e format,
                                           uint32_t nw, const vx_event_h* w,
                                           vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q) {
        return VX_ERR_INVALID_HANDLE;
    }
    return to_queue(q)->enqueue_display_mode(mode, format, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_enqueue_present(vx_queue_h q,
                                          vx_buffer_h buf, uint64_t offset,
                                          uint32_t pitch,
                                          uint32_t nw, const vx_event_h* w,
                                          vx_event_h* out) {
    VX_C_ENTRY_TRY
    if (!q || !buf) {
        return VX_ERR_INVALID_HANDLE;
    }
    return to_queue(q)->enqueue_present(to_buffer(buf), offset, pitch, nullptr, nw, w, out);
    VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_display_get_status(vx_queue_h q, vx_display_status_t* out) {
    VX_C_ENTRY_TRY
    if (!q) {
        return VX_ERR_INVALID_HANDLE;
    }
    if (!out) {
        return VX_ERR_INVALID_VALUE;
    }
    const uint32_t addrs[] = {
        VX_DCR_DISP_FRAME_COUNT, VX_DCR_DISP_ACTIVE_ADDR0, VX_DCR_DISP_ACTIVE_ADDR1,
        VX_DCR_DISP_CRC, VX_DCR_DISP_UNDERFLOW,
    };
    constexpr uint32_t N = sizeof(addrs) / sizeof(addrs[0]);
    uint32_t values[N] = {};
    auto queue = to_queue(q);
    vx_event_h last = nullptr;
    for (uint32_t i = 0; i < N; ++i) {
        vx_event_h ev = nullptr;
        auto r = queue->enqueue_dcr_read(addrs[i], &values[i], 0, nullptr, &ev);
        if (r != VX_SUCCESS) {
            if (last) {
                vx_event_release(last);
            }
            return r;
        }
        if (last) {
            vx_event_release(last);
        }
        last = ev;
    }
    auto r = vx_event_wait_value(last, 1, UINT64_MAX);
    vx_event_release(last);
    if (r != VX_SUCCESS) {
        return r;
    }
    out->frame_count = values[0];
    out->active_addr = (uint64_t(values[2]) << 32) | values[1];
    out->crc         = values[3];
    out->underflow   = values[4];
    return VX_SUCCESS;
    VX_C_ENTRY_CATCH
}

extern "C" uint32_t vx_display_crc(const void* pixels, uint32_t width,
                                   uint32_t height, uint32_t pitch,
                                   vx_display_format_e format) {
    auto crc_byte = [](uint32_t crc, uint8_t b) {
        crc ^= uint32_t(b) << 24;
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 0x80000000u) ? ((crc << 1) ^ 0x04C11DB7u) : (crc << 1);
        }
        return crc;
    };
    uint32_t crc = 0xFFFFFFFFu;
    auto base = static_cast<const uint8_t*>(pixels);
    for (uint32_t y = 0; y < height; ++y) {
        auto line = base + uint64_t(y) * pitch;
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t r, g, b;
            if (format == VX_DISPLAY_FORMAT_RGB565) {
                uint16_t p;
                std::memcpy(&p, line + 2 * x, 2);
                const uint8_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
                r = uint8_t((r5 << 3) | (r5 >> 2));
                g = uint8_t((g6 << 2) | (g6 >> 4));
                b = uint8_t((b5 << 3) | (b5 >> 2));
            } else {
                b = line[4 * x + 0];
                g = line[4 * x + 1];
                r = line[4 * x + 2];
            }
            crc = crc_byte(crc, r);
            crc = crc_byte(crc, g);
            crc = crc_byte(crc, b);
        }
    }
    return crc;
}

extern "C" vx_result_t vx_display_standard_mode(uint32_t width, uint32_t height,
                                                vx_display_mode_t* out) {
    if (!out) {
        return VX_ERR_INVALID_VALUE;
    }
    constexpr uint32_t POSITIVE = VX_DISPLAY_FLAG_HSYNC_HIGH | VX_DISPLAY_FLAG_VSYNC_HIGH;
    static const vx_display_mode_t modes[] = {
        // VESA DMT 640x480@60 (negative syncs), CEA-861 720p60 and 1080p60.
        { 640,  656,  752,  800,  480,  490,  492,  525, 0},
        {1280, 1390, 1430, 1650,  720,  725,  730,  750, POSITIVE},
        {1920, 2008, 2052, 2200, 1080, 1084, 1089, 1125, POSITIVE},
    };
    for (const auto& m : modes) {
        if (m.hdisplay == width && m.vdisplay == height) {
            *out = m;
            return VX_SUCCESS;
        }
    }
    return VX_ERR_NOT_SUPPORTED;
}
