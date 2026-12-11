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

// Swap chain: a ring of framebuffers handed out and shown in turn. The
// display engine writes {FRAME_COUNT, active base, VBLANK_CYCLE, FLIP_CYCLE}
// to a record in device memory at every vblank; acquire and FIFO present hold
// the CP ring on that record (CMD_EVENT_WAIT), so frame pacing never involves
// the host.

#include "vortex2_internal.h"
#include <VX_types.h>

#include <mutex>
#include <vector>

namespace vx {

namespace {

// Offset of the active base in the vblank record (32 bytes, see
// VX_DCR_DISP_VBLANK_ADDR0), and the record buffer's size.
constexpr uint64_t RECORD_ACTIVE = 8;
constexpr uint64_t RECORD_BYTES  = 64;

uint32_t bytes_per_pixel(vx_display_format_e format) {
  return (format == VX_DISPLAY_FORMAT_RGB565) ? 2 : 4;
}

} // namespace

class Swapchain {
public:
  static vx_result_t create(Queue* queue, const vx_swapchain_info_t& info,
                            Swapchain** out);

  vx_result_t destroy();
  vx_result_t get_images(uint32_t* count, vx_buffer_h* images, uint32_t* pitch);
  vx_result_t acquire(uint32_t* index, uint32_t nw, const vx_event_h* w,
                      vx_event_h* out);
  vx_result_t present(uint32_t index, uint32_t nw, const vx_event_h* w,
                      vx_event_h* out);

private:
  Swapchain(Queue* queue, const vx_swapchain_info_t& info);
  ~Swapchain();

  vx_result_t wait_and_release(vx_event_h ev);

  Queue*                queue_;
  vx_display_format_e   format_;
  vx_present_mode_e     present_mode_;
  vx_display_mode_t     mode_;
  uint32_t              pitch_ = 0;
  std::vector<Buffer*>  images_;
  Buffer*               record_ = nullptr;

  std::mutex            mu_;
  uint32_t              next_ = 0;
  std::vector<bool>     held_;
  // Index of the image last presented, or -1 before the first present.
  int32_t               last_presented_ = -1;
  vx_event_h            last_present_ev_ = nullptr;
};

Swapchain::Swapchain(Queue* queue, const vx_swapchain_info_t& info)
    : queue_(queue)
    , format_(info.format)
    , present_mode_(info.present_mode)
    , mode_(*info.mode) {
  queue_->retain();
}

Swapchain::~Swapchain() {
  for (Buffer* image : images_) {
    image->release();
  }
  if (record_) {
    record_->release();
  }
  if (last_present_ev_) {
    to_event(last_present_ev_)->release();
  }
  queue_->release();
}

vx_result_t Swapchain::create(Queue* queue, const vx_swapchain_info_t& info,
                              Swapchain** out) {
  Device* dev = queue->device();
  if (!dev->display_supported()) {
    return VX_ERR_NOT_SUPPORTED;
  }
  if (info.image_count < 2 || info.mode == nullptr
   || (info.format != VX_DISPLAY_FORMAT_XRGB8888 && info.format != VX_DISPLAY_FORMAT_RGB565)
   || (info.present_mode != VX_PRESENT_MODE_FIFO && info.present_mode != VX_PRESENT_MODE_MAILBOX
    && info.present_mode != VX_PRESENT_MODE_IMMEDIATE)
   || info.mode->hdisplay == 0 || info.mode->vdisplay == 0) {
    return VX_ERR_INVALID_VALUE;
  }
  auto sc = new Swapchain(queue, info);
  sc->pitch_ = (info.mode->hdisplay * bytes_per_pixel(info.format) + 63) / 64 * 64;
  const uint64_t image_bytes = uint64_t(sc->pitch_) * info.mode->vdisplay;
  vx_result_t r = VX_SUCCESS;
  for (uint32_t i = 0; i < info.image_count && r == VX_SUCCESS; ++i) {
    Buffer* image = nullptr;
    r = Buffer::create(dev, image_bytes, VX_MEM_READ_WRITE, &image);
    if (r == VX_SUCCESS) {
      sc->images_.push_back(image);
    }
  }
  if (r == VX_SUCCESS) {
    r = Buffer::create(dev, RECORD_BYTES, VX_MEM_READ_WRITE, &sc->record_);
  }
  sc->held_.assign(info.image_count, false);

  // The record starts zeroed (no image on screen) before the engine is told
  // where it is; the mode set then starts the output on the border.
  const uint64_t record = (r == VX_SUCCESS) ? sc->record_->dev_address() : 0;
  const uint32_t zero = 0;
  if (r == VX_SUCCESS) {
    r = queue->enqueue_fill_buffer(sc->record_, 0, RECORD_BYTES, &zero, sizeof(zero),
                                   0, nullptr, nullptr);
  }
  if (r == VX_SUCCESS) {
    r = queue->enqueue_dcr_write(VX_DCR_DISP_VBLANK_ADDR1, uint32_t(record >> 32),
                                 0, nullptr, nullptr);
  }
  if (r == VX_SUCCESS) {
    r = queue->enqueue_dcr_write(VX_DCR_DISP_VBLANK_ADDR0, uint32_t(record),
                                 0, nullptr, nullptr);
  }
  if (r == VX_SUCCESS) {
    r = queue->enqueue_display_mode(&sc->mode_, sc->format_, 0, nullptr, nullptr);
  }
  if (r != VX_SUCCESS) {
    delete sc;
    return r;
  }
  *out = sc;
  return VX_SUCCESS;
}

vx_result_t Swapchain::wait_and_release(vx_event_h ev) {
  auto r = to_event(ev)->wait(UINT64_MAX);
  to_event(ev)->release();
  return r;
}

vx_result_t Swapchain::destroy() {
  vx_result_t r = VX_SUCCESS;
  if (last_present_ev_) {
    r = this->wait_and_release(last_present_ev_);
    last_present_ev_ = nullptr;
  }
  // Turn the output off and stop the record writes before the record and
  // the images are freed.
  vx_event_h ev = nullptr;
  auto r2 = queue_->enqueue_display_mode(nullptr, format_, 0, nullptr, nullptr);
  if (r2 == VX_SUCCESS) {
    r2 = queue_->enqueue_dcr_write(VX_DCR_DISP_VBLANK_ADDR0, 0, 0, nullptr, nullptr);
  }
  if (r2 == VX_SUCCESS) {
    r2 = queue_->enqueue_dcr_write(VX_DCR_DISP_VBLANK_ADDR1, 0, 0, nullptr, &ev);
  }
  if (r2 == VX_SUCCESS) {
    r2 = this->wait_and_release(ev);
  }
  delete this;
  return (r != VX_SUCCESS) ? r : r2;
}

vx_result_t Swapchain::get_images(uint32_t* count, vx_buffer_h* images, uint32_t* pitch) {
  if (count == nullptr) {
    return VX_ERR_INVALID_VALUE;
  }
  const uint32_t n = uint32_t(images_.size());
  if (images != nullptr) {
    const uint32_t m = (*count < n) ? *count : n;
    for (uint32_t i = 0; i < m; ++i) {
      images[i] = to_handle(images_[i]);
    }
    *count = m;
  } else {
    *count = n;
  }
  if (pitch != nullptr) {
    *pitch = pitch_;
  }
  return VX_SUCCESS;
}

vx_result_t Swapchain::acquire(uint32_t* index, uint32_t nw, const vx_event_h* w,
                               vx_event_h* out) {
  if (index == nullptr) {
    return VX_ERR_INVALID_VALUE;
  }
  std::lock_guard<std::mutex> g(mu_);
  const uint32_t i = next_;
  // The last image presented leaves the screen only for a later present, which
  // would be queued behind the wait below.
  if (held_[i] || int32_t(i) == last_presented_) {
    return VX_ERR_TIMEOUT;
  }
  const Device::CpWait off_screen = {record_->dev_address() + RECORD_ACTIVE,
                                     images_[i]->dev_address(),
                                     Device::WaitOp::NE};
  auto r = queue_->enqueue_event_wait(off_screen, nw, w, out);
  if (r != VX_SUCCESS) {
    return r;
  }
  held_[i] = true;
  next_ = (i + 1) % uint32_t(images_.size());
  *index = i;
  return VX_SUCCESS;
}

vx_result_t Swapchain::present(uint32_t index, uint32_t nw, const vx_event_h* w,
                               vx_event_h* out) {
  std::lock_guard<std::mutex> g(mu_);
  if (index >= images_.size() || !held_[index]) {
    return VX_ERR_INVALID_VALUE;
  }
  // FIFO arms a flip only once the previous image is on screen: at most one
  // flip is pending and none replaces an image before it was shown. MAILBOX
  // and IMMEDIATE never wait; IMMEDIATE flips at the next line fetched. An
  // image torn off the screen stays partly visible until the next vblank,
  // which acquire's wait on the record already covers.
  const bool wait = (present_mode_ == VX_PRESENT_MODE_FIFO && last_presented_ >= 0);
  const uint32_t flags = (present_mode_ == VX_PRESENT_MODE_IMMEDIATE)
                       ? VX_PRESENT_FLAG_IMMEDIATE : 0;
  const Device::CpWait shown = {record_->dev_address() + RECORD_ACTIVE,
                                wait ? images_[last_presented_]->dev_address() : 0,
                                Device::WaitOp::EQ};
  vx_event_h ev = nullptr;
  auto r = queue_->enqueue_present(images_[index], 0, pitch_, flags,
                                   wait ? &shown : nullptr, nw, w, &ev);
  if (r != VX_SUCCESS) {
    return r;
  }
  held_[index] = false;
  last_presented_ = int32_t(index);
  if (last_present_ev_) {
    to_event(last_present_ev_)->release();
  }
  last_present_ev_ = ev;
  if (out) {
    to_event(ev)->retain();
    *out = ev;
  }
  return VX_SUCCESS;
}

} // namespace vx

using namespace vx;

namespace {

Swapchain* to_swapchain(vx_swapchain_h h) {
  return reinterpret_cast<Swapchain*>(h);
}

} // namespace

extern "C" vx_result_t vx_swapchain_create(vx_queue_h q, const vx_swapchain_info_t* info,
                                           vx_swapchain_h* out) {
  VX_C_ENTRY_TRY
  if (!q) {
    return VX_ERR_INVALID_HANDLE;
  }
  if (!info || !out) {
    return VX_ERR_INVALID_VALUE;
  }
  Swapchain* sc = nullptr;
  auto r = Swapchain::create(to_queue(q), *info, &sc);
  if (r != VX_SUCCESS) {
    return r;
  }
  *out = reinterpret_cast<vx_swapchain_h>(sc);
  return VX_SUCCESS;
  VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_swapchain_release(vx_swapchain_h sc) {
  VX_C_ENTRY_TRY
  if (!sc) {
    return VX_ERR_INVALID_HANDLE;
  }
  return to_swapchain(sc)->destroy();
  VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_swapchain_get_images(vx_swapchain_h sc, uint32_t* count,
                                               vx_buffer_h* images, uint32_t* pitch) {
  VX_C_ENTRY_TRY
  if (!sc) {
    return VX_ERR_INVALID_HANDLE;
  }
  return to_swapchain(sc)->get_images(count, images, pitch);
  VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_swapchain_acquire(vx_swapchain_h sc, uint32_t* index,
                                            uint32_t nw, const vx_event_h* w,
                                            vx_event_h* out) {
  VX_C_ENTRY_TRY
  if (!sc) {
    return VX_ERR_INVALID_HANDLE;
  }
  return to_swapchain(sc)->acquire(index, nw, w, out);
  VX_C_ENTRY_CATCH
}

extern "C" vx_result_t vx_swapchain_present(vx_swapchain_h sc, uint32_t index,
                                            uint32_t nw, const vx_event_h* w,
                                            vx_event_h* out) {
  VX_C_ENTRY_TRY
  if (!sc) {
    return VX_ERR_INVALID_HANDLE;
  }
  return to_swapchain(sc)->present(index, nw, w, out);
  VX_C_ENTRY_CATCH
}
