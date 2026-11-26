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

#ifndef __KRIA_C_H__
#define __KRIA_C_H__

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// C surface mirroring the Kria kernel driver (/dev/vortex-kria<N>): open the
// device, read and write the AFU register window, allocate host memory the
// device can reach, and back device-address ranges.
//
// The model is linked in-process, so the device path is accepted and ignored,
// and host memory is process memory: its cp_addr is the host pointer. Device
// ranges are always backed by the model's memory; map and unmap only check
// the driver's rules (page-aligned, non-overlapping, unmap by a mapped base).

typedef void* kria_device_h;

kria_device_h kria_open(const char* path);

int kria_close(kria_device_h hdev);

int kria_reg_write(kria_device_h hdev, uint32_t offset, uint32_t value);

int kria_reg_read(kria_device_h hdev, uint32_t offset, uint32_t* value);

int kria_host_alloc(kria_device_h hdev, uint64_t size, void** host_ptr, uint64_t* cp_addr);

int kria_host_free(kria_device_h hdev, uint64_t cp_addr);

int kria_map(kria_device_h hdev, uint64_t dev_addr, uint64_t size);

int kria_unmap(kria_device_h hdev, uint64_t dev_addr);

#ifdef __cplusplus
}
#endif

#endif // __KRIA_C_H__
