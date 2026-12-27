// Launches a kernel that livelocks (every thread spins forever) and then
// waits on it, which never returns. The caller is expected to SIGKILL this
// process while the GPU is actively looping, then verify that the next
// vx_device_open's reset recovers the device (see reset_acceptance.sh).
//
// Under a CP poll timeout the wait fails and the app returns its error. With
// -r it first releases every handle, as a host that gives up on a hung kernel
// and carries on does: closing the device must end the launch still running.
// It then opens the device again and runs the kernel in its terminating form,
// which must complete on the new device. With -l it first makes a legacy call
// (vortex.h), which gives the device its legacy default queue: the release must
// still destroy the device, and so end the launch.
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vortex.h>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                       \
  do {                                                        \
    int _ret = _expr;                                         \
    if (0 == _ret) break;                                     \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
    return -1;                                                \
  } while (false)

// Bounded wait for the kernel run on the reopened device.
#define REOPEN_TIMEOUT_NS (60ull * 1000 * 1000 * 1000)

#define MARKER 0x5a17c0deu

struct Session {
  vx_device_h device = nullptr;
  vx_queue_h  queue = nullptr;
  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  vx_buffer_h buffer = nullptr;
  vx_event_h  launch_ev = nullptr;

  void release() {
    if (launch_ev) { vx_event_release(launch_ev); launch_ev = nullptr; }
    if (buffer)    { vx_buffer_release(buffer);   buffer = nullptr; }
    if (kernel)    { vx_kernel_release(kernel);   kernel = nullptr; }
    if (module_)   { vx_module_release(module_);  module_ = nullptr; }
    if (queue)     { vx_queue_release(queue);     queue = nullptr; }
    if (device)    { vx_device_release(device);   device = nullptr; }
  }
};

static int open_session(Session& s) {
  RT_CHECK(vx_device_open(0, &s.device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(s.device, &qi, &s.queue));
  RT_CHECK(vx_module_load_file(s.device, "kernel.vxbin", &s.module_));
  RT_CHECK(vx_module_get_kernel(s.module_, "main", &s.kernel));
  return 0;
}

static int launch(Session& s, kernel_arg_t& arg) {
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel      = s.kernel;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = 1;
  RT_CHECK(vx_enqueue_launch(s.queue, &li, 0, nullptr, &s.launch_ev));
  return 0;
}

// A new device after one closed with a launch still running: the kernel, with
// a buffer to write, stores the marker and returns.
static int reopen_and_run() {
  Session s;
  uint32_t marker = 0;
  kernel_arg_t arg = {};
  arg.num_tasks = 1;
  arg.task_size = 1;
  arg.dim_x = 1;
  int ret = open_session(s);
  if (0 == ret) {
    ret = vx_buffer_create(s.device, sizeof(marker), VX_MEM_WRITE, &s.buffer);
  }
  if (0 == ret) {
    ret = vx_buffer_address(s.buffer, &arg.dst_addr);
  }
  if (0 == ret) {
    ret = launch(s, arg);
  }
  if (0 == ret) {
    ret = vx_event_wait_value(s.launch_ev, 1, REOPEN_TIMEOUT_NS);
  }
  vx_event_h read_ev = nullptr;
  if (0 == ret) {
    ret = vx_enqueue_read(s.queue, &marker, s.buffer, 0, sizeof(marker), 1, &s.launch_ev, &read_ev);
  }
  if (0 == ret) {
    ret = vx_event_wait_value(read_ev, 1, REOPEN_TIMEOUT_NS);
  }
  if (read_ev) {
    vx_event_release(read_ev);
  }
  s.release();
  if (ret != 0 || marker != MARKER) {
    printf("Error: reopened device: ret=%d, marker=0x%x\n", ret, marker);
    return -1;
  }
  printf("reopened device: kernel completed\n");
  return 0;
}

int main(int argc, char** argv) {
  bool release_and_reopen = false;
  bool legacy_call = false;
  int c;
  while ((c = getopt(argc, argv, "rln:h")) != -1) {
    switch (c) {
    case 'r':
      release_and_reopen = true;
      break;
    case 'l':
      legacy_call = true;
      break;
    case 'n': // the regression default OPTS; unused
      break;
    default:
      printf("Usage: [-r: release every handle after the wait fails, then reopen][-l: make a legacy call first]"
             "[-h: help]\n");
      return (c == 'h') ? 0 : -1;
    }
  }

  Session s;
  kernel_arg_t arg = {};
  if (open_session(s) != 0) {
    return -1;
  }
  arg.num_tasks = 1;
  arg.task_size = 1;
  arg.dim_x = 1;
  if (legacy_call) {
    uint32_t word = 0;
    RT_CHECK(vx_buffer_create(s.device, sizeof(word), VX_MEM_READ, &s.buffer));
    RT_CHECK(vx_copy_to_dev(s.buffer, &word, 0, sizeof(word)));
    printf("made a legacy call\n");
  }

  printf("launching livelocked kernel (this never returns)...\n");
  fflush(stdout);
  RT_CHECK(launch(s, arg));
  // Blocks forever on the spinning kernel (vx_queue_flush only kicks the
  // queue; the event is what tracks the launch to completion).
  int ret = vx_event_wait_value(s.launch_ev, 1, VX_TIMEOUT_INFINITE);
  if (0 == ret) {
    printf("unexpected: livelocked kernel completed?!\n");
    return -1;
  }
  printf("Error: 'vx_event_wait_value(launch_ev, 1, VX_TIMEOUT_INFINITE)' returned %d!\n", ret);
  if (release_and_reopen) {
    fflush(stdout);
    s.release();
    printf("released every handle\n");
    fflush(stdout);
    if (reopen_and_run() != 0) {
      return -2;
    }
  }
  return -1;
}
