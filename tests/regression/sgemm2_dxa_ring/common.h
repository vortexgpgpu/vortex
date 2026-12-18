#ifndef _SGEMM2_DXA_RING_COMMON_H_
#define _SGEMM2_DXA_RING_COMMON_H_

#ifndef TYPE
#define TYPE float
#endif

typedef struct {
  uint32_t size;
  uint32_t tile_size;
  uint32_t chunk_k;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
