// Copyright © 2019-2026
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

// Input and output words of the triangle setup engine (VX_raster_geom_setup),
// in its port order; hw/scripts/geom_setup_vectors.py mirrors these indices.
#include <stdint.h>

enum {
  GS_IN_V0X = 0, // v0.xyzw, v1.xyzw, v2.xyzw: 12 floats
  GS_IN_VP_EN = 12,
  GS_IN_VP_HALFZ,
  GS_IN_VP_SX,
  GS_IN_VP_TX,
  GS_IN_VP_SY,
  GS_IN_VP_TY,
  GS_IN_VP_MINZ,
  GS_IN_VP_MAXZ,
  GS_IN_WIDTH,
  GS_IN_HEIGHT,
  GS_IN_CULL,
  GS_IN_FRONT_NEG,
  GS_IN_BIAS_EN,
  GS_IN_BIAS_FLOAT,
  GS_IN_BIAS_CONST,
  GS_IN_BIAS_SLOPE,
  GS_IN_BIAS_CLAMP,
  GS_IN_ZBIAS,
  GS_IN_SCISSOR_X,
  GS_IN_SCISSOR_Y,
  GS_IN_COUNT
};

enum {
  GS_OUT_KEPT = 0,
  GS_OUT_FACING,
  GS_OUT_BBL,
  GS_OUT_BBR,
  GS_OUT_BBT,
  GS_OUT_BBB,
  GS_OUT_EDGE0_X, // edge0..2 x, y, z: 9 words
  GS_OUT_Z_A = GS_OUT_EDGE0_X + 9,
  GS_OUT_Z_B,
  GS_OUT_Z_C,
  GS_OUT_ZBIAS_Q,
  GS_OUT_ZF_A,
  GS_OUT_ZF_B,
  GS_OUT_ZF_C,
  GS_OUT_ZO_X,
  GS_OUT_ZO_Y, // raw floats from here
  GS_OUT_COUNT
};

// Stimulus categories (geom_setup_vector's return value).
enum {
  GS_CAT_ONSCREEN,
  GS_CAT_SNAP,
  GS_CAT_WNEAR0,
  GS_CAT_FAR,
  GS_CAT_SUBNORMAL,
  GS_CAT_SPECIAL,
  GS_CAT_DEGENERATE,
  GS_CAT_LINE,
  GS_CAT_POINT,
  GS_CAT_RAW,
  GS_CAT_COUNT
};

#ifdef __cplusplus
extern "C" {
#endif
void geom_setup_ref(const uint32_t *in, uint32_t *out);
uint32_t geom_setup_diff(const uint32_t *ref, const uint32_t *dut);
uint32_t geom_setup_vector(uint64_t seed, uint64_t idx, uint32_t *in);
#ifdef __cplusplus
}
#endif
