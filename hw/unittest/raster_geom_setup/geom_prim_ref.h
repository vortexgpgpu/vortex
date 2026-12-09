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

// Primitive-level input and output words (geom_prim_ref.cpp);
// hw/scripts/geom_setup_vectors.py mirrors these indices.
#include <stdint.h>

enum {
  GP_IN_V0X = 0, // v0.xyzw, v1.xyzw, v2.xyzw
  GP_IN_REC0 = 12,
  GP_IN_REC1,
  GP_IN_REC2,
  GP_IN_PRIM_TYPE,
  GP_IN_SUB,
  GP_IN_POLY_FRONT,
  GP_IN_POLY_BACK,
  GP_IN_PROVOKE_LAST,
  GP_IN_CULL,
  GP_IN_FRONT_NEG,
  GP_IN_BIAS_EN,
  GP_IN_BIAS_FLOAT,
  GP_IN_BIAS_CONST,
  GP_IN_BIAS_SLOPE,
  GP_IN_BIAS_CLAMP,
  GP_IN_LINE_MODE,
  GP_IN_LINE_WIDTH,
  GP_IN_PSIZE,
  GP_IN_NEAR_OFF,
  GP_IN_VP_EN,
  GP_IN_VP_HALFZ,
  GP_IN_VP_SX,
  GP_IN_VP_TX,
  GP_IN_VP_SY,
  GP_IN_VP_TY,
  GP_IN_VP_MINZ,
  GP_IN_VP_MAXZ,
  GP_IN_WIDTH,
  GP_IN_HEIGHT,
  GP_IN_STIPPLE,
  GP_IN_SCISSOR_X,
  GP_IN_SCISSOR_Y,
  GP_IN_COUNT
};

// A record: the head (14 words), the rest of the read set (22 words), the bbox (4).
enum { GP_REC_WORDS = 36,
       GP_REC_STRIDE = GP_REC_WORDS + 4 };

enum {
  GP_OUT_KEPT = 0,
  GP_OUT_REC0 = 1,                               // 3 records
  GP_OUT_BARY = GP_OUT_REC0 + 3 * GP_REC_STRIDE, // 9 floats
  GP_OUT_VREC = GP_OUT_BARY + 9,                 // 3
  GP_OUT_STEPS = GP_OUT_VREC + 3,                // a line's stipple steps
  GP_OUT_COUNT
};

enum { GP_CAT_TRI,
       GP_CAT_CLIP,
       GP_CAT_LINE,
       GP_CAT_POINT,
       GP_CAT_POLY,
       GP_CAT_RAW,
       GP_CAT_COUNT };

#ifdef __cplusplus
extern "C" {
#endif
void geom_prim_ref(const uint32_t *in, uint32_t *out);
uint32_t geom_prim_diff(const uint32_t *ref, const uint32_t *dut, uint32_t *where);
uint32_t geom_prim_vector(uint64_t seed, uint64_t idx, uint32_t *in);
const int *geom_prim_rec_words(void);
#ifdef __cplusplus
}
#endif
