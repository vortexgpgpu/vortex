#!/bin/bash
# build_shader.sh <outdir> <shN> <shader-source> [patch...]: rebuild one Q2RTX shader for gfxrecon-replay
# --replace-shaders <outdir>. Copies the work tree's shader dir (Q2W, see env.sh), applies the given patches to the copy
# and compiles <shader-source> (e.g. asvgf_taau.comp) with Q2RTX's own glslang command line into <outdir>/<shN>.
# Without patches the output is byte-identical to the module in the traces (that is the check that the ID is right).
# Shader module IDs in the six traces (same in all of them):
#   sh36 final_blit.frag        sh46 asvgf_taau.comp       sh47 bloom_blur.comp       sh48 bloom_composite.comp
#   sh51 tone_mapping_curve     sh52 tone_mapping_apply    sh60 compositing.comp      sh68 primary_rays (query)
#   sh69 reflect_refract (query) sh70 direct_lighting (query) sh71 indirect_lighting (query)
#   (full list: sh34..sh71 in Q2RTX's shader load order; extract with gfxrecon-extract to check others)
set -e
: "${Q2W:?set Q2W (fetch_build.sh work directory)}"
O=$(readlink -m "${1:?usage: build_shader.sh <outdir> <shN> <shader-source> [patch...]}"); N=${2:?shN}; SRC=${3:?shader source}; shift 3
S=$Q2W/src/q2rtx/src/refresh/vkpt; TMP=$(mktemp -d -p ${TMPDIR:-$Q2W/tmpdir}); mkdir -p $O
cp -r $S/shader $TMP/shader
for p in "$@"; do patch -s -d $TMP -p4 < "$(readlink -f "$p")"; done
nice $Q2W/build/q2rtx/Bin/glslang --target-env vulkan1.2 --quiet -DVKPT_SHADER -V -I$S/fsr $TMP/shader/$SRC -o $O/$N
rm -rf $TMP
md5sum $O/$N
