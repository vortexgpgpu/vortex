#!/bin/bash
# Builds, for the build host, the tools an external module build runs from a
# kernel headers tree (fixdep, modpost), replacing the target-architecture
# binaries a distribution headers package ships. The originals are kept with
# a .target suffix.
#
# Usage: host_tools.sh <headers dir>

set -euo pipefail

KDIR=${1:?usage: host_tools.sh <headers dir>}
HOSTCC=${HOSTCC:-gcc}

build() {
    local out=$1; shift
    local bin="${KDIR:?}/${out:?}"
    if [ -f "$bin" ] && [ ! -f "$bin.target" ] && ! file -b "$bin" | grep -q "$(uname -m | sed 's/_/-/')"; then
        mv "$bin" "$bin.target"
    fi
    "$HOSTCC" -O2 "$@" -o "$bin"
}

cd "$KDIR"
build scripts/basic/fixdep scripts/basic/fixdep.c
build scripts/mod/modpost -I scripts/mod \
    scripts/mod/modpost.c scripts/mod/file2alias.c scripts/mod/sumversion.c scripts/mod/symsearch.c
echo "host tools built in $KDIR"
