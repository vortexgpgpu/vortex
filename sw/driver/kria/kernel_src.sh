#!/bin/bash
# Extracts directories of the Kria Ubuntu kernel's own source: the
# linux-xilinx orig tarball plus the Ubuntu diff for those directories,
# fetched from ports.ubuntu.com and checked against pinned SHA-256 sums. The
# result is <work dir>/linux/<dir>... as in the kernel tree the package builds.
#
# Usage: kernel_src.sh <work dir> <dir> [<dir>...]
#   KVER   Ubuntu source version (default 6.8.0-1036.37); another version
#          needs its two checksums from the noble-updates Sources index.

set -euo pipefail

WORK=${1:?usage: kernel_src.sh <work dir> <dir> [<dir>...]}
shift
[ $# -gt 0 ] || { echo "usage: kernel_src.sh <work dir> <dir> [<dir>...]" >&2; exit 1; }
KVER=${KVER:-6.8.0-1036.37}
POOL=${POOL:-http://ports.ubuntu.com/ubuntu-ports/pool/universe/l/linux-xilinx}
SRC_DIR=$(cd "$(dirname "$0")" && pwd)

UPSTREAM=${KVER%%-*}
ORIG=linux-xilinx_${UPSTREAM}.orig.tar.gz
DIFF=linux-xilinx_${KVER}.diff.gz

declare -A SHA256=(
    [linux-xilinx_6.8.0.orig.tar.gz]=26512115972bdf017a4ac826cc7d3e9b0ba397d4f85cd330e4e4ff54c78061c8
    [linux-xilinx_6.8.0-1036.37.diff.gz]=c4153e2477adcabcef15fdd2b0f8ae4107f778297d614ab83fe180e4b8fecf7f
    # 6.8.0-1015.16, the Kria Ubuntu 24.04.2 image's kernel: superseded, so not in the
    # pool; the .dsc and diff are on Launchpad (POOL=https://launchpad.net/ubuntu/
    # +archive/primary/+sourcefiles/linux-xilinx/6.8.0-1015.16)
    [linux-xilinx_6.8.0-1015.16.diff.gz]=2f73ef45d2ddbb70e540fc657bf3c74a7c45d3b0663c10e0a6e45f723c332954
)

mkdir -p "$WORK/dl"
for f in "$ORIG" "$DIFF"; do
    if [ ! -f "$WORK/dl/$f" ]; then
        curl -sSfL -o "$WORK/dl/$f.part" "$POOL/$f"
        mv "$WORK/dl/$f.part" "$WORK/dl/$f"
    fi
    want=${SHA256[$f]:-}
    if [ -z "$want" ]; then
        echo "no pinned checksum for $f; add it from the Sources index" >&2
        exit 1
    fi
    echo "$want  $WORK/dl/$f" | sha256sum -c --quiet -
done

TREE="$WORK/linux"
mkdir -p "$TREE"
for d in "$@"; do
    d=${d%/}
    rm -rf "${TREE:?}/${d:?}"
    tar xzf "$WORK/dl/$ORIG" -C "$TREE" --strip-components=1 "linux-${UPSTREAM%.0}/$d"
    zcat "$WORK/dl/$DIFF" | python3 -I "$SRC_DIR/filter_diff.py" "$d/" > "$WORK/patch.diff"
    patch -s -p1 -d "$TREE" < "$WORK/patch.diff"
done
rm -f "$WORK/patch.diff"
echo "$TREE"
