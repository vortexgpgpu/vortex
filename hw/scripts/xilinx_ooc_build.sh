#!/bin/bash
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Out-of-context netlists of replicated modules, all at once.
#
#   xilinx_ooc_build.sh [--background] <ooc dir> <part> <cache dir>
#
# --background returns at once and builds beside the caller: its output goes
# to <ooc dir>/build.log, its pid to build.pid, and its exit status, when it
# ends, to build.rc, which the post-synthesis link waits for
# (xilinx_ooc_link.tcl).
#
# <ooc dir> holds ooc_wrap.py's wrappers and lists; its units.txt names the
# modules, outermost first, and may be empty. Each module's netlist is
# <ooc dir>/<module>.edf: taken from <cache dir> when a netlist of the same
# sources, part, options and Vivado is there, else synthesized
# (xilinx_ooc_synth.tcl) and left in the cache. An empty <cache dir> disables
# the cache. Every module after one is an inner module of it.

set -u
if [ "${1:-}" = "--background" ]; then
    shift
    dir=$1
    rm -f "$dir/build.rc" "$dir/build.pid"
    {
        "$0" "$@" > "$dir/build.log" 2>&1
        echo $? > "$dir/build.rc.tmp" && mv "$dir/build.rc.tmp" "$dir/build.rc"
    } < /dev/null > /dev/null 2>&1 &
    echo $! > "$dir/build.pid"
    exit 0
fi
dir=$1 part=$2 cache=$3
mapfile -t units < "$dir/units.txt" || exit 1
tool_dir=$(cd "$(dirname "$0")" && pwd)
vivado=${XILINX_VIVADO:+$XILINX_VIVADO/bin/}vivado

# The netlist's identity: the module, part, options, Vivado, the defines and
# every source's contents, but no path, so any build directory shares it.
key() {
    local list=$dir/sources_$1.txt
    {
        echo "$1 $part ${OOC_SYNTH_ARGS:-} ${XILINX_VIVADO:-}"
        grep '^+define+' "$list"
        cat "$tool_dir/xilinx_ooc_synth.tcl" "$tool_dir/xilinx_ip_gen.tcl" "$tool_dir/ooc_wrap.py"
        grep -v '^[+#]' "$list" | xargs cat
    } | sha256sum | cut -c1-32
}

build() {
    local i=$1 u=${units[$1]} k inner
    inner=""
    for v in "${units[@]:$((i + 1))}"; do inner+="${v}__ooc "; done
    k=$(key "$u")
    # A netlist gets its name only when whole: the link reads <module>.edf.
    rm -f "$dir/$u.edf"
    if [ -n "$cache" ] && [ -f "$cache/$u-$k.edf" ]; then
        cp "$cache/$u-$k.edf" "$dir/$u.partial.edf" && mv "$dir/$u.partial.edf" "$dir/$u.edf" || return 1
        echo "$u: cached ($k)"
        return 0
    fi
    "$vivado" -mode batch -nojournal -log "$dir/$u.log" \
        -source "$tool_dir/xilinx_ooc_synth.tcl" \
        -tclargs "${u}__ooc" "$part" "$dir/sources_$u.txt" "$dir/$u.partial.edf" "$inner" > /dev/null &&
        mv "$dir/$u.partial.edf" "$dir/$u.edf" || {
        echo "$u: synthesis failed, see $dir/$u.log"
        return 1
    }
    if [ -n "$cache" ]; then
        mkdir -p "$cache"
        cp "$dir/$u.edf" "$cache/$u-$k.edf.tmp.$$" && mv "$cache/$u-$k.edf.tmp.$$" "$cache/$u-$k.edf"
    fi
    echo "$u: synthesized ($k)"
}

pids=()
for i in "${!units[@]}"; do
    build "$i" &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
exit $rc
