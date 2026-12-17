#!/bin/bash

# Copyright © 2019-2023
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


BUILD_DIR=$1

EXP_BITS=8
MAN_BITS=23
FBITS="f$(($EXP_BITS + $MAN_BITS + 1))"

# The latency each core must have: VX_CFG_{FMA,FDIV,FSQRT}_ACL_LATENCY from the
# resolved config, which the RTL pads for; the makefiles pass them with DEVICE_FAMILY.
for v in DEVICE_FAMILY VX_CFG_FMA_ACL_LATENCY VX_CFG_FDIV_ACL_LATENCY VX_CFG_FSQRT_ACL_LATENCY; do
    if [ -z "${!v}" ]; then
        echo "altera_ip_gen.sh: $v is not set" >&2
        exit 1
    fi
done

CMD_POLY_EVAL_PATH=$QUARTUS_HOME/dspba/backend/linux64

OPTIONS="-target $DEVICE_FAMILY -noChanValid -enable -enableHardFP 1 -speedgrade 2 -frequency 200 -lang verilog -printMachineReadable"

export LD_LIBRARY_PATH=$CMD_POLY_EVAL_PATH:$LD_LIBRARY_PATH

CMD="$CMD_POLY_EVAL_PATH/cmdPolyEval $OPTIONS"

mkdir -p $BUILD_DIR
pushd $BUILD_DIR || exit 1

# gen <name> <expected latency> <rounding> <operator args...>: fails when the
# generated core's latency is not the configured one.
gen() {
    local name=$1 expected=$2 rounding=$3
    shift 3
    $CMD $rounding -name $name "$@" > $name.log 2>&1
    local status=$?
    cat $name.log >> ip_gen.part
    local latency=$(sed -n 's/^@latency \([0-9]*\)@$/\1/p' $name.log)
    if [ $status -ne 0 ] || [ "$latency" != "$expected" ]; then
        echo "altera_ip_gen.sh: $name latency '$latency' on $DEVICE_FAMILY, the config says $expected" >&2
        exit 1
    fi
}

echo Generating IP cores for $FBITS
# ip_gen.log, the makefiles' stamp, appears only once every core checks out.
rm -f ip_gen.log ip_gen.part
# Divide and square root round correctly, as IEEE 754 requires.
gen acl_fmadd $VX_CFG_FMA_ACL_LATENCY   -faithfulRounding FPMultAdd $EXP_BITS $MAN_BITS
gen acl_fdiv  $VX_CFG_FDIV_ACL_LATENCY  -correctRounding  FPDiv     $EXP_BITS $MAN_BITS 0
gen acl_fsqrt $VX_CFG_FSQRT_ACL_LATENCY -correctRounding  FPSqrt    $EXP_BITS $MAN_BITS

cp $QUARTUS_HOME/dspba/backend/Libraries/sv/base/dspba_library_ver.sv dspba_delay_ver.sv || exit 1
mv ip_gen.part ip_gen.log

popd
