#!/bin/sh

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

SCRIPT_DIR=$(dirname "$0")
ROOT_DIR=$SCRIPT_DIR/..

show_usage()
{
    echo "Vortex BlackBox Test Driver v1.0"
    echo "Usage: $0 [[--profile=#name] [--clusters=#n] [--cores=#n] [--warps=#n] [--threads=#n] [--l2cache] [--l3cache] [[--driver=#name] [--target=#name] [--sim_tool=#name] [--app=#app] [--args=#args] [--debug=#level] [--scope] [--vcd] [--saif] [--perf=#class] [--vcd_file=#file] [--saif_file=#file] [--log=logfile] [--nohup] [--help]]"
}

show_help()
{
    show_usage
    echo "  where"
    echo "--driver: gpu, simx, rtlsim, opae, xrt, aved, kria, firesim, foldsim"
    echo "--target: xrt: xrtsim (default), hw_emu, hw -- aved: avedsim (default), sim, hw"
    echo "          kria: kriasim (default) simulates the Kria AFU in-process; hw runs on"
    echo "          the board through /dev/vortex-kria0 (VORTEX_KRIA_DEV)"
    echo "          firesim: the targets of the card's native driver; xrtsim (default) or"
    echo "          avedsim need no image, the others run FPGA_BIN_DIR's (hw/syn/firesim)"
    echo "          foldsim: avedsim (default) simulates the kernel in Verilator, built"
    echo "          by the run; hw runs FPGA_BIN_DIR's foldsim.vbin (hw/syn/foldsim)"
    echo "--sim_tool: RTL engine (rtlsim, xrtsim, avedsim, opaesim): verilator (default) or fsim (env SIM_TOOL);"
    echo "          only verilator has waveforms, SAIF and debug traces (--vcd/--saif/--debug)"
    echo "--app: any subfolder test under regression, graphics, mpi, opencl, or hip"
    echo "--perf: 0=disable, 1=core, 3=icache, 4=dcache, 5=l2cache, 6=l3cache, 7=mem,"
    echo "        11=tcu, 12=raster, 13=tex, 14=om, 15=rtu, 16=dxa, all=every class the build has"
    echo "--nohup: build and run in temp directory"
}

add_option() {
    if [ -n "$1" ]; then
        echo "$1 $2"
    else
        echo "$2"
    fi
}

DEFAULTS() {
    DRIVER=simx
    TARGET=
    APP=sgemm
    DEBUG=0
    DEBUG_LEVEL=0
    SCOPE=0
    VCD=0
    SAIF=0
    HAS_ARGS=0
    HAS_NP=0
    PERF_CLASS=0
    CONFIGS="$CONFIGS"
    SIM_TOOL="$SIM_TOOL"
    SIM_TOOL_ARG=0
    TEMPBUILD=0
    LOGFILE=run.log
    VCD_FILE=$PWD/trace.vcd
    SAIF_FILE=$PWD/trace.saif
}

parse_args() {
    DEFAULTS
    for i in "$@"; do
        case $i in
            --driver=*) DRIVER=${i#*=} ;;
            --profile=*) export PROFILE=${i#*=} ;;
            --target=*) TARGET=${i#*=} ;;
            --sim_tool=*) SIM_TOOL=${i#*=}; SIM_TOOL_ARG=1 ;;
            --app=*)    APP=${i#*=} ;;
            --clusters=*) CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_NUM_CLUSTERS=${i#*=}") ;;
            --cores=*)  CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_NUM_CORES=${i#*=}") ;;
            --warps=*)  CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_NUM_WARPS=${i#*=}") ;;
            --threads=*) CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_NUM_THREADS=${i#*=}") ;;
            --l2cache)  CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_L2_ENABLE") ;;
            --l3cache)  CONFIGS=$(add_option "$CONFIGS" "-DVX_CFG_L3_ENABLE") ;;
            --perf=*)   CONFIGS=$(add_option "$CONFIGS" "-DPERF_ENABLE"); PERF_CLASS=${i#*=} ;;
            --debug=*)  DEBUG=1; DEBUG_LEVEL=${i#*=} ;;
            --scope)    SCOPE=1 ;;
            --vcd)      VCD=1 ;;
            --saif)     SAIF=1 ;;
            --vcd_file=*)  VCD_FILE=${i#*=} ;;
            --saif_file=*) SAIF_FILE=${i#*=} ;;
            --args=*)   HAS_ARGS=1; ARGS=${i#*=} ;;
            --np=*)     HAS_NP=1; NP=${i#*=} ;;
            --log=*)    LOGFILE=${i#*=} ;;
            --nohup)    TEMPBUILD=1 ;;
            --help)     show_help; exit 0 ;;
            --*)        echo "Invalid argument: $i"; show_usage; exit 1 ;;
            *)          show_usage; exit 1 ;;
        esac
    done
}

set_driver_path() {
    case $DRIVER in
        gpu) DRIVER_PATH="" ;;
        simx|rtlsim|opae|xrt|aved|kria|firesim|foldsim) DRIVER_PATH="$ROOT_DIR/sw/runtime/$DRIVER" ;;
        *) echo "Invalid driver: $DRIVER"; exit 1 ;;
    esac
}

set_app_path() {
    if [ -d "$APP" ]; then
        APP_PATH="$APP"
    elif [ -d "$ROOT_DIR/tests/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/$APP"
    elif [ -d "$ROOT_DIR/tests/regression/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/regression/$APP"
    elif [ -d "$ROOT_DIR/tests/raytracing/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/raytracing/$APP"
    elif [ -d "$ROOT_DIR/tests/graphics/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/graphics/$APP"
    elif [ -d "$ROOT_DIR/tests/mpi/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/mpi/$APP"
    elif [ -d "$ROOT_DIR/tests/opencl/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/opencl/$APP"
    elif [ -d "$ROOT_DIR/tests/hip/$APP" ]; then
        APP_PATH="$ROOT_DIR/tests/hip/$APP"
    else
        echo "Application folder not found: $APP"
        exit 1
    fi
}

build_driver() {
    local cmd_opts=""
    [ $DEBUG -ne 0 ] && cmd_opts=$(add_option "$cmd_opts" "DEBUG=$DEBUG_LEVEL")
    [ $SCOPE -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "SCOPE=1")
    [ $VCD -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "VCD=1")
    [ $SAIF -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "SAIF=1")
    [ -n "$TARGET" ] && cmd_opts=$(add_option "$cmd_opts" "TARGET=$TARGET")
    [ -n "$SIM_TOOL" ] && cmd_opts=$(add_option "$cmd_opts" "SIM_TOOL=$SIM_TOOL")
    [ $TEMPBUILD -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "VORTEX_RT_LIB=\"$TEMPDIR\"")
    [ -n "$CONFIGS" ] && cmd_opts=$(add_option "$cmd_opts" "CONFIGS=\"$CONFIGS\"")
    # Through the app's Makefile, not the driver's: an app resolves its own
    # CONFIGS defaults, and a driver built from the caller's CONFIGS alone is a
    # different model that the run then discards and rebuilds.
    cmd_opts=$(add_option "$cmd_opts" "make -C \"$APP_PATH\" runtime-$DRIVER > /dev/null")
    echo "Running: $cmd_opts"
    local t0 t1 secs
    t0=$(date +%s.%N)
    eval "$cmd_opts"
    status=$?
    t1=$(date +%s.%N)
    # The driver build's time (an up-to-date driver takes about none), on a
    # line of its own and, with VX_BUILD_TIMES=<file>, as a row of that file:
    # driver, engine, seconds, exit status, app, CONFIGS.
    secs=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }')
    echo "driver build: $DRIVER (${SIM_TOOL:-verilator}) ${secs} s, status $status"
    if [ -n "${VX_BUILD_TIMES:-}" ]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$DRIVER" "${SIM_TOOL:-verilator}" "$secs" "$status" \
            "$(basename "$APP_PATH")" "$CONFIGS" >> "$VX_BUILD_TIMES"
    fi
    if [ $status -ne 0 ]; then
        echo "Error building driver: $DRIVER (via $APP_PATH)"
        exit $status
    fi
}

run_app() {
    local cmd_opts=""
    [ $DEBUG -ne 0 ] && cmd_opts=$(add_option "$cmd_opts" "DEBUG=$DEBUG_LEVEL")
    # The test target rebuilds the runtime; SCOPE must be propagated here
    # too, else it relinks libvortex without -DSCOPE and the scope drains
    # are silently compiled out.
    [ $SCOPE -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "SCOPE=1")
    # VCD and SAIF must be propagated here too: the test target rebuilds the
    # model, so without them it is relinked without --trace/--trace-saif and
    # no waveform or SAIF is written (mirrors the SCOPE note above).
    [ $VCD -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "VCD=1")
    [ $SAIF -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "SAIF=1")
    [ -n "$TARGET" ] && cmd_opts=$(add_option "$cmd_opts" "TARGET=$TARGET")
    [ -n "$SIM_TOOL" ] && cmd_opts=$(add_option "$cmd_opts" "SIM_TOOL=$SIM_TOOL")
    [ $TEMPBUILD -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "VORTEX_RT_LIB=\"$TEMPDIR\"")
    [ $HAS_ARGS -eq 1 ] && cmd_opts=$(add_option "$cmd_opts" "OPTS=\"$ARGS\"")
    [ -n "$CONFIGS" ] && cmd_opts=$(add_option "$cmd_opts" "CONFIGS=\"$CONFIGS\"")
    cmd_opts=$(add_option "$cmd_opts" "make -C \"$APP_PATH\" run-$DRIVER")
    [ $DEBUG -ne 0 ] && cmd_opts=$(add_option "$cmd_opts" "> $LOGFILE 2>&1")
    echo "Running: $cmd_opts"
    eval "$cmd_opts"
    status=$?
    # A debug run sends everything to the log, so a failure would otherwise
    # surface as a bare exit code with no output at all -- the reason is in a
    # file the caller never sees. Echo the tail on the way out.
    if [ $status -ne 0 ] && [ $DEBUG -ne 0 ] && [ -f "$LOGFILE" ]; then
        echo "--- $LOGFILE (last 100 lines) ---"
        tail -100 "$LOGFILE"
        echo "--- end $LOGFILE ---"
    fi
    return $status
}

main() {
    parse_args "$@"
    set_driver_path
    set_app_path

    if [ $SAIF -eq 1 ] && [ "$DRIVER" = "simx" ]; then
        echo "Error: SAIF is not supported with the simx driver"
        exit 1
    fi

    if [ $VCD -eq 1 ] && [ "$DRIVER" = "simx" ]; then
        echo "Error: VCD is not supported with the simx driver"
        exit 1
    fi

    # execute on default installed GPU
    if [ "$DRIVER" = "gpu" ]; then
        run_app
        exit $?
    fi

    if [ -n "$CONFIGS" ]; then
        echo "CONFIGS=$CONFIGS"
    fi

    # An engine the environment names (SIM_TOOL, e.g. the one a CI run selects
    # for its rtlsim cells) yields to Verilator for a run that needs what only
    # Verilator has. One named by --sim_tool stays: its build reports the
    # conflict.
    if [ -n "$SIM_TOOL" ] && [ "$SIM_TOOL" != verilator ] && [ $SIM_TOOL_ARG -eq 0 ] \
       && { [ $DEBUG -ne 0 ] || [ $SCOPE -eq 1 ] || [ $VCD -eq 1 ] || [ $SAIF -eq 1 ]; }; then
        echo "SIM_TOOL=$SIM_TOOL from the environment has no debug trace, scope or waveform: this run uses verilator"
        SIM_TOOL=verilator
    fi

    export VORTEX_PROFILING=$PERF_CLASS
    export VCD_FILE=$VCD_FILE
    export SAIF_FILE=$SAIF_FILE

    make -C "$ROOT_DIR/sw/runtime/stub" > /dev/null

    if [ $TEMPBUILD -eq 1 ]; then
        # setup temp directory
        TEMPDIR=$(mktemp -d)
        mkdir -p "$TEMPDIR"
        # build stub driver
        echo "Running: DESTDIR=$TEMPDIR make -C $ROOT_DIR/sw/runtime/stub"
        DESTDIR="$TEMPDIR" make -C $ROOT_DIR/sw/runtime/stub > /dev/null
        # stage a per-invocation copy of the app dir so concurrent trials do not
        # race on the shared `config.stamp` / build artifacts. Keep it as a
        # sibling of the original so relative paths (`../../..`, `../common.mk`)
        # still resolve.
        STAGED_APP="${APP_PATH%/}.trial.$$.$(date +%N)"
        cp -r "$APP_PATH" "$STAGED_APP"
        APP_PATH="$STAGED_APP"
        # register tempdir + staged app cleanup on exit
        trap "rm -rf $TEMPDIR $STAGED_APP" EXIT
    fi

    build_driver
    run_app
    status=$?

    exit $status
}

main "$@"