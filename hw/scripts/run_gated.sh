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

# Runs a command beside a check that runs in the background, and fails when
# either fails: the command is stopped as soon as the check fails, and a
# command that ends first waits for the check.
#
#   run_gated.sh <status file> <command...>
#
# The check writes its exit status to <status file> when it ends.

set -u
status=$1
shift

failed() { [ -f "$status" ] && [ "$(cat "$status")" != 0 ]; }

# Its own process group, so stopping it stops every tool it started.
setsid "$@" &
pid=$!
trap 'kill -TERM -- -$pid 2>/dev/null; exit 130' INT TERM

while kill -0 $pid 2>/dev/null; do
    if failed; then
        echo "ERROR: the check failed (status $(cat "$status") in $status): stopping $1" >&2
        kill -TERM -- -$pid 2>/dev/null
        wait $pid
        exit 1
    fi
    sleep 1
done
wait $pid
rc=$?

while [ ! -f "$status" ]; do
    sleep 1
done
if failed; then
    echo "ERROR: the check failed (status $(cat "$status") in $status)" >&2
    exit 1
fi
exit $rc
