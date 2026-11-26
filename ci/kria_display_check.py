#!/usr/bin/env python3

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

"""Run the display app on kriasim and check every frame on the video pins.

The app checks the CRC the display engine reports a few frames after each
flip; this checks the frames in between, as kriasim's video sink saw them
(VORTEX_DISPLAY_LOG). Each frame must be one the app reported (the border or a
presented buffer), every mode must start on the border, and within a mode the
output may only move forward through the presents, never back to the border
or to an earlier buffer.

Usage, from a build directory:  ci/kria_display_check.py [blackbox args...]
"""

import os
import re
import subprocess
import sys

REPORT = re.compile(r"^(?P<name>[^:]+): frame=\d+ crc=(?P<crc>0x[0-9a-f]{8})$")


def main():
    log = os.path.abspath("kria_display_frames.log")
    if os.path.exists(log):
        os.remove(log)
    env = dict(os.environ, VORTEX_DISPLAY_LOG=log)
    argv = ["./ci/blackbox.sh", "--driver=kria", "--app=display"] + sys.argv[1:]
    proc = subprocess.run(argv, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace")
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        print("kria display check: the app failed ({})".format(proc.returncode))
        return 1

    reported = []
    for line in proc.stdout.splitlines():
        m = REPORT.match(line.strip())
        if m:
            reported.append((m.group("name"), int(m.group("crc"), 16)))
    border = [crc for name, crc in reported if name == "border"]
    if not border:
        print("kria display check: the app reported no border frame")
        return 1
    order = {}
    for i, (_, crc) in enumerate(reported):
        order.setdefault(crc, i)

    with open(log) as f:
        frames = [line.split() for line in f if line.strip()]
    if not frames:
        print("kria display check: the video sink saw no frame")
        return 1

    errors = 0
    mode = None
    last = None
    for index, restarts, size, crc in frames:
        crc = int(crc, 16)
        if crc not in order:
            print("kria display check: frame {} ({}, crc 0x{:08x}) is neither the border "
                  "nor a presented buffer".format(index, size, crc))
            errors += 1
            continue
        if restarts != mode:
            mode = restarts
            last = None
            if crc != border[0]:
                print("kria display check: frame {} starts a mode on crc 0x{:08x}, not the "
                      "border".format(index, crc))
                errors += 1
        if last is not None and crc == border[0]:
            print("kria display check: frame {} falls back to the border".format(index))
            errors += 1
        if last is not None and crc != border[0] and order[crc] < order[last]:
            print("kria display check: frame {} goes back to an earlier buffer "
                  "(crc 0x{:08x})".format(index, crc))
            errors += 1
        if crc != border[0]:
            last = crc

    print("kria display check: {} frames on the pins, {} errors".format(len(frames), errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
