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
presented buffer), every mode must start on the border (in any mode's size), and within a mode the
output may only move forward through the presents, never back to the border
or to an earlier buffer. In a mode that shows immediate presents (reports
named "immediate <n>"), a frame may also be torn: whole lines of one presented
image above whole lines of the next one, at any line boundary.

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
    return check(proc.stdout, log)


def check(app_output, log):
    """Check the frames in the sink's log against the app's reports."""
    reported = []
    for line in app_output.splitlines():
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

    # Each image's lines, from a frame on the pins that shows it whole.
    lines_of = {}
    for frame in frames:
        if len(frame) > 4 and int(frame[3], 16) in order:
            lines_of.setdefault(int(frame[3], 16), frame[4].split(","))
    # Modes that show immediate presents may tear between consecutive ones.
    immediate = [crc for name, crc in reported if re.fullmatch(r"immediate \d+", name)]
    tearing_modes = {frame[1] for frame in frames if int(frame[3], 16) in set(immediate)}

    def torn(frame):
        """The (old, new) images a torn frame is made of, or None."""
        if frame[1] not in tearing_modes or len(frame) < 5:
            return None
        lines = frame[4].split(",")
        for old, new in zip(immediate, immediate[1:]):
            top, bottom = lines_of.get(old), lines_of.get(new)
            if top is None or bottom is None or len(top) != len(lines) or len(bottom) != len(lines):
                continue
            for split in range(1, len(lines)):
                if lines[:split] == top[:split] and lines[split:] == bottom[split:]:
                    return old, new
        return None

    # The border is one colour; its CRC depends on the mode's size, and the
    # app reports it for one mode only.
    border_colors = {frame[5] for frame in frames
                     if len(frame) > 5 and int(frame[3], 16) == border[0] and frame[5] != "-"}

    def is_border(frame, crc):
        return crc == border[0] or (len(frame) > 5 and frame[5] in border_colors)

    errors = 0
    tears = 0
    mode = None
    last = None
    for frame in frames:
        index, restarts, size, crc = frame[:4]
        crc = int(crc, 16)
        if is_border(frame, crc):
            crc = border[0]
        shown = crc
        if crc not in order:
            pair = torn(frame)
            if pair is None:
                print("kria display check: frame {} ({}, crc 0x{:08x}) is neither the border "
                      "nor a presented buffer{}".format(
                          index, size, crc,
                          ", nor a tear between two consecutive immediate presents"
                          if restarts in tearing_modes else ""))
                errors += 1
                continue
            tears += 1
            if last is not None and order[pair[0]] < order[last]:
                print("kria display check: torn frame {} goes back to an earlier buffer".format(index))
                errors += 1
            shown = pair[1]
        if restarts != mode:
            mode = restarts
            last = None
            if crc != border[0]:
                print("kria display check: frame {} starts a mode on crc 0x{:08x}, not the "
                      "border".format(index, crc))
                errors += 1
        if last is not None and shown == border[0]:
            print("kria display check: frame {} falls back to the border".format(index))
            errors += 1
        if last is not None and shown != border[0] and order[shown] < order[last]:
            print("kria display check: frame {} goes back to an earlier buffer "
                  "(crc 0x{:08x})".format(index, crc))
            errors += 1
        if shown != border[0]:
            last = shown

    print("kria display check: {} frames on the pins ({} torn), {} errors".format(
        len(frames), tears, errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
