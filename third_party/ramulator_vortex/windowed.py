# SPDX-License-Identifier: Apache-2.0
"""Build a second registration of the pinned Ramulator controller with configurable queues."""
from pathlib import Path
import sys

source, license_file = map(Path, sys.argv[1:])
controller = source.read_text().replace("GenericDRAMController", "WindowedDRAMController")
name = 'WindowedDRAMController, "Generic"'
init = "void init() override {"
if controller.count(name) != 1 or controller.count(init) != 1:
    sys.exit("Ramulator's Generic controller changed. Check the window parameters before building.")
controller = controller.replace(name, 'WindowedDRAMController, "Windowed"')
controller = controller.replace(init, init + """
      m_read_buffer.max_size = param<int>("read_buffer_size").default_val(32);
      m_write_buffer.max_size = param<int>("write_buffer_size").default_val(32);""")
for line in license_file.read_text().splitlines():
    print("//", line)
print(controller)
