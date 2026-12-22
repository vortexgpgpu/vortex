# fpga_image baselines

Card cycles of the U55C direct-mode image (`ci/fpga_image_gate.py`), one file
per profile: `<profile>.json`, holding the image's `config_hash` (platform,
clock, profile, xlen, resolved configuration, toolchain), its kernel clock
slack, and each workload's cycles and instructions under the workload's own
hash.

Written only by `ci/fpga_image_gate.py --update-baseline` on a run that built,
closed its clock and passed every workload on the card (X-EV-1); never edited
by hand. Until `u55c.json` is recorded the gate reads NO-BASELINE: the build,
clock and run checks still gate, the cycle band does not.
