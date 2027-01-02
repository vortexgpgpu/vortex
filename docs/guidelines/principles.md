# Principles

Vortex is a GPU that many configurations share. It is written twice, as RTL and as the SimX model, and maintained by a small team. These principles decide what good code means here. Every rule in the modules traces to one of them, and where no rule applies, the author decides by them.

1. **Area first, then performance.**
   - A feature pays for itself: its cycles gain justifies its area and logic depth.
   - With a feature's knob off, the design costs exactly what it cost before.
   - The ASIC flow is the target: it decides what a change costs in area and Fmax. The FPGA is a test platform, and its numbers are secondary.
   - *Why:* every configuration carries every shared change, and Fmax is set by the deepest path anyone adds.

2. **Align with mainstream GPUs and their software stacks.**
   - For hardware, choose what NVIDIA, then AMD, would build, and name the analogue.
   - For APIs and drivers, choose what CUDA, HIP, OpenCL and Vulkan do.
   - *Why:* familiar designs are easier to review, to program and to compare against.

3. **Isolation keeps the design elastic.**
   - Features attach at extension points, not inside the shared pipeline.
   - Software, hardware and simulator layers stay apart.
   - Units talk only through their interfaces and ports.
   - *Why:* each change stays local, so the next change stays cheap.

4. **SimX and RTL are one design in two languages.**
   - SimX models the hardware the RTL builds, cycle for cycle where `sim_gate` measures it.
   - A change to either side lands with the other.
   - *Why:* SimX is where architecture is explored and where RTL bugs are localised. A model that drifts misleads both.

5. **Evidence over argument.**
   - Cost and benefit claims come with measurements: Beacon, `sim_gate`, host instruction counts.
   - Run only the checks whose outcome the change can move.
   - *Why:* plausible stories have been wrong often enough, and tests are expensive.

6. **Root cause over symptom.**
   - A bug is fixed where it lives.
   - A regression is fixed in the commit that caused it, or proven inherent there.
   - *Why:* a compensating fix elsewhere hides the cause and makes the next bisect impossible.

7. **Simple and self-documenting.**
   - Prefer the smallest design that meets the goal, names that need no comment, and APIs that read correctly at first sight.
   - Do not build abstractions for hypothetical needs.
   - *Why:* code is read and changed far more often than it is written.

8. **Correct in every supported configuration.**
   - A change holds at XLEN 32 and 64, at every parameter value the configuration allows, and at the edges (one warp, one lane, one slot, full queues).
   - *Why:* defaults hide edge-configuration bugs until someone builds the edge.
