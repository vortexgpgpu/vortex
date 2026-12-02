# Verilog Coding Guidelines

The Verilog rules live in modules under [guidelines/](guidelines/README.md). Start with the [principles](guidelines/principles.md) and the [hard rules](guidelines/hard_rules.md). This page maps the former sections to their modules, so older links still land.

## 1. Indentation
[verilog/style.md](guidelines/verilog/style.md) V-STY-1.

## 2. Naming & Style
[shared/comments_naming.md](guidelines/shared/comments_naming.md) X-NAM-1.

## 3. Logic Organization
[verilog/style.md](guidelines/verilog/style.md) V-STY-1, V-STY-2.

## 4. Interfaces
[verilog/interfaces.md](guidelines/verilog/interfaces.md) V-IF-1, V-IF-2, V-HS-1…4.

## 5. Handling Warnings
[verilog/style.md](guidelines/verilog/style.md) V-STY-5, V-STY-6.

## 6. Assertions
[verilog/interfaces.md](guidelines/verilog/interfaces.md) V-AS-1.

## 7. Using `ifdef
[shared/configuration.md](guidelines/shared/configuration.md) X-CFG-1, X-CFG-3.

## 8. Trace Macros
[verilog/style.md](guidelines/verilog/style.md) V-STY-4.

## 9. Comment Content & Intent
[shared/comments_naming.md](guidelines/shared/comments_naming.md) X-CMT-1, X-CMT-2.

## 10. Combinational Logic Depth & Timing Closure
[verilog/timing_area.md](guidelines/verilog/timing_area.md) V-TA-1.

## 11. Reuse the Hardware IP Library
[verilog/timing_area.md](guidelines/verilog/timing_area.md) V-LIB-1…3.

## 12. Module & Interface Declarations & Instantiations
[verilog/style.md](guidelines/verilog/style.md) V-STY-3.

## 13. Pipeline Isolation
[verilog/pipeline_isolation.md](guidelines/verilog/pipeline_isolation.md).

### 13.1 The shared pipeline
[verilog/pipeline_isolation.md, The shared pipeline](guidelines/verilog/pipeline_isolation.md#the-shared-pipeline).

### 13.2 Extension points
[verilog/pipeline_isolation.md, Extension points](guidelines/verilog/pipeline_isolation.md#extension-points).

### 13.3 Rules
[verilog/pipeline_isolation.md](guidelines/verilog/pipeline_isolation.md) V-ISO-1…5; the SimX side is [cpp/simx_modelling.md](guidelines/cpp/simx_modelling.md) C-SIM-2.

### 13.4 The exception bar
[verilog/pipeline_isolation.md](guidelines/verilog/pipeline_isolation.md) V-ISO-6.

## Clocks, resets and power
[verilog/clocks_resets_power.md](guidelines/verilog/clocks_resets_power.md) V-CRP-1…10.

## Forward progress
[verilog/forward_progress.md](guidelines/verilog/forward_progress.md) V-FP-1…3.
