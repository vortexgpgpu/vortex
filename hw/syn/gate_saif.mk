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

# Gate-level SAIF, shared by the synthesis backends that annotate power with
# it (hw/syn/yosys, hw/syn/xilinx/dut): simulate the mapped netlist with
# Verilator under a testbench, then cut the DUT's activity out of the SAIF and
# re-root it at TOP_LEVEL_ENTITY.
#
# User variables:
#   TB_FILELIST        Verilator filelist of the testbench (required). The
#                      testbench instantiates the netlist top as
#                      GATE_DUT_INSTANCE and calls $dumpfile("$(GATE_SAIF_RAW)")
#                      and $dumpvars.
#   TB_TOP             testbench top module (default tb)
#   GATE_DUT_INSTANCE  DUT instance path in the testbench (default dut)
#   SIM_ARGS           runtime arguments of the simulation
#   GATE_SIM_FLAGS     extra Verilator arguments
#   GATE_SAIF          output SAIF (default $(GATE_DIR)/gate.saif)
#
# Set by the including makefile, before this file: GATE_DIR (run directory),
# GATE_NETLIST (netlist to simulate; the backend adds what makes it as a
# prerequisite of gate-sim), GATE_MODELS
# (Verilator arguments for the cell models), and optionally GATE_VL_FLAGS
# (backend Verilator flags), GATE_SAIF_FLAGS (backend saif_filter.py flags) and
# GATE_CHECK (a recipe line run first).

TB_TOP            ?= tb
TB_FILELIST       ?=
SIM_ARGS          ?=
GATE_SIM_FLAGS    ?=
GATE_DUT_INSTANCE ?= dut
GATE_SAIF_RAW     ?= gate_raw.saif
GATE_SAIF         ?= $(abspath $(GATE_DIR)/gate.saif)

gate-sim:
	$(GATE_CHECK)
	@if [ -z "$(TB_FILELIST)" ]; then echo "ERROR: TB_FILELIST is required for gate-sim" >&2; exit 1; fi
	mkdir -p $(GATE_DIR)/gate_obj
	$(VERILATOR) --binary --timing --trace-saif --trace-underscore --trace-depth 99 \
		-Wno-fatal -Wno-SPECIFYIGN $(GATE_VL_FLAGS) \
		--top-module $(TB_TOP) --Mdir $(abspath $(GATE_DIR)/gate_obj) \
		$(GATE_SIM_FLAGS) $(GATE_MODELS) \
		$(abspath $(GATE_NETLIST)) -f $(abspath $(TB_FILELIST))
	rm -f $(GATE_DIR)/$(GATE_SAIF_RAW)
	cd $(GATE_DIR); ./gate_obj/V$(TB_TOP) $(SIM_ARGS)
	@test -s $(GATE_DIR)/$(GATE_SAIF_RAW) || { \
		echo "ERROR: $(GATE_DIR)/$(GATE_SAIF_RAW) was not produced; the testbench must call \$$dumpfile(\"$(GATE_SAIF_RAW)\") and \$$dumpvars" >&2; exit 1; }

gate-saif: gate-sim
	$(VORTEX_HOME)/hw/scripts/saif_filter.py --instance $(GATE_DUT_INSTANCE) \
		--top $(TOP_LEVEL_ENTITY) --rename-root $(GATE_SAIF_FLAGS) \
		-o $(GATE_SAIF) $(GATE_DIR)/$(GATE_SAIF_RAW)
	@echo "Gate-level SAIF: $(GATE_SAIF)"

.PHONY: gate-sim gate-saif
