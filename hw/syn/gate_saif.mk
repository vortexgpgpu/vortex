# Gate-level SAIF, shared by the synthesis flows (hw/syn/yosys, hw/syn/xilinx/dut).
#
# gate-sim builds the flow's mapped netlist with a testbench under Verilator and
# runs it; the testbench instantiates the netlist top (instance GATE_DUT_INSTANCE)
# and calls $dumpfile("$(GATE_SAIF_RAW)") and $dumpvars. gate-saif slices the DUT
# out of that SAIF and re-roots it at TOP_LEVEL_ENTITY, so the flow's power
# analysis reads it with no SAIF_INST.
#
# User variables:
#   TB_FILELIST        testbench filelist (Verilator -f), required
#   TB_TOP             testbench top module (default tb)
#   GATE_DUT_INSTANCE  DUT instance path in the testbench (default dut)
#   SIM_ARGS           run-time arguments of the testbench (plusargs)
#   GATE_SIM_FLAGS     extra Verilator arguments
#   GATE_SAIF          output SAIF (default <GATE_DIR>/gate.saif)
#
# Set by the including flow, which also adds the prerequisites that produce the
# netlist to gate-sim:
#   GATE_DIR           directory the simulation runs in
#   GATE_NETLIST       the netlist to simulate
#   GATE_VL_FLAGS      Verilator arguments of the flow: cell models, lint waivers
#   GATE_FILTER_FLAGS  extra saif_filter.py arguments

TB_TOP ?= tb
TB_FILELIST ?=
SIM_ARGS ?=
GATE_SIM_FLAGS ?=
GATE_DUT_INSTANCE ?= dut
GATE_SAIF_RAW ?= gate_raw.saif
GATE_SAIF ?= $(abspath $(GATE_DIR)/gate.saif)

gate-sim:
	@if [ -z "$(TB_FILELIST)" ]; then echo "ERROR: TB_FILELIST is required for gate-sim" >&2; exit 1; fi
	mkdir -p $(GATE_DIR)/gate_obj
	$(VERILATOR) --binary --timing --trace-saif --trace-underscore --trace-depth 99 \
		-Wno-fatal -Wno-SPECIFYIGN \
		--top-module $(TB_TOP) --Mdir $(abspath $(GATE_DIR)/gate_obj) \
		$(GATE_SIM_FLAGS) $(GATE_VL_FLAGS) \
		$(abspath $(GATE_NETLIST)) -f $(abspath $(TB_FILELIST))
	cd $(GATE_DIR); ./gate_obj/V$(TB_TOP) $(SIM_ARGS)
	@test -s $(GATE_DIR)/$(GATE_SAIF_RAW) || { \
		echo "ERROR: $(GATE_DIR)/$(GATE_SAIF_RAW) was not produced; the testbench must call \$$dumpfile(\"$(GATE_SAIF_RAW)\") and \$$dumpvars" >&2; exit 1; }

gate-saif: gate-sim
	$(SCRIPT_DIR)/saif_filter.py --instance $(GATE_DUT_INSTANCE) \
		--top $(TOP_LEVEL_ENTITY) --rename-root $(GATE_FILTER_FLAGS) \
		-o $(GATE_SAIF) $(GATE_DIR)/$(GATE_SAIF_RAW)
	@echo "Gate-level SAIF: $(GATE_SAIF)"

.PHONY: gate-sim gate-saif
