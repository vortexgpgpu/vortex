ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

all: stub rtlsim simx opae xrt aved kria

vm: stub simx

stub:
	$(MAKE) -C stub

simx:
	$(MAKE) -C simx

rtlsim:
	$(MAKE) -C rtlsim

opae:
	$(MAKE) -C opae

xrt:
	$(MAKE) -C xrt

aved:
	$(MAKE) -C aved

kria:
	$(MAKE) -C kria

clean:
	$(MAKE) -C stub clean
	$(MAKE) -C simx clean
	$(MAKE) -C rtlsim clean
	$(MAKE) -C opae clean
	$(MAKE) -C xrt clean
	$(MAKE) -C aved clean
	$(MAKE) -C kria clean

.PHONY: all stub simx rtlsim opae xrt aved kria clean