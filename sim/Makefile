ROOT_DIR := $(realpath ..)
include $(ROOT_DIR)/config.mk

all: simx rtlsim opaesim xrtsim

simx:
	$(MAKE) -C simx

rtlsim:
	$(MAKE) -C rtlsim

opaesim:
	$(MAKE) -C opaesim

xrtsim:
	$(MAKE) -C xrtsim

# Not in `all`: like avedsim, it is built on demand by its runtime backend.
kriasim:
	$(MAKE) -C kriasim

clean:
	$(MAKE) -C simx clean
	$(MAKE) -C rtlsim clean
	$(MAKE) -C opaesim clean
	$(MAKE) -C xrtsim clean
	$(MAKE) -C kriasim clean

.PHONY: all simx rtlsim opaesim xrtsim kriasim clean