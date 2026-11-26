# Out-of-tree build of vortex-kria.ko.
#
#   On the board:   make
#   Cross build:    make KDIR=<headers> ARCH=arm64 CROSS_COMPILE=<prefix>
#
# A cross build from the board's headers package needs host builds of the
# headers' build tools first (host_tools.sh); see README.md.

KDIR ?= /lib/modules/$(shell uname -r)/build

all: modules

modules:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean

.PHONY: all modules clean
