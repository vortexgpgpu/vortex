# Out-of-tree build of vortex-kria.ko.
#
#   On the board:   make [XLNX_DRM_INC=<dir>]
#   Cross build:    make KDIR=<headers> ARCH=arm64 CROSS_COMPILE=<prefix> CC=<prefix>gcc
#
# XLNX_DRM_INC names drivers/gpu/drm/xlnx of the kernel's source
# (kernel_src.sh) and adds the DisplayPort KMS CRTC. A cross build from the
# board's headers package needs host builds of the headers' build tools first
# (host_tools.sh); see README.md.

KDIR ?= /lib/modules/$(shell uname -r)/build

all: modules

modules:
	$(MAKE) -C $(KDIR) M=$(CURDIR) XLNX_DRM_INC=$(XLNX_DRM_INC) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean

.PHONY: all modules clean
