# Link flags for a device kernel image. Included by the test makefiles; a
# driver that builds kernels itself links with the same flags.
#
# The image is a static position-independent executable linked at
# STARTUP_ADDR. Its address words keep their link-time values
# (--apply-dynamic-relocs), so it runs as is there, and the runtime can place
# it anywhere else by rebasing the words vxbin.py records. Read-only tables may
# hold such words (-z notext): the host rebases them before the upload. There
# is no RELRO segment on the device (-z norelro). lld is the toolchain's linker
# that links -pie for RISC-V ELF targets.
#
# Expects XLEN and VORTEX_HOME.

ifeq ($(XLEN),64)
STARTUP_ADDR ?= 0x180000000
else
STARTUP_ADDR ?= 0x80000000
endif

VX_KERNEL_LDFLAGS = -fuse-ld=lld -Wl,-pie,--no-dynamic-linker,--apply-dynamic-relocs,-z,notext,-z,norelro \
                    -Wl,-Bstatic,--gc-sections,-T,$(VORTEX_HOME)/sw/kernel/scripts/link$(XLEN).ld,--defsym=STARTUP_ADDR=$(STARTUP_ADDR)
