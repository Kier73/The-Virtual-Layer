CC ?= gcc
CLANG ?= clang
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror
RVFLAGS := --target=riscv32-none-elf -march=rv32im -mabi=ilp32 -ffreestanding -fno-builtin -nostdlib -fuse-ld=lld -Wl,--no-relax,-T,guest/app.ld
BOOTFLAGS := --target=i386-none-elf -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -mno-sse -mno-mmx -O2 -Wall -Wextra -Werror

ELFS := build/affine_loop.elf build/xorshift_loop.elf build/nonaffine_mul.elf build/mixed_ring.elf

.PHONY: all test boot boot-test clean

all: build/vl-rv32-runner $(ELFS) boot

build:
	mkdir -p build

build/vl-rv32-runner: src/rv32_vm.c src/rv32_vm.h src/runner.c | build
	$(CC) $(CFLAGS) -Isrc src/rv32_vm.c src/runner.c -o $@

build/%.elf: guest/%.S guest/app.ld | build
	$(CLANG) $(RVFLAGS) $< -o $@

boot: build/vl-boot.elf

build/vl-boot.elf: boot/start.S boot/kernel.c boot/embed.S boot/link.ld src/rv32_vm.c src/rv32_vm.h build/affine_loop.elf build/xorshift_loop.elf | build
	$(CLANG) $(BOOTFLAGS) -Isrc -nostdlib -static -fuse-ld=lld -Wl,-no-pie,-T,boot/link.ld boot/start.S boot/kernel.c boot/embed.S src/rv32_vm.c -o $@

test: build/vl-rv32-runner $(ELFS)
	python3 test_differential_c.py

boot-test: boot
	python3 test_boot_qemu.py

clean:
	rm -rf build
