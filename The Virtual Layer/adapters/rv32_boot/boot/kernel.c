#include "rv32_vm.h"

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) {
        p[i] = (uint8_t)c;
        __asm__ volatile("" ::: "memory");
    }
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
        __asm__ volatile("" ::: "memory");
    }
    return dst;
}

extern const uint8_t affine_elf_start[], affine_elf_end[];
extern const uint8_t xorshift_elf_start[], xorshift_elf_end[];

static uint8_t mem_step[VL_RV_MEM_SIZE];
static uint8_t mem_lift[VL_RV_MEM_SIZE];
static VlRv32Vm vm_step, vm_lift;

static void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" :: "a"(val), "Nd"(port));
}

static uint8_t inb(uint16_t port) {
    uint8_t val;
    __asm__ volatile("inb %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}

static void uart_init(void) {
    outb(0x3f9, 0x00);
    outb(0x3fb, 0x80);
    outb(0x3f8, 0x01);
    outb(0x3f9, 0x00);
    outb(0x3fb, 0x03);
    outb(0x3fa, 0xc7);
    outb(0x3fc, 0x03);
}

static void uart_putc(uint8_t c) {
    while (!(inb(0x3fd) & 0x20)) {}
    outb(0x3f8, c);
}

static uint8_t uart_getc(void) {
    while (!(inb(0x3fd) & 0x01)) {}
    return inb(0x3f8);
}

static void uart_puts(const char *s) {
    while (*s) uart_putc((uint8_t)*s++);
}

static int verify_embedded(const uint8_t *start, const uint8_t *end, int expected_kind) {
    size_t len = (size_t)(end - start);
    if (vl_rv32_load_elf(&vm_step, mem_step, start, len) != 0) return -1;
    if (vl_rv32_load_elf(&vm_lift, mem_lift, start, len) != 0) return -2;
    if (vl_rv32_run(&vm_step, 10000000ull, 0) != 0) return -3;
    if (vl_rv32_run(&vm_lift, 10000000ull, 1) != 0) return -4;
    for (int i = 0; i < 32; i++) {
        if (vm_step.r[i] != vm_lift.r[i]) return -5;
    }
    if (vl_rv32_mem_fnv1a(&vm_step) != vl_rv32_mem_fnv1a(&vm_lift)) return -6;
    if (vm_lift.lifts_applied == 0 || (int)vm_lift.last_lift_kind != expected_kind) return -7;
    if (vm_lift.work_units >= vm_step.work_units) return -8;
    return 0;
}

void kmain(uint32_t magic) {
    uart_init();
    if (magic != 0x2badb002u) {
        uart_puts("ERR:BAD_MULTIBOOT_MAGIC\r\n");
        return;
    }
    uart_puts("THE VIRTUAL LAYER MULTIBOOT KERNEL ONLINE\r\n");
    if (verify_embedded(affine_elf_start, affine_elf_end, VL_LIFT_Z2_32_AFFINE) == 0 &&
        verify_embedded(xorshift_elf_start, xorshift_elf_end, VL_LIFT_F2_LINEAR) == 0) {
        uart_puts("VL-BOOT LIFT PARITY PASS\r\n");
    } else {
        uart_puts("VL-BOOT LIFT PARITY FAIL\r\n");
        return;
    }
    uart_puts("vl-boot> ");
    for (;;) {
        uint8_t c = uart_getc();
        if (c == 'h' || c == '\n' || c == '\r') {
            uart_puts("HALTED_CLEAN\r\n");
            return;
        }
    }
}
