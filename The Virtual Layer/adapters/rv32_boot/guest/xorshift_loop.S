.section .text
.global _start
_start:
    li a0, 0x12345678     /* Non-zero Xorshift32 seed */
    li t0, 50000          /* 50,000 iterations */
1:
    slli a0, a0, 3        /* Pure F_2^32 bit-linear loop */
    xori a0, a0, 0x5a
    srli a0, a0, 1
    xori a0, a0, 0x33
    addi t0, t0, -1
    bne  t0, zero, 1b

    li   t1, 0x2000
    sw   a0, 0(t1)
    andi a0, a0, 0xff
    li   a7, 93
    ecall
