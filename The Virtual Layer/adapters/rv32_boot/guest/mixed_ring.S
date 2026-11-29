.section .text
.global _start
_start:
    li a0, 0x13579bdf
    li t0, 500            /* Mixed Z/2^32Z (ADDI) + F_2 (XORI) loop -> MUST refuse lifting! */
1:
    addi a0, a0, 17
    xori a0, a0, 0x55
    addi t0, t0, -1
    bne  t0, zero, 1b

    li   t1, 0x2000
    sw   a0, 0(t1)
    andi a0, a0, 0xff
    li   a7, 93
    ecall
