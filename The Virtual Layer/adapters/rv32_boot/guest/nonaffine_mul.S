.section .text
.global _start
_start:
    li a0, 5
    li a1, 13
    li t0, 500            /* Non-affine dynamic MULR loop -> MUST refuse lifting & fallback cleanly! */
1:
    mul  a0, a0, a1
    addi a0, a0, 7
    addi t0, t0, -1
    bne  t0, zero, 1b

    li   t1, 0x2000
    sw   a0, 0(t1)
    andi a0, a0, 0xff
    li   a7, 93
    ecall
