.section .text
.global _start
_start:
    li a0, 0x12345678     /* Non-zero F_2^64 seed across two registers */
    li a1, 0x0fedcba9
    li t0, 50001          /* Odd 50,001 iterations with non-zero affine offset */
1:
    xori a0, a0, 0x55     /* Non-zero constant offset in F_2! */
    ori  a0, a0, 0x03     /* Affine bit-set projection in F_2! */
    slli a0, a0, 1
    xor  a0, a0, a1       /* 2-register F_2^64 coupling! */
    srli a1, a1, 1
    xor  a1, a1, a0
    addi t0, t0, -1
    bne  t0, zero, 1b

    li   t1, 0x2000
    sw   a0, 0(t1)
    sw   a1, 4(t1)
    xor  a0, a0, a1
    andi a0, a0, 0xff
    li   a7, 93
    ecall
