.section .text
.global _start
_start:
    li a0, 7              /* x0 = 7 */
    li a1, 3              /* y0 = 3 */
    li t0, 50000          /* 50,000 countdown iterations */
1:
    slli a2, a0, 2        /* a2 = 4 * a0 */
    add  a0, a2, a1       /* a0 = 4 * a0 + a1 */
    addi a0, a0, 5        /* a0 = 4 * a0 + a1 + 5 (pure Z/2^32Z affine!) */
    addi a1, a1, 9        /* a1 = a1 + 9 */
    addi t0, t0, -1
    bne  t0, zero, 1b

    /* Store final a0, a1 to RAM 0x2000 and exit with low byte of (a0 ^ a1) */
    li   t1, 0x2000
    sw   a0, 0(t1)
    sw   a1, 4(t1)
    xor  a0, a0, a1
    andi a0, a0, 0xff
    li   a7, 93
    ecall
