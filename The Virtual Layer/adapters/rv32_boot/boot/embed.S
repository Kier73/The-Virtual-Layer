.section .rodata
.global affine_elf_start, affine_elf_end
affine_elf_start:
.incbin "build/affine_loop.elf"
affine_elf_end:

.global xorshift_elf_start, xorshift_elf_end
xorshift_elf_start:
.incbin "build/xorshift_loop.elf"
xorshift_elf_end:
.section .note.GNU-stack,"",@progbits
