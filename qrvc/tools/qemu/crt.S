# Startup, trap entry and program glue for running qrvc programs on a RISC-V board/emulator.
    .section .text.init
    .globl _start
_start:
    la   sp, __stack_top
    la   t0, trap_entry
    csrw mtvec, t0
    call main
1:  j 1b

# ---- trap entry: save x1..x31 into a frame (frame[i] = xi), call trap_handler(frame), restore
    .balign 4
trap_entry:
    addi sp, sp, -128
    .irp r,1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    sw   x\r, (\r*4)(sp)
    .endr
    addi t0, sp, 128
    sw   t0, 8(sp)              # frame[2] = sp before the trap
    mv   a0, sp
    call trap_handler
    .irp r,1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    lw   x\r, (\r*4)(sp)
    .endr
    addi sp, sp, 128
    mret

# ---- run_program(): run the compiled qrvc program once and come back.
# The program clobbers any register, so save ra/sp/s0-s11; it ends by jumping to __qemu_done.
    .globl run_program
run_program:
    la   t0, save_area
    sw   ra, 0(t0)
    sw   sp, 4(t0)
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
    sw   s\i, (8+\i*4)(t0)
    .endr
    j    qprog_start
    .globl __qemu_done
__qemu_done:
    la   t0, save_area
    lw   ra, 0(t0)
    lw   sp, 4(t0)
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
    lw   s\i, (8+\i*4)(t0)
    .endr
    ret

    .section .bss
    .balign 4
save_area: .space 64
