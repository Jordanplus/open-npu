# 後端自我測試（positive test）：純量、浮點、向量指令，最後以 mpause 停止。
# 每一項結果都存到 result，由 run_backend_tests.sh 與獨立算出的預期值比對。
        .option norelax
        .text
        .globl _start
_start:
        la      t0, on_trap
        csrw    mtvec, t0
        li      t0, 0x6600              # mstatus.FS / VS = Dirty
        csrs    mstatus, t0
        la      s1, result

        # [0] RV32M：sum(i*i), i=1..100 = 338350
        li      t0, 1
        li      t1, 101
        li      t2, 0
1:      mul     t3, t0, t0
        add     t2, t2, t3
        addi    t0, t0, 1
        bne     t0, t1, 1b
        sw      t2, 0(s1)

        # [1] RV32F：1.5 * 2.25 + 0.125 = 3.5 (0x40600000)
        la      t0, fconst
        flw     fa0, 0(t0)
        flw     fa1, 4(t0)
        flw     fa2, 8(t0)
        fmadd.s fa3, fa0, fa1, fa2
        fsw     fa3, 4(s1)

        # [2] int8 點積（跨多次 strip mining）：vwmul.vv + vwadd.wv
        la      a0, vec_a
        la      a1, vec_b
        li      a2, 100
        vsetivli zero, 1, e32, m1, ta, ma
        vmv.v.i v24, 0
2:      vsetvli t0, a2, e8, m1, ta, ma
        vle8.v  v8, (a0)
        vle8.v  v9, (a1)
        vwmul.vv v10, v8, v9            # int16, m2
        vsetvli zero, t0, e16, m2, ta, ma
        vwredsum.vs v24, v10, v24       # int32 累加
        add     a0, a0, t0
        add     a1, a1, t0
        sub     a2, a2, t0
        bnez    a2, 2b
        vsetivli zero, 1, e32, m1, ta, ma
        vmv.x.s t1, v24
        sw      t1, 8(s1)

        # [3] VLENB（預期 16，也就是 VLEN = 128）
        csrr    t0, vlenb
        sw      t0, 12(s1)

        # [4..7] 飽和加法與加寬/縮減：vsadd.vx、vnclip.wi，16 個 int8
        la      a0, vec_a
        vsetivli zero, 16, e8, m1, ta, ma
        vle8.v  v8, (a0)
        li      t1, 100
        vsadd.vx v9, v8, t1
        csrwi   vxrm, 0                 # round-to-nearest-up
        vwadd.vv v10, v9, v8
        vnclip.wi v12, v10, 1
        addi    a3, s1, 16
        vse8.v  v12, (a3)

        .word   0x08000073              # mpause
hang:   j       hang

on_trap:
        ebreak
        j       on_trap

        .data
        .balign 4
fconst: .float  1.5, 2.25, 0.125
        .balign 16
# vec_a[i] = (7*i - 128) wrap int8；vec_b[i] = (5*i + 3) wrap int8
        .globl  vec_a, vec_b
vec_a:  .set i, 0
        .rept 100
        .byte   (7*i - 128) & 0xff
        .set i, i+1
        .endr
vec_b:  .set i, 0
        .rept 100
        .byte   (5*i + 3) & 0xff
        .set i, i+1
        .endr

        .bss
        .balign 16
        .globl  result
        .type   result, @object
result: .space  32
        .size   result, 32
