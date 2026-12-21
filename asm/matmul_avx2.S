/* VULPES GEMM kernel, x86-64 Windows ABI, AVX2 + FMA. GAS syntax (.S).
 *
 * void vulpes_gemm_nn_asm(size_t m, size_t n, size_t k,
 *                         const float *a, const float *b, float *c)
 *   c[m,n] += a[m,k] * b[k,n]   (row-major, c pre-zeroed by caller)
 *
 * Win64: rcx=m, rdx=n, r8=k, r9=a, [rsp+40]=b, [rsp+48]=c at entry.
 * Callee-saved pushed: rbx, rsi, rdi, r12-r15. Only ymm0-ymm2 (volatile) used.
 */
.intel_syntax noprefix
.text
.globl vulpes_gemm_nn_asm
.def vulpes_gemm_nn_asm; .scl 2; .type 32; .endef
vulpes_gemm_nn_asm:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    /* 7 pushes -> 56 bytes; arg5 at rsp+56+40, arg6 at rsp+56+48 */
    mov rbx, qword ptr [rsp + 96]     /* b base */
    mov r12, qword ptr [rsp + 104]    /* c base */
    mov r13, rdx                      /* n */
    mov r14, r8                       /* k */
    mov r15, rcx                      /* m */
    xor r10, r10                      /* i = 0 */
.L_i:
    cmp r10, r15
    jae .L_done
    mov rax, r10
    imul rax, r13
    lea rdi, [r12 + rax * 4]          /* crow = c + i*n */
    /* overwrite contract: zero c row first */
    xor rax, rax
    vxorps ymm0, ymm0, ymm0
.L_zero8:
    lea rdx, [rax + 8]
    cmp rdx, r13
    ja .L_zero1
    vmovups ymmword ptr [rdi + rax * 4], ymm0
    add rax, 8
    jmp .L_zero8
.L_zero1:
    cmp rax, r13
    jae .L_zero_done
    mov dword ptr [rdi + rax * 4], 0
    inc rax
    jmp .L_zero1
.L_zero_done:
    xor r11, r11                      /* p = 0 */
.L_p:
    cmp r11, r14
    jae .L_next_i
    mov rax, r10
    imul rax, r14
    add rax, r11
    vbroadcastss ymm1, dword ptr [r9 + rax * 4]   /* a[i*k+p] */
    mov rax, r11
    imul rax, r13
    lea rsi, [rbx + rax * 4]          /* brow = b + p*n */
    xor rax, rax                      /* j = 0 */
.L_j:
    lea rdx, [rax + 8]
    cmp rdx, r13
    ja .L_j_tail
    vmovups ymm0, ymmword ptr [rdi + rax * 4]
    vmovups ymm2, ymmword ptr [rsi + rax * 4]
    vfmadd231ps ymm0, ymm1, ymm2
    vmovups ymmword ptr [rdi + rax * 4], ymm0
    add rax, 8
    jmp .L_j
.L_j_tail:
    cmp rax, r13
    jae .L_next_p
    vmovss xmm0, dword ptr [rdi + rax * 4]
    vmovss xmm2, dword ptr [rsi + rax * 4]
    vfmadd231ss xmm0, xmm1, xmm2
    vmovss dword ptr [rdi + rax * 4], xmm0
    inc rax
    jmp .L_j_tail
.L_next_p:
    inc r11
    jmp .L_p
.L_next_i:
    inc r10
    jmp .L_i
.L_done:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
