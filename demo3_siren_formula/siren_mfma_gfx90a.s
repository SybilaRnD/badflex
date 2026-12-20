; ==============================================================================
; BADFLEX DEMO 3 — Pure gfx90a AMDGCN ASM Matrix-Core SIREN Evaluator
; ==============================================================================
; Evaluates ONE SINGLE CONTINUOUS ANALYTICAL FORMULA f(x, y, t) -> [0, 1]:
;   64 analytical Fourier features -> L0(64->512) -> 5x L(512->512) -> Out(512->1)
;   - 100% hardware Matrix Cores (v_mfma_f32_16x16x16f16)
;   - 100% hardware trig (v_fract_f32 + v_sin_f32)
;   - ZERO LDS, ZERO Scratch, ZERO video frames!
;   - Register-to-register B==D MFMA layout chaining (no shuffles between layers!)
;   - Arbitrary resolution (512x384, 1080p, 4K) & continuous time t in [-1, 1]!
; ==============================================================================

.amdgcn_target "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"
.amdhsa_code_object_version 5

.text
.globl siren_eval_mfma
.p2align 8
.type siren_eval_mfma,@function

siren_eval_mfma:
    ; Entry ABI (Code Object v5, 2D Grid: wg_x = col_tile [W/16], wg_y = local_row):
    ;   s[0:1] = kernarg_ptr (SirenArgs, 64 bytes)
    ;   s2     = wg_id_x
    ;   s3     = wg_id_y
    ;   v0     = lane (0..63)
    v_mov_b32_e32 v64, v0                   ; v64 = lane (0..63)
    v_and_b32_e32 v65, 15, v64              ; v65 = p = lane & 15 (pixel 0..15)
    v_lshrrev_b32_e32 v66, 4, v64           ; v66 = g = lane >> 4 (subgroup 0..3)
    v_lshlrev_b32_e32 v67, 3, v64           ; v67 = lane * 8  (dwordx2 tile offset)
    v_lshlrev_b32_e32 v68, 4, v66           ; v68 = g * 16    (dwordx4 bias/enc offset)

    ; Load SirenArgs:
    ;   0:  enc_ptr      -> s[4:5]   (wx[64], wy[64], wt[64], ph[64])
    ;   8:  weights_ptr  -> s[6:7]   (L0 + b0 + 5*(L + b) + W_out + b_out)
    ;   16: out_ptr      -> s[8:9]   (uint8 or f32 strip buffer)
    ;   24: width (u32)  -> s10
    ;   28: row_start    -> s11
    ;   32: x_base (f32) -> s12
    ;   36: x_step (f32) -> s13
    ;   40: y_base (f32) -> s14
    ;   44: y_step (f32) -> s15
    ;   48: t_val  (f32) -> s16
    ;   52: f32_flag     -> s17
    s_load_dwordx4 s[4:7],   s[0:1], 0x00
    s_load_dwordx4 s[8:11],  s[0:1], 0x10
    s_load_dwordx4 s[12:15], s[0:1], 0x20
    s_load_dwordx2 s[16:17], s[0:1], 0x30
    s_waitcnt lgkmcnt(0)

    ; Compute pixel coordinates (px, py) and continuous (x, y) in [-1, 1]:
    ; (Note: gfx90a VALU allows max 1 unique SGPR on constant bus -> move base to VGPR!)
    s_lshl_b32 s18, s2, 4                   ; s18 = wg_x * 16
    v_add_u32_e32 v72, s18, v65             ; v72 = px = wg_x * 16 + p
    v_cvt_f32_u32_e32 v69, v72              ; v69 = (float)px
    v_mov_b32_e32 v73, s12                  ; v73 = x_base
    v_fma_f32 v69, v69, s13, v73            ; v69 = x = px * x_step + x_base

    s_add_u32 s19, s11, s3                  ; s19 = py = row_start + wg_y
    v_cvt_f32_u32_e32 v70, s19              ; v70 = (float)py
    v_mov_b32_e32 v73, s14                  ; v73 = y_base
    v_fma_f32 v70, v70, s15, v73            ; v70 = y = py * y_step + y_base

    ; Output linear pixel index: out_idx = wg_y * width + px
    s_mul_i32 s24, s3, s10                  ; wg_y * width
    v_add_u32_e32 v71, s24, v72             ; v71 = out_idx (in pixels)

    ; Precompute ds_bpermute_b32 cross-lane offsets for final 4-way dot-product sum
    v_xor_b32_e32 v88, 16, v64
    v_lshlrev_b32_e32 v88, 2, v88           ; v88 = (lane ^ 16) * 4
    v_xor_b32_e32 v89, 32, v64
    v_lshlrev_b32_e32 v89, 2, v89           ; v89 = (lane ^ 32) * 4

    ; --------------------------------------------------------------------------
    ; Stage 0: Pure Analytical 64-Dim Fourier Encoding E(x, y, t) -> v0..v7
    ;   E[d] = sin(2*pi * (wx[d]*x + wy[d]*y + wt[d]*t + ph[d]))
    ;   Computed in 4 blocks (ib=0..3) directly into MFMA B-layout v0..v7!
    ; --------------------------------------------------------------------------
    s_mov_b32 s20, s4                       ; wx ptr
    s_mov_b32 s21, s5
    s_add_u32 s22, s4, 256                  ; wy ptr (+256 B)
    s_addc_u32 s23, s5, 0
    s_add_u32 s24, s4, 512                  ; wt ptr (+512 B)
    s_addc_u32 s25, s5, 0
    s_add_u32 s26, s4, 768                  ; ph ptr (+768 B)
    s_addc_u32 s27, s5, 0

    ; Fourier block ib=0 (dims 0..15)
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:0
    global_load_dwordx4 v[76:79], v68, s[22:23] offset:0
    global_load_dwordx4 v[80:83], v68, s[24:25] offset:0
    global_load_dwordx4 v[84:87], v68, s[26:27] offset:0
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v80, s16, v84
    v_fma_f32 v84, v76, v70, v84
    v_fma_f32 v84, v72, v69, v84
    v_fract_f32_e32 v84, v84
    v_sin_f32_e32   v84, v84
    v_fma_f32 v85, v81, s16, v85
    v_fma_f32 v85, v77, v70, v85
    v_fma_f32 v85, v73, v69, v85
    v_fract_f32_e32 v85, v85
    v_sin_f32_e32   v85, v85
    v_fma_f32 v86, v82, s16, v86
    v_fma_f32 v86, v78, v70, v86
    v_fma_f32 v86, v74, v69, v86
    v_fract_f32_e32 v86, v86
    v_sin_f32_e32   v86, v86
    v_fma_f32 v87, v83, s16, v87
    v_fma_f32 v87, v79, v70, v87
    v_fma_f32 v87, v75, v69, v87
    v_fract_f32_e32 v87, v87
    v_sin_f32_e32   v87, v87
    v_cvt_pkrtz_f16_f32 v0,     v84, v85
    v_cvt_pkrtz_f16_f32 v1, v86, v87
    ; Fourier block ib=1 (dims 16..31)
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:64
    global_load_dwordx4 v[76:79], v68, s[22:23] offset:64
    global_load_dwordx4 v[80:83], v68, s[24:25] offset:64
    global_load_dwordx4 v[84:87], v68, s[26:27] offset:64
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v80, s16, v84
    v_fma_f32 v84, v76, v70, v84
    v_fma_f32 v84, v72, v69, v84
    v_fract_f32_e32 v84, v84
    v_sin_f32_e32   v84, v84
    v_fma_f32 v85, v81, s16, v85
    v_fma_f32 v85, v77, v70, v85
    v_fma_f32 v85, v73, v69, v85
    v_fract_f32_e32 v85, v85
    v_sin_f32_e32   v85, v85
    v_fma_f32 v86, v82, s16, v86
    v_fma_f32 v86, v78, v70, v86
    v_fma_f32 v86, v74, v69, v86
    v_fract_f32_e32 v86, v86
    v_sin_f32_e32   v86, v86
    v_fma_f32 v87, v83, s16, v87
    v_fma_f32 v87, v79, v70, v87
    v_fma_f32 v87, v75, v69, v87
    v_fract_f32_e32 v87, v87
    v_sin_f32_e32   v87, v87
    v_cvt_pkrtz_f16_f32 v2,     v84, v85
    v_cvt_pkrtz_f16_f32 v3, v86, v87
    ; Fourier block ib=2 (dims 32..47)
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:128
    global_load_dwordx4 v[76:79], v68, s[22:23] offset:128
    global_load_dwordx4 v[80:83], v68, s[24:25] offset:128
    global_load_dwordx4 v[84:87], v68, s[26:27] offset:128
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v80, s16, v84
    v_fma_f32 v84, v76, v70, v84
    v_fma_f32 v84, v72, v69, v84
    v_fract_f32_e32 v84, v84
    v_sin_f32_e32   v84, v84
    v_fma_f32 v85, v81, s16, v85
    v_fma_f32 v85, v77, v70, v85
    v_fma_f32 v85, v73, v69, v85
    v_fract_f32_e32 v85, v85
    v_sin_f32_e32   v85, v85
    v_fma_f32 v86, v82, s16, v86
    v_fma_f32 v86, v78, v70, v86
    v_fma_f32 v86, v74, v69, v86
    v_fract_f32_e32 v86, v86
    v_sin_f32_e32   v86, v86
    v_fma_f32 v87, v83, s16, v87
    v_fma_f32 v87, v79, v70, v87
    v_fma_f32 v87, v75, v69, v87
    v_fract_f32_e32 v87, v87
    v_sin_f32_e32   v87, v87
    v_cvt_pkrtz_f16_f32 v4,     v84, v85
    v_cvt_pkrtz_f16_f32 v5, v86, v87
    ; Fourier block ib=3 (dims 48..63)
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:192
    global_load_dwordx4 v[76:79], v68, s[22:23] offset:192
    global_load_dwordx4 v[80:83], v68, s[24:25] offset:192
    global_load_dwordx4 v[84:87], v68, s[26:27] offset:192
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v80, s16, v84
    v_fma_f32 v84, v76, v70, v84
    v_fma_f32 v84, v72, v69, v84
    v_fract_f32_e32 v84, v84
    v_sin_f32_e32   v84, v84
    v_fma_f32 v85, v81, s16, v85
    v_fma_f32 v85, v77, v70, v85
    v_fma_f32 v85, v73, v69, v85
    v_fract_f32_e32 v85, v85
    v_sin_f32_e32   v85, v85
    v_fma_f32 v86, v82, s16, v86
    v_fma_f32 v86, v78, v70, v86
    v_fma_f32 v86, v74, v69, v86
    v_fract_f32_e32 v86, v86
    v_sin_f32_e32   v86, v86
    v_fma_f32 v87, v83, s16, v87
    v_fma_f32 v87, v79, v70, v87
    v_fma_f32 v87, v75, v69, v87
    v_fract_f32_e32 v87, v87
    v_sin_f32_e32   v87, v87
    v_cvt_pkrtz_f16_f32 v6,     v84, v85
    v_cvt_pkrtz_f16_f32 v7, v86, v87

    ; --------------------------------------------------------------------------
    ; Stage 1: L0 (64 -> 512, 4x32 MFMA tiles)
    ; --------------------------------------------------------------------------
    s_mov_b32 s20, s6
    s_mov_b32 s21, s7

    ; --- L0_64x512: Init AccVGPR a0..a127 from FP32 bias vector ---
    s_add_u32 s22, s20, 65536
    s_addc_u32 s23, s21, 0
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a0, v72
    v_accvgpr_write_b32 a1, v73
    v_accvgpr_write_b32 a2, v74
    v_accvgpr_write_b32 a3, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:64
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a4, v72
    v_accvgpr_write_b32 a5, v73
    v_accvgpr_write_b32 a6, v74
    v_accvgpr_write_b32 a7, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:128
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a8, v72
    v_accvgpr_write_b32 a9, v73
    v_accvgpr_write_b32 a10, v74
    v_accvgpr_write_b32 a11, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:192
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a12, v72
    v_accvgpr_write_b32 a13, v73
    v_accvgpr_write_b32 a14, v74
    v_accvgpr_write_b32 a15, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:256
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a16, v72
    v_accvgpr_write_b32 a17, v73
    v_accvgpr_write_b32 a18, v74
    v_accvgpr_write_b32 a19, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:320
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a20, v72
    v_accvgpr_write_b32 a21, v73
    v_accvgpr_write_b32 a22, v74
    v_accvgpr_write_b32 a23, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:384
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a24, v72
    v_accvgpr_write_b32 a25, v73
    v_accvgpr_write_b32 a26, v74
    v_accvgpr_write_b32 a27, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:448
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a28, v72
    v_accvgpr_write_b32 a29, v73
    v_accvgpr_write_b32 a30, v74
    v_accvgpr_write_b32 a31, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:512
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a32, v72
    v_accvgpr_write_b32 a33, v73
    v_accvgpr_write_b32 a34, v74
    v_accvgpr_write_b32 a35, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:576
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a36, v72
    v_accvgpr_write_b32 a37, v73
    v_accvgpr_write_b32 a38, v74
    v_accvgpr_write_b32 a39, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:640
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a40, v72
    v_accvgpr_write_b32 a41, v73
    v_accvgpr_write_b32 a42, v74
    v_accvgpr_write_b32 a43, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:704
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a44, v72
    v_accvgpr_write_b32 a45, v73
    v_accvgpr_write_b32 a46, v74
    v_accvgpr_write_b32 a47, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:768
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a48, v72
    v_accvgpr_write_b32 a49, v73
    v_accvgpr_write_b32 a50, v74
    v_accvgpr_write_b32 a51, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:832
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a52, v72
    v_accvgpr_write_b32 a53, v73
    v_accvgpr_write_b32 a54, v74
    v_accvgpr_write_b32 a55, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:896
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a56, v72
    v_accvgpr_write_b32 a57, v73
    v_accvgpr_write_b32 a58, v74
    v_accvgpr_write_b32 a59, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:960
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a60, v72
    v_accvgpr_write_b32 a61, v73
    v_accvgpr_write_b32 a62, v74
    v_accvgpr_write_b32 a63, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1024
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a64, v72
    v_accvgpr_write_b32 a65, v73
    v_accvgpr_write_b32 a66, v74
    v_accvgpr_write_b32 a67, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1088
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a68, v72
    v_accvgpr_write_b32 a69, v73
    v_accvgpr_write_b32 a70, v74
    v_accvgpr_write_b32 a71, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1152
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a72, v72
    v_accvgpr_write_b32 a73, v73
    v_accvgpr_write_b32 a74, v74
    v_accvgpr_write_b32 a75, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1216
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a76, v72
    v_accvgpr_write_b32 a77, v73
    v_accvgpr_write_b32 a78, v74
    v_accvgpr_write_b32 a79, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1280
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a80, v72
    v_accvgpr_write_b32 a81, v73
    v_accvgpr_write_b32 a82, v74
    v_accvgpr_write_b32 a83, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1344
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a84, v72
    v_accvgpr_write_b32 a85, v73
    v_accvgpr_write_b32 a86, v74
    v_accvgpr_write_b32 a87, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1408
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a88, v72
    v_accvgpr_write_b32 a89, v73
    v_accvgpr_write_b32 a90, v74
    v_accvgpr_write_b32 a91, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1472
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a92, v72
    v_accvgpr_write_b32 a93, v73
    v_accvgpr_write_b32 a94, v74
    v_accvgpr_write_b32 a95, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1536
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a96, v72
    v_accvgpr_write_b32 a97, v73
    v_accvgpr_write_b32 a98, v74
    v_accvgpr_write_b32 a99, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1600
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a100, v72
    v_accvgpr_write_b32 a101, v73
    v_accvgpr_write_b32 a102, v74
    v_accvgpr_write_b32 a103, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1664
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a104, v72
    v_accvgpr_write_b32 a105, v73
    v_accvgpr_write_b32 a106, v74
    v_accvgpr_write_b32 a107, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1728
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a108, v72
    v_accvgpr_write_b32 a109, v73
    v_accvgpr_write_b32 a110, v74
    v_accvgpr_write_b32 a111, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1792
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a112, v72
    v_accvgpr_write_b32 a113, v73
    v_accvgpr_write_b32 a114, v74
    v_accvgpr_write_b32 a115, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1856
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a116, v72
    v_accvgpr_write_b32 a117, v73
    v_accvgpr_write_b32 a118, v74
    v_accvgpr_write_b32 a119, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1920
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a120, v72
    v_accvgpr_write_b32 a121, v73
    v_accvgpr_write_b32 a122, v74
    v_accvgpr_write_b32 a123, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1984
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a124, v72
    v_accvgpr_write_b32 a125, v73
    v_accvgpr_write_b32 a126, v74
    v_accvgpr_write_b32 a127, v75
    s_nop 1
    ; --- L0_64x512: 4x32 = 128 hardware v_mfma_f32_16x16x16f16 ---
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[0:1], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[0:1], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[0:1], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[0:1], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[0:1], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[0:1], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[0:1], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[0:1], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[0:1], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[0:1], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[0:1], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[0:1], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[0:1], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[0:1], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[0:1], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[0:1], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[0:1], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[0:1], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[0:1], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[0:1], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[0:1], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[0:1], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[0:1], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[0:1], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[0:1], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[0:1], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[0:1], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[0:1], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[0:1], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[0:1], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[0:1], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[0:1], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[2:3], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[2:3], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[2:3], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[2:3], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[2:3], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[2:3], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[2:3], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[2:3], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[2:3], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[2:3], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[2:3], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[2:3], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[2:3], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[2:3], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[2:3], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[2:3], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[2:3], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[2:3], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[2:3], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[2:3], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[2:3], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[2:3], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[2:3], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[2:3], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[2:3], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[2:3], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[2:3], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[2:3], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[2:3], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[2:3], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[2:3], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[2:3], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[4:5], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[4:5], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[4:5], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[4:5], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[4:5], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[4:5], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[4:5], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[4:5], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[4:5], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[4:5], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[4:5], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[4:5], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[4:5], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[4:5], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[4:5], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[4:5], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[4:5], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[4:5], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[4:5], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[4:5], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[4:5], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[4:5], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[4:5], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[4:5], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[4:5], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[4:5], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[4:5], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[4:5], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[4:5], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[4:5], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[4:5], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[4:5], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[6:7], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[6:7], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[6:7], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[6:7], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[6:7], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[6:7], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[6:7], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[6:7], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[6:7], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[6:7], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[6:7], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[6:7], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[6:7], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[6:7], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[6:7], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[6:7], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[6:7], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[6:7], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[6:7], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[6:7], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[6:7], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[6:7], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[6:7], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[6:7], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[6:7], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[6:7], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[6:7], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[6:7], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[6:7], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[6:7], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[6:7], a[120:123]
    s_waitcnt vmcnt(0)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[6:7], a[124:127]
    s_add_u32 s20, s20, 6144
    s_addc_u32 s21, s21, 0
    s_nop 3
    ; --- L0_64x512: Hardware v_sin_f32 + v_cvt_pkrtz_f16_f32 -> v0..v63 (next B!) ---
    v_accvgpr_read_b32 v72, a0
    v_accvgpr_read_b32 v73, a1
    v_accvgpr_read_b32 v74, a2
    v_accvgpr_read_b32 v75, a3
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v0,     v72, v73
    v_cvt_pkrtz_f16_f32 v1, v74, v75
    v_accvgpr_read_b32 v72, a4
    v_accvgpr_read_b32 v73, a5
    v_accvgpr_read_b32 v74, a6
    v_accvgpr_read_b32 v75, a7
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v2,     v72, v73
    v_cvt_pkrtz_f16_f32 v3, v74, v75
    v_accvgpr_read_b32 v72, a8
    v_accvgpr_read_b32 v73, a9
    v_accvgpr_read_b32 v74, a10
    v_accvgpr_read_b32 v75, a11
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v4,     v72, v73
    v_cvt_pkrtz_f16_f32 v5, v74, v75
    v_accvgpr_read_b32 v72, a12
    v_accvgpr_read_b32 v73, a13
    v_accvgpr_read_b32 v74, a14
    v_accvgpr_read_b32 v75, a15
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v6,     v72, v73
    v_cvt_pkrtz_f16_f32 v7, v74, v75
    v_accvgpr_read_b32 v72, a16
    v_accvgpr_read_b32 v73, a17
    v_accvgpr_read_b32 v74, a18
    v_accvgpr_read_b32 v75, a19
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v8,     v72, v73
    v_cvt_pkrtz_f16_f32 v9, v74, v75
    v_accvgpr_read_b32 v72, a20
    v_accvgpr_read_b32 v73, a21
    v_accvgpr_read_b32 v74, a22
    v_accvgpr_read_b32 v75, a23
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v10,     v72, v73
    v_cvt_pkrtz_f16_f32 v11, v74, v75
    v_accvgpr_read_b32 v72, a24
    v_accvgpr_read_b32 v73, a25
    v_accvgpr_read_b32 v74, a26
    v_accvgpr_read_b32 v75, a27
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v12,     v72, v73
    v_cvt_pkrtz_f16_f32 v13, v74, v75
    v_accvgpr_read_b32 v72, a28
    v_accvgpr_read_b32 v73, a29
    v_accvgpr_read_b32 v74, a30
    v_accvgpr_read_b32 v75, a31
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v14,     v72, v73
    v_cvt_pkrtz_f16_f32 v15, v74, v75
    v_accvgpr_read_b32 v72, a32
    v_accvgpr_read_b32 v73, a33
    v_accvgpr_read_b32 v74, a34
    v_accvgpr_read_b32 v75, a35
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v16,     v72, v73
    v_cvt_pkrtz_f16_f32 v17, v74, v75
    v_accvgpr_read_b32 v72, a36
    v_accvgpr_read_b32 v73, a37
    v_accvgpr_read_b32 v74, a38
    v_accvgpr_read_b32 v75, a39
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v18,     v72, v73
    v_cvt_pkrtz_f16_f32 v19, v74, v75
    v_accvgpr_read_b32 v72, a40
    v_accvgpr_read_b32 v73, a41
    v_accvgpr_read_b32 v74, a42
    v_accvgpr_read_b32 v75, a43
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v20,     v72, v73
    v_cvt_pkrtz_f16_f32 v21, v74, v75
    v_accvgpr_read_b32 v72, a44
    v_accvgpr_read_b32 v73, a45
    v_accvgpr_read_b32 v74, a46
    v_accvgpr_read_b32 v75, a47
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v22,     v72, v73
    v_cvt_pkrtz_f16_f32 v23, v74, v75
    v_accvgpr_read_b32 v72, a48
    v_accvgpr_read_b32 v73, a49
    v_accvgpr_read_b32 v74, a50
    v_accvgpr_read_b32 v75, a51
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v24,     v72, v73
    v_cvt_pkrtz_f16_f32 v25, v74, v75
    v_accvgpr_read_b32 v72, a52
    v_accvgpr_read_b32 v73, a53
    v_accvgpr_read_b32 v74, a54
    v_accvgpr_read_b32 v75, a55
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v26,     v72, v73
    v_cvt_pkrtz_f16_f32 v27, v74, v75
    v_accvgpr_read_b32 v72, a56
    v_accvgpr_read_b32 v73, a57
    v_accvgpr_read_b32 v74, a58
    v_accvgpr_read_b32 v75, a59
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v28,     v72, v73
    v_cvt_pkrtz_f16_f32 v29, v74, v75
    v_accvgpr_read_b32 v72, a60
    v_accvgpr_read_b32 v73, a61
    v_accvgpr_read_b32 v74, a62
    v_accvgpr_read_b32 v75, a63
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v30,     v72, v73
    v_cvt_pkrtz_f16_f32 v31, v74, v75
    v_accvgpr_read_b32 v72, a64
    v_accvgpr_read_b32 v73, a65
    v_accvgpr_read_b32 v74, a66
    v_accvgpr_read_b32 v75, a67
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v32,     v72, v73
    v_cvt_pkrtz_f16_f32 v33, v74, v75
    v_accvgpr_read_b32 v72, a68
    v_accvgpr_read_b32 v73, a69
    v_accvgpr_read_b32 v74, a70
    v_accvgpr_read_b32 v75, a71
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v34,     v72, v73
    v_cvt_pkrtz_f16_f32 v35, v74, v75
    v_accvgpr_read_b32 v72, a72
    v_accvgpr_read_b32 v73, a73
    v_accvgpr_read_b32 v74, a74
    v_accvgpr_read_b32 v75, a75
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v36,     v72, v73
    v_cvt_pkrtz_f16_f32 v37, v74, v75
    v_accvgpr_read_b32 v72, a76
    v_accvgpr_read_b32 v73, a77
    v_accvgpr_read_b32 v74, a78
    v_accvgpr_read_b32 v75, a79
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v38,     v72, v73
    v_cvt_pkrtz_f16_f32 v39, v74, v75
    v_accvgpr_read_b32 v72, a80
    v_accvgpr_read_b32 v73, a81
    v_accvgpr_read_b32 v74, a82
    v_accvgpr_read_b32 v75, a83
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v40,     v72, v73
    v_cvt_pkrtz_f16_f32 v41, v74, v75
    v_accvgpr_read_b32 v72, a84
    v_accvgpr_read_b32 v73, a85
    v_accvgpr_read_b32 v74, a86
    v_accvgpr_read_b32 v75, a87
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v42,     v72, v73
    v_cvt_pkrtz_f16_f32 v43, v74, v75
    v_accvgpr_read_b32 v72, a88
    v_accvgpr_read_b32 v73, a89
    v_accvgpr_read_b32 v74, a90
    v_accvgpr_read_b32 v75, a91
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v44,     v72, v73
    v_cvt_pkrtz_f16_f32 v45, v74, v75
    v_accvgpr_read_b32 v72, a92
    v_accvgpr_read_b32 v73, a93
    v_accvgpr_read_b32 v74, a94
    v_accvgpr_read_b32 v75, a95
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v46,     v72, v73
    v_cvt_pkrtz_f16_f32 v47, v74, v75
    v_accvgpr_read_b32 v72, a96
    v_accvgpr_read_b32 v73, a97
    v_accvgpr_read_b32 v74, a98
    v_accvgpr_read_b32 v75, a99
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v48,     v72, v73
    v_cvt_pkrtz_f16_f32 v49, v74, v75
    v_accvgpr_read_b32 v72, a100
    v_accvgpr_read_b32 v73, a101
    v_accvgpr_read_b32 v74, a102
    v_accvgpr_read_b32 v75, a103
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v50,     v72, v73
    v_cvt_pkrtz_f16_f32 v51, v74, v75
    v_accvgpr_read_b32 v72, a104
    v_accvgpr_read_b32 v73, a105
    v_accvgpr_read_b32 v74, a106
    v_accvgpr_read_b32 v75, a107
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v52,     v72, v73
    v_cvt_pkrtz_f16_f32 v53, v74, v75
    v_accvgpr_read_b32 v72, a108
    v_accvgpr_read_b32 v73, a109
    v_accvgpr_read_b32 v74, a110
    v_accvgpr_read_b32 v75, a111
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v54,     v72, v73
    v_cvt_pkrtz_f16_f32 v55, v74, v75
    v_accvgpr_read_b32 v72, a112
    v_accvgpr_read_b32 v73, a113
    v_accvgpr_read_b32 v74, a114
    v_accvgpr_read_b32 v75, a115
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v56,     v72, v73
    v_cvt_pkrtz_f16_f32 v57, v74, v75
    v_accvgpr_read_b32 v72, a116
    v_accvgpr_read_b32 v73, a117
    v_accvgpr_read_b32 v74, a118
    v_accvgpr_read_b32 v75, a119
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v58,     v72, v73
    v_cvt_pkrtz_f16_f32 v59, v74, v75
    v_accvgpr_read_b32 v72, a120
    v_accvgpr_read_b32 v73, a121
    v_accvgpr_read_b32 v74, a122
    v_accvgpr_read_b32 v75, a123
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v60,     v72, v73
    v_cvt_pkrtz_f16_f32 v61, v74, v75
    v_accvgpr_read_b32 v72, a124
    v_accvgpr_read_b32 v73, a125
    v_accvgpr_read_b32 v74, a126
    v_accvgpr_read_b32 v75, a127
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v62,     v72, v73
    v_cvt_pkrtz_f16_f32 v63, v74, v75

    ; --------------------------------------------------------------------------
    ; Stage 2: 5x Hidden SIREN Layers L1..L5 (512 -> 512, looped to stay in I$!)
    ; --------------------------------------------------------------------------
    s_mov_b32 s28, 5                        ; 5 hidden 512x512 layers!
.Lhidden_loop:

    ; --- LH_512x512: Init AccVGPR a0..a127 from FP32 bias vector ---
    s_add_u32 s22, s20, 524288
    s_addc_u32 s23, s21, 0
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a0, v72
    v_accvgpr_write_b32 a1, v73
    v_accvgpr_write_b32 a2, v74
    v_accvgpr_write_b32 a3, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:64
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a4, v72
    v_accvgpr_write_b32 a5, v73
    v_accvgpr_write_b32 a6, v74
    v_accvgpr_write_b32 a7, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:128
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a8, v72
    v_accvgpr_write_b32 a9, v73
    v_accvgpr_write_b32 a10, v74
    v_accvgpr_write_b32 a11, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:192
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a12, v72
    v_accvgpr_write_b32 a13, v73
    v_accvgpr_write_b32 a14, v74
    v_accvgpr_write_b32 a15, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:256
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a16, v72
    v_accvgpr_write_b32 a17, v73
    v_accvgpr_write_b32 a18, v74
    v_accvgpr_write_b32 a19, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:320
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a20, v72
    v_accvgpr_write_b32 a21, v73
    v_accvgpr_write_b32 a22, v74
    v_accvgpr_write_b32 a23, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:384
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a24, v72
    v_accvgpr_write_b32 a25, v73
    v_accvgpr_write_b32 a26, v74
    v_accvgpr_write_b32 a27, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:448
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a28, v72
    v_accvgpr_write_b32 a29, v73
    v_accvgpr_write_b32 a30, v74
    v_accvgpr_write_b32 a31, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:512
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a32, v72
    v_accvgpr_write_b32 a33, v73
    v_accvgpr_write_b32 a34, v74
    v_accvgpr_write_b32 a35, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:576
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a36, v72
    v_accvgpr_write_b32 a37, v73
    v_accvgpr_write_b32 a38, v74
    v_accvgpr_write_b32 a39, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:640
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a40, v72
    v_accvgpr_write_b32 a41, v73
    v_accvgpr_write_b32 a42, v74
    v_accvgpr_write_b32 a43, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:704
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a44, v72
    v_accvgpr_write_b32 a45, v73
    v_accvgpr_write_b32 a46, v74
    v_accvgpr_write_b32 a47, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:768
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a48, v72
    v_accvgpr_write_b32 a49, v73
    v_accvgpr_write_b32 a50, v74
    v_accvgpr_write_b32 a51, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:832
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a52, v72
    v_accvgpr_write_b32 a53, v73
    v_accvgpr_write_b32 a54, v74
    v_accvgpr_write_b32 a55, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:896
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a56, v72
    v_accvgpr_write_b32 a57, v73
    v_accvgpr_write_b32 a58, v74
    v_accvgpr_write_b32 a59, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:960
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a60, v72
    v_accvgpr_write_b32 a61, v73
    v_accvgpr_write_b32 a62, v74
    v_accvgpr_write_b32 a63, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1024
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a64, v72
    v_accvgpr_write_b32 a65, v73
    v_accvgpr_write_b32 a66, v74
    v_accvgpr_write_b32 a67, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1088
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a68, v72
    v_accvgpr_write_b32 a69, v73
    v_accvgpr_write_b32 a70, v74
    v_accvgpr_write_b32 a71, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1152
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a72, v72
    v_accvgpr_write_b32 a73, v73
    v_accvgpr_write_b32 a74, v74
    v_accvgpr_write_b32 a75, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1216
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a76, v72
    v_accvgpr_write_b32 a77, v73
    v_accvgpr_write_b32 a78, v74
    v_accvgpr_write_b32 a79, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1280
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a80, v72
    v_accvgpr_write_b32 a81, v73
    v_accvgpr_write_b32 a82, v74
    v_accvgpr_write_b32 a83, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1344
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a84, v72
    v_accvgpr_write_b32 a85, v73
    v_accvgpr_write_b32 a86, v74
    v_accvgpr_write_b32 a87, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1408
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a88, v72
    v_accvgpr_write_b32 a89, v73
    v_accvgpr_write_b32 a90, v74
    v_accvgpr_write_b32 a91, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1472
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a92, v72
    v_accvgpr_write_b32 a93, v73
    v_accvgpr_write_b32 a94, v74
    v_accvgpr_write_b32 a95, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1536
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a96, v72
    v_accvgpr_write_b32 a97, v73
    v_accvgpr_write_b32 a98, v74
    v_accvgpr_write_b32 a99, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1600
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a100, v72
    v_accvgpr_write_b32 a101, v73
    v_accvgpr_write_b32 a102, v74
    v_accvgpr_write_b32 a103, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1664
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a104, v72
    v_accvgpr_write_b32 a105, v73
    v_accvgpr_write_b32 a106, v74
    v_accvgpr_write_b32 a107, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1728
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a108, v72
    v_accvgpr_write_b32 a109, v73
    v_accvgpr_write_b32 a110, v74
    v_accvgpr_write_b32 a111, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1792
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a112, v72
    v_accvgpr_write_b32 a113, v73
    v_accvgpr_write_b32 a114, v74
    v_accvgpr_write_b32 a115, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1856
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a116, v72
    v_accvgpr_write_b32 a117, v73
    v_accvgpr_write_b32 a118, v74
    v_accvgpr_write_b32 a119, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1920
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a120, v72
    v_accvgpr_write_b32 a121, v73
    v_accvgpr_write_b32 a122, v74
    v_accvgpr_write_b32 a123, v75
    global_load_dwordx4 v[72:75], v68, s[22:23] offset:1984
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a124, v72
    v_accvgpr_write_b32 a125, v73
    v_accvgpr_write_b32 a126, v74
    v_accvgpr_write_b32 a127, v75
    s_nop 1
    ; --- LH_512x512: 32x32 = 1024 hardware v_mfma_f32_16x16x16f16 ---
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[0:1], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[0:1], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[0:1], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[0:1], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[0:1], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[0:1], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[0:1], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[0:1], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[0:1], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[0:1], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[0:1], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[0:1], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[0:1], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[0:1], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[0:1], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[0:1], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[0:1], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[0:1], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[0:1], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[0:1], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[0:1], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[0:1], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[0:1], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[0:1], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[0:1], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[0:1], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[0:1], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[0:1], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[0:1], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[0:1], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[0:1], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[0:1], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[2:3], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[2:3], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[2:3], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[2:3], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[2:3], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[2:3], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[2:3], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[2:3], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[2:3], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[2:3], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[2:3], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[2:3], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[2:3], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[2:3], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[2:3], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[2:3], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[2:3], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[2:3], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[2:3], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[2:3], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[2:3], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[2:3], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[2:3], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[2:3], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[2:3], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[2:3], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[2:3], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[2:3], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[2:3], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[2:3], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[2:3], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[2:3], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[4:5], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[4:5], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[4:5], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[4:5], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[4:5], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[4:5], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[4:5], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[4:5], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[4:5], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[4:5], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[4:5], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[4:5], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[4:5], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[4:5], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[4:5], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[4:5], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[4:5], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[4:5], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[4:5], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[4:5], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[4:5], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[4:5], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[4:5], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[4:5], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[4:5], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[4:5], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[4:5], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[4:5], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[4:5], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[4:5], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[4:5], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[4:5], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[6:7], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[6:7], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[6:7], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[6:7], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[6:7], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[6:7], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[6:7], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[6:7], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[6:7], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[6:7], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[6:7], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[6:7], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[6:7], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[6:7], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[6:7], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[6:7], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[6:7], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[6:7], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[6:7], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[6:7], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[6:7], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[6:7], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[6:7], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[6:7], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[6:7], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[6:7], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[6:7], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[6:7], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[6:7], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[6:7], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[6:7], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[6:7], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[8:9], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[8:9], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[8:9], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[8:9], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[8:9], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[8:9], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[8:9], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[8:9], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[8:9], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[8:9], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[8:9], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[8:9], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[8:9], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[8:9], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[8:9], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[8:9], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[8:9], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[8:9], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[8:9], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[8:9], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[8:9], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[8:9], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[8:9], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[8:9], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[8:9], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[8:9], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[8:9], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[8:9], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[8:9], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[8:9], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[8:9], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[8:9], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[10:11], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[10:11], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[10:11], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[10:11], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[10:11], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[10:11], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[10:11], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[10:11], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[10:11], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[10:11], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[10:11], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[10:11], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[10:11], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[10:11], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[10:11], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[10:11], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[10:11], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[10:11], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[10:11], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[10:11], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[10:11], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[10:11], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[10:11], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[10:11], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[10:11], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[10:11], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[10:11], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[10:11], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[10:11], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[10:11], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[10:11], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[10:11], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[12:13], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[12:13], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[12:13], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[12:13], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[12:13], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[12:13], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[12:13], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[12:13], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[12:13], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[12:13], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[12:13], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[12:13], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[12:13], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[12:13], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[12:13], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[12:13], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[12:13], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[12:13], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[12:13], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[12:13], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[12:13], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[12:13], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[12:13], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[12:13], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[12:13], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[12:13], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[12:13], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[12:13], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[12:13], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[12:13], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[12:13], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[12:13], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[14:15], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[14:15], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[14:15], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[14:15], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[14:15], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[14:15], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[14:15], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[14:15], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[14:15], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[14:15], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[14:15], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[14:15], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[14:15], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[14:15], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[14:15], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[14:15], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[14:15], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[14:15], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[14:15], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[14:15], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[14:15], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[14:15], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[14:15], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[14:15], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[14:15], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[14:15], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[14:15], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[14:15], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[14:15], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[14:15], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[14:15], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[14:15], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[16:17], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[16:17], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[16:17], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[16:17], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[16:17], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[16:17], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[16:17], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[16:17], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[16:17], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[16:17], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[16:17], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[16:17], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[16:17], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[16:17], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[16:17], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[16:17], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[16:17], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[16:17], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[16:17], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[16:17], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[16:17], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[16:17], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[16:17], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[16:17], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[16:17], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[16:17], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[16:17], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[16:17], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[16:17], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[16:17], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[16:17], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[16:17], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[18:19], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[18:19], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[18:19], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[18:19], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[18:19], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[18:19], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[18:19], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[18:19], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[18:19], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[18:19], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[18:19], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[18:19], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[18:19], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[18:19], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[18:19], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[18:19], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[18:19], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[18:19], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[18:19], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[18:19], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[18:19], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[18:19], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[18:19], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[18:19], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[18:19], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[18:19], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[18:19], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[18:19], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[18:19], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[18:19], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[18:19], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[18:19], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[20:21], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[20:21], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[20:21], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[20:21], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[20:21], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[20:21], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[20:21], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[20:21], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[20:21], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[20:21], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[20:21], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[20:21], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[20:21], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[20:21], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[20:21], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[20:21], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[20:21], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[20:21], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[20:21], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[20:21], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[20:21], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[20:21], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[20:21], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[20:21], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[20:21], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[20:21], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[20:21], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[20:21], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[20:21], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[20:21], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[20:21], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[20:21], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[22:23], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[22:23], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[22:23], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[22:23], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[22:23], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[22:23], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[22:23], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[22:23], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[22:23], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[22:23], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[22:23], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[22:23], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[22:23], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[22:23], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[22:23], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[22:23], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[22:23], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[22:23], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[22:23], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[22:23], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[22:23], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[22:23], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[22:23], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[22:23], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[22:23], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[22:23], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[22:23], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[22:23], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[22:23], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[22:23], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[22:23], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[22:23], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[24:25], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[24:25], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[24:25], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[24:25], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[24:25], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[24:25], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[24:25], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[24:25], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[24:25], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[24:25], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[24:25], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[24:25], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[24:25], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[24:25], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[24:25], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[24:25], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[24:25], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[24:25], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[24:25], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[24:25], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[24:25], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[24:25], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[24:25], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[24:25], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[24:25], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[24:25], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[24:25], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[24:25], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[24:25], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[24:25], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[24:25], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[24:25], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[26:27], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[26:27], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[26:27], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[26:27], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[26:27], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[26:27], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[26:27], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[26:27], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[26:27], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[26:27], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[26:27], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[26:27], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[26:27], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[26:27], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[26:27], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[26:27], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[26:27], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[26:27], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[26:27], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[26:27], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[26:27], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[26:27], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[26:27], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[26:27], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[26:27], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[26:27], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[26:27], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[26:27], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[26:27], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[26:27], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[26:27], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[26:27], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[28:29], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[28:29], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[28:29], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[28:29], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[28:29], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[28:29], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[28:29], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[28:29], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[28:29], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[28:29], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[28:29], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[28:29], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[28:29], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[28:29], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[28:29], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[28:29], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[28:29], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[28:29], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[28:29], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[28:29], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[28:29], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[28:29], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[28:29], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[28:29], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[28:29], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[28:29], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[28:29], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[28:29], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[28:29], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[28:29], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[28:29], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[28:29], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[30:31], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[30:31], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[30:31], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[30:31], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[30:31], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[30:31], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[30:31], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[30:31], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[30:31], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[30:31], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[30:31], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[30:31], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[30:31], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[30:31], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[30:31], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[30:31], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[30:31], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[30:31], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[30:31], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[30:31], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[30:31], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[30:31], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[30:31], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[30:31], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[30:31], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[30:31], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[30:31], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[30:31], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[30:31], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[30:31], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[30:31], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[30:31], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[32:33], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[32:33], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[32:33], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[32:33], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[32:33], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[32:33], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[32:33], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[32:33], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[32:33], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[32:33], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[32:33], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[32:33], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[32:33], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[32:33], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[32:33], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[32:33], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[32:33], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[32:33], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[32:33], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[32:33], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[32:33], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[32:33], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[32:33], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[32:33], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[32:33], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[32:33], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[32:33], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[32:33], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[32:33], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[32:33], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[32:33], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[32:33], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[34:35], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[34:35], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[34:35], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[34:35], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[34:35], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[34:35], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[34:35], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[34:35], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[34:35], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[34:35], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[34:35], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[34:35], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[34:35], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[34:35], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[34:35], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[34:35], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[34:35], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[34:35], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[34:35], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[34:35], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[34:35], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[34:35], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[34:35], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[34:35], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[34:35], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[34:35], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[34:35], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[34:35], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[34:35], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[34:35], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[34:35], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[34:35], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[36:37], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[36:37], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[36:37], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[36:37], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[36:37], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[36:37], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[36:37], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[36:37], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[36:37], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[36:37], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[36:37], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[36:37], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[36:37], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[36:37], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[36:37], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[36:37], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[36:37], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[36:37], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[36:37], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[36:37], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[36:37], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[36:37], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[36:37], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[36:37], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[36:37], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[36:37], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[36:37], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[36:37], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[36:37], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[36:37], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[36:37], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[36:37], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[38:39], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[38:39], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[38:39], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[38:39], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[38:39], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[38:39], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[38:39], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[38:39], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[38:39], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[38:39], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[38:39], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[38:39], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[38:39], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[38:39], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[38:39], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[38:39], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[38:39], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[38:39], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[38:39], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[38:39], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[38:39], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[38:39], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[38:39], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[38:39], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[38:39], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[38:39], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[38:39], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[38:39], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[38:39], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[38:39], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[38:39], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[38:39], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[40:41], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[40:41], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[40:41], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[40:41], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[40:41], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[40:41], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[40:41], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[40:41], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[40:41], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[40:41], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[40:41], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[40:41], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[40:41], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[40:41], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[40:41], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[40:41], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[40:41], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[40:41], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[40:41], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[40:41], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[40:41], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[40:41], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[40:41], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[40:41], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[40:41], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[40:41], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[40:41], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[40:41], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[40:41], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[40:41], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[40:41], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[40:41], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[42:43], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[42:43], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[42:43], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[42:43], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[42:43], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[42:43], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[42:43], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[42:43], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[42:43], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[42:43], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[42:43], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[42:43], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[42:43], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[42:43], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[42:43], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[42:43], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[42:43], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[42:43], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[42:43], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[42:43], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[42:43], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[42:43], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[42:43], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[42:43], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[42:43], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[42:43], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[42:43], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[42:43], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[42:43], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[42:43], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[42:43], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[42:43], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[44:45], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[44:45], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[44:45], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[44:45], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[44:45], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[44:45], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[44:45], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[44:45], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[44:45], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[44:45], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[44:45], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[44:45], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[44:45], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[44:45], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[44:45], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[44:45], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[44:45], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[44:45], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[44:45], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[44:45], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[44:45], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[44:45], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[44:45], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[44:45], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[44:45], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[44:45], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[44:45], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[44:45], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[44:45], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[44:45], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[44:45], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[44:45], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[46:47], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[46:47], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[46:47], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[46:47], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[46:47], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[46:47], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[46:47], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[46:47], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[46:47], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[46:47], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[46:47], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[46:47], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[46:47], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[46:47], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[46:47], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[46:47], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[46:47], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[46:47], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[46:47], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[46:47], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[46:47], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[46:47], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[46:47], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[46:47], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[46:47], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[46:47], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[46:47], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[46:47], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[46:47], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[46:47], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[46:47], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[46:47], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[48:49], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[48:49], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[48:49], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[48:49], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[48:49], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[48:49], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[48:49], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[48:49], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[48:49], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[48:49], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[48:49], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[48:49], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[48:49], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[48:49], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[48:49], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[48:49], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[48:49], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[48:49], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[48:49], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[48:49], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[48:49], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[48:49], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[48:49], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[48:49], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[48:49], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[48:49], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[48:49], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[48:49], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[48:49], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[48:49], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[48:49], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[48:49], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[50:51], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[50:51], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[50:51], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[50:51], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[50:51], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[50:51], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[50:51], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[50:51], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[50:51], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[50:51], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[50:51], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[50:51], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[50:51], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[50:51], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[50:51], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[50:51], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[50:51], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[50:51], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[50:51], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[50:51], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[50:51], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[50:51], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[50:51], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[50:51], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[50:51], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[50:51], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[50:51], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[50:51], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[50:51], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[50:51], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[50:51], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[50:51], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[52:53], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[52:53], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[52:53], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[52:53], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[52:53], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[52:53], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[52:53], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[52:53], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[52:53], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[52:53], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[52:53], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[52:53], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[52:53], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[52:53], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[52:53], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[52:53], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[52:53], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[52:53], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[52:53], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[52:53], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[52:53], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[52:53], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[52:53], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[52:53], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[52:53], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[52:53], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[52:53], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[52:53], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[52:53], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[52:53], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[52:53], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[52:53], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[54:55], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[54:55], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[54:55], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[54:55], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[54:55], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[54:55], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[54:55], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[54:55], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[54:55], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[54:55], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[54:55], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[54:55], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[54:55], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[54:55], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[54:55], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[54:55], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[54:55], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[54:55], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[54:55], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[54:55], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[54:55], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[54:55], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[54:55], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[54:55], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[54:55], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[54:55], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[54:55], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[54:55], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[54:55], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[54:55], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[54:55], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[54:55], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[56:57], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[56:57], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[56:57], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[56:57], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[56:57], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[56:57], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[56:57], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[56:57], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[56:57], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[56:57], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[56:57], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[56:57], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[56:57], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[56:57], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[56:57], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[56:57], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[56:57], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[56:57], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[56:57], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[56:57], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[56:57], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[56:57], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[56:57], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[56:57], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[56:57], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[56:57], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[56:57], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[56:57], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[56:57], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[56:57], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[56:57], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[56:57], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[58:59], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[58:59], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[58:59], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[58:59], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[58:59], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[58:59], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[58:59], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[58:59], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[58:59], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[58:59], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[58:59], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[58:59], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[58:59], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[58:59], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[58:59], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[58:59], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[58:59], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[58:59], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[58:59], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[58:59], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[58:59], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[58:59], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[58:59], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[58:59], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[58:59], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[58:59], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[58:59], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[58:59], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[58:59], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[58:59], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[58:59], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[58:59], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[60:61], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[60:61], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[60:61], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[60:61], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[60:61], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[60:61], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[60:61], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[60:61], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[60:61], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[60:61], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[60:61], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[60:61], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[60:61], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[60:61], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[60:61], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[60:61], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[60:61], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[60:61], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[60:61], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[60:61], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[60:61], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[60:61], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[60:61], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[60:61], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[60:61], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[60:61], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[60:61], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[60:61], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[60:61], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[60:61], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[60:61], a[120:123]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[60:61], a[124:127]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[0:3], v[80:81], v[62:63], a[0:3]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[4:7], v[82:83], v[62:63], a[4:7]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[8:11], v[80:81], v[62:63], a[8:11]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[12:15], v[82:83], v[62:63], a[12:15]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[16:19], v[80:81], v[62:63], a[16:19]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[20:23], v[82:83], v[62:63], a[20:23]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[24:27], v[80:81], v[62:63], a[24:27]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[28:31], v[82:83], v[62:63], a[28:31]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[32:35], v[80:81], v[62:63], a[32:35]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[36:39], v[82:83], v[62:63], a[36:39]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[40:43], v[80:81], v[62:63], a[40:43]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[44:47], v[82:83], v[62:63], a[44:47]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[48:51], v[80:81], v[62:63], a[48:51]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[52:55], v[82:83], v[62:63], a[52:55]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[56:59], v[80:81], v[62:63], a[56:59]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[60:63], v[82:83], v[62:63], a[60:63]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[64:67], v[80:81], v[62:63], a[64:67]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[68:71], v[82:83], v[62:63], a[68:71]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[72:75], v[80:81], v[62:63], a[72:75]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[76:79], v[82:83], v[62:63], a[76:79]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[80:83], v[80:81], v[62:63], a[80:83]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[84:87], v[82:83], v[62:63], a[84:87]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[88:91], v[80:81], v[62:63], a[88:91]
    s_add_u32 s20, s20, 4096
    s_addc_u32 s21, s21, 0
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[92:95], v[82:83], v[62:63], a[92:95]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:512
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[96:99], v[80:81], v[62:63], a[96:99]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:1024
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[100:103], v[82:83], v[62:63], a[100:103]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:1536
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[104:107], v[80:81], v[62:63], a[104:107]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:2048
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[108:111], v[82:83], v[62:63], a[108:111]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:2560
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[112:115], v[80:81], v[62:63], a[112:115]
    global_load_dwordx2 v[80:81], v67, s[20:21] offset:3072
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[116:119], v[82:83], v[62:63], a[116:119]
    global_load_dwordx2 v[82:83], v67, s[20:21] offset:3584
    s_waitcnt vmcnt(1)
    v_mfma_f32_16x16x16f16 a[120:123], v[80:81], v[62:63], a[120:123]
    s_waitcnt vmcnt(0)
    v_mfma_f32_16x16x16f16 a[124:127], v[82:83], v[62:63], a[124:127]
    s_add_u32 s20, s20, 6144
    s_addc_u32 s21, s21, 0
    s_nop 3
    ; --- LH_512x512: Hardware v_sin_f32 + v_cvt_pkrtz_f16_f32 -> v0..v63 (next B!) ---
    v_accvgpr_read_b32 v72, a0
    v_accvgpr_read_b32 v73, a1
    v_accvgpr_read_b32 v74, a2
    v_accvgpr_read_b32 v75, a3
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v0,     v72, v73
    v_cvt_pkrtz_f16_f32 v1, v74, v75
    v_accvgpr_read_b32 v72, a4
    v_accvgpr_read_b32 v73, a5
    v_accvgpr_read_b32 v74, a6
    v_accvgpr_read_b32 v75, a7
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v2,     v72, v73
    v_cvt_pkrtz_f16_f32 v3, v74, v75
    v_accvgpr_read_b32 v72, a8
    v_accvgpr_read_b32 v73, a9
    v_accvgpr_read_b32 v74, a10
    v_accvgpr_read_b32 v75, a11
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v4,     v72, v73
    v_cvt_pkrtz_f16_f32 v5, v74, v75
    v_accvgpr_read_b32 v72, a12
    v_accvgpr_read_b32 v73, a13
    v_accvgpr_read_b32 v74, a14
    v_accvgpr_read_b32 v75, a15
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v6,     v72, v73
    v_cvt_pkrtz_f16_f32 v7, v74, v75
    v_accvgpr_read_b32 v72, a16
    v_accvgpr_read_b32 v73, a17
    v_accvgpr_read_b32 v74, a18
    v_accvgpr_read_b32 v75, a19
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v8,     v72, v73
    v_cvt_pkrtz_f16_f32 v9, v74, v75
    v_accvgpr_read_b32 v72, a20
    v_accvgpr_read_b32 v73, a21
    v_accvgpr_read_b32 v74, a22
    v_accvgpr_read_b32 v75, a23
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v10,     v72, v73
    v_cvt_pkrtz_f16_f32 v11, v74, v75
    v_accvgpr_read_b32 v72, a24
    v_accvgpr_read_b32 v73, a25
    v_accvgpr_read_b32 v74, a26
    v_accvgpr_read_b32 v75, a27
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v12,     v72, v73
    v_cvt_pkrtz_f16_f32 v13, v74, v75
    v_accvgpr_read_b32 v72, a28
    v_accvgpr_read_b32 v73, a29
    v_accvgpr_read_b32 v74, a30
    v_accvgpr_read_b32 v75, a31
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v14,     v72, v73
    v_cvt_pkrtz_f16_f32 v15, v74, v75
    v_accvgpr_read_b32 v72, a32
    v_accvgpr_read_b32 v73, a33
    v_accvgpr_read_b32 v74, a34
    v_accvgpr_read_b32 v75, a35
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v16,     v72, v73
    v_cvt_pkrtz_f16_f32 v17, v74, v75
    v_accvgpr_read_b32 v72, a36
    v_accvgpr_read_b32 v73, a37
    v_accvgpr_read_b32 v74, a38
    v_accvgpr_read_b32 v75, a39
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v18,     v72, v73
    v_cvt_pkrtz_f16_f32 v19, v74, v75
    v_accvgpr_read_b32 v72, a40
    v_accvgpr_read_b32 v73, a41
    v_accvgpr_read_b32 v74, a42
    v_accvgpr_read_b32 v75, a43
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v20,     v72, v73
    v_cvt_pkrtz_f16_f32 v21, v74, v75
    v_accvgpr_read_b32 v72, a44
    v_accvgpr_read_b32 v73, a45
    v_accvgpr_read_b32 v74, a46
    v_accvgpr_read_b32 v75, a47
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v22,     v72, v73
    v_cvt_pkrtz_f16_f32 v23, v74, v75
    v_accvgpr_read_b32 v72, a48
    v_accvgpr_read_b32 v73, a49
    v_accvgpr_read_b32 v74, a50
    v_accvgpr_read_b32 v75, a51
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v24,     v72, v73
    v_cvt_pkrtz_f16_f32 v25, v74, v75
    v_accvgpr_read_b32 v72, a52
    v_accvgpr_read_b32 v73, a53
    v_accvgpr_read_b32 v74, a54
    v_accvgpr_read_b32 v75, a55
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v26,     v72, v73
    v_cvt_pkrtz_f16_f32 v27, v74, v75
    v_accvgpr_read_b32 v72, a56
    v_accvgpr_read_b32 v73, a57
    v_accvgpr_read_b32 v74, a58
    v_accvgpr_read_b32 v75, a59
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v28,     v72, v73
    v_cvt_pkrtz_f16_f32 v29, v74, v75
    v_accvgpr_read_b32 v72, a60
    v_accvgpr_read_b32 v73, a61
    v_accvgpr_read_b32 v74, a62
    v_accvgpr_read_b32 v75, a63
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v30,     v72, v73
    v_cvt_pkrtz_f16_f32 v31, v74, v75
    v_accvgpr_read_b32 v72, a64
    v_accvgpr_read_b32 v73, a65
    v_accvgpr_read_b32 v74, a66
    v_accvgpr_read_b32 v75, a67
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v32,     v72, v73
    v_cvt_pkrtz_f16_f32 v33, v74, v75
    v_accvgpr_read_b32 v72, a68
    v_accvgpr_read_b32 v73, a69
    v_accvgpr_read_b32 v74, a70
    v_accvgpr_read_b32 v75, a71
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v34,     v72, v73
    v_cvt_pkrtz_f16_f32 v35, v74, v75
    v_accvgpr_read_b32 v72, a72
    v_accvgpr_read_b32 v73, a73
    v_accvgpr_read_b32 v74, a74
    v_accvgpr_read_b32 v75, a75
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v36,     v72, v73
    v_cvt_pkrtz_f16_f32 v37, v74, v75
    v_accvgpr_read_b32 v72, a76
    v_accvgpr_read_b32 v73, a77
    v_accvgpr_read_b32 v74, a78
    v_accvgpr_read_b32 v75, a79
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v38,     v72, v73
    v_cvt_pkrtz_f16_f32 v39, v74, v75
    v_accvgpr_read_b32 v72, a80
    v_accvgpr_read_b32 v73, a81
    v_accvgpr_read_b32 v74, a82
    v_accvgpr_read_b32 v75, a83
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v40,     v72, v73
    v_cvt_pkrtz_f16_f32 v41, v74, v75
    v_accvgpr_read_b32 v72, a84
    v_accvgpr_read_b32 v73, a85
    v_accvgpr_read_b32 v74, a86
    v_accvgpr_read_b32 v75, a87
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v42,     v72, v73
    v_cvt_pkrtz_f16_f32 v43, v74, v75
    v_accvgpr_read_b32 v72, a88
    v_accvgpr_read_b32 v73, a89
    v_accvgpr_read_b32 v74, a90
    v_accvgpr_read_b32 v75, a91
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v44,     v72, v73
    v_cvt_pkrtz_f16_f32 v45, v74, v75
    v_accvgpr_read_b32 v72, a92
    v_accvgpr_read_b32 v73, a93
    v_accvgpr_read_b32 v74, a94
    v_accvgpr_read_b32 v75, a95
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v46,     v72, v73
    v_cvt_pkrtz_f16_f32 v47, v74, v75
    v_accvgpr_read_b32 v72, a96
    v_accvgpr_read_b32 v73, a97
    v_accvgpr_read_b32 v74, a98
    v_accvgpr_read_b32 v75, a99
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v48,     v72, v73
    v_cvt_pkrtz_f16_f32 v49, v74, v75
    v_accvgpr_read_b32 v72, a100
    v_accvgpr_read_b32 v73, a101
    v_accvgpr_read_b32 v74, a102
    v_accvgpr_read_b32 v75, a103
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v50,     v72, v73
    v_cvt_pkrtz_f16_f32 v51, v74, v75
    v_accvgpr_read_b32 v72, a104
    v_accvgpr_read_b32 v73, a105
    v_accvgpr_read_b32 v74, a106
    v_accvgpr_read_b32 v75, a107
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v52,     v72, v73
    v_cvt_pkrtz_f16_f32 v53, v74, v75
    v_accvgpr_read_b32 v72, a108
    v_accvgpr_read_b32 v73, a109
    v_accvgpr_read_b32 v74, a110
    v_accvgpr_read_b32 v75, a111
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v54,     v72, v73
    v_cvt_pkrtz_f16_f32 v55, v74, v75
    v_accvgpr_read_b32 v72, a112
    v_accvgpr_read_b32 v73, a113
    v_accvgpr_read_b32 v74, a114
    v_accvgpr_read_b32 v75, a115
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v56,     v72, v73
    v_cvt_pkrtz_f16_f32 v57, v74, v75
    v_accvgpr_read_b32 v72, a116
    v_accvgpr_read_b32 v73, a117
    v_accvgpr_read_b32 v74, a118
    v_accvgpr_read_b32 v75, a119
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v58,     v72, v73
    v_cvt_pkrtz_f16_f32 v59, v74, v75
    v_accvgpr_read_b32 v72, a120
    v_accvgpr_read_b32 v73, a121
    v_accvgpr_read_b32 v74, a122
    v_accvgpr_read_b32 v75, a123
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v60,     v72, v73
    v_cvt_pkrtz_f16_f32 v61, v74, v75
    v_accvgpr_read_b32 v72, a124
    v_accvgpr_read_b32 v73, a125
    v_accvgpr_read_b32 v74, a126
    v_accvgpr_read_b32 v75, a127
    s_nop 1
    v_fract_f32_e32 v72, v72
    v_fract_f32_e32 v73, v73
    v_fract_f32_e32 v74, v74
    v_fract_f32_e32 v75, v75
    v_sin_f32_e32 v72, v72
    v_sin_f32_e32 v73, v73
    v_sin_f32_e32 v74, v74
    v_sin_f32_e32 v75, v75
    v_cvt_pkrtz_f16_f32 v62,     v72, v73
    v_cvt_pkrtz_f16_f32 v63, v74, v75
    s_sub_u32 s28, s28, 1
    s_cmp_gt_u32 s28, 0
    s_cbranch_scc1 .Lhidden_loop

    ; --------------------------------------------------------------------------
    ; Stage 3: Output Layer (512 -> 1) + ds_bpermute 4-way reduce + sigmoid(z)
    ;   s[20:21] now points directly to W_out[512] (2048 B), followed by b_out!
    ; --------------------------------------------------------------------------
    v_mov_b32_e32 v84, 0                    ; v84 = partial dot product accumulator

    global_load_dwordx4 v[72:75], v68, s[20:21] offset:0
    v_cvt_f32_f16_e32 v76, v0
    v_lshrrev_b32_e32 v80, 16, v0
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v1
    v_lshrrev_b32_e32 v81, 16, v1
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:64
    v_cvt_f32_f16_e32 v76, v2
    v_lshrrev_b32_e32 v80, 16, v2
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v3
    v_lshrrev_b32_e32 v81, 16, v3
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:128
    v_cvt_f32_f16_e32 v76, v4
    v_lshrrev_b32_e32 v80, 16, v4
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v5
    v_lshrrev_b32_e32 v81, 16, v5
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:192
    v_cvt_f32_f16_e32 v76, v6
    v_lshrrev_b32_e32 v80, 16, v6
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v7
    v_lshrrev_b32_e32 v81, 16, v7
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:256
    v_cvt_f32_f16_e32 v76, v8
    v_lshrrev_b32_e32 v80, 16, v8
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v9
    v_lshrrev_b32_e32 v81, 16, v9
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:320
    v_cvt_f32_f16_e32 v76, v10
    v_lshrrev_b32_e32 v80, 16, v10
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v11
    v_lshrrev_b32_e32 v81, 16, v11
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:384
    v_cvt_f32_f16_e32 v76, v12
    v_lshrrev_b32_e32 v80, 16, v12
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v13
    v_lshrrev_b32_e32 v81, 16, v13
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:448
    v_cvt_f32_f16_e32 v76, v14
    v_lshrrev_b32_e32 v80, 16, v14
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v15
    v_lshrrev_b32_e32 v81, 16, v15
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:512
    v_cvt_f32_f16_e32 v76, v16
    v_lshrrev_b32_e32 v80, 16, v16
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v17
    v_lshrrev_b32_e32 v81, 16, v17
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:576
    v_cvt_f32_f16_e32 v76, v18
    v_lshrrev_b32_e32 v80, 16, v18
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v19
    v_lshrrev_b32_e32 v81, 16, v19
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:640
    v_cvt_f32_f16_e32 v76, v20
    v_lshrrev_b32_e32 v80, 16, v20
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v21
    v_lshrrev_b32_e32 v81, 16, v21
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:704
    v_cvt_f32_f16_e32 v76, v22
    v_lshrrev_b32_e32 v80, 16, v22
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v23
    v_lshrrev_b32_e32 v81, 16, v23
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:768
    v_cvt_f32_f16_e32 v76, v24
    v_lshrrev_b32_e32 v80, 16, v24
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v25
    v_lshrrev_b32_e32 v81, 16, v25
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:832
    v_cvt_f32_f16_e32 v76, v26
    v_lshrrev_b32_e32 v80, 16, v26
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v27
    v_lshrrev_b32_e32 v81, 16, v27
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:896
    v_cvt_f32_f16_e32 v76, v28
    v_lshrrev_b32_e32 v80, 16, v28
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v29
    v_lshrrev_b32_e32 v81, 16, v29
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:960
    v_cvt_f32_f16_e32 v76, v30
    v_lshrrev_b32_e32 v80, 16, v30
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v31
    v_lshrrev_b32_e32 v81, 16, v31
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1024
    v_cvt_f32_f16_e32 v76, v32
    v_lshrrev_b32_e32 v80, 16, v32
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v33
    v_lshrrev_b32_e32 v81, 16, v33
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1088
    v_cvt_f32_f16_e32 v76, v34
    v_lshrrev_b32_e32 v80, 16, v34
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v35
    v_lshrrev_b32_e32 v81, 16, v35
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1152
    v_cvt_f32_f16_e32 v76, v36
    v_lshrrev_b32_e32 v80, 16, v36
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v37
    v_lshrrev_b32_e32 v81, 16, v37
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1216
    v_cvt_f32_f16_e32 v76, v38
    v_lshrrev_b32_e32 v80, 16, v38
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v39
    v_lshrrev_b32_e32 v81, 16, v39
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1280
    v_cvt_f32_f16_e32 v76, v40
    v_lshrrev_b32_e32 v80, 16, v40
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v41
    v_lshrrev_b32_e32 v81, 16, v41
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1344
    v_cvt_f32_f16_e32 v76, v42
    v_lshrrev_b32_e32 v80, 16, v42
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v43
    v_lshrrev_b32_e32 v81, 16, v43
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1408
    v_cvt_f32_f16_e32 v76, v44
    v_lshrrev_b32_e32 v80, 16, v44
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v45
    v_lshrrev_b32_e32 v81, 16, v45
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1472
    v_cvt_f32_f16_e32 v76, v46
    v_lshrrev_b32_e32 v80, 16, v46
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v47
    v_lshrrev_b32_e32 v81, 16, v47
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1536
    v_cvt_f32_f16_e32 v76, v48
    v_lshrrev_b32_e32 v80, 16, v48
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v49
    v_lshrrev_b32_e32 v81, 16, v49
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1600
    v_cvt_f32_f16_e32 v76, v50
    v_lshrrev_b32_e32 v80, 16, v50
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v51
    v_lshrrev_b32_e32 v81, 16, v51
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1664
    v_cvt_f32_f16_e32 v76, v52
    v_lshrrev_b32_e32 v80, 16, v52
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v53
    v_lshrrev_b32_e32 v81, 16, v53
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1728
    v_cvt_f32_f16_e32 v76, v54
    v_lshrrev_b32_e32 v80, 16, v54
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v55
    v_lshrrev_b32_e32 v81, 16, v55
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1792
    v_cvt_f32_f16_e32 v76, v56
    v_lshrrev_b32_e32 v80, 16, v56
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v57
    v_lshrrev_b32_e32 v81, 16, v57
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1856
    v_cvt_f32_f16_e32 v76, v58
    v_lshrrev_b32_e32 v80, 16, v58
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v59
    v_lshrrev_b32_e32 v81, 16, v59
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1920
    v_cvt_f32_f16_e32 v76, v60
    v_lshrrev_b32_e32 v80, 16, v60
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v61
    v_lshrrev_b32_e32 v81, 16, v61
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84
    global_load_dwordx4 v[72:75], v68, s[20:21] offset:1984
    v_cvt_f32_f16_e32 v76, v62
    v_lshrrev_b32_e32 v80, 16, v62
    v_cvt_f32_f16_e32 v77, v80
    v_cvt_f32_f16_e32 v78, v63
    v_lshrrev_b32_e32 v81, 16, v63
    v_cvt_f32_f16_e32 v79, v81
    s_waitcnt vmcnt(0)
    v_fma_f32 v84, v76, v72, v84
    v_fma_f32 v84, v77, v73, v84
    v_fma_f32 v84, v78, v74, v84
    v_fma_f32 v84, v79, v75, v84

    ; Load scalar b_out (at s[20:21] + 2048)
    s_load_dword s29, s[20:21], 0x800
    s_waitcnt lgkmcnt(0)

    ; 4-way cross-lane reduction across g=0,1,2,3 (lanes p, p+16, p+32, p+48) with ZERO LDS!
    ds_bpermute_b32 v85, v88, v84
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v84, v84, v85
    ds_bpermute_b32 v85, v89, v84
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v84, v84, v85

    ; Add b_out and compute sigmoid(z) = 1 / (1 + 2^(-z * log2(e)))
    v_add_f32_e32 v84, s29, v84
    v_mul_f32_e32 v84, 0xBFB8AA3B, v84      ; -log2(e) = -1.44269504f
    v_exp_f32_e32 v84, v84                  ; exp(-z)
    v_add_f32_e32 v84, 1.0, v84             ; 1 + exp(-z)
    v_rcp_f32_e32 v84, v84                  ; sigmoid(z) in [0, 1]

    ; Only lanes 0..15 (g == 0) emit the 16 pixel outputs!
    v_cmp_gt_u32_e32 vcc, 16, v64           ; 16 > lane -> lane in 0..15
    s_and_saveexec_b64 s[30:31], vcc
    s_cbranch_execz .Lout_done

    s_cmp_eq_u32 s17, 0
    s_cbranch_scc0 .Lstore_f32

    ; Store uint8 (round(sigmoid * 255.0))
    v_mul_f32_e32 v84, 0x437F0000, v84      ; * 255.0f
    v_add_f32_e32 v84, 0.5, v84             ; + 0.5f
    v_cvt_u32_f32_e32 v85, v84
    v_min_u32_e32 v85, 255, v85
    global_store_byte v71, v85, s[8:9]
    s_branch .Lout_done

.Lstore_f32:
    v_lshlrev_b32_e32 v86, 2, v71           ; byte offset = out_idx * 4
    global_store_dword v86, v84, s[8:9]

.Lout_done:
    s_mov_b64 exec, s[30:31]
    s_waitcnt vmcnt(0)
    s_endpgm
.Lsiren_end:
    .size siren_eval_mfma, .Lsiren_end - siren_eval_mfma

; ==============================================================================
; AMDHSA Kernel Descriptor (gfx90a — 0 LDS, 0 Scratch, 96 VGPR + 128 AccVGPR!)
; ==============================================================================
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel siren_eval_mfma
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 64
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_private_segment_buffer 0
    .amdhsa_user_sgpr_dispatch_ptr 0
    .amdhsa_user_sgpr_queue_ptr 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_dispatch_id 0
    .amdhsa_user_sgpr_flat_scratch_init 0
    .amdhsa_system_sgpr_private_segment_wavefront_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_sgpr_workgroup_info 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 224
    .amdhsa_next_free_sgpr 40
    .amdhsa_accum_offset 96
    .amdhsa_reserve_vcc 1
    .amdhsa_reserve_flat_scratch 0
    .amdhsa_reserve_xnack_mask 0
    .amdhsa_float_round_mode_32 0
    .amdhsa_float_round_mode_16_64 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_dx10_clamp 1
    .amdhsa_ieee_mode 1
    .amdhsa_fp16_overflow 0
    .amdhsa_tg_split 0
    .amdhsa_exception_fp_ieee_invalid_op 0
    .amdhsa_exception_fp_denorm_src 0
    .amdhsa_exception_fp_ieee_div_zero 0
    .amdhsa_exception_fp_ieee_overflow 0
    .amdhsa_exception_fp_ieee_underflow 0
    .amdhsa_exception_fp_ieee_inexact 0
    .amdhsa_exception_int_div_zero 0
.end_amdhsa_kernel

