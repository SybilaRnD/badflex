#!/usr/bin/env python3
"""
Generates pure AMDGCN CDNA2 (gfx90a) Matrix-Core SIREN evaluator: siren_mfma_gfx90a.s

Evaluates ONE SINGLE CONTINUOUS ANALYTICAL FORMULA f(x, y, t) -> brightness
for arbitrary resolution (512x384, 1080p, 4K!) and arbitrary continuous time t in [-1, 1]:
  - ZERO video data, ZERO lookup tables, ZERO hash grids
  - ZERO LDS (.amdhsa_group_segment_fixed_size 0)
  - ZERO Scratch (.amdhsa_private_segment_fixed_size 0)
  - 100% hardware Matrix Cores (`v_mfma_f32_16x16x16f16`) + `v_fract_f32` + `v_sin_f32`
    + `v_cvt_pkrtz_f16_f32` + `ds_bpermute_b32` + `v_exp_f32` + `v_rcp_f32`
  - 96 ArchVGPR + 128 AccVGPR = 224 unified regs -> 2 waves/SIMD = 6,656 concurrent Wave64s!
  - Register-to-register layer chaining: B-layout == D-layout on v_mfma_f32_16x16x16f16!
"""

import sys


def emit_mfma_layer(emit, num_ib: int, num_ob: int, w_bytes: int, label_prefix: str):
    """
    Computes Y[512, 16] = sin(2*pi * (W[512, 16*num_ib] @ X[16*num_ib, 16] + b[512]))
    and packs output FP16 directly back into X (v0..v63) in exact MFMA B-layout!

    Precondition:
      s[20:21] points to W (packed in [ib][ob][lane64][4x f16] sequential order!)
      v0..(2*num_ib-1) holds input X in FP16x2
      v67 = lane * 8 (for coalesced 64-lane global_load_dwordx2 of 512-byte tiles)
      v68 = g * 16   (for global_load_dwordx4 of 4 FP32 biases)
    Postcondition:
      s[20:21] advanced by w_bytes + 2048 (points directly to next layer's W!)
      v0..v63 holds next layer's FP16x2 activations!
    """
    # 1. Load bias vector b[0..511] (located at s[20:21] + w_bytes) -> initialize a0..a127!
    emit(f"    ; --- {label_prefix}: Init AccVGPR a0..a127 from FP32 bias vector ---")
    emit(f"    s_add_u32 s22, s20, {w_bytes}")
    emit(f"    s_addc_u32 s23, s21, 0")
    for ob in range(num_ob):
        off = (ob % 64) * 64  # max 31*64 = 1984 < 4095! Fits in 13-bit signed immediate!
        emit(f"    global_load_dwordx4 v[72:75], v68, s[22:23] offset:{off}")
        emit(f"    s_waitcnt vmcnt(0)")
        for r in range(4):
            emit(f"    v_accvgpr_write_b32 a{ob * 4 + r}, v{72 + r}")
    emit("    s_nop 1")

    # 2. Outer loop over ib (input 16-blocks), inner loop over ob (0..31 output 16-blocks)
    #    32 independent accumulators a[0:3]..a[124:127] in inner loop => ZERO RAW hazard!
    #    Double-buffered weight loads A0=v[80:81], A1=v[82:83] with 8-tile immediate offsets!
    emit(f"    ; --- {label_prefix}: {num_ib}x{num_ob} = {num_ib*num_ob} hardware v_mfma_f32_16x16x16f16 ---")
    total_tiles = num_ib * num_ob
    # Prime first tile (ib=0, ob=0) into A0 = v[80:81]
    emit("    global_load_dwordx2 v[80:81], v67, s[20:21] offset:0")

    tile_idx = 0
    for ib in range(num_ib):
        vb0, vb1 = ib * 2, ib * 2 + 1
        for ob in range(num_ob):
            cur_a = (80, 81) if (tile_idx & 1) == 0 else (82, 83)
            nxt_a = (82, 83) if (tile_idx & 1) == 0 else (80, 81)

            # Issue prefetch for NEXT tile before waiting on CURRENT tile!
            nxt_idx = tile_idx + 1
            if nxt_idx < total_tiles:
                off_in_chunk = (nxt_idx & 7) * 512
                if (nxt_idx & 7) == 0:
                    emit("    s_add_u32 s20, s20, 4096")
                    emit("    s_addc_u32 s21, s21, 0")
                emit(f"    global_load_dwordx2 v[{nxt_a[0]}:{nxt_a[1]}], v67, s[20:21] offset:{off_in_chunk}")
                emit("    s_waitcnt vmcnt(1)")
            else:
                emit("    s_waitcnt vmcnt(0)")

            a0, a3 = ob * 4, ob * 4 + 3
            emit(f"    v_mfma_f32_16x16x16f16 a[{a0}:{a3}], v[{cur_a[0]}:{cur_a[1]}], v[{vb0}:{vb1}], a[{a0}:{a3}]")
            tile_idx += 1

    # Advance s[20:21] past the final 4096-byte chunk + 2048-byte bias vector -> next layer W!
    # We already added ((total_tiles - 1) // 8) * 4096; remaining to w_bytes + 2048:
    already_added = ((total_tiles - 1) // 8) * 4096
    rem_advance = (w_bytes + 2048) - already_added
    emit(f"    s_add_u32 s20, s20, {rem_advance}")
    emit(f"    s_addc_u32 s21, s21, 0")

    # Wait 4 cycles after final MFMA before reading last accumulator
    emit("    s_nop 3")

    # 3. Apply hardware v_fract_f32 + v_sin_f32 (sin(2*pi*u)!) & pack FP32 -> FP16x2 directly into v0..v63!
    emit(f"    ; --- {label_prefix}: Hardware v_sin_f32 + v_cvt_pkrtz_f16_f32 -> v0..v63 (next B!) ---")
    for ob in range(num_ob):
        for r in range(4):
            emit(f"    v_accvgpr_read_b32 v{72 + r}, a{ob * 4 + r}")
        emit("    s_nop 1")
        for r in range(4):
            emit(f"    v_fract_f32_e32 v{72 + r}, v{72 + r}")
        for r in range(4):
            emit(f"    v_sin_f32_e32 v{72 + r}, v{72 + r}")
        emit(f"    v_cvt_pkrtz_f16_f32 v{ob * 2},     v72, v73")
        emit(f"    v_cvt_pkrtz_f16_f32 v{ob * 2 + 1}, v74, v75")


def generate_siren_asm(out_path: str):
    lines = []
    emit = lines.append

    emit(r'''; ==============================================================================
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
''')

    for ib in range(4):
        off = ib * 64
        emit(f"    ; Fourier block ib={ib} (dims {ib*16}..{ib*16+15})")
        emit(f"    global_load_dwordx4 v[72:75], v68, s[20:21] offset:{off}")  # wx
        emit(f"    global_load_dwordx4 v[76:79], v68, s[22:23] offset:{off}")  # wy
        emit(f"    global_load_dwordx4 v[80:83], v68, s[24:25] offset:{off}")  # wt
        emit(f"    global_load_dwordx4 v[84:87], v68, s[26:27] offset:{off}")  # ph
        emit("    s_waitcnt vmcnt(0)")
        for r in range(4):
            emit(f"    v_fma_f32 v{84+r}, v{80+r}, s16, v{84+r}")   # wt*t + ph
            emit(f"    v_fma_f32 v{84+r}, v{76+r}, v70, v{84+r}")   # + wy*y
            emit(f"    v_fma_f32 v{84+r}, v{72+r}, v69, v{84+r}")   # + wx*x
            emit(f"    v_fract_f32_e32 v{84+r}, v{84+r}")
            emit(f"    v_sin_f32_e32   v{84+r}, v{84+r}")
        emit(f"    v_cvt_pkrtz_f16_f32 v{ib*2},     v84, v85")
        emit(f"    v_cvt_pkrtz_f16_f32 v{ib*2 + 1}, v86, v87")

    emit(r'''
    ; --------------------------------------------------------------------------
    ; Stage 1: L0 (64 -> 512, 4x32 MFMA tiles)
    ; --------------------------------------------------------------------------
    s_mov_b32 s20, s6
    s_mov_b32 s21, s7
''')
    emit_mfma_layer(emit, num_ib=4, num_ob=32, w_bytes=4 * 32 * 512, label_prefix="L0_64x512")

    emit(r'''
    ; --------------------------------------------------------------------------
    ; Stage 2: 5x Hidden SIREN Layers L1..L5 (512 -> 512, looped to stay in I$!)
    ; --------------------------------------------------------------------------
    s_mov_b32 s28, 5                        ; 5 hidden 512x512 layers!
.Lhidden_loop:
''')
    emit_mfma_layer(emit, num_ib=32, num_ob=32, w_bytes=32 * 32 * 512, label_prefix="LH_512x512")

    emit(r'''    s_sub_u32 s28, s28, 1
    s_cmp_gt_u32 s28, 0
    s_cbranch_scc1 .Lhidden_loop

    ; --------------------------------------------------------------------------
    ; Stage 3: Output Layer (512 -> 1) + ds_bpermute 4-way reduce + sigmoid(z)
    ;   s[20:21] now points directly to W_out[512] (2048 B), followed by b_out!
    ; --------------------------------------------------------------------------
    v_mov_b32_e32 v84, 0                    ; v84 = partial dot product accumulator
''')
    for ob in range(32):
        off = ob * 64
        vlo, vhi = ob * 2, ob * 2 + 1
        emit(f"    global_load_dwordx4 v[72:75], v68, s[20:21] offset:{off}")
        emit(f"    v_cvt_f32_f16_e32 v76, v{vlo}")
        emit(f"    v_lshrrev_b32_e32 v80, 16, v{vlo}")
        emit(f"    v_cvt_f32_f16_e32 v77, v80")
        emit(f"    v_cvt_f32_f16_e32 v78, v{vhi}")
        emit(f"    v_lshrrev_b32_e32 v81, 16, v{vhi}")
        emit(f"    v_cvt_f32_f16_e32 v79, v81")
        emit("    s_waitcnt vmcnt(0)")
        emit("    v_fma_f32 v84, v76, v72, v84")
        emit("    v_fma_f32 v84, v77, v73, v84")
        emit("    v_fma_f32 v84, v78, v74, v84")
        emit("    v_fma_f32 v84, v79, v75, v84")

    emit(r'''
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
''')

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_path} ({len(lines)} lines of pure gfx90a v_mfma + v_sin_f32 ASM)")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo3_siren_formula/siren_mfma_gfx90a.s"
    generate_siren_asm(out)
