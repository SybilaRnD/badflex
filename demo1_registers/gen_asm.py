#!/usr/bin/env python3
"""
Generates pure AMDGCN CDNA2 (gfx90a) assembly: badapple_gfx90a.s

ZERO LLVM IR. ZERO C++ GPU COMPILER. ZERO HBM. ZERO LDS. ZERO SCRATCH.
Every single lane across 8 GCDs x 104 CUs x 256 threads (212,992 lanes) stores
6,573 frames x 2 bits across BOTH register files of AMD Instinct MI250:
  - ArchVGPR v0..v205 : 206 registers -> Bit 0 (LSB)
  - AccVGPR  a0..a205 : 206 matrix accumulator registers -> Bit 1 (MSB)
  - AccVGPR  a208..a223: 16 matrix accumulator registers for optional --burn v_mfma
"""

import os
import sys

WORDS = 206
STRIDE_BYTES = 26624 * 4  # 106,496 bytes (0x1A000) per word across 26,624 lanes

def generate_asm(out_path: str):
    lines = []
    emit = lines.append

    emit(r'''; ==============================================================================
; BADFLEX — Pure AMDGCN CDNA2 (gfx90a) Register-Only Bad Apple!! Kernel
; ==============================================================================
; Target:   4 x AMD Instinct MI250 (8 GCDs, 832 CUs, 3,328 SIMDs, 212,992 lanes)
; Video:    512 x 384 @ 30 FPS, 2-bit grayscale (4 shades), 6,573 frames
; Audio:    48,000 Hz 16-bit uncompressed PCM (embedded in spare lanes!)
; Storage:  334.75 MiB living 100% inside silicon VGPR + Matrix AccVGPR files
;           v0..v205   (ArchVGPR) = Bit 0 (LSB) shift register (6,592 bits/lane)
;           a0..a205   (AccVGPR)  = Bit 1 (MSB) shift register (6,592 bits/lane)
; Memory:   0 bytes GPU HBM (VRAM), 0 bytes Scratch, 0 bytes LDS!
; ==============================================================================

.amdgcn_target "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"
.amdhsa_code_object_version 5

.text
.globl bad_apple_vgpr
.p2align 8
.type bad_apple_vgpr,@function

bad_apple_vgpr:
    ; --------------------------------------------------------------------------
    ; Entry ABI (Code Object v5, gfx90a):
    ;   s[0:1] = kernarg_segment_ptr (BadFlexArgs, 48 bytes)
    ;   s2     = workgroup_id_x      (0 .. 103)
    ;   v0     = workitem_id_x       (0 .. 255)
    ; --------------------------------------------------------------------------

    ; Save tid from v0 BEFORE loading bit-plane 0 into v0..v205!
    v_mov_b32_e32 v206, v0                  ; v206 = tid (0..255)

    ; Load BadFlexArgs from kernarg segment:
    ;   offset  0: uint64_t init_ptr   -> s[4:5]
    ;   offset  8: uint64_t out_ptr    -> s[6:7]
    ;   offset 16: uint64_t ctrl_ptr   -> s[8:9]
    ;   offset 24: uint64_t hwid_ptr   -> s[10:11]
    ;   offset 32: uint32_t num_frames -> s12
    ;   offset 36: uint32_t burn_iters -> s13
    s_load_dwordx4 s[4:7],   s[0:1], 0x00
    s_load_dwordx4 s[8:11],  s[0:1], 0x10
    s_load_dwordx2 s[12:13], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)

    ; Compute lane addressing:
    s_lshl_b32 s24, s2, 8                   ; s24 = wg_id * 256
    v_add_u32_e32 v207, s24, v206           ; v207 = lane_id = wg_id*256 + tid (0..26623)
    v_lshlrev_b32_e32 v208, 2, v207         ; v208 = lane_id * 4 (dword offset for init load)
    v_mov_b32_e32 v209, 0                   ; v209 = 0 (offset for ctrl[0] target_frame poll)

    s_lshl_b32 s25, s2, 2                   ; s25 = wg_id * 4
    v_mov_b32_e32 v211, s25                 ; v211 = hwid_ptr byte offset (wg_id * 4)
    s_add_u32 s26, s25, 64                  ; s26 = 64 + wg_id * 4 (ctrl->wg_status[wg_id])
    v_mov_b32_e32 v210, s26                 ; v210 = ctrl_ptr byte offset for wg_status

    ; --------------------------------------------------------------------------
    ; Phase 0a: Record real hardware HW_ID (SE_ID, SH_ID, CU_ID) via s_getreg_b32
    ; --------------------------------------------------------------------------
    s_getreg_b32 s18, hwreg(4)              ; HW_ID: SE[15:13] SH[12] CU[11:8] SIMD[5:4] WAVE[3:0]
    v_mov_b32_e32 v216, s18
    v_cmp_eq_u32_e32 vcc, 0, v206           ; tid == 0?
    s_and_saveexec_b64 s[20:21], vcc
    s_cbranch_execz .Lskip_hwid_write
    global_store_dword v211, v216, s[10:11] glc slc
.Lskip_hwid_write:
    s_mov_b64 exec, s[20:21]

    ; --------------------------------------------------------------------------
    ; Phase 0b: One-time load of Plane 0 (Bit 0 / LSB) -> ArchVGPR v0..v205
    ; After this phase completes, host zeroes & frees init_ptr completely!
    ; --------------------------------------------------------------------------''')

    for w in range(WORDS):
        emit(f"    global_load_dword v{w}, v208, s[4:5]")
        emit(f"    s_add_u32 s4, s4, {STRIDE_BYTES}")
        emit(f"    s_addc_u32 s5, s5, 0")
        if (w + 1) % 16 == 0 or w == WORDS - 1:
            emit("    s_waitcnt vmcnt(0)")

    emit(r'''
    ; --------------------------------------------------------------------------
    ; Phase 0c: One-time load of Plane 1 (Bit 1 / MSB) -> Matrix AccVGPR a0..a205
    ; Loaded in coalesced batches of 8 via v212..v219 -> v_accvgpr_write_b32
    ; --------------------------------------------------------------------------''')

    w = 0
    while w < WORDS:
        batch = min(8, WORDS - w)
        for k in range(batch):
            emit(f"    global_load_dword v{212 + k}, v208, s[4:5]")
            emit(f"    s_add_u32 s4, s4, {STRIDE_BYTES}")
            emit(f"    s_addc_u32 s5, s5, 0")
        emit("    s_waitcnt vmcnt(0)")
        for k in range(batch):
            emit(f"    v_accvgpr_write_b32 a{w + k}, v{212 + k}")
        w += batch

    emit(r'''    s_nop 1

    ; Zero init_ptr in SGPRs (we literally discard the pointer — never touch it again!)
    s_mov_b32 s4, 0
    s_mov_b32 s5, 0

    ; Wait for all 4 waves (256 lanes) on this CU to finish loading, then signal READY (=1)
    s_waitcnt vmcnt(0)
    s_barrier
    v_mov_b32_e32 v216, 1
    v_cmp_eq_u32_e32 vcc, 0, v206
    s_and_saveexec_b64 s[20:21], vcc
    s_cbranch_execz .Lskip_ready_wr
    global_store_dword v210, v216, s[8:9] glc slc
    s_waitcnt vmcnt(0)
.Lskip_ready_wr:
    s_mov_b64 exec, s[20:21]

    ; Prepare fp16x4 MFMA burn operands in v[218:221] (1.0h = 0x3C00 -> 0x3C003C00)
    v_mov_b32_e32 v218, 0x3C003C00
    v_mov_b32_e32 v219, 0x3C003C00
    v_mov_b32_e32 v220, 0x3C003C00
    v_mov_b32_e32 v221, 0x3C003C00

    ; Zero MFMA burn accumulators a208..a223
    v_mov_b32_e32 v212, 0''')
    for k in range(16):
        emit(f"    v_accvgpr_write_b32 a{208 + k}, v212")

    emit(r'''    s_nop 1

    ; --------------------------------------------------------------------------
    ; Phase 1: Pure Register-Only Playback Loop (6,573 frames, ZERO HBM READS!)
    ; --------------------------------------------------------------------------
    s_mov_b32 s14, 0                        ; cur_frame = 0

.Lframe_loop:
    s_add_u32 s15, s14, 1                   ; expected_target = cur_frame + 1

.Lpoll_host:
    global_load_dword v215, v209, s[8:9] glc slc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s16, v215           ; s16 = ctrl->target_frame
    s_cmp_eq_u32 s16, -1                    ; 0xFFFFFFFF = abort/stop
    s_cbranch_scc1 .Ldone
    s_cmp_lt_u32 s16, s15                   ; target_frame < cur_frame + 1?
    s_cbranch_scc0 .Lframe_ready
    s_sleep 1
    s_branch .Lpoll_host

.Lframe_ready:
    s_barrier

    ; 1) Extract 2-bit value for current frame:
    ;    LSB = v0 & 1  (ArchVGPR)
    ;    MSB = a0 & 1  (Matrix AccVGPR, kept in v213 for shift chain below!)
    v_accvgpr_read_b32 v213, a0
    s_nop 1
    v_and_b32_e32 v212, 1, v0               ; v212 = bit0 (LSB)
    v_and_b32_e32 v214, 1, v213             ; v214 = bit1 (MSB)
    v_lshl_or_b32 v212, v214, 1, v212       ; v212 = (bit1 << 1) | bit0  (0..3)

    ; Emit 1 byte per lane into zero-copy pinned host output strip (26 KiB/GCD)
    global_store_byte v207, v212, s[6:7] glc slc

    ; 2) Shift ArchVGPR chain v0..v205 right by 1 bit (1 instruction per register!)''')

    for i in range(WORDS - 1):
        emit(f"    v_alignbit_b32 v{i}, v{i + 1}, v{i}, 1")
    emit(f"    v_lshrrev_b32_e32 v{WORDS - 1}, 1, v{WORDS - 1}")

    emit(r'''
    ; 3) Shift Matrix AccVGPR chain a0..a205 right by 1 bit (v213 already holds a0!)
    ;    Ping-pong v213 <-> v214 with s_nop 1 wait states for 100% gfx90a hazard safety.''')

    cur, nxt = 213, 214
    for i in range(WORDS - 1):
        emit(f"    v_accvgpr_read_b32 v{nxt}, a{i + 1}")
        emit("    s_nop 1")
        emit(f"    v_alignbit_b32 v{cur}, v{nxt}, v{cur}, 1")
        emit("    s_nop 1")
        emit(f"    v_accvgpr_write_b32 a{i}, v{cur}")
        cur, nxt = nxt, cur
    emit(f"    v_lshrrev_b32_e32 v{cur}, 1, v{cur}")
    emit("    s_nop 1")
    emit(f"    v_accvgpr_write_b32 a{WORDS - 1}, v{cur}")
    emit("    s_nop 1")

    emit(r'''
    ; 4) Optional CU Matrix-Core Burn (--burn N): fire real v_mfma on bright pixels!
    s_cmp_eq_u32 s13, 0
    s_cbranch_scc1 .Lskip_burn
    v_cmp_le_u32_e32 vcc, 2, v212           ; bright lane (val >= 2)?
    s_and_saveexec_b64 s[20:21], vcc
    s_cbranch_execz .Lburn_done
    s_mov_b32 s19, s13
.Lburn_loop:
    v_mfma_f32_32x32x8f16 a[208:223], v[218:219], v[220:221], a[208:223]
    s_nop 7
    s_sub_u32 s19, s19, 1
    s_cmp_gt_u32 s19, 0
    s_cbranch_scc1 .Lburn_loop
.Lburn_done:
    s_mov_b64 exec, s[20:21]
.Lskip_burn:

    ; Ensure all 256 global_store_byte writes hit coherent host RAM before signalling
    s_waitcnt vmcnt(0)
    s_barrier

    ; Lane 0 writes wg_status[wg_id] = cur_frame + 2
    s_add_u32 s17, s14, 2
    v_mov_b32_e32 v216, s17
    v_cmp_eq_u32_e32 vcc, 0, v206
    s_and_saveexec_b64 s[20:21], vcc
    s_cbranch_execz .Lskip_frame_done_wr
    global_store_dword v210, v216, s[8:9] glc slc
    s_waitcnt vmcnt(0)
.Lskip_frame_done_wr:
    s_mov_b64 exec, s[20:21]

    ; Next frame
    s_add_u32 s14, s14, 1
    s_cmp_lt_u32 s14, s12
    s_cbranch_scc1 .Lframe_loop

.Ldone:
    s_endpgm
.Lfunc_end0:
    .size bad_apple_vgpr, .Lfunc_end0 - bad_apple_vgpr

; ==============================================================================
; AMDHSA Kernel Descriptor (gfx90a — 0 Scratch, 0 LDS, 224 VGPR + 224 AccVGPR)
; ==============================================================================
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel bad_apple_vgpr
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_private_segment_buffer 0
    .amdhsa_user_sgpr_dispatch_ptr 0
    .amdhsa_user_sgpr_queue_ptr 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_dispatch_id 0
    .amdhsa_user_sgpr_flat_scratch_init 0
    .amdhsa_system_sgpr_private_segment_wavefront_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_sgpr_workgroup_info 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 448
    .amdhsa_next_free_sgpr 40
    .amdhsa_accum_offset 224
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
    print(f"Generated {out_path} ({len(lines)} lines of pure gfx90a AMDGCN ASM)")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo1_registers/badapple_gfx90a.s"
    generate_asm(out)
