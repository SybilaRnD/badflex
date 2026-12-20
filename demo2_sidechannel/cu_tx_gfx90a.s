; ==============================================================================
; BADFLEX DEMO 2 — Pure gfx90a ASM 832-CU Silicon Contention TRANSMITTER
; ==============================================================================
; Uses 36 KiB LDS -> forces hardware scheduler to place EXACTLY 1 TX workgroup
; on each of the 104 physical CUs (36+36 = 72 > 64 KiB!), leaving 28 KiB free
; for 1 independent Receiver workgroup (24 KiB) on the EXACT SAME physical CU!
;
; Reads physical (SE_ID, CU_ID) from s_getreg_b32 hwreg(4):
;   phys_slot = (SE_ID << 4) | CU_ID  (0..127)
; If tx_frame[phys_slot] == 1 (WHITE): saturates CU's shared LDS & Matrix Cores
; If tx_frame[phys_slot] == 0 (BLACK): executes s_sleep 32 (total silicon quiet)
; ==============================================================================

.amdgcn_target "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"
.amdhsa_code_object_version 5

.text
.globl cu_tx_kernel
.p2align 8
.type cu_tx_kernel,@function

cu_tx_kernel:
    ; Entry: s[0:1] = kernarg_ptr (uint64_t tx_frame_ptr, uint64_t tx_ctrl_ptr)
    ;        s2     = wg_id_x (0..103)
    ;        v0     = tid_x   (0..255)
    s_load_dwordx4 s[4:7], s[0:1], 0x00     ; s[4:5]=tx_frame_ptr (128 u32), s[6:7]=tx_ctrl_ptr
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1

    ; Compute physical CU slot: phys_slot = (SE_ID << 4) | CU_ID  (0..127)
    s_getreg_b32 s10, hwreg(4, 13, 3)       ; SE_ID [15:13]
    s_getreg_b32 s11, hwreg(4, 8, 4)        ; CU_ID [11:8]
    s_lshl_b32 s10, s10, 4
    s_or_b32 s12, s10, s11                  ; s12 = phys_slot (0..127)
    s_lshl_b32 s13, s12, 2                  ; s13 = phys_slot * 4 (byte offset)
    v_mov_b32_e32 v1, s13                   ; v1  = byte offset into tx_frame_ptr
    v_mov_b32_e32 v2, 0                     ; v2  = 0 offset for tx_ctrl_ptr

    ; Bank-conflict LDS address: (tid & 63) * 128 -> hits bank 0 across all lanes!
    v_and_b32_e32 v3, 63, v0
    v_lshlrev_b32_e32 v3, 7, v3             ; v3 = 0 .. 8064 (< 36864 LDS!)
    v_mov_b32_e32 v4, 0x3C003C00
    v_mov_b32_e32 v5, 0x3C003C00
    v_mov_b32_e32 v6, 0x3C003C00
    v_mov_b32_e32 v7, 0x3C003C00
    ds_write_b32 v3, v4
    s_waitcnt lgkmcnt(0)

    ; Zero MFMA accumulators a0..a15
    v_mov_b32_e32 v8, 0
    v_accvgpr_write_b32 a0, v8
    v_accvgpr_write_b32 a1, v8
    v_accvgpr_write_b32 a2, v8
    v_accvgpr_write_b32 a3, v8
    v_accvgpr_write_b32 a4, v8
    v_accvgpr_write_b32 a5, v8
    v_accvgpr_write_b32 a6, v8
    v_accvgpr_write_b32 a7, v8
    v_accvgpr_write_b32 a8, v8
    v_accvgpr_write_b32 a9, v8
    v_accvgpr_write_b32 a10, v8
    v_accvgpr_write_b32 a11, v8
    v_accvgpr_write_b32 a12, v8
    v_accvgpr_write_b32 a13, v8
    v_accvgpr_write_b32 a14, v8
    v_accvgpr_write_b32 a15, v8
    s_nop 1

    ; Signal TX ready: tx_ctrl[16 + phys_slot] = 1 (from tid == 0)
    s_add_u32 s14, s13, 64
    v_mov_b32_e32 v9, s14
    v_mov_b32_e32 v10, 1
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_saveexec_b64 s[20:21], vcc
    s_cbranch_execz .Ltx_skip_rdy
    global_store_dword v9, v10, s[6:7] glc slc
    s_waitcnt vmcnt(0)
.Ltx_skip_rdy:
    s_mov_b64 exec, s[20:21]

.Ltx_main:
    ; Check stop flag in tx_ctrl[0]
    global_load_dword v11, v2, s[6:7] glc slc
    ; Load this physical CU's pixel (0=BLACK, 1=WHITE) from tx_frame[phys_slot]
    global_load_dword v12, v1, s[4:5] glc slc
    s_waitcnt vmcnt(0)

    v_readfirstlane_b32 s16, v11
    s_cmp_eq_u32 s16, -1
    s_cbranch_scc1 .Ltx_exit

    v_readfirstlane_b32 s17, v12
    s_cmp_eq_u32 s17, 0
    s_cbranch_scc1 .Ltx_black

    ; ---- WHITE CU: Saturate shared CU LDS crossbar + Matrix Core pipelines! ----
    s_mov_b32 s18, 48
.Ltx_burn:
    ds_read_b32 v13, v3
    ds_read_b32 v14, v3
    ds_write_b32 v3, v13
    v_mfma_f32_32x32x8f16 a[0:15], v[4:5], v[6:7], a[0:15]
    ds_read_b32 v13, v3
    ds_read_b32 v14, v3
    s_waitcnt lgkmcnt(0)
    s_sub_u32 s18, s18, 1
    s_cmp_gt_u32 s18, 0
    s_cbranch_scc1 .Ltx_burn
    s_branch .Ltx_main

.Ltx_black:
    ; ---- BLACK CU: Complete silence on LDS, VALU & Matrix Cores (~0.6 us) ----
    s_sleep 16
    s_branch .Ltx_main

.Ltx_exit:
    s_endpgm
.Ltx_end:
    .size cu_tx_kernel, .Ltx_end - cu_tx_kernel

.section .rodata,#alloc
.p2align 6
.amdhsa_kernel cu_tx_kernel
    .amdhsa_group_segment_fixed_size 36864  ; 36 KiB LDS -> max 1 TX WG per CU!
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 16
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
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 32
    .amdhsa_accum_offset 32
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
