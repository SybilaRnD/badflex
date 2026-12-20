; ==============================================================================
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
    ; --------------------------------------------------------------------------
    global_load_dword v0, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v1, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v2, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v3, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v4, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v5, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v6, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v7, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v8, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v9, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v10, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v11, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v12, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v13, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v14, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v15, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v16, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v17, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v18, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v19, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v20, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v21, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v22, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v23, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v24, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v25, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v26, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v27, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v28, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v29, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v30, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v31, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v32, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v33, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v34, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v35, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v36, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v37, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v38, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v39, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v40, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v41, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v42, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v43, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v44, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v45, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v46, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v47, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v48, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v49, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v50, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v51, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v52, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v53, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v54, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v55, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v56, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v57, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v58, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v59, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v60, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v61, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v62, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v63, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v64, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v65, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v66, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v67, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v68, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v69, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v70, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v71, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v72, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v73, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v74, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v75, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v76, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v77, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v78, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v79, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v80, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v81, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v82, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v83, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v84, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v85, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v86, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v87, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v88, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v89, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v90, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v91, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v92, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v93, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v94, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v95, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v96, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v97, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v98, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v99, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v100, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v101, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v102, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v103, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v104, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v105, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v106, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v107, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v108, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v109, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v110, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v111, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v112, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v113, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v114, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v115, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v116, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v117, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v118, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v119, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v120, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v121, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v122, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v123, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v124, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v125, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v126, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v127, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v128, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v129, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v130, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v131, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v132, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v133, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v134, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v135, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v136, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v137, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v138, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v139, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v140, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v141, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v142, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v143, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v144, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v145, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v146, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v147, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v148, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v149, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v150, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v151, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v152, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v153, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v154, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v155, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v156, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v157, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v158, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v159, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v160, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v161, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v162, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v163, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v164, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v165, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v166, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v167, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v168, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v169, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v170, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v171, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v172, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v173, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v174, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v175, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v176, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v177, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v178, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v179, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v180, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v181, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v182, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v183, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v184, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v185, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v186, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v187, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v188, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v189, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v190, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v191, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    global_load_dword v192, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v193, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v194, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v195, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v196, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v197, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v198, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v199, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v200, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v201, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v202, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v203, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v204, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v205, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)

    ; --------------------------------------------------------------------------
    ; Phase 0c: One-time load of Plane 1 (Bit 1 / MSB) -> Matrix AccVGPR a0..a205
    ; Loaded in coalesced batches of 8 via v212..v219 -> v_accvgpr_write_b32
    ; --------------------------------------------------------------------------
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a0, v212
    v_accvgpr_write_b32 a1, v213
    v_accvgpr_write_b32 a2, v214
    v_accvgpr_write_b32 a3, v215
    v_accvgpr_write_b32 a4, v216
    v_accvgpr_write_b32 a5, v217
    v_accvgpr_write_b32 a6, v218
    v_accvgpr_write_b32 a7, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a8, v212
    v_accvgpr_write_b32 a9, v213
    v_accvgpr_write_b32 a10, v214
    v_accvgpr_write_b32 a11, v215
    v_accvgpr_write_b32 a12, v216
    v_accvgpr_write_b32 a13, v217
    v_accvgpr_write_b32 a14, v218
    v_accvgpr_write_b32 a15, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a16, v212
    v_accvgpr_write_b32 a17, v213
    v_accvgpr_write_b32 a18, v214
    v_accvgpr_write_b32 a19, v215
    v_accvgpr_write_b32 a20, v216
    v_accvgpr_write_b32 a21, v217
    v_accvgpr_write_b32 a22, v218
    v_accvgpr_write_b32 a23, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a24, v212
    v_accvgpr_write_b32 a25, v213
    v_accvgpr_write_b32 a26, v214
    v_accvgpr_write_b32 a27, v215
    v_accvgpr_write_b32 a28, v216
    v_accvgpr_write_b32 a29, v217
    v_accvgpr_write_b32 a30, v218
    v_accvgpr_write_b32 a31, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a32, v212
    v_accvgpr_write_b32 a33, v213
    v_accvgpr_write_b32 a34, v214
    v_accvgpr_write_b32 a35, v215
    v_accvgpr_write_b32 a36, v216
    v_accvgpr_write_b32 a37, v217
    v_accvgpr_write_b32 a38, v218
    v_accvgpr_write_b32 a39, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a40, v212
    v_accvgpr_write_b32 a41, v213
    v_accvgpr_write_b32 a42, v214
    v_accvgpr_write_b32 a43, v215
    v_accvgpr_write_b32 a44, v216
    v_accvgpr_write_b32 a45, v217
    v_accvgpr_write_b32 a46, v218
    v_accvgpr_write_b32 a47, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a48, v212
    v_accvgpr_write_b32 a49, v213
    v_accvgpr_write_b32 a50, v214
    v_accvgpr_write_b32 a51, v215
    v_accvgpr_write_b32 a52, v216
    v_accvgpr_write_b32 a53, v217
    v_accvgpr_write_b32 a54, v218
    v_accvgpr_write_b32 a55, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a56, v212
    v_accvgpr_write_b32 a57, v213
    v_accvgpr_write_b32 a58, v214
    v_accvgpr_write_b32 a59, v215
    v_accvgpr_write_b32 a60, v216
    v_accvgpr_write_b32 a61, v217
    v_accvgpr_write_b32 a62, v218
    v_accvgpr_write_b32 a63, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a64, v212
    v_accvgpr_write_b32 a65, v213
    v_accvgpr_write_b32 a66, v214
    v_accvgpr_write_b32 a67, v215
    v_accvgpr_write_b32 a68, v216
    v_accvgpr_write_b32 a69, v217
    v_accvgpr_write_b32 a70, v218
    v_accvgpr_write_b32 a71, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a72, v212
    v_accvgpr_write_b32 a73, v213
    v_accvgpr_write_b32 a74, v214
    v_accvgpr_write_b32 a75, v215
    v_accvgpr_write_b32 a76, v216
    v_accvgpr_write_b32 a77, v217
    v_accvgpr_write_b32 a78, v218
    v_accvgpr_write_b32 a79, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a80, v212
    v_accvgpr_write_b32 a81, v213
    v_accvgpr_write_b32 a82, v214
    v_accvgpr_write_b32 a83, v215
    v_accvgpr_write_b32 a84, v216
    v_accvgpr_write_b32 a85, v217
    v_accvgpr_write_b32 a86, v218
    v_accvgpr_write_b32 a87, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a88, v212
    v_accvgpr_write_b32 a89, v213
    v_accvgpr_write_b32 a90, v214
    v_accvgpr_write_b32 a91, v215
    v_accvgpr_write_b32 a92, v216
    v_accvgpr_write_b32 a93, v217
    v_accvgpr_write_b32 a94, v218
    v_accvgpr_write_b32 a95, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a96, v212
    v_accvgpr_write_b32 a97, v213
    v_accvgpr_write_b32 a98, v214
    v_accvgpr_write_b32 a99, v215
    v_accvgpr_write_b32 a100, v216
    v_accvgpr_write_b32 a101, v217
    v_accvgpr_write_b32 a102, v218
    v_accvgpr_write_b32 a103, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a104, v212
    v_accvgpr_write_b32 a105, v213
    v_accvgpr_write_b32 a106, v214
    v_accvgpr_write_b32 a107, v215
    v_accvgpr_write_b32 a108, v216
    v_accvgpr_write_b32 a109, v217
    v_accvgpr_write_b32 a110, v218
    v_accvgpr_write_b32 a111, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a112, v212
    v_accvgpr_write_b32 a113, v213
    v_accvgpr_write_b32 a114, v214
    v_accvgpr_write_b32 a115, v215
    v_accvgpr_write_b32 a116, v216
    v_accvgpr_write_b32 a117, v217
    v_accvgpr_write_b32 a118, v218
    v_accvgpr_write_b32 a119, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a120, v212
    v_accvgpr_write_b32 a121, v213
    v_accvgpr_write_b32 a122, v214
    v_accvgpr_write_b32 a123, v215
    v_accvgpr_write_b32 a124, v216
    v_accvgpr_write_b32 a125, v217
    v_accvgpr_write_b32 a126, v218
    v_accvgpr_write_b32 a127, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a128, v212
    v_accvgpr_write_b32 a129, v213
    v_accvgpr_write_b32 a130, v214
    v_accvgpr_write_b32 a131, v215
    v_accvgpr_write_b32 a132, v216
    v_accvgpr_write_b32 a133, v217
    v_accvgpr_write_b32 a134, v218
    v_accvgpr_write_b32 a135, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a136, v212
    v_accvgpr_write_b32 a137, v213
    v_accvgpr_write_b32 a138, v214
    v_accvgpr_write_b32 a139, v215
    v_accvgpr_write_b32 a140, v216
    v_accvgpr_write_b32 a141, v217
    v_accvgpr_write_b32 a142, v218
    v_accvgpr_write_b32 a143, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a144, v212
    v_accvgpr_write_b32 a145, v213
    v_accvgpr_write_b32 a146, v214
    v_accvgpr_write_b32 a147, v215
    v_accvgpr_write_b32 a148, v216
    v_accvgpr_write_b32 a149, v217
    v_accvgpr_write_b32 a150, v218
    v_accvgpr_write_b32 a151, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a152, v212
    v_accvgpr_write_b32 a153, v213
    v_accvgpr_write_b32 a154, v214
    v_accvgpr_write_b32 a155, v215
    v_accvgpr_write_b32 a156, v216
    v_accvgpr_write_b32 a157, v217
    v_accvgpr_write_b32 a158, v218
    v_accvgpr_write_b32 a159, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a160, v212
    v_accvgpr_write_b32 a161, v213
    v_accvgpr_write_b32 a162, v214
    v_accvgpr_write_b32 a163, v215
    v_accvgpr_write_b32 a164, v216
    v_accvgpr_write_b32 a165, v217
    v_accvgpr_write_b32 a166, v218
    v_accvgpr_write_b32 a167, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a168, v212
    v_accvgpr_write_b32 a169, v213
    v_accvgpr_write_b32 a170, v214
    v_accvgpr_write_b32 a171, v215
    v_accvgpr_write_b32 a172, v216
    v_accvgpr_write_b32 a173, v217
    v_accvgpr_write_b32 a174, v218
    v_accvgpr_write_b32 a175, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a176, v212
    v_accvgpr_write_b32 a177, v213
    v_accvgpr_write_b32 a178, v214
    v_accvgpr_write_b32 a179, v215
    v_accvgpr_write_b32 a180, v216
    v_accvgpr_write_b32 a181, v217
    v_accvgpr_write_b32 a182, v218
    v_accvgpr_write_b32 a183, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a184, v212
    v_accvgpr_write_b32 a185, v213
    v_accvgpr_write_b32 a186, v214
    v_accvgpr_write_b32 a187, v215
    v_accvgpr_write_b32 a188, v216
    v_accvgpr_write_b32 a189, v217
    v_accvgpr_write_b32 a190, v218
    v_accvgpr_write_b32 a191, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v218, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v219, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a192, v212
    v_accvgpr_write_b32 a193, v213
    v_accvgpr_write_b32 a194, v214
    v_accvgpr_write_b32 a195, v215
    v_accvgpr_write_b32 a196, v216
    v_accvgpr_write_b32 a197, v217
    v_accvgpr_write_b32 a198, v218
    v_accvgpr_write_b32 a199, v219
    global_load_dword v212, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v213, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v214, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v215, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v216, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    global_load_dword v217, v208, s[4:5]
    s_add_u32 s4, s4, 106496
    s_addc_u32 s5, s5, 0
    s_waitcnt vmcnt(0)
    v_accvgpr_write_b32 a200, v212
    v_accvgpr_write_b32 a201, v213
    v_accvgpr_write_b32 a202, v214
    v_accvgpr_write_b32 a203, v215
    v_accvgpr_write_b32 a204, v216
    v_accvgpr_write_b32 a205, v217
    s_nop 1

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
    v_mov_b32_e32 v212, 0
    v_accvgpr_write_b32 a208, v212
    v_accvgpr_write_b32 a209, v212
    v_accvgpr_write_b32 a210, v212
    v_accvgpr_write_b32 a211, v212
    v_accvgpr_write_b32 a212, v212
    v_accvgpr_write_b32 a213, v212
    v_accvgpr_write_b32 a214, v212
    v_accvgpr_write_b32 a215, v212
    v_accvgpr_write_b32 a216, v212
    v_accvgpr_write_b32 a217, v212
    v_accvgpr_write_b32 a218, v212
    v_accvgpr_write_b32 a219, v212
    v_accvgpr_write_b32 a220, v212
    v_accvgpr_write_b32 a221, v212
    v_accvgpr_write_b32 a222, v212
    v_accvgpr_write_b32 a223, v212
    s_nop 1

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

    ; 2) Shift ArchVGPR chain v0..v205 right by 1 bit (1 instruction per register!)
    v_alignbit_b32 v0, v1, v0, 1
    v_alignbit_b32 v1, v2, v1, 1
    v_alignbit_b32 v2, v3, v2, 1
    v_alignbit_b32 v3, v4, v3, 1
    v_alignbit_b32 v4, v5, v4, 1
    v_alignbit_b32 v5, v6, v5, 1
    v_alignbit_b32 v6, v7, v6, 1
    v_alignbit_b32 v7, v8, v7, 1
    v_alignbit_b32 v8, v9, v8, 1
    v_alignbit_b32 v9, v10, v9, 1
    v_alignbit_b32 v10, v11, v10, 1
    v_alignbit_b32 v11, v12, v11, 1
    v_alignbit_b32 v12, v13, v12, 1
    v_alignbit_b32 v13, v14, v13, 1
    v_alignbit_b32 v14, v15, v14, 1
    v_alignbit_b32 v15, v16, v15, 1
    v_alignbit_b32 v16, v17, v16, 1
    v_alignbit_b32 v17, v18, v17, 1
    v_alignbit_b32 v18, v19, v18, 1
    v_alignbit_b32 v19, v20, v19, 1
    v_alignbit_b32 v20, v21, v20, 1
    v_alignbit_b32 v21, v22, v21, 1
    v_alignbit_b32 v22, v23, v22, 1
    v_alignbit_b32 v23, v24, v23, 1
    v_alignbit_b32 v24, v25, v24, 1
    v_alignbit_b32 v25, v26, v25, 1
    v_alignbit_b32 v26, v27, v26, 1
    v_alignbit_b32 v27, v28, v27, 1
    v_alignbit_b32 v28, v29, v28, 1
    v_alignbit_b32 v29, v30, v29, 1
    v_alignbit_b32 v30, v31, v30, 1
    v_alignbit_b32 v31, v32, v31, 1
    v_alignbit_b32 v32, v33, v32, 1
    v_alignbit_b32 v33, v34, v33, 1
    v_alignbit_b32 v34, v35, v34, 1
    v_alignbit_b32 v35, v36, v35, 1
    v_alignbit_b32 v36, v37, v36, 1
    v_alignbit_b32 v37, v38, v37, 1
    v_alignbit_b32 v38, v39, v38, 1
    v_alignbit_b32 v39, v40, v39, 1
    v_alignbit_b32 v40, v41, v40, 1
    v_alignbit_b32 v41, v42, v41, 1
    v_alignbit_b32 v42, v43, v42, 1
    v_alignbit_b32 v43, v44, v43, 1
    v_alignbit_b32 v44, v45, v44, 1
    v_alignbit_b32 v45, v46, v45, 1
    v_alignbit_b32 v46, v47, v46, 1
    v_alignbit_b32 v47, v48, v47, 1
    v_alignbit_b32 v48, v49, v48, 1
    v_alignbit_b32 v49, v50, v49, 1
    v_alignbit_b32 v50, v51, v50, 1
    v_alignbit_b32 v51, v52, v51, 1
    v_alignbit_b32 v52, v53, v52, 1
    v_alignbit_b32 v53, v54, v53, 1
    v_alignbit_b32 v54, v55, v54, 1
    v_alignbit_b32 v55, v56, v55, 1
    v_alignbit_b32 v56, v57, v56, 1
    v_alignbit_b32 v57, v58, v57, 1
    v_alignbit_b32 v58, v59, v58, 1
    v_alignbit_b32 v59, v60, v59, 1
    v_alignbit_b32 v60, v61, v60, 1
    v_alignbit_b32 v61, v62, v61, 1
    v_alignbit_b32 v62, v63, v62, 1
    v_alignbit_b32 v63, v64, v63, 1
    v_alignbit_b32 v64, v65, v64, 1
    v_alignbit_b32 v65, v66, v65, 1
    v_alignbit_b32 v66, v67, v66, 1
    v_alignbit_b32 v67, v68, v67, 1
    v_alignbit_b32 v68, v69, v68, 1
    v_alignbit_b32 v69, v70, v69, 1
    v_alignbit_b32 v70, v71, v70, 1
    v_alignbit_b32 v71, v72, v71, 1
    v_alignbit_b32 v72, v73, v72, 1
    v_alignbit_b32 v73, v74, v73, 1
    v_alignbit_b32 v74, v75, v74, 1
    v_alignbit_b32 v75, v76, v75, 1
    v_alignbit_b32 v76, v77, v76, 1
    v_alignbit_b32 v77, v78, v77, 1
    v_alignbit_b32 v78, v79, v78, 1
    v_alignbit_b32 v79, v80, v79, 1
    v_alignbit_b32 v80, v81, v80, 1
    v_alignbit_b32 v81, v82, v81, 1
    v_alignbit_b32 v82, v83, v82, 1
    v_alignbit_b32 v83, v84, v83, 1
    v_alignbit_b32 v84, v85, v84, 1
    v_alignbit_b32 v85, v86, v85, 1
    v_alignbit_b32 v86, v87, v86, 1
    v_alignbit_b32 v87, v88, v87, 1
    v_alignbit_b32 v88, v89, v88, 1
    v_alignbit_b32 v89, v90, v89, 1
    v_alignbit_b32 v90, v91, v90, 1
    v_alignbit_b32 v91, v92, v91, 1
    v_alignbit_b32 v92, v93, v92, 1
    v_alignbit_b32 v93, v94, v93, 1
    v_alignbit_b32 v94, v95, v94, 1
    v_alignbit_b32 v95, v96, v95, 1
    v_alignbit_b32 v96, v97, v96, 1
    v_alignbit_b32 v97, v98, v97, 1
    v_alignbit_b32 v98, v99, v98, 1
    v_alignbit_b32 v99, v100, v99, 1
    v_alignbit_b32 v100, v101, v100, 1
    v_alignbit_b32 v101, v102, v101, 1
    v_alignbit_b32 v102, v103, v102, 1
    v_alignbit_b32 v103, v104, v103, 1
    v_alignbit_b32 v104, v105, v104, 1
    v_alignbit_b32 v105, v106, v105, 1
    v_alignbit_b32 v106, v107, v106, 1
    v_alignbit_b32 v107, v108, v107, 1
    v_alignbit_b32 v108, v109, v108, 1
    v_alignbit_b32 v109, v110, v109, 1
    v_alignbit_b32 v110, v111, v110, 1
    v_alignbit_b32 v111, v112, v111, 1
    v_alignbit_b32 v112, v113, v112, 1
    v_alignbit_b32 v113, v114, v113, 1
    v_alignbit_b32 v114, v115, v114, 1
    v_alignbit_b32 v115, v116, v115, 1
    v_alignbit_b32 v116, v117, v116, 1
    v_alignbit_b32 v117, v118, v117, 1
    v_alignbit_b32 v118, v119, v118, 1
    v_alignbit_b32 v119, v120, v119, 1
    v_alignbit_b32 v120, v121, v120, 1
    v_alignbit_b32 v121, v122, v121, 1
    v_alignbit_b32 v122, v123, v122, 1
    v_alignbit_b32 v123, v124, v123, 1
    v_alignbit_b32 v124, v125, v124, 1
    v_alignbit_b32 v125, v126, v125, 1
    v_alignbit_b32 v126, v127, v126, 1
    v_alignbit_b32 v127, v128, v127, 1
    v_alignbit_b32 v128, v129, v128, 1
    v_alignbit_b32 v129, v130, v129, 1
    v_alignbit_b32 v130, v131, v130, 1
    v_alignbit_b32 v131, v132, v131, 1
    v_alignbit_b32 v132, v133, v132, 1
    v_alignbit_b32 v133, v134, v133, 1
    v_alignbit_b32 v134, v135, v134, 1
    v_alignbit_b32 v135, v136, v135, 1
    v_alignbit_b32 v136, v137, v136, 1
    v_alignbit_b32 v137, v138, v137, 1
    v_alignbit_b32 v138, v139, v138, 1
    v_alignbit_b32 v139, v140, v139, 1
    v_alignbit_b32 v140, v141, v140, 1
    v_alignbit_b32 v141, v142, v141, 1
    v_alignbit_b32 v142, v143, v142, 1
    v_alignbit_b32 v143, v144, v143, 1
    v_alignbit_b32 v144, v145, v144, 1
    v_alignbit_b32 v145, v146, v145, 1
    v_alignbit_b32 v146, v147, v146, 1
    v_alignbit_b32 v147, v148, v147, 1
    v_alignbit_b32 v148, v149, v148, 1
    v_alignbit_b32 v149, v150, v149, 1
    v_alignbit_b32 v150, v151, v150, 1
    v_alignbit_b32 v151, v152, v151, 1
    v_alignbit_b32 v152, v153, v152, 1
    v_alignbit_b32 v153, v154, v153, 1
    v_alignbit_b32 v154, v155, v154, 1
    v_alignbit_b32 v155, v156, v155, 1
    v_alignbit_b32 v156, v157, v156, 1
    v_alignbit_b32 v157, v158, v157, 1
    v_alignbit_b32 v158, v159, v158, 1
    v_alignbit_b32 v159, v160, v159, 1
    v_alignbit_b32 v160, v161, v160, 1
    v_alignbit_b32 v161, v162, v161, 1
    v_alignbit_b32 v162, v163, v162, 1
    v_alignbit_b32 v163, v164, v163, 1
    v_alignbit_b32 v164, v165, v164, 1
    v_alignbit_b32 v165, v166, v165, 1
    v_alignbit_b32 v166, v167, v166, 1
    v_alignbit_b32 v167, v168, v167, 1
    v_alignbit_b32 v168, v169, v168, 1
    v_alignbit_b32 v169, v170, v169, 1
    v_alignbit_b32 v170, v171, v170, 1
    v_alignbit_b32 v171, v172, v171, 1
    v_alignbit_b32 v172, v173, v172, 1
    v_alignbit_b32 v173, v174, v173, 1
    v_alignbit_b32 v174, v175, v174, 1
    v_alignbit_b32 v175, v176, v175, 1
    v_alignbit_b32 v176, v177, v176, 1
    v_alignbit_b32 v177, v178, v177, 1
    v_alignbit_b32 v178, v179, v178, 1
    v_alignbit_b32 v179, v180, v179, 1
    v_alignbit_b32 v180, v181, v180, 1
    v_alignbit_b32 v181, v182, v181, 1
    v_alignbit_b32 v182, v183, v182, 1
    v_alignbit_b32 v183, v184, v183, 1
    v_alignbit_b32 v184, v185, v184, 1
    v_alignbit_b32 v185, v186, v185, 1
    v_alignbit_b32 v186, v187, v186, 1
    v_alignbit_b32 v187, v188, v187, 1
    v_alignbit_b32 v188, v189, v188, 1
    v_alignbit_b32 v189, v190, v189, 1
    v_alignbit_b32 v190, v191, v190, 1
    v_alignbit_b32 v191, v192, v191, 1
    v_alignbit_b32 v192, v193, v192, 1
    v_alignbit_b32 v193, v194, v193, 1
    v_alignbit_b32 v194, v195, v194, 1
    v_alignbit_b32 v195, v196, v195, 1
    v_alignbit_b32 v196, v197, v196, 1
    v_alignbit_b32 v197, v198, v197, 1
    v_alignbit_b32 v198, v199, v198, 1
    v_alignbit_b32 v199, v200, v199, 1
    v_alignbit_b32 v200, v201, v200, 1
    v_alignbit_b32 v201, v202, v201, 1
    v_alignbit_b32 v202, v203, v202, 1
    v_alignbit_b32 v203, v204, v203, 1
    v_alignbit_b32 v204, v205, v204, 1
    v_lshrrev_b32_e32 v205, 1, v205

    ; 3) Shift Matrix AccVGPR chain a0..a205 right by 1 bit (v213 already holds a0!)
    ;    Ping-pong v213 <-> v214 with s_nop 1 wait states for 100% gfx90a hazard safety.
    v_accvgpr_read_b32 v214, a1
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a0, v213
    v_accvgpr_read_b32 v213, a2
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a1, v214
    v_accvgpr_read_b32 v214, a3
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a2, v213
    v_accvgpr_read_b32 v213, a4
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a3, v214
    v_accvgpr_read_b32 v214, a5
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a4, v213
    v_accvgpr_read_b32 v213, a6
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a5, v214
    v_accvgpr_read_b32 v214, a7
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a6, v213
    v_accvgpr_read_b32 v213, a8
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a7, v214
    v_accvgpr_read_b32 v214, a9
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a8, v213
    v_accvgpr_read_b32 v213, a10
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a9, v214
    v_accvgpr_read_b32 v214, a11
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a10, v213
    v_accvgpr_read_b32 v213, a12
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a11, v214
    v_accvgpr_read_b32 v214, a13
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a12, v213
    v_accvgpr_read_b32 v213, a14
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a13, v214
    v_accvgpr_read_b32 v214, a15
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a14, v213
    v_accvgpr_read_b32 v213, a16
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a15, v214
    v_accvgpr_read_b32 v214, a17
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a16, v213
    v_accvgpr_read_b32 v213, a18
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a17, v214
    v_accvgpr_read_b32 v214, a19
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a18, v213
    v_accvgpr_read_b32 v213, a20
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a19, v214
    v_accvgpr_read_b32 v214, a21
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a20, v213
    v_accvgpr_read_b32 v213, a22
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a21, v214
    v_accvgpr_read_b32 v214, a23
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a22, v213
    v_accvgpr_read_b32 v213, a24
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a23, v214
    v_accvgpr_read_b32 v214, a25
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a24, v213
    v_accvgpr_read_b32 v213, a26
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a25, v214
    v_accvgpr_read_b32 v214, a27
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a26, v213
    v_accvgpr_read_b32 v213, a28
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a27, v214
    v_accvgpr_read_b32 v214, a29
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a28, v213
    v_accvgpr_read_b32 v213, a30
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a29, v214
    v_accvgpr_read_b32 v214, a31
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a30, v213
    v_accvgpr_read_b32 v213, a32
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a31, v214
    v_accvgpr_read_b32 v214, a33
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a32, v213
    v_accvgpr_read_b32 v213, a34
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a33, v214
    v_accvgpr_read_b32 v214, a35
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a34, v213
    v_accvgpr_read_b32 v213, a36
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a35, v214
    v_accvgpr_read_b32 v214, a37
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a36, v213
    v_accvgpr_read_b32 v213, a38
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a37, v214
    v_accvgpr_read_b32 v214, a39
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a38, v213
    v_accvgpr_read_b32 v213, a40
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a39, v214
    v_accvgpr_read_b32 v214, a41
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a40, v213
    v_accvgpr_read_b32 v213, a42
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a41, v214
    v_accvgpr_read_b32 v214, a43
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a42, v213
    v_accvgpr_read_b32 v213, a44
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a43, v214
    v_accvgpr_read_b32 v214, a45
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a44, v213
    v_accvgpr_read_b32 v213, a46
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a45, v214
    v_accvgpr_read_b32 v214, a47
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a46, v213
    v_accvgpr_read_b32 v213, a48
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a47, v214
    v_accvgpr_read_b32 v214, a49
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a48, v213
    v_accvgpr_read_b32 v213, a50
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a49, v214
    v_accvgpr_read_b32 v214, a51
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a50, v213
    v_accvgpr_read_b32 v213, a52
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a51, v214
    v_accvgpr_read_b32 v214, a53
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a52, v213
    v_accvgpr_read_b32 v213, a54
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a53, v214
    v_accvgpr_read_b32 v214, a55
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a54, v213
    v_accvgpr_read_b32 v213, a56
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a55, v214
    v_accvgpr_read_b32 v214, a57
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a56, v213
    v_accvgpr_read_b32 v213, a58
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a57, v214
    v_accvgpr_read_b32 v214, a59
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a58, v213
    v_accvgpr_read_b32 v213, a60
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a59, v214
    v_accvgpr_read_b32 v214, a61
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a60, v213
    v_accvgpr_read_b32 v213, a62
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a61, v214
    v_accvgpr_read_b32 v214, a63
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a62, v213
    v_accvgpr_read_b32 v213, a64
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a63, v214
    v_accvgpr_read_b32 v214, a65
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a64, v213
    v_accvgpr_read_b32 v213, a66
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a65, v214
    v_accvgpr_read_b32 v214, a67
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a66, v213
    v_accvgpr_read_b32 v213, a68
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a67, v214
    v_accvgpr_read_b32 v214, a69
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a68, v213
    v_accvgpr_read_b32 v213, a70
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a69, v214
    v_accvgpr_read_b32 v214, a71
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a70, v213
    v_accvgpr_read_b32 v213, a72
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a71, v214
    v_accvgpr_read_b32 v214, a73
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a72, v213
    v_accvgpr_read_b32 v213, a74
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a73, v214
    v_accvgpr_read_b32 v214, a75
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a74, v213
    v_accvgpr_read_b32 v213, a76
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a75, v214
    v_accvgpr_read_b32 v214, a77
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a76, v213
    v_accvgpr_read_b32 v213, a78
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a77, v214
    v_accvgpr_read_b32 v214, a79
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a78, v213
    v_accvgpr_read_b32 v213, a80
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a79, v214
    v_accvgpr_read_b32 v214, a81
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a80, v213
    v_accvgpr_read_b32 v213, a82
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a81, v214
    v_accvgpr_read_b32 v214, a83
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a82, v213
    v_accvgpr_read_b32 v213, a84
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a83, v214
    v_accvgpr_read_b32 v214, a85
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a84, v213
    v_accvgpr_read_b32 v213, a86
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a85, v214
    v_accvgpr_read_b32 v214, a87
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a86, v213
    v_accvgpr_read_b32 v213, a88
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a87, v214
    v_accvgpr_read_b32 v214, a89
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a88, v213
    v_accvgpr_read_b32 v213, a90
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a89, v214
    v_accvgpr_read_b32 v214, a91
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a90, v213
    v_accvgpr_read_b32 v213, a92
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a91, v214
    v_accvgpr_read_b32 v214, a93
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a92, v213
    v_accvgpr_read_b32 v213, a94
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a93, v214
    v_accvgpr_read_b32 v214, a95
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a94, v213
    v_accvgpr_read_b32 v213, a96
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a95, v214
    v_accvgpr_read_b32 v214, a97
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a96, v213
    v_accvgpr_read_b32 v213, a98
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a97, v214
    v_accvgpr_read_b32 v214, a99
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a98, v213
    v_accvgpr_read_b32 v213, a100
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a99, v214
    v_accvgpr_read_b32 v214, a101
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a100, v213
    v_accvgpr_read_b32 v213, a102
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a101, v214
    v_accvgpr_read_b32 v214, a103
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a102, v213
    v_accvgpr_read_b32 v213, a104
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a103, v214
    v_accvgpr_read_b32 v214, a105
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a104, v213
    v_accvgpr_read_b32 v213, a106
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a105, v214
    v_accvgpr_read_b32 v214, a107
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a106, v213
    v_accvgpr_read_b32 v213, a108
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a107, v214
    v_accvgpr_read_b32 v214, a109
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a108, v213
    v_accvgpr_read_b32 v213, a110
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a109, v214
    v_accvgpr_read_b32 v214, a111
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a110, v213
    v_accvgpr_read_b32 v213, a112
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a111, v214
    v_accvgpr_read_b32 v214, a113
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a112, v213
    v_accvgpr_read_b32 v213, a114
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a113, v214
    v_accvgpr_read_b32 v214, a115
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a114, v213
    v_accvgpr_read_b32 v213, a116
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a115, v214
    v_accvgpr_read_b32 v214, a117
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a116, v213
    v_accvgpr_read_b32 v213, a118
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a117, v214
    v_accvgpr_read_b32 v214, a119
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a118, v213
    v_accvgpr_read_b32 v213, a120
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a119, v214
    v_accvgpr_read_b32 v214, a121
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a120, v213
    v_accvgpr_read_b32 v213, a122
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a121, v214
    v_accvgpr_read_b32 v214, a123
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a122, v213
    v_accvgpr_read_b32 v213, a124
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a123, v214
    v_accvgpr_read_b32 v214, a125
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a124, v213
    v_accvgpr_read_b32 v213, a126
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a125, v214
    v_accvgpr_read_b32 v214, a127
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a126, v213
    v_accvgpr_read_b32 v213, a128
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a127, v214
    v_accvgpr_read_b32 v214, a129
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a128, v213
    v_accvgpr_read_b32 v213, a130
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a129, v214
    v_accvgpr_read_b32 v214, a131
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a130, v213
    v_accvgpr_read_b32 v213, a132
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a131, v214
    v_accvgpr_read_b32 v214, a133
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a132, v213
    v_accvgpr_read_b32 v213, a134
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a133, v214
    v_accvgpr_read_b32 v214, a135
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a134, v213
    v_accvgpr_read_b32 v213, a136
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a135, v214
    v_accvgpr_read_b32 v214, a137
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a136, v213
    v_accvgpr_read_b32 v213, a138
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a137, v214
    v_accvgpr_read_b32 v214, a139
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a138, v213
    v_accvgpr_read_b32 v213, a140
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a139, v214
    v_accvgpr_read_b32 v214, a141
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a140, v213
    v_accvgpr_read_b32 v213, a142
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a141, v214
    v_accvgpr_read_b32 v214, a143
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a142, v213
    v_accvgpr_read_b32 v213, a144
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a143, v214
    v_accvgpr_read_b32 v214, a145
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a144, v213
    v_accvgpr_read_b32 v213, a146
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a145, v214
    v_accvgpr_read_b32 v214, a147
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a146, v213
    v_accvgpr_read_b32 v213, a148
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a147, v214
    v_accvgpr_read_b32 v214, a149
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a148, v213
    v_accvgpr_read_b32 v213, a150
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a149, v214
    v_accvgpr_read_b32 v214, a151
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a150, v213
    v_accvgpr_read_b32 v213, a152
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a151, v214
    v_accvgpr_read_b32 v214, a153
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a152, v213
    v_accvgpr_read_b32 v213, a154
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a153, v214
    v_accvgpr_read_b32 v214, a155
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a154, v213
    v_accvgpr_read_b32 v213, a156
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a155, v214
    v_accvgpr_read_b32 v214, a157
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a156, v213
    v_accvgpr_read_b32 v213, a158
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a157, v214
    v_accvgpr_read_b32 v214, a159
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a158, v213
    v_accvgpr_read_b32 v213, a160
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a159, v214
    v_accvgpr_read_b32 v214, a161
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a160, v213
    v_accvgpr_read_b32 v213, a162
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a161, v214
    v_accvgpr_read_b32 v214, a163
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a162, v213
    v_accvgpr_read_b32 v213, a164
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a163, v214
    v_accvgpr_read_b32 v214, a165
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a164, v213
    v_accvgpr_read_b32 v213, a166
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a165, v214
    v_accvgpr_read_b32 v214, a167
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a166, v213
    v_accvgpr_read_b32 v213, a168
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a167, v214
    v_accvgpr_read_b32 v214, a169
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a168, v213
    v_accvgpr_read_b32 v213, a170
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a169, v214
    v_accvgpr_read_b32 v214, a171
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a170, v213
    v_accvgpr_read_b32 v213, a172
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a171, v214
    v_accvgpr_read_b32 v214, a173
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a172, v213
    v_accvgpr_read_b32 v213, a174
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a173, v214
    v_accvgpr_read_b32 v214, a175
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a174, v213
    v_accvgpr_read_b32 v213, a176
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a175, v214
    v_accvgpr_read_b32 v214, a177
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a176, v213
    v_accvgpr_read_b32 v213, a178
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a177, v214
    v_accvgpr_read_b32 v214, a179
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a178, v213
    v_accvgpr_read_b32 v213, a180
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a179, v214
    v_accvgpr_read_b32 v214, a181
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a180, v213
    v_accvgpr_read_b32 v213, a182
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a181, v214
    v_accvgpr_read_b32 v214, a183
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a182, v213
    v_accvgpr_read_b32 v213, a184
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a183, v214
    v_accvgpr_read_b32 v214, a185
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a184, v213
    v_accvgpr_read_b32 v213, a186
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a185, v214
    v_accvgpr_read_b32 v214, a187
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a186, v213
    v_accvgpr_read_b32 v213, a188
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a187, v214
    v_accvgpr_read_b32 v214, a189
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a188, v213
    v_accvgpr_read_b32 v213, a190
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a189, v214
    v_accvgpr_read_b32 v214, a191
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a190, v213
    v_accvgpr_read_b32 v213, a192
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a191, v214
    v_accvgpr_read_b32 v214, a193
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a192, v213
    v_accvgpr_read_b32 v213, a194
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a193, v214
    v_accvgpr_read_b32 v214, a195
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a194, v213
    v_accvgpr_read_b32 v213, a196
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a195, v214
    v_accvgpr_read_b32 v214, a197
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a196, v213
    v_accvgpr_read_b32 v213, a198
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a197, v214
    v_accvgpr_read_b32 v214, a199
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a198, v213
    v_accvgpr_read_b32 v213, a200
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a199, v214
    v_accvgpr_read_b32 v214, a201
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a200, v213
    v_accvgpr_read_b32 v213, a202
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a201, v214
    v_accvgpr_read_b32 v214, a203
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a202, v213
    v_accvgpr_read_b32 v213, a204
    s_nop 1
    v_alignbit_b32 v214, v213, v214, 1
    s_nop 1
    v_accvgpr_write_b32 a203, v214
    v_accvgpr_read_b32 v214, a205
    s_nop 1
    v_alignbit_b32 v213, v214, v213, 1
    s_nop 1
    v_accvgpr_write_b32 a204, v213
    v_lshrrev_b32_e32 v214, 1, v214
    s_nop 1
    v_accvgpr_write_b32 a205, v214
    s_nop 1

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

