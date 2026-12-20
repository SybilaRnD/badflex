/*
 * BADFLEX DEMO 3 — Pure HSA Runtime Evaluator for Continuous Formula f(x, y, t)
 *
 * Drives siren_mfma_gfx90a.hsaco (pure gfx90a v_mfma_f32_16x16x16f16 + v_sin_f32
 * assembly, ZERO LDS, ZERO Scratch, ZERO video file!) across ALL 8 MI250 GCDs.
 *
 * Supports:
 *   --w W --h H            Arbitrary resolution (512x384, 1024x768, 1920x1080, 3840x2160!)
 *   --fps 30|60|120        Continuous time t in [-1, 1] -> smooth 60/120fps interpolation!
 *   --tui                  Live ANSI half-block terminal player + live FPS/TFLOPS HUD
 *   --bench N              Benchmark N frames at WxH across all 8 MI250 GCDs
 *   --verify-ref FILE      Verify frame 2400 f32 output against PyTorch FP16-sim golden ref!
 *   --dump-gray FILE       Dump rendered WxH grayscale frames (e.g. for MP4 showcase!)
 */

#define _GNU_SOURCE
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#define NUM_GCDS       8
#define IN_DIM         64
#define HIDDEN         512
#define NUM_HIDDEN_512 5
#define TILE_BYTES     512  /* 64 lanes * 4 fp16 * 2 bytes */

#define HSA_CHECK(call) do { \
    hsa_status_t _st = (call); \
    if (_st != HSA_STATUS_SUCCESS) { \
        const char *_msg = "unknown"; \
        hsa_status_string(_st, &_msg); \
        fprintf(stderr, "[HSA FATAL] %s:%d %s -> %s (%d)\n", __FILE__, __LINE__, #call, _msg, (int)_st); \
        exit(1); \
    } \
} while (0)

typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t in_dim, hidden, num_hidden_512, n_frames, w_vid, h_vid;
    uint8_t  pad[32];
} SirenHdr;

typedef struct __attribute__((aligned(16))) {
    uint64_t enc_ptr;
    uint64_t weights_ptr;
    uint64_t out_ptr;
    uint32_t width;
    uint32_t row_start;
    float    x_base;
    float    x_step;
    float    y_base;
    float    y_step;
    float    t_val;
    uint32_t f32_flag;
    uint64_t reserved;
} SirenArgs;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    hsa_agent_t gpus[16];
    int num_gpus;
    hsa_agent_t cpu;
    bool has_cpu;
} Agents;

static hsa_status_t agents_cb(hsa_agent_t a, void *d) {
    Agents *al = (Agents *)d;
    hsa_device_type_t dt;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &dt) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (dt == HSA_DEVICE_TYPE_GPU && al->num_gpus < 16) {
        char nm[64] = {0};
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, nm);
        if (strncmp(nm, "gfx90a", 6) == 0) al->gpus[al->num_gpus++] = a;
    } else if (dt == HSA_DEVICE_TYPE_CPU && !al->has_cpu) {
        al->cpu = a; al->has_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}

typedef struct {
    hsa_amd_memory_pool_t fine, kernarg;
    bool has_fine, has_kernarg;
} CpuPools;

static hsa_status_t cpu_pools_cb(hsa_amd_memory_pool_t pool, void *d) {
    CpuPools *p = (CpuPools *)d;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool ok = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &ok);
    if (!ok) return HSA_STATUS_SUCCESS;
    uint32_t fl = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !p->has_fine) { p->fine = pool; p->has_fine = true; }
    if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !p->has_kernarg) { p->kernarg = pool; p->has_kernarg = true; }
    return HSA_STATUS_SUCCESS;
}

typedef struct {
    hsa_amd_memory_pool_t pool;
    bool found;
} GpuPool;

static hsa_status_t gpu_pool_cb(hsa_amd_memory_pool_t pool, void *d) {
    GpuPool *p = (GpuPool *)d;
    if (p->found) return HSA_STATUS_SUCCESS;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool ok = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &ok);
    if (!ok) return HSA_STATUS_SUCCESS;
    p->pool = pool; p->found = true;
    return HSA_STATUS_SUCCESS;
}

/* Transpose tile order [ob][ib][512B] -> [ib][ob][512B] for 32-way MFMA hazard-free inner loop! */
static void transpose_tiles_ob_to_ib(uint8_t *dst, const uint8_t *src, int num_ob, int num_ib) {
    for (int ib = 0; ib < num_ib; ib++) {
        for (int ob = 0; ob < num_ob; ob++) {
            memcpy(dst + (size_t)(ib * num_ob + ob) * TILE_BYTES,
                   src + (size_t)(ob * num_ib + ib) * TILE_BYTES,
                   TILE_BYTES);
        }
    }
}

static uint8_t *load_file_bytes(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { perror(path); exit(1); }
    fclose(f);
    *out_sz = (size_t)sz;
    return b;
}

static void dispatch_2d(hsa_queue_t *q, uint64_t kern_obj, void *karg,
                        uint32_t wg_x, uint32_t wg_y, hsa_signal_t sig) {
    uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
    uint32_t mask = q->size - 1;
    hsa_kernel_dispatch_packet_t *pkt = ((hsa_kernel_dispatch_packet_t *)q->base_address) + (idx & mask);
    memset((uint8_t *)pkt + 2, 0, sizeof(*pkt) - 2);
    pkt->setup                = (uint16_t)(2u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    pkt->workgroup_size_x     = 64;
    pkt->workgroup_size_y     = 1;
    pkt->workgroup_size_z     = 1;
    pkt->grid_size_x          = wg_x * 64;
    pkt->grid_size_y          = wg_y;
    pkt->grid_size_z          = 1;
    pkt->private_segment_size = 0;
    pkt->group_segment_size   = 0;
    pkt->kernel_object        = kern_obj;
    pkt->kernarg_address      = karg;
    pkt->completion_signal    = sig;
    uint16_t hdr = (uint16_t)(
        (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
        (1u << HSA_PACKET_HEADER_BARRIER) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE)
    );
    __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(q->doorbell_signal, (hsa_signal_value_t)idx);
}

static void render_tui(const uint8_t *img, int W, int H, int frame, int total,
                       float t_val, double fps, double frame_ms, double tflops) {
    static char buf[256 * 1024];
    char *p = buf;
    const int tw = 112, th = 42;
    p += sprintf(p, "\033[H\033[1;35m╔════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗\033[0m\n");
    p += sprintf(p, "\033[1;35m║\033[0m \033[1;97mBADFLEX DEMO 3\033[0m :: \033[1;36mONE FORMULA f(x,y,t)\033[0m :: \033[1;33mPURE gfx90a v_mfma + v_sin_f32 ASM\033[0m :: \033[1;32mZERO VIDEO DATA / 2.57 MiB\033[0m  \033[1;35m║\033[0m\n");
    p += sprintf(p, "\033[1;35m╠════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\033[0m\n");
    for (int row = 0; row < th; row++) {
        int y0 = (row * 2) * H / (th * 2);
        int y1 = (row * 2 + 1) * H / (th * 2);
        const uint8_t *r0 = img + (size_t)y0 * W;
        const uint8_t *r1 = img + (size_t)y1 * W;
        p += sprintf(p, "\033[1;35m║\033[0m");
        int pfg = -1, pbg = -1;
        for (int col = 0; col < tw; col++) {
            int x = col * W / tw;
            int fg = r0[x], bg = r1[x];
            if (fg != pfg || bg != pbg) {
                p += sprintf(p, "\033[38;2;%d;%d;%d;48;2;%d;%d;%dm", fg, fg, fg, bg, bg, bg);
                pfg = fg; pbg = bg;
            }
            *p++ = (char)0xE2; *p++ = (char)0x96; *p++ = (char)0x80;
        }
        p += sprintf(p, "\033[0m\033[1;35m║\033[0m\n");
    }
    p += sprintf(p, "\033[1;35m╠════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\033[0m\n");
    p += sprintf(p, "\033[1;35m║\033[0m Res: \033[1;97m%4dx%-4d\033[0m | Frame: \033[1;97m%5d/%-5d\033[0m | t=\033[1;36m%+.5f\033[0m | \033[1;32m%6.1f FPS\033[0m | GPU: \033[1;33m%5.2fms\033[0m | \033[1;35m%6.1f TFLOP/s\033[0m (8x MI250 MFMA) \033[1;35m║\033[0m\n",
                 W, H, frame + 1, total, t_val, fps, frame_ms, tflops);
    p += sprintf(p, "\033[1;35m╚════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝\033[0m\n");
    ssize_t r = write(STDOUT_FILENO, buf, (size_t)(p - buf));
    (void)r;
}

int main(int argc, char **argv) {
    const char *w_path     = "build/siren_weights.bin";
    const char *hsaco_path = "build/siren_mfma_gfx90a.hsaco";
    const char *verify_ref = NULL;
    const char *dump_gray  = NULL;
    int W = 512, H = 384;
    double render_fps = 30.0;
    double pace_fps   = 30.0;
    int bench_frames  = 0;
    bool use_tui      = true;
    int start_frame   = 0;
    int max_frames    = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) w_path = argv[++i];
        else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco_path = argv[++i];
        else if (strcmp(argv[i], "--w") == 0 && i + 1 < argc) W = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h") == 0 && i + 1 < argc) H = atoi(argv[++i]);
        else if (strcmp(argv[i], "--render-fps") == 0 && i + 1 < argc) render_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) pace_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) { bench_frames = atoi(argv[++i]); use_tui = false; pace_fps = 0; }
        else if (strcmp(argv[i], "--verify-ref") == 0 && i + 1 < argc) { verify_ref = argv[++i]; use_tui = false; }
        else if (strcmp(argv[i], "--dump-gray") == 0 && i + 1 < argc) { dump_gray = argv[++i]; use_tui = false; pace_fps = 0; }
        else if (strcmp(argv[i], "--start") == 0 && i + 1 < argc) start_frame = atoi(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tui") == 0) use_tui = true;
        else if (strcmp(argv[i], "--no-tui") == 0) use_tui = false;
    }
    if (W % 16 != 0 || H % NUM_GCDS != 0) {
        fprintf(stderr, "Width (%d) must be multiple of 16 and Height (%d) multiple of 8!\n", W, H);
        return 1;
    }

    signal(SIGINT, on_sig);
    setenv("HSA_SCRATCH_SINGLE_LIMIT", "0", 0);
    setenv("HSA_SCRATCH_SINGLE_LIMIT_ASYNC", "0", 0);
    HSA_CHECK(hsa_init());

    Agents al = {0};
    HSA_CHECK(hsa_iterate_agents(agents_cb, &al));
    if (al.num_gpus < NUM_GCDS || !al.has_cpu) { fprintf(stderr, "Need 8 gfx90a GCDs!\n"); return 1; }
    CpuPools cp = {0};
    HSA_CHECK(hsa_amd_agent_iterate_memory_pools(al.cpu, cpu_pools_cb, &cp));
    if (!cp.has_kernarg) cp.kernarg = cp.fine;

    /* Read siren_weights.bin */
    size_t wf_sz = 0;
    uint8_t *wf = load_file_bytes(w_path, &wf_sz);
    SirenHdr hdr;
    memcpy(&hdr, wf, sizeof(hdr));
    if (memcmp(hdr.magic, "SIRENM1", 7) != 0) { fprintf(stderr, "Bad SIRENM1 header!\n"); return 1; }
    const float *freqs = (const float *)(wf + 64);
    const float *fx = freqs + 0;   /* 6 */
    const float *fy = freqs + 6;   /* 6 */
    const float *ft = freqs + 12;  /* 20 */

    /* Build 64-dim Fourier encoding table: wx[64], wy[64], wt[64], ph[64] (1024 bytes) */
    float enc_tbl[256];
    memset(enc_tbl, 0, sizeof(enc_tbl));
    float *wx = enc_tbl + 0, *wy = enc_tbl + 64, *wt = enc_tbl + 128, *ph = enc_tbl + 192;
    for (int k = 0; k < 6;  k++) { wx[k]      = fx[k]; ph[k]      = 0.0f;  } /* 0..5:   sin(x) */
    for (int k = 0; k < 6;  k++) { wx[6 + k]  = fx[k]; ph[6 + k]  = 0.25f; } /* 6..11:  cos(x) */
    for (int k = 0; k < 6;  k++) { wy[12 + k] = fy[k]; ph[12 + k] = 0.0f;  } /* 12..17: sin(y) */
    for (int k = 0; k < 6;  k++) { wy[18 + k] = fy[k]; ph[18 + k] = 0.25f; } /* 18..23: cos(y) */
    for (int k = 0; k < 20; k++) { wt[24 + k] = ft[k]; ph[24 + k] = 0.0f;  } /* 24..43: sin(t) */
    for (int k = 0; k < 20; k++) { wt[44 + k] = ft[k]; ph[44 + k] = 0.25f; } /* 44..63: cos(t) */

    /* Repack [ob][ib] -> [ib][ob] weight tiles in host RAM (0.5 ms!) */
    size_t body_sz = wf_sz - 192;
    uint8_t *repacked = (uint8_t *)malloc(body_sz);
    const uint8_t *sp = wf + 192;
    uint8_t *dp = repacked;

    /* L0: 512x64 (32 ob x 4 ib) + b0 (2048 B) */
    transpose_tiles_ob_to_ib(dp, sp, 32, 4);
    sp += 32 * 4 * TILE_BYTES; dp += 32 * 4 * TILE_BYTES;
    memcpy(dp, sp, 2048); sp += 2048; dp += 2048;

    /* L1..L5: 5 x (512x512 [32 ob x 32 ib] + b [2048 B]) */
    for (int l = 0; l < NUM_HIDDEN_512; l++) {
        transpose_tiles_ob_to_ib(dp, sp, 32, 32);
        sp += 32 * 32 * TILE_BYTES; dp += 32 * 32 * TILE_BYTES;
        memcpy(dp, sp, 2048); sp += 2048; dp += 2048;
    }
    /* W_out (2048 B) + b_out (16 B) */
    memcpy(dp, sp, 2048 + 16);
    free(wf);

    /* Load HSACO & replicate the tiny 2.57 MiB formula weights into each GCD's local HBM (cached 100% in L2!) */
    size_t co_sz = 0;
    uint8_t *co = load_file_bytes(hsaco_path, &co_sz);
    hsa_executable_t execs[NUM_GCDS];
    uint64_t kobjs[NUM_GCDS];
    hsa_queue_t *qs[NUM_GCDS];
    hsa_signal_t sigs[NUM_GCDS];
    void *d_enc[NUM_GCDS], *d_weights[NUM_GCDS];
    uint32_t v_priv = 999, v_grp = 999;

    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_code_object_reader_t rdr;
        HSA_CHECK(hsa_code_object_reader_create_from_memory(co, co_sz, &rdr));
        HSA_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &execs[g]));
        HSA_CHECK(hsa_executable_load_agent_code_object(execs[g], al.gpus[g], rdr, NULL, NULL));
        HSA_CHECK(hsa_executable_freeze(execs[g], NULL));
        HSA_CHECK(hsa_code_object_reader_destroy(rdr));
        hsa_executable_symbol_t sym;
        HSA_CHECK(hsa_executable_get_symbol_by_name(execs[g], "siren_eval_mfma.kd", &al.gpus[g], &sym));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobjs[g]));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &v_priv));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &v_grp));

        HSA_CHECK(hsa_queue_create(al.gpus[g], 128, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, 0, &qs[g]));
        HSA_CHECK(hsa_signal_create(1, 0, NULL, &sigs[g]));

        /* Place the tiny 2.57 MiB weights in GPU local pool so L2 cache runs at full 1.5 PFLOPS! */
        GpuPool gp = {0};
        HSA_CHECK(hsa_amd_agent_iterate_memory_pools(al.gpus[g], gpu_pool_cb, &gp));
        if (gp.found) {
            HSA_CHECK(hsa_amd_memory_pool_allocate(gp.pool, sizeof(enc_tbl), 0, &d_enc[g]));
            HSA_CHECK(hsa_amd_memory_pool_allocate(gp.pool, body_sz, 0, &d_weights[g]));
            HSA_CHECK(hsa_memory_copy(d_enc[g], enc_tbl, sizeof(enc_tbl)));
            HSA_CHECK(hsa_memory_copy(d_weights[g], repacked, body_sz));
        } else {
            HSA_CHECK(hsa_amd_memory_pool_allocate(cp.fine, sizeof(enc_tbl), 0, &d_enc[g]));
            HSA_CHECK(hsa_amd_memory_pool_allocate(cp.fine, body_sz, 0, &d_weights[g]));
            memcpy(d_enc[g], enc_tbl, sizeof(enc_tbl));
            memcpy(d_weights[g], repacked, body_sz);
            HSA_CHECK(hsa_amd_agents_allow_access(1, &al.gpus[g], NULL, d_enc[g]));
            HSA_CHECK(hsa_amd_agents_allow_access(1, &al.gpus[g], NULL, d_weights[g]));
        }
    }
    free(co); free(repacked);
    fprintf(stderr, "[SIREN-ASM] Loaded pure gfx90a v_mfma+v_sin_f32 formula (%.2f MiB, Scratch=%u B, LDS=%u B) on 8 GCDs!\n",
            body_sz / 1048576.0, v_priv, v_grp);

    /* Allocate zero-copy host framebuffer (W*H*4 if verify_ref else W*H) + kernargs */
    size_t elem_sz = verify_ref ? sizeof(float) : sizeof(uint8_t);
    uint8_t *fb = NULL;
    SirenArgs *kargs = NULL;
    HSA_CHECK(hsa_amd_memory_pool_allocate(cp.fine, (size_t)W * H * elem_sz, 0, (void **)&fb));
    HSA_CHECK(hsa_amd_memory_pool_allocate(cp.kernarg, NUM_GCDS * sizeof(SirenArgs), 0, (void **)&kargs));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, fb));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, kargs));

    int rows_g = H / NUM_GCDS;
    int wg_x   = W / 16;

    /* Helper: evaluate formula f(x, y, t) across all 8 MI250 GCDs! */
    #define EVAL_FRAME(t_scalar, is_f32) do { \
        for (int _g = 0; _g < NUM_GCDS; _g++) { \
            kargs[_g].enc_ptr     = (uint64_t)d_enc[_g]; \
            kargs[_g].weights_ptr = (uint64_t)d_weights[_g]; \
            kargs[_g].out_ptr     = (uint64_t)(fb + (size_t)_g * rows_g * W * ((is_f32) ? 4 : 1)); \
            kargs[_g].width       = (uint32_t)W; \
            kargs[_g].row_start   = (uint32_t)(_g * rows_g); \
            kargs[_g].x_base      = -1.0f; \
            kargs[_g].x_step      = 2.0f / (float)(W - 1); \
            kargs[_g].y_base      = -1.0f; \
            kargs[_g].y_step      = 2.0f / (float)(H - 1); \
            kargs[_g].t_val       = (float)(t_scalar); \
            kargs[_g].f32_flag    = (uint32_t)(is_f32); \
            kargs[_g].reserved    = 0; \
            hsa_signal_store_relaxed(sigs[_g], 1); \
            dispatch_2d(qs[_g], kobjs[_g], &kargs[_g], (uint32_t)wg_x, (uint32_t)rows_g, sigs[_g]); \
        } \
        for (int _g = 0; _g < NUM_GCDS; _g++) { \
            hsa_signal_wait_scacquire(sigs[_g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE); \
        } \
    } while (0)

    /* Exact FLOPs per frame: 2 * (64*512 + 5*512*512 + 512) * W * H */
    double flops_per_frame = 2.0 * (64.0 * 512.0 + 5.0 * 512.0 * 512.0 + 512.0) * (double)W * (double)H;

    /* Mode 1: Exact numerical verification against PyTorch FP16-sim golden frame 2400! */
    if (verify_ref) {
        size_t rsz = 0;
        float *ref = (float *)load_file_bytes(verify_ref, &rsz);
        float t2400 = -1.0f + 2.0f * 2400.0f / (float)(hdr.n_frames - 1);
        EVAL_FRAME(t2400, 1);
        const float *got = (const float *)fb;
        double max_err = 0.0, sum_err = 0.0, mse = 0.0;
        int agree = 0, n = W * H;
        for (int i = 0; i < n; i++) {
            double d = fabs((double)got[i] - (double)ref[i]);
            if (d > max_err) max_err = d;
            sum_err += d;
            mse += d * d;
            if ((got[i] >= 0.5f) == (ref[i] >= 0.5f)) agree++;
        }
        printf("[VERIFY ASM vs PYTORCH] Frame 2400 (%dx%d): mean_abs_err=%.6f | max_abs_err=%.6f | RMSE=%.6f | binary_agree=%.3f%%\n",
               W, H, sum_err / n, max_err, sqrt(mse / n), 100.0 * agree / n);
        free(ref);
    } else if (bench_frames > 0) {
        /* Mode 2: Multi-resolution pure-ASM MFMA benchmark (e.g. 1080p / 4K!) */
        EVAL_FRAME(0.0f, 0); /* warmup */
        double t0 = now_sec();
        for (int f = 0; f < bench_frames; f++) {
            float tv = -1.0f + 2.0f * (float)f / (float)(bench_frames > 1 ? bench_frames - 1 : 1);
            EVAL_FRAME(tv, 0);
        }
        double dt = now_sec() - t0;
        double fps = bench_frames / dt;
        double tflops = (flops_per_frame * fps) * 1e-12;
        printf("[BENCH %dx%d] %d frames in %.3fs => %.1f FPS | %.2f ms/frame | %.1f TFLOP/s effective across 8x MI250!\n",
               W, H, bench_frames, dt, fps, 1000.0 / fps, tflops);
    } else {
        /* Mode 3: Full continuous playback (live TUI or raw gray dump at any resolution & FPS!) */
        int total_out_frames = (int)llround((double)(hdr.n_frames - 1) * (render_fps / 30.0)) + 1;
        int end_frame = total_out_frames;
        if (max_frames > 0 && start_frame + max_frames < end_frame) end_frame = start_frame + max_frames;

        FILE *fdump = dump_gray ? fopen(dump_gray, "wb") : NULL;
        if (dump_gray && !fdump) { perror(dump_gray); return 1; }
        if (use_tui) { ssize_t r = write(STDOUT_FILENO, "\033[2J\033[?25l", 10); (void)r; }

        double t_start = now_sec();
        int done_n = 0;
        for (int f = start_frame; f < end_frame && !g_stop; f++) {
            float t_val = -1.0f + 2.0f * (float)f / (float)(total_out_frames - 1);
            double tf0 = now_sec();
            EVAL_FRAME(t_val, 0);
            double gpu_ms = (now_sec() - tf0) * 1000.0;

            if (fdump) fwrite(fb, 1, (size_t)W * H, fdump);
            done_n++;
            double el = now_sec() - t_start;
            double inst_fps = done_n / (el > 1e-4 ? el : 1e-4);
            double tflops = (flops_per_frame / (gpu_ms * 1e-3)) * 1e-12;

            if (use_tui) {
                render_tui(fb, W, H, f, total_out_frames, t_val, inst_fps, gpu_ms, tflops);
            } else if (done_n % 500 == 1 || f == end_frame - 1) {
                fprintf(stderr, "[SIREN %dx%d @ %.0ffps] frame %5d/%d (t=%+.4f) | GPU %.2fms | %.1f TFLOP/s | %.1f FPS\n",
                        W, H, render_fps, f + 1, end_frame, t_val, gpu_ms, tflops, inst_fps);
            }
            if (pace_fps > 0.0) {
                double rem = (t_start + (double)done_n / pace_fps) - now_sec();
                if (rem > 0.0005) usleep((useconds_t)(rem * 1e6));
            }
        }
        if (use_tui) { ssize_t r = write(STDOUT_FILENO, "\033[?25h", 6); (void)r; }
        if (fdump) fclose(fdump);
        double tot_s = now_sec() - t_start;
        fprintf(stderr, "[SIREN DONE] Rendered %d frames (%dx%d) from 1 formula in %.2fs (%.1f FPS)\n",
                done_n, W, H, tot_s, done_n / (tot_s > 1e-4 ? tot_s : 1.0));
    }

    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_amd_memory_pool_free(d_enc[g]);
        hsa_amd_memory_pool_free(d_weights[g]);
        hsa_signal_destroy(sigs[g]);
        hsa_queue_destroy(qs[g]);
        hsa_executable_destroy(execs[g]);
    }
    hsa_amd_memory_pool_free(fb);
    hsa_amd_memory_pool_free(kargs);
    hsa_shut_down();
    return 0;
}
