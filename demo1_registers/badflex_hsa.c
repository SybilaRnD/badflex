/*
 * BADFLEX — Pure HSA Runtime Loader & Player for gfx90a ASM Bad Apple!!
 *
 * ZERO HIP. ZERO C++ GPU COMPILER. ZERO GPU HBM (VRAM). ZERO SCRATCH. ZERO LDS.
 *
 * Drives 4 x AMD Instinct MI250 (8 GCDs, 832 CUs, 212,992 lanes) directly via
 * libhsa-runtime64.so user-mode AQL queues.
 *
 * Lifecycle:
 *   1. Allocates init buffer ONLY in CPU fine-grained system memory (0 B GPU HBM).
 *   2. Launches pure gfx90a ASM kernel bad_apple_vgpr across all 8 GCDs (104 CUs each).
 *   3. Waits for all 832 CUs to confirm all 412 registers/lane (v0..v205 + a0..a205) loaded.
 *   4. ZEROES (memset 0) & FREES the entire 334.75 MiB init buffer (+ optionally unlinks file).
 *   5. Streams 512x384 4-shade video + 48kHz 16-bit PCM audio straight out of GPU registers!
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#define NUM_GCDS         8
#define CUS_PER_GCD      104
#define THREADS_PER_CU   256
#define LANES_PER_GCD    (CUS_PER_GCD * THREADS_PER_CU)   /* 26,624 */
#define W                512
#define H                384
#define ROWS_PER_GCD     (H / NUM_GCDS)                   /* 48 */
#define PIXELS_PER_GCD   (W * ROWS_PER_GCD)               /* 24,576 */
#define AUDIO_SR         48000
#define SAMPLES_PER_FRAME 1600
#define SAMPLES_PER_GCD  (SAMPLES_PER_FRAME / NUM_GCDS)   /* 200 */
#define AUDIO_LANES_GCD  (SAMPLES_PER_GCD * 8)            /* 1,600 */
#define ACTIVE_SLOTS     (PIXELS_PER_GCD + AUDIO_LANES_GCD) /* 26,176 */
#define WORDS_PER_PLANE  206
#define INIT_BYTES_GCD   ((size_t)2 * WORDS_PER_PLANE * LANES_PER_GCD * 4) /* 43,876,352 */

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
    uint32_t w, h, fps, num_frames;
    uint32_t audio_sr, samples_per_frame;
    uint32_t num_gcds, cus_per_gcd, threads_per_cu;
    uint32_t words_per_plane, pixels_per_gcd, audio_lanes_per_gcd;
    uint8_t  pad[8];
} PackHeader;

typedef struct __attribute__((aligned(16))) {
    uint64_t init_ptr;
    uint64_t out_ptr;
    uint64_t ctrl_ptr;
    uint64_t hwid_ptr;
    uint32_t num_frames;
    uint32_t burn_iters;
    uint64_t reserved;
} BadFlexArgs;

typedef struct {
    volatile uint32_t target_frame;   /* offset 0 */
    volatile uint32_t pad[15];        /* offset 4..63 */
    volatile uint32_t wg_status[CUS_PER_GCD]; /* offset 64..479 */
} CtrlBlock;

static volatile sig_atomic_t g_sigint = 0;
static void on_sigint(int sig) { (void)sig; g_sigint = 1; }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---- HSA Agent & Pool Discovery ---- */
typedef struct {
    hsa_agent_t gpus[16];
    int         num_gpus;
    hsa_agent_t cpu;
    bool        has_cpu;
} AgentList;

static hsa_status_t find_agents_cb(hsa_agent_t agent, void *data) {
    AgentList *al = (AgentList *)data;
    hsa_device_type_t dev_type;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (dev_type == HSA_DEVICE_TYPE_GPU && al->num_gpus < 16) {
        char name[64] = {0};
        hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
        if (strncmp(name, "gfx90a", 6) == 0) {
            al->gpus[al->num_gpus++] = agent;
        }
    } else if (dev_type == HSA_DEVICE_TYPE_CPU && !al->has_cpu) {
        al->cpu = agent;
        al->has_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}

typedef struct {
    hsa_amd_memory_pool_t fine_pool;
    hsa_amd_memory_pool_t kernarg_pool;
    bool has_fine;
    bool has_kernarg;
} PoolSearch;

static hsa_status_t find_cpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    PoolSearch *ps = (PoolSearch *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

    bool alloc_ok = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok);
    if (!alloc_ok) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !ps->has_fine) {
        ps->fine_pool = pool;
        ps->has_fine = true;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ps->has_kernarg) {
        ps->kernarg_pool = pool;
        ps->has_kernarg = true;
    }
    return HSA_STATUS_SUCCESS;
}

/* ---- Live Sysfs GPU Monitor Thread (Zero-Overhead Kernel Driver Telemetry) ---- */
typedef struct {
    char vram_paths[NUM_GCDS][256];
    char busy_paths[NUM_GCDS][256];
    char pwr_paths[NUM_GCDS][256];
    int  found_cards;
    int  found_pwr;
    volatile uint64_t vram_used_bytes[NUM_GCDS];
    volatile int      gpu_busy_pct[NUM_GCDS];
    volatile uint64_t power_uw[NUM_GCDS];
    volatile int      running;
} SysfsMon;

static uint64_t read_u64_file(const char *path) {
    if (!path[0]) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

static void sysfs_discover(SysfsMon *m) {
    memset(m, 0, sizeof(*m));
    glob_t g;
    if (glob("/sys/class/drm/card*/device/mem_info_vram_used", 0, NULL, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc && m->found_cards < NUM_GCDS; i++) {
            char dir[220];
            snprintf(dir, sizeof(dir), "%.*s", (int)(sizeof(dir) - 1), g.gl_pathv[i]);
            char *slash = strrchr(dir, '/');
            if (!slash) continue;
            *slash = '\0';
            char busy[256];
            snprintf(busy, sizeof(busy), "%s/gpu_busy_percent", dir);
            if (access(busy, R_OK) == 0) {
                int idx = m->found_cards;
                snprintf(m->vram_paths[idx], sizeof(m->vram_paths[0]), "%.*s", (int)(sizeof(m->vram_paths[0]) - 1), g.gl_pathv[i]);
                snprintf(m->busy_paths[idx], sizeof(m->busy_paths[0]), "%.*s", (int)(sizeof(m->busy_paths[0]) - 1), busy);
                char ppat[256];
                snprintf(ppat, sizeof(ppat), "%s/hwmon/hwmon*/power1_average", dir);
                glob_t pg;
                if (glob(ppat, 0, NULL, &pg) == 0) {
                    if (pg.gl_pathc > 0 && access(pg.gl_pathv[0], R_OK) == 0) {
                        snprintf(m->pwr_paths[idx], sizeof(m->pwr_paths[0]), "%.*s", (int)(sizeof(m->pwr_paths[0]) - 1), pg.gl_pathv[0]);
                        m->found_pwr++;
                    }
                    globfree(&pg);
                }
                m->found_cards++;
            }
        }
        globfree(&g);
    }
}

static void *sysfs_thread_fn(void *arg) {
    SysfsMon *m = (SysfsMon *)arg;
    while (m->running) {
        for (int i = 0; i < m->found_cards; i++) {
            m->vram_used_bytes[i] = read_u64_file(m->vram_paths[i]);
            m->gpu_busy_pct[i]    = (int)read_u64_file(m->busy_paths[i]);
            m->power_uw[i]        = read_u64_file(m->pwr_paths[i]);
        }
        usleep(200000); /* 5 Hz */
    }
    return NULL;
}

/* ---- Precomputed CU-Striped Lane Lookup ---- */
static uint16_t g_slot_to_lane[ACTIVE_SLOTS];
static void init_slot_lut(void) {
    for (int s = 0; s < ACTIVE_SLOTS; s++) {
        g_slot_to_lane[s] = (uint16_t)((s % CUS_PER_GCD) * THREADS_PER_CU + (s / CUS_PER_GCD));
    }
}

/* ---- Live ANSI Half-Block TUI Renderer (128x96 pixels in 128x48 chars!) ---- */
static void render_tui(
    const uint8_t *frame512x384,
    const int16_t *audio1600,
    int frame_idx, int total_frames,
    double elapsed_s, double inst_fps, double gpu_ms,
    const SysfsMon *mon, uint64_t baseline_vram_total,
    int burn_iters, int unique_cus
) {
    static char outbuf[256 * 1024];
    char *p = outbuf;
    const int tw = 112; /* 112 columns -> 112x84 effective pixel grid (4:3 exact!) */
    const int th = 42;  /* 42 rows of half-blocks = 84 vertical pixels */

    /* Home cursor */
    p += sprintf(p, "\033[H");
    p += sprintf(p, "\033[1;36m╔════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗\033[0m\n");
    p += sprintf(p, "\033[1;36m║\033[0m \033[1;97mBADFLEX\033[0m :: \033[1;33mPURE gfx90a AMDGCN ASM + RAW HSA\033[0m :: \033[1;32m4x MI250 (8 GCD / %d CU)\033[0m :: \033[1;35mZERO HBM / ZERO SCRATCH\033[0m     \033[1;36m║\033[0m\n", unique_cus);
    p += sprintf(p, "\033[1;36m╠════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\033[0m\n");

    for (int row = 0; row < th; row++) {
        int y0 = (row * 2) * H / (th * 2);
        int y1 = (row * 2 + 1) * H / (th * 2);
        const uint8_t *r0 = frame512x384 + y0 * W;
        const uint8_t *r1 = frame512x384 + y1 * W;
        *p++ = '\033'; *p++ = '['; *p++ = '1'; *p++ = ';'; *p++ = '3'; *p++ = '6'; *p++ = 'm';
        p += sprintf(p, "║\033[0m");
        int prev_fg = -1, prev_bg = -1;
        for (int col = 0; col < tw; col++) {
            int x = col * W / tw;
            int fg = r0[x]; /* 0, 85, 170, 255 */
            int bg = r1[x];
            if (fg != prev_fg || bg != prev_bg) {
                p += sprintf(p, "\033[38;2;%d;%d;%d;48;2;%d;%d;%dm", fg, fg, fg, bg, bg, bg);
                prev_fg = fg; prev_bg = bg;
            }
            /* UTF-8 U+2580 UPPER HALF BLOCK */
            *p++ = (char)0xE2; *p++ = (char)0x96; *p++ = (char)0x80;
        }
        p += sprintf(p, "\033[0m\033[1;36m║\033[0m\n");
    }

    /* Audio VU meter straight from 48kHz PCM register lanes */
    double sum_sq = 0.0;
    for (int i = 0; i < SAMPLES_PER_FRAME; i++) {
        double s = (double)audio1600[i] / 32768.0;
        sum_sq += s * s;
    }
    double rms = sqrt(sum_sq / SAMPLES_PER_FRAME);
    int vu = (int)(rms * 80.0);
    if (vu > 28) vu = 28;
    char vubar[32];
    for (int i = 0; i < 28; i++) vubar[i] = (i < vu) ? '#' : '.';
    vubar[28] = '\0';

    /* Aggregate sysfs VRAM delta, GPU busy & Power (Watts) */
    int64_t vram_delta = 0;
    int busy_sum = 0;
    double total_watts = 0.0;
    char busy_str[64] = {0};
    char *bp = busy_str;
    for (int i = 0; i < mon->found_cards; i++) {
        vram_delta += (int64_t)mon->vram_used_bytes[i];
        busy_sum += mon->gpu_busy_pct[i];
        total_watts += (double)mon->power_uw[i] * 1e-6;
        bp += sprintf(bp, "%s%d%%", i ? " " : "", mon->gpu_busy_pct[i]);
    }
    vram_delta -= (int64_t)baseline_vram_total;
    if (vram_delta < 0) vram_delta = 0;

    p += sprintf(p, "\033[1;36m╠════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\033[0m\n");
    p += sprintf(p, "\033[1;36m║\033[0m Frame: \033[1;97m%4d/%d\033[0m | Time: \033[1;97m%5.1fs\033[0m | FPS: \033[1;32m%6.1f\033[0m | Shift+Emit: \033[1;33m%5.2fms\033[0m | 48kHz RegAudio [\033[1;35m%s\033[0m] \033[1;36m║\033[0m\n",
                 frame_idx + 1, total_frames, elapsed_s, inst_fps, gpu_ms, vubar);
    p += sprintf(p, "\033[1;36m║\033[0m Regs: \033[1;32mv0..v205 + a0..a205 (334.75 MiB)\033[0m | HBM: \033[1;97m%5.1f MiB\033[0m | Scratch: \033[1;32m0 B\033[0m | LDS: \033[1;32m0 B\033[0m | Power: \033[1;31m%6.1f W\033[0m     \033[1;36m║\033[0m\n",
                 vram_delta / 1048576.0, total_watts);
    p += sprintf(p, "\033[1;36m║\033[0m Live 8-GCD Busy: \033[1;32m%-38s\033[0m (avg %3d%%) | Init RAM: \033[1;31mZEROED & FREED\033[0m | Burn: %-4d     \033[1;36m║\033[0m\n",
                 busy_str, mon->found_cards ? (busy_sum / mon->found_cards) : 0, burn_iters);
    p += sprintf(p, "\033[1;36m╚════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝\033[0m\n");

    ssize_t wr = write(STDOUT_FILENO, outbuf, (size_t)(p - outbuf));
    (void)wr;
}

static uint8_t *read_file_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fprintf(stderr, "OOM reading %s\n", path); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    const char *hsaco_path = "build/badapple_gfx90a.hsaco";
    const char *bin_path   = "build/badapple_regs.bin";
    const char *dump_dir   = NULL;
    bool use_tui    = true;
    bool nuke_file  = false;
    double target_fps = 30.0;
    uint32_t burn_iters = 0;
    int max_frames_override = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco_path = argv[++i];
        else if (strcmp(argv[i], "--bin") == 0 && i + 1 < argc) bin_path = argv[++i];
        else if (strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) { dump_dir = argv[++i]; use_tui = false; }
        else if (strcmp(argv[i], "--tui") == 0) use_tui = true;
        else if (strcmp(argv[i], "--no-tui") == 0) use_tui = false;
        else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) target_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--burn") == 0 && i + 1 < argc) burn_iters = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) max_frames_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nuke-source") == 0) nuke_file = true;
        else {
            fprintf(stderr, "Usage: %s [--hsaco FILE] [--bin FILE] [--tui|--no-tui] [--dump-dir DIR] [--fps 30|0] [--burn N] [--frames N] [--nuke-source]\n", argv[0]);
            return 1;
        }
    }

    signal(SIGINT, on_sigint);
    init_slot_lut();

    /* 1. Discover sysfs baseline VRAM BEFORE initializing HSA */
    SysfsMon mon;
    sysfs_discover(&mon);
    uint64_t baseline_vram_total = 0;
    for (int i = 0; i < mon.found_cards; i++) {
        mon.vram_used_bytes[i] = read_u64_file(mon.vram_paths[i]);
        baseline_vram_total += mon.vram_used_bytes[i];
    }
    fprintf(stderr, "[BOOT] Detected %d DRM GPU sysfs nodes (baseline total VRAM = %llu bytes)\n",
            mon.found_cards, (unsigned long long)baseline_vram_total);

    /* 2. Init raw HSA Runtime (disable ROCr default 256MiB/queue scratch reserve!) */
    setenv("HSA_SCRATCH_SINGLE_LIMIT", "0", 0);
    setenv("HSA_SCRATCH_SINGLE_LIMIT_ASYNC", "0", 0);
    HSA_CHECK(hsa_init());
    AgentList al = {0};
    HSA_CHECK(hsa_iterate_agents(find_agents_cb, &al));
    fprintf(stderr, "[HSA] Found %d gfx90a GPU agents (need %d), CPU agent=%d\n", al.num_gpus, NUM_GCDS, (int)al.has_cpu);
    if (al.num_gpus < NUM_GCDS || !al.has_cpu) {
        fprintf(stderr, "[HSA FATAL] Need %d gfx90a GCDs and 1 CPU agent!\n", NUM_GCDS);
        return 1;
    }

    PoolSearch ps = {0};
    HSA_CHECK(hsa_amd_agent_iterate_memory_pools(al.cpu, find_cpu_pools_cb, &ps));
    if (!ps.has_fine) {
        fprintf(stderr, "[HSA FATAL] No CPU fine-grained system memory pool found!\n");
        return 1;
    }
    if (!ps.has_kernarg) ps.kernarg_pool = ps.fine_pool;

    /* 3. Read packed header & load HSACO code object */
    FILE *bf = fopen(bin_path, "rb");
    if (!bf) { perror(bin_path); return 1; }
    PackHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, bf) != 1 || memcmp(hdr.magic, "BADFLEX1", 8) != 0) {
        fprintf(stderr, "Invalid BADFLEX1 binary header in %s\n", bin_path);
        return 1;
    }
    int num_frames = (int)hdr.num_frames;
    if (max_frames_override > 0 && max_frames_override < num_frames) num_frames = max_frames_override;
    fprintf(stderr, "[PACK] %ux%u @ %u FPS, %u frames, %uHz 16-bit PCM audio | %u GCDs x %u CUs x %u threads\n",
            hdr.w, hdr.h, hdr.fps, hdr.num_frames, hdr.audio_sr, hdr.num_gcds, hdr.cus_per_gcd, hdr.threads_per_cu);

    size_t hsaco_sz = 0;
    uint8_t *hsaco_bytes = read_file_all(hsaco_path, &hsaco_sz);

    hsa_executable_t execs[NUM_GCDS];
    uint64_t         kern_objs[NUM_GCDS];
    hsa_queue_t     *queues[NUM_GCDS];
    hsa_signal_t     done_sigs[NUM_GCDS];

    uint32_t verified_priv = 999, verified_group = 999, verified_kernarg = 0;
    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_code_object_reader_t reader;
        HSA_CHECK(hsa_code_object_reader_create_from_memory(hsaco_bytes, hsaco_sz, &reader));
        HSA_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &execs[g]));
        HSA_CHECK(hsa_executable_load_agent_code_object(execs[g], al.gpus[g], reader, NULL, NULL));
        HSA_CHECK(hsa_executable_freeze(execs[g], NULL));
        HSA_CHECK(hsa_code_object_reader_destroy(reader));

        hsa_executable_symbol_t sym;
        HSA_CHECK(hsa_executable_get_symbol_by_name(execs[g], "bad_apple_vgpr.kd", &al.gpus[g], &sym));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kern_objs[g]));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &verified_priv));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &verified_group));
        HSA_CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &verified_kernarg));

        uint32_t qsize = 0;
        HSA_CHECK(hsa_agent_get_info(al.gpus[g], HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qsize));
        if (qsize > 128) qsize = 128;
        /* Pass 0, 0 for private/group segment sizes -> ROCr allocates ZERO scratch HBM! */
        HSA_CHECK(hsa_queue_create(al.gpus[g], qsize, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, 0, &queues[g]));
        HSA_CHECK(hsa_signal_create(1, 0, NULL, &done_sigs[g]));
    }
    free(hsaco_bytes);

    fprintf(stderr, "[HSA VERIFIED] bad_apple_vgpr.kd loaded on all 8 GCDs:\n");
    fprintf(stderr, "               private_segment_size (Scratch) = %u bytes\n", verified_priv);
    fprintf(stderr, "               group_segment_size   (LDS)     = %u bytes\n", verified_group);
    fprintf(stderr, "               kernarg_segment_size           = %u bytes\n", verified_kernarg);
    if (verified_priv != 0 || verified_group != 0) {
        fprintf(stderr, "[FATAL] Expected ZERO scratch and ZERO LDS!\n");
        return 1;
    }

    /* 4. Allocate ZERO-COPY HOST SYSTEM MEMORY ONLY (0 bytes of GPU HBM!) */
    size_t total_init_bytes = (size_t)NUM_GCDS * INIT_BYTES_GCD;
    uint8_t *init_buf = NULL;
    uint8_t *out_buf  = NULL;
    CtrlBlock *ctrls  = NULL;
    uint32_t *hwids   = NULL;
    BadFlexArgs *kargs = NULL;

    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine_pool, total_init_bytes, 0, (void **)&init_buf));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine_pool, (size_t)NUM_GCDS * LANES_PER_GCD, 0, (void **)&out_buf));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine_pool, (size_t)NUM_GCDS * sizeof(CtrlBlock), 0, (void **)&ctrls));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine_pool, (size_t)NUM_GCDS * CUS_PER_GCD * sizeof(uint32_t), 0, (void **)&hwids));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.kernarg_pool, (size_t)NUM_GCDS * sizeof(BadFlexArgs), 0, (void **)&kargs));

    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, init_buf));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, out_buf));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, ctrls));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, hwids));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, kargs));

    memset(out_buf, 0, (size_t)NUM_GCDS * LANES_PER_GCD);
    memset(ctrls, 0, (size_t)NUM_GCDS * sizeof(CtrlBlock));
    memset(hwids, 0, (size_t)NUM_GCDS * CUS_PER_GCD * sizeof(uint32_t));

    double t_read0 = now_sec();
    fprintf(stderr, "[LOAD] Reading %.2f MiB register bitstreams into temporary host staging buffer...\n",
            total_init_bytes / 1048576.0);
    if (fread(init_buf, 1, total_init_bytes, bf) != total_init_bytes) {
        fprintf(stderr, "Short read on %s\n", bin_path);
        return 1;
    }
    fclose(bf);
    fprintf(stderr, "[LOAD] Read complete in %.2fs\n", now_sec() - t_read0);

    /* 5. Dispatch pure gfx90a ASM kernel via raw HSA AQL packets on all 8 GCDs! */
    double t_disp = now_sec();
    for (int g = 0; g < NUM_GCDS; g++) {
        kargs[g].init_ptr   = (uint64_t)(init_buf + (size_t)g * INIT_BYTES_GCD);
        kargs[g].out_ptr    = (uint64_t)(out_buf  + (size_t)g * LANES_PER_GCD);
        kargs[g].ctrl_ptr   = (uint64_t)(&ctrls[g]);
        kargs[g].hwid_ptr   = (uint64_t)(hwids    + (size_t)g * CUS_PER_GCD);
        kargs[g].num_frames = (uint32_t)num_frames;
        kargs[g].burn_iters = burn_iters;
        kargs[g].reserved   = 0;

        uint64_t idx = hsa_queue_add_write_index_relaxed(queues[g], 1);
        uint32_t mask = queues[g]->size - 1;
        hsa_kernel_dispatch_packet_t *pkt = ((hsa_kernel_dispatch_packet_t *)queues[g]->base_address) + (idx & mask);
        memset((uint8_t *)pkt + 2, 0, sizeof(*pkt) - 2);
        pkt->setup                = (uint16_t)(1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
        pkt->workgroup_size_x     = THREADS_PER_CU;
        pkt->workgroup_size_y     = 1;
        pkt->workgroup_size_z     = 1;
        pkt->grid_size_x          = CUS_PER_GCD * THREADS_PER_CU; /* 26,624 work-items */
        pkt->grid_size_y          = 1;
        pkt->grid_size_z          = 1;
        pkt->private_segment_size = 0;
        pkt->group_segment_size   = 0;
        pkt->kernel_object        = kern_objs[g];
        pkt->kernarg_address      = &kargs[g];
        pkt->completion_signal    = done_sigs[g];

        uint16_t header = (uint16_t)(
            (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
            (1u << HSA_PACKET_HEADER_BARRIER) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE)
        );
        __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);
        hsa_signal_store_screlease(queues[g]->doorbell_signal, (hsa_signal_value_t)idx);
    }

    /* 6. Wait until ALL 832 CUs across ALL 8 GCDs finish loading v0..v205 + a0..a205! */
    fprintf(stderr, "[GPU] Waiting for all 832 CUs (212,992 lanes) to load 334.75 MiB into VGPR + Matrix AccVGPR...\n");
    for (;;) {
        int ready_total = 0;
        for (int g = 0; g < NUM_GCDS; g++) {
            for (int c = 0; c < CUS_PER_GCD; c++) {
                if (__atomic_load_n(&ctrls[g].wg_status[c], __ATOMIC_ACQUIRE) >= 1) ready_total++;
            }
        }
        if (ready_total == NUM_GCDS * CUS_PER_GCD) break;
        if (now_sec() - t_disp > 30.0) {
            fprintf(stderr, "[TIMEOUT] Only %d / %d CUs reported ready!\n", ready_total, NUM_GCDS * CUS_PER_GCD);
            for (int g = 0; g < NUM_GCDS; g++) __atomic_store_n(&ctrls[g].target_frame, 0xFFFFFFFFu, __ATOMIC_RELEASE);
            return 1;
        }
        usleep(1000);
    }
    fprintf(stderr, "[GPU] ALL 832/832 CUs LOADED 334.75 MiB INTO SILICON REGISTERS IN %.3fs!\n", now_sec() - t_disp);

    /* 7. THE FLEX: ZERO & FREE THE ENTIRE 334.75 MiB INIT BUFFER! */
    memset(init_buf, 0, total_init_bytes);
    HSA_CHECK(hsa_amd_memory_pool_free(init_buf));
    init_buf = NULL;
    if (nuke_file) {
        if (unlink(bin_path) == 0) fprintf(stderr, "[NUKE] Unlinked source file %s from disk!\n", bin_path);
    }
    fprintf(stderr, "[NUKE] 334.75 MiB host staging buffer ZEROED & FREED! Video + 48kHz audio exist ONLY in GPU VGPR + AccVGPR!\n");

    /* Verify physical HW_ID uniqueness across all 832 CUs */
    int unique_cus = 0;
    for (int g = 0; g < NUM_GCDS; g++) {
        uint8_t seen[65536];
        memset(seen, 0, sizeof(seen));
        int u = 0;
        for (int c = 0; c < CUS_PER_GCD; c++) {
            uint32_t hw = hwids[g * CUS_PER_GCD + c];
            uint32_t phys = (hw >> 8) & 0xFF; /* SE[15:13] SH[12] CU[11:8] */
            if (!seen[phys]) { seen[phys] = 1; u++; }
        }
        unique_cus += u;
    }
    fprintf(stderr, "[HW_ID] Verified %d / %d UNIQUE physical (GCD, SE, SH, CU) slots via s_getreg_b32 hwreg(4)!\n",
            unique_cus, NUM_GCDS * CUS_PER_GCD);

    /* Start background sysfs monitor thread */
    mon.running = 1;
    pthread_t mon_thr;
    pthread_create(&mon_thr, NULL, sysfs_thread_fn, &mon);

    /* Optional dump outputs */
    FILE *f_vid = NULL, *f_aud = NULL, *f_hwid = NULL, *f_log = NULL;
    if (dump_dir) {
        mkdir(dump_dir, 0755);
        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/video_512x384.gray", dump_dir); f_vid = fopen(pbuf, "wb");
        snprintf(pbuf, sizeof(pbuf), "%s/audio_48k.s16", dump_dir);      f_aud = fopen(pbuf, "wb");
        snprintf(pbuf, sizeof(pbuf), "%s/hwid_832cus.txt", dump_dir);    f_hwid = fopen(pbuf, "w");
        snprintf(pbuf, sizeof(pbuf), "%s/telemetry.log", dump_dir);      f_log = fopen(pbuf, "w");
        if (!f_vid || !f_aud || !f_hwid || !f_log) { perror("open dump files"); return 1; }
        for (int g = 0; g < NUM_GCDS; g++) {
            for (int c = 0; c < CUS_PER_GCD; c++) {
                uint32_t hw = hwids[g * CUS_PER_GCD + c];
                fprintf(f_hwid, "GCD=%d WG=%03d HW_ID=0x%08x SE=%u SH=%u CU=%u SIMD=%u WAVE=%u\n",
                        g, c, hw, (hw >> 13) & 7, (hw >> 12) & 1, (hw >> 8) & 15, (hw >> 4) & 3, hw & 15);
            }
        }
        fclose(f_hwid);
    }

    uint8_t frame_gray[W * H];
    int16_t audio_s16[SAMPLES_PER_FRAME];
    static const uint8_t shade_lut[4] = { 0, 85, 170, 255 };

    if (use_tui) {
        /* Clear screen & hide cursor */
        ssize_t r = write(STDOUT_FILENO, "\033[2J\033[?25l", 10);
        (void)r;
    }

    /* 8. Main Pure-Register Playback Loop! */
    double t_play0 = now_sec();
    double sum_gpu_ms = 0.0;
    uint64_t max_vram_delta = 0;
    int frames_played = 0;

    for (int f = 0; f < num_frames && !g_sigint; f++) {
        double tf0 = now_sec();

        /* Release frame f across all 8 GCDs simultaneously */
        for (int g = 0; g < NUM_GCDS; g++) {
            __atomic_store_n(&ctrls[g].target_frame, (uint32_t)(f + 1), __ATOMIC_RELEASE);
        }

        /* Wait until all 832 CUs have emitted 1 byte/lane & shifted all 412 registers! */
        uint32_t want = (uint32_t)(f + 2);
        for (;;) {
            int done = 0;
            for (int g = 0; g < NUM_GCDS; g++) {
                for (int c = 0; c < CUS_PER_GCD; c++) {
                    if (__atomic_load_n(&ctrls[g].wg_status[c], __ATOMIC_ACQUIRE) >= want) done++;
                }
            }
            if (done == NUM_GCDS * CUS_PER_GCD) break;
        }
        double gpu_ms = (now_sec() - tf0) * 1000.0;
        sum_gpu_ms += gpu_ms;

        /* Unpack video strip (512x48) + 200 x 16-bit 48kHz PCM samples from each GCD */
        for (int g = 0; g < NUM_GCDS; g++) {
            const uint8_t *src = out_buf + (size_t)g * LANES_PER_GCD;
            uint8_t *dst_vid = frame_gray + (size_t)g * PIXELS_PER_GCD;
            for (int s = 0; s < PIXELS_PER_GCD; s++) {
                dst_vid[s] = shade_lut[src[g_slot_to_lane[s]] & 3u];
            }
            int16_t *dst_aud = audio_s16 + g * SAMPLES_PER_GCD;
            for (int k = 0; k < SAMPLES_PER_GCD; k++) {
                uint16_t samp = 0;
                int base_slot = PIXELS_PER_GCD + k * 8;
                for (int p = 0; p < 8; p++) {
                    samp |= (uint16_t)((src[g_slot_to_lane[base_slot + p]] & 3u) << (2 * p));
                }
                dst_aud[k] = (int16_t)samp;
            }
        }

        if (f_vid) fwrite(frame_gray, 1, sizeof(frame_gray), f_vid);
        if (f_aud) fwrite(audio_s16, sizeof(int16_t), SAMPLES_PER_FRAME, f_aud);

        /* Track max VRAM delta & live package power during playback */
        int64_t cur_vram = 0;
        int busy_sum = 0;
        double total_w = 0.0;
        for (int i = 0; i < mon.found_cards; i++) {
            cur_vram += (int64_t)mon.vram_used_bytes[i];
            busy_sum += mon.gpu_busy_pct[i];
            total_w  += (double)mon.power_uw[i] * 1e-6;
        }
        int64_t delta = cur_vram - (int64_t)baseline_vram_total;
        if (delta > (int64_t)max_vram_delta) max_vram_delta = (uint64_t)delta;

        if (f_log && (f % 30 == 0 || f == num_frames - 1)) {
            fprintf(f_log, "frame=%d gpu_ms=%.3f vram_delta_bytes=%lld avg_busy_pct=%d power_w=%.1f\n",
                    f, gpu_ms, (long long)(delta > 0 ? delta : 0),
                    mon.found_cards ? (busy_sum / mon.found_cards) : 0, total_w);
            fflush(f_log);
        }

        frames_played = f + 1;
        double elapsed = now_sec() - t_play0;

        if (use_tui) {
            double inst_fps = (elapsed > 0.001) ? ((double)frames_played / elapsed) : target_fps;
            render_tui(frame_gray, audio_s16, f, num_frames, elapsed, inst_fps, gpu_ms,
                       &mon, baseline_vram_total, (int)burn_iters, unique_cus);
        } else if (f % 500 == 0 || f == num_frames - 1) {
            fprintf(stderr, "[PLAY] frame %4d/%d | avg shift+emit %.2f ms | sysfs VRAM +%.1f MiB (App HBM: 0 B) | busy %d%% | %.1f W\n",
                    f + 1, num_frames, sum_gpu_ms / (f + 1),
                    (delta > 0 ? delta : 0) / 1048576.0,
                    mon.found_cards ? (busy_sum / mon.found_cards) : 0, total_w);
        }

        /* Pace to target_fps (30.0 for live playback, 0 for warp-speed benchmark) */
        if (target_fps > 0.0) {
            double want_t = t_play0 + (double)(f + 1) / target_fps;
            double rem = want_t - now_sec();
            if (rem > 0.0005) usleep((useconds_t)(rem * 1e6));
        }
    }

    double total_s = now_sec() - t_play0;
    if (use_tui) {
        ssize_t r = write(STDOUT_FILENO, "\033[?25h", 6);
        (void)r;
    }

    /* 9. Clean shutdown of all 8 persistent ASM kernels */
    for (int g = 0; g < NUM_GCDS; g++) {
        __atomic_store_n(&ctrls[g].target_frame, 0xFFFFFFFFu, __ATOMIC_RELEASE);
    }
    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_signal_wait_scacquire(done_sigs[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    }

    mon.running = 0;
    pthread_join(mon_thr, NULL);
    if (f_vid) fclose(f_vid);
    if (f_aud) fclose(f_aud);
    if (f_log) fclose(f_log);

    fprintf(stderr, "\n=== BADFLEX SUMMARY ===\n");
    fprintf(stderr, "Frames played from GPU registers : %d / %d in %.2fs (%.1f FPS)\n",
            frames_played, num_frames, total_s, frames_played / (total_s > 1e-6 ? total_s : 1.0));
    fprintf(stderr, "Avg GPU shift+emit latency (412 regs/lane x 212,992 lanes): %.3f ms\n",
            sum_gpu_ms / (frames_played > 0 ? frames_played : 1));
    fprintf(stderr, "Verified Physical CUs (HW_ID)    : %d / %d\n", unique_cus, NUM_GCDS * CUS_PER_GCD);
    fprintf(stderr, "HSA Kernel Scratch / LDS         : %u B / %u B\n", verified_priv, verified_group);
    fprintf(stderr, "Peak Sysfs GPU VRAM Delta        : %llu bytes\n", (unsigned long long)max_vram_delta);

    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_signal_destroy(done_sigs[g]);
        hsa_queue_destroy(queues[g]);
        hsa_executable_destroy(execs[g]);
    }
    hsa_amd_memory_pool_free(out_buf);
    hsa_amd_memory_pool_free(ctrls);
    hsa_amd_memory_pool_free(hwids);
    hsa_amd_memory_pool_free(kargs);
    hsa_shut_down();
    return 0;
}
