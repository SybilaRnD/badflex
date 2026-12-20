/*
 * BADFLEX DEMO 2 — 832 Physical Compute Units Silicon Contention Side-Channel
 *
 * Pure gfx90a AMDGCN ASM + Raw HSA Runtime (ZERO HIP, ZERO shared memory!)
 *
 *   Queue 0: cu_tx_kernel (36 KiB LDS -> forced 1-to-1 onto all 832 physical CUs)
 *            WHITE CU = saturates shared LDS crossbar + Matrix Cores (v_mfma)
 *            BLACK CU = s_sleep 16 (complete silicon silence)
 *
 *   Queue 1: cu_rx_kernel (24 KiB LDS -> 36+24=60 <= 64 KiB, forced 1-to-1
 *            alongside TX on EVERY SINGLE ONE of the 832 physical CUs!)
 *            HAS ZERO POINTER TO VIDEO OR TX!
 *            Measures ONLY real hardware execution latency dt via s_memrealtime
 *            (100 MHz = 10 ns/tick) and reconstructs 32x26 = 832-CU Bad Apple!!
 *            PURELY from silicon microarchitectural contention!
 */

#define _GNU_SOURCE
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#define NUM_GCDS       8
#define CUS_PER_GCD    104
#define TOTAL_CUS      (NUM_GCDS * CUS_PER_GCD) /* 832 = 32 x 26! */
#define THREADS_PER_CU 256
#define PHYS_SLOTS     128
#define CW             32
#define CH             26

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
    char magic[8];
    uint32_t w, h, fps, num_frames;
} CuPackHdr;

typedef struct __attribute__((aligned(16))) {
    uint64_t tx_frame_ptr;
    uint64_t tx_ctrl_ptr;
} TxArgs;

typedef struct __attribute__((aligned(16))) {
    uint64_t rx_out_ptr;
    uint64_t pad;
} RxArgs;

typedef struct {
    volatile uint32_t stop_flag;
    volatile uint32_t pad[15];
    volatile uint32_t ready_slot[PHYS_SLOTS];
} TxCtrl;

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
} AgentList;

static hsa_status_t find_agents_cb(hsa_agent_t agent, void *data) {
    AgentList *al = (AgentList *)data;
    hsa_device_type_t dt;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dt) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (dt == HSA_DEVICE_TYPE_GPU && al->num_gpus < 16) {
        char name[64] = {0};
        hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
        if (strncmp(name, "gfx90a", 6) == 0) al->gpus[al->num_gpus++] = agent;
    } else if (dt == HSA_DEVICE_TYPE_CPU && !al->has_cpu) {
        al->cpu = agent; al->has_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}

typedef struct {
    hsa_amd_memory_pool_t fine, kernarg;
    bool has_fine, has_kernarg;
} Pools;

static hsa_status_t find_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    Pools *p = (Pools *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool ok = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &ok);
    if (!ok) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !p->has_fine) { p->fine = pool; p->has_fine = true; }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !p->has_kernarg) { p->kernarg = pool; p->has_kernarg = true; }
    return HSA_STATUS_SUCCESS;
}

static uint8_t *load_file(const char *path, size_t *out_sz) {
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

static void dispatch_1d(hsa_queue_t *q, uint64_t kern_obj, void *karg,
                        uint32_t group_seg, uint32_t wg_sz, uint32_t grid_sz,
                        hsa_signal_t sig) {
    uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
    uint32_t mask = q->size - 1;
    hsa_kernel_dispatch_packet_t *pkt = ((hsa_kernel_dispatch_packet_t *)q->base_address) + (idx & mask);
    memset((uint8_t *)pkt + 2, 0, sizeof(*pkt) - 2);
    pkt->setup                = (uint16_t)(1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    pkt->workgroup_size_x     = (uint16_t)wg_sz;
    pkt->workgroup_size_y     = 1;
    pkt->workgroup_size_z     = 1;
    pkt->grid_size_x          = grid_sz;
    pkt->grid_size_y          = 1;
    pkt->grid_size_z          = 1;
    pkt->private_segment_size = 0;
    pkt->group_segment_size   = group_seg;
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

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static void render_cu_tui(const uint8_t *norm_img, int frame, int total,
                          double acc_pct, double med_b, double med_w, double fps) {
    static char buf[65536];
    char *p = buf;
    p += sprintf(p, "\033[H\033[1;33m╔════════════════════════════════════════════════════════════════╗\033[0m\n");
    p += sprintf(p, "\033[1;33m║\033[0m \033[1;97mBADFLEX DEMO 2\033[0m :: \033[1;36m832 PHYSICAL CUs SIDE-CHANNEL (ZERO SHMEM!)\033[0m \033[1;33m║\033[0m\n");
    p += sprintf(p, "\033[1;33m╠════════════════════════════════════════════════════════════════╣\033[0m\n");
    for (int y = 0; y < CH; y++) {
        p += sprintf(p, "\033[1;33m║\033[0m");
        for (int x = 0; x < CW; x++) {
            int v = norm_img[y * CW + x];
            /* Thermal silicon contention colormap: deep navy -> cyan -> hot white */
            int r = v < 128 ? (v / 4) : (32 + (v - 128) * 223 / 127);
            int g = v < 128 ? (v * 180 / 128) : (180 + (v - 128) * 75 / 127);
            int b = v < 128 ? (24 + v * 200 / 128) : (224 + (v - 128) * 31 / 127);
            p += sprintf(p, "\033[48;2;%d;%d;%dm  ", r, g, b);
        }
        p += sprintf(p, "\033[0m\033[1;33m║\033[0m\n");
    }
    p += sprintf(p, "\033[1;33m╠════════════════════════════════════════════════════════════════╣\033[0m\n");
    p += sprintf(p, "\033[1;33m║\033[0m Frame %4d/%d | \033[1;32mRX Accuracy: %6.2f%%\033[0m | FPS: %5.1f           \033[1;33m║\033[0m\n",
                 frame + 1, total, acc_pct, fps);
    p += sprintf(p, "\033[1;33m║\033[0m 100MHz s_memrealtime: BLACK=%.1fus WHITE=%.1fus (\033[1;35m%.2fx\033[0m)     \033[1;33m║\033[0m\n",
                 med_b * 0.01, med_w * 0.01, med_w / (med_b > 1.0 ? med_b : 1.0));
    p += sprintf(p, "\033[1;33m╚════════════════════════════════════════════════════════════════╝\033[0m\n");
    ssize_t r = write(STDOUT_FILENO, buf, (size_t)(p - buf));
    (void)r;
}

int main(int argc, char **argv) {
    const char *bin_path = "build/badapple_32x26.bin";
    const char *tx_path  = "build/cu_tx_gfx90a.hsaco";
    const char *rx_path  = "build/cu_rx_gfx90a.hsaco";
    const char *dump_dir = NULL;
    bool use_tui = true;
    double target_fps = 30.0;
    int max_frames = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bin") == 0 && i + 1 < argc) bin_path = argv[++i];
        else if (strcmp(argv[i], "--tx") == 0 && i + 1 < argc) tx_path = argv[++i];
        else if (strcmp(argv[i], "--rx") == 0 && i + 1 < argc) rx_path = argv[++i];
        else if (strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) { dump_dir = argv[++i]; use_tui = false; }
        else if (strcmp(argv[i], "--tui") == 0) use_tui = true;
        else if (strcmp(argv[i], "--no-tui") == 0) use_tui = false;
        else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) target_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) max_frames = atoi(argv[++i]);
    }

    signal(SIGINT, on_sig);
    setenv("HSA_SCRATCH_SINGLE_LIMIT", "0", 0);
    setenv("HSA_SCRATCH_SINGLE_LIMIT_ASYNC", "0", 0);
    HSA_CHECK(hsa_init());

    AgentList al = {0};
    HSA_CHECK(hsa_iterate_agents(find_agents_cb, &al));
    if (al.num_gpus < NUM_GCDS || !al.has_cpu) { fprintf(stderr, "Need 8 gfx90a GCDs!\n"); return 1; }
    Pools ps = {0};
    HSA_CHECK(hsa_amd_agent_iterate_memory_pools(al.cpu, find_pools_cb, &ps));
    if (!ps.has_kernarg) ps.kernarg = ps.fine;

    /* Load 32x26 = 832-CU Bad Apple bits */
    FILE *bf = fopen(bin_path, "rb");
    if (!bf) { perror(bin_path); return 1; }
    CuPackHdr hdr;
    if (fread(&hdr, sizeof(hdr), 1, bf) != 1 || memcmp(hdr.magic, "CU832SC1", 8) != 0) {
        fprintf(stderr, "Bad CU832SC1 header\n"); return 1;
    }
    int nf = (int)hdr.num_frames;
    if (max_frames > 0 && max_frames < nf) nf = max_frames;
    uint8_t *frames_packed = (uint8_t *)malloc((size_t)nf * 104);
    if (fread(frames_packed, 104, (size_t)nf, bf) != (size_t)nf) { fprintf(stderr, "Short read\n"); return 1; }
    fclose(bf);

    /* Load TX & RX independent ASM code objects */
    size_t tx_sz, rx_sz;
    uint8_t *tx_co = load_file(tx_path, &tx_sz);
    uint8_t *rx_co = load_file(rx_path, &rx_sz);

    hsa_executable_t tx_exec[NUM_GCDS], rx_exec[NUM_GCDS];
    uint64_t tx_obj[NUM_GCDS], rx_obj[NUM_GCDS];
    uint32_t tx_lds = 0, rx_lds = 0;
    hsa_queue_t *tx_q[NUM_GCDS], *rx_q[NUM_GCDS];
    hsa_signal_t tx_sig[NUM_GCDS], rx_sig[NUM_GCDS];

    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_code_object_reader_t r1, r2;
        HSA_CHECK(hsa_code_object_reader_create_from_memory(tx_co, tx_sz, &r1));
        HSA_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &tx_exec[g]));
        HSA_CHECK(hsa_executable_load_agent_code_object(tx_exec[g], al.gpus[g], r1, NULL, NULL));
        HSA_CHECK(hsa_executable_freeze(tx_exec[g], NULL));
        HSA_CHECK(hsa_code_object_reader_destroy(r1));
        hsa_executable_symbol_t s1;
        HSA_CHECK(hsa_executable_get_symbol_by_name(tx_exec[g], "cu_tx_kernel.kd", &al.gpus[g], &s1));
        HSA_CHECK(hsa_executable_symbol_get_info(s1, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &tx_obj[g]));
        HSA_CHECK(hsa_executable_symbol_get_info(s1, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &tx_lds));

        HSA_CHECK(hsa_code_object_reader_create_from_memory(rx_co, rx_sz, &r2));
        HSA_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &rx_exec[g]));
        HSA_CHECK(hsa_executable_load_agent_code_object(rx_exec[g], al.gpus[g], r2, NULL, NULL));
        HSA_CHECK(hsa_executable_freeze(rx_exec[g], NULL));
        HSA_CHECK(hsa_code_object_reader_destroy(r2));
        hsa_executable_symbol_t s2;
        HSA_CHECK(hsa_executable_get_symbol_by_name(rx_exec[g], "cu_rx_kernel.kd", &al.gpus[g], &s2));
        HSA_CHECK(hsa_executable_symbol_get_info(s2, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &rx_obj[g]));
        HSA_CHECK(hsa_executable_symbol_get_info(s2, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &rx_lds));

        /* TWO COMPLETELY SEPARATE HSA QUEUES PER GCD! */
        HSA_CHECK(hsa_queue_create(al.gpus[g], 128, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, tx_lds, &tx_q[g]));
        HSA_CHECK(hsa_queue_create(al.gpus[g], 128, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, rx_lds, &rx_q[g]));
        HSA_CHECK(hsa_signal_create(1, 0, NULL, &tx_sig[g]));
        HSA_CHECK(hsa_signal_create(1, 0, NULL, &rx_sig[g]));
    }
    free(tx_co); free(rx_co);
    fprintf(stderr, "[CU-SC] Loaded TX (LDS=%u B) & independent RX (LDS=%u B) on 16 HSA queues across 8 GCDs\n", tx_lds, rx_lds);

    /* Allocate DISJOINT host buffers for TX and RX (ZERO bytes shared between TX & RX!) */
    uint32_t *tx_frames = NULL;
    TxCtrl   *tx_ctrls  = NULL;
    uint32_t *rx_dt     = NULL;
    TxArgs   *tx_args   = NULL;
    RxArgs   *rx_args   = NULL;

    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine, NUM_GCDS * PHYS_SLOTS * sizeof(uint32_t), 0, (void **)&tx_frames));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine, NUM_GCDS * sizeof(TxCtrl), 0, (void **)&tx_ctrls));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.fine, NUM_GCDS * PHYS_SLOTS * sizeof(uint32_t), 0, (void **)&rx_dt));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.kernarg, NUM_GCDS * sizeof(TxArgs), 0, (void **)&tx_args));
    HSA_CHECK(hsa_amd_memory_pool_allocate(ps.kernarg, NUM_GCDS * sizeof(RxArgs), 0, (void **)&rx_args));

    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, tx_frames));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, tx_ctrls));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, rx_dt));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, tx_args));
    HSA_CHECK(hsa_amd_agents_allow_access(NUM_GCDS, al.gpus, NULL, rx_args));

    memset(tx_frames, 0, NUM_GCDS * PHYS_SLOTS * sizeof(uint32_t));
    memset(tx_ctrls,  0, NUM_GCDS * sizeof(TxCtrl));
    memset(rx_dt,     0, NUM_GCDS * PHYS_SLOTS * sizeof(uint32_t));

    /* Launch persistent TX on Queue 0 (all 832 physical CUs, initially BLACK) */
    for (int g = 0; g < NUM_GCDS; g++) {
        tx_args[g].tx_frame_ptr = (uint64_t)(tx_frames + g * PHYS_SLOTS);
        tx_args[g].tx_ctrl_ptr  = (uint64_t)(&tx_ctrls[g]);
        rx_args[g].rx_out_ptr   = (uint64_t)(rx_dt + g * PHYS_SLOTS);
        rx_args[g].pad          = 0;
        dispatch_1d(tx_q[g], tx_obj[g], &tx_args[g], tx_lds, THREADS_PER_CU, CUS_PER_GCD * THREADS_PER_CU, tx_sig[g]);
    }

    /* Discover the exact 104 active physical (SE, CU) slots on every GCD! */
    int phys_slots[NUM_GCDS][CUS_PER_GCD];
    double t0 = now_sec();
    for (;;) {
        int ready = 0;
        for (int g = 0; g < NUM_GCDS; g++)
            for (int s = 0; s < PHYS_SLOTS; s++)
                if (__atomic_load_n(&tx_ctrls[g].ready_slot[s], __ATOMIC_ACQUIRE) == 1) ready++;
        if (ready == TOTAL_CUS) break;
        if (now_sec() - t0 > 10.0) {
            fprintf(stderr, "[TIMEOUT] TX ready %d / %d CUs\n", ready, TOTAL_CUS);
            for (int g = 0; g < NUM_GCDS; g++) __atomic_store_n(&tx_ctrls[g].stop_flag, 0xFFFFFFFFu, __ATOMIC_RELEASE);
            return 1;
        }
        usleep(1000);
    }
    for (int g = 0; g < NUM_GCDS; g++) {
        int k = 0;
        for (int s = 0; s < PHYS_SLOTS; s++)
            if (tx_ctrls[g].ready_slot[s] == 1 && k < CUS_PER_GCD) phys_slots[g][k++] = s;
        if (k != CUS_PER_GCD) { fprintf(stderr, "GCD %d found %d CUs != 104\n", g, k); return 1; }
    }
    fprintf(stderr, "[CU-SC] ALL 832/832 PHYSICAL CUs LOCKED BY TX (36 KiB LDS/CU)!\n");

    /* Helper: fire 1 independent RX probe wave across all 832 CUs on Queue 1! */
    #define FIRE_RX_PROBE() do { \
        for (int _g = 0; _g < NUM_GCDS; _g++) { \
            hsa_signal_store_relaxed(rx_sig[_g], 1); \
            dispatch_1d(rx_q[_g], rx_obj[_g], &rx_args[_g], rx_lds, THREADS_PER_CU, CUS_PER_GCD * THREADS_PER_CU, rx_sig[_g]); \
        } \
        for (int _g = 0; _g < NUM_GCDS; _g++) { \
            hsa_signal_wait_scacquire(rx_sig[_g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE); \
        } \
    } while (0)

    /* Calibrate per-CU BLACK vs WHITE silicon contention latency! */
    double dt_black[TOTAL_CUS] = {0}, dt_white[TOTAL_CUS] = {0};
    const int cal_n = 8;

    for (int g = 0; g < NUM_GCDS; g++)
        for (int c = 0; c < CUS_PER_GCD; c++)
            __atomic_store_n(&tx_frames[g * PHYS_SLOTS + phys_slots[g][c]], 0u, __ATOMIC_RELEASE);
    usleep(500);
    for (int r = 0; r < cal_n; r++) {
        FIRE_RX_PROBE();
        for (int g = 0; g < NUM_GCDS; g++)
            for (int c = 0; c < CUS_PER_GCD; c++)
                dt_black[g * CUS_PER_GCD + c] += (double)rx_dt[g * PHYS_SLOTS + phys_slots[g][c]];
    }

    for (int g = 0; g < NUM_GCDS; g++)
        for (int c = 0; c < CUS_PER_GCD; c++)
            __atomic_store_n(&tx_frames[g * PHYS_SLOTS + phys_slots[g][c]], 1u, __ATOMIC_RELEASE);
    usleep(500);
    for (int r = 0; r < cal_n; r++) {
        FIRE_RX_PROBE();
        for (int g = 0; g < NUM_GCDS; g++)
            for (int c = 0; c < CUS_PER_GCD; c++)
                dt_white[g * CUS_PER_GCD + c] += (double)rx_dt[g * PHYS_SLOTS + phys_slots[g][c]];
    }

    uint32_t sb[TOTAL_CUS], sw[TOTAL_CUS];
    for (int i = 0; i < TOTAL_CUS; i++) {
        dt_black[i] /= cal_n;
        dt_white[i] /= cal_n;
        sb[i] = (uint32_t)dt_black[i];
        sw[i] = (uint32_t)dt_white[i];
    }
    qsort(sb, TOTAL_CUS, sizeof(uint32_t), cmp_u32);
    qsort(sw, TOTAL_CUS, sizeof(uint32_t), cmp_u32);
    double med_b = sb[TOTAL_CUS / 2];
    double med_w = sw[TOTAL_CUS / 2];
    fprintf(stderr, "[CALIB] 832 PHYSICAL CUs CONTENTION CALIBRATION (100MHz s_memrealtime = 10ns/tick):\n");
    fprintf(stderr, "        BLACK CU (TX s_sleep)          : median %.0f ticks (%.2f us)\n", med_b, med_b * 0.01);
    fprintf(stderr, "        WHITE CU (TX LDS+MFMA burn)    : median %.0f ticks (%.2f us)\n", med_w, med_w * 0.01);
    fprintf(stderr, "        SILICON CONTENTION SLOWDOWN    : %.2fx!\n", med_w / (med_b > 1.0 ? med_b : 1.0));

    FILE *f_norm = NULL, *f_raw = NULL, *f_cal = NULL;
    if (dump_dir) {
        mkdir(dump_dir, 0755);
        char pb[512];
        snprintf(pb, sizeof(pb), "%s/cu_norm_32x26.gray", dump_dir); f_norm = fopen(pb, "wb");
        snprintf(pb, sizeof(pb), "%s/cu_dt_32x26.u16", dump_dir);   f_raw  = fopen(pb, "wb");
        snprintf(pb, sizeof(pb), "%s/cu_calib.txt", dump_dir);      f_cal  = fopen(pb, "w");
        fprintf(f_cal, "med_black_ticks=%.1f\nmed_white_ticks=%.1f\nslowdown=%.3f\n",
                med_b, med_w, med_w / (med_b > 1.0 ? med_b : 1.0));
        fclose(f_cal);
    }

    if (use_tui) { ssize_t r = write(STDOUT_FILENO, "\033[2J\033[?25l", 10); (void)r; }

    uint8_t norm_img[TOTAL_CUS];
    uint16_t raw_dt16[TOTAL_CUS];
    uint64_t total_bits = 0, correct_bits = 0;
    double t_start = now_sec();
    int played = 0;

    for (int f = 0; f < nf && !g_stop; f++) {
        const uint8_t *fp = frames_packed + (size_t)f * 104;
        /* TX sets 832 physical CU states (0=BLACK sleep, 1=WHITE LDS+MFMA burn) */
        for (int g = 0; g < NUM_GCDS; g++) {
            for (int c = 0; c < CUS_PER_GCD; c++) {
                int idx = g * CUS_PER_GCD + c;
                uint32_t bit = (fp[idx >> 3] >> (idx & 7)) & 1u;
                __atomic_store_n(&tx_frames[g * PHYS_SLOTS + phys_slots[g][c]], bit, __ATOMIC_RELEASE);
            }
        }
        usleep(120); /* let all 832 TX CUs settle into new burn/sleep state */

        /* Independent RX probe measures ONLY s_memrealtime latency on all 832 CUs! */
        FIRE_RX_PROBE();

        int f_ok = 0;
        for (int g = 0; g < NUM_GCDS; g++) {
            for (int c = 0; c < CUS_PER_GCD; c++) {
                int idx = g * CUS_PER_GCD + c;
                uint32_t dt = rx_dt[g * PHYS_SLOTS + phys_slots[g][c]];
                raw_dt16[idx] = (dt > 65535u) ? 65535u : (uint16_t)dt;
                double span = dt_white[idx] - dt_black[idx];
                double norm = (span > 1.0) ? ((double)dt - dt_black[idx]) / span : 0.0;
                if (norm < 0.0) norm = 0.0;
                if (norm > 1.0) norm = 1.0;
                norm_img[idx] = (uint8_t)(norm * 255.0);

                uint32_t rx_bit = (norm >= 0.5) ? 1u : 0u;
                uint32_t tx_bit = (fp[idx >> 3] >> (idx & 7)) & 1u;
                if (rx_bit == tx_bit) f_ok++;
            }
        }
        correct_bits += (uint64_t)f_ok;
        total_bits   += TOTAL_CUS;
        played = f + 1;

        if (f_norm) fwrite(norm_img, 1, TOTAL_CUS, f_norm);
        if (f_raw)  fwrite(raw_dt16, sizeof(uint16_t), TOTAL_CUS, f_raw);

        double el = now_sec() - t_start;
        double fps = played / (el > 1e-4 ? el : 1e-4);
        if (use_tui) {
            render_cu_tui(norm_img, f, nf, 100.0 * f_ok / TOTAL_CUS, med_b, med_w, fps);
        } else if (f % 500 == 0 || f == nf - 1) {
            fprintf(stderr, "[CU-SC] frame %4d/%d | frame acc %6.2f%% | overall acc %6.2f%% | %.1f FPS\n",
                    f + 1, nf, 100.0 * f_ok / TOTAL_CUS, 100.0 * correct_bits / total_bits, fps);
        }

        if (target_fps > 0.0) {
            double rem = (t_start + (double)(f + 1) / target_fps) - now_sec();
            if (rem > 0.0005) usleep((useconds_t)(rem * 1e6));
        }
    }

    if (use_tui) { ssize_t r = write(STDOUT_FILENO, "\033[?25h", 6); (void)r; }

    /* Cleanly stop persistent TX on Queue 0 */
    for (int g = 0; g < NUM_GCDS; g++) __atomic_store_n(&tx_ctrls[g].stop_flag, 0xFFFFFFFFu, __ATOMIC_RELEASE);
    for (int g = 0; g < NUM_GCDS; g++) hsa_signal_wait_scacquire(tx_sig[g], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);

    if (f_norm) fclose(f_norm);
    if (f_raw)  fclose(f_raw);

    double tot_s = now_sec() - t_start;
    fprintf(stderr, "\n=== 832-CU SILICON CONTENTION SIDE-CHANNEL SUMMARY ===\n");
    fprintf(stderr, "Frames transmitted via 832 physical CUs : %d / %d in %.2fs (%.1f FPS)\n", played, nf, tot_s, played / (tot_s > 1e-4 ? tot_s : 1.0));
    fprintf(stderr, "Total bits transmitted (ZERO shmem!)    : %llu (%llu exact = %.3f%% accuracy!)\n",
            (unsigned long long)total_bits, (unsigned long long)correct_bits, 100.0 * correct_bits / (total_bits ? total_bits : 1));
    fprintf(stderr, "Measured Contention Slowdown            : %.2fx (BLACK %.2f us vs WHITE %.2f us)\n",
            med_w / (med_b > 1.0 ? med_b : 1.0), med_b * 0.01, med_w * 0.01);

    for (int g = 0; g < NUM_GCDS; g++) {
        hsa_signal_destroy(tx_sig[g]); hsa_signal_destroy(rx_sig[g]);
        hsa_queue_destroy(tx_q[g]);    hsa_queue_destroy(rx_q[g]);
        hsa_executable_destroy(tx_exec[g]); hsa_executable_destroy(rx_exec[g]);
    }
    hsa_amd_memory_pool_free(tx_frames); hsa_amd_memory_pool_free(tx_ctrls);
    hsa_amd_memory_pool_free(rx_dt); hsa_amd_memory_pool_free(tx_args); hsa_amd_memory_pool_free(rx_args);
    hsa_shut_down();
    return 0;
}
