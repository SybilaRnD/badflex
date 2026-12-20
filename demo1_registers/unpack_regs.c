/*
 * Fast C bit-packer on rack (zero Python/numpy deps, compiles with gcc -O3).
 * Reads compact stream from stdin (decompressed from xz -dc compact.bin.xz):
 *   Header: uint32 n_frames
 *   Video : n_frames * (512*384/4) bytes of XOR-delta packed 2-bit pixels (4 px/byte)
 *   Audio : n_frames * 1600 int16 samples stored as split high-bytes then low-bytes of 1st-order delta
 * Produces bit-exact /tmp/badapple_regs.bin (334.75 MiB) in < 0.4s!
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 512
#define H 384
#define FPS 30
#define AUDIO_SR 48000
#define SAMPLES_PER_FRAME 1600
#define NUM_GCDS 8
#define CUS_PER_GCD 104
#define THREADS_PER_CU 256
#define LANES_PER_GCD (CUS_PER_GCD * THREADS_PER_CU)
#define ROWS_PER_GCD (H / NUM_GCDS)
#define PIXELS_PER_GCD (W * ROWS_PER_GCD)
#define SAMPLES_PER_GCD (SAMPLES_PER_FRAME / NUM_GCDS)
#define AUDIO_LANES_GCD (SAMPLES_PER_GCD * 8)
#define ACTIVE_SLOTS (PIXELS_PER_GCD + AUDIO_LANES_GCD)
#define WORDS_PER_PLANE 206

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t w, h, fps, num_frames;
    uint32_t audio_sr, samples_per_frame;
    uint32_t num_gcds, cus_per_gcd, threads_per_cu;
    uint32_t words_per_plane, pixels_per_gcd, audio_lanes_per_gcd;
    uint8_t pad[8];
} PackHeader;

static void read_exact(FILE *f, void *dst, size_t n) {
    if (fread(dst, 1, n, f) != n) {
        fprintf(stderr, "Unexpected EOF reading %zu bytes\n", n);
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: xz -dc badapple_compact.xz | %s /tmp/badapple_regs.bin\n", argv[0]); return 1; }
    const char *out_path = argv[1];

    uint32_t n_frames = 0;
    read_exact(stdin, &n_frames, 4);
    fprintf(stderr, "[UNPACK] Reconstructing %u frames into %s...\n", n_frames, out_path);

    size_t plane_stride = (size_t)WORDS_PER_PLANE * LANES_PER_GCD;
    size_t gcd_stride   = 2 * plane_stride;
    size_t total_u32    = (size_t)NUM_GCDS * gcd_stride;
    uint32_t *out = (uint32_t *)calloc(total_u32, sizeof(uint32_t));
    if (!out) { fprintf(stderr, "OOM\n"); return 1; }

    uint16_t slot_to_lane[ACTIVE_SLOTS];
    for (int s = 0; s < ACTIVE_SLOTS; s++)
        slot_to_lane[s] = (uint16_t)((s % CUS_PER_GCD) * THREADS_PER_CU + (s / CUS_PER_GCD));

    /* 1. Video: n_frames * (W*H/4) XOR-delta packed 2-bit pixels */
    size_t vframe_bytes = (W * H) / 4;
    uint8_t *prev = (uint8_t *)calloc(vframe_bytes, 1);
    uint8_t *cur  = (uint8_t *)malloc(vframe_bytes);

    for (uint32_t f = 0; f < n_frames; f++) {
        read_exact(stdin, cur, vframe_bytes);
        for (size_t i = 0; i < vframe_bytes; i++) prev[i] ^= cur[i];
        uint32_t w_idx = f >> 5;
        uint32_t bit   = 1u << (f & 31);
        for (int g = 0; g < NUM_GCDS; g++) {
            uint32_t *p0 = out + (size_t)g * gcd_stride + (size_t)w_idx * LANES_PER_GCD;
            uint32_t *p1 = p0 + plane_stride;
            const uint8_t *src = prev + (size_t)g * (PIXELS_PER_GCD / 4);
            for (int q = 0; q < PIXELS_PER_GCD / 4; q++) {
                uint8_t b = src[q];
                if (!b) continue;
                int sbase = q * 4;
                for (int k = 0; k < 4; k++) {
                    uint8_t px = (b >> (2 * k)) & 3u;
                    if (!px) continue;
                    uint16_t lane = slot_to_lane[sbase + k];
                    if (px & 1u) p0[lane] |= bit;
                    if (px & 2u) p1[lane] |= bit;
                }
            }
        }
    }
    free(prev);
    free(cur);

    /* 2. Audio: split high-byte / low-byte 1st-order delta int16 */
    size_t total_samp = (size_t)n_frames * SAMPLES_PER_FRAME;
    uint8_t *hi = (uint8_t *)malloc(total_samp);
    uint8_t *lo = (uint8_t *)malloc(total_samp);
    read_exact(stdin, hi, total_samp);
    read_exact(stdin, lo, total_samp);

    int16_t acc = 0;
    for (uint32_t f = 0; f < n_frames; f++) {
        uint32_t w_idx = f >> 5;
        uint32_t bit   = 1u << (f & 31);
        size_t fbase = (size_t)f * SAMPLES_PER_FRAME;
        for (int g = 0; g < NUM_GCDS; g++) {
            uint32_t *p0 = out + (size_t)g * gcd_stride + (size_t)w_idx * LANES_PER_GCD;
            uint32_t *p1 = p0 + plane_stride;
            for (int k = 0; k < SAMPLES_PER_GCD; k++) {
                size_t idx = fbase + (size_t)g * SAMPLES_PER_GCD + k;
                int16_t d = (int16_t)(((uint16_t)hi[idx] << 8) | (uint16_t)lo[idx]);
                acc = (int16_t)(acc + d);
                uint16_t u = (uint16_t)acc;
                int base_slot = PIXELS_PER_GCD + k * 8;
                for (int p = 0; p < 8; p++) {
                    uint8_t pair = (uint8_t)((u >> (2 * p)) & 3u);
                    if (!pair) continue;
                    uint16_t lane = slot_to_lane[base_slot + p];
                    if (pair & 1u) p0[lane] |= bit;
                    if (pair & 2u) p1[lane] |= bit;
                }
            }
        }
    }
    free(hi);
    free(lo);

    PackHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "BADFLEX1", 8);
    hdr.w = W; hdr.h = H; hdr.fps = FPS; hdr.num_frames = n_frames;
    hdr.audio_sr = AUDIO_SR; hdr.samples_per_frame = SAMPLES_PER_FRAME;
    hdr.num_gcds = NUM_GCDS; hdr.cus_per_gcd = CUS_PER_GCD; hdr.threads_per_cu = THREADS_PER_CU;
    hdr.words_per_plane = WORDS_PER_PLANE; hdr.pixels_per_gcd = PIXELS_PER_GCD; hdr.audio_lanes_per_gcd = AUDIO_LANES_GCD;

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { perror(out_path); return 1; }
    fwrite(&hdr, sizeof(hdr), 1, fo);
    fwrite(out, sizeof(uint32_t), total_u32, fo);
    fclose(fo);
    free(out);
    fprintf(stderr, "[UNPACK] Done! Wrote %zu bytes (%.2f MiB)\n",
            sizeof(hdr) + total_u32 * 4, (sizeof(hdr) + total_u32 * 4) / 1048576.0);
    return 0;
}
