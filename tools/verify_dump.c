/*
 * Bit-exact verifier on rack (zero Python/numpy deps, compiles with gcc -O3).
 * Verifies EVERY SINGLE PIXEL (6573 x 512 x 384 = 1,292,304,384 pixels) AND
 * EVERY SINGLE 48kHz 16-bit PCM AUDIO SAMPLE (10,516,800 samples) emitted by
 * the 4x MI250 GPU VGPR + Matrix AccVGPR registers against badapple_regs.bin!
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 512
#define H 384
#define NUM_GCDS 8
#define CUS_PER_GCD 104
#define THREADS_PER_CU 256
#define LANES_PER_GCD (CUS_PER_GCD * THREADS_PER_CU)
#define PIXELS_PER_GCD ((W * H) / NUM_GCDS)
#define SAMPLES_PER_FRAME 1600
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

int main(int argc, char **argv) {
    const char *bin_path = (argc > 1) ? argv[1] : "/tmp/badapple_regs.bin";
    const char *dump_dir = (argc > 2) ? argv[2] : "/tmp/badflex_dump";

    FILE *fb = fopen(bin_path, "rb");
    if (!fb) { perror(bin_path); return 1; }
    PackHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fb) != 1 || memcmp(hdr.magic, "BADFLEX1", 8) != 0) {
        fprintf(stderr, "Bad header in %s\n", bin_path);
        return 1;
    }

    size_t plane_stride = (size_t)WORDS_PER_PLANE * LANES_PER_GCD;
    size_t gcd_stride   = 2 * plane_stride;
    size_t total_u32    = (size_t)NUM_GCDS * gcd_stride;
    uint32_t *raw = (uint32_t *)malloc(total_u32 * sizeof(uint32_t));
    if (!raw || fread(raw, sizeof(uint32_t), total_u32, fb) != total_u32) {
        fprintf(stderr, "Failed reading %s\n", bin_path);
        return 1;
    }
    fclose(fb);

    char vpath[512], apath[512];
    snprintf(vpath, sizeof(vpath), "%s/video_512x384.gray", dump_dir);
    snprintf(apath, sizeof(apath), "%s/audio_48k.s16", dump_dir);
    FILE *fv = fopen(vpath, "rb");
    FILE *fa = fopen(apath, "rb");
    if (!fv || !fa) { perror("open dump"); return 1; }

    uint16_t slot_to_lane[ACTIVE_SLOTS];
    for (int s = 0; s < ACTIVE_SLOTS; s++)
        slot_to_lane[s] = (uint16_t)((s % CUS_PER_GCD) * THREADS_PER_CU + (s / CUS_PER_GCD));

    static const uint8_t lut[4] = { 0, 85, 170, 255 };
    uint8_t  vframe[W * H];
    uint16_t aframe[SAMPLES_PER_FRAME];

    uint64_t vid_err = 0, aud_err = 0;
    uint64_t total_px = 0, total_samp = 0;

    for (uint32_t f = 0; f < hdr.num_frames; f++) {
        if (fread(vframe, 1, sizeof(vframe), fv) != sizeof(vframe)) {
            fprintf(stderr, "Short video dump at frame %u\n", f);
            return 1;
        }
        if (fread(aframe, sizeof(uint16_t), SAMPLES_PER_FRAME, fa) != SAMPLES_PER_FRAME) {
            fprintf(stderr, "Short audio dump at frame %u\n", f);
            return 1;
        }
        uint32_t w_idx = f >> 5;
        uint32_t b_idx = f & 31;

        for (int g = 0; g < NUM_GCDS; g++) {
            const uint32_t *p0 = raw + (size_t)g * gcd_stride + (size_t)w_idx * LANES_PER_GCD;
            const uint32_t *p1 = p0 + plane_stride;
            const uint8_t *got_v = vframe + (size_t)g * PIXELS_PER_GCD;
            for (int s = 0; s < PIXELS_PER_GCD; s++) {
                uint16_t lane = slot_to_lane[s];
                uint8_t val = (uint8_t)((((p1[lane] >> b_idx) & 1u) << 1) | ((p0[lane] >> b_idx) & 1u));
                if (got_v[s] != lut[val]) vid_err++;
                total_px++;
            }
            const uint16_t *got_a = aframe + g * SAMPLES_PER_GCD;
            for (int k = 0; k < SAMPLES_PER_GCD; k++) {
                uint16_t exp = 0;
                int base_slot = PIXELS_PER_GCD + k * 8;
                for (int p = 0; p < 8; p++) {
                    uint16_t lane = slot_to_lane[base_slot + p];
                    uint16_t pair = (uint16_t)((((p1[lane] >> b_idx) & 1u) << 1) | ((p0[lane] >> b_idx) & 1u));
                    exp |= (uint16_t)(pair << (2 * p));
                }
                if (got_a[k] != exp) aud_err++;
                total_samp++;
            }
        }
    }

    fclose(fv);
    fclose(fa);
    free(raw);

    printf("[EXACT VERIFY] Frames checked   : %u / %u (100%% of entire 3:39 PV!)\n", hdr.num_frames, hdr.num_frames);
    printf("[EXACT VERIFY] Video pixels     : %llu checked, %llu mismatches\n",
           (unsigned long long)total_px, (unsigned long long)vid_err);
    printf("[EXACT VERIFY] 48kHz PCM samples: %llu checked, %llu mismatches\n",
           (unsigned long long)total_samp, (unsigned long long)aud_err);
    if (vid_err == 0 && aud_err == 0) {
        printf("[EXACT VERIFY] ==> 100.000000%% BIT-EXACT ACROSS 2,584,608,768+ SILICON REGISTER BITS!\n");
        return 0;
    }
    return 1;
}
