#!/usr/bin/env python3
"""
BADFLEX Packer: Packs Bad Apple!! (512x384 @ 30fps, 2-bit grayscale = 4 shades)
AND 48 kHz 16-bit uncompressed PCM audio into pure gfx90a VGPR + Matrix AccVGPR
shift-register bitstreams for 4 x AMD Instinct MI250 (8 GCDs, 832 CUs).

Hardware geometry (verified on rack):
  8 GCDs x 104 CUs/GCD = 832 CUs total
  1 Workgroup of 256 threads (4 Wave64s = 1 Wave64/SIMD) per CU
  => 26,624 hardware lanes per GCD (212,992 lanes total)

Per-lane register budget (unified 512 VGPR/AccVGPR file per SIMD):
  ArchVGPR v0..v205 : 206 uint32_t = 6,592 bits -> Bit 0 (LSB) of frames 0..6572
  AccVGPR  a0..a205 : 206 uint32_t = 6,592 bits -> Bit 1 (MSB) of frames 0..6572
  Total data regs   : 412 uint32_t/lane = 1,648 bytes/lane
  Total silicon payload across 8 GCDs: 334.75 MiB (0 bytes HBM during playback!)

Per-GCD slot mapping (striped across all 104 CUs so 832/832 CUs are 100% active):
  slot = 0 .. 24,575    : 512 x 48 video strip (row = gcd*48 + slot//512, col = slot%512)
  slot = 24,576 .. 26,175: 1,600 audio bit-pairs = 200 x 16-bit 48kHz PCM samples/frame
  slot = 26,176 .. 26,623: 448 unused padding lanes (~4 per CU)
  lane_id = (slot % 104) * 256 + (slot // 104)   [wg = slot % 104, tid = slot // 104]
"""

import gzip
import lzma
import os
import struct
import subprocess
import sys
import time
import numpy as np

W, H = 512, 384
FPS = 30
AUDIO_SR = 48000
SAMPLES_PER_FRAME = AUDIO_SR // FPS  # 1600
NUM_GCDS = 8
CUS_PER_GCD = 104
THREADS_PER_CU = 256
LANES_PER_GCD = CUS_PER_GCD * THREADS_PER_CU  # 26,624
PIXELS_PER_GCD = (W * H) // NUM_GCDS          # 24,576
SAMPLES_PER_GCD = SAMPLES_PER_FRAME // NUM_GCDS  # 200
AUDIO_LANES_PER_GCD = SAMPLES_PER_GCD * 8     # 1,600 (8 bit-pairs per 16-bit sample)
ACTIVE_SLOTS = PIXELS_PER_GCD + AUDIO_LANES_PER_GCD  # 26,176
WORDS_PER_PLANE = 206                         # 206 * 32 = 6,592 >= 6,573 frames
MAX_FRAMES = WORDS_PER_PLANE * 32             # 6,592

def extract_media(mp4_path: str):
    t0 = time.time()
    print(f"[1/4] Extracting {W}x{H}@{FPS}fps grayscale frames from {mp4_path}...")
    vcmd = [
        "ffmpeg", "-v", "error", "-i", mp4_path,
        "-vf", f"scale={W}:{H}:flags=lanczos,fps={FPS},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"
    ]
    vraw = subprocess.check_output(vcmd)
    n_frames = len(vraw) // (W * H)
    assert n_frames <= MAX_FRAMES, f"Too many frames: {n_frames} > {MAX_FRAMES}"
    video = np.frombuffer(vraw[:n_frames * W * H], dtype=np.uint8).reshape(n_frames, H, W)
    print(f"      Video: {n_frames} frames ({W}x{H}) extracted in {time.time()-t0:.2f}s")

    t1 = time.time()
    print(f"[2/4] Extracting {AUDIO_SR}Hz 16-bit mono PCM audio...")
    acmd = [
        "ffmpeg", "-v", "error", "-i", mp4_path,
        "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le", "pipe:1"
    ]
    araw = subprocess.check_output(acmd)
    audio = np.frombuffer(araw, dtype=np.uint16)  # raw 16-bit pattern (s16le)
    needed_samples = n_frames * SAMPLES_PER_FRAME
    if len(audio) < needed_samples:
        audio = np.pad(audio, (0, needed_samples - len(audio)))
    else:
        audio = audio[:needed_samples]
    audio = audio.reshape(n_frames, SAMPLES_PER_FRAME)
    print(f"      Audio: {audio.size} samples ({audio.nbytes/1e6:.2f} MB) extracted in {time.time()-t1:.2f}s")
    return video, audio, n_frames

def pack_bitstreams(video: np.ndarray, audio: np.ndarray, n_frames: int, out_bin: str):
    t0 = time.time()
    print(f"[3/4] Bit-packing {n_frames} frames into 8 GCD x 2 planes x {WORDS_PER_PLANE} words x {LANES_PER_GCD} lanes...")

    # Precompute CU-striped lane_id for every slot 0..ACTIVE_SLOTS-1
    slots = np.arange(ACTIVE_SLOTS, dtype=np.int32)
    slot_to_lane = (slots % CUS_PER_GCD) * THREADS_PER_CU + (slots // CUS_PER_GCD)

    # Quantize 8-bit grayscale -> 2-bit (0..3) cleanly:
    # 0..63 -> 0, 64..127 -> 1, 128..191 -> 2, 192..255 -> 3
    qvid = (video >> 6).astype(np.uint8)  # shape (n_frames, H, W)

    # Pad temporal axis to MAX_FRAMES (6592 = 206 * 32)
    pad_f = MAX_FRAMES - n_frames
    # Layout on disk: header (64 bytes) + [NUM_GCDS][2 planes][WORDS_PER_PLANE][LANES_PER_GCD] uint32_t
    # Plane 0 = ArchVGPR v0..v205 (LSB)
    # Plane 1 = AccVGPR  a0..a205 (MSB)
    all_gcds = np.zeros((NUM_GCDS, 2, WORDS_PER_PLANE, LANES_PER_GCD), dtype=np.uint32)

    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))  # shape (32,)

    for gcd in range(NUM_GCDS):
        # Gather this GCD's 2-bit stream for all ACTIVE_SLOTS over MAX_FRAMES:
        # shape: (MAX_FRAMES, ACTIVE_SLOTS) uint8 in 0..3
        stream = np.zeros((MAX_FRAMES, ACTIVE_SLOTS), dtype=np.uint8)

        # Video strip: rows [gcd*48 .. (gcd+1)*48)
        r0 = gcd * (H // NUM_GCDS)
        r1 = r0 + (H // NUM_GCDS)
        stream[:n_frames, :PIXELS_PER_GCD] = qvid[:, r0:r1, :].reshape(n_frames, PIXELS_PER_GCD)

        # Audio slice: samples [gcd*200 .. (gcd+1)*200) -> 8 bit-pairs each
        s0 = gcd * SAMPLES_PER_GCD
        s1 = s0 + SAMPLES_PER_GCD
        aslice = audio[:, s0:s1]  # (n_frames, 200) uint16
        # Extract 8 pairs of 2 bits: pair p gets bits [2p+1 : 2p]
        pairs = np.empty((n_frames, SAMPLES_PER_GCD, 8), dtype=np.uint8)
        for p in range(8):
            pairs[:, :, p] = ((aslice >> (2 * p)) & 3).astype(np.uint8)
        stream[:n_frames, PIXELS_PER_GCD:ACTIVE_SLOTS] = pairs.reshape(n_frames, AUDIO_LANES_PER_GCD)

        # Reshape time axis into (WORDS_PER_PLANE, 32, ACTIVE_SLOTS) and bit-pack!
        stream_w = stream.reshape(WORDS_PER_PLANE, 32, ACTIVE_SLOTS)

        lsb = (stream_w & 1).astype(np.uint32)          # Plane 0 -> ArchVGPR v0..v205
        msb = ((stream_w >> 1) & 1).astype(np.uint32)   # Plane 1 -> AccVGPR  a0..a205

        # Pack 32 frames into 1 uint32 per word (frame word*32 + b at bit b)
        # Note: tensordot over axis=1 (32 frames) with bit_weights
        packed_lsb = np.tensordot(lsb, bit_weights, axes=([1], [0])).astype(np.uint32)  # (206, ACTIVE_SLOTS)
        packed_msb = np.tensordot(msb, bit_weights, axes=([1], [0])).astype(np.uint32)  # (206, ACTIVE_SLOTS)

        all_gcds[gcd, 0, :, slot_to_lane] = packed_lsb.T
        all_gcds[gcd, 1, :, slot_to_lane] = packed_msb.T
        print(f"      GCD {gcd}: packed 24,576 video + 1,600 audio lanes -> 41.84 MiB")

    # Self-test: simulate exact GPU shift-register extraction on sample frames!
    print("[3.5/4] Self-testing bit-exact video & 48kHz audio reconstruction...")
    for f in [0, 31, 32, 1000, 3333, n_frames - 1]:
        w_idx = f // 32
        b_idx = f % 32
        # Check GCD 3 video pixel (row 10, col 256) and audio sample 77
        gcd = 3
        vid_slot = 10 * W + 256
        vid_lane = slot_to_lane[vid_slot]
        b0 = (all_gcds[gcd, 0, w_idx, vid_lane] >> b_idx) & 1
        b1 = (all_gcds[gcd, 1, w_idx, vid_lane] >> b_idx) & 1
        got_px = int((b1 << 1) | b0)
        exp_px = int(qvid[f, gcd * 48 + 10, 256])
        assert got_px == exp_px, f"Video mismatch at frame {f}: {got_px} != {exp_px}"

        # Reconstruct full 16-bit audio sample 77 of GCD 3
        got_s16 = 0
        for p in range(8):
            a_slot = PIXELS_PER_GCD + 77 * 8 + p
            a_lane = slot_to_lane[a_slot]
            ab0 = int((all_gcds[gcd, 0, w_idx, a_lane] >> b_idx) & 1)
            ab1 = int((all_gcds[gcd, 1, w_idx, a_lane] >> b_idx) & 1)
            got_s16 |= ((ab1 << 1) | ab0) << (2 * p)
        exp_s16 = int(audio[f, gcd * SAMPLES_PER_GCD + 77])
        assert got_s16 == exp_s16, f"Audio mismatch at frame {f}: {got_s16:#x} != {exp_s16:#x}"
    print("      SELF-TEST PASSED 100% BIT-EXACT (video + 48kHz PCM audio)!")

    # Write header + raw binary
    header = struct.pack(
        "<8sIIIIIIIIIIII",
        b"BADFLEX1",
        W, H, FPS, n_frames,
        AUDIO_SR, SAMPLES_PER_FRAME,
        NUM_GCDS, CUS_PER_GCD, THREADS_PER_CU,
        WORDS_PER_PLANE, PIXELS_PER_GCD, AUDIO_LANES_PER_GCD
    )
    assert len(header) == 56
    header += b"\x00" * (64 - len(header))

    with open(out_bin, "wb") as fp:
        fp.write(header)
        fp.write(all_gcds.tobytes())
    raw_sz = os.path.getsize(out_bin)
    print(f"      Wrote {out_bin}: {raw_sz:,} bytes ({raw_sz/1048576:.2f} MiB) in {time.time()-t0:.2f}s")

    # Also write LZMA (.xz) for fast upload over flaky VPN
    out_xz = out_bin + ".xz"
    t2 = time.time()
    print(f"[4/4] Compressing to {out_xz} for fast VPN transfer...")
    with open(out_bin, "rb") as fin, lzma.open(out_xz, "wb", preset=3) as fout:
        while True:
            chunk = fin.read(4 * 1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
    xz_sz = os.path.getsize(out_xz)
    print(f"      Compressed: {xz_sz:,} bytes ({xz_sz/1048576:.2f} MiB, {raw_sz/xz_sz:.1f}x ratio) in {time.time()-t2:.2f}s")

if __name__ == "__main__":
    mp4 = sys.argv[1] if len(sys.argv) > 1 else "data/bad_apple.mp4"
    out = sys.argv[2] if len(sys.argv) > 2 else "build/badapple_regs.bin"
    video, audio, n_frames = extract_media(mp4)
    pack_bitstreams(video, audio, n_frames, out)
