#!/usr/bin/env python3
"""Creates ultra-compact badapple_compact.xz (~11-14 MiB) for fast flaky-VPN upload."""
import lzma, os, struct, subprocess, sys, time
import numpy as np

W, H, FPS, AUDIO_SR = 512, 384, 30, 48000
SAMPLES_PER_FRAME = AUDIO_SR // FPS

def main():
    mp4 = sys.argv[1] if len(sys.argv) > 1 else "data/bad_apple.mp4"
    out = sys.argv[2] if len(sys.argv) > 2 else "build/badapple_compact.xz"
    t0 = time.time()

    vraw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", mp4,
        "-vf", f"scale={W}:{H}:flags=lanczos,fps={FPS},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"
    ])
    n_frames = len(vraw) // (W * H)
    qvid = (np.frombuffer(vraw[:n_frames * W * H], dtype=np.uint8) >> 6).reshape(n_frames, (W * H) // 4, 4)
    packed_v = (qvid[:, :, 0] | (qvid[:, :, 1] << 2) | (qvid[:, :, 2] << 4) | (qvid[:, :, 3] << 6)).astype(np.uint8)
    # Temporal XOR delta!
    v_xor = np.empty_like(packed_v)
    v_xor[0] = packed_v[0]
    v_xor[1:] = packed_v[1:] ^ packed_v[:-1]

    araw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", mp4,
        "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le", "pipe:1"
    ])
    aud = np.frombuffer(araw, dtype=np.int16)
    need = n_frames * SAMPLES_PER_FRAME
    aud = np.pad(aud, (0, max(0, need - len(aud))))[:need]
    # 1st-order delta + split high/low byte (compresses massively better in LZMA!)
    adiff = np.empty_like(aud)
    adiff[0] = aud[0]
    adiff[1:] = (aud[1:].astype(np.int32) - aud[:-1].astype(np.int32)).astype(np.int16)
    u16 = adiff.view(np.uint16)
    hi = ((u16 >> 8) & 0xFF).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)

    print(f"[COMPACT] Compressing {n_frames} frames (video XOR + delta audio) to {out}...")
    with lzma.open(out, "wb", preset=6) as f:
        f.write(struct.pack("<I", n_frames))
        f.write(v_xor.tobytes())
        f.write(hi.tobytes())
        f.write(lo.tobytes())
    sz = os.path.getsize(out)
    print(f"[COMPACT] Done: {sz:,} bytes ({sz/1048576:.2f} MiB) in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
