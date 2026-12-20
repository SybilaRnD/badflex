#!/usr/bin/env python3
"""Packs Bad Apple!! into 32x26 = 832 1-bit pixels (1 pixel = 1 physical CU on 4x MI250)."""
import os, struct, subprocess, sys
import numpy as np

W, H, FPS = 32, 26, 30
assert W * H == 832

def main():
    mp4 = sys.argv[1] if len(sys.argv) > 1 else "data/bad_apple.mp4"
    out = sys.argv[2] if len(sys.argv) > 2 else "build/badapple_32x26.bin"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", mp4,
        "-vf", f"scale={W}:{H}:flags=area,fps={FPS},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"
    ])
    nf = len(raw) // (W * H)
    vid = (np.frombuffer(raw[:nf * W * H], dtype=np.uint8) >= 128).astype(np.uint8).reshape(nf, W * H)
    # Pack 832 bits = 104 bytes per frame!
    packed = np.packbits(vid, axis=1, bitorder="little")  # (nf, 104)
    with open(out, "wb") as f:
        f.write(struct.pack("<8sIIII", b"CU832SC1", W, H, FPS, nf))
        f.write(packed.tobytes())
    print(f"Wrote {out}: {nf} frames of 32x26 (832 CUs), {os.path.getsize(out):,} bytes ({os.path.getsize(out)/1024:.1f} KiB)")

if __name__ == "__main__":
    main()
