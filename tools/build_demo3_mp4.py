#!/usr/bin/env python3
"""
BADFLEX Demo 3 Proof MP4 Builder:
Takes frames rendered purely from ONE SINGLE CONTINUOUS ANALYTICAL FORMULA f(x,y,t)
by our hand-written gfx90a AMDGCN ASM kernel (siren_mfma_gfx90a.s: v_mfma_f32_16x16x16f16
+ v_sin_f32, ZERO video frames, 2.57 MiB weights!) and encodes a crisp 1280x848 proof MP4!
"""

import os
import subprocess
import sys
import time


def main():
    raw_gray = sys.argv[1] if len(sys.argv) > 1 else "proof_siren/siren_512x384_60fps.gray"
    src_mp4  = sys.argv[2] if len(sys.argv) > 2 else "data/bad_apple.mp4"
    out_mp4  = sys.argv[3] if len(sys.argv) > 3 else "build/badflex_siren_formula_proof.mp4"
    w        = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    h        = int(sys.argv[5]) if len(sys.argv) > 5 else 384
    fps      = int(sys.argv[6]) if len(sys.argv) > 6 else 60
    stats    = sys.argv[7] if len(sys.argv) > 7 else "PURE gfx90a v_mfma + v_sin_f32 ASM | ZERO VIDEO FRAMES | 2.57 MiB FORMULA"

    def esc(s):
        return s.replace(":", r"\:")

    bt = f"BADFLEX DEMO 3  |  ONE CONTINUOUS FORMULA f(x, y, t) -> [0, 1]  |  {fps} FPS CONTINUOUS INTERPOLATION"
    bb = stats
    ff_font = "C\\:/Windows/Fonts/consolab.ttf"

    vf = (
        f"scale=1024:768:flags=lanczos,"
        f"pad=1024:848:0:40:color=#0B0F16,"
        f"drawbox=x=0:y=0:w=1024:h=40:color=#160D26@1.0:t=fill,"
        f"drawbox=x=0:y=808:w=1024:h=40:color=#160D26@1.0:t=fill,"
        f"drawbox=x=0:y=40:w=1024:h=2:color=#E879F9@1.0:t=fill,"
        f"drawbox=x=0:y=806:w=1024:h=2:color=#E879F9@1.0:t=fill,"
        f"drawtext=fontfile='{ff_font}':expansion=none:text='{esc(bt)}':fontcolor=#E879F9:fontsize=17:x=(w-text_w)/2:y=12,"
        f"drawtext=fontfile='{ff_font}':expansion=none:text='{esc(bb)}':fontcolor=#4ADE80:fontsize=13:x=(w-text_w)/2:y=821"
    )

    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", raw_gray,
        "-i", src_mp4, "-map", "0:v:0", "-map", "1:a:0",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", out_mp4
    ]
    t0 = time.time()
    print(f"[DEMO3] Encoding {out_mp4} ({w}x{h} @ {fps}fps -> 1024x848)...")
    subprocess.check_call(cmd)
    print(f"[DEMO3] DONE! Wrote {out_mp4} ({os.path.getsize(out_mp4)/1048576:.2f} MiB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
