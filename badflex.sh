#!/usr/bin/env bash
# BADFLEX — One-Command Builder, Packer & Launcher for 4x AMD Instinct MI250 (gfx90a)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ROCM="${ROCM:-/opt/rocm}"
BUILD="build"
DEFAULT_MP4="data/bad_apple.mp4"

usage() {
  cat <<'EOF'
BADFLEX — Raw gfx90a AMDGCN ASM + Direct HSA Runner

Usage: ./badflex.sh <command> [args...]

Commands:
  check                     Verify ROCm LLVM assembler, HSA runtime, gcc, ffmpeg & gfx90a GPUs
  build                     Compile all 4 .hsaco kernels + C/HSA host binaries into ./build/
  pack  [bad_apple.mp4]     Pack source MP4 into build/badapple_regs.bin (Demo 1) & build/badapple_32x26.bin (Demo 2)
  train [bad_apple.mp4]     Train Demo 3 2.58 MiB SIREN formula (8-GCD DDP PyTorch) -> build/siren_weights.bin
  demo1 [flags...]          Run Demo 1: Pure Silicon Registers (try: --fps 0 --no-tui  or  --nuke-source)
  demo2 [flags...]          Run Demo 2: 832-CU Contention Side-Channel (try: --fps 0 --no-tui)
  demo3 [flags...]          Run Demo 3: Analytical SIREN f(x,y,t) (try: --w 1920 --h 1080 --bench 60)
  verify                    Run readelf HSA kernel descriptor resource audit (LDS / Scratch / VGPR / AGPR)
  clean                     Remove ./build/

Quickstart (from fresh git clone on 4x MI250):
  1. Put Bad Apple!! MP4 at data/bad_apple.mp4
  2. ./badflex.sh check && ./badflex.sh build && ./badflex.sh pack
  3. ./badflex.sh demo1            # Live 30 FPS TUI from 0 B VRAM registers!
  4. ./badflex.sh demo2            # Live 30 FPS 832-CU contention side-channel!
  5. ./badflex.sh train && ./badflex.sh demo3 --w 1920 --h 1080 --bench 60
EOF
}

cmd_check() {
  echo "=== [BADFLEX] Environment Check ==="
  local ok=1
  for bin in "$ROCM/llvm/bin/clang" "$ROCM/llvm/bin/ld.lld" gcc python3 ffmpeg; do
    if command -v "$bin" >/dev/null 2>&1 || [ -x "$bin" ]; then
      printf "  [OK]   %s\n" "$bin"
    else
      printf "  [MISS] %s\n" "$bin"
      ok=0
    fi
  done
  if [ -e "$ROCM/lib/libhsa-runtime64.so" ]; then
    printf "  [OK]   %s/lib/libhsa-runtime64.so\n" "$ROCM"
  else
    printf "  [MISS] %s/lib/libhsa-runtime64.so\n" "$ROCM"
    ok=0
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    local gcds
    gcds="$(rocminfo 2>/dev/null | grep -c "Name:.*gfx90a" || true)"
    printf "  [GPU]  Detected %s x gfx90a GCD(s) (4x MI250 = 8 GCDs / 832 CUs)\n" "$gcds"
  fi
  [ "$ok" -eq 1 ] || { echo "Fix missing dependencies above (or pass ROCM=/path/to/rocm)."; exit 1; }
}

cmd_build() {
  make -j"$(nproc 2>/dev/null || echo 4)" ROCM="$ROCM" all
}

cmd_pack() {
  local mp4="${1:-$DEFAULT_MP4}"
  if [ ! -f "$mp4" ]; then
    echo "ERROR: Source video not found at '$mp4'."
    echo "Place Bad Apple!! MP4 at '$DEFAULT_MP4' or run: ./badflex.sh pack /path/to/bad_apple.mp4"
    exit 1
  fi
  mkdir -p "$BUILD"
  echo "[1/2] Packing Demo 1 (512x384 2-bit video + 48 kHz PCM -> $BUILD/badapple_regs.bin)..."
  python3 demo1_registers/pack_badapple.py "$mp4" "$BUILD/badapple_regs.bin"
  echo "[2/2] Packing Demo 2 (32x26 = 832-CU bits -> $BUILD/badapple_32x26.bin)..."
  python3 demo2_sidechannel/pack_cu832.py "$mp4" "$BUILD/badapple_32x26.bin"
  echo "[DONE] Packed inputs ready in ./$BUILD/."
}

cmd_train() {
  local mp4="${1:-$DEFAULT_MP4}"
  local steps="${2:-12000}"
  mkdir -p "$BUILD"
  if [ ! -f "$BUILD/video_512x384.gray" ]; then
    if [ ! -f "$mp4" ]; then
      echo "ERROR: Need either $BUILD/video_512x384.gray or '$mp4' to train Demo 3 SIREN."
      exit 1
    fi
    echo "[PREP] Decoding 512x384 @ 30 FPS raw grayscale frames from $mp4..."
    ffmpeg -y -loglevel error -i "$mp4" -vf "fps=30,scale=512:384:flags=bicubic,format=gray" -f rawvideo "$BUILD/video_512x384.gray"
  fi
  echo "[TRAIN] Launching multi-GCD DDP SIREN training ($steps steps -> $BUILD/siren_weights.bin)..."
  python3 demo3_siren_formula/train_siren.py "$BUILD/video_512x384.gray" "$BUILD/siren_weights.bin" "$steps"
}

cmd_demo1() {
  [ -x "$BUILD/badflex_hsa" ] || cmd_build
  [ -f "$BUILD/badapple_regs.bin" ] || { echo "Missing $BUILD/badapple_regs.bin — run: ./badflex.sh pack"; exit 1; }
  exec "./$BUILD/badflex_hsa" --hsaco "$BUILD/badapple_gfx90a.hsaco" --bin "$BUILD/badapple_regs.bin" "$@"
}

cmd_demo2() {
  [ -x "$BUILD/cu_sidechannel_hsa" ] || cmd_build
  [ -f "$BUILD/badapple_32x26.bin" ] || { echo "Missing $BUILD/badapple_32x26.bin — run: ./badflex.sh pack"; exit 1; }
  exec "./$BUILD/cu_sidechannel_hsa" --tx "$BUILD/cu_tx_gfx90a.hsaco" --rx "$BUILD/cu_rx_gfx90a.hsaco" --bin "$BUILD/badapple_32x26.bin" "$@"
}

cmd_demo3() {
  [ -x "$BUILD/siren_hsa" ] || cmd_build
  [ -f "$BUILD/siren_weights.bin" ] || { echo "Missing $BUILD/siren_weights.bin — run: ./badflex.sh train (or download from GitHub Releases)"; exit 1; }
  exec "./$BUILD/siren_hsa" --hsaco "$BUILD/siren_mfma_gfx90a.hsaco" --weights "$BUILD/siren_weights.bin" "$@"
}

case "${1:-help}" in
  check)  shift; cmd_check "$@" ;;
  build)  shift; cmd_build "$@" ;;
  pack)   shift; cmd_pack "$@" ;;
  train)  shift; cmd_train "$@" ;;
  demo1)  shift; cmd_demo1 "$@" ;;
  demo2)  shift; cmd_demo2 "$@" ;;
  demo3)  shift; cmd_demo3 "$@" ;;
  verify) shift; make ROCM="$ROCM" verify ;;
  clean)  shift; make clean ;;
  -h|--help|help) usage ;;
  *) echo "Unknown command: $1"; usage; exit 1 ;;
esac
