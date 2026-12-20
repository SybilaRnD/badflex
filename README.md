# BADFLEX — *Bad Apple!!* in Raw `gfx90a` AMDGCN ASM + Direct HSA

> Companion code repository for **SYBILA Issue 00** — watch all three live hardware proof videos at **[sybila.is/00/](https://sybila.is/00/)** ([RU](https://sybila.is/ru/00/)).

**Zero HIP. Zero C++ GPU compiler. Zero LLVM IR.**
Pure hand-crafted CDNA2 (`gfx90a:sramecc+:xnack-`) assembly dispatched directly onto **4× AMD Instinct MI250 (8 GCDs / 832 physical Compute Units / 3,328 SIMDs)** via `libhsa-runtime64.so` user-mode AQL queues.

---

## Quickstart (Reproduce in 3 Commands)

Requires Linux + ROCm (`/opt/rocm`) on **4× AMD Instinct MI250 (`8× gfx90a`)**, `gcc`, `python3`, and `ffmpeg`.

```bash
# 1. Check toolchain & assemble all 4 .hsaco kernels + C/HSA runners into ./build/
chmod +x badflex.sh
./badflex.sh check && ./badflex.sh build

# 2. Place any Bad Apple!! MP4 at data/bad_apple.mp4 and pack Demo 1 & Demo 2 inputs
mkdir -p data && cp /path/to/bad_apple.mp4 data/bad_apple.mp4
./badflex.sh pack

# 3. Run!
./badflex.sh demo1                              # Live 30 FPS 4-shade TUI (0 B VRAM!)
./badflex.sh demo1 --fps 0 --no-tui             # Uncapped 1,555+ FPS register benchmark
./badflex.sh demo2                              # Live 30 FPS 832-CU contention heatmap
./badflex.sh demo2 --fps 0 --no-tui             # Uncapped 1,712+ FPS covert channel
./badflex.sh train                              # Train 2.58 MiB SIREN formula (8-GCD DDP)
./badflex.sh demo3 --w 1920 --h 1080 --bench 60 # Full HD 1080p @ 71.5 FPS (~400 TFLOP/s!)
./badflex.sh verify                             # Audit .hsaco descriptors (0 B Scratch/LDS)
```

---

## Three Hardware Proofs

| Demo | Folder | Mechanism | Verified Results (`4× MI250`) |
| :--- | :--- | :--- | :--- |
| **1. Pure Registers** | `demo1_registers/` | `512×384` 2-bit video (6,573 frames) + `48 kHz` 16-bit PCM audio packed into `v0..v205` (ArchVGPR) + `a0..a205` (AccVGPR) via `v_alignbit_b32`; staging buffer zeroed & freed before frame 0 | **0 B VRAM / LDS / Scratch** · **334.75 MiB** in registers · **1,555.4 FPS** uncapped · **0 / 1.29B** pixel errors (`SHA-256` verified) |
| **2. 832-CU Side-Channel** | `demo2_sidechannel/` | LDS pigeonhole lock (`36 KiB` TX + `24 KiB` RX = `60 ≤ 64 KiB`) pins 1 TX + 1 RX onto every physical CU; RX reconstructs `32×26` pixels strictly from `100 MHz s_memrealtime` contention | **0 B shared memory** · **1.83×** slowdown (`29.67` vs `54.23 µs`) · **1,712.9 FPS** (`1.42 Mbps`) · **99.941%** accuracy |
| **3. Formula $f(x,y,t)$** | `demo3_siren_formula/` | Entire 3:39 clip encoded into one 2.58 MiB FP16 SIREN (64 Fourier features → 6×512 `sin` → `sigmoid`) with register-to-register `v_mfma_f32_16x16x16f16` `B==D` chaining + 1-cycle `v_fract_f32`/`v_sin_f32` | **2.58 MiB** (`7.2×` smaller than MP4) · **0 B LDS / Scratch** · **406.7 TFLOP/s** · **71.5 FPS @ 1080p** · **17.8 FPS @ 4K** · **99.39%** accuracy |

---

## Repository Layout

```text
badflex/
├── Makefile                    # make all | demo1 | demo2 | demo3 | tools | regen | verify | clean
├── badflex.sh                  # Unified check / build / pack / train / run CLI
├── demo1_registers/            # Pure VGPR + AccVGPR shift-register video + 48 kHz PCM audio
│   ├── gen_asm.py              # Emits badapple_gfx90a.s (2,738 lines of gfx90a ASM)
│   ├── badapple_gfx90a.s       # Pre-generated AMDGCN assembly
│   ├── badflex_hsa.c           # Raw HSA AQL queue launcher (0 HIP)
│   ├── pack_badapple.py        # Packs source MP4 -> build/badapple_regs.bin (334.75 MiB)
│   ├── pack_compact.py         # Compact XZ bit-plane packer
│   └── unpack_regs.c           # Fast C unpacker (<0.4 s)
├── demo2_sidechannel/          # 832-CU hardware contention side-channel (0 B shared memory)
│   ├── cu_tx_gfx90a.s          # 36 KiB LDS transmitter (1 TX per CU)
│   ├── cu_rx_gfx90a.s          # 24 KiB LDS independent receiver + 100 MHz s_memrealtime probe
│   ├── cu_sidechannel_hsa.c    # 16-queue HSA launcher (2 disjoint queues per GCD)
│   └── pack_cu832.py           # Packs source MP4 -> build/badapple_32x26.bin
├── demo3_siren_formula/        # Continuous analytical formula f(x, y, t) -> [0, 1]
│   ├── train_siren.py          # 8-GCD DDP PyTorch trainer -> build/siren_weights.bin (2.58 MiB)
│   ├── gen_siren_asm.py        # Emits siren_mfma_gfx90a.s (5,603 lines of MFMA ASM)
│   ├── siren_mfma_gfx90a.s     # Pre-generated B==D register-chained MFMA + v_sin_f32 ASM
│   └── siren_hsa.c             # Raw HSA evaluator (512x384, 1080p, 4K, live TUI & bench)
└── tools/                      # Bit-exact silicon dump verifiers & proof video renderers
    ├── verify_dump.c
    ├── verify_dump.py
    └── build_demo{1,2,3}_mp4.py
```

## License

[MIT](LICENSE) — © 2026 [SybilaRnD](https://github.com/SybilaRnD) · [sybila.is](https://sybila.is)
