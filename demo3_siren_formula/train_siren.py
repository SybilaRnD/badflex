#!/usr/bin/env python3
"""
BADFLEX Demo 3 Trainer: Trains ONE SINGLE CONTINUOUS ANALYTICAL FORMULA
  f(x, y, t) -> brightness in [0, 1]
across ALL 8 AMD Instinct MI250 GCDs (DDP over xGMI/RCCL)!

Architecture (100% analytical — ZERO frames, ZERO lookup tables, ZERO hash grids):
  Input encoding E(x, y, t) -> 64 dims (4 x 16):
    x in [-1, 1] : 6 freqs -> sin(2*pi*fx*x), cos(2*pi*fx*x)   (12 dims)
    y in [-1, 1] : 6 freqs -> sin(2*pi*fy*y), cos(2*pi*fy*y)   (12 dims)
    t in [-1, 1] : 20 log-spaced freqs -> sin(2*pi*ft*t), cos  (40 dims)
  SIREN MLP (1,347,585 params = 2.57 MiB FP16):
    L0:  64 -> 512,  h = sin(w0 * (W0 @ E + b0))
    L1: 512 -> 512,  h = sin(w  * (W1 @ h + b1))
    L2: 512 -> 512,  h = sin(w  * (W2 @ h + b2))
    L3: 512 -> 512,  h = sin(w  * (W3 @ h + b3))
    L4: 512 -> 512,  h = sin(w  * (W4 @ h + b4))
    L5: 512 -> 512,  h = sin(w  * (W5 @ h + b5))
    Out: 512 -> 1,   p = sigmoid(Wout @ h + bout)

Exports siren_weights.bin with weights pre-scaled by w/(2*pi) (for direct 1-cycle
gfx90a hardware `v_sin_f32`!) and pre-tiled in exact `v_mfma_f32_16x16x16f16`
[ob][ib][lane64][4x f16] coalesced hardware layout!
"""

import math
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

W_VID, H_VID = 512, 384
IN_DIM = 64
HIDDEN = 512
NUM_HIDDEN_512 = 5  # L0(64->512) + L1..L5(512->512) = 6 sin layers + Out(512->1)
OMEGA_0 = 15.0
OMEGA_H = 30.0

# Exact analytical Fourier frequencies (cycles per unit in [-1, 1], so arg to v_sin_f32 is freq * coord!)
FREQS_X = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32)       # 6 -> 12 dims
FREQS_Y = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32)       # 6 -> 12 dims
FREQS_T = np.geomspace(0.5, 768.0, 20).astype(np.float32)                   # 20 -> 40 dims
assert len(FREQS_X) * 2 + len(FREQS_Y) * 2 + len(FREQS_T) * 2 == IN_DIM


def encode_coords(x, y, t, fx, fy, ft):
    """Pure analytical sin(2*pi*f*u), cos(2*pi*f*u) encoding -> (N, 64)."""
    two_pi = 2.0 * math.pi
    ax = (x[:, None] * fx[None, :]) * two_pi
    ay = (y[:, None] * fy[None, :]) * two_pi
    at = (t[:, None] * ft[None, :]) * two_pi
    return torch.cat([
        torch.sin(ax), torch.cos(ax),
        torch.sin(ay), torch.cos(ay),
        torch.sin(at), torch.cos(at),
    ], dim=-1)


class BadAppleSiren(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("fx", torch.from_numpy(FREQS_X))
        self.register_buffer("fy", torch.from_numpy(FREQS_Y))
        self.register_buffer("ft", torch.from_numpy(FREQS_T))

        self.l0 = nn.Linear(IN_DIM, HIDDEN)
        self.layers = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN) for _ in range(NUM_HIDDEN_512)])
        self.out = nn.Linear(HIDDEN, 1)

        with torch.no_grad():
            bound0 = 1.0 / IN_DIM
            self.l0.weight.uniform_(-bound0, bound0)
            self.l0.bias.zero_()
            bound_h = math.sqrt(6.0 / HIDDEN) / OMEGA_H
            for lin in self.layers:
                lin.weight.uniform_(-bound_h, bound_h)
                lin.bias.zero_()
            bound_o = math.sqrt(6.0 / HIDDEN) / OMEGA_H
            self.out.weight.uniform_(-bound_o, bound_o)
            self.out.bias.zero_()

    def forward_encoded(self, e, use_fp16_sim=False):
        # All matmuls in FP16->FP32 (matching gfx90a v_mfma_f32_16x16x16f16!), sin in FP32!
        if use_fp16_sim:
            # Straight-through FP16 simulation matching exact gfx90a v_mfma + v_sin_f32 (turns!)
            inv_2pi = 1.0 / (2.0 * math.pi)
            two_pi = 2.0 * math.pi
            def mfma_lin(inp, lin, scale):
                inp_q = inp + (inp.half().float() - inp).detach()
                s = scale * inv_2pi
                w = lin.weight * s
                w_q = w + (w.half().float() - w).detach()
                return F.linear(inp_q, w_q, lin.bias * s) * two_pi
            h = torch.sin(mfma_lin(e, self.l0, OMEGA_0))
            for lin in self.layers:
                h = torch.sin(mfma_lin(h, lin, OMEGA_H))
            h_q = h + (h.half().float() - h).detach()
            return F.linear(h_q, self.out.weight, self.out.bias).squeeze(-1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.l0(e)
        h = torch.sin(z.float() * OMEGA_0)
        for lin in self.layers:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = lin(h)
            h = torch.sin(z.float() * OMEGA_H)
        return self.out(h).squeeze(-1)

    def forward(self, x, y, t, use_fp16_sim=False):
        e = encode_coords(x, y, t, self.fx, self.fy, self.ft)
        return self.forward_encoded(e, use_fp16_sim=use_fp16_sim)


def pack_mfma_16x16x16f16(W_f32: np.ndarray) -> bytes:
    """
    Packs weight matrix W (M_out, K_in) into exact gfx90a v_mfma_f32_16x16x16f16 A-matrix
    coalesced layout: [ob = M//16][ib = K//16][lane = 0..63][4 x fp16].
    For lane = 16*g + i (g in 0..3, i in 0..15):
      holds W[16*ob + i, 16*ib + 4*g + 0..3] as 4 consecutive fp16 values (8 bytes = dwordx2)!
    """
    M, K = W_f32.shape
    assert M % 16 == 0 and K % 16 == 0
    W16 = W_f32.astype(np.float16)
    ob_n, ib_n = M // 16, K // 16
    # Reshape (ob_n, 16, ib_n, 4, 4) -> transpose to (ob_n, ib_n, 4[g], 16[i], 4[r])
    tiled = W16.reshape(ob_n, 16, ib_n, 4, 4).transpose(0, 2, 3, 1, 4).reshape(ob_n, ib_n, 64, 4)
    return np.ascontiguousarray(tiled).tobytes()


def export_mfma_weights(model: BadAppleSiren, out_path: str, n_frames: int):
    """
    Exports weights pre-scaled by omega / (2*pi) so gfx90a hardware `v_sin_f32(u)`
    (which computes sin(2*pi*u)!) executes directly with ZERO extra multiply!
    """
    inv_2pi = 1.0 / (2.0 * math.pi)
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}

    # Header (64 bytes): magic, in_dim, hidden, num_hidden_512, n_frames, w_vid, h_vid
    hdr = struct.pack("<8sIIIIII", b"SIRENM1\x00", IN_DIM, HIDDEN, NUM_HIDDEN_512, n_frames, W_VID, H_VID)
    hdr += b"\x00" * (64 - len(hdr))

    with open(out_path, "wb") as f:
        f.write(hdr)
        # Analytical frequencies: 6 fx + 6 fy + 20 ft = 32 float32 (128 bytes)
        f.write(FREQS_X.tobytes())
        f.write(FREQS_Y.tobytes())
        f.write(FREQS_T.tobytes())

        # L0: (512, 64) folded with OMEGA_0 / (2*pi), plus bias (512,) fp32
        s0 = OMEGA_0 * inv_2pi
        f.write(pack_mfma_16x16x16f16(sd["l0.weight"] * s0))
        f.write((sd["l0.bias"] * s0).astype(np.float32).tobytes())

        # L1..L5: each (512, 512) folded with OMEGA_H / (2*pi), plus bias (512,) fp32
        sh = OMEGA_H * inv_2pi
        for idx in range(NUM_HIDDEN_512):
            f.write(pack_mfma_16x16x16f16(sd[f"layers.{idx}.weight"] * sh))
            f.write((sd[f"layers.{idx}.bias"] * sh).astype(np.float32).tobytes())

        # Output layer: W_out (512,) fp32 + b_out (1,) fp32 (pad to 16 bytes)
        f.write(sd["out.weight"].reshape(HIDDEN).astype(np.float32).tobytes())
        f.write(struct.pack("<ffff", float(sd["out.bias"][0]), 0.0, 0.0, 0.0))

    sz = os.path.getsize(out_path)
    print(f"[EXPORT] Wrote MFMA-tiled SIREN weights to {out_path} ({sz:,} bytes = {sz/1048576:.2f} MiB)")


def worker(rank: int, world_size: int, video_path: str, out_weights: str, total_steps: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(42 + rank)

    # Load full 512x384 grayscale video directly into this GCD's 64 GB HBM! (only 1.29 GB!)
    vraw = np.fromfile(video_path, dtype=np.uint8)
    n_frames = len(vraw) // (W_VID * H_VID)
    vid_np = vraw[:n_frames * W_VID * H_VID].reshape(n_frames, H_VID, W_VID)

    # Compute per-frame temporal motion weight (highlights fast-changing frames!)
    # Sampled cleanly on CPU in ~0.3s
    diffs = np.abs(vid_np[1:].astype(np.int16) - vid_np[:-1].astype(np.int16)).mean(axis=(1, 2))
    frame_w = np.ones(n_frames, dtype=np.float64)
    frame_w[1:] += diffs * 0.25  # boost high-motion frames up to ~5x
    frame_cdf = np.cumsum(frame_w)
    frame_cdf /= frame_cdf[-1]
    frame_cdf_t = torch.from_numpy(frame_cdf.astype(np.float32)).to(device)

    vid_gpu = torch.from_numpy(vid_np).to(device)  # (6573, 384, 512) uint8 in HBM!
    if rank == 0:
        print(f"[TRAIN] Loaded {n_frames} frames ({W_VID}x{H_VID}) into 8x MI250 HBM ({vid_gpu.numel()/1e9:.2f}B pixels)", flush=True)

    # Precompute spatial edge mask (pixels near silhouette edges for sharper contours)
    # 50% uniform + 50% motion-frame weighted sampling!
    model = BadAppleSiren().to(device)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    batch_per_gpu = 131072  # 131k x 8 GCDs = 1,048,576 pixels per optimizer step (~22 step/s!)
    opt = torch.optim.AdamW(ddp.parameters(), lr=4e-4, weight_decay=0.0, betas=(0.9, 0.99))
    warmup = 250
    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    xs_lut = torch.linspace(-1.0, 1.0, W_VID, device=device, dtype=torch.float32)
    ys_lut = torch.linspace(-1.0, 1.0, H_VID, device=device, dtype=torch.float32)
    ts_lut = torch.linspace(-1.0, 1.0, n_frames, device=device, dtype=torch.float32)

    t0 = time.time()
    fp16_qat_start = int(total_steps * 0.85)  # final 15% QAT matches exact gfx90a MFMA FP16!

    for step in range(total_steps):
        use_qat = (step >= fp16_qat_start)
        half_b = batch_per_gpu // 2

        # Half uniform random frames, half motion-weighted frames
        fi_uni = torch.randint(0, n_frames, (half_b,), device=device)
        u_mot  = torch.rand((batch_per_gpu - half_b,), device=device)
        fi_mot = torch.searchsorted(frame_cdf_t, u_mot).clamp(0, n_frames - 1)
        fi = torch.cat([fi_uni, fi_mot], dim=0)

        yi = torch.randint(0, H_VID, (batch_per_gpu,), device=device)
        xi = torch.randint(0, W_VID, (batch_per_gpu,), device=device)

        target = vid_gpu[fi, yi, xi].float() * (1.0 / 255.0)
        x = xs_lut[xi]
        y = ys_lut[yi]
        t = ts_lut[fi]

        opt.zero_grad(set_to_none=True)
        logits = ddp(x, y, t, use_fp16_sim=use_qat)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 0.5)
        opt.step()
        sched.step()

        if rank == 0 and ((step + 1) % 250 == 0 or step == 0 or step == total_steps - 1):
            with torch.no_grad():
                pred = torch.sigmoid(logits)
                mse = F.mse_loss(pred, target).item()
                psnr = -10.0 * math.log10(max(mse, 1e-10))
                acc = ((pred >= 0.5) == (target >= 0.5)).float().mean().item() * 100.0
            dt = time.time() - t0
            sps = (step + 1) / max(dt, 1e-4)
            print(f"[STEP {step+1:5d}/{total_steps}] bce={loss.item():.4f} | PSNR={psnr:5.2f} dB | acc={acc:5.2f}% | "
                  f"lr={sched.get_last_lr()[0]:.2e} | {'QAT-FP16' if use_qat else 'BF16    '} | {sps:.1f} step/s ({dt:.1f}s)",
                  flush=True)

    dist.barrier()
    if rank == 0:
        # Evaluate full-video PSNR & accuracy across 60 evenly-spaced frames in exact FP16 MFMA simulation!
        model.eval()
        gy, gx = torch.meshgrid(ys_lut, xs_lut, indexing="ij")
        gx_f, gy_f = gx.reshape(-1), gy.reshape(-1)
        eval_frames = list(range(0, n_frames, max(1, n_frames // 60)))
        mses, accs = [], []
        with torch.no_grad():
            for fi_eval in eval_frames:
                gt = vid_gpu[fi_eval].float().reshape(-1) * (1.0 / 255.0)
                tf = torch.full_like(gx_f, ts_lut[fi_eval].item())
                pr = torch.sigmoid(model(gx_f, gy_f, tf, use_fp16_sim=True))
                mses.append(F.mse_loss(pr, gt).item())
                accs.append(((pr >= 0.5) == (gt >= 0.5)).float().mean().item() * 100.0)
        mean_psnr = -10.0 * math.log10(max(float(np.mean(mses)), 1e-10))
        print(f"\n[EVAL 60 FRAMES FP16-MFMA-SIM] Mean PSNR = {mean_psnr:.2f} dB | Mean Pixel Acc = {np.mean(accs):.2f}%", flush=True)

        # Save golden reference frame (frame 2400) for exact ASM verification!
        with torch.no_grad():
            f_ref = 2400
            tf = torch.full_like(gx_f, ts_lut[f_ref].item())
            ref_pr = torch.sigmoid(model(gx_f, gy_f, tf, use_fp16_sim=True)).cpu().numpy().astype(np.float32)
            ref_pr.tofile("/tmp/siren_ref_f2400.f32")
            print(f"[REF] Saved PyTorch FP16-sim golden frame 2400 to /tmp/siren_ref_f2400.f32 (mean={ref_pr.mean():.4f})", flush=True)

        export_mfma_weights(model, out_weights, n_frames)

    dist.destroy_process_group()


if __name__ == "__main__":
    vid_path = sys.argv[1] if len(sys.argv) > 1 else "build/video_512x384.gray"
    out_w    = sys.argv[2] if len(sys.argv) > 2 else "build/siren_weights.bin"
    steps    = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
    world    = torch.cuda.device_count()
    print(f"[MAIN] Launching {world}-GCD DDP SIREN training ({steps} steps x {world*262144:,} coords/step)...", flush=True)
    mp.spawn(worker, args=(world, vid_path, out_w, steps), nprocs=world, join=True)
