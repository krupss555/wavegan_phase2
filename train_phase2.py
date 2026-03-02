"""
train.py – WaveGAN training on Sentinel-3 SRAL Level-1B altimeter data.

WGAN-GP training:
  • 5 discriminator updates per generator update
  • gradient penalty λ = 10
  • Adam  lr=1e-4, β=(0.5, 0.9)

Conditioning  : SentinelConditioner(surf_type, range_norm, range_rate_norm)
Logging       : every 100 iterations  (epoch | batch | G_loss | D_loss)
Checkpoint    : every epoch  →  <out_dir>/checkpoints/
Vis           : every epoch  →  <out_dir>/vis/  (waveform + STFT PNG)
Norm stats    : saved once to <out_dir>/norm_stats.json

Run:
───────────────────────────────────────────────────────────────────────────────
python train.py \
    --nc_path   data/sral_s3_level1b_2023/measurement.nc \
    --out_dir   ./runs/sentinel_gan \
    --epochs    200 \
    --batch     128 \
    --latent    100 \
    --emb_dim   32 \
    --n_critic  5 \
    --lr        1e-4 \
    --gp_lambda 10 \
    --num_workers 4
───────────────────────────────────────────────────────────────────────────────
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from model   import Generator, Discriminator, SentinelConditioner
from dataset import SentinelDataset
from utils   import save_checkpoint, load_checkpoint, save_spectrogram_comparison


# ──────────────────────────────────────────────────────────────────────────────
# WGAN-GP gradient penalty
# ──────────────────────────────────────────────────────────────────────────────

def gradient_penalty(D, real, fake, cond_emb_detached, device, lam=10.0):
    """WGAN-GP: penalise wrt the interpolated waveform only."""
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, device=device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    d_interp = D(interp, cond_emb_detached)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]   # (B, 1, 128)

    grads = grads.view(B, -1)
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return lam * gp


# ──────────────────────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    ckpt_dir  = os.path.join(args.out_dir, "checkpoints")
    vis_dir   = os.path.join(args.out_dir, "vis")
    stats_path = os.path.join(args.out_dir, "norm_stats.json")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir,  exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────────────
    train_ds = SentinelDataset(
        args.nc_path, split="train",
        val_frac=0.10, test_frac=0.10,
        stats_path=stats_path,
    )
    norm_stats = train_ds.norm_stats

    val_ds = SentinelDataset(
        args.nc_path, split="val",
        val_frac=0.10, test_frac=0.10,
        norm_stats=norm_stats,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # ── Models ────────────────────────────────────────────────────────────
    G           = Generator(latent_dim=args.latent, emb_dim=args.emb_dim).to(device)
    D           = Discriminator(emb_dim=args.emb_dim, phaseshuffle_rad=2).to(device)
    conditioner = SentinelConditioner(num_surf_types=3, emb_dim=args.emb_dim).to(device)

    # ── Optimisers ────────────────────────────────────────────────────────
    G_opt = torch.optim.Adam(
        list(G.parameters()) + list(conditioner.parameters()),
        lr=args.lr, betas=(0.5, 0.9),
    )
    D_opt = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.9))

    # ── Optional weight transfer from DeepRadar checkpoint ───────────────
    if args.pretrained:
        _transfer_deepradar_weights(args.pretrained, G, D, device)

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch = 0
    global_step  = 0
    if args.resume:
        start_epoch, global_step, _ = load_checkpoint(
            args.resume, G, D, conditioner, G_opt, D_opt, device=str(device)
        )
        start_epoch += 1

    # ── Surface type names for vis labels ────────────────────────────────
    surf_names = {0: "Ocean", 1: "Ice", 2: "Land"}

    # ── Training ──────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        G.train(); D.train(); conditioner.train()

        d_loss_acc = g_loss_acc = 0.0
        batch_count = 0
        vis_real = vis_surf = None

        for batch_idx, (real_sig, surf, rng, rr) in enumerate(train_loader):
            real_sig = real_sig.to(device)   # (B, 1, 128)
            surf     = surf.to(device)       # (B,)
            rng      = rng.to(device)        # (B,)
            rr       = rr.to(device)         # (B,)

            # ── D update ─────────────────────────────────────────────────
            for _ in range(args.n_critic):
                D_opt.zero_grad()

                cond_emb = conditioner(surf, rng, rr).detach()

                z = torch.randn(args.batch, args.latent, device=device)
                with torch.no_grad():
                    fake_sig = G(z, cond_emb)

                d_real = D(real_sig, cond_emb)
                d_fake = D(fake_sig.detach(), cond_emb)
                gp     = gradient_penalty(D, real_sig, fake_sig.detach(),
                                          cond_emb, device, lam=args.gp_lambda)

                d_loss = d_fake.mean() - d_real.mean() + gp
                d_loss.backward()
                D_opt.step()

            d_loss_acc += d_loss.item()

            # ── G update ──────────────────────────────────────────────────
            G_opt.zero_grad()
            cond_emb_g = conditioner(surf, rng, rr)
            z          = torch.randn(args.batch, args.latent, device=device)
            fake_sig_g = G(z, cond_emb_g)
            g_loss     = -D(fake_sig_g, cond_emb_g.detach()).mean()
            g_loss.backward()
            G_opt.step()

            g_loss_acc  += g_loss.item()
            global_step += 1
            batch_count += 1

            if global_step % 100 == 0:
                avg_d = d_loss_acc / batch_count
                avg_g = g_loss_acc / batch_count
                print(
                    f"Epoch {epoch:04d} | "
                    f"Batch {batch_idx + 1:05d}/{len(train_loader)} | "
                    f"G_loss {avg_g:+.4f} | "
                    f"D_loss {avg_d:+.4f} | "
                    f"step {global_step}"
                )
                d_loss_acc = g_loss_acc = 0.0
                batch_count = 0

            if vis_real is None:
                vis_real = real_sig[0].detach()
                vis_surf = int(surf[0].item())

        # ── End-of-epoch visualisation ────────────────────────────────────
        G.eval()
        with torch.no_grad():
            # Use surf=0 (Ocean), range=0, rr=0 (all at normalised mean)
            vis_s  = torch.zeros(1, dtype=torch.long,    device=device)
            vis_rng = torch.zeros(1, dtype=torch.float32, device=device)
            vis_rr  = torch.zeros(1, dtype=torch.float32, device=device)
            vis_cond = conditioner(vis_s, vis_rng, vis_rr)
            vis_z    = torch.randn(1, args.latent, device=device)
            vis_fake = G(vis_z, vis_cond)[0].detach()   # (1, 128)

        save_spectrogram_comparison(
            real_wfm=vis_real,
            fake_wfm=vis_fake,
            epoch=epoch,
            out_dir=vis_dir,
            surf_label=surf_names.get(vis_surf, ""),
        )

        # ── Checkpoint ───────────────────────────────────────────────────
        save_checkpoint(
            ckpt_dir, epoch, global_step,
            G, D, conditioner, G_opt, D_opt,
            norm_stats=norm_stats,
        )

        # ── Validation ───────────────────────────────────────────────────
        G.eval(); D.eval(); conditioner.eval()
        val_d_losses = []
        with torch.no_grad():
            for real_v, surf_v, rng_v, rr_v in val_loader:
                real_v = real_v.to(device)
                surf_v = surf_v.to(device)
                rng_v  = rng_v.to(device)
                rr_v   = rr_v.to(device)
                cond_v = conditioner(surf_v, rng_v, rr_v)
                z_v    = torch.randn(args.batch, args.latent, device=device)
                fake_v = G(z_v, cond_v)
                val_d_losses.append(
                    D(fake_v, cond_v).mean().item() - D(real_v, cond_v).mean().item()
                )
        print(f"[Val] Epoch {epoch:04d} | "
              f"Wasserstein estimate {float(np.mean(val_d_losses)):+.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Optional: partial weight transfer from DeepRadar checkpoint
# ──────────────────────────────────────────────────────────────────────────────

def _transfer_deepradar_weights(ckpt_path: str, G, D, device):
    """
    Transfer compatible layer weights from a DeepRadar (IQ, 2-channel) checkpoint.

    Compatible layers
    ─────────────────
    Generator : fc, upconv0, upconv1   (upconv2 shape differs: 64→2 vs 64→1)
    Discriminator: conv1, conv2, fc    (conv0 shape differs: 3→64 vs 2→64)

    All incompatible layers are initialised from scratch (PyTorch default).
    """
    print(f"[Transfer] Loading DeepRadar weights from {ckpt_path} …")
    ckpt = torch.load(ckpt_path, map_location=device)

    # ── Generator ────────────────────────────────────────────────────────
    old_G = ckpt["G_state"]
    new_G = G.state_dict()
    compatible_G = ["fc.weight", "fc.bias",
                    "upconv0.weight", "upconv0.bias",
                    "upconv1.weight", "upconv1.bias"]
    transferred_G = 0
    for k in compatible_G:
        if k in old_G and old_G[k].shape == new_G[k].shape:
            new_G[k] = old_G[k]
            transferred_G += 1
    G.load_state_dict(new_G)
    print(f"[Transfer] Generator: {transferred_G}/{len(compatible_G)} layers transferred")

    # ── Discriminator ────────────────────────────────────────────────────
    old_D = ckpt["D_state"]
    new_D = D.state_dict()
    compatible_D = ["conv1.weight", "conv1.bias",
                    "conv2.weight", "conv2.bias",
                    "fc.weight",    "fc.bias"]
    transferred_D = 0
    for k in compatible_D:
        if k in old_D and old_D[k].shape == new_D[k].shape:
            new_D[k] = old_D[k]
            transferred_D += 1
    D.load_state_dict(new_D)
    print(f"[Transfer] Discriminator: {transferred_D}/{len(compatible_D)} layers transferred")
    print("[Transfer] Conditioner initialised from scratch (different architecture)")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="WaveGAN training on Sentinel-3 SRAL Level-1B"
    )
    p.add_argument("--nc_path",     type=str, required=True,
                   help="Path to measurement.nc")
    p.add_argument("--out_dir",     type=str, default="./runs/sentinel_gan")
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--batch",       type=int,   default=128)
    p.add_argument("--latent",      type=int,   default=100)
    p.add_argument("--emb_dim",     type=int,   default=32)
    p.add_argument("--n_critic",    type=int,   default=5)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--gp_lambda",   type=float, default=10.0)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--resume",      type=str,   default="",
                   help="Sentinel GAN checkpoint to resume from")
    p.add_argument("--pretrained",  type=str,   default="",
                   help="DeepRadar Phase-1 checkpoint for partial weight transfer")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("=" * 70)
    print("WaveGAN – Sentinel-3 SRAL Level-1B training")
    print("=" * 70)
    for k, v in vars(args).items():
        print(f"  {k:20s}: {v}")
    print("=" * 70)
    train(args)
