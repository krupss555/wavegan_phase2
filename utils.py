"""
utils.py – Visualisation and checkpoint helpers for Sentinel-3 SRAL WaveGAN.

STFT spectrogram
  window 32, hop 8  (suitable for 128-sample signals)
  Saves one real vs. fake comparison PNG per epoch.
  Now single-channel: one line chart + one spectrogram panel each.

Checkpointing
  Saves G, D, Conditioner state-dicts + optimiser states + metadata.
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# STFT visualisation
# ──────────────────────────────────────────────────────────────────────────────

def _stft_power(signal_np, win=32, hop=8):
    """
    Compute STFT magnitude² on a 1-D real-valued signal.
    Returns 2-D array (freq_bins, time_frames).
    """
    window = np.hanning(win)
    frames = []
    for start in range(0, len(signal_np) - win + 1, hop):
        frame = signal_np[start: start + win] * window
        spectrum = np.fft.rfft(frame)
        frames.append(np.abs(spectrum) ** 2)
    return np.array(frames).T   # (freq_bins, time_frames)


def save_spectrogram_comparison(real_wfm, fake_wfm, epoch: int, out_dir: str,
                                 surf_label: str = ""):
    """
    Plot time-domain overlay and STFT spectrograms for one real and one fake
    power waveform.

    Parameters
    ----------
    real_wfm  : torch.Tensor or np.ndarray  shape (1, 128) or (128,)
    fake_wfm  : torch.Tensor or np.ndarray  shape (1, 128) or (128,)
    epoch     : current epoch number (used in filename)
    out_dir   : directory where the PNG is saved
    surf_label: optional string for the plot title (e.g. surface type)
    """
    os.makedirs(out_dir, exist_ok=True)

    def _to_np_1d(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.squeeze(x)   # (128,)

    real_np = _to_np_1d(real_wfm)
    fake_np = _to_np_1d(fake_wfm)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    title_suffix = f" | {surf_label}" if surf_label else ""
    fig.suptitle(f"Epoch {epoch} – Sentinel-3 SRAL Waveform Comparison{title_suffix}",
                 fontsize=14)

    time_axis = np.arange(128)

    # ── Left: Time-domain overlay ────────────────────────────────────────
    axes[0].plot(time_axis, real_np, label="Real",  color="steelblue",
                 linewidth=1.8, alpha=0.9)
    axes[0].plot(time_axis, fake_np, label="Fake",  color="tomato",
                 linewidth=1.8, linestyle="--", alpha=0.9)
    axes[0].set_title("Power Waveform: Time Domain (normalised)")
    axes[0].set_xlabel("Range Gate (sample)")
    axes[0].set_ylabel("Normalised log1p Power")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].set_ylim(-1.1, 1.1)

    # ── Right: STFT spectrogram comparison (Real top, Fake bottom) ───────
    real_spec = _stft_power(real_np)
    fake_spec = _stft_power(fake_np)

    # Stack vertically in one axes using imshow on combined array
    combined = np.concatenate([real_spec, fake_spec], axis=0)
    im = axes[1].imshow(
        10 * np.log10(combined + 1e-8),
        aspect="auto", origin="lower", cmap="viridis", interpolation="bicubic"
    )
    n_freq = real_spec.shape[0]
    axes[1].axhline(y=n_freq - 0.5, color="white", linewidth=1.5, linestyle="--")
    axes[1].set_title("STFT Power Spectrum (top=Real, bottom=Fake)")
    axes[1].set_xlabel("Time Frame")
    axes[1].set_ylabel("Frequency Bin")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Power (dB)")

    # annotate
    axes[1].text(0.02, 0.97, "Real", transform=axes[1].transAxes,
                 color="white", fontsize=9, va="top",
                 bbox=dict(boxstyle="round,pad=0.2", fc="steelblue", alpha=0.7))
    axes[1].text(0.02, 0.52, "Fake", transform=axes[1].transAxes,
                 color="white", fontsize=9, va="top",
                 bbox=dict(boxstyle="round,pad=0.2", fc="tomato", alpha=0.7))

    plt.tight_layout()
    save_path = os.path.join(out_dir, f"epoch_{epoch:04d}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    # ── Signal statistics ─────────────────────────────────────────────────
    def _stats(sig, name):
        spec = _stft_power(sig)
        snr  = 10 * np.log10(spec.max() / (np.percentile(spec, 10) + 1e-12))
        print(f"  [{name}]  mean={sig.mean():.4f}  "
              f"max={sig.max():.4f}  min={sig.min():.4f}  SNR≈{snr:.1f}dB")

    print(f"[Vis] Epoch {epoch:04d} → {save_path}")
    _stats(real_np, "Real")
    _stats(fake_np, "Fake")


# ──────────────────────────────────────────────────────────────────────────────
# Checkpointing
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(out_dir, epoch, step, G, D, conditioner, G_opt, D_opt,
                    norm_stats: dict = None):
    """Save a full training checkpoint (includes norm_stats if provided)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"ckpt_epoch_{epoch:04d}.pt")
    payload = {
        "epoch":       epoch,
        "step":        step,
        "G_state":     G.state_dict(),
        "D_state":     D.state_dict(),
        "cond_state":  conditioner.state_dict(),
        "G_opt_state": G_opt.state_dict(),
        "D_opt_state": D_opt.state_dict(),
    }
    if norm_stats is not None:
        payload["norm_stats"] = norm_stats
    torch.save(payload, path)
    print(f"[Ckpt] Saved → {path}")
    return path


def load_checkpoint(path, G, D, conditioner, G_opt, D_opt, device="cpu"):
    """Restore a checkpoint.  Returns (epoch, step, norm_stats_or_None)."""
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt["G_state"])
    D.load_state_dict(ckpt["D_state"])
    conditioner.load_state_dict(ckpt["cond_state"])
    G_opt.load_state_dict(ckpt["G_opt_state"])
    D_opt.load_state_dict(ckpt["D_opt_state"])
    norm_stats = ckpt.get("norm_stats", None)
    print(f"[Ckpt] Loaded epoch {ckpt['epoch']}, step {ckpt['step']} from {path}")
    return ckpt["epoch"], ckpt["step"], norm_stats
