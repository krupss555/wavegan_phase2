# ── Fresh training (no pretrained weights) ─────────────────────────────────
nohup python3 train.py \
    --nc_path    data/sral_s3_level1b_2023/measurement.nc \
    --out_dir    ./runs/sentinel_gan \
    --epochs     200 \
    --batch      128 \
    --latent     100 \
    --emb_dim    32 \
    --n_critic   5 \
    --lr         1e-4 \
    --gp_lambda  10 \
    --num_workers 4 \
> logs/sentinel_gan.log 2>&1 &

# ── With DeepRadar partial weight transfer (recommended) ───────────────────
# Replace <CKPT> with your best DeepRadar checkpoint, e.g.:
#   ./runs/phase1/checkpoints/ckpt_epoch_0199.pt
nohup python3 train_phase2.py \
    --nc_path    data/sral_s3_level1b_2023/measurement.nc \
    --out_dir    ./runs/phase2 \
    --epochs     200 \
    --batch      128 \
    --latent     100 \
    --emb_dim    32 \
    --n_critic   5 \
    --lr         1e-4 \
    --gp_lambda  10 \
    --num_workers 4 \
    --pretrained ./runs/phase1/checkpoints/phase2_start_fixed.pt \
> logs/phase2_v2.log 2>&1 &

# ── Resume a Sentinel GAN run ───────────────────────────────────────────────
nohup python3 train.py \
    --nc_path    data/sral_s3_level1b_2023/measurement.nc \
    --out_dir    ./runs/sentinel_gan \
    --epochs     200 \
    --batch      128 \
    --latent     100 \
    --emb_dim    32 \
    --n_critic   5 \
    --lr         1e-4 \
    --gp_lambda  10 \
    --num_workers 4 \
    --resume     ./runs/sentinel_gan/checkpoints/ckpt_epoch_0050.pt \
> logs/sentinel_gan_resume.log 2>&1 &
