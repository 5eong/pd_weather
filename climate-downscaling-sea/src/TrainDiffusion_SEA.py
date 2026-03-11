#!/usr/bin/env python3
"""
Step 8: Training script for SEA fine-tuning with masked loss.

Uses ClimateDatasetSEA with station mask for loss computation.
Only computes diffusion loss at pixels where mask == True.

Includes skill score metric comparing model to ERA5-Land baseline.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add ClimateDiffuse to path
CLIMATE_DIFFUSE_DIR = Path(__file__).parent.parent.parent / "ClimateDiffuse" / "src"
sys.path.insert(0, str(CLIMATE_DIFFUSE_DIR))
sys.path.insert(0, str(Path(__file__).parent))

from model_config import (
    N_CONDITION_CHANNELS,
    N_OUT_CHANNELS_FINETUNE,
    STATION_VARIABLES,
)
from ClimateDatasetSEA import ClimateDatasetSEA

# Import ClimateDiffuse Network
import Network


# =============================================================================
# EMA (Exponential Moving Average)
# =============================================================================
class EMA:
    """Exponential Moving Average of model parameters for stable evaluation."""

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {name: p.clone().detach()
                       for name, p in model.named_parameters() if p.requires_grad}

    def update(self, model):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and name in self.shadow:
                    self.shadow[name].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply(self, model):
        """Swap model params with EMA params. Call restore() after eval."""
        self.backup = {name: p.data.clone()
                       for name, p in model.named_parameters()
                       if p.requires_grad and name in self.shadow}
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                p.data.copy_(self.shadow[name])

    def restore(self, model):
        """Restore original model params after eval."""
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {name: p.clone() for name, p in self.shadow.items()}

    def load_state_dict(self, state_dict):
        self.shadow = {name: p.clone() for name, p in state_dict.items()}


# =============================================================================
# Sigma bucket boundaries for stratified loss logging
# =============================================================================
SIGMA_BUCKETS = [
    ('sigma<0.01', 0.0, 0.01),
    ('sigma_0.01-0.1', 0.01, 0.1),
    ('sigma_0.1-1', 0.1, 1.0),
    ('sigma_1-10', 1.0, 10.0),
    ('sigma>10', 10.0, float('inf')),
]


class EDMLossMasked:
    """
    EDM loss function with spatial masking and optional CFG dropout.

    Only computes loss at pixels where mask == True.
    This is critical for station-based fine-tuning where we only have
    observations at sparse station locations.
    """

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1.0, cfg_dropout=0.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.cfg_dropout = cfg_dropout

    def __call__(self, net, images, conditional_img, mask, labels=None):
        """
        Args:
            net: EDMPrecond model
            images: Target images (B, C, H, W)
            conditional_img: Condition images (B, C_cond, H, W)
            mask: Spatial mask (B, H, W) or (H, W), True at valid pixels
            labels: Optional class labels

        Returns:
            loss: Scalar loss value (mean over valid pixels only)
            sigma: (B, 1, 1, 1) noise levels used (for stratified logging)
        """
        B = images.shape[0]

        # Ensure mask has batch dimension
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).expand(B, -1, -1)

        # Sample noise level
        rnd_normal = torch.randn([B, 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        # Add noise to images
        n = torch.randn_like(images) * sigma
        noisy_images = images + n

        # CFG: randomly drop conditioning for some samples
        if self.cfg_dropout > 0 and conditional_img is not None:
            drop_mask = (torch.rand(B, 1, 1, 1, device=images.device) < self.cfg_dropout).float()
            conditional_img = conditional_img * (1.0 - drop_mask)

        # Model prediction
        D_yn = net(noisy_images, sigma, conditional_img, labels)

        # Compute per-pixel loss
        pixel_loss = weight * ((D_yn - images) ** 2)  # (B, C, H, W)

        # Expand mask to match channels: (B, H, W) -> (B, C, H, W)
        mask_expanded = mask.unsqueeze(1).expand_as(pixel_loss)

        # Also mask out NaN values in target
        valid_target = ~torch.isnan(images)
        combined_mask = mask_expanded & valid_target

        # Compute mean loss over valid pixels only
        if combined_mask.any():
            loss = pixel_loss[combined_mask].mean()
        else:
            # Fallback: no valid pixels (shouldn't happen in practice)
            loss = pixel_loss.mean()

        return loss, sigma


def compute_masked_rmse(pred, target, mask):
    """
    Compute RMSE at masked (station) pixels per variable.

    Args:
        pred: Predictions (B, C, H, W) or (C, H, W)
        target: Ground truth (B, C, H, W) or (C, H, W)
        mask: Station mask (B, H, W) or (H, W)

    Returns:
        per_var_rmse: RMSE per variable (C,)
        overall_rmse: Overall RMSE (scalar)
    """
    # Handle batch dimension
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)

    B, C, H, W = pred.shape

    per_var_rmse = []
    for c in range(C):
        # Extract values at station pixels
        pred_c = pred[:, c, :, :]  # (B, H, W)
        target_c = target[:, c, :, :]  # (B, H, W)

        # Mask: (B, H, W)
        pred_vals = pred_c[mask]
        target_vals = target_c[mask]

        # Filter out NaN in target
        valid = ~torch.isnan(target_vals)
        if valid.sum() > 0:
            mse = ((pred_vals[valid] - target_vals[valid]) ** 2).mean()
            rmse = torch.sqrt(mse)
            per_var_rmse.append(rmse.item())
        else:
            per_var_rmse.append(float('nan'))

    # Overall RMSE (average across variables with valid data)
    valid_rmse = [r for r in per_var_rmse if not np.isnan(r)]
    overall_rmse = np.mean(valid_rmse) if valid_rmse else float('nan')

    return np.array(per_var_rmse), overall_rmse


def compute_masked_mae(pred, target, mask):
    """
    Compute MAE at masked (station) pixels per variable.

    Args:
        pred: Predictions (B, C, H, W) or (C, H, W)
        target: Ground truth (B, C, H, W) or (C, H, W)
        mask: Station mask (B, H, W) or (H, W)

    Returns:
        per_var_mae: MAE per variable (C,)
        overall_mae: Overall MAE (scalar)
    """
    # Handle batch dimension
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)

    B, C, H, W = pred.shape

    per_var_mae = []
    for c in range(C):
        # Extract values at station pixels
        pred_c = pred[:, c, :, :]  # (B, H, W)
        target_c = target[:, c, :, :]  # (B, H, W)

        # Mask: (B, H, W)
        pred_vals = pred_c[mask]
        target_vals = target_c[mask]

        # Filter out NaN in target
        valid = ~torch.isnan(target_vals)
        if valid.sum() > 0:
            mae = torch.abs(pred_vals[valid] - target_vals[valid]).mean()
            per_var_mae.append(mae.item())
        else:
            per_var_mae.append(float('nan'))

    # Overall MAE (average across variables with valid data)
    valid_mae = [m for m in per_var_mae if not np.isnan(m)]
    overall_mae = np.mean(valid_mae) if valid_mae else float('nan')

    return np.array(per_var_mae), overall_mae


def compute_masked_crps(ensemble, target, mask):
    """
    Compute CRPS (Continuous Ranked Probability Score) at masked pixels per variable.
    Uses a fast vectorized implementation.

    CRPS measures the difference between the predicted CDF and the true CDF.
    Lower CRPS = better probabilistic forecast.

    Args:
        ensemble: Ensemble predictions (N_ensemble, C, H, W)
        target: Ground truth (C, H, W)
        mask: Station mask (H, W)

    Returns:
        per_var_crps: CRPS per variable (C,)
    """
    N, C, H, W = ensemble.shape

    per_var_crps = []
    for c in range(C):
        # Extract ensemble and target at channel c
        ens_c = ensemble[:, c, :, :]  # (N, H, W)
        target_c = target[c, :, :]  # (H, W)

        # Extract values at station pixels
        # ens_c: (N, H, W) -> (N, num_stations)
        ens_vals = ens_c[:, mask]  # (N, num_stations)
        target_vals = target_c[mask]  # (num_stations,)

        # Filter out NaN in target
        valid = ~torch.isnan(target_vals)
        if valid.sum() > 0:
            ens_valid = ens_vals[:, valid]  # (N, num_valid)
            target_valid = target_vals[valid]  # (num_valid,)

            # Compute CRPS for each station
            crps_values = []
            for i in range(ens_valid.shape[1]):
                # Ensemble for this station
                ens_station = ens_valid[:, i]  # (N,)
                target_station = target_valid[i]  # scalar

                # CRPS formula (simplified for computational efficiency):
                # CRPS = E[|X - y|] - 0.5 * E[|X - X'|]
                # where X, X' are independent samples from the forecast distribution
                # and y is the observation

                # Term 1: E[|X - y|]
                term1 = torch.abs(ens_station - target_station).mean()

                # Term 2: 0.5 * E[|X - X'|]
                # Compute all pairwise differences
                diff = torch.abs(ens_station.unsqueeze(0) - ens_station.unsqueeze(1))
                term2 = 0.5 * diff.mean()

                crps = term1 - term2
                crps_values.append(crps.item())

            per_var_crps.append(np.mean(crps_values))
        else:
            per_var_crps.append(float('nan'))

    return np.array(per_var_crps)


@torch.no_grad()
def edm_sampler(net, condition_img, num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
                device='cuda', generator=None, guidance_scale=1.0):
    """Simple EDM sampler with optional classifier-free guidance."""
    B = condition_img.shape[0]
    C_out = net.out_channels
    H, W = condition_img.shape[2], condition_img.shape[3]
    use_cfg = guidance_scale > 1.0

    step_indices = torch.arange(num_steps, device=device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps-1) *
               (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    x_next = torch.randn(B, C_out, H, W, device=device, generator=generator) * t_steps[0]

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        t_cur_batch = t_cur.expand(B)

        if use_cfg:
            denoised_cond = net(x_cur, t_cur_batch, condition_img, None)
            denoised_uncond = net(x_cur, t_cur_batch, torch.zeros_like(condition_img), None)
            denoised = denoised_uncond + guidance_scale * (denoised_cond - denoised_uncond)
        else:
            denoised = net(x_cur, t_cur_batch, condition_img, None)

        d_cur = (x_cur - denoised) / t_cur
        x_next = x_cur + (t_next - t_cur) * d_cur

    return x_next


def _cfg_denoise(net, x, t_batch, condition_img, guidance_scale):
    """Helper: apply classifier-free guidance to a denoising step."""
    if guidance_scale > 1.0:
        denoised_cond = net(x, t_batch, condition_img, None)
        denoised_uncond = net(x, t_batch, torch.zeros_like(condition_img), None)
        return denoised_uncond + guidance_scale * (denoised_cond - denoised_uncond)
    return net(x, t_batch, condition_img, None)


@torch.no_grad()
def edm_sampler_heun(net, condition_img, num_steps=18, sigma_min=0.002, sigma_max=80,
                     rho=7, device='cuda', generator=None, S_churn=0, S_min=0,
                     S_max=float('inf'), S_noise=1, guidance_scale=1.0):
    """2nd-order Heun sampler from Karras et al. (EDM) with optional CFG.

    Produces higher quality samples per step than Euler by using a corrector
    step. Roughly doubles NFE but significantly reduces discretization error.
    """
    B = condition_img.shape[0]
    C_out = net.out_channels
    H, W = condition_img.shape[2], condition_img.shape[3]

    step_indices = torch.arange(num_steps, device=device)
    t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps-1) *
               (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    x_next = torch.randn(B, C_out, H, W, device=device, generator=generator) * t_steps[0]

    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next

        # Optionally increase noise (stochastic sampler)
        gamma = min(S_churn / num_steps, 2**0.5 - 1) if S_min <= t_cur <= S_max else 0
        t_hat = t_cur + gamma * t_cur
        if gamma > 0:
            eps = torch.randn_like(x_cur) * S_noise
            x_cur = x_cur + (t_hat**2 - t_cur**2).sqrt() * eps

        # Euler step (with optional CFG)
        t_hat_batch = t_hat.expand(B) if gamma > 0 else t_cur.expand(B)
        denoised = _cfg_denoise(net, x_cur, t_hat_batch, condition_img, guidance_scale)
        d_cur = (x_cur - denoised) / (t_hat if gamma > 0 else t_cur)
        x_next = x_cur + (t_next - (t_hat if gamma > 0 else t_cur)) * d_cur

        # Heun correction (2nd order) — skip for last step
        if i < num_steps - 1 and t_next > 0:
            t_next_batch = t_next.expand(B)
            denoised_next = _cfg_denoise(net, x_next, t_next_batch, condition_img, guidance_scale)
            d_next = (x_next - denoised_next) / t_next
            d_avg = (d_cur + d_next) / 2
            x_next = x_cur + (t_next - (t_hat if gamma > 0 else t_cur)) * d_avg

    return x_next


@torch.no_grad()
def compute_skill_scores(model, val_loader, device, num_samples=20, diffusion_steps=18,
                         num_ensemble=10, sampler='euler', use_residual=False,
                         guidance_scale=1.0):
    """
    Compute skill scores comparing model predictions to ERA5-Land baseline.
    Uses ensemble predictions for MAE and CRPS metrics.

    Skill Score = Model_RMSE / Baseline_RMSE
    - < 1.0: Model improves over baseline
    - = 1.0: Model equals baseline
    - > 1.0: Model worse than baseline

    Args:
        model: Trained EDMPrecond model
        val_loader: DataLoader returning (coarse, target, mask)
        device: Device to use
        num_samples: Number of samples to evaluate
        diffusion_steps: Number of diffusion steps for sampling
        num_ensemble: Number of ensemble members for probabilistic metrics

    Returns:
        skill_scores: Per-variable skill scores dict (includes RMSE, MAE, CRPS)
        overall_skill: Overall skill score (RMSE-based)
        overall_model: Overall model RMSE
        overall_baseline: Overall baseline RMSE
    """
    model.eval()

    all_model_rmse = {var: [] for var in STATION_VARIABLES}
    all_baseline_rmse = {var: [] for var in STATION_VARIABLES}
    all_model_mae = {var: [] for var in STATION_VARIABLES}
    all_baseline_mae = {var: [] for var in STATION_VARIABLES}
    all_model_crps = {var: [] for var in STATION_VARIABLES}
    sample_counts = {var: 0 for var in STATION_VARIABLES}

    # Use fixed seed for reproducible eval across epochs
    eval_rng = torch.Generator(device=device)
    eval_rng.manual_seed(12345)

    # Total work units: each batch generates num_ensemble samples
    batch_size = val_loader.batch_size or 1
    n_batches = min((num_samples + batch_size - 1) // batch_size, len(val_loader))
    total_work = n_batches * num_ensemble

    sample_count = 0
    with tqdm(total=total_work, desc="Eval", unit="sample", leave=False) as eval_pbar:
        for batch_idx, (coarse, target, mask) in enumerate(val_loader):
            if sample_count >= num_samples:
                break

            coarse = coarse.to(device)
            target = target.to(device)
            mask = mask.to(device)

            B = coarse.shape[0]
            sample_count += B

            # Generate ensemble predictions via diffusion sampling (fixed seed)
            sample_fn = edm_sampler_heun if sampler == 'heun' else edm_sampler
            ensemble_preds = []
            for ens_idx in range(num_ensemble):
                pred = sample_fn(model, coarse, num_steps=diffusion_steps,
                                 device=device, generator=eval_rng,
                                 guidance_scale=guidance_scale)
                ensemble_preds.append(pred)
                eval_pbar.update(1)
                eval_pbar.set_postfix(batch=f"{batch_idx+1}/{n_batches}",
                                      ens=f"{ens_idx+1}/{num_ensemble}")
            ensemble_preds = torch.stack(ensemble_preds, dim=0)  # (num_ensemble, B, C, H, W)

            # ERA5-Land baseline: first 4 channels of coarse input
            # These correspond to tmax, tmin, prcp, vp
            n_vars = len(STATION_VARIABLES)
            baseline = coarse[:, :n_vars, :, :]

            # Residual mode: add baseline back to get final predictions
            if use_residual:
                ensemble_preds = ensemble_preds + baseline.unsqueeze(0)

            # Ensemble mean for deterministic metrics
            pred_mean = ensemble_preds.mean(dim=0)  # (B, C, H, W)

            # Compute metrics per variable
            for b in range(B):
                mask_b = mask[b] if mask.ndim == 3 else mask

                # Model RMSE (using ensemble mean)
                model_rmse_per_var, _ = compute_masked_rmse(
                    pred_mean[b], target[b], mask_b
                )

                # Model MAE (using ensemble mean)
                model_mae_per_var, _ = compute_masked_mae(
                    pred_mean[b], target[b], mask_b
                )

                # Baseline RMSE
                baseline_rmse_per_var, _ = compute_masked_rmse(
                    baseline[b], target[b], mask_b
                )

                # Baseline MAE
                baseline_mae_per_var, _ = compute_masked_mae(
                    baseline[b], target[b], mask_b
                )

                # Model CRPS (using full ensemble)
                model_crps_per_var = compute_masked_crps(
                    ensemble_preds[:, b], target[b], mask_b
                )

                for i, var in enumerate(STATION_VARIABLES):
                    if not np.isnan(model_rmse_per_var[i]):
                        all_model_rmse[var].append(model_rmse_per_var[i])
                        sample_counts[var] += 1
                    if not np.isnan(baseline_rmse_per_var[i]):
                        all_baseline_rmse[var].append(baseline_rmse_per_var[i])
                    if not np.isnan(model_mae_per_var[i]):
                        all_model_mae[var].append(model_mae_per_var[i])
                    if not np.isnan(baseline_mae_per_var[i]):
                        all_baseline_mae[var].append(baseline_mae_per_var[i])
                    if not np.isnan(model_crps_per_var[i]):
                        all_model_crps[var].append(model_crps_per_var[i])

    # Compute skill scores
    skill_scores = {}
    for var in STATION_VARIABLES:
        if all_model_rmse[var] and all_baseline_rmse[var]:
            model_rmse_mean = np.mean(all_model_rmse[var])
            baseline_rmse_mean = np.mean(all_baseline_rmse[var])
            model_mae_mean = np.mean(all_model_mae[var]) if all_model_mae[var] else float('nan')
            baseline_mae_mean = np.mean(all_baseline_mae[var]) if all_baseline_mae[var] else float('nan')
            model_crps_mean = np.mean(all_model_crps[var]) if all_model_crps[var] else float('nan')

            skill_scores[var] = {
                'model_rmse': model_rmse_mean,
                'baseline_rmse': baseline_rmse_mean,
                'skill_score_rmse': model_rmse_mean / baseline_rmse_mean if baseline_rmse_mean > 0 else float('nan'),
                'model_mae': model_mae_mean,
                'baseline_mae': baseline_mae_mean,
                'skill_score_mae': model_mae_mean / baseline_mae_mean if baseline_mae_mean > 0 else float('nan'),
                'model_crps': model_crps_mean,
                'n_samples': sample_counts[var],
            }
        else:
            skill_scores[var] = {
                'model_rmse': float('nan'),
                'baseline_rmse': float('nan'),
                'skill_score_rmse': float('nan'),
                'model_mae': float('nan'),
                'baseline_mae': float('nan'),
                'skill_score_mae': float('nan'),
                'model_crps': float('nan'),
                'n_samples': 0,
            }

    # Overall skill score (RMSE-based for compatibility)
    valid_model = [skill_scores[v]['model_rmse'] for v in STATION_VARIABLES
                   if not np.isnan(skill_scores[v]['model_rmse'])]
    valid_baseline = [skill_scores[v]['baseline_rmse'] for v in STATION_VARIABLES
                      if not np.isnan(skill_scores[v]['baseline_rmse'])]

    if valid_model and valid_baseline:
        overall_model = np.mean(valid_model)
        overall_baseline = np.mean(valid_baseline)
        overall_skill = overall_model / overall_baseline if overall_baseline > 0 else float('nan')
    else:
        overall_model = float('nan')
        overall_baseline = float('nan')
        overall_skill = float('nan')

    return skill_scores, overall_skill, overall_model, overall_baseline


def print_skill_scores(skill_scores, overall_skill, overall_model, overall_baseline, epoch):
    """Print formatted skill score report with all metrics in one table."""
    # Table width: 10 + 1+10 + 1+10 + 1+10 + 1+12 + 1+10 + 1+10 + 1+8 = 87
    sep_width = 87
    print(f"\n  {'='*sep_width}")
    print(f"  Skill Scores (Epoch {epoch}) - Ensemble Evaluation (Lower is Better)")
    print(f"  {'='*sep_width}")

    # Combined table header
    print(f"\n  {'Variable':<10} {'RMSE':>10} {'MAE':>10} {'CRPS':>10} {'Baseline':>12} {'Skill':>10} {'Status':>10} {'Samples':>8}")
    print(f"  {'-'*sep_width}")

    # Per-variable rows
    for var in STATION_VARIABLES:
        s = skill_scores[var]

        # Format RMSE
        model_r = f"{s['model_rmse']:.4f}" if not np.isnan(s['model_rmse']) else "N/A"

        # Format MAE
        model_m = f"{s['model_mae']:.4f}" if not np.isnan(s['model_mae']) else "N/A"

        # Format CRPS
        crps = f"{s['model_crps']:.4f}" if not np.isnan(s['model_crps']) else "N/A"

        # Format baseline (RMSE)
        base_r = f"{s['baseline_rmse']:.4f}" if not np.isnan(s['baseline_rmse']) else "N/A"

        # Format skill score (based on RMSE)
        skill = s['skill_score_rmse']
        if np.isnan(skill):
            skill_str = "N/A"
            status = ""
        else:
            skill_str = f"{skill:.3f}"
            if skill < 1.0:
                status = f"+{(1-skill)*100:.1f}%"
            elif skill > 1.0:
                status = f"-{(skill-1)*100:.1f}%"
            else:
                status = "="

        # Sample count
        n_samples = s.get('n_samples', 0)
        samples_str = f"{n_samples}" if n_samples > 0 else "0"

        print(f"  {var:<10} {model_r:>10} {model_m:>10} {crps:>10} {base_r:>12} {skill_str:>10} {status:>10} {samples_str:>8}")

    # Overall Summary
    print(f"  {'-'*sep_width}")
    model_str = f"{overall_model:.4f}" if not np.isnan(overall_model) else "N/A"
    baseline_str = f"{overall_baseline:.4f}" if not np.isnan(overall_baseline) else "N/A"

    if not np.isnan(overall_skill):
        overall_str = f"{overall_skill:.3f}"
        if overall_skill < 1.0:
            status_str = f"+{(1-overall_skill)*100:.1f}%"
        elif overall_skill > 1.0:
            status_str = f"-{(overall_skill-1)*100:.1f}%"
        else:
            status_str = "="
    else:
        overall_str = "N/A"
        status_str = ""

    # Count total samples
    total_samples = sum(s.get('n_samples', 0) for s in skill_scores.values())

    print(f"  {'OVERALL':<10} {model_str:>10} {'(RMSE)':>10} {'':>10} {baseline_str:>12} {overall_str:>10} {status_str:>10} {total_samples:>8}")
    print(f"  {'='*sep_width}\n")


def training_step(model, loss_fn, optimizer, data_loader, scaler, epoch, device="cuda",
                  ema=None, use_residual=False):
    """Single training epoch with masked loss and stratified logging."""
    model.train()
    n_vars = len(STATION_VARIABLES)
    epoch_losses = []
    # Stratified loss accumulators: {bucket_name: [losses]}
    bucket_losses = {name: [] for name, _, _ in SIGMA_BUCKETS}

    with tqdm(total=len(data_loader), desc=f"Epoch {epoch}") as pbar:
        for batch_idx, (coarse, target, mask) in enumerate(data_loader):
            coarse = coarse.to(device)
            target = target.to(device)
            mask = mask.to(device)

            # Residual mode: target = fine - coarse baseline
            if use_residual:
                baseline = coarse[:, :n_vars, :, :]
                target = target - baseline

            # Replace NaN in target with 0 for stability
            target_clean = torch.nan_to_num(target, nan=0.0)

            # Forward pass with masked loss
            use_amp = device == 'cuda' and scaler is not None
            if use_amp:
                with torch.amp.autocast('cuda'):
                    loss, sigma = loss_fn(net=model, images=target_clean,
                                          conditional_img=coarse, mask=mask)
            else:
                loss, sigma = loss_fn(net=model, images=target_clean,
                                      conditional_img=coarse, mask=mask)

            # Track per-sigma-bucket losses (detached, for logging only)
            with torch.no_grad():
                sigma_flat = sigma.squeeze()  # (B,)
                for bname, lo, hi in SIGMA_BUCKETS:
                    mask_b = (sigma_flat >= lo) & (sigma_flat < hi)
                    if mask_b.any():
                        bucket_losses[bname].append(loss.item())

            # Backward pass
            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            # Update EMA
            if ema is not None:
                ema.update(model)

            epoch_losses.append(loss.item())
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    # Aggregate bucket losses
    bucket_means = {}
    for bname, _, _ in SIGMA_BUCKETS:
        if bucket_losses[bname]:
            bucket_means[bname] = np.mean(bucket_losses[bname])

    return np.mean(epoch_losses), bucket_means


def load_pretrained_weights(model, checkpoint_path, device='cpu', strict=False):
    """
    Load pre-trained weights, handling channel mismatch.

    For fine-tuning with fewer output channels (4 vs 5), we load what we can.
    """
    print(f"Loading pretrained weights from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    pretrain_state = checkpoint['model_state_dict']
    model_state = model.state_dict()

    # Filter out mismatched keys
    loaded_keys = []
    skipped_keys = []

    for key in pretrain_state:
        if key in model_state:
            if pretrain_state[key].shape == model_state[key].shape:
                model_state[key] = pretrain_state[key]
                loaded_keys.append(key)
            else:
                skipped_keys.append((key, pretrain_state[key].shape, model_state[key].shape))
        else:
            skipped_keys.append((key, pretrain_state[key].shape, None))

    model.load_state_dict(model_state, strict=False)

    print(f"  Loaded {len(loaded_keys)} parameters")
    if skipped_keys:
        print(f"  Skipped {len(skipped_keys)} parameters due to shape mismatch")
        for key, pre_shape, cur_shape in skipped_keys[:5]:
            print(f"    {key}: {pre_shape} -> {cur_shape}")

    return model


def test_masked_loss_difference(model, dataset, device):
    """
    Test that loss differs with real mask vs all-True mask.

    This confirms masking is active.
    """
    print("\n--- Testing Masked Loss ---")

    coarse, target, mask = dataset[0]
    coarse = coarse.unsqueeze(0).to(device)
    target = target.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)

    target_clean = torch.nan_to_num(target, nan=0.0)

    loss_fn = EDMLossMasked()

    # Loss with real (sparse) mask
    with torch.no_grad():
        loss_sparse, _ = loss_fn(model, target_clean, coarse, mask)

    # Loss with all-True mask
    all_true_mask = torch.ones_like(mask, dtype=torch.bool)
    with torch.no_grad():
        loss_full, _ = loss_fn(model, target_clean, coarse, all_true_mask)

    print(f"  Loss with real mask: {loss_sparse.item():.4f}")
    print(f"  Loss with all-True mask: {loss_full.item():.4f}")
    print(f"  Mask stations: {mask.sum().item()}")

    if abs(loss_sparse.item() - loss_full.item()) > 1e-6:
        print("  [PASS] Masked loss differs from full loss - masking is active")
        return True
    else:
        print("  [WARN] Losses are equal - check mask implementation")
        return False


def main():
    parser = argparse.ArgumentParser(description="Fine-tune diffusion model on SEA stations")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate (lower for fine-tune)")
    parser.add_argument("--patch_size", type=int, default=128,
                       help="Patch size for training (default: 128)")
    parser.add_argument("--patches_per_image", type=int, default=1,
                       help="Number of patches per image (default: 1)")
    parser.add_argument("--no_augment", action="store_true",
                       help="Disable data augmentation")
    parser.add_argument("--use_chelsa", action="store_true",
                       help="Use CHELSA climate data as additional conditioning")
    parser.add_argument("--max_steps", type=int, default=None,
                       help="Max steps per epoch (for testing)")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to pretrained checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                       help="Checkpoint directory")
    # Skill score evaluation args
    parser.add_argument("--val_interval", type=int, default=1,
                       help="Compute skill scores every N epochs (0 to disable)")
    parser.add_argument("--val_samples", type=int, default=20,
                       help="Number of samples for skill score evaluation")
    parser.add_argument("--diffusion_steps", type=int, default=18,
                       help="Number of diffusion steps for sampling")
    parser.add_argument("--num_ensemble", type=int, default=10,
                       help="Number of ensemble members for probabilistic evaluation")
    parser.add_argument("--split", action="store_true",
                       help="Enable train/test split by weather station")
    parser.add_argument("--test_fraction", type=float, default=0.2,
                       help="Fraction of stations for test set (default: 0.2)")
    parser.add_argument("--split_seed", type=int, default=42,
                       help="Random seed for train/test split (default: 42)")
    parser.add_argument("--max_patches_per_epoch", type=int, default=0,
                       help="Limit patches per epoch (0 = use all)")
    parser.add_argument("--log_dir", type=str, default="runs/finetune",
                       help="TensorBoard log directory")
    # Model architecture args
    parser.add_argument("--model_channels", type=int, default=128,
                       help="Base channel count in UNet")
    parser.add_argument("--channel_mult", type=int, nargs='+', default=[1, 2, 2, 4],
                       help="Channel multipliers per resolution")
    parser.add_argument("--num_blocks", type=int, default=2,
                       help="Number of ResNet blocks per resolution")
    parser.add_argument("--attn_resolutions", type=int, nargs='+', default=[24, 12],
                       help="Resolutions to apply self-attention")
    parser.add_argument("--dropout", type=float, default=0.1,
                       help="Dropout rate")
    parser.add_argument("--use_fp16", action="store_true",
                       help="Use FP16 precision in model (saves VRAM)")
    # Noise schedule args
    parser.add_argument("--P_mean", type=float, default=-1.2,
                       help="Log-normal noise mean (default: -1.2, try -1.5 to -2.0 for climate)")
    parser.add_argument("--P_std", type=float, default=1.2,
                       help="Log-normal noise std (default: 1.2)")
    # EMA args
    parser.add_argument("--ema_decay", type=float, default=0.9999,
                       help="EMA decay rate (0 to disable, default: 0.9999)")
    # Sampler args
    parser.add_argument("--sampler", type=str, default="euler", choices=["euler", "heun"],
                       help="Sampling method: euler (1st order) or heun (2nd order)")
    # Conditioning mode args
    parser.add_argument("--conditioning", type=str, default="concat",
                       choices=["concat", "residual", "cfg", "residual+cfg"],
                       help="Conditioning mode: concat, residual, cfg, or residual+cfg")
    parser.add_argument("--cfg_dropout", type=float, default=0.1,
                       help="CFG conditioning dropout probability (default: 0.1)")
    parser.add_argument("--guidance_scale", type=float, default=1.5,
                       help="CFG guidance scale at inference (default: 1.5, 1.0=no guidance)")

    args = parser.parse_args()

    # Setup device
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        # MPS works fine with patches, but not with full resolution
        if args.patch_size and args.patch_size <= 256:
            device = 'mps'
            print("Using MPS (Apple Silicon) with patch-based training")
        else:
            device = 'cpu'
            print("WARNING: MPS (Apple Silicon) detected but not used.")
            print("  Training without patches or with very large patches may exceed MPS limits.")
            print("  Using CPU instead. For faster training, use CUDA or enable patches.")
    else:
        device = 'cpu'

    print(f"Using device: {device}")

    # Setup directories
    checkpoint_dir = Path(__file__).parent.parent / args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Load pre-extracted patches dataset
    print("\n--- Loading Dataset ---")

    # Create train dataset (80% of patches)
    dataset = ClimateDatasetSEA(
        augment=not args.no_augment,
        train_fraction=0.8,
        use_train_set=True,
        random_seed=args.split_seed,
        use_chelsa=args.use_chelsa
    )

    # Create validation dataset (20% of patches)
    val_dataset_full = ClimateDatasetSEA(
        augment=False,  # No augmentation for validation
        train_fraction=0.8,
        use_train_set=False,
        random_seed=args.split_seed,
        use_chelsa=args.use_chelsa
    )

    # Get patch info from dataset
    args.patch_size = dataset.patch_size
    print(f"Patch-based training: {len(dataset)} train patches, {len(val_dataset_full)} val patches")
    print(f"Patch size: {args.patch_size}x{args.patch_size}")
    print(f"Augmentation: {not args.no_augment}")
    print(f"Total training samples: {len(dataset)}")

    # Get sample to determine image resolution
    coarse_sample, target_sample, mask_sample = dataset[0]
    # With patches, resolution is fixed
    img_resolution = (args.patch_size, args.patch_size)
    print(f"Image resolution: {img_resolution}")
    print(f"Coarse channels: {coarse_sample.shape[0]}")
    print(f"Target channels: {target_sample.shape[0]}")
    print(f"Station pixels in patch: {mask_sample.sum().item()}")

    # Create dataloaders (with optional epoch size limit)
    if args.max_patches_per_epoch > 0 and args.max_patches_per_epoch < len(dataset):
        n_samples = args.max_patches_per_epoch
        train_sampler = RandomSampler(dataset, replacement=False, num_samples=n_samples)
        print(f"Limiting to {n_samples} patches/epoch (of {len(dataset)} total)")
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, sampler=train_sampler,
            num_workers=12, pin_memory=True, persistent_workers=True,
        )
    else:
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=12, pin_memory=True, persistent_workers=True,
        )
    val_loader = DataLoader(
        val_dataset_full, batch_size=args.batch_size, shuffle=True,
        num_workers=12, pin_memory=True, persistent_workers=True,
    )

    # Create model
    print("\n--- Creating Model ---")
    # Use channel counts from dataset (accounts for CHELSA toggle)
    n_condition = dataset.channel_counts['n_condition_channels']
    in_channels = N_OUT_CHANNELS_FINETUNE + n_condition
    out_channels = N_OUT_CHANNELS_FINETUNE

    print(f"Model in_channels (target + condition): {in_channels}")
    print(f"Model out_channels: {out_channels}")
    print(f"  - Condition channels: {n_condition}")
    print(f"  - CHELSA enabled: {args.use_chelsa}")

    print(f"  - model_channels: {args.model_channels}")
    print(f"  - channel_mult: {args.channel_mult}")
    print(f"  - num_blocks: {args.num_blocks}")
    print(f"  - attn_resolutions: {args.attn_resolutions}")
    print(f"  - dropout: {args.dropout}")
    print(f"  - use_fp16: {args.use_fp16}")

    model = Network.EDMPrecond(
        img_resolution=img_resolution,
        in_channels=in_channels,
        out_channels=out_channels,
        label_dim=0,
        use_fp16=args.use_fp16,
        model_channels=args.model_channels,
        channel_mult=args.channel_mult,
        num_blocks=args.num_blocks,
        attn_resolutions=args.attn_resolutions,
        dropout=args.dropout,
    )
    model.to(device)

    # Load pretrained weights if provided
    if args.checkpoint:
        model = load_pretrained_weights(model, args.checkpoint, device=device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Test masked loss
    test_masked_loss_difference(model, dataset, device)

    # Setup training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None
    # Parse conditioning mode
    use_residual = args.conditioning in ('residual', 'residual+cfg')
    use_cfg = args.conditioning in ('cfg', 'residual+cfg')
    cfg_dropout = args.cfg_dropout if use_cfg else 0.0
    guidance_scale = args.guidance_scale if use_cfg else 1.0

    loss_fn = EDMLossMasked(P_mean=args.P_mean, P_std=args.P_std, cfg_dropout=cfg_dropout)

    print(f"\n--- Conditioning ---")
    print(f"Mode: {args.conditioning}")
    if use_residual:
        print(f"  Residual prediction: model learns fine - coarse")
    if use_cfg:
        print(f"  CFG dropout: {cfg_dropout}")
        print(f"  Guidance scale (inference): {guidance_scale}")

    # EMA
    ema = None
    if args.ema_decay > 0:
        ema = EMA(model, decay=args.ema_decay)
        print(f"EMA enabled: decay={args.ema_decay}")

    # Print noise schedule info
    print(f"\n--- Noise Schedule ---")
    print(f"P_mean: {args.P_mean}, P_std: {args.P_std}")
    median_sigma = np.exp(args.P_mean)
    print(f"Median sigma: {median_sigma:.4f}")
    print(f"Sampler: {args.sampler}")

    # TensorBoard
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(__file__).parent.parent / args.log_dir / run_id
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard logs: {log_dir}")

    # Training loop
    print(f"\n--- Training ---")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    if args.val_interval > 0:
        print(f"Skill score eval: every {args.val_interval} epoch(s), {args.val_samples} samples")

    best_loss = float('inf')
    best_skill = float('inf')
    losses = []
    skill_history = []

    # Compute initial skill scores (before training)
    if args.val_interval > 0:
        print("\n--- Initial Skill Scores (before training) ---")
        # Use EMA weights for eval if available
        if ema is not None:
            ema.apply(model)
        skill_scores, overall_skill, overall_model, overall_baseline = compute_skill_scores(
            model, val_loader, device,
            num_samples=args.val_samples,
            diffusion_steps=args.diffusion_steps,
            num_ensemble=args.num_ensemble,
            sampler=args.sampler,
            use_residual=use_residual,
            guidance_scale=guidance_scale,
        )
        if ema is not None:
            ema.restore(model)
        print_skill_scores(skill_scores, overall_skill, overall_model, overall_baseline, epoch=-1)
        skill_history.append({'epoch': -1, 'overall_skill': overall_skill, 'per_var': skill_scores})

        # Log initial metrics
        if not np.isnan(overall_skill):
            writer.add_scalar('val/overall_skill', overall_skill, 0)
            writer.add_scalar('val/overall_rmse', overall_model, 0)
            writer.add_scalar('val/baseline_rmse', overall_baseline, 0)
            for var in STATION_VARIABLES:
                s = skill_scores[var]
                for metric in ['model_rmse', 'model_mae', 'model_crps', 'skill_score_rmse']:
                    if not np.isnan(s[metric]):
                        writer.add_scalar(f'val/{var}/{metric}', s[metric], 0)

    for epoch in range(args.epochs):
        epoch_loss, bucket_means = training_step(
            model, loss_fn, optimizer, dataloader, scaler, epoch, device, ema=ema,
            use_residual=use_residual)
        losses.append(epoch_loss)
        print(f"Epoch {epoch}: Loss = {epoch_loss:.4f}")
        writer.add_scalar('train/loss', epoch_loss, epoch + 1)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], epoch + 1)

        # Log stratified losses
        for bname, bloss in bucket_means.items():
            writer.add_scalar(f'train/loss_{bname}', bloss, epoch + 1)

        # Compute skill scores at specified interval
        if args.val_interval > 0 and (epoch + 1) % args.val_interval == 0:
            # Use EMA weights for eval
            if ema is not None:
                ema.apply(model)
            skill_scores, overall_skill, overall_model, overall_baseline = compute_skill_scores(
                model, val_loader, device,
                num_samples=args.val_samples,
                diffusion_steps=args.diffusion_steps,
                num_ensemble=args.num_ensemble,
                sampler=args.sampler,
            )
            if ema is not None:
                ema.restore(model)
            print_skill_scores(skill_scores, overall_skill, overall_model, overall_baseline, epoch)
            skill_history.append({'epoch': epoch, 'overall_skill': overall_skill, 'per_var': skill_scores})

            # Log to TensorBoard
            if not np.isnan(overall_skill):
                writer.add_scalar('val/overall_skill', overall_skill, epoch + 1)
                writer.add_scalar('val/overall_rmse', overall_model, epoch + 1)
                writer.add_scalar('val/baseline_rmse', overall_baseline, epoch + 1)
            for var in STATION_VARIABLES:
                s = skill_scores[var]
                for metric in ['model_rmse', 'model_mae', 'model_crps', 'skill_score_rmse']:
                    if not np.isnan(s[metric]):
                        writer.add_scalar(f'val/{var}/{metric}', s[metric], epoch + 1)

            # Track best skill score
            if overall_skill < best_skill and not np.isnan(overall_skill):
                best_skill = overall_skill
                checkpoint_path = checkpoint_dir / f"finetune_best_skill.pt"
                save_dict = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': epoch_loss,
                    'skill_score': overall_skill,
                    'skill_scores': skill_scores,
                }
                if ema is not None:
                    save_dict['ema_state_dict'] = ema.state_dict()
                torch.save(save_dict, checkpoint_path)
                print(f"  Saved best skill checkpoint: {checkpoint_path} (skill={overall_skill:.3f})")

        # Save checkpoint based on loss
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint_path = checkpoint_dir / f"finetune_best_loss.pt"
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_loss,
            }
            if ema is not None:
                save_dict['ema_state_dict'] = ema.state_dict()
            torch.save(save_dict, checkpoint_path)
            print(f"  Saved best loss checkpoint: {checkpoint_path}")

        # Max steps for testing
        if args.max_steps is not None:
            print(f"Reached max_steps={args.max_steps}, stopping early")
            break

    # Save final checkpoint
    final_path = checkpoint_dir / f"finetune_final.pt"
    final_skill = skill_history[-1]['overall_skill'] if skill_history else float('nan')
    save_dict = {
        'epoch': args.epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': losses[-1] if losses else 0,
        'skill_score': final_skill,
        'conditioning': args.conditioning,
    }
    if ema is not None:
        save_dict['ema_state_dict'] = ema.state_dict()
    torch.save(save_dict, final_path)
    print(f"Saved final checkpoint: {final_path}")

    writer.close()

    print("\n" + "=" * 60)
    print("Training Complete")
    print("=" * 60)
    print(f"  Conditioning: {args.conditioning}")
    print(f"  Best loss: {best_loss:.4f}")
    if skill_history:
        print(f"  Best skill score: {best_skill:.3f}")
        print(f"  Final skill score: {final_skill:.3f}")
        if best_skill < 1.0:
            print(f"  Improvement over ERA5: {(1-best_skill)*100:.1f}%")
    if torch.cuda.is_available():
        print(f"  Peak VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")
    print("=" * 60)


if __name__ == "__main__":
    main()
