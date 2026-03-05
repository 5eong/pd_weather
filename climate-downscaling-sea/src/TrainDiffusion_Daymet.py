#!/usr/bin/env python3
"""
Step 8: Training script for DAYMET pre-training.

Uses ClimateDatasetDaymet with EDM diffusion model from ClimateDiffuse.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add ClimateDiffuse to path
CLIMATE_DIFFUSE_DIR = Path(__file__).parent.parent.parent / "ClimateDiffuse" / "src"
sys.path.insert(0, str(CLIMATE_DIFFUSE_DIR))
sys.path.insert(0, str(Path(__file__).parent))

from model_config import (
    N_CONDITION_CHANNELS,
    N_OUT_CHANNELS_PRETRAIN,
    IMG_RESOLUTION,
)
from ClimateDatasetDaymet import ClimateDatasetDaymet

# Import ClimateDiffuse Network
import Network


class EDMLoss:
    """EDM loss function from ClimateDiffuse."""

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, conditional_img=None, labels=None,
                 augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y = images
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, conditional_img, labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss


def training_step(model, loss_fn, optimizer, data_loader, scaler, epoch, device="cuda"):
    """Single training epoch."""
    model.train()
    epoch_losses = []

    with tqdm(total=len(data_loader), desc=f"Epoch {epoch}") as pbar:
        for batch_idx, (coarse, fine) in enumerate(data_loader):
            coarse = coarse.to(device)
            fine = fine.to(device)

            # Replace NaN in fine with 0 for loss computation
            fine_clean = torch.nan_to_num(fine, nan=0.0)

            # Forward pass
            use_amp = device == 'cuda' and scaler is not None
            if use_amp:
                with torch.amp.autocast('cuda'):
                    loss = loss_fn(net=model, images=fine_clean,
                                   conditional_img=coarse)
                    # Mask out NaN regions in loss
                    valid_mask = ~torch.isnan(fine)
                    if valid_mask.any():
                        loss = loss[valid_mask].mean()
                    else:
                        loss = loss.mean()
            else:
                loss = loss_fn(net=model, images=fine_clean,
                               conditional_img=coarse)
                # Mask out NaN regions in loss
                valid_mask = ~torch.isnan(fine)
                if valid_mask.any():
                    loss = loss[valid_mask].mean()
                else:
                    loss = loss.mean()

            # Backward pass
            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_losses.append(loss.item())
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    return np.mean(epoch_losses)


def main():
    parser = argparse.ArgumentParser(description="Train diffusion model on DAYMET")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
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
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                       help="Checkpoint directory")

    args = parser.parse_args()

    # Setup device
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
        print("Using MPS (Apple Silicon)")
    else:
        device = 'cpu'

    print(f"Using device: {device}")

    # Setup directories
    checkpoint_dir = Path(__file__).parent.parent / args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Create dataset
    print("\n--- Loading Dataset ---")
    dataset = ClimateDatasetDaymet(
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        random_patches=True,
        augment=not args.no_augment,
        use_chelsa=args.use_chelsa
    )
    print(f"Patch size: {args.patch_size}")
    print(f"Patches per image: {args.patches_per_image}")
    print(f"Augmentation: {not args.no_augment}")
    print(f"Total samples: {len(dataset)}")

    # Get sample to determine image resolution
    coarse_sample, fine_sample = dataset[0]
    # With patches, resolution is fixed
    img_resolution = (args.patch_size, args.patch_size)
    print(f"Image resolution: {img_resolution}")
    print(f"Coarse channels: {coarse_sample.shape[0]}")
    print(f"Fine channels: {fine_sample.shape[0]}")

    # Create dataloader
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )

    # Create model
    print("\n--- Creating Model ---")
    # EDMPrecond: in_channels = output_channels (noisy targets concatenated with condition)
    # condition_img is concatenated internally, so in_channels = out + condition
    # Use channel counts from dataset (accounts for CHELSA toggle)
    n_condition = dataset.channel_counts['n_condition_channels']
    in_channels = N_OUT_CHANNELS_PRETRAIN + n_condition
    out_channels = N_OUT_CHANNELS_PRETRAIN

    print(f"Model in_channels (target + condition): {in_channels}")
    print(f"Model out_channels: {out_channels}")
    print(f"  - Condition channels: {n_condition}")
    print(f"  - CHELSA enabled: {args.use_chelsa}")

    model = Network.EDMPrecond(
        img_resolution=img_resolution,
        in_channels=in_channels,
        out_channels=out_channels,
        label_dim=0,  # No class conditioning for now
        model_channels=64,  # Reduced for faster training
        channel_mult=[1, 2, 2, 4],
        num_blocks=2,
        attn_resolutions=[16, 8],
        dropout=0.1,
    )
    model.to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Estimate memory usage
    param_mem = n_params * 4 / (1024 ** 3)  # GB for float32
    print(f"Estimated parameter memory: {param_mem:.2f} GB")

    # Setup training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None
    loss_fn = EDMLoss()

    # Training loop
    print(f"\n--- Training ---")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")

    best_loss = float('inf')
    losses = []

    for epoch in range(args.epochs):
        epoch_loss = training_step(model, loss_fn, optimizer, dataloader, scaler, epoch, device)
        losses.append(epoch_loss)
        print(f"Epoch {epoch}: Loss = {epoch_loss:.4f}")

        # Save checkpoint
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint_path = checkpoint_dir / f"daymet_pretrain_best.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_loss,
            }, checkpoint_path)
            print(f"  Saved best checkpoint: {checkpoint_path}")

        # Max steps for testing
        if args.max_steps is not None:
            print(f"Reached max_steps={args.max_steps}, stopping early")
            break

    # Save final checkpoint
    final_path = checkpoint_dir / f"daymet_pretrain_epoch{args.epochs}.pt"
    torch.save({
        'epoch': args.epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': losses[-1] if losses else 0,
    }, final_path)
    print(f"Saved final checkpoint: {final_path}")

    print("\n--- Training Complete ---")
    if torch.cuda.is_available():
        print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")


if __name__ == "__main__":
    main()
