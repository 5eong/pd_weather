#!/usr/bin/env python3
"""Quick test to check if validation works with pre-extracted patches."""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Add paths
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).parent.parent / "ClimateDiffuse" / "src"))

from ClimateDatasetSEA import ClimateDatasetSEA
from model_config import N_OUT_CHANNELS_FINETUNE

print("="*80)
print("Testing Validation with Pre-extracted Patches")
print("="*80)

# Load validation dataset
print("\n--- Loading Validation Dataset ---")
val_ds = ClimateDatasetSEA(
    augment=False,
    train_fraction=0.8,
    use_train_set=False,
    random_seed=42,
    use_chelsa=False
)

print(f"Validation patches: {len(val_ds)}")

# Create dataloader
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

# Test one batch
print("\n--- Testing Batch ---")
for i, (coarse, target, mask) in enumerate(val_loader):
    print(f"\nBatch {i}:")
    print(f"  Coarse: {coarse.shape}")
    print(f"  Target: {target.shape}")
    print(f"  Mask: {mask.shape}")
    print(f"  Stations in batch: {mask.sum().item()}")
    print(f"  Target range: [{target.min().item():.4f}, {target.max().item():.4f}]")
    print(f"  NaN count in target: {torch.isnan(target).sum().item()}")

    # Check if we have valid station pixels
    n_stations = mask.sum().item()
    if n_stations > 0:
        print(f"  ✓ Batch has {n_stations} station pixels for validation")

        # Extract values at station pixels
        for v in range(N_OUT_CHANNELS_FINETUNE):
            var_names = ['tmax', 'tmin', 'prcp', 'vp']
            target_vals = target[:, v, :, :][mask]
            valid_vals = target_vals[~torch.isnan(target_vals)]
            print(f"  {var_names[v]}: {len(valid_vals)} valid station values")
    else:
        print(f"  ⚠️  Batch has no station pixels!")

    if i >= 2:  # Just test 3 batches
        break

print("\n" + "="*80)
print("✓ Validation test completed successfully!")
print("="*80)
