#!/usr/bin/env python3
"""
ClimateDatasetSEA: PyTorch Dataset for SEA fine-tuning using pre-extracted patches.

Loads pre-extracted patches from patches.npz (created during preprocessing).
This avoids loading the full domain into memory and speeds up training.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Add src to path for model_config
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

from model_config import (
    STATION_VARIABLES,
    N_CONDITION_CHANNELS,
    N_OUT_CHANNELS_FINETUNE,
    N_STATIC_CHANNELS,
)

DATA_DIR = SRC_DIR.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "finetune"


class ClimateDatasetSEA(Dataset):
    """
    PyTorch Dataset for SEA fine-tuning using pre-extracted patches.

    Loads patches from patches.npz created during preprocessing.
    Memory-efficient patch-based training for large domains.

    Returns:
        coarse_tensor: (N_CONDITION_CHANNELS, H, W) - normalized ERA5-Land + static
        target_tensor: (4, H, W) - normalized station observations (tmax, tmin, prcp, vp)
        mask: (H, W) - boolean mask, True at station pixels
    """

    def __init__(
        self,
        data_dir: Path = PROCESSED_DIR,
        norm_stats_path: Path = None,
        augment: bool = True,
        train_fraction: float = 0.8,
        use_train_set: bool = True,
        random_seed: int = 42,
        use_chelsa: bool = False,
    ):
        """
        Initialize dataset from pre-extracted patches.

        Args:
            data_dir: Path to processed/finetune directory
            norm_stats_path: Path to norm_stats.json
            augment: If True, apply random augmentations (flips, rotations)
            train_fraction: Fraction of patches to use for training (rest for validation)
            use_train_set: If True, use training set, else use validation set
            random_seed: Random seed for train/val split
            use_chelsa: If True, expect CHELSA channels in the data (not currently supported)
        """
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.use_chelsa = use_chelsa

        if use_chelsa:
            print("\n⚠️  WARNING: CHELSA not yet supported with pre-extracted patches")
            print("    Disable use_chelsa in train_config.yaml")

        # Load normalization stats (from pretrain - don't recompute)
        if norm_stats_path is None:
            norm_stats_path = self.data_dir.parent / "norm_stats.json"
        with open(norm_stats_path, 'r') as f:
            self.norm_stats = json.load(f)

        # Load pre-extracted patches
        patches_file = self.data_dir / "patches.npz"
        if not patches_file.exists():
            raise FileNotFoundError(
                f"Patches file not found: {patches_file}\n"
                "Run preprocessing first: cd data && python preprocess.py finetune"
            )

        print(f"Loading patches from: {patches_file}")
        data = np.load(patches_file)

        # Load arrays
        self.coarse = data['coarse']       # (N, 5, H, W) - tmax, tmin, prcp, vp, srad_placeholder
        self.target = data['target']       # (N, 4, H, W) - tmax, tmin, prcp, vp
        self.mask = data['mask']           # (N, H, W) - station mask
        self.static = data['static']       # (N, 4, H, W) - geopotential, lsm, elevation, landcover
        self.dates = data['dates']         # (N,) - day index
        self.locations = data['locations'] # (N, 3) - (day_idx, center_row, center_col)
        self.grid_cell_ids = data['grid_cell_ids']  # (N,) - grid cell ID for spatial blocking
        self.patch_size = int(data['patch_size'])

        # Pre-normalize coarse and target arrays once (avoids per-item work in __getitem__)
        for i, var in enumerate(STATION_VARIABLES):
            mean = self.norm_stats['coarse'][var]['mean']
            std = self.norm_stats['coarse'][var]['std']
            self.coarse[:, i] = (self.coarse[:, i] - mean) / (std + 1e-8)

        for i, var in enumerate(STATION_VARIABLES):
            mean = self.norm_stats['fine'][var]['mean']
            std = self.norm_stats['fine'][var]['std']
            self.target[:, i] = (self.target[:, i] - mean) / (std + 1e-8)

        n_total = self.coarse.shape[0]

        # Filter: keep patches ≥67% land per ESA WorldCover landcover ch3.
        # (No DAYMET NaN available for SEA — LULC is the sole ocean indicator.)
        lulc_ocean_frac = (self.static[:, 3] == 0.0).mean(axis=(1, 2))
        land_indices = np.where(lulc_ocean_frac < 0.33)[0]
        n_ocean = n_total - len(land_indices)
        if n_ocean > 0:
            print(f"  Excluded {n_ocean}/{n_total} ocean patches ({n_ocean/n_total*100:.1f}%)")

        # Split into train/val by grid cell ID to prevent data leakage
        # (ensures same station never appears in both train and val)
        np.random.seed(random_seed)
        unique_cells = np.unique(self.grid_cell_ids[land_indices])
        np.random.shuffle(unique_cells)

        n_train_cells = int(len(unique_cells) * train_fraction)
        train_cells = set(unique_cells[:n_train_cells])
        val_cells = set(unique_cells[n_train_cells:])

        # Assign patches to train or val based on their grid cell ID
        train_indices = [i for i in land_indices if self.grid_cell_ids[i] in train_cells]
        val_indices = [i for i in land_indices if self.grid_cell_ids[i] in val_cells]

        if use_train_set:
            self.indices = train_indices
            split_name = "train"
            n_cells = len(train_cells)
        else:
            self.indices = val_indices
            split_name = "val"
            n_cells = len(val_cells)

        n_patches = len(self.indices)

        # Count stations in each patch
        n_stations = sum(self.mask[i].sum() for i in self.indices)
        avg_stations = n_stations / n_patches if n_patches > 0 else 0

        print(f"ClimateDatasetSEA ({split_name}): {n_patches} patches from {n_cells} grid cells "
              f"({n_patches / n_total * 100:.1f}%), "
              f"patch_size={self.patch_size}x{self.patch_size}, "
              f"avg {avg_stations:.1f} stations/patch")

        # Calculate actual channel count
        from model_config import get_channel_counts
        self.channel_counts = get_channel_counts(use_chelsa=False)  # CHELSA not supported yet

        print(f"  Channels: {self.channel_counts['n_condition_channels']} condition, "
              f"{N_OUT_CHANNELS_FINETUNE} target")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """
        Get a single patch.

        Returns:
            coarse: (N_CONDITION_CHANNELS, H, W) tensor
            target: (4, H, W) tensor with station observations
            mask: (H, W) boolean tensor, True at station pixels
        """
        # Map idx to actual patch index
        patch_idx = self.indices[idx]

        # Load pre-extracted patch data
        coarse = self.coarse[patch_idx].copy()      # (5, H, W)
        target = self.target[patch_idx].copy()      # (4, H, W)
        mask = self.mask[patch_idx].copy()          # (H, W)
        static = self.static[patch_idx].copy()      # (4, H, W)

        # Static variables are already normalized during preprocessing
        # (coarse and target are pre-normalized at init)
        # Stack: coarse (5) + static (4) = 9 channels
        condition = np.concatenate([coarse, static], axis=0)  # (9, H, W)

        # Apply augmentation if enabled
        if self.augment:
            condition, target, mask = self._augment(condition, target, mask)

        # Replace NaN with 0 in condition
        condition = np.nan_to_num(condition, nan=0.0)

        return (
            torch.from_numpy(condition.astype(np.float32)),
            torch.from_numpy(target.astype(np.float32)),
            torch.from_numpy(mask),
        )

    def _augment(self, condition, target, mask):
        """
        Apply random augmentations to condition, target, and mask.

        Augmentations:
        - Random horizontal flip (50% chance)
        - Random vertical flip (50% chance)
        - Random 90° rotation (0°, 90°, 180°, 270°)
        """
        # Random horizontal flip
        if np.random.rand() > 0.5:
            condition = np.flip(condition, axis=2).copy()
            target = np.flip(target, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()

        # Random vertical flip
        if np.random.rand() > 0.5:
            condition = np.flip(condition, axis=1).copy()
            target = np.flip(target, axis=1).copy()
            mask = np.flip(mask, axis=0).copy()

        # Random rotation (k * 90 degrees)
        k = np.random.randint(0, 4)
        if k > 0:
            condition = np.rot90(condition, k=k, axes=(1, 2)).copy()
            target = np.rot90(target, k=k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k=k, axes=(0, 1)).copy()

        return condition, target, mask
