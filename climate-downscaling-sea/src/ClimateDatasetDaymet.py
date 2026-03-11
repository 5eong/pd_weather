#!/usr/bin/env python3
"""
ClimateDatasetDaymet: PyTorch Dataset for pre-training with DAYMET targets.

Loads pre-extracted patches from patches_{year}.npz (created during preprocessing).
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

from model_config import DAYMET_VARIABLES, N_OUT_CHANNELS_PRETRAIN, N_STATIC_CHANNELS

DATA_DIR = SRC_DIR.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "pretrain"


class ClimateDatasetDaymet(Dataset):
    """
    PyTorch Dataset for pre-training with ERA5-Land -> DAYMET.

    Loads patches from patches_{year}.npz created during preprocessing.
    Memory-efficient patch-based training for large domains.

    Returns:
        coarse_tensor: (N_CONDITION_CHANNELS, H, W) - normalized ERA5-Land + static
        fine_tensor: (5, H, W) - normalized DAYMET targets (tmax, tmin, prcp, vp, srad)
    """

    def __init__(
        self,
        data_dir: Path = PROCESSED_DIR,
        norm_stats_path: Path = None,
        year: int = 2023,
        augment: bool = True,
        use_chelsa: bool = False,
        train_fraction: float = 1.0,
        use_train_set: bool = True,
        random_seed: int = 42,
        shared_data: dict = None,
    ):
        """
        Initialize dataset from pre-extracted patches.

        Args:
            data_dir: Path to processed/pretrain directory
            norm_stats_path: Path to norm_stats.json
            year: Year to load
            augment: If True, apply random augmentations (flips, rotations)
            use_chelsa: If True, expect CHELSA channels (not currently supported)
            train_fraction: Fraction of days for training (rest for test)
            use_train_set: If True, use training days; if False, use test days
            random_seed: Seed for reproducible train/test split
            shared_data: Pre-loaded data dict to avoid reading .npz twice
                         (keys: coarse, fine, static, dates, locations, patch_size, norm_stats)
        """
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.use_chelsa = use_chelsa

        if use_chelsa:
            print("\n⚠️  WARNING: CHELSA not yet supported with pre-extracted patches")
            print("    Disable use_chelsa in train_config.yaml")

        if shared_data is not None:
            # Reuse already-loaded arrays (no file I/O)
            self.coarse = shared_data['coarse']
            self.fine = shared_data['fine']
            self.static = shared_data['static']
            self.dates = shared_data['dates']
            self.locations = shared_data['locations']
            self.patch_size = shared_data['patch_size']
            self.norm_stats = shared_data['norm_stats']
        else:
            # Determine coarse source from train_config.yaml
            import yaml
            _config_path = SRC_DIR / "train_config.yaml"
            with open(_config_path, 'r') as f:
                _cfg = yaml.safe_load(f)
            coarse_source = _cfg['pretrain'].get('coarse_source', 'era5land')

            # Load normalization stats (source-specific)
            if norm_stats_path is None:
                norm_stats_path = self.data_dir.parent / f"{coarse_source}_norm_stats.json"
            with open(norm_stats_path, 'r') as f:
                self.norm_stats = json.load(f)

            # Load pre-extracted patches (source-specific filename)
            patches_file = self.data_dir / f"{coarse_source}_patches_{year}.npz"
            if not patches_file.exists():
                raise FileNotFoundError(
                    f"Patches file not found: {patches_file}\n"
                    f"Run: cd data && python preprocess.py pretrain  "
                    f"(with coarse_source: '{coarse_source}' in train_config.yaml)"
                )

            print(f"Loading patches from: {patches_file}")
            # Load one array at a time to avoid peak ~45 GB float32 in RAM
            # Each array: load → normalize → convert to float16 → free float32
            import gc
            data = np.load(patches_file, mmap_mode=None)

            self.dates = data['dates']         # (N,) - day index
            self.locations = data['locations'] # (N, 3) - (day_idx, top, left)
            self.patch_size = int(data['patch_size'])

            # Coarse: load, normalize, convert to float16
            print("  Loading coarse...")
            coarse = data['coarse'].copy()     # (N, 5, H, W) float32
            for i, var in enumerate(DAYMET_VARIABLES):
                mean = self.norm_stats['coarse'][var]['mean']
                std = self.norm_stats['coarse'][var]['std']
                coarse[:, i] = (coarse[:, i] - mean) / (std + 1e-8)
            self.coarse = coarse.astype(np.float16)
            del coarse; gc.collect()

            # Fine: load, normalize, convert to float16
            print("  Loading fine...")
            fine = data['fine'].copy()         # (N, 5, H, W) float32
            for i, var in enumerate(DAYMET_VARIABLES):
                mean = self.norm_stats['fine'][var]['mean']
                std = self.norm_stats['fine'][var]['std']
                fine[:, i] = (fine[:, i] - mean) / (std + 1e-8)
            self.fine = fine.astype(np.float16)
            del fine; gc.collect()

            # Static: load, convert to float16
            print("  Loading static...")
            self.static = data['static'].astype(np.float16)  # (N, 4, H, W)
            del data; gc.collect()

        n_total = self.coarse.shape[0]

        # Filter: keep patches ≥67% land, confirmed by both DAYMET NaN mask and ESA WorldCover.
        # DAYMET is NaN for ocean/outside-domain; landcover ch3 == 0.0 for ocean/unclassified.
        ocean_frac_fine = np.isnan(self.fine).any(axis=1).mean(axis=(1, 2))
        lulc_ocean_frac = (self.static[:, 3].astype(np.float32) == 0.0).mean(axis=(1, 2))
        base_indices = np.where((ocean_frac_fine < 0.33) & (lulc_ocean_frac < 0.33))[0]
        n_ocean = n_total - len(base_indices)
        if n_ocean > 0:
            print(f"  Excluded {n_ocean}/{n_total} ocean patches ({n_ocean/n_total*100:.1f}%)")
            print(f"  (DAYMET NaN≥33%: {(ocean_frac_fine >= 0.33).sum()}, "
                  f"LULC ocean≥33%: {(lulc_ocean_frac >= 0.33).sum()})")

        # Split into train/test by day index (operating only on land patches)
        if train_fraction < 1.0:
            rng = np.random.RandomState(random_seed)
            unique_days = np.unique(self.dates[base_indices])
            rng.shuffle(unique_days)

            n_train_days = int(len(unique_days) * train_fraction)
            train_days = set(unique_days[:n_train_days])
            test_days = set(unique_days[n_train_days:])

            train_indices = [i for i in base_indices if self.dates[i] in train_days]
            test_indices = [i for i in base_indices if self.dates[i] in test_days]

            if use_train_set:
                self.indices = train_indices
                split_name = "train"
                n_days = len(train_days)
            else:
                self.indices = test_indices
                split_name = "test"
                n_days = len(test_days)
        else:
            self.indices = list(base_indices)
            split_name = "all"
            n_days = len(np.unique(self.dates[base_indices]))

        n_patches = len(self.indices)

        print(f"ClimateDatasetDaymet ({split_name}): {n_patches} patches from {n_days} days "
              f"({n_patches / n_total * 100:.1f}%), "
              f"patch_size={self.patch_size}x{self.patch_size}")

        # Calculate actual channel count
        from model_config import get_channel_counts
        self.channel_counts = get_channel_counts(use_chelsa=False)  # CHELSA not supported yet

        print(f"  Channels: {self.channel_counts['n_condition_channels']} condition, "
              f"{N_OUT_CHANNELS_PRETRAIN} target")

    def get_shared_data(self):
        """Return loaded data dict so a second dataset can reuse it."""
        return {
            'coarse': self.coarse,
            'fine': self.fine,
            'static': self.static,
            'dates': self.dates,
            'locations': self.locations,
            'patch_size': self.patch_size,
            'norm_stats': self.norm_stats,
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """
        Get a single patch.

        Returns:
            coarse: (N_CONDITION_CHANNELS, H, W) tensor
            fine: (5, H, W) tensor
        """
        # Map idx to actual patch index
        patch_idx = self.indices[idx]

        # Load pre-extracted patch data
        coarse = self.coarse[patch_idx].copy()      # (5, H, W)
        fine = self.fine[patch_idx].copy()          # (5, H, W)
        static = self.static[patch_idx].copy()      # (4, H, W)

        # Static variables are already normalized during preprocessing
        # (coarse and fine are pre-normalized at init)
        # Stack: coarse (5) + static (4) = 9 channels
        condition = np.concatenate([coarse, static], axis=0)  # (9, H, W)

        # Apply augmentation if enabled
        if self.augment:
            condition, fine = self._augment(condition, fine)

        # Replace NaN with 0 in condition
        condition = np.nan_to_num(condition, nan=0.0)

        return (
            torch.from_numpy(condition.astype(np.float32)),
            torch.from_numpy(fine.astype(np.float32)),
        )

    def _augment(self, coarse, fine):
        """
        Apply random augmentations to both coarse and fine.

        Augmentations:
        - Random horizontal flip (50% chance)
        - Random vertical flip (50% chance)
        - Random 90° rotation (0°, 90°, 180°, 270°)
        """
        # Random horizontal flip
        if np.random.rand() > 0.5:
            coarse = np.flip(coarse, axis=2).copy()
            fine = np.flip(fine, axis=2).copy()

        # Random vertical flip
        if np.random.rand() > 0.5:
            coarse = np.flip(coarse, axis=1).copy()
            fine = np.flip(fine, axis=1).copy()

        # Random rotation (k * 90 degrees)
        k = np.random.randint(0, 4)
        if k > 0:
            coarse = np.rot90(coarse, k=k, axes=(1, 2)).copy()
            fine = np.rot90(fine, k=k, axes=(1, 2)).copy()

        return coarse, fine


if __name__ == "__main__":
    # Test the dataset
    print("Testing ClimateDatasetDaymet...")

    try:
        dataset = ClimateDatasetDaymet()
        print(f"Dataset length: {len(dataset)}")

        coarse, fine = dataset[0]
        print(f"Coarse shape: {coarse.shape}")
        print(f"Fine shape: {fine.shape}")
        print(f"Coarse dtype: {coarse.dtype}")
        print(f"Fine dtype: {fine.dtype}")
        print(f"Coarse NaN count: {torch.isnan(coarse).sum().item()}")
        print(f"Fine NaN count: {torch.isnan(fine).sum().item()}")
        print("TEST PASSED")
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
