#!/usr/bin/env python3
"""
ClimateDatasetDaymet: PyTorch Dataset for pre-training with DAYMET targets.

Loads paired ERA5-Land coarse + DAYMET fine data from processed directory.
Applies normalization from norm_stats.json.
Returns (coarse_tensor, fine_tensor) pairs.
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

from model_config import DAYMET_VARIABLES, N_CONDITION_CHANNELS, N_OUT_CHANNELS_PRETRAIN, N_STATIC_CHANNELS

DATA_DIR = SRC_DIR.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "pretrain"


class ClimateDatasetDaymet(Dataset):
    """
    PyTorch Dataset for pre-training with ERA5-Land -> DAYMET.

    Returns:
        coarse_tensor: (N_CONDITION_CHANNELS, H, W) - normalized ERA5-Land + static
        fine_tensor: (5, H, W) - normalized DAYMET targets (tmax, tmin, prcp, vp, srad)
    """

    def __init__(
        self,
        data_dir: Path = PROCESSED_DIR,
        norm_stats_path: Path = None,
        year: int = 2023,
        patch_size: int = None,
        random_patches: bool = True,
        augment: bool = True,
        patches_per_image: int = 1,
        use_chelsa: bool = False,
    ):
        """
        Initialize dataset.

        Args:
            data_dir: Path to processed/pretrain directory
            norm_stats_path: Path to norm_stats.json
            year: Year to load
            patch_size: If specified, extract random patches of this size
            random_patches: If True, randomly sample patch locations
            augment: If True, apply random augmentations (flips, rotations)
            patches_per_image: Number of patches to extract per image (increases dataset size)
            use_chelsa: If True, load and use CHELSA climate data as additional conditioning
        """
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.random_patches = random_patches
        self.augment = augment
        self.patches_per_image = patches_per_image
        self.use_chelsa = use_chelsa

        # Load normalization stats
        if norm_stats_path is None:
            norm_stats_path = self.data_dir.parent / "norm_stats.json"
        with open(norm_stats_path, 'r') as f:
            self.norm_stats = json.load(f)

        # Load coarse data (regridded ERA5-Land)
        coarse_file = self.data_dir / f"coarse_{year}.npz"
        if not coarse_file.exists():
            raise FileNotFoundError(f"Coarse data not found: {coarse_file}")

        coarse_data = np.load(coarse_file)
        self.coarse = {var: coarse_data[var] for var in DAYMET_VARIABLES}
        self.dates = coarse_data['dates']
        self.n_times = len(self.dates)

        # Load fine data (DAYMET)
        fine_file = self.data_dir / f"fine_{year}.npz"
        if not fine_file.exists():
            raise FileNotFoundError(f"Fine data not found: {fine_file}")

        fine_data = np.load(fine_file)
        self.fine = {var: fine_data[var] for var in DAYMET_VARIABLES}

        # Get spatial dimensions
        self.height = self.fine[DAYMET_VARIABLES[0]].shape[1]
        self.width = self.fine[DAYMET_VARIABLES[0]].shape[2]

        # Load static variables (geopotential, land-sea mask)
        self._load_static_vars()

        # Load CHELSA data if enabled
        if self.use_chelsa:
            self._load_chelsa_vars(year)

        # Effective dataset size with multiple patches per image
        self.effective_size = self.n_times * self.patches_per_image

        # Calculate actual channel count
        from model_config import get_channel_counts
        self.channel_counts = get_channel_counts(use_chelsa=self.use_chelsa)

        print(f"ClimateDatasetDaymet: {self.n_times} days, "
              f"{self.patches_per_image} patches/day = {self.effective_size} samples, "
              f"spatial {self.height}x{self.width}, "
              f"channels: {self.channel_counts['n_condition_channels']} condition")

        # Report static variables status
        self._report_static_vars()

    def _load_static_vars(self):
        """Load and normalize static variables."""
        era5_dir = DATA_DIR / "era5_pretrain"

        # Track which files were loaded
        self.static_sources = {}

        # Load geopotential (coarse resolution from ERA5)
        z_file = era5_dir / "era5_z_static.nc"
        if z_file.exists():
            import xarray as xr
            ds = xr.open_dataset(z_file)
            z = ds['z'].values.squeeze()  # Remove time dim
            ds.close()
            # Normalize
            z = (z - z.mean()) / (z.std() + 1e-8)
            self.z_static = z.astype(np.float32)
            self.static_sources['geopotential'] = 'ERA5'
        else:
            # Fallback: zeros
            self.z_static = np.zeros((5, 5), dtype=np.float32)
            self.static_sources['geopotential'] = 'zeros (fallback)'

        # Load land-sea mask (coarse resolution from ERA5)
        lsm_file = era5_dir / "era5_lsm_static.nc"
        if lsm_file.exists():
            import xarray as xr
            ds = xr.open_dataset(lsm_file)
            lsm = ds['lsm'].values.squeeze()
            ds.close()
            self.lsm_static = lsm.astype(np.float32)
            self.static_sources['land_sea_mask'] = 'ERA5'
        else:
            # Fallback: ones (all land)
            self.lsm_static = np.ones((5, 5), dtype=np.float32)
            self.static_sources['land_sea_mask'] = 'ones (fallback)'

        # Load 1km elevation (high-resolution DEM)
        elevation_file = DATA_DIR / "static" / "elevation_1km.npy"
        if elevation_file.exists():
            elevation = np.load(elevation_file)
            # Normalize
            elevation = (elevation - np.nanmean(elevation)) / (np.nanstd(elevation) + 1e-8)
            self.elevation_static = elevation.astype(np.float32)
            self.static_sources['elevation'] = f'Copernicus DEM 1km ({elevation.shape})'
        else:
            # Fallback: use geopotential as proxy (will be resized)
            self.elevation_static = self.z_static.copy()
            self.static_sources['elevation'] = 'geopotential (fallback)'

        # Load 1km land cover classification
        landcover_file = DATA_DIR / "static" / "landcover_1km.npy"
        if landcover_file.exists():
            landcover = np.load(landcover_file)
            # Normalize to 0-1 range if needed
            if landcover.max() > 1.0:
                landcover = landcover / landcover.max()
            self.landcover_static = landcover.astype(np.float32)
            self.static_sources['landcover'] = f'ESA WorldCover 1km ({landcover.shape})'
        else:
            # Fallback: use land-sea mask as proxy
            self.landcover_static = self.lsm_static.copy()
            self.static_sources['landcover'] = 'land-sea mask (fallback)'

    def _load_chelsa_vars(self, year):
        """Load CHELSA climate data for additional conditioning."""
        chelsa_file = DATA_DIR / "processed" / "chelsa" / f"chelsa_pretrain_{year}.npz"

        if not chelsa_file.exists():
            print(f"\n⚠️  WARNING: CHELSA data not found: {chelsa_file}")
            print("    Falling back to zeros. Run: cd data && python download_chelsa.py pretrain")
            # Create fallback zeros
            self.chelsa = {var: np.zeros((self.n_times, self.height, self.width), dtype=np.float32)
                          for var in ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']}
            self.chelsa_available = False
        else:
            chelsa_data = np.load(chelsa_file)
            self.chelsa = {var: chelsa_data[var] for var in ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']}
            self.chelsa_available = True
            print(f"✓ Loaded CHELSA data: {chelsa_file.name}")

    def _report_static_vars(self):
        """Print status of loaded static variables."""
        print(f"\nStatic Variables ({N_STATIC_CHANNELS} channels):")
        for var, source in self.static_sources.items():
            status = "✓" if "fallback" not in source else "⚠"
            print(f"  {status} {var:15s}: {source}")

        using_1km = all("fallback" not in s for s in [
            self.static_sources.get('elevation', ''),
            self.static_sources.get('landcover', '')
        ])

        if using_1km:
            print("  → Using high-resolution 1km static data")
        else:
            print("  → Using coarse fallback data (download 1km data for better quality)")
            print("  → Run: cd data && python download_static_data.py pretrain")

        if self.use_chelsa:
            chelsa_status = "✓" if self.chelsa_available else "⚠"
            print(f"\nCHELSA Variables (6 channels): {chelsa_status}")
            if not self.chelsa_available:
                print("  → Using zeros (fallback). Run: cd data && python download_chelsa.py pretrain")

    def __len__(self):
        return self.effective_size

    def __getitem__(self, idx):
        """
        Get a single sample.

        With patches_per_image > 1, multiple different patches can be extracted
        from the same day, increasing dataset diversity.

        Returns:
            coarse: (N_CONDITION_CHANNELS, H, W) tensor
            fine: (5, H, W) tensor
        """
        # Map idx to actual time index
        time_idx = idx // self.patches_per_image

        # Stack coarse variables (ERA5-Land)
        coarse_vars = []
        for var in DAYMET_VARIABLES:
            data = self.coarse[var][time_idx]  # (H, W)
            # Normalize
            mean = self.norm_stats['coarse'][var]['mean']
            std = self.norm_stats['coarse'][var]['std']
            data = (data - mean) / (std + 1e-8)
            coarse_vars.append(data)

        # Add CHELSA variables if enabled
        if self.use_chelsa:
            for var in ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']:
                data = self.chelsa[var][time_idx]  # (H, W)
                # Simple normalization (mean=0, std=1)
                data = (data - np.nanmean(data)) / (np.nanstd(data) + 1e-8)
                coarse_vars.append(data)

        # Add static variables (need to resize to match coarse spatial dims)
        z_resized = self._resize_to_match(self.z_static, coarse_vars[0].shape)
        lsm_resized = self._resize_to_match(self.lsm_static, coarse_vars[0].shape)
        elevation_resized = self._resize_to_match(self.elevation_static, coarse_vars[0].shape)
        landcover_resized = self._resize_to_match(self.landcover_static, coarse_vars[0].shape)
        coarse_vars.append(z_resized)
        coarse_vars.append(lsm_resized)
        coarse_vars.append(elevation_resized)
        coarse_vars.append(landcover_resized)

        coarse = np.stack(coarse_vars, axis=0)  # (9, H, W) or (15, H, W) with CHELSA

        # Stack fine variables
        fine_vars = []
        for var in DAYMET_VARIABLES:
            data = self.fine[var][time_idx]  # (H, W)
            # Normalize
            mean = self.norm_stats['fine'][var]['mean']
            std = self.norm_stats['fine'][var]['std']
            data = (data - mean) / (std + 1e-8)
            fine_vars.append(data)

        fine = np.stack(fine_vars, axis=0)  # (5, H, W)

        # Extract patch if specified
        if self.patch_size is not None:
            coarse, fine = self._extract_patch(coarse, fine)

        # Apply augmentation
        coarse, fine = self._augment(coarse, fine)

        # Replace NaN with 0 in coarse (should not affect loss)
        coarse = np.nan_to_num(coarse, nan=0.0)

        return torch.from_numpy(coarse), torch.from_numpy(fine)

    def _resize_to_match(self, arr, target_shape):
        """Resize array to match target shape using bilinear interpolation."""
        from scipy import ndimage
        zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
        return ndimage.zoom(arr, zoom_factors, order=1)

    def _extract_patch(self, coarse, fine):
        """Extract random or center patch of exactly patch_size x patch_size."""
        _, h, w = fine.shape

        # Ensure we don't sample patches that would extend beyond domain boundaries
        # This prevents non-square patches near edges (critical for rotation augmentation)
        max_top = max(0, h - self.patch_size)
        max_left = max(0, w - self.patch_size)

        if self.random_patches:
            top = np.random.randint(0, max_top + 1) if max_top > 0 else 0
            left = np.random.randint(0, max_left + 1) if max_left > 0 else 0
        else:
            top = max_top // 2
            left = max_left // 2

        # Extract exactly patch_size x patch_size
        fine_patch = fine[:, top:top+self.patch_size, left:left+self.patch_size]
        coarse_patch = coarse[:, top:top+self.patch_size, left:left+self.patch_size]

        return coarse_patch, fine_patch

    def _augment(self, coarse, fine):
        """
        Apply random augmentations to both coarse and fine.

        Augmentations:
        - Random horizontal flip (50% chance)
        - Random vertical flip (50% chance)
        - Random 90° rotation (0°, 90°, 180°, 270°)
        """
        if not self.augment:
            return coarse, fine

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
