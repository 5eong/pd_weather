#!/usr/bin/env python3
"""
Step 7: Preprocessing and dataset preparation.

Preprocess ERA5-Land and target data for training:
- Pretrain mode: Regrid ERA5-Land to DAYMET grid, compute daily aggregates
- SEA mode: Regrid ERA5-Land to station raster grid

Usage:
    python preprocess.py --mode pretrain
    python preprocess.py --mode sea
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy import ndimage
from tqdm import tqdm

# Add src to path for model_config
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import (
    DAYMET_VARIABLES,
    STATION_VARIABLES,
    ERA5_LAND_VARIABLE_INFO,
    PRETRAIN_YEARS,
    FINETUNE_YEARS,
    derive_tmax_from_hourly_t2m,
    derive_tmin_from_hourly_t2m,
    derive_prcp_from_era5_tp,
    derive_vp_from_dewpoint,
    derive_srad_from_ssrd,
)

DATA_DIR = Path(__file__).parent
PROCESSED_DIR = DATA_DIR / "processed"


def load_era5land_hourly(era5_dir: Path, year: int):
    """
    Load ERA5-Land hourly data for a year and aggregate to daily.

    Returns dict with daily variables: tmax, tmin, prcp, vp, srad
    """
    print(f"  Loading ERA5-Land hourly data for {year}...")

    # Load temperature and derive tmax/tmin
    t2m_file = era5_dir / f"era5land_t2m_{year}.nc"
    ds_t2m = xr.open_dataset(t2m_file)

    # Get coordinate names
    lat_coord = 'latitude' if 'latitude' in ds_t2m.coords else 'lat'
    lon_coord = 'longitude' if 'longitude' in ds_t2m.coords else 'lon'
    lats = ds_t2m[lat_coord].values
    lons = ds_t2m[lon_coord].values

    # Handle merged file structure: may have (time, valid_time, lat, lon)
    # where time=12 (months) and valid_time=8760 (hours in year)
    t2m_raw = ds_t2m['t2m'].values

    # Get valid_time for date extraction
    if 'valid_time' in ds_t2m.coords:
        times = ds_t2m['valid_time'].values
    else:
        times = ds_t2m['time'].values

    ds_t2m.close()

    # If data has extra dimension from monthly merge, collapse it
    if t2m_raw.ndim == 4:
        # Shape is (12, 8760, lat, lon) - take nanmax across month dim
        print(f"    Detected monthly-merged structure {t2m_raw.shape}, collapsing...")
        t2m = np.nanmax(t2m_raw, axis=0)  # (8760, lat, lon)
    else:
        t2m = t2m_raw

    # Convert times to dates
    dates = np.unique(times.astype('datetime64[D]'))
    n_days = len(dates)

    print(f"    {n_days} days of data")
    print(f"    Grid: {len(lats)} x {len(lons)}")
    print(f"    Hourly array shape: {t2m.shape}")

    # Initialize daily arrays
    daily = {
        'tmax': np.zeros((n_days, len(lats), len(lons)), dtype=np.float32),
        'tmin': np.zeros((n_days, len(lats), len(lons)), dtype=np.float32),
        'prcp': np.zeros((n_days, len(lats), len(lons)), dtype=np.float32),
        'vp': np.zeros((n_days, len(lats), len(lons)), dtype=np.float32),
        'srad': np.zeros((n_days, len(lats), len(lons)), dtype=np.float32),
        'dates': dates,
        'lats': lats,
        'lons': lons,
    }

    # Aggregate temperature to daily tmax/tmin
    print("    Computing daily tmax/tmin from hourly t2m...")
    hours_per_day = len(times) // n_days
    t2m_daily = t2m.reshape(n_days, hours_per_day, len(lats), len(lons))

    daily['tmax'] = np.max(t2m_daily, axis=1) - 273.15  # K to C
    daily['tmin'] = np.min(t2m_daily, axis=1) - 273.15  # K to C

    del t2m, t2m_daily

    # Helper to load and collapse monthly-merged structure
    def load_and_collapse(fpath, var_name):
        ds = xr.open_dataset(fpath)
        arr = ds[var_name].values
        ds.close()
        if arr.ndim == 4:
            return np.nanmax(arr, axis=0)
        return arr

    # Load and aggregate precipitation
    print("    Computing daily prcp from hourly tp...")
    tp_file = era5_dir / f"era5land_tp_{year}.nc"
    tp = load_and_collapse(tp_file, 'tp')
    tp_daily = tp.reshape(n_days, hours_per_day, len(lats), len(lons))
    # ERA5 tp is accumulated, so take max (final daily accumulation)
    daily['prcp'] = np.nanmax(tp_daily, axis=1) * 1000  # m to mm
    del tp, tp_daily

    # Load and aggregate dewpoint -> vp
    print("    Computing daily vp from hourly d2m...")
    d2m_file = era5_dir / f"era5land_d2m_{year}.nc"
    d2m = load_and_collapse(d2m_file, 'd2m')
    d2m_daily = d2m.reshape(n_days, hours_per_day, len(lats), len(lons))
    mean_d2m = np.nanmean(d2m_daily, axis=1)  # Daily mean dewpoint in K
    Td_celsius = mean_d2m - 273.15
    daily['vp'] = 611.2 * np.exp(17.67 * Td_celsius / (Td_celsius + 243.5))
    del d2m, d2m_daily, mean_d2m

    # Load and aggregate solar radiation
    print("    Computing daily srad from hourly ssrd...")
    ssrd_file = era5_dir / f"era5land_ssrd_{year}.nc"
    ssrd = load_and_collapse(ssrd_file, 'ssrd')
    ssrd_daily = ssrd.reshape(n_days, hours_per_day, len(lats), len(lons))
    # ERA5 ssrd is accumulated, so take max (final daily accumulation)
    daily['srad'] = np.nanmax(ssrd_daily, axis=1) / 86400  # J/m² to W/m²
    del ssrd, ssrd_daily

    return daily


def load_daymet(daymet_dir: Path, year: int):
    """Load DAYMET data for a year."""
    print(f"  Loading DAYMET data for {year}...")

    data = {}
    for var in DAYMET_VARIABLES:
        fpath = daymet_dir / f"daymet_{var}_{year}.nc"
        if not fpath.exists():
            raise FileNotFoundError(f"DAYMET file not found: {fpath}")

        ds = xr.open_dataset(fpath)
        data[var] = ds[var].values  # (time, y, x)

        if 'lats' not in data:
            data['lats'] = ds['lat'].values if 'lat' in ds.coords else None
            data['lons'] = ds['lon'].values if 'lon' in ds.coords else None
            data['x'] = ds['x'].values
            data['y'] = ds['y'].values
            data['times'] = ds['time'].values

        ds.close()
        print(f"    {var}: shape {data[var].shape}")

    return data


def regrid_bilinear(src_data, src_lats, src_lons, dst_lats, dst_lons):
    """
    Regrid data using bilinear interpolation.

    Args:
        src_data: Source data array (..., lat, lon)
        src_lats, src_lons: Source coordinates (1D, assume regular grid)
        dst_lats, dst_lons: Destination coordinates (can be 1D or 2D)

    Returns:
        Regridded data array
    """
    from scipy.interpolate import RegularGridInterpolator

    # Ensure source is regular grid (descending lat, ascending lon)
    src_lats = np.sort(src_lats)[::-1]  # Descending
    src_lons = np.sort(src_lons)

    # Handle multi-dimensional case
    orig_shape = src_data.shape
    spatial_shape = orig_shape[-2:]

    if len(orig_shape) > 2:
        # Flatten leading dimensions
        flat_data = src_data.reshape(-1, *spatial_shape)
    else:
        flat_data = src_data[np.newaxis, ...]

    # Build interpolator for each slice
    results = []
    for i in range(len(flat_data)):
        interp = RegularGridInterpolator(
            (src_lats, src_lons),
            flat_data[i],
            method='linear',
            bounds_error=False,
            fill_value=np.nan,
        )

        # Create destination grid
        if dst_lats.ndim == 1 and dst_lons.ndim == 1:
            # Regular grid
            dst_lat_grid, dst_lon_grid = np.meshgrid(dst_lats, dst_lons, indexing='ij')
        else:
            # Already 2D
            dst_lat_grid = dst_lats
            dst_lon_grid = dst_lons

        points = np.stack([dst_lat_grid.ravel(), dst_lon_grid.ravel()], axis=-1)
        regridded = interp(points).reshape(dst_lat_grid.shape)
        results.append(regridded)

    results = np.stack(results, axis=0)

    if len(orig_shape) > 2:
        new_shape = orig_shape[:-2] + results.shape[-2:]
        results = results.reshape(new_shape)
    else:
        results = results[0]

    return results


def compute_normalization_stats(data_dict, variables):
    """
    Compute per-variable mean and std for normalization.

    Args:
        data_dict: Dict mapping variable name to data array
        variables: List of variable names to compute stats for

    Returns:
        Dict with mean and std for each variable
    """
    stats = {}
    for var in variables:
        if var in data_dict:
            arr = data_dict[var]
            valid = arr[np.isfinite(arr)]
            stats[var] = {
                'mean': float(np.mean(valid)),
                'std': float(np.std(valid)),
            }
    return stats


def extract_patches_pretrain(coarse, fine, patch_size=128, patches_per_day=8):
    """
    Extract random patches for pre-training.

    Args:
        coarse: Dict of coarse variables (T, H, W)
        fine: Dict of fine variables (T, H, W)
        patch_size: Size of patches to extract
        patches_per_day: Number of patches to extract per day

    Returns:
        Dict with patches and metadata
    """
    from model_config import DAYMET_VARIABLES

    n_days = coarse[DAYMET_VARIABLES[0]].shape[0]
    _, h, w = coarse[DAYMET_VARIABLES[0]].shape

    print(f"  Extracting patches: {patch_size}x{patch_size}, {patches_per_day} per day")
    print(f"  Total patches: {n_days * patches_per_day}")
    print(f"  Domain size: {h} × {w}")

    # Pre-allocate arrays for patches
    n_total_patches = n_days * patches_per_day
    n_vars = len(DAYMET_VARIABLES)

    patches_coarse = np.zeros((n_total_patches, n_vars, patch_size, patch_size), dtype=np.float32)
    patches_fine = np.zeros((n_total_patches, n_vars, patch_size, patch_size), dtype=np.float32)
    patch_dates = []
    patch_locations = []  # (day_idx, top, left)

    patch_idx = 0
    for day_idx in tqdm(range(n_days), desc="Extracting patches"):
        for _ in range(patches_per_day):
            # Extract random patch
            max_top = max(0, h - patch_size)
            max_left = max(0, w - patch_size)

            if max_top > 0:
                top = np.random.randint(0, max_top + 1)
            else:
                top = 0

            if max_left > 0:
                left = np.random.randint(0, max_left + 1)
            else:
                left = 0

            # Extract patches for all variables
            for v, var in enumerate(DAYMET_VARIABLES):
                patches_coarse[patch_idx, v] = coarse[var][day_idx, top:top+patch_size, left:left+patch_size]
                patches_fine[patch_idx, v] = fine[var][day_idx, top:top+patch_size, left:left+patch_size]

            # Store metadata
            patch_dates.append(day_idx)
            patch_locations.append((day_idx, top, left))

            patch_idx += 1

    return {
        'coarse': patches_coarse,
        'fine': patches_fine,
        'dates': np.array(patch_dates, dtype=np.int32),
        'locations': np.array(patch_locations, dtype=np.int32),
    }


def extract_patches_finetune(coarse, station_raster, station_mask, static_vars,
                             patch_size=128, patches_per_day=8):
    """
    Extract patches using spatial blocking to prevent data leakage.

    Divides domain into 128×128 grid cells, assigns unique ID to each cell,
    and extracts patches from within cells. Train/val split will be done by
    grid cell ID to ensure no station appears in both sets.

    Args:
        coarse: Dict of coarse variables (T, H, W)
        station_raster: Station observations (T, V, H, W)
        station_mask: Boolean mask of station locations (H, W)
        static_vars: Dict of static variables (H, W)
        patch_size: Size of patches to extract (e.g., 96x96)
        patches_per_day: Number of grid cells to sample per day

    Returns:
        Dict with patches, indices, metadata, and grid_cell_ids
    """
    from model_config import STATION_VARIABLES

    n_days = station_raster.shape[0]
    _, h, w = coarse[STATION_VARIABLES[0]].shape

    # Divide domain into 128×128 grid cells
    GRID_CELL_SIZE = 128
    n_grid_rows = (h + GRID_CELL_SIZE - 1) // GRID_CELL_SIZE  # Ceiling division
    n_grid_cols = (w + GRID_CELL_SIZE - 1) // GRID_CELL_SIZE

    print(f"  Domain size: {h}×{w} pixels")
    print(f"  Grid cells: {n_grid_rows}×{n_grid_cols} = {n_grid_rows * n_grid_cols} cells of {GRID_CELL_SIZE}×{GRID_CELL_SIZE}")
    print(f"  Patch size: {patch_size}×{patch_size}")
    print(f"  Grid cells to sample per day: {patches_per_day}")

    # Build mapping: grid_cell_id -> list of station indices in that cell
    station_rows, station_cols = np.where(station_mask)
    n_stations = len(station_rows)

    grid_cell_stations = {}  # grid_cell_id -> [(station_row, station_col), ...]
    for station_idx in range(n_stations):
        row, col = station_rows[station_idx], station_cols[station_idx]
        grid_row = row // GRID_CELL_SIZE
        grid_col = col // GRID_CELL_SIZE
        grid_cell_id = grid_row * n_grid_cols + grid_col

        if grid_cell_id not in grid_cell_stations:
            grid_cell_stations[grid_cell_id] = []
        grid_cell_stations[grid_cell_id].append((row, col))

    # Get list of grid cells that contain stations
    valid_grid_cells = list(grid_cell_stations.keys())
    n_valid_cells = len(valid_grid_cells)

    print(f"  Grid cells with stations: {n_valid_cells}/{n_grid_rows * n_grid_cols}")
    print(f"  Total stations: {n_stations}")
    print(f"  Total patches: {n_days * patches_per_day}")

    # Pre-allocate arrays for patches
    n_total_patches = n_days * patches_per_day
    n_coarse_vars = len(STATION_VARIABLES) + 1  # +1 for srad placeholder
    n_static_vars = len(static_vars)
    n_target_vars = station_raster.shape[1]

    patches_coarse = np.zeros((n_total_patches, n_coarse_vars, patch_size, patch_size), dtype=np.float32)
    patches_target = np.zeros((n_total_patches, n_target_vars, patch_size, patch_size), dtype=np.float32)
    patches_mask = np.zeros((n_total_patches, patch_size, patch_size), dtype=bool)
    patches_static = np.zeros((n_total_patches, n_static_vars, patch_size, patch_size), dtype=np.float32)
    patch_dates = []
    patch_locations = []  # (day_idx, center_row, center_col)
    patch_grid_cells = []  # Grid cell ID for spatial blocking

    patch_idx = 0
    for day_idx in tqdm(range(n_days), desc="Extracting patches"):
        for _ in range(patches_per_day):
            # Randomly select a grid cell that contains stations
            grid_cell_id = valid_grid_cells[np.random.randint(n_valid_cells)]

            # Get grid cell boundaries
            grid_row = grid_cell_id // n_grid_cols
            grid_col = grid_cell_id % n_grid_cols
            cell_top = grid_row * GRID_CELL_SIZE
            cell_left = grid_col * GRID_CELL_SIZE
            cell_bottom = min(cell_top + GRID_CELL_SIZE, h)
            cell_right = min(cell_left + GRID_CELL_SIZE, w)
            cell_h = cell_bottom - cell_top
            cell_w = cell_right - cell_left

            # Randomly select a station within this grid cell
            stations_in_cell = grid_cell_stations[grid_cell_id]
            station_row, station_col = stations_in_cell[np.random.randint(len(stations_in_cell))]

            # Extract patch centered on station, constrained to stay within grid cell
            # Calculate ideal patch bounds centered on station
            top = station_row - patch_size // 2
            left = station_col - patch_size // 2

            # Constrain patch to stay within grid cell
            if top < cell_top:
                top = cell_top
            if left < cell_left:
                left = cell_left
            if top + patch_size > cell_bottom:
                top = max(cell_top, cell_bottom - patch_size)
            if left + patch_size > cell_right:
                left = max(cell_left, cell_right - patch_size)

            # If grid cell is smaller than patch size, extract what we can and pad
            actual_h = min(patch_size, cell_h)
            actual_w = min(patch_size, cell_w)

            # Extract coarse patch (all variables)
            for v, var in enumerate(STATION_VARIABLES):
                patch_data = coarse[var][day_idx, top:top+actual_h, left:left+actual_w]
                patches_coarse[patch_idx, v, :actual_h, :actual_w] = patch_data
            # Add srad placeholder (zeros)
            patches_coarse[patch_idx, n_coarse_vars-1] = 0.0

            # Extract target patch
            target_data = station_raster[day_idx, :, top:top+actual_h, left:left+actual_w]
            patches_target[patch_idx, :, :actual_h, :actual_w] = target_data

            # Extract mask patch
            mask_data = station_mask[top:top+actual_h, left:left+actual_w]
            patches_mask[patch_idx, :actual_h, :actual_w] = mask_data

            # Extract static patches
            for v, (var, data) in enumerate(static_vars.items()):
                static_data = data[top:top+actual_h, left:left+actual_w]
                patches_static[patch_idx, v, :actual_h, :actual_w] = static_data

            # Store metadata
            patch_dates.append(day_idx)
            patch_locations.append((day_idx, station_row, station_col))
            patch_grid_cells.append(grid_cell_id)

            patch_idx += 1

    return {
        'coarse': patches_coarse,
        'target': patches_target,
        'mask': patches_mask,
        'static': patches_static,
        'dates': np.array(patch_dates, dtype=np.int32),
        'locations': np.array(patch_locations, dtype=np.int32),
        'grid_cell_ids': np.array(patch_grid_cells, dtype=np.int32),
    }


def preprocess_pretrain():
    """Preprocess data for pre-training (ERA5-Land -> DAYMET)."""
    print("\n" + "=" * 60)
    print("PREPROCESSING: Pre-training Data (ERA5-Land -> DAYMET)")
    print("=" * 60)
    print(f"Years to process: {PRETRAIN_YEARS[0]}-{PRETRAIN_YEARS[1]}")
    print(f"Variables: {', '.join(DAYMET_VARIABLES)}")
    print("=" * 60)

    era5_dir = DATA_DIR / "era5_pretrain"
    daymet_dir = DATA_DIR / "daymet"
    output_dir = PROCESSED_DIR / "pretrain"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check input data exists
    if not era5_dir.exists():
        print(f"[ERROR] ERA5-Land directory not found: {era5_dir}")
        return False
    if not daymet_dir.exists():
        print(f"[ERROR] DAYMET directory not found: {daymet_dir}")
        return False

    # Use years from config
    year = PRETRAIN_YEARS[0]  # Use first year (currently 2023)
    print(f"\nProcessing year: {year}")

    # Load DAYMET to get target grid
    print("\n--- Loading DAYMET ---")
    daymet = load_daymet(daymet_dir, year)

    # Load ERA5-Land
    print("\n--- Loading and Aggregating ERA5-Land ---")
    era5 = load_era5land_hourly(era5_dir, year)

    # Regrid ERA5-Land to DAYMET grid
    print("\n--- Regridding ERA5-Land to DAYMET Grid ---")

    # DAYMET uses Lambert projection with x/y in meters
    # We need to regrid using the lat/lon coordinates
    if daymet['lats'] is None:
        print("  [ERROR] DAYMET lat/lon coordinates not found")
        return False

    dst_lats = daymet['lats']  # 2D array
    dst_lons = daymet['lons']  # 2D array

    regridded_era5 = {}
    for var in tqdm(DAYMET_VARIABLES, desc="Regridding variables"):
        print(f"  {var}...", end=' ', flush=True)
        regridded_era5[var] = regrid_bilinear(
            era5[var], era5['lats'], era5['lons'],
            dst_lats, dst_lons
        )
        print(f"Done ({regridded_era5[var].shape})")

    # Compute normalization statistics from ERA5-Land coarse data
    print("\n--- Computing Normalization Statistics ---")
    coarse_stats = compute_normalization_stats(era5, DAYMET_VARIABLES)
    fine_stats = compute_normalization_stats(daymet, DAYMET_VARIABLES)

    norm_stats = {
        'coarse': coarse_stats,
        'fine': fine_stats,
    }

    norm_file = PROCESSED_DIR / "norm_stats.json"
    with open(norm_file, 'w') as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  Saved: {norm_file}")

    for var in DAYMET_VARIABLES:
        print(f"    {var}: coarse mean={coarse_stats[var]['mean']:.2f}, std={coarse_stats[var]['std']:.2f}")
        print(f"         fine mean={fine_stats[var]['mean']:.2f}, std={fine_stats[var]['std']:.2f}")

    # Extract and save patches
    print("\n--- Extracting Patches ---")

    # Get patch config from train_config
    import yaml
    config_path = SRC_DIR / "train_config.yaml"
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)

    patch_size = train_config['pretrain'].get('patch_size', 128)
    patches_per_day = train_config['pretrain'].get('patches_per_image', 8)

    # Extract patches
    patches = extract_patches_pretrain(
        regridded_era5,
        daymet,
        patch_size=patch_size,
        patches_per_day=patches_per_day
    )

    # Save patches
    patches_file = output_dir / f"patches_{year}.npz"
    print(f"\n  Saving {len(patches['dates'])} patches...")
    np.savez_compressed(
        patches_file,
        coarse=patches['coarse'],
        fine=patches['fine'],
        dates=patches['dates'],
        locations=patches['locations'],
        patch_size=patch_size,
    )
    print(f"  Saved patches: {patches_file}")
    print(f"  Patch file size: {patches_file.stat().st_size / 1024**3:.2f} GB")

    # Save processed data (full domain - for backwards compatibility)
    print("\n--- Saving Full Domain Data ---")

    # Save coarse (regridded ERA5-Land)
    coarse_file = output_dir / f"coarse_{year}.npz"
    np.savez_compressed(
        coarse_file,
        **{var: regridded_era5[var].astype(np.float32) for var in DAYMET_VARIABLES},
        dates=era5['dates'],
    )
    print(f"  Saved coarse: {coarse_file}")

    # Save fine (DAYMET)
    fine_file = output_dir / f"fine_{year}.npz"
    np.savez_compressed(
        fine_file,
        **{var: daymet[var].astype(np.float32) for var in DAYMET_VARIABLES},
        dates=daymet['times'].astype('datetime64[D]'),
    )
    print(f"  Saved fine: {fine_file}")

    # Create sanity check visualization
    print("\n--- Creating Sanity Check Visualization ---")
    create_sanity_check_plot(regridded_era5, daymet, output_dir.parent / "pretrain_sanity_check.png")

    print("\n[DONE] Pre-training preprocessing complete")
    return True


def preprocess_finetune():
    """Preprocess data for fine-tuning."""
    print("\n" + "=" * 60)
    print("PREPROCESSING: Finetune Data (ERA5-Land -> Stations)")
    print("=" * 60)
    print(f"Years to process: {FINETUNE_YEARS[0]}-{FINETUNE_YEARS[1]}")
    print(f"Variables: {', '.join(STATION_VARIABLES)}")
    print("=" * 60)

    era5_dir = DATA_DIR / "era5_finetune"
    stations_dir = DATA_DIR / "stations"
    output_dir = PROCESSED_DIR / "finetune"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check input data exists
    if not era5_dir.exists():
        print(f"[ERROR] ERA5-Land finetune directory not found: {era5_dir}")
        print("  Run download_era5land.py --mode finetune first")
        return False

    # Load station grid info
    grid_info = np.load(stations_dir / "grid_info.npz", allow_pickle=True)
    dst_lats = grid_info['lats']  # 1D, descending
    dst_lons = grid_info['lons']  # 1D, ascending
    station_dates = grid_info['dates']

    print(f"  Target grid: {len(dst_lats)} x {len(dst_lons)}")
    print(f"  Station date range: {station_dates[0]} to {station_dates[-1]}")

    # Load normalization stats (from pretrain, don't recompute)
    norm_file = PROCESSED_DIR / "norm_stats.json"
    if not norm_file.exists():
        print(f"[ERROR] Normalization stats not found: {norm_file}")
        print("  Run preprocess.py --mode pretrain first")
        return False

    with open(norm_file, 'r') as f:
        norm_stats = json.load(f)
    print(f"  Loaded normalization stats from: {norm_file}")

    # Process each year with memory-efficient chunking
    print("\n--- Processing Years (Memory-Efficient Mode) ---")

    # First pass: determine total number of days
    total_days = 0
    years_to_process = []
    for year in range(FINETUNE_YEARS[0], FINETUNE_YEARS[1] + 1):
        era5_file = era5_dir / f"era5land_t2m_{year}.nc"
        if era5_file.exists():
            years_to_process.append(year)
            # Estimate 365 days per year (366 for leap years)
            total_days += 366 if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0) else 365

    if not years_to_process:
        print("[ERROR] No data files found")
        return False

    print(f"  Processing years: {years_to_process}")
    print(f"  Estimated total days: {total_days}")

    # Initialize output arrays
    all_coarse = {
        var: np.zeros((total_days, len(dst_lats), len(dst_lons)), dtype=np.float32)
        for var in STATION_VARIABLES
    }
    all_dates = []

    # Process each year and variable separately to save memory
    day_offset = 0
    for year in years_to_process:
        print(f"\n--- Year {year} ---")
        era5 = load_era5land_hourly(era5_dir, year)
        n_days = len(era5['dates'])

        # Process each variable separately (memory efficient)
        for var in STATION_VARIABLES:
            print(f"  Regridding {var}... ", end='', flush=True)

            # Process in chunks of 30 days to reduce memory usage
            chunk_size = 30
            for chunk_start in range(0, n_days, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n_days)
                chunk_data = era5[var][chunk_start:chunk_end]

                # Regrid this chunk
                regridded_chunk = regrid_bilinear(
                    chunk_data, era5['lats'], era5['lons'],
                    dst_lats, dst_lons
                )

                # Store in output array
                all_coarse[var][day_offset + chunk_start:day_offset + chunk_end] = regridded_chunk

            print(f"Done ({n_days} days)")

        # Store dates
        all_dates.extend(era5['dates'])
        day_offset += n_days

        # Free memory
        del era5

    # Trim arrays to actual size
    all_dates = np.array(all_dates)
    actual_days = len(all_dates)
    if actual_days < total_days:
        for var in STATION_VARIABLES:
            all_coarse[var] = all_coarse[var][:actual_days]

    print(f"\nTotal days processed: {actual_days}")
    for var in STATION_VARIABLES:
        print(f"  {var}: {all_coarse[var].shape}")

    # Load station data for patch extraction
    print("\n--- Loading Station Data for Patch Extraction ---")
    station_raster_file = stations_dir / "station_raster.npy"
    station_mask_file = stations_dir / "station_mask.npy"

    if not station_raster_file.exists() or not station_mask_file.exists():
        print(f"[WARN] Station data not found. Skipping patch extraction.")
        print("  Run: cd data && python download_stations.py")
        station_raster = None
        station_mask = None
    else:
        station_raster = np.load(station_raster_file)  # (T, V, H, W)
        station_mask = np.load(station_mask_file)  # (H, W)
        print(f"  Station raster: {station_raster.shape}")
        print(f"  Station mask: {station_mask.shape}, {station_mask.sum()} stations")

    # Load and crop static variables
    print("\n--- Loading Static Variables ---")
    from model_config import FINETUNE_TRAINING_DOMAIN

    # Load static variables at full resolution
    static_vars_full = {}

    # Load elevation
    elevation_file = DATA_DIR / "static" / "elevation_1km_sea.npy"
    if elevation_file.exists():
        elevation = np.load(elevation_file)
        elevation = (elevation - np.nanmean(elevation)) / (np.nanstd(elevation) + 1e-8)
        static_vars_full['elevation'] = elevation.astype(np.float32)
        print(f"  Loaded elevation: {elevation.shape}")
    else:
        print("  [WARN] elevation_1km_sea.npy not found, using zeros")
        static_vars_full['elevation'] = np.zeros_like(dst_lats, dtype=np.float32)

    # Load landcover
    landcover_file = DATA_DIR / "static" / "landcover_1km_sea.npy"
    if landcover_file.exists():
        landcover = np.load(landcover_file)
        if landcover.max() > 1.0:
            landcover = landcover / landcover.max()
        static_vars_full['landcover'] = landcover.astype(np.float32)
        print(f"  Loaded landcover: {landcover.shape}")
    else:
        print("  [WARN] landcover_1km_sea.npy not found, using zeros")
        static_vars_full['landcover'] = np.zeros_like(dst_lats, dtype=np.float32)

    # Load ERA5 static variables (geopotential, land-sea mask)
    era5_dir = DATA_DIR / "era5_finetune"

    # Geopotential
    z_file = era5_dir / "era5_z_static.nc"
    if z_file.exists():
        ds = xr.open_dataset(z_file)
        z = ds['z'].values.squeeze()
        # Extract coordinates before closing
        z_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        z_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()

        z = (z - z.mean()) / (z.std() + 1e-8)
        # Resize to match dst grid
        from scipy.interpolate import RegularGridInterpolator
        z_interp = RegularGridInterpolator(
            (z_lats[::-1], z_lons),
            z[::-1],
            method='linear',
            bounds_error=False,
            fill_value=0.0
        )
        dst_lat_grid, dst_lon_grid = np.meshgrid(dst_lats, dst_lons, indexing='ij')
        points = np.stack([dst_lat_grid.ravel(), dst_lon_grid.ravel()], axis=-1)
        z_regridded = z_interp(points).reshape(dst_lat_grid.shape).astype(np.float32)
        static_vars_full['geopotential'] = z_regridded
        print(f"  Loaded geopotential: {z_regridded.shape}")
    else:
        print("  [WARN] geopotential not found, using zeros")
        static_vars_full['geopotential'] = np.zeros((len(dst_lats), len(dst_lons)), dtype=np.float32)

    # Land-sea mask
    lsm_file = era5_dir / "era5_lsm_static.nc"
    if lsm_file.exists():
        ds = xr.open_dataset(lsm_file)
        lsm = ds['lsm'].values.squeeze()
        # Extract coordinates before closing
        lsm_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        lsm_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()

        # Resize to match dst grid
        lsm_interp = RegularGridInterpolator(
            (lsm_lats[::-1], lsm_lons),
            lsm[::-1],
            method='linear',
            bounds_error=False,
            fill_value=1.0
        )
        lsm_regridded = lsm_interp(points).reshape(dst_lat_grid.shape).astype(np.float32)
        static_vars_full['land_sea_mask'] = lsm_regridded
        print(f"  Loaded land-sea mask: {lsm_regridded.shape}")
    else:
        print("  [WARN] land-sea mask not found, using ones")
        static_vars_full['land_sea_mask'] = np.ones((len(dst_lats), len(dst_lons)), dtype=np.float32)

    # Extract and save patches (using full domain)
    if station_raster is not None and station_mask.sum() > 0:
        print("\n--- Extracting Patches ---")

        # Get patch config from train_config
        import yaml
        config_path = SRC_DIR / "train_config.yaml"
        with open(config_path, 'r') as f:
            train_config = yaml.safe_load(f)

        patch_size = train_config['finetune'].get('patch_size', 128)
        patches_per_day = train_config['finetune'].get('patches_per_image', 8)

        # Verify station raster matches days
        if station_raster.shape[0] != actual_days:
            print(f"  [WARN] Station raster days ({station_raster.shape[0]}) != coarse days ({actual_days})")
            min_days = min(station_raster.shape[0], actual_days)
            station_raster = station_raster[:min_days]
            for var in STATION_VARIABLES:
                all_coarse[var] = all_coarse[var][:min_days]
            actual_days = min_days

        # Extract patches
        patches = extract_patches_finetune(
            all_coarse,
            station_raster,
            station_mask,
            static_vars_full,
            patch_size=patch_size,
            patches_per_day=patches_per_day
        )

        # Save patches
        patches_file = output_dir / "patches.npz"
        print(f"\n  Saving {len(patches['dates'])} patches...")
        np.savez_compressed(
            patches_file,
            coarse=patches['coarse'],
            target=patches['target'],
            mask=patches['mask'],
            static=patches['static'],
            dates=patches['dates'],
            locations=patches['locations'],
            grid_cell_ids=patches['grid_cell_ids'],
            patch_size=patch_size,
        )
        print(f"  Saved patches: {patches_file}")
        print(f"  Patch file size: {patches_file.stat().st_size / 1024**3:.2f} GB")
    else:
        print("\n[SKIP] No station data available for patch extraction")

    # Save processed data (full domain - for backwards compatibility)
    print("\n--- Saving Full Domain Data ---")
    coarse_file = output_dir / "coarse.npz"
    np.savez_compressed(
        coarse_file,
        **all_coarse,
        dates=all_dates,
        lats=dst_lats,
        lons=dst_lons,
    )
    print(f"  Saved: {coarse_file}")

    print("\n[DONE] SEA preprocessing complete")
    return True


def create_sanity_check_plot(coarse, fine, output_path):
    """Create visualization comparing coarse and fine data."""
    fig, axes = plt.subplots(5, 2, figsize=(12, 20))

    variables = DAYMET_VARIABLES
    t = 180  # Mid-year timestep

    for i, var in enumerate(variables):
        # Coarse (regridded ERA5-Land)
        ax = axes[i, 0]
        c_data = coarse[var][t]
        vmin, vmax = np.nanpercentile(c_data, [2, 98])
        im = ax.imshow(c_data, vmin=vmin, vmax=vmax, cmap='viridis')
        ax.set_title(f'{var} - Coarse (ERA5-Land regridded)')
        ax.set_aspect('equal')
        plt.colorbar(im, ax=ax)

        # Fine (DAYMET)
        ax = axes[i, 1]
        f_data = fine[var][t]
        im = ax.imshow(f_data, vmin=vmin, vmax=vmax, cmap='viridis')
        ax.set_title(f'{var} - Fine (DAYMET)')
        ax.set_aspect('equal')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess climate data")
    parser.add_argument("--mode", required=True, choices=['pretrain', 'finetune'],
                       help="Preprocessing mode")

    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == 'pretrain':
        success = preprocess_pretrain()
    elif args.mode == 'finetune':
        success = preprocess_finetune()
    else:
        print(f"Unknown mode: {args.mode}")
        success = False

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
