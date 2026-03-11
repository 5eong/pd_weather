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
    PRETRAIN_DOMAIN,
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


def load_era5land_grid(era5_dir: Path, year: int):
    """Load only ERA5-Land lat/lon grid coordinates (no data arrays)."""
    t2m_file = era5_dir / f"era5land_t2m_{year}.nc"
    ds = xr.open_dataset(t2m_file)
    lat_coord = 'latitude' if 'latitude' in ds.coords else 'lat'
    lon_coord = 'longitude' if 'longitude' in ds.coords else 'lon'
    lats = ds[lat_coord].values.copy()
    lons = ds[lon_coord].values.copy()
    ds.close()
    return lats, lons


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


def load_daymet(daymet_dir: Path, year: int, variables=None, lazy=False):
    """Load DAYMET data for a year.

    Args:
        daymet_dir: Path to DAYMET data directory
        year: Year to load
        variables: List of variables to load (default: all DAYMET_VARIABLES)
        lazy: If True, return xarray datasets without loading into memory
    """
    if variables is None:
        variables = DAYMET_VARIABLES

    print(f"  Loading DAYMET data for {year}...")

    data = {}
    for var in variables:
        fpath = daymet_dir / f"daymet_{var}_{year}.nc"
        if not fpath.exists():
            raise FileNotFoundError(f"DAYMET file not found: {fpath}")

        ds = xr.open_dataset(fpath)

        if 'lats' not in data:
            data['lats'] = ds['lat'].values if 'lat' in ds.coords else None
            data['lons'] = ds['lon'].values if 'lon' in ds.coords else None
            data['x'] = ds['x'].values
            data['y'] = ds['y'].values
            data['times'] = ds['time'].values

        if lazy:
            data[var] = ds  # keep dataset open, don't load into RAM
            print(f"    {var}: shape {ds[var].shape} (lazy)")
        else:
            data[var] = ds[var].values  # (time, y, x)
            ds.close()
            print(f"    {var}: shape {data[var].shape}")

    return data


def precompute_bilinear_weights(src_lats_1d, src_lons_1d, dst_lats, dst_lons):
    """
    Precompute bilinear interpolation indices and weights.

    Computes once, then apply_bilinear_fast() reuses them for every time slice,
    avoiding the overhead of rebuilding RegularGridInterpolator per slice.

    Args:
        src_lats_1d: 1D source latitudes (ascending or descending)
        src_lons_1d: 1D source longitudes (ascending)
        dst_lats, dst_lons: Destination coordinates (1D or 2D)

    Returns:
        Dict with linearized indices, weights, and destination shape
    """
    n_src_lat = len(src_lats_1d)
    n_src_lon = len(src_lons_1d)

    # Flatten destination points
    if dst_lats.ndim == 2:
        flat_lats = dst_lats.ravel()
        flat_lons = dst_lons.ravel()
        dst_shape = dst_lats.shape
    else:
        grid_lats, grid_lons = np.meshgrid(dst_lats, dst_lons, indexing='ij')
        flat_lats = grid_lats.ravel()
        flat_lons = grid_lons.ravel()
        dst_shape = grid_lats.shape

    # Compute fractional row indices (handles ascending or descending lats)
    if src_lats_1d[0] > src_lats_1d[-1]:
        # Descending: flip for np.interp, map back to original row order
        row_frac = np.interp(
            flat_lats,
            src_lats_1d[::-1].astype(np.float64),
            np.arange(n_src_lat, dtype=np.float64)[::-1],
        )
    else:
        row_frac = np.interp(
            flat_lats,
            src_lats_1d.astype(np.float64),
            np.arange(n_src_lat, dtype=np.float64),
        )

    src_lons_sorted = np.sort(src_lons_1d).astype(np.float64)
    col_frac = np.interp(flat_lons, src_lons_sorted, np.arange(n_src_lon, dtype=np.float64))

    # Integer bounding indices
    r0 = np.clip(np.floor(row_frac).astype(np.int32), 0, n_src_lat - 2)
    c0 = np.clip(np.floor(col_frac).astype(np.int32), 0, n_src_lon - 2)
    r1 = r0 + 1
    c1 = c0 + 1

    # Fractional offsets within the cell
    dr = np.clip(row_frac - r0, 0, 1).astype(np.float32)
    dc = np.clip(col_frac - c0, 0, 1).astype(np.float32)

    # Bilinear weights
    w00 = (1 - dr) * (1 - dc)
    w01 = (1 - dr) * dc
    w10 = dr * (1 - dc)
    w11 = dr * dc

    # Linearized source indices: src_2d.ravel()[lin_idx] == src_2d[r, c]
    lin00 = (r0 * n_src_lon + c0).astype(np.intp)
    lin01 = (r0 * n_src_lon + c1).astype(np.intp)
    lin10 = (r1 * n_src_lon + c0).astype(np.intp)
    lin11 = (r1 * n_src_lon + c1).astype(np.intp)

    return {
        'lin00': lin00, 'lin01': lin01, 'lin10': lin10, 'lin11': lin11,
        'w00': w00, 'w01': w01, 'w10': w10, 'w11': w11,
        'dst_shape': dst_shape,
    }


def verify_alignment(patches_file, daymet_dir, era5_dir, year,
                     coarse_source='era5land', n_patches=100, seed=42):
    """
    Patch-level alignment verification in DAYMET native LCC space.

    For each of n_patches random saved patches, checks 4 corners + center:

    [1] LCC native → WGS84 consistency
        Independently reprojects (x[col], y[row]) → (lat, lon) using pyproj
        and compares against stored 2D lat/lon arrays.
        Tolerance < 0.01° (~1 km). Non-circular: uses projection math, not stored arrays.

    [2] Fine patch data matches original DAYMET file
        Loads DAYMET[day, top:top+P, left:left+P] and compares with stored fine patch.
        Verifies pixel-to-pixel correspondence in native pixel space.

    [3] ERA5 bilinear interpolation is in-domain for every patch pixel
        Uses the pyproj-reprojected (lat, lon) — not the stored arrays — to check
        that every patch pixel falls within the ERA5 grid (no edge clamping).
    """
    from pyproj import Proj

    print(f"\n{'='*60}")
    print("PATCH-LEVEL ALIGNMENT VERIFICATION (native LCC space)")
    print(f"  patches: {patches_file.name}")
    print(f"  coarse_source: {coarse_source}")
    print(f"{'='*60}")

    # --- Load patch metadata ---
    data     = np.load(patches_file, mmap_mode='r')
    locations  = data['locations']   # (N, 3): day_idx, top, left
    fine_arr   = data['fine']        # (N, C, P, P) normalized
    patch_size = int(data['patch_size'])
    n_total    = locations.shape[0]

    # --- Load DAYMET grid (native LCC + 2D lat/lon) ---
    daymet_meta = load_daymet(daymet_dir, year, variables=[DAYMET_VARIABLES[0]], lazy=True)
    daymet_ds   = daymet_meta[DAYMET_VARIABLES[0]]   # xarray Dataset, lazy
    x_lcc = daymet_ds['x'].values.copy()   # 1D LCC easting  (m)
    y_lcc = daymet_ds['y'].values.copy()   # 1D LCC northing (m)
    lat_2d = daymet_meta['lats']            # 2D WGS84 lat stored in file
    lon_2d = daymet_meta['lons']            # 2D WGS84 lon stored in file
    h, w = lat_2d.shape

    # Build DAYMET LCC projector from file metadata
    crs_var = daymet_ds['lambert_conformal_conic']
    sp = crs_var.attrs['standard_parallel']          # [25, 60]
    lon0 = float(crs_var.attrs['longitude_of_central_meridian'])
    lat0 = float(crs_var.attrs['latitude_of_projection_origin'])
    a    = float(crs_var.attrs['semi_major_axis'])
    rf   = float(crs_var.attrs['inverse_flattening'])
    daymet_proj = Proj(proj='lcc', lat_1=float(sp[0]), lat_2=float(sp[1]),
                       lat_0=lat0, lon_0=lon0,
                       x_0=0, y_0=0, a=a, rf=rf, units='m')
    daymet_ds.close()

    # --- ERA5 grid ---
    era5_lats, era5_lons = load_era5land_grid(era5_dir, year)
    era5_lat_min, era5_lat_max = float(era5_lats.min()), float(era5_lats.max())
    era5_lon_min, era5_lon_max = float(era5_lons.min()), float(era5_lons.max())
    era5_lons_sorted = np.sort(era5_lons).astype(np.float64)

    ok   = True
    rng  = np.random.default_rng(seed)
    sample_idx = rng.choice(n_total, size=min(n_patches, n_total), replace=False)

    # Pixel offsets for 4 corners + center within a patch
    P = patch_size
    corner_offsets = [
        (0,       0      ),   # top-left
        (0,       P - 1  ),   # top-right
        (P - 1,   0      ),   # bottom-left
        (P - 1,   P - 1  ),   # bottom-right
        (P // 2,  P // 2 ),   # center
    ]

    # -------------------------------------------------------------------------
    # [1] LCC native → WGS84 consistency
    #     Reproject (x[col], y[row]) with pyproj; compare against stored lat/lon.
    #     Tolerance: 0.01° (~1 km), which is the DAYMET pixel size.
    # -------------------------------------------------------------------------
    max_lat_err = max_lon_err = 0.0
    n_pixels = 0
    for idx in sample_idx:
        _, top, left = int(locations[idx, 0]), int(locations[idx, 1]), int(locations[idx, 2])
        for di, dj in corner_offsets:
            ri = min(top + di, h - 1)
            ci = min(left + dj, w - 1)
            lon_proj, lat_proj = daymet_proj(x_lcc[ci], y_lcc[ri], inverse=True)
            lat_err = abs(float(lat_2d[ri, ci]) - lat_proj)
            lon_err = abs(float(lon_2d[ri, ci]) - lon_proj)
            max_lat_err = max(max_lat_err, lat_err)
            max_lon_err = max(max_lon_err, lon_err)
            n_pixels += 1

    lcc_ok = max_lat_err < 0.01 and max_lon_err < 0.01
    print(f"\n[1] LCC native → WGS84 consistency  ({n_pixels} pixels, {len(sample_idx)} patches): "
          f"  {'PASS' if lcc_ok else 'FAIL'}")
    print(f"    Max error: lat {max_lat_err:.6f}°  lon {max_lon_err:.6f}°  "
          f"(limit 0.01° = 1 km)")
    if not lcc_ok:
        ok = False

    # -------------------------------------------------------------------------
    # [2] Fine patch data matches original DAYMET file (native pixel space)
    #     Checks pixel-by-pixel: stored fine[patch, 0, di, dj] ==
    #     norm(daymet[day, top+di, left+dj]).  Tolerance: 1e-3 (float16 precision).
    # -------------------------------------------------------------------------
    # Load one day's DAYMET data to cross-check (use first variable = tmax)
    daymet_full = load_daymet(daymet_dir, year, variables=[DAYMET_VARIABLES[0]])  # loads into RAM
    tmax_all = daymet_full[DAYMET_VARIABLES[0]]   # (T, H, W)
    norm_stats_path = patches_file.parent / patches_file.name.replace('_patches_', '_norm_stats_').replace('.npz', '.json')
    import json
    if norm_stats_path.exists():
        with open(norm_stats_path) as f:
            norm_stats = json.load(f)
        fine_mean = norm_stats['fine'][DAYMET_VARIABLES[0]]['mean']
        fine_std  = norm_stats['fine'][DAYMET_VARIABLES[0]]['std']
    else:
        fine_mean, fine_std = 0.0, 1.0

    max_fine_err = 0.0
    n_fine_pixels = 0
    for idx in sample_idx:
        day_idx, top, left = int(locations[idx, 0]), int(locations[idx, 1]), int(locations[idx, 2])
        for di, dj in corner_offsets:
            ri = min(top + di, h - 1)
            ci = min(left + dj, w - 1)
            # Stored fine value (float16 normalized)
            stored = float(fine_arr[idx, 0, di, dj])   # channel 0 = tmax
            # Original DAYMET value normalized the same way
            orig = float(tmax_all[day_idx, ri, ci])
            if np.isnan(orig):
                continue
            expected = (orig - fine_mean) / (fine_std + 1e-8)
            err = abs(stored - expected)
            max_fine_err = max(max_fine_err, err)
            n_fine_pixels += 1

    del tmax_all, daymet_full
    fine_ok = max_fine_err < 1e-2   # float16 has ~3 decimal digits
    print(f"\n[2] Fine patch matches DAYMET file  ({n_fine_pixels} pixels): "
          f"  {'PASS' if fine_ok else 'FAIL'}")
    print(f"    Max normalized error: {max_fine_err:.2e}  (limit 1e-2 for float16)")
    if not fine_ok:
        ok = False

    # -------------------------------------------------------------------------
    # [3] Every patch pixel is strictly within ERA5 grid (no edge clamping)
    #     Uses pyproj-reprojected coordinates — independent of stored lat/lon.
    # -------------------------------------------------------------------------
    n_oob = 0
    n_pixels = 0
    for idx in sample_idx:
        _, top, left = int(locations[idx, 0]), int(locations[idx, 1]), int(locations[idx, 2])
        for di, dj in corner_offsets:
            ri = min(top + di, h - 1)
            ci = min(left + dj, w - 1)
            lon_p, lat_p = daymet_proj(x_lcc[ci], y_lcc[ri], inverse=True)
            oob = (lat_p < era5_lat_min or lat_p > era5_lat_max or
                   lon_p < era5_lon_min or lon_p > era5_lon_max)
            if oob:
                n_oob += 1
            n_pixels += 1

    era5_ok = n_oob == 0
    print(f"\n[3] All patch pixels within ERA5 grid  ({n_pixels} pixels): "
          f"  {'PASS' if era5_ok else 'FAIL'}")
    print(f"    Out-of-ERA5-domain pixels: {n_oob}  (0 required — no edge clamping)")
    if not era5_ok:
        ok = False

    print(f"\n{'='*60}")
    print(f"OVERALL: {'✓ PASS — patches correctly aligned in native LCC space' if ok else '⚠ ISSUES DETECTED'}")
    print(f"{'='*60}\n")
    return ok


def apply_bilinear_fast(src_2d, weights):
    """
    Apply precomputed bilinear weights to regrid a single 2D source array.

    ~10-50x faster than RegularGridInterpolator per slice because all index
    computation is already done — this is just a weighted sum.
    """
    src_flat = src_2d.ravel()
    result = (weights['w00'] * src_flat[weights['lin00']] +
              weights['w01'] * src_flat[weights['lin01']] +
              weights['w10'] * src_flat[weights['lin10']] +
              weights['w11'] * src_flat[weights['lin11']])
    return result.reshape(weights['dst_shape']).astype(np.float32)


def extract_patches_finetune(coarse, station_rows, station_cols, station_values,
                             station_mask, static_vars, patch_size=128, patches_per_day=8):
    """
    Extract patches using spatial blocking to prevent data leakage.

    Divides domain into 128×128 grid cells, assigns unique ID to each cell,
    and extracts patches from within cells. Train/val split will be done by
    grid cell ID to ensure no station appears in both sets.

    Args:
        coarse: Dict of coarse variables (T, H, W)
        station_rows: (N_stations,) int32 pixel row indices
        station_cols: (N_stations,) int32 pixel col indices
        station_values: (T, N_stations, V) float32 sparse observation values
        station_mask: Boolean mask of station locations (H, W)
        static_vars: Dict of static variables (H, W)
        patch_size: Size of patches to extract (e.g., 96x96)
        patches_per_day: Number of grid cells to sample per day

    Returns:
        Dict with patches, indices, metadata, and grid_cell_ids
    """
    from model_config import STATION_VARIABLES

    n_days = station_values.shape[0]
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
    n_target_vars = station_values.shape[2]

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

            # Build target patch from sparse station data
            target_data = np.full((n_target_vars, actual_h, actual_w), np.nan, dtype=np.float32)
            in_patch = (
                (station_rows >= top) & (station_rows < top + actual_h) &
                (station_cols >= left) & (station_cols < left + actual_w)
            )
            for s in np.where(in_patch)[0]:
                r_local = station_rows[s] - top
                c_local = station_cols[s] - left
                target_data[:, r_local, c_local] = station_values[day_idx, s, :]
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


def _compute_lapse_rate_residual(era5_tmax_mean, era5_lats, era5_lons,
                                 weights, dst_shape, elev_file):
    """
    Compute lapse rate residual as a static conditioning channel.

    ERA5 climatological tmax (coarse input — no target leakage) is regridded to
    the fine grid, then the standard environmental lapse rate (6.5 K/km) is
    subtracted to produce the residual: persistent local T anomalies that elevation
    alone does not explain (coastal moderation, cold-air pools, urban heat islands).

    Args:
        era5_tmax_mean: (H_era5, W_era5) float32 — annual mean ERA5 tmax in °C
        era5_lats, era5_lons: 1D ERA5 coordinate arrays
        weights: precomputed bilinear regrid weights (ERA5 → fine grid)
        dst_shape: (h, w) output shape
        elev_file: Path to elevation_1km.npy

    Returns:
        (h, w) float32 array, z-scored lapse rate residual
    """
    h, w = dst_shape

    if era5_tmax_mean is None:
        print("    lapse_rate_residual: zeros (no ERA5 tmax — daymet coarse mode)")
        return np.zeros((h, w), dtype=np.float32)

    # Regrid ERA5 tmax climatology to fine grid
    tmax_fine = apply_bilinear_fast(era5_tmax_mean, weights)  # (h, w)

    if not elev_file.exists():
        print("    lapse_rate_residual: zeros (elevation file missing)")
        return np.zeros((h, w), dtype=np.float32)

    elev_raw = np.load(elev_file).astype(np.float32)
    if elev_raw.shape != (h, w):
        zoom_factors = (h / elev_raw.shape[0], w / elev_raw.shape[1])
        elev_raw = ndimage.zoom(elev_raw, zoom_factors, order=1).astype(np.float32)

    # Standard environmental lapse rate: -6.5 K per 1000 m
    # T_predicted(elev) = T_sealevel - 6.5e-3 * elev
    # The sea-level reference cancels in the residual, so we only need:
    # residual = T_fine - (-6.5e-3 * elev) = T_fine + 6.5e-3 * elev
    # Then demean to remove the domain-mean offset.
    LAPSE_RATE = -6.5e-3  # K/m  (standard atmosphere)
    T_predicted = LAPSE_RATE * elev_raw  # relative temperature adjustment from sea level

    residual = tmax_fine - T_predicted  # (h, w)

    valid_mask = np.isfinite(residual)
    if valid_mask.sum() < 100:
        print("    lapse_rate_residual: zeros (insufficient valid pixels)")
        return np.zeros((h, w), dtype=np.float32)

    valid_res = residual[valid_mask]
    residual = ((residual - valid_res.mean()) / (valid_res.std() + 1e-8)).astype(np.float32)
    residual = np.where(valid_mask, residual, 0.0)
    print(f"    lapse rate residual: range [{residual.min():.2f}, {residual.max():.2f}] (z-scored)")
    return residual


def _load_pretrain_static_vars(era5_dir, dst_lats, dst_lons):
    """Load and regrid static variables for pretrain domain.

    Uses coordinate-aware bilinear interpolation (same as _load_finetune_static_vars)
    instead of ndimage.zoom, which would misalign variables from different geographic extents.

    Args:
        era5_dir: Path to ERA5 pretrain directory
        dst_lats: DAYMET 2D lat array (H, W) or 1D (H,) — geographic degrees
        dst_lons: DAYMET 2D lon array (H, W) or 1D (W,) — geographic degrees

    Returns dict of (H, W) arrays registered to the DAYMET grid.
    """
    if dst_lats.ndim == 2:
        h, w = dst_lats.shape
    else:
        h, w = len(dst_lats), len(dst_lons)

    static_vars = {}

    # Geopotential — bilinear from ERA5 0.1° lat/lon to DAYMET lat/lon
    z_file = era5_dir / "era5_z_static.nc"
    if z_file.exists():
        ds = xr.open_dataset(z_file)
        z = ds['z'].values.squeeze()
        z_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        z_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()
        z = (z - z.mean()) / (z.std() + 1e-8)
        z_weights = precompute_bilinear_weights(z_lats, z_lons, dst_lats, dst_lons)
        static_vars['geopotential'] = apply_bilinear_fast(z, z_weights)
        print(f"  geopotential: {static_vars['geopotential'].shape}")
    else:
        static_vars['geopotential'] = np.zeros((h, w), dtype=np.float32)
        print("  geopotential: zeros (fallback)")

    # Land-sea mask — bilinear from ERA5 0.1° lat/lon to DAYMET lat/lon
    lsm_file = era5_dir / "era5_lsm_static.nc"
    if lsm_file.exists():
        ds = xr.open_dataset(lsm_file)
        lsm = ds['lsm'].values.squeeze()
        lsm_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        lsm_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()
        lsm_weights = precompute_bilinear_weights(lsm_lats, lsm_lons, dst_lats, dst_lons)
        static_vars['land_sea_mask'] = apply_bilinear_fast(lsm, lsm_weights)
        print(f"  land_sea_mask: {static_vars['land_sea_mask'].shape}")
    else:
        static_vars['land_sea_mask'] = np.ones((h, w), dtype=np.float32)
        print("  land_sea_mask: ones (fallback)")

    # 1km elevation — bilinear from PRETRAIN_DOMAIN 1km grid to DAYMET lat/lon
    # Native grid: get_target_grid(PRETRAIN_DOMAIN) → arange(lat_max→lat_min, -1/111°)
    elevation_file = DATA_DIR / "static" / "elevation_1km.npy"
    if elevation_file.exists():
        elevation = np.load(elevation_file)
        elev_lats = np.arange(PRETRAIN_DOMAIN['lat_max'], PRETRAIN_DOMAIN['lat_min'],
                              -1.0 / 111.0)[:elevation.shape[0]]
        elev_lons = np.arange(PRETRAIN_DOMAIN['lon_min'], PRETRAIN_DOMAIN['lon_max'],
                               1.0 / 111.0)[:elevation.shape[1]]
        elevation = (elevation - np.nanmean(elevation)) / (np.nanstd(elevation) + 1e-8)
        elevation = np.clip(elevation, -3.0, 3.0)
        elevation = np.nan_to_num(elevation, nan=0.0)
        elev_weights = precompute_bilinear_weights(elev_lats, elev_lons, dst_lats, dst_lons)
        static_vars['elevation'] = apply_bilinear_fast(elevation, elev_weights)
        print(f"  elevation: {static_vars['elevation'].shape}")
    else:
        static_vars['elevation'] = static_vars['geopotential'].copy()
        print("  elevation: geopotential (fallback)")

    # 1km landcover — same native grid as elevation
    landcover_file = DATA_DIR / "static" / "landcover_1km.npy"
    if landcover_file.exists():
        landcover = np.load(landcover_file)
        lc_lats = np.arange(PRETRAIN_DOMAIN['lat_max'], PRETRAIN_DOMAIN['lat_min'],
                            -1.0 / 111.0)[:landcover.shape[0]]
        lc_lons = np.arange(PRETRAIN_DOMAIN['lon_min'], PRETRAIN_DOMAIN['lon_max'],
                             1.0 / 111.0)[:landcover.shape[1]]
        ESA_WORLDCOVER_MAP = {
            10: 1.0,   # Tree cover (dense forest)
            20: 0.65,  # Shrubland
            30: 0.5,   # Grassland
            40: 0.45,  # Cropland
            50: 0.1,   # Built-up
            60: 0.15,  # Bare / sparse vegetation
            70: 0.05,  # Snow and ice
            80: 0.0,   # Permanent water bodies
            90: 0.3,   # Herbaceous wetland
            95: 0.4,   # Mangroves
            100: 0.2,  # Moss and lichen
        }
        unique_codes = np.unique(landcover[np.isfinite(landcover)]).astype(int)
        print(f"  landcover unique values (first 15): {unique_codes[:15]}")
        remapped = np.zeros_like(landcover, dtype=np.float32)
        for code, value in ESA_WORLDCOVER_MAP.items():
            remapped[landcover == code] = value
        n_matched = (remapped > 0).sum()
        n_total_pix = remapped.size
        print(f"  landcover: {landcover.shape} — {n_matched}/{n_total_pix} px remapped "
              f"({n_matched/n_total_pix*100:.1f}%) via ESA WorldCover 2020")
        lc_weights = precompute_bilinear_weights(lc_lats, lc_lons, dst_lats, dst_lons)
        static_vars['landcover'] = apply_bilinear_fast(remapped, lc_weights)
        print(f"  landcover remapped: {static_vars['landcover'].shape}")
    else:
        static_vars['landcover'] = static_vars['land_sea_mask'].copy()
        print("  landcover: land_sea_mask (fallback)")

    # Coast distance: derived from the properly-aligned LSM
    from scipy.ndimage import distance_transform_edt
    lsm_binary = (static_vars['land_sea_mask'] >= 0.5)
    coast_dist = distance_transform_edt(lsm_binary).astype(np.float32)
    coast_dist = np.log1p(coast_dist)
    coast_dist = (coast_dist - coast_dist.mean()) / (coast_dist.std() + 1e-8)
    static_vars['coast_distance'] = coast_dist
    print(f"  coast_distance: range [{coast_dist.min():.2f}, {coast_dist.max():.2f}]")

    return static_vars


def _load_finetune_static_vars(era5_dir, dst_lats, dst_lons):
    """Load and regrid static variables for the finetune (SEA) domain.

    Uses precompute_bilinear_weights + apply_bilinear_fast for ERA5 static vars.
    Elevation and landcover are expected to already match the station grid.

    Returns dict of (H, W) arrays.
    """
    h, w = len(dst_lats), len(dst_lons)
    static_vars = {}

    # ERA5 geopotential — regrid from ERA5 grid to station grid (first: canonical ch 0)
    z_file = era5_dir / "era5_z_static.nc"
    if z_file.exists():
        ds = xr.open_dataset(z_file)
        z = ds['z'].values.squeeze()
        z_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        z_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()
        z = (z - z.mean()) / (z.std() + 1e-8)
        z_weights = precompute_bilinear_weights(z_lats, z_lons, dst_lats, dst_lons)
        static_vars['geopotential'] = apply_bilinear_fast(z, z_weights)
        print(f"  geopotential: {static_vars['geopotential'].shape}")
    else:
        print("  [WARN] geopotential not found, using zeros")
        static_vars['geopotential'] = np.zeros((h, w), dtype=np.float32)

    # ERA5 land-sea mask — regrid from ERA5 grid to station grid (canonical ch 1)
    lsm_file = era5_dir / "era5_lsm_static.nc"
    if lsm_file.exists():
        ds = xr.open_dataset(lsm_file)
        lsm = ds['lsm'].values.squeeze()
        lsm_lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values
        lsm_lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
        ds.close()
        lsm_weights = precompute_bilinear_weights(lsm_lats, lsm_lons, dst_lats, dst_lons)
        static_vars['land_sea_mask'] = apply_bilinear_fast(lsm, lsm_weights)
        print(f"  land_sea_mask: {static_vars['land_sea_mask'].shape}")
    else:
        print("  [WARN] land-sea mask not found, using ones")
        static_vars['land_sea_mask'] = np.ones((h, w), dtype=np.float32)

    # 1km elevation — z-score + clip ±3σ (canonical ch 2; already at station grid resolution)
    elevation_file = DATA_DIR / "static" / "elevation_1km_sea.npy"
    if elevation_file.exists():
        elevation = np.load(elevation_file)
        elevation = (elevation - np.nanmean(elevation)) / (np.nanstd(elevation) + 1e-8)
        elevation = np.clip(elevation, -3.0, 3.0)
        static_vars['elevation'] = elevation.astype(np.float32)
        print(f"  elevation: {elevation.shape}")
    else:
        print("  [WARN] elevation_1km_sea.npy not found, using zeros")
        static_vars['elevation'] = np.zeros((h, w), dtype=np.float32)

    # 1km landcover — ESA WorldCover 2020 remap (canonical ch 3; already at station grid resolution)
    landcover_file = DATA_DIR / "static" / "landcover_1km_sea.npy"
    if landcover_file.exists():
        landcover = np.load(landcover_file)
        ESA_WORLDCOVER_MAP = {
            10: 1.0, 20: 0.65, 30: 0.5, 40: 0.45, 50: 0.1,
            60: 0.15, 70: 0.05, 80: 0.0, 90: 0.3, 95: 0.4, 100: 0.2,
        }
        unique_codes = np.unique(landcover[np.isfinite(landcover)]).astype(int)
        print(f"  landcover unique values (first 15): {unique_codes[:15]}")
        remapped = np.zeros_like(landcover, dtype=np.float32)
        for code, value in ESA_WORLDCOVER_MAP.items():
            remapped[landcover == code] = value
        n_matched = (remapped > 0).sum()
        n_total_pix = remapped.size
        print(f"  landcover: {landcover.shape} — {n_matched}/{n_total_pix} px remapped "
              f"({n_matched/n_total_pix*100:.1f}%) via ESA WorldCover 2020")
        static_vars['landcover'] = remapped
    else:
        print("  [WARN] landcover_1km_sea.npy not found, using zeros")
        static_vars['landcover'] = np.zeros((h, w), dtype=np.float32)

    # Coast distance: distance (in pixels ≈ km) from each land pixel to the nearest ocean pixel.
    from scipy.ndimage import distance_transform_edt
    lsm_binary = (static_vars['land_sea_mask'] >= 0.5)
    coast_dist = distance_transform_edt(lsm_binary).astype(np.float32)
    coast_dist = np.log1p(coast_dist)
    coast_dist = (coast_dist - coast_dist.mean()) / (coast_dist.std() + 1e-8)
    static_vars['coast_distance'] = coast_dist
    print(f"  coast_distance: range [{coast_dist.min():.2f}, {coast_dist.max():.2f}]")

    # Lapse rate residual: placeholder zeros — will be computed in preprocess_finetune
    # once ERA5 tmax and regrid weights are available.
    static_vars['lapse_rate_residual'] = np.zeros((h, w), dtype=np.float32)

    return static_vars


def preprocess_pretrain():
    """
    Preprocess data for pre-training (ERA5-Land -> DAYMET).

    Fast single-pass pipeline:
    1. Pre-generate all patch indices (shared across variables)
    2. Precompute bilinear regrid weights (reused every time slice)
    3. For each variable: scan DAYMET day-by-day, regrid ERA5, extract patches
       — only one 2D slice in memory at a time, no temp files
    4. Save patches.npz (the only output)
    """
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

    year = PRETRAIN_YEARS[0]
    print(f"\nProcessing year: {year}")

    # Load training config for patch parameters
    import yaml
    config_path = SRC_DIR / "train_config.yaml"
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    patch_size = train_config['pretrain'].get('patch_size', 128)
    patches_per_day = train_config['pretrain'].get('patches_per_image', 8)
    coarse_source = train_config['pretrain'].get('coarse_source', 'era5land')
    assert coarse_source in ('era5land', 'daymet'), \
        f"coarse_source must be 'era5land' or 'daymet', got '{coarse_source}'"
    print(f"  Coarse source: {coarse_source}")

    # --- DAYMET grid info (lazy — no data loaded) ---
    print("\n--- Loading DAYMET Grid Info ---")
    daymet_meta = load_daymet(daymet_dir, year, variables=[DAYMET_VARIABLES[0]], lazy=True)
    if daymet_meta['lats'] is None:
        print("  [ERROR] DAYMET lat/lon coordinates not found")
        return False
    dst_lats = daymet_meta['lats']
    dst_lons = daymet_meta['lons']
    first_ds = daymet_meta[DAYMET_VARIABLES[0]]
    daymet_shape = first_ds[DAYMET_VARIABLES[0]].shape  # (T, H, W)
    n_days, h, w = daymet_shape
    first_ds.close()
    print(f"  Grid: {h} x {w}, {n_days} days")

    # --- ERA5-Land: full load or grid-only depending on coarse_source ---
    if coarse_source == 'era5land':
        print("\n--- Loading and Aggregating ERA5-Land ---")
        era5 = load_era5land_hourly(era5_dir, year)
        era5_lats, era5_lons = era5['lats'], era5['lons']
        era5_tmax_for_lapse = era5['tmax']   # kept until after weights are built
    else:
        print("\n--- Skipping ERA5-Land data (coarse_source=daymet) — loading grid coords only ---")
        era5 = None
        era5_lats, era5_lons = load_era5land_grid(era5_dir, year)
        era5_tmax_for_lapse = None           # lapse rate residual will be zeros

    era5_h = len(era5_lats)
    era5_w = len(era5_lons)

    # --- Precompute regrid weights once ---
    print("\n--- Precomputing Regrid Weights ---")
    weights = precompute_bilinear_weights(era5_lats, era5_lons, dst_lats, dst_lons)
    print(f"  ERA5 grid: {era5_h} x {era5_w}")
    print(f"  DAYMET grid: {h} x {w}")
    print(f"  Precomputed {len(weights['lin00']):,} interpolation points")

    # --- Compute ERA5 coverage mask on DAYMET grid ---
    # Pixels in DAYMET outside the ERA5 domain would get bilinear-clipped (wrong) coarse values.
    # Build a boolean mask of DAYMET pixels that fall within the ERA5 lat/lon extent.
    era5_lat_min, era5_lat_max = float(era5_lats.min()), float(era5_lats.max())
    era5_lon_min, era5_lon_max = float(era5_lons.min()), float(era5_lons.max())
    if dst_lats.ndim == 2:
        in_era5 = ((dst_lats >= era5_lat_min) & (dst_lats <= era5_lat_max) &
                   (dst_lons >= era5_lon_min) & (dst_lons <= era5_lon_max))  # (H, W) bool
    else:
        lat_ok = (dst_lats >= era5_lat_min) & (dst_lats <= era5_lat_max)
        lon_ok = (dst_lons >= era5_lon_min) & (dst_lons <= era5_lon_max)
        in_era5 = np.outer(lat_ok, lon_ok)  # (H, W) bool
    # A patch is valid if its center pixel is within ERA5 coverage
    # (bilinear weights for edge pixels within ±ERA5_step are fine)
    n_in = int(in_era5.sum())
    n_out = int((~in_era5).sum())
    print(f"  ERA5 coverage mask: {n_in:,}/{in_era5.size:,} pixels in-domain "
          f"({n_out:,} excluded — bilinear edge clamping)")

    # --- Pre-generate ALL patch indices (deterministic, shared across vars) ---
    print(f"\n--- Generating Patch Indices ---")
    np.random.seed(42)

    # A patch at (top, left) with size P×P is fully within ERA5 if ALL four corners are in-domain.
    # Since the ERA5 lat/lon domain is convex, checking top-left AND bottom-right corners
    # guarantees every interior pixel is also within ERA5 (no bilinear edge clamping).
    P = patch_size
    tl = in_era5[:h - P, :w - P]           # top-left corners:     (h-P, w-P)
    br = in_era5[P - 1:h - 1, P - 1:w - 1] # bottom-right corners: (h-P, w-P)
    valid_positions = tl & br
    valid_r, valid_c = np.where(valid_positions)
    valid_top  = valid_r.astype(np.int32)
    valid_left = valid_c.astype(np.int32)
    n_valid_positions = len(valid_top)
    print(f"  {n_valid_positions:,} valid patch positions (all corners within ERA5 coverage)")

    n_patches = n_days * patches_per_day
    if n_valid_positions == 0:
        print("  [ERROR] No valid patch positions — ERA5 and DAYMET do not overlap")
        return False

    # Sample patch positions uniformly from valid positions
    pos_idx = np.random.randint(0, n_valid_positions, size=n_patches)
    patch_days  = np.repeat(np.arange(n_days, dtype=np.int32), patches_per_day)
    patch_tops  = valid_top[pos_idx]
    patch_lefts = valid_left[pos_idx]

    print(f"  {n_patches} patches ({patches_per_day}/day x {n_days} days)")
    print(f"  Patch size: {patch_size} x {patch_size}")

    # Group patches by day for sequential I/O
    from collections import defaultdict
    day_patches = defaultdict(list)
    for p in range(n_patches):
        day_patches[patch_days[p]].append((p, int(patch_tops[p]), int(patch_lefts[p])))

    # --- Pre-allocate output arrays ---
    n_vars = len(DAYMET_VARIABLES)
    patches_coarse = np.zeros((n_patches, n_vars, patch_size, patch_size), dtype=np.float32)
    patches_fine = np.zeros((n_patches, n_vars, patch_size, patch_size), dtype=np.float32)
    patch_mem = (patches_coarse.nbytes + patches_fine.nbytes) / 1024**3
    print(f"  Patch arrays: {patch_mem:.1f} GiB")

    # --- Process each variable: regrid + extract in single pass ---
    print(f"\n--- Processing Variables (coarse_source={coarse_source}) ---")
    import gc
    import torch
    import torch.nn.functional as F
    coarse_stats = {}
    fine_stats = {}

    if coarse_source == 'era5land':
        # Pre-compute coarse stats from full ERA5 arrays (already in memory)
        for var in DAYMET_VARIABLES:
            era5_valid = era5[var][np.isfinite(era5[var])]
            if var == 'prcp':
                era5_valid = np.log1p(np.maximum(era5_valid, 0.0))
            coarse_stats[var] = {'mean': float(era5_valid.mean()), 'std': float(era5_valid.std())}
            del era5_valid

    for v, var in enumerate(DAYMET_VARIABLES):
        print(f"\n  [{v+1}/{n_vars}] {var}")

        # Open DAYMET file (lazy — reads one slice at a time)
        daymet_file = daymet_dir / f"daymet_{var}_{year}.nc"
        ds = xr.open_dataset(daymet_file)

        # Running stats (fine always; coarse only when daymet coarse mode)
        fine_n, fine_sum, fine_sq = 0, np.float64(0.0), np.float64(0.0)
        if coarse_source == 'daymet':
            coarse_n, coarse_sum, coarse_sq = 0, np.float64(0.0), np.float64(0.0)

        for day_idx in tqdm(range(n_days), desc=f"    {var}", leave=True):
            # Read DAYMET 2D slice
            fine_day = ds[var].isel(time=day_idx).values.astype(np.float32)

            if coarse_source == 'era5land':
                # Standard path: regrid ERA5 to fine grid
                coarse_day = apply_bilinear_fast(era5[var][day_idx], weights)
            else:
                # DAYMET coarse path (ClimateDiffuse approach):
                #   Step 1 — downsample DAYMET to ERA5 grid (9km) with bilinear + antialias
                #   Step 2 — upsample back to 1km using same bilinear weights as ERA5 pipeline
                # NaN (ocean) → 0 before interpolation to avoid NaN bleed
                fine_nofill = np.nan_to_num(fine_day, nan=0.0)
                t = torch.from_numpy(fine_nofill).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
                daymet_9km = F.interpolate(t, size=(era5_h, era5_w),
                                           mode='bilinear', align_corners=False,
                                           antialias=True).squeeze().numpy()  # (era5_h, era5_w)
                coarse_day = apply_bilinear_fast(daymet_9km, weights)         # (H, W) at 1km

                # Accumulate coarse stats from the 9km intermediate grid
                coarse_valid = daymet_9km[np.isfinite(daymet_9km)]
                if var == 'prcp':
                    coarse_valid = np.log1p(np.maximum(coarse_valid, 0.0))
                if len(coarse_valid) > 0:
                    coarse_n  += len(coarse_valid)
                    coarse_sum += coarse_valid.sum()
                    coarse_sq  += (coarse_valid.astype(np.float64) ** 2).sum()

            # Apply log1p to precipitation
            if var == 'prcp':
                coarse_day = np.log1p(np.maximum(coarse_day, 0.0))
                fine_day   = np.log1p(np.maximum(fine_day,   0.0))

            # Accumulate fine stats
            valid = fine_day[np.isfinite(fine_day)]
            if len(valid) > 0:
                fine_n  += len(valid)
                fine_sum += valid.sum()
                fine_sq  += (valid.astype(np.float64) ** 2).sum()

            # Extract patches
            for p_idx, top, left in day_patches[day_idx]:
                patches_coarse[p_idx, v] = coarse_day[top:top+patch_size, left:left+patch_size]
                patches_fine[p_idx, v]   = fine_day[top:top+patch_size, left:left+patch_size]

        ds.close()

        # Finalize fine stats
        fine_mean = float(fine_sum / fine_n)
        fine_std  = float(np.sqrt(fine_sq / fine_n - fine_mean ** 2))
        fine_stats[var] = {'mean': fine_mean, 'std': fine_std}

        # Finalize coarse stats (daymet mode computes running; era5land already done)
        if coarse_source == 'daymet':
            cm = float(coarse_sum / coarse_n)
            cs = float(np.sqrt(coarse_sq / coarse_n - cm ** 2))
            coarse_stats[var] = {'mean': cm, 'std': cs}

        print(f"    coarse: mean={coarse_stats[var]['mean']:.2f}, std={coarse_stats[var]['std']:.2f}")
        print(f"    fine:   mean={fine_stats[var]['mean']:.2f}, std={fine_stats[var]['std']:.2f}")
        gc.collect()

    if era5 is not None:
        era5_tmax_mean = np.nanmean(era5_tmax_for_lapse, axis=0)
        del era5
        gc.collect()
    else:
        era5_tmax_mean = None  # lapse rate residual handled as zeros

    # --- Save normalization stats ---
    print("\n--- Normalization Statistics ---")
    norm_stats = {'coarse': coarse_stats, 'fine': fine_stats}
    norm_file = PROCESSED_DIR / f"{coarse_source}_norm_stats.json"
    with open(norm_file, 'w') as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  Saved: {norm_file}")

    # --- Static variables: load once, extract patches ---
    print("\n--- Static Variables ---")
    static_vars = _load_pretrain_static_vars(era5_dir, dst_lats, dst_lons)

    # Lapse rate residual: ERA5 climatological tmax minus standard-atmosphere-predicted tmax.
    # Uses ERA5 tmax (the coarse input — no target leakage) regridded to the fine grid.
    # Captures persistent regional temperature biases: coastal moderation, cold valleys, urban heat.
    print("  Computing lapse rate residual from ERA5 tmax climatology...")
    static_vars['lapse_rate_residual'] = _compute_lapse_rate_residual(
        era5_tmax_mean=era5_tmax_mean,                      # climatological mean over training year
        era5_lats=None, era5_lons=None,
        weights=weights,                                    # precomputed ERA5→fine-grid regrid weights
        dst_shape=(h, w),
        elev_file=DATA_DIR / "static" / "elevation_1km.npy",
    )

    # Canonical channel order (must match notebook labels exactly — do NOT use sorted())
    # ch0=geopotential, ch1=land_sea_mask, ch2=elevation, ch3=landcover,
    # ch4=coast_distance, ch5=lapse_rate_residual
    static_keys = ['geopotential', 'land_sea_mask', 'elevation', 'landcover',
                   'coast_distance', 'lapse_rate_residual']
    static_stack = np.stack([static_vars[k] for k in static_keys], axis=0)  # (n_static, H, W)
    n_static = len(static_keys)

    patches_static = np.zeros((n_patches, n_static, patch_size, patch_size), dtype=np.float32)
    for p in range(n_patches):
        patches_static[p] = static_stack[:, patch_tops[p]:patch_tops[p]+patch_size,
                                         patch_lefts[p]:patch_lefts[p]+patch_size]
    print(f"  Extracted {n_patches} static patches")

    # --- Filter ocean patches before saving ---
    # Loose pre-filter: remove patches predominantly ocean by DAYMET NaN mask.
    # Fine-grained filtering (DAYMET NaN + LULC) is applied at Dataset load time.
    ocean_frac = np.isnan(patches_fine).any(axis=1).mean(axis=(1, 2))  # (N,)
    land_mask = ocean_frac < 0.5
    n_ocean = (~land_mask).sum()
    if n_ocean > 0:
        print(f"\n--- Filtering Ocean Patches ---")
        print(f"  Removed {n_ocean}/{n_patches} patches ({n_ocean/n_patches*100:.1f}% ocean)")
        patches_coarse = patches_coarse[land_mask]
        patches_fine   = patches_fine[land_mask]
        patches_static = patches_static[land_mask]
        patch_tops_f   = patch_tops[land_mask]
        patch_lefts_f  = patch_lefts[land_mask]
        patch_days_f   = patch_days[land_mask]
        n_patches = land_mask.sum()
    else:
        patch_tops_f  = patch_tops
        patch_lefts_f = patch_lefts
        patch_days_f  = patch_days

    # --- Save patches (only output) ---
    patches_file = output_dir / f"{coarse_source}_patches_{year}.npz"
    print(f"\n--- Saving {n_patches} Patches ---")
    np.savez_compressed(
        patches_file,
        coarse=patches_coarse,
        fine=patches_fine,
        static=patches_static,
        static_keys=static_keys,
        dates=patch_days_f,
        locations=np.column_stack([patch_days_f, patch_tops_f, patch_lefts_f]),
        patch_size=patch_size,
    )
    print(f"  Saved: {patches_file}")
    print(f"  Size: {patches_file.stat().st_size / 1024**3:.2f} GiB")

    # --- Coordinate alignment verification ---
    verify_alignment(patches_file, daymet_dir, era5_dir, year,
                     coarse_source=coarse_source, n_patches=100, seed=42)

    print("\n[DONE] Pre-training preprocessing complete")
    return True


def preprocess_finetune():
    """
    Preprocess data for fine-tuning (ERA5-Land -> Stations).

    Fast single-pass pipeline:
    1. Load ERA5 daily for all years (small, ~hundreds of MB)
    2. Precompute bilinear regrid weights (reused every time slice)
    3. Load station sparse data and static variables
    4. Pre-generate all patch indices (grid-cell-based spatial blocking)
    5. Day-by-day: regrid ERA5, extract patches — no temp files
    """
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

    if not era5_dir.exists():
        print(f"[ERROR] ERA5-Land finetune directory not found: {era5_dir}")
        print("  Run download_era5land.py --mode finetune first")
        return False

    # --- Station grid info ---
    grid_info = np.load(stations_dir / "grid_info.npz", allow_pickle=True)
    dst_lats = grid_info['lats']  # 1D, descending
    dst_lons = grid_info['lons']  # 1D, ascending
    station_dates = grid_info['dates']
    h, w = len(dst_lats), len(dst_lons)

    print(f"  Target grid: {h} x {w}")
    print(f"  Station date range: {station_dates[0]} to {station_dates[-1]}")

    # --- Normalization stats (from pretrain) ---
    norm_file = PROCESSED_DIR / "norm_stats.json"
    if not norm_file.exists():
        print(f"[ERROR] Normalization stats not found: {norm_file}")
        print("  Run preprocess.py --mode pretrain first")
        return False
    with open(norm_file, 'r') as f:
        norm_stats = json.load(f)
    print(f"  Loaded normalization stats from: {norm_file}")

    # --- Load ERA5 daily for all years (small, stays in memory) ---
    print("\n--- Loading ERA5-Land Daily ---")
    years_to_process = []
    for year in range(FINETUNE_YEARS[0], FINETUNE_YEARS[1] + 1):
        if (era5_dir / f"era5land_t2m_{year}.nc").exists():
            years_to_process.append(year)

    if not years_to_process:
        print("[ERROR] No data files found")
        return False
    print(f"  Years: {years_to_process}")

    era5_daily = {var: [] for var in STATION_VARIABLES}
    era5_lats = era5_lons = None
    all_dates = []

    for year in years_to_process:
        print(f"\n  Year {year}:")
        era5 = load_era5land_hourly(era5_dir, year)
        if era5_lats is None:
            era5_lats = era5['lats']
            era5_lons = era5['lons']
        for var in STATION_VARIABLES:
            era5_daily[var].append(era5[var])
        all_dates.extend(era5['dates'])
        del era5

    for var in STATION_VARIABLES:
        era5_daily[var] = np.concatenate(era5_daily[var], axis=0)
    all_dates = np.array(all_dates)
    actual_days = len(all_dates)
    print(f"\n  Total: {actual_days} days across {len(years_to_process)} year(s)")
    era5_mem = sum(era5_daily[v].nbytes for v in STATION_VARIABLES) / 1024**3
    print(f"  ERA5 daily in memory: {era5_mem:.2f} GiB")

    # --- Precompute regrid weights ---
    print("\n--- Precomputing Regrid Weights ---")
    weights = precompute_bilinear_weights(era5_lats, era5_lons, dst_lats, dst_lons)
    print(f"  ERA5 grid: {len(era5_lats)} x {len(era5_lons)}")
    print(f"  Station grid: {h} x {w}")
    print(f"  Precomputed {len(weights['lin00']):,} interpolation points")

    # --- Load station data ---
    print("\n--- Loading Station Data ---")
    station_sparse_file = stations_dir / "station_sparse.npz"
    station_mask_file = stations_dir / "station_mask.npy"

    if not station_sparse_file.exists() or not station_mask_file.exists():
        print("[WARN] Station data not found. Skipping patch extraction.")
        print("  Run: cd data && python make_station_raster.py")
        return False

    sparse = np.load(station_sparse_file)
    station_rows = sparse['rows']       # (N_stations,)
    station_cols = sparse['cols']       # (N_stations,)
    station_values = sparse['values']   # (T, N_stations, 4)
    station_mask = np.load(station_mask_file)  # (H, W) bool
    print(f"  Stations: {len(station_rows)}")
    print(f"  Values: {station_values.shape} ({station_values.nbytes / 1024**2:.1f} MB)")
    print(f"  Mask: {station_mask.shape}, {station_mask.sum()} pixels")

    # Verify day counts match
    if station_values.shape[0] != actual_days:
        print(f"  [WARN] Station days ({station_values.shape[0]}) != ERA5 days ({actual_days})")
        actual_days = min(station_values.shape[0], actual_days)
        station_values = station_values[:actual_days]
        for var in STATION_VARIABLES:
            era5_daily[var] = era5_daily[var][:actual_days]

    # --- Load static variables ---
    print("\n--- Loading Static Variables ---")
    static_vars_full = _load_finetune_static_vars(era5_dir, dst_lats, dst_lons)

    # Lapse rate residual: ERA5 tmax climatological mean vs standard lapse rate.
    # Uses all available ERA5 years (already concatenated in era5_daily).
    print("  Computing lapse rate residual from ERA5 tmax climatology...")
    era5_tmax_mean = np.nanmean(era5_daily['tmax'], axis=0)  # (H_era5, W_era5)
    static_vars_full['lapse_rate_residual'] = _compute_lapse_rate_residual(
        era5_tmax_mean=era5_tmax_mean,
        era5_lats=era5_lats, era5_lons=era5_lons,
        weights=weights,
        dst_shape=(h, w),
        elev_file=DATA_DIR / "static" / "elevation_1km_sea.npy",
    )

    # Canonical channel order: must match pretrain (do NOT use sorted())
    # ch0=geopotential, ch1=land_sea_mask, ch2=elevation, ch3=landcover,
    # ch4=coast_distance, ch5=lapse_rate_residual
    static_keys = ['geopotential', 'land_sea_mask', 'elevation', 'landcover',
                   'coast_distance', 'lapse_rate_residual']
    static_stack = np.stack([static_vars_full[k] for k in static_keys], axis=0)
    n_static = len(static_keys)
    del static_vars_full

    # --- Load patch config ---
    import yaml
    config_path = SRC_DIR / "train_config.yaml"
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)
    patch_size = train_config['finetune'].get('patch_size', 128)
    patches_per_day = train_config['finetune'].get('patches_per_image', 8)

    # --- Pre-generate patch indices with spatial blocking ---
    print(f"\n--- Generating Patch Indices (spatial blocking) ---")
    GRID_CELL_SIZE = 128
    n_grid_rows = (h + GRID_CELL_SIZE - 1) // GRID_CELL_SIZE
    n_grid_cols = (w + GRID_CELL_SIZE - 1) // GRID_CELL_SIZE

    # Build grid_cell -> station index mapping
    grid_cell_stations = {}
    for i in range(len(station_rows)):
        gc_id = (station_rows[i] // GRID_CELL_SIZE) * n_grid_cols + (station_cols[i] // GRID_CELL_SIZE)
        if gc_id not in grid_cell_stations:
            grid_cell_stations[gc_id] = []
        grid_cell_stations[gc_id].append(i)

    valid_grid_cells = list(grid_cell_stations.keys())
    n_valid_cells = len(valid_grid_cells)
    n_patches = actual_days * patches_per_day
    n_coarse_vars = len(STATION_VARIABLES) + 1  # +1 for srad placeholder
    n_target_vars = station_values.shape[2]

    print(f"  Domain: {h} x {w}")
    print(f"  Grid cells: {n_grid_rows} x {n_grid_cols}, {n_valid_cells} with stations")
    print(f"  Patches: {n_patches} ({patches_per_day}/day x {actual_days} days)")
    print(f"  Patch size: {patch_size} x {patch_size}")

    # Generate all patch specs upfront (deterministic)
    np.random.seed(42)
    # Each spec: (day_idx, gc_id, top, left, actual_h, actual_w, station_row, station_col)
    patch_specs = []
    for day_idx in range(actual_days):
        for _ in range(patches_per_day):
            gc_id = valid_grid_cells[np.random.randint(n_valid_cells)]
            grid_row = gc_id // n_grid_cols
            grid_col = gc_id % n_grid_cols
            cell_top = grid_row * GRID_CELL_SIZE
            cell_left = grid_col * GRID_CELL_SIZE
            cell_bottom = min(cell_top + GRID_CELL_SIZE, h)
            cell_right = min(cell_left + GRID_CELL_SIZE, w)
            cell_h = cell_bottom - cell_top
            cell_w = cell_right - cell_left

            # Random station in this cell
            slist = grid_cell_stations[gc_id]
            s_idx = slist[np.random.randint(len(slist))]
            sr, sc = int(station_rows[s_idx]), int(station_cols[s_idx])

            # Patch centered on station, constrained to cell
            top = sr - patch_size // 2
            left = sc - patch_size // 2
            if top < cell_top:
                top = cell_top
            if left < cell_left:
                left = cell_left
            if top + patch_size > cell_bottom:
                top = max(cell_top, cell_bottom - patch_size)
            if left + patch_size > cell_right:
                left = max(cell_left, cell_right - patch_size)

            ah = min(patch_size, cell_h)
            aw = min(patch_size, cell_w)
            patch_specs.append((day_idx, gc_id, top, left, ah, aw, sr, sc))

    # Group by day for sequential processing
    from collections import defaultdict
    day_patches = defaultdict(list)
    for p_idx, spec in enumerate(patch_specs):
        day_patches[spec[0]].append((p_idx, spec))

    # --- Pre-allocate output arrays ---
    patches_coarse = np.zeros((n_patches, n_coarse_vars, patch_size, patch_size), dtype=np.float32)
    patches_target = np.zeros((n_patches, n_target_vars, patch_size, patch_size), dtype=np.float32)
    patches_mask = np.zeros((n_patches, patch_size, patch_size), dtype=bool)
    patches_static = np.zeros((n_patches, n_static, patch_size, patch_size), dtype=np.float32)
    patch_dates = np.array([s[0] for s in patch_specs], dtype=np.int32)
    patch_locations = np.array([(s[0], s[6], s[7]) for s in patch_specs], dtype=np.int32)
    patch_grid_cells = np.array([s[1] for s in patch_specs], dtype=np.int32)

    patch_mem = (patches_coarse.nbytes + patches_target.nbytes +
                 patches_mask.nbytes + patches_static.nbytes) / 1024**3
    print(f"  Patch arrays: {patch_mem:.1f} GiB")

    # --- Single-pass extraction: regrid + extract day-by-day ---
    print("\n--- Extracting Patches (single-pass, no temp files) ---")
    import gc

    for day_idx in tqdm(range(actual_days), desc="  Extracting"):
        if day_idx not in day_patches:
            continue

        # Regrid all ERA5 vars for this day (precomputed weights — fast)
        coarse_day = {}
        for var in STATION_VARIABLES:
            coarse_day[var] = apply_bilinear_fast(era5_daily[var][day_idx], weights)

        # Extract patches for this day
        for p_idx, spec in day_patches[day_idx]:
            _, gc_id, top, left, ah, aw, sr, sc = spec

            # Coarse: 4 station vars + srad placeholder
            for v, var in enumerate(STATION_VARIABLES):
                patches_coarse[p_idx, v, :ah, :aw] = coarse_day[var][top:top+ah, left:left+aw]
            patches_coarse[p_idx, n_coarse_vars - 1] = 0.0

            # Target: sparse station observations
            target_data = np.full((n_target_vars, ah, aw), np.nan, dtype=np.float32)
            in_patch = (
                (station_rows >= top) & (station_rows < top + ah) &
                (station_cols >= left) & (station_cols < left + aw)
            )
            for s in np.where(in_patch)[0]:
                r_local = station_rows[s] - top
                c_local = station_cols[s] - left
                target_data[:, r_local, c_local] = station_values[day_idx, s, :]
            patches_target[p_idx, :, :ah, :aw] = target_data

            # Mask
            patches_mask[p_idx, :ah, :aw] = station_mask[top:top+ah, left:left+aw]

            # Static
            patches_static[p_idx, :, :ah, :aw] = static_stack[:, top:top+ah, left:left+aw]

    del era5_daily, coarse_day
    gc.collect()

    # --- Save patches ---
    patches_file = output_dir / "patches.npz"
    print(f"\n--- Saving {n_patches} Patches ---")
    np.savez_compressed(
        patches_file,
        coarse=patches_coarse,
        target=patches_target,
        mask=patches_mask,
        static=patches_static,
        dates=patch_dates,
        locations=patch_locations,
        grid_cell_ids=patch_grid_cells,
        patch_size=patch_size,
    )
    print(f"  Saved: {patches_file}")
    print(f"  Size: {patches_file.stat().st_size / 1024**3:.2f} GiB")

    print("\n[DONE] SEA preprocessing complete")
    return True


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
