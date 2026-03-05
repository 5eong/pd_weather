#!/usr/bin/env python3
"""
Download DAYMET 1km daily climate data for pre-training.

Uses direct HTTPS download from ORNL DAAC, then subsets locally.
This is faster than streaming via earthaccess for large files.

DAYMET variables:
- tmax: Daily maximum 2m temperature (°C)
- tmin: Daily minimum 2m temperature (°C)
- prcp: Daily precipitation (mm)
- vp: Vapour pressure (Pa)
- srad: Shortwave radiation (W/m²)
"""

import os
import sys
from pathlib import Path
import argparse
import subprocess
import numpy as np

# Add src to path for config imports
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import (
    DAYMET_VARIABLES,
    PRETRAIN_DOMAIN,
    PRETRAIN_YEARS,
)

# ORNL DAAC base URL for DAYMET V4R1
ORNL_BASE = "https://data.ornldaac.earthdata.nasa.gov/protected/daymet/Daymet_Daily_V4R1/data"

# Output directories
OUTPUT_DIR = Path(__file__).parent / "daymet"
CACHE_DIR = Path(__file__).parent / "daymet/cache"  # Full files cached here

# Default token
EARTHDATA_TOKEN = os.environ.get("EARTHDATA_TOKEN", None)


def download_file_with_curl(url: str, output_path: Path, token: str) -> bool:
    """Download a file using curl with bearer token auth."""
    print(f"  Downloading: {url.split('/')[-1]}")
    print(f"  To: {output_path}")

    cmd = [
        "curl", "-L", "-C", "-",  # Follow redirects, resume if possible
        "-H", f"Authorization: Bearer {token}",
        "-o", str(output_path),
        url
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: curl failed: {result.stderr}")
            return False
        return True
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def find_xy_indices(ds, lat_min, lat_max, lon_min, lon_max):
    """Find x,y indices for a lat/lon bounding box in DAYMET projection."""
    lats = ds['lat'].values
    lons = ds['lon'].values

    # Create mask for points within domain
    mask = (
        (lats >= lat_min) & (lats <= lat_max) &
        (lons >= lon_min) & (lons <= lon_max)
    )

    y_indices, x_indices = np.where(mask)

    if len(y_indices) == 0:
        raise ValueError(f"No points found in domain")

    y_start, y_end = int(y_indices.min()), int(y_indices.max()) + 1
    x_start, x_end = int(x_indices.min()), int(x_indices.max()) + 1

    # Add buffer
    buffer = 5
    y_start = max(0, y_start - buffer)
    y_end = min(ds.sizes['y'], y_end + buffer)
    x_start = max(0, x_start - buffer)
    x_end = min(ds.sizes['x'], x_end + buffer)

    return y_start, y_end, x_start, x_end


def subset_and_save(cache_path: Path, output_path: Path, variable: str, domain: dict) -> bool:
    """Load cached full file, subset to domain, and save."""
    import xarray as xr

    print(f"  Loading cached file...")
    try:
        ds = xr.open_dataset(cache_path)
        print(f"    Full size: time={ds.sizes['time']}, y={ds.sizes['y']}, x={ds.sizes['x']}")

        # Find subset indices
        print(f"  Finding spatial subset...")
        y_start, y_end, x_start, x_end = find_xy_indices(
            ds, domain['lat_min'], domain['lat_max'],
            domain['lon_min'], domain['lon_max']
        )
        print(f"    Subset: y=[{y_start}:{y_end}], x=[{x_start}:{x_end}]")

        # Subset
        ds_subset = ds.isel(y=slice(y_start, y_end), x=slice(x_start, x_end))
        print(f"    Subset size: time={ds_subset.sizes['time']}, y={ds_subset.sizes['y']}, x={ds_subset.sizes['x']}")

        # Save
        print(f"  Saving subset to {output_path.name}...")
        ds_subset.to_netcdf(output_path)

        # Stats
        var_data = ds_subset[variable]
        print(f"    Stats: min={float(var_data.min()):.2f}, max={float(var_data.max()):.2f}, mean={float(var_data.mean()):.2f}")

        ds_subset.close()
        ds.close()
        return True

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def download_daymet_variable(variable: str, year: int, domain: dict,
                             output_dir: Path, cache_dir: Path, token: str) -> bool:
    """Download and subset a single DAYMET variable."""

    output_path = output_dir / f"daymet_{variable}_{year}.nc"

    if output_path.exists():
        print(f"  [SKIP] {output_path.name} already exists")
        return True

    # Check cache
    filename = f"daymet_v4_daily_na_{variable}_{year}.nc"
    cache_path = cache_dir / filename
    url = f"{ORNL_BASE}/{filename}"

    # Download if not cached
    if not cache_path.exists():
        print(f"\n  Downloading full file (this may take a while)...")
        if not download_file_with_curl(url, cache_path, token):
            return False
        print(f"  Download complete: {cache_path.stat().st_size / 1e9:.2f} GB")
    else:
        print(f"  Using cached: {cache_path.name} ({cache_path.stat().st_size / 1e9:.2f} GB)")

    # Subset and save
    return subset_and_save(cache_path, output_path, variable, domain)


def download_all_daymet(
    variables: list = None,
    years: tuple = None,
    domain: dict = None,
    output_dir: Path = None,
    cache_dir: Path = None,
    token: str = None,
):
    """Download all DAYMET variables."""
    if variables is None:
        variables = DAYMET_VARIABLES
    if years is None:
        years = PRETRAIN_YEARS
    if domain is None:
        domain = PRETRAIN_DOMAIN
    if output_dir is None:
        output_dir = OUTPUT_DIR
    if cache_dir is None:
        cache_dir = CACHE_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DAYMET Data Download (direct HTTPS + local subset)")
    print("=" * 60)
    print(f"Variables: {variables}")
    print(f"Years: {years[0]} to {years[1]}")
    print(f"Domain: {domain['name']}")
    print(f"  Lat: {domain['lat_min']}° to {domain['lat_max']}°")
    print(f"  Lon: {domain['lon_min']}° to {domain['lon_max']}°")
    print(f"Output: {output_dir}")
    print(f"Cache: {cache_dir}")
    print("=" * 60)

    if not token:
        print("\nERROR: No Earthdata token provided.")
        print("Set EARTHDATA_TOKEN environment variable or use --token")
        return False

    success_count = 0
    total_count = 0

    for year in range(years[0], years[1] + 1):
        print(f"\n{'='*40}")
        print(f"Year {year}")
        print(f"{'='*40}")

        for variable in variables:
            total_count += 1
            print(f"\n[{variable}]")

            if download_daymet_variable(variable, year, domain, output_dir, cache_dir, token):
                success_count += 1

    print("\n" + "=" * 60)
    print(f"Download complete: {success_count}/{total_count} files")
    print("=" * 60)

    return success_count == total_count


def print_statistics(output_dir: Path):
    """Print statistics about downloaded DAYMET data."""
    import xarray as xr

    print("\n" + "=" * 60)
    print("DAYMET Data Statistics")
    print("=" * 60)

    nc_files = sorted(output_dir.glob("daymet_*.nc"))
    if not nc_files:
        print("No NetCDF files found!")
        return

    for nc_file in nc_files:
        print(f"\nFile: {nc_file.name}")
        try:
            ds = xr.open_dataset(nc_file)

            var_names = [v for v in ds.data_vars
                        if v not in ['lat', 'lon', 'lambert_conformal_conic', 'crs', 'yearday', 'time_bnds']]

            if var_names:
                var_name = var_names[0]
                data = ds[var_name]

                print(f"  Variable: {var_name}")
                print(f"  Shape: {data.shape}")
                print(f"  Min: {float(data.min()):.2f}")
                print(f"  Max: {float(data.max()):.2f}")
                print(f"  Mean: {float(data.mean()):.2f}")

                # Resolution
                if 'x' in ds.coords and 'y' in ds.coords:
                    dx = np.abs(np.diff(ds['x'].values)).mean()
                    dy = np.abs(np.diff(ds['y'].values)).mean()
                    print(f"  Resolution: {dx:.0f}m x {dy:.0f}m")

                # NaN check
                nan_count = int(np.isnan(data.values).sum())
                total = data.size
                nan_pct = 100 * nan_count / total
                print(f"  NaN: {nan_count}/{total} ({nan_pct:.2f}%)")

            ds.close()
        except Exception as e:
            print(f"  Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download DAYMET data")
    parser.add_argument("--years", type=str, default=None,
                       help="Year range as 'start,end'")
    parser.add_argument("--variables", type=str, default=None,
                       help="Comma-separated variables")
    parser.add_argument("--token", type=str, default=EARTHDATA_TOKEN,
                       help="Earthdata JWT token")
    parser.add_argument("--stats-only", action="store_true",
                       help="Only print stats")
    parser.add_argument("--keep-cache", action="store_true",
                       help="Keep cached full files after subsetting")

    args = parser.parse_args()

    years = PRETRAIN_YEARS
    if args.years:
        start, end = args.years.split(",")
        years = (int(start), int(end))

    variables = DAYMET_VARIABLES
    if args.variables:
        variables = args.variables.split(",")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stats_only:
        print_statistics(OUTPUT_DIR)
        return

    success = download_all_daymet(
        variables=variables,
        years=years,
        domain=PRETRAIN_DOMAIN,
        output_dir=OUTPUT_DIR,
        cache_dir=CACHE_DIR,
        token=args.token,
    )

    if success:
        print_statistics(OUTPUT_DIR)

        if not args.keep_cache:
            print("\nCleaning up cache...")
            for f in CACHE_DIR.glob("*.nc"):
                print(f"  Removing {f.name}")
                f.unlink()
    else:
        print("\nSome downloads failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
