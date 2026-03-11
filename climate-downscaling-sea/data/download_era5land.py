#!/usr/bin/env python3
"""
Unified ERA5-Land download script for both pre-training and fine-tuning.

Downloads ERA5-Land at 0.1° resolution (~9km) for:
- Pretrain: Mexico and Central America (PRETRAIN_DOMAIN, PRETRAIN_YEARS)
- Finetune: SEA/Thailand (FINETUNE_DOMAIN, FINETUNE_YEARS)

Variables downloaded:
- Hourly: 2m_temperature, total_precipitation, 2m_dewpoint_temperature,
          surface_solar_radiation_downwards
- Static: geopotential, land_sea_mask (from ERA5 single-levels)

Output directories:
- Pretrain: data/era5_pretrain/
- Finetune: data/era5_finetune/

Usage:
    python download_era5land.py --mode pretrain
    python download_era5land.py --mode finetune
    python download_era5land.py --mode pretrain --year 2023 --months 1,2,3
"""

import os
import sys
from pathlib import Path
import argparse

# Add src to path
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import (
    ERA5_LAND_VARIABLES,
    ERA5_LAND_VARIABLE_INFO,
    ERA5_STATIC_VARIABLES,
    PRETRAIN_DOMAIN,
    PRETRAIN_YEARS,
    FINETUNE_DOMAIN,
    FINETUNE_YEARS,
)

DATA_DIR = Path(__file__).parent


def get_config(mode: str) -> dict:
    """Get domain and year configuration based on mode."""
    if mode == 'pretrain':
        return {
            'domain': PRETRAIN_DOMAIN,
            'years': list(range(PRETRAIN_YEARS[0], PRETRAIN_YEARS[1] + 1)),
            'output_dir': DATA_DIR / "era5_pretrain",
        }
    elif mode == 'finetune':
        return {
            'domain': FINETUNE_DOMAIN,
            'years': list(range(FINETUNE_YEARS[0], FINETUNE_YEARS[1] + 1)),
            'output_dir': DATA_DIR / "era5_finetune",
        }
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'pretrain' or 'finetune'.")


def download_era5land_hourly(
    variable: str,
    year: int,
    domain: dict,
    output_dir: Path,
    months: list = None,
) -> bool:
    """
    Download hourly ERA5-Land data for a variable.

    Uses 'reanalysis-era5-land' dataset at 0.1° resolution (~9km).
    Downloads month-by-month to avoid CDS API size limits, then merges.

    Args:
        variable: ERA5-Land variable name (e.g., '2m_temperature')
        year: Year to download
        domain: Dict with lat_min, lat_max, lon_min, lon_max
        output_dir: Output directory
        months: List of months (1-12), default all

    Returns:
        True if successful
    """
    import cdsapi
    import xarray as xr

    if months is None:
        months = list(range(1, 13))

    var_short = ERA5_LAND_VARIABLE_INFO[variable]['short_name']
    output_path = output_dir / f"era5land_{var_short}_{year}.nc"

    if output_path.exists():
        print(f"    [SKIP] {output_path.name} exists")
        return True

    # CDS API bounding box: [N, W, S, E]
    area = [
        domain['lat_max'],  # North
        domain['lon_min'],  # West
        domain['lat_min'],  # South
        domain['lon_max'],  # East
    ]

    print(f"    Area: {area}")
    print(f"    Downloading {len(months)} months separately (CDS size limit)...")

    c = cdsapi.Client()
    monthly_files = []

    try:
        for month in months:
            month_path = output_dir / f"era5land_{var_short}_{year}_{month:02d}.nc"
            monthly_files.append(month_path)

            if month_path.exists():
                print(f"      Month {month:02d}: [CACHED]")
                continue

            print(f"      Month {month:02d}: downloading...")

            c.retrieve(
                'reanalysis-era5-land',  # ERA5-Land at 0.1° resolution
                {
                    'variable': variable,
                    'year': str(year),
                    'month': f'{month:02d}',
                    'day': [f'{d:02d}' for d in range(1, 32)],
                    'time': [f'{h:02d}:00' for h in range(24)],
                    'area': area,
                    'data_format': 'netcdf',
                    'download_format': 'unarchived',
                },
                str(month_path)
            )

        # Merge all monthly files
        print(f"    Merging {len(monthly_files)} monthly files...")
        datasets = [xr.open_dataset(f) for f in monthly_files if f.exists()]

        # Handle both 'time' and 'valid_time' dimension names
        time_dim = 'valid_time' if 'valid_time' in datasets[0].dims else 'time'
        merged = xr.concat(datasets, dim=time_dim)
        merged = merged.sortby(time_dim)
        merged.to_netcdf(output_path)

        # Close and cleanup
        for ds in datasets:
            ds.close()
        merged.close()

        # Remove monthly files
        for f in monthly_files:
            if f.exists():
                f.unlink()

        print(f"    SUCCESS: {output_path.name}")
        return True

    except Exception as e:
        print(f"    ERROR: {e}")
        return False


def download_era5_static(
    variable: str,
    domain: dict,
    output_dir: Path,
) -> bool:
    """Download static ERA5 variable (geopotential or land-sea mask)."""
    import cdsapi

    var_short = ERA5_STATIC_VARIABLES[variable]['short_name']
    output_path = output_dir / f"era5_{var_short}_static.nc"

    if output_path.exists():
        print(f"    [SKIP] {output_path.name} exists")
        return True

    area = [
        domain['lat_max'],
        domain['lon_min'],
        domain['lat_min'],
        domain['lon_max'],
    ]

    print(f"    Area: {area}")

    c = cdsapi.Client()

    try:
        c.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': variable,
                'year': '2020',  # Static vars don't change, use any year
                'month': '01',
                'day': '01',
                'time': '00:00',
                'area': area,
                'data_format': 'netcdf',
                'download_format': 'unarchived',
            },
            str(output_path)
        )
        print(f"    SUCCESS: {output_path.name}")
        return True

    except Exception as e:
        print(f"    ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download ERA5-Land data from CDS API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download all pretrain data (US Pacific NW, 2023)
    python download_era5land.py --mode pretrain

    # Download all finetune data (SEA, 2018-2019)
    python download_era5land.py --mode finetune

    # Download specific year and months
    python download_era5land.py --mode pretrain --year 2022 --months 1,2,3

    # Download only static variables
    python download_era5land.py --mode pretrain --static-only
        """
    )
    parser.add_argument("--mode", type=str, required=True, choices=['pretrain', 'finetune'],
                       help="Download mode: 'pretrain' (US domain) or 'finetune' (SEA domain)")
    parser.add_argument("--year", type=int, default=None,
                       help="Specific year to download (default: all years for the mode)")
    parser.add_argument("--months", type=str, default=None,
                       help="Months as comma-separated list (e.g., '1,2,3' for Jan-Mar)")
    parser.add_argument("--static-only", action="store_true",
                       help="Only download static variables")
    parser.add_argument("--hourly-only", action="store_true",
                       help="Only download hourly variables")

    args = parser.parse_args()

    # Get configuration based on mode
    config = get_config(args.mode)
    domain = config['domain']
    output_dir = config['output_dir']

    # Override years if specified
    years = [args.year] if args.year else config['years']

    # Parse months
    months = None
    if args.months:
        months = [int(m) for m in args.months.split(",")]

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"ERA5-Land Data Download ({args.mode.upper()} mode)")
    print("=" * 60)
    print(f"ERA5-Land variables: {ERA5_LAND_VARIABLES}")
    print(f"Static variables: {list(ERA5_STATIC_VARIABLES.keys())}")
    print(f"Domain: {domain['name']}")
    print(f"  Lat: {domain['lat_min']}° to {domain['lat_max']}°")
    print(f"  Lon: {domain['lon_min']}° to {domain['lon_max']}°")
    print(f"Years: {years}")
    if months:
        print(f"Months: {months}")
    print(f"Output: {output_dir}")
    print("=" * 60)

    success = 0
    total = 0

    # Download static variables
    if not args.hourly_only:
        print("\n--- Static Variables ---")
        for var in ERA5_STATIC_VARIABLES:
            total += 1
            print(f"\n[{var}]")
            if download_era5_static(var, domain, output_dir):
                success += 1

    # Download hourly variables from ERA5-Land
    if not args.static_only:
        print("\n--- ERA5-Land Hourly Variables (0.1° resolution) ---")
        for year in years:
            print(f"\n=== Year {year} ===")
            for var in ERA5_LAND_VARIABLES:
                total += 1
                print(f"\n[{var}]")
                if download_era5land_hourly(var, year, domain, output_dir, months):
                    success += 1

    print("\n" + "=" * 60)
    print(f"Downloaded: {success}/{total} files")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
