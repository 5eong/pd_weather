#!/usr/bin/env python3
"""
Download and process CHELSA climate data as additional conditioning layer.

CHELSA provides high-resolution (~1km) daily climate data:
- tasmin: Daily minimum temperature (°C)
- tasmax: Daily maximum temperature (°C)
- tas: Daily mean temperature (°C)

These will be added as additional conditioning channels alongside ERA5-Land.

Usage:
    python download_chelsa.py pretrain
    python download_chelsa.py finetune
    python download_chelsa.py both

Requirements:
    pip install rasterio numpy requests

Input:
    cache/chelsa/envidatS3paths.txt - List of CHELSA URLs
"""

import argparse
import sys
from pathlib import Path
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import rasterio
from rasterio.windows import from_bounds

# Add src to path
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import PRETRAIN_DOMAIN, FINETUNE_DOMAIN


BASE_URL = "https://os.unil.cloud.switch.ch/chelsa02/chelsa/global/daily"
CHELSA_VARIABLES = ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']


def generate_chelsa_urls(year):
    """Generate CHELSA download URLs for all variables and days in a year."""
    import calendar
    data = {}
    for var in CHELSA_VARIABLES:
        data[var] = {}
        for month in range(1, 13):
            n_days = calendar.monthrange(year, month)[1]
            for day in range(1, n_days + 1):
                date = datetime(year, month, day)
                date_str = date.strftime('%Y%m%d')
                url = (f"{BASE_URL}/{var}/{year}/"
                       f"CHELSA_{var}_{day:02d}_{month:02d}_{year}_V.2.1.tif")
                data[var][date_str] = url
    return data


def parse_chelsa_urls(url_file):
    """Parse CHELSA URL file and organize by variable and date."""
    with open(url_file, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]

    # Organize by variable and date
    data = {}
    for url in urls:
        try:
            # Parse: CHELSA_tasmin_01_01_2023_V.2.1.tif
            # Format: CHELSA_variable_DD_MM_YYYY_version.tif
            filename = url.split('/')[-1].replace('.tif', '')
            parts = filename.split('_')

            var = parts[1]  # tasmin, tasmax, tas, rsds, prec, ps
            day = int(parts[2])
            month = int(parts[3])
            year = int(parts[4])

            date = datetime(year, month, day)
            date_str = date.strftime('%Y%m%d')

            if var not in data:
                data[var] = {}
            data[var][date_str] = url

        except (ValueError, IndexError) as e:
            print(f"ERROR parsing URL: {url}")
            print(f"  Filename: {filename}")
            print(f"  Parts: {parts}")
            print(f"  Error: {e}")
            raise

    return data


def download_chelsa_tile(url, output_file):
    """Download CHELSA tile."""
    try:
        urllib.request.urlretrieve(url, output_file)
        return True
    except Exception as e:
        print(f"ERROR downloading {url}: {e}")
        return False


def crop_chelsa_to_domain(tif_file, bounds):
    """Crop CHELSA global tile to domain bounds. Returns (data, transform, nodata)."""
    west, south, east, north = bounds

    with rasterio.open(tif_file) as src:
        # Get window for domain
        window = from_bounds(west, south, east, north, src.transform)

        # Read data
        data = src.read(1, window=window)

        # Get transform for cropped window
        transform = src.window_transform(window)
        nodata = src.nodata

        return data, transform, nodata


def process_chelsa_for_domain(chelsa_data, domain, year, output_dir):
    """
    Download and process CHELSA data for a specific domain.

    Memory-efficient: processes one variable at a time and saves each to a
    temporary .npy file, so only one (n_days, H, W) array is in memory at once.

    Args:
        chelsa_data: Dict of {variable: {date: url}}
        domain: Domain dict with bounds
        year: Year to process
        output_dir: Where to save processed data

    Returns:
        Dict of {variable: Path to .npy file}
    """
    import calendar

    print(f"\nProcessing CHELSA for {domain['name']}...")

    bounds = (domain['lon_min'], domain['lat_min'],
             domain['lon_max'], domain['lat_max'])

    # Variables to process
    variables = ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']

    # Count days in year
    n_days = 366 if calendar.isleap(year) else 365

    # Get grid size from first file
    start_date = datetime(year, 1, 1)
    test_url = chelsa_data['tasmin'][start_date.strftime('%Y%m%d')]
    test_file = output_dir / "temp_test.tif"

    print("Downloading test tile to determine grid size...")
    download_chelsa_tile(test_url, test_file)
    test_data, test_transform, _ = crop_chelsa_to_domain(test_file, bounds)
    h, w = test_data.shape
    test_file.unlink()

    print(f"Domain grid size: {h} × {w} pixels")
    mem_per_var = n_days * h * w * 4 / (1024**3)
    print(f"Memory per variable: {mem_per_var:.1f} GiB")

    var_files = {}

    for var in variables:
        if var not in chelsa_data:
            print(f"WARNING: {var} not found in CHELSA data")
            continue

        print(f"\nProcessing {var}...")
        var_data = np.full((n_days, h, w), np.nan, dtype=np.float32)

        for day in range(n_days):
            date = start_date + timedelta(days=day)
            date_str = date.strftime('%Y%m%d')

            if date_str not in chelsa_data[var]:
                print(f"  WARNING: {date_str} not found for {var}")
                continue

            url = chelsa_data[var][date_str]
            cache_file = output_dir / f"{var}_{date_str}.tif"

            if day % 50 == 0:
                print(f"  Day {day+1}/{n_days} ({date_str})")

            # Download if not cached
            if not cache_file.exists():
                success = download_chelsa_tile(url, cache_file)
                if not success:
                    continue

            # Crop to domain
            try:
                data, _, nodata = crop_chelsa_to_domain(cache_file, bounds)
                data = data.astype(np.float32)

                # Mask nodata values BEFORE unit conversion
                if nodata is not None:
                    data[data == nodata] = np.nan
                # Also mask common fill values (65535 for uint16, -9999, etc.)
                data[data >= 65535] = np.nan
                data[data <= -9999] = np.nan

                # Convert units based on variable
                if var in ['tasmin', 'tasmax', 'tas']:
                    # CHELSA v2.1 temperature: stored as K × 10 (or °C × 10)
                    # Values > 1000 are likely Kelvin × 10
                    valid = ~np.isnan(data)
                    if valid.any() and np.nanmedian(data[valid]) > 1000:
                        # Kelvin × 10 → °C
                        data[valid] = data[valid] / 10.0 - 273.15
                    else:
                        # °C × 10 → °C
                        data = data / 10.0
                    # Sanity check: temperatures outside [-90, 70] °C are invalid
                    data[(data < -90) | (data > 70)] = np.nan
                elif var == 'prec':
                    # Precipitation: kg/m²/day
                    data[(data < 0) | (data > 1000)] = np.nan
                elif var == 'rsds':
                    # Shortwave radiation: W/m² (or J/m²/day)
                    data[(data < 0) | (data > 50000)] = np.nan
                elif var == 'ps':
                    # Surface pressure: Pa
                    data[(data < 10000) | (data > 120000)] = np.nan

                var_data[day] = data

            except Exception as e:
                print(f"  ERROR processing {date_str}: {e}")

        # Save to temporary .npy file to free memory
        npy_path = output_dir / f"{var}_{year}.npy"
        np.save(npy_path, var_data)
        var_files[var] = npy_path

        # Report statistics
        valid_days = (~np.isnan(var_data[:, 0, 0])).sum()
        print(f"  Processed {valid_days}/{n_days} days")
        if valid_days > 0:
            valid_mask = ~np.isnan(var_data)
            if valid_mask.any():
                vmin = np.nanmin(var_data)
                vmax = np.nanmax(var_data)
                unit = {'tasmin': '°C', 'tasmax': '°C', 'tas': '°C',
                        'prec': 'kg/m²/day', 'rsds': 'W/m²', 'ps': 'Pa'}.get(var, '')
                print(f"  Range: {vmin:.1f} to {vmax:.1f} {unit}")

        # Free memory before next variable
        del var_data

    return var_files


def main():
    parser = argparse.ArgumentParser(description="Download CHELSA climate data")
    parser.add_argument('mode', choices=['pretrain', 'finetune', 'both'])
    parser.add_argument('--year', type=int, default=2023)

    args = parser.parse_args()

    # Paths
    base_dir = Path(__file__).parent
    url_file = base_dir / "cache" / "chelsa" / "envidatS3paths.txt"
    cache_dir = base_dir / "cache" / "chelsa" / "tiles"
    output_dir = base_dir / "processed" / "chelsa"

    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if url_file.exists():
        # Parse URLs from file
        print("Parsing CHELSA URLs from file...")
        chelsa_data = parse_chelsa_urls(url_file)
    else:
        # Generate URLs directly
        print(f"No URL file found, generating URLs for year {args.year}...")
        chelsa_data = generate_chelsa_urls(args.year)

    print(f"Found {len(chelsa_data)} variables: {list(chelsa_data.keys())}")
    for var in chelsa_data:
        print(f"  {var}: {len(chelsa_data[var])} days")

    # Process domains
    domains = []
    if args.mode in ['pretrain', 'both']:
        domains.append(('pretrain', PRETRAIN_DOMAIN, 'chelsa_pretrain'))
    if args.mode in ['finetune', 'both']:
        domains.append(('finetune', FINETUNE_DOMAIN, 'chelsa_finetune'))

    for mode, domain, output_name in domains:
        print(f"\n{'='*70}")
        print(f"Processing {mode.upper()}: {domain['name']}")
        print(f"{'='*70}")

        domain_cache = cache_dir / mode
        domain_cache.mkdir(exist_ok=True)

        var_files = process_chelsa_for_domain(
            chelsa_data, domain, args.year, domain_cache
        )

        # Save each variable as a separate compressed .npz to avoid OOM
        # (loading all 6 vars × 365 × H × W at once would exceed memory)
        var_output_dir = output_dir / output_name
        var_output_dir.mkdir(exist_ok=True)

        # Load first variable to get grid dimensions
        first_var = list(var_files.keys())[0]
        first_data = np.load(var_files[first_var])
        _, h, w = first_data.shape
        del first_data

        # Save coordinates
        coords_file = var_output_dir / "coords.npz"
        np.savez_compressed(
            coords_file,
            lats=np.linspace(domain['lat_max'], domain['lat_min'], h),
            lons=np.linspace(domain['lon_min'], domain['lon_max'], w),
        )

        # Save each variable individually
        total_size = 0
        for var, npy_path in var_files.items():
            out_path = var_output_dir / f"{var}.npz"
            print(f"  Compressing {var}...")
            data = np.load(npy_path)
            np.savez_compressed(out_path, data=data)
            del data
            npy_path.unlink()  # Free disk space immediately
            fsize = out_path.stat().st_size / (1024 * 1024)
            total_size += fsize
            print(f"    → {out_path.name}: {fsize:.1f} MB")

        print(f"\n✓ Saved to: {var_output_dir}/")
        print(f"  Total size: {total_size:.1f} MB")

    print(f"\n{'='*70}")
    print("DONE! CHELSA data saved to data/processed/chelsa/")
    print(f"{'='*70}")
    print("\nData source: CHELSA v2.1 (Karger et al. 2021)")
    print("https://chelsa-climate.org/")
    print("\nNext steps:")
    print("1. Update model_config.py to add CHELSA channels")
    print("2. Update datasets to load CHELSA data")
    print("3. Retrain with additional conditioning")


if __name__ == '__main__':
    main()
