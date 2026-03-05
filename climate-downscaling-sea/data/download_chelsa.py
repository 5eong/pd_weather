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
    """Crop CHELSA global tile to domain bounds."""
    west, south, east, north = bounds

    with rasterio.open(tif_file) as src:
        # Get window for domain
        window = from_bounds(west, south, east, north, src.transform)

        # Read data
        data = src.read(1, window=window)

        # Get transform for cropped window
        transform = src.window_transform(window)

        return data, transform


def process_chelsa_for_domain(chelsa_data, domain, year, output_dir):
    """
    Download and process CHELSA data for a specific domain.

    Args:
        chelsa_data: Dict of {variable: {date: url}}
        domain: Domain dict with bounds
        year: Year to process
        output_dir: Where to save processed data

    Returns:
        Dict of {variable: numpy array of shape (n_days, H, W)}
    """
    print(f"\nProcessing CHELSA for {domain['name']}...")

    bounds = (domain['lon_min'], domain['lat_min'],
             domain['lon_max'], domain['lat_max'])

    # Variables to process
    variables = ['tasmin', 'tasmax', 'tas', 'rsds', 'prec', 'ps']

    # Create output arrays
    n_days = 365  # 2023 is not a leap year
    output_data = {}

    # Get grid size from first file
    start_date = datetime(year, 1, 1)
    test_url = chelsa_data['tasmin'][start_date.strftime('%Y%m%d')]
    test_file = output_dir / "temp_test.tif"

    print("Downloading test tile to determine grid size...")
    download_chelsa_tile(test_url, test_file)
    test_data, test_transform = crop_chelsa_to_domain(test_file, bounds)
    h, w = test_data.shape
    test_file.unlink()

    print(f"Domain grid size: {h} × {w} pixels")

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
                data, _ = crop_chelsa_to_domain(cache_file, bounds)
                data = data.astype(np.float32)

                # Convert units based on variable
                if var in ['tasmin', 'tasmax', 'tas']:
                    # Temperature: °C × 10 → °C
                    data = data / 10.0
                    data[data < -100] = np.nan
                elif var == 'prec':
                    # Precipitation: kg/m²/day (already in correct units)
                    data[data < 0] = np.nan
                elif var == 'rsds':
                    # Shortwave radiation: W/m²
                    data[data < 0] = np.nan
                elif var == 'ps':
                    # Surface pressure: Pa
                    data[data < 50000] = np.nan  # Invalid if < 500 hPa

                var_data[day] = data

            except Exception as e:
                print(f"  ERROR processing {date_str}: {e}")

        output_data[var] = var_data

        # Report statistics
        valid_days = (~np.isnan(var_data[:, 0, 0])).sum()
        print(f"  Processed {valid_days}/{n_days} days")
        if valid_days > 0:
            valid_data = var_data[~np.isnan(var_data)]
            if var in ['tasmin', 'tasmax', 'tas']:
                unit = "°C"
            elif var == 'prec':
                unit = "kg/m²/day"
            elif var == 'rsds':
                unit = "W/m²"
            elif var == 'ps':
                unit = "Pa"
            else:
                unit = ""
            print(f"  Range: {valid_data.min():.1f} to {valid_data.max():.1f} {unit}")

    return output_data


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

    if not url_file.exists():
        print(f"ERROR: URL file not found: {url_file}")
        print("Please ensure envidatS3paths.txt exists in data/cache/chelsa/")
        sys.exit(1)

    # Parse URLs
    print("Parsing CHELSA URLs...")
    chelsa_data = parse_chelsa_urls(url_file)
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

        processed = process_chelsa_for_domain(
            chelsa_data, domain, args.year, domain_cache
        )

        # Save processed data
        output_file = output_dir / f"{output_name}_{args.year}.npz"
        np.savez_compressed(
            output_file,
            **processed,
            lats=np.linspace(domain['lat_max'], domain['lat_min'], processed['tasmin'].shape[1]),
            lons=np.linspace(domain['lon_min'], domain['lon_max'], processed['tasmin'].shape[2]),
        )

        print(f"\n✓ Saved: {output_file}")
        print(f"  Size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")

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
