#!/usr/bin/env python3
"""
Download and process static data (elevation + land cover) for climate downscaling.

Data sources:
- Elevation: Copernicus DEM GLO-90 from AWS S3 (90m, global, free)
- Land cover: ESA WorldCover 2020 from AWS S3 (10m, global, free)

Both datasets are publicly available on AWS without authentication.

Usage:
    python download_static_data.py pretrain
    python download_static_data.py finetune
    python download_static_data.py both

    # Download only elevation or land cover
    python download_static_data.py both --elevation-only
    python download_static_data.py both --landcover-only

Requirements:
    pip install boto3 rasterio numpy requests

Author: Claude Code
"""

import argparse
import sys
from pathlib import Path
import urllib.request

import numpy as np
import rasterio

# Add src to path
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import PRETRAIN_DOMAIN, FINETUNE_DOMAIN


# =============================================================================
# ELEVATION (Copernicus DEM)
# =============================================================================

def get_copernicus_tiles(bounds):
    """Get Copernicus DEM GLO-90 tile names for bounds."""
    west, south, east, north = bounds
    tiles = []

    lat_min = int(np.floor(south))
    lat_max = int(np.ceil(north))
    lon_min = int(np.floor(west))
    lon_max = int(np.ceil(east))

    for lat in range(lat_min, lat_max):
        for lon in range(lon_min, lon_max):
            lat_hem = 'N' if lat >= 0 else 'S'
            lon_hem = 'E' if lon >= 0 else 'W'

            tile_name = (
                f"Copernicus_DSM_COG_30_"
                f"{lat_hem}{abs(lat):02d}_00_"
                f"{lon_hem}{abs(lon):03d}_00_DEM"
            )
            tiles.append(tile_name)

    return tiles


def download_copernicus_tile(tile_name, output_file):
    """Download Copernicus DEM tile from S3 using boto3."""
    print(f"  Downloading {tile_name}...")

    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        s3 = boto3.client(
            's3',
            region_name='eu-central-1',
            config=Config(signature_version=UNSIGNED)
        )

        bucket = 'copernicus-dem-90m'
        key = f"{tile_name}/{tile_name}.tif"

        s3.download_file(bucket, key, str(output_file))

        print(f"    ✓ Downloaded ({output_file.stat().st_size / 1024 / 1024:.1f} MB)")
        return True

    except ImportError:
        print("ERROR: boto3 not installed. Install with: pip install boto3")
        sys.exit(1)
    except Exception as e:
        if "404" in str(e) or "NoSuchKey" in str(e):
            print(f"    - Tile not available")
            return False
        else:
            print(f"    ERROR: {e}")
            return False


def download_elevation(domain, mode, cache_dir, output_file):
    """Download and process elevation data."""
    print(f"\n{'='*70}")
    print(f"ELEVATION: {domain['name']}")
    print(f"{'='*70}")

    # Get tiles
    bounds = (domain['lon_min'], domain['lat_min'],
             domain['lon_max'], domain['lat_max'])
    tiles = get_copernicus_tiles(bounds)
    print(f"Need {len(tiles)} Copernicus DEM tiles")

    # Download tiles
    tile_files = []
    for tile_name in tiles:
        tile_file = cache_dir / "elevation" / "tiles" / f"{tile_name}.tif"
        tile_file.parent.mkdir(parents=True, exist_ok=True)

        if not tile_file.exists():
            success = download_copernicus_tile(tile_name, tile_file)
            if success:
                tile_files.append(tile_file)
        else:
            print(f"  Using cached: {tile_name}")
            tile_files.append(tile_file)

    if not tile_files:
        print(f"⚠️  No tiles downloaded")
        return False

    print(f"Downloaded/cached {len(tile_files)}/{len(tiles)} tiles")

    # Merge tiles
    merged_file = cache_dir / "elevation" / "merged" / f"{mode}_merged.tif"
    merged_file.parent.mkdir(parents=True, exist_ok=True)

    if not merged_file.exists():
        print("Merging tiles...")
        src_files = [rasterio.open(f) for f in tile_files if f.exists()]
        if not src_files:
            return False

        mosaic, transform = merge(src_files)

        with rasterio.open(
            merged_file, 'w', driver='GTiff',
            height=mosaic.shape[1], width=mosaic.shape[2],
            count=1, dtype=mosaic.dtype,
            crs=src_files[0].crs, transform=transform, compress='deflate'
        ) as dst:
            dst.write(mosaic[0], 1)

        for src in src_files:
            src.close()
    else:
        print(f"Using cached merged DEM")

    # Process to 1km
    print("Processing to 1km...")
    target_lats, target_lons = get_target_grid(domain)

    with rasterio.open(merged_file) as src:
        elevation_data = src.read(1)
        output_shape = (len(target_lats), len(target_lons))
        elevation_1km = np.full(output_shape, np.nan, dtype=np.float32)

        for i, lat in enumerate(target_lats):
            for j, lon in enumerate(target_lons):
                row, col = src.index(lon, lat)
                if 0 <= row < src.height and 0 <= col < src.width:
                    val = elevation_data[row, col]
                    if val != -32767:  # Copernicus no-data value
                        elevation_1km[i, j] = val

        valid = (~np.isnan(elevation_1km)).sum()
        print(f"  Output: {elevation_1km.shape}, {valid}/{elevation_1km.size} valid pixels")
        if valid > 0:
            print(f"  Range: {np.nanmin(elevation_1km):.0f} to {np.nanmax(elevation_1km):.0f} m")

    np.save(output_file, elevation_1km)
    print(f"✓ Saved: {output_file.name} ({output_file.stat().st_size/1024/1024:.2f} MB)")
    return True


# =============================================================================
# LAND COVER (ESA WorldCover)
# =============================================================================

def get_worldcover_tiles(bounds):
    """Get ESA WorldCover tile names (3° × 3° grid)."""
    west, south, east, north = bounds
    tiles = []

    lat_start = int(np.floor(south / 3) * 3)
    lat_end = int(np.ceil(north / 3) * 3)
    lon_start = int(np.floor(west / 3) * 3)
    lon_end = int(np.ceil(east / 3) * 3)

    for lat in range(lat_start, lat_end, 3):
        for lon in range(lon_start, lon_end, 3):
            lat_hem = 'N' if lat >= 0 else 'S'
            lon_hem = 'E' if lon >= 0 else 'W'
            tile_name = f"{lat_hem}{abs(lat):02d}{lon_hem}{abs(lon):03d}"
            tiles.append(tile_name)

    return tiles


def download_worldcover_tile(tile_name, output_file):
    """Download ESA WorldCover tile from S3."""
    print(f"  Downloading {tile_name}...")

    url = (
        f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/"
        f"ESA_WorldCover_10m_2020_v100_{tile_name}_Map.tif"
    )

    try:
        urllib.request.urlretrieve(url, output_file)
        print(f"    ✓ Downloaded ({output_file.stat().st_size / 1024 / 1024:.1f} MB)")
        return True
    except Exception as e:
        if "404" in str(e):
            print(f"    - Tile not available")
            return False
        else:
            print(f"    ERROR: {e}")
            return False


def download_landcover(domain, mode, cache_dir, output_file):
    """Download and process land cover data."""
    print(f"\n{'='*70}")
    print(f"LAND COVER: {domain['name']}")
    print(f"{'='*70}")

    # Get tiles
    bounds = (domain['lon_min'], domain['lat_min'],
             domain['lon_max'], domain['lat_max'])
    tiles = get_worldcover_tiles(bounds)
    print(f"Need {len(tiles)} ESA WorldCover tiles")

    # Download tiles
    tile_files = []
    for tile_name in tiles:
        tile_file = cache_dir / "landcover" / "tiles" / f"{tile_name}.tif"
        tile_file.parent.mkdir(parents=True, exist_ok=True)

        if not tile_file.exists():
            success = download_worldcover_tile(tile_name, tile_file)
            if success:
                tile_files.append(tile_file)
        else:
            print(f"  Using cached: {tile_name}")
            tile_files.append(tile_file)

    if not tile_files:
        print(f"⚠️  No tiles downloaded")
        return False

    print(f"Downloaded/cached {len(tile_files)}/{len(tiles)} tiles")

    # Aggregate to 1km directly from tiles (no merge — avoids 100+ GiB allocation)
    print("Aggregating to 1km tile-by-tile (memory-efficient)...")
    target_lats, target_lons = get_target_grid(domain)
    output_shape = (len(target_lats), len(target_lons))
    landcover_1km = np.zeros(output_shape, dtype=np.uint8)

    km_per_deg = 111.0
    half_km_deg = 0.5 / km_per_deg  # half a 1km pixel in degrees

    for t_idx, tile_file in enumerate(tile_files):
        if not tile_file.exists():
            continue

        try:
            src = rasterio.open(tile_file)
            tile_bounds = src.bounds  # left, bottom, right, top
            pixel_size = src.res[0]
            tile_west, tile_south, tile_east, tile_north = (
                tile_bounds.left, tile_bounds.bottom,
                tile_bounds.right, tile_bounds.top)

            # Find which 1km output pixels overlap this tile
            lat_mask = (target_lats - half_km_deg < tile_north) & \
                       (target_lats + half_km_deg > tile_south)
            lon_mask = (target_lons - half_km_deg < tile_east) & \
                       (target_lons + half_km_deg > tile_west)

            lat_indices = np.where(lat_mask)[0]
            lon_indices = np.where(lon_mask)[0]

            if len(lat_indices) == 0 or len(lon_indices) == 0:
                src.close()
                continue

            print(f"  Tile {t_idx+1}/{len(tile_files)}: {tile_file.stem} "
                  f"({len(lat_indices)}x{len(lon_indices)} output pixels)")

            # Read tile data
            tile_data = src.read(1)
            src.close()
        except Exception as e:
            print(f"  ⚠️  Skipping corrupt tile {tile_file.stem}: {e}")
            print(f"     Delete and re-run to re-download: {tile_file}")
            continue

        for i in lat_indices:
            lat = target_lats[i]
            for j in lon_indices:
                lon = target_lons[j]

                # Skip if already filled by a previous tile
                if landcover_1km[i, j] > 0:
                    continue

                row_start = int((tile_north - lat - half_km_deg) / pixel_size)
                row_end = int((tile_north - lat + half_km_deg) / pixel_size)
                col_start = int((lon - half_km_deg - tile_west) / pixel_size)
                col_end = int((lon + half_km_deg - tile_west) / pixel_size)

                row_start = max(0, min(row_start, tile_data.shape[0]))
                row_end = max(0, min(row_end, tile_data.shape[0]))
                col_start = max(0, min(col_start, tile_data.shape[1]))
                col_end = max(0, min(col_end, tile_data.shape[1]))

                if row_start < row_end and col_start < col_end:
                    window = tile_data[row_start:row_end, col_start:col_end]
                    valid = window[window > 0]
                    if len(valid) > 0:
                        values, counts = np.unique(valid, return_counts=True)
                        landcover_1km[i, j] = values[np.argmax(counts)]

    coverage = (landcover_1km > 0).sum()
    print(f"  Output: {landcover_1km.shape}, {coverage}/{landcover_1km.size} pixels with data")
    if coverage > 0:
        print(f"  Classes: {np.unique(landcover_1km[landcover_1km > 0])}")

    np.save(output_file, landcover_1km)
    print(f"✓ Saved: {output_file.name} ({output_file.stat().st_size/1024/1024:.2f} MB)")
    return True


# =============================================================================
# UTILITIES
# =============================================================================

def get_target_grid(domain, resolution_km=1.0):
    """Create target lat/lon grid at 1km."""
    km_per_degree = 111.0
    resolution_deg = resolution_km / km_per_degree

    lats = np.arange(domain['lat_max'], domain['lat_min'], -resolution_deg)
    lons = np.arange(domain['lon_min'], domain['lon_max'], resolution_deg)

    return lats, lons


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Download elevation and land cover data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_static_data.py pretrain
  python download_static_data.py finetune
  python download_static_data.py both
  python download_static_data.py both --elevation-only
  python download_static_data.py both --landcover-only
        """
    )
    parser.add_argument('mode', choices=['pretrain', 'finetune', 'both'])
    parser.add_argument('--elevation-only', action='store_true')
    parser.add_argument('--landcover-only', action='store_true')

    args = parser.parse_args()

    # Create directories
    base_dir = Path(__file__).parent
    static_dir = base_dir / "static"
    cache_dir = base_dir / "cache"

    static_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)

    # Determine what to download
    do_elevation = not args.landcover_only
    do_landcover = not args.elevation_only

    # Process domains
    domains = []
    if args.mode in ['pretrain', 'both']:
        domains.append(('pretrain', PRETRAIN_DOMAIN,
                       'elevation_1km.npy', 'landcover_1km.npy'))
    if args.mode in ['finetune', 'both']:
        domains.append(('finetune', FINETUNE_DOMAIN,
                       'elevation_1km_sea.npy', 'landcover_1km_sea.npy'))

    for mode, domain, elev_file, lc_file in domains:
        if do_elevation:
            download_elevation(domain, mode, cache_dir, static_dir / elev_file)

        if do_landcover:
            download_landcover(domain, mode, cache_dir, static_dir / lc_file)

    print(f"\n{'='*70}")
    print("DONE! Static data saved to data/static/")
    print(f"{'='*70}")
    print("\nData sources:")
    print("  Elevation: Copernicus DEM GLO-90 (ESA, 2021)")
    print("  Land cover: ESA WorldCover 2020 (ESA, 2021)")


if __name__ == '__main__':
    main()
