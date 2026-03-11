#!/usr/bin/env python3
"""
Step 5: Project station data onto a 1km raster and build the fine-tune mask.

This script:
1. Defines the 1km target grid for the SEA fine-tune domain
2. Assigns each station to its nearest 1km grid pixel
3. Creates and saves:
   - station_mask.npy: boolean 2D array (H, W), True at station pixels
   - station_raster.npy: float array (T, 4, H, W), station values at station pixels, NaN elsewhere
   - station_coverage.png: map showing station locations on the SEA domain
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add src to path for model_config
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import STATION_VARIABLES

DATA_DIR = Path(__file__).parent
STATIONS_DIR = DATA_DIR / "stations"
STATIONS_FILE = STATIONS_DIR / "stations.csv"

# Target grid resolution: 0.01° (~1km)
GRID_RESOLUTION = 0.01  # degrees
BUFFER = 0.5  # degree buffer around stations


def define_target_grid(stations_df):
    """
    Define the 1km target grid for the SEA fine-tune domain.

    Uses the tightest bounding box that contains all stations with a buffer.

    Args:
        stations_df: DataFrame with station metadata (lat, lon)

    Returns:
        Dict with grid parameters
    """
    print("\n--- Defining Target Grid ---")

    # Get station extents
    lat_min = stations_df['lat'].min() - BUFFER
    lat_max = stations_df['lat'].max() + BUFFER
    lon_min = stations_df['lon'].min() - BUFFER
    lon_max = stations_df['lon'].max() + BUFFER

    # Round to nearest 0.1° for cleaner boundaries
    lat_min = np.floor(lat_min * 10) / 10
    lat_max = np.ceil(lat_max * 10) / 10
    lon_min = np.floor(lon_min * 10) / 10
    lon_max = np.ceil(lon_max * 10) / 10

    # Create grid
    lats = np.arange(lat_max, lat_min, -GRID_RESOLUTION)  # Descending (N to S)
    lons = np.arange(lon_min, lon_max, GRID_RESOLUTION)   # Ascending (W to E)

    n_lat = len(lats)
    n_lon = len(lons)

    grid = {
        'lat_min': lat_min,
        'lat_max': lat_max,
        'lon_min': lon_min,
        'lon_max': lon_max,
        'resolution': GRID_RESOLUTION,
        'lats': lats,
        'lons': lons,
        'n_lat': n_lat,
        'n_lon': n_lon,
        'shape': (n_lat, n_lon),
    }

    print(f"  Lat: {lat_min:.2f}° to {lat_max:.2f}°")
    print(f"  Lon: {lon_min:.2f}° to {lon_max:.2f}°")
    print(f"  Resolution: {GRID_RESOLUTION}° (~{GRID_RESOLUTION * 111:.1f} km)")
    print(f"  Grid dimensions: {n_lat} x {n_lon} = {n_lat * n_lon:,} pixels")

    return grid


def assign_stations_to_pixels(stations_df, grid):
    """
    Assign each station to its nearest grid pixel.

    If multiple stations fall in the same pixel, keep the one with more data.

    Args:
        stations_df: DataFrame with station metadata
        grid: Grid parameters dict

    Returns:
        DataFrame with added row, col pixel indices
    """
    print("\n--- Assigning Stations to Pixels ---")

    # Get unique stations
    stations = stations_df.groupby('station_id').agg({
        'lat': 'first',
        'lon': 'first',
        'elevation': 'first',
        'tmax': 'count',  # Count valid observations
    }).reset_index()
    stations.rename(columns={'tmax': 'obs_count'}, inplace=True)

    # Calculate pixel indices for each station
    # Row index: (lat_max - lat) / resolution
    # Col index: (lon - lon_min) / resolution
    stations['row'] = np.floor((grid['lat_max'] - stations['lat']) / grid['resolution']).astype(int)
    stations['col'] = np.floor((stations['lon'] - grid['lon_min']) / grid['resolution']).astype(int)

    # Clip to valid range
    stations['row'] = stations['row'].clip(0, grid['n_lat'] - 1)
    stations['col'] = stations['col'].clip(0, grid['n_lon'] - 1)

    print(f"  Total stations: {len(stations)}")

    # Handle duplicates (multiple stations in same pixel)
    # Keep station with most observations
    original_count = len(stations)
    stations = stations.sort_values('obs_count', ascending=False)
    stations = stations.drop_duplicates(subset=['row', 'col'], keep='first')

    n_duplicates = original_count - len(stations)
    if n_duplicates > 0:
        print(f"  Removed {n_duplicates} duplicate pixels (keeping station with most data)")

    print(f"  Unique station pixels: {len(stations)}")

    return stations


def create_station_sparse(stations_df, stations_pixels):
    """
    Create sparse station data indexed by station rather than by grid pixel.

    Instead of a dense (T, V, H, W) raster (typically ~95 GB of mostly NaN),
    stores only the N_stations data points per time step as (T, N_stations, V).

    Args:
        stations_df: Full DataFrame with all daily observations
        stations_pixels: DataFrame with station-to-pixel mapping (has 'row', 'col')

    Returns:
        rows: (N_stations,) int32 - pixel row index per station
        cols: (N_stations,) int32 - pixel col index per station
        values: (T, N_stations, V) float32 - observations (NaN for missing)
        dates: (T,) datetime64[D]
        station_ids: (N_stations,) object array of station ID strings
    """
    print("\n--- Creating Sparse Station Data ---")

    dates = sorted(pd.to_datetime(stations_df['date'].unique()))
    n_times = len(dates)
    date_to_idx = {d: i for i, d in enumerate(dates)}

    station_ids = stations_pixels['station_id'].values
    rows = stations_pixels['row'].values.astype(np.int32)
    cols = stations_pixels['col'].values.astype(np.int32)
    n_stations = len(station_ids)
    n_vars = len(STATION_VARIABLES)

    size_mb = n_times * n_stations * n_vars * 4 / 1024**2
    print(f"  Time steps: {n_times}")
    print(f"  Stations: {n_stations}")
    print(f"  Variables: {STATION_VARIABLES}")
    print(f"  Data array: ({n_times}, {n_stations}, {n_vars}) = {size_mb:.1f} MB")

    values = np.full((n_times, n_stations, n_vars), np.nan, dtype=np.float32)
    station_id_to_idx = {sid: i for i, sid in enumerate(station_ids)}

    n_filled = 0
    for _, row in stations_df.iterrows():
        sid = row['station_id']
        if sid not in station_id_to_idx:
            continue
        s = station_id_to_idx[sid]
        date = pd.to_datetime(row['date'])
        if date not in date_to_idx:
            continue
        t = date_to_idx[date]
        for v, var in enumerate(STATION_VARIABLES):
            val = row[var]
            if pd.notna(val):
                values[t, s, v] = val
                n_filled += 1

    print(f"  Filled {n_filled:,} values")

    return rows, cols, values, np.array(dates).astype('datetime64[D]'), station_ids


def create_coverage_map(stations_pixels, grid, output_file):
    """
    Create a map showing station locations on the SEA domain.

    Args:
        stations_pixels: DataFrame with station locations and pixel indices
        grid: Grid parameters dict
        output_file: Output path for PNG
    """
    print("\n--- Creating Coverage Map ---")

    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot station locations
    scatter = ax.scatter(
        stations_pixels['lon'],
        stations_pixels['lat'],
        c=stations_pixels['obs_count'],
        cmap='viridis',
        s=30,
        alpha=0.8,
        edgecolors='black',
        linewidths=0.5,
    )

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Number of observations')

    # Add grid boundaries
    ax.axhline(y=grid['lat_min'], color='r', linestyle='--', alpha=0.5)
    ax.axhline(y=grid['lat_max'], color='r', linestyle='--', alpha=0.5)
    ax.axvline(x=grid['lon_min'], color='r', linestyle='--', alpha=0.5)
    ax.axvline(x=grid['lon_max'], color='r', linestyle='--', alpha=0.5)

    ax.set_xlim(grid['lon_min'] - 0.5, grid['lon_max'] + 0.5)
    ax.set_ylim(grid['lat_min'] - 0.5, grid['lat_max'] + 0.5)

    ax.set_xlabel('Longitude (°E)')
    ax.set_ylabel('Latitude (°N)')
    ax.set_title(f'ISD Weather Station Coverage\n'
                 f'{len(stations_pixels)} stations, '
                 f'Grid: {grid["n_lat"]}×{grid["n_lon"]} @ {grid["resolution"]}°')

    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()

    print(f"  Saved: {output_file}")


def main():
    print("=" * 60)
    print("Step 5: Project Station Data onto 1km Raster")
    print("=" * 60)

    # Load station data
    print(f"\nLoading station data from: {STATIONS_FILE}")
    stations_df = pd.read_csv(STATIONS_FILE)
    print(f"  Total observations: {len(stations_df)}")
    print(f"  Unique stations: {stations_df['station_id'].nunique()}")

    # Step 1: Define target grid
    grid = define_target_grid(stations_df)

    # Step 2: Assign stations to pixels
    stations_pixels = assign_stations_to_pixels(stations_df, grid)

    # Step 3: Create sparse station data
    rows, cols, values, dates, station_ids = create_station_sparse(stations_df, stations_pixels)

    # Build mask from sparse pixel indices
    mask = np.zeros(grid['shape'], dtype=bool)
    mask[rows, cols] = True

    # Save outputs
    print("\n--- Saving Outputs ---")

    sparse_file = STATIONS_DIR / "station_sparse.npz"
    np.savez(sparse_file, rows=rows, cols=cols, values=values,
             dates=dates, station_ids=station_ids)
    print(f"  Saved: {sparse_file}")
    print(f"    rows/cols: {rows.shape}, values: {values.shape}")
    print(f"    Size: {sparse_file.stat().st_size / 1024**2:.1f} MB")

    mask_file = STATIONS_DIR / "station_mask.npy"
    np.save(mask_file, mask)
    print(f"  Saved: {mask_file}")
    print(f"    Shape: {mask.shape}, True pixels: {mask.sum()}")

    # Save grid info for later use
    grid_file = STATIONS_DIR / "grid_info.npz"
    np.savez(
        grid_file,
        lats=grid['lats'],
        lons=grid['lons'],
        resolution=grid['resolution'],
        dates=dates.astype('datetime64[D]'),
    )
    print(f"  Saved: {grid_file}")

    # Create coverage map
    coverage_file = STATIONS_DIR / "station_coverage.png"
    create_coverage_map(stations_pixels, grid, coverage_file)

    # Summary
    print("\n" + "=" * 60)
    print("STATION RASTER CREATION COMPLETE")
    print("=" * 60)
    print(f"  Grid: {grid['n_lat']} x {grid['n_lon']} @ {grid['resolution']}°")
    print(f"  Stations: {len(stations_pixels)}")
    print(f"  Time steps: {len(dates)}")
    print(f"  Variables: {STATION_VARIABLES}")
    print(f"  Date range: {dates[0]} to {dates[-1]}")

    # Data completeness by variable
    print("\n  Data completeness at station pixels:")
    for v, var in enumerate(STATION_VARIABLES):
        valid = np.isfinite(values[:, :, v])
        pct = 100 * valid.sum() / valid.size if valid.size > 0 else 0
        print(f"    {var}: {pct:.1f}% valid")

    return 0


if __name__ == "__main__":
    sys.exit(main())
