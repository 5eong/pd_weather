#!/usr/bin/env python3
"""
Download ISD weather station data for Southeast Asia (Thailand + surrounds).

Step 4: Data ingestion — weather station observations for SEA fine-tuning

This script:
1. Downloads the NOAA ISD station inventory
2. Filters to bounding box (5-21°N, 97-106°E) with data in 2018-2019
3. Downloads ISD-Lite hourly data for qualifying stations
4. Aggregates hourly -> daily: tmax, tmin, prcp, vp
5. Saves to stations/stations.csv

ISD-Lite format (fixed-width):
- year, month, day, hour
- air_temperature (scaled ×10, °C)
- dew_point_temperature (scaled ×10, °C)
- sea_level_pressure, wind_direction, wind_speed, sky_condition
- one_hour_precipitation (scaled ×10, mm)
- six_hour_precipitation (scaled ×10, mm)
"""

import gzip
import io
import os
import sys
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
import warnings

import numpy as np
import pandas as pd

# Add src to path for model_config
SRC_DIR = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from model_config import FINETUNE_DOMAIN, FINETUNE_YEARS, derive_vp_from_dewpoint

OUTPUT_DIR = Path(__file__).parent / "stations"

# ISD-Lite URLs
ISD_INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
ISD_LITE_BASE_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-lite"

# Missing value code in ISD-Lite
MISSING_VALUE = -9999


def download_station_inventory():
    """Download and parse the ISD station inventory."""
    print("\n--- Downloading ISD Station Inventory ---")
    print(f"  URL: {ISD_INVENTORY_URL}")

    try:
        req = Request(ISD_INVENTORY_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(req, timeout=60) as response:
            content = response.read().decode('utf-8')
    except (HTTPError, URLError) as e:
        print(f"  [ERROR] Failed to download: {e}")
        return None

    # Parse CSV
    df = pd.read_csv(io.StringIO(content))

    print(f"  Total stations in inventory: {len(df)}")
    print(f"  Columns: {list(df.columns)}")

    return df


def filter_stations_to_domain(df, domain, years):
    """
    Filter stations to those within the domain with data coverage for given years.

    Args:
        df: Station inventory DataFrame
        domain: Dict with lat_min, lat_max, lon_min, lon_max
        years: Tuple of (start_year, end_year)

    Returns:
        Filtered DataFrame
    """
    print(f"\n--- Filtering Stations to Domain ---")
    print(f"  Domain: {domain['name']}")
    print(f"  Lat: {domain['lat_min']}° to {domain['lat_max']}°")
    print(f"  Lon: {domain['lon_min']}° to {domain['lon_max']}°")
    print(f"  Years: {years[0]} to {years[1]}")

    # Filter by bounding box
    lat_mask = (df['LAT'] >= domain['lat_min']) & (df['LAT'] <= domain['lat_max'])
    lon_mask = (df['LON'] >= domain['lon_min']) & (df['LON'] <= domain['lon_max'])
    bbox_df = df[lat_mask & lon_mask].copy()

    print(f"  Stations in bounding box: {len(bbox_df)}")

    if len(bbox_df) == 0:
        print("  [WARN] No stations in bounding box!")
        return bbox_df

    # Filter by data coverage (BEGIN <= start_year, END >= end_year)
    # ISD uses YYYYMMDD format for BEGIN and END
    start_year = years[0]
    end_year = years[1]

    # Convert BEGIN/END to years
    def get_year(val):
        if pd.isna(val):
            return None
        try:
            return int(str(int(val))[:4])
        except:
            return None

    bbox_df['begin_year'] = bbox_df['BEGIN'].apply(get_year)
    bbox_df['end_year'] = bbox_df['END'].apply(get_year)

    # Filter to stations with data covering our target years
    coverage_mask = (
        (bbox_df['begin_year'].notna()) &
        (bbox_df['end_year'].notna()) &
        (bbox_df['begin_year'] <= start_year) &
        (bbox_df['end_year'] >= end_year)
    )
    filtered_df = bbox_df[coverage_mask].copy()

    print(f"  Stations with data {start_year}-{end_year}: {len(filtered_df)}")

    return filtered_df


def expand_domain_if_needed(df, domain, years, min_stations=20):
    """
    Expand domain incrementally if fewer than min_stations qualify.

    Returns:
        Tuple of (filtered_df, expanded_domain)
    """
    current_domain = domain.copy()
    increment = 1.0  # Expand by 1 degree each iteration
    max_iterations = 5

    for i in range(max_iterations):
        filtered = filter_stations_to_domain(df, current_domain, years)
        if len(filtered) >= min_stations:
            return filtered, current_domain

        # Expand domain
        print(f"\n  [INFO] Only {len(filtered)} stations, expanding domain by {increment}°...")
        current_domain = current_domain.copy()
        current_domain['lat_min'] -= increment
        current_domain['lat_max'] += increment
        current_domain['lon_min'] -= increment
        current_domain['lon_max'] += increment

    return filtered, current_domain


def download_isd_lite_year(usaf, wban, year, cache_dir):
    """
    Download ISD-Lite data for a station-year.

    Args:
        usaf: USAF station ID
        wban: WBAN station ID
        year: Year to download
        cache_dir: Directory to cache downloaded files

    Returns:
        DataFrame with hourly data, or None if failed
    """
    # Construct URL
    url = f"{ISD_LITE_BASE_URL}/{year}/{usaf}-{wban}-{year}.gz"

    # Check cache
    cache_file = cache_dir / f"{usaf}-{wban}-{year}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    try:
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(req, timeout=30) as response:
            compressed = response.read()
            content = gzip.decompress(compressed).decode('utf-8')
    except (HTTPError, URLError) as e:
        return None

    # Parse fixed-width format
    # Columns: year(4), month(2), day(2), hour(2), temp(6), dew(6), slp(6),
    #          wdir(6), wspd(6), sky(6), precip1h(6), precip6h(6)
    colspecs = [
        (0, 4),    # year
        (5, 7),    # month
        (8, 10),   # day
        (11, 13),  # hour
        (13, 19),  # air_temp (×10 °C)
        (19, 25),  # dewpoint (×10 °C)
        (25, 31),  # sea_level_pressure
        (31, 37),  # wind_direction
        (37, 43),  # wind_speed
        (43, 49),  # sky_condition
        (49, 55),  # precip_1h (×10 mm)
        (55, 61),  # precip_6h (×10 mm)
    ]
    names = ['year', 'month', 'day', 'hour', 'temp', 'dewpoint', 'slp',
             'wdir', 'wspd', 'sky', 'precip_1h', 'precip_6h']

    try:
        df = pd.read_fwf(io.StringIO(content), colspecs=colspecs, names=names)
    except Exception as e:
        return None

    # Replace missing values with NaN
    for col in ['temp', 'dewpoint', 'slp', 'wdir', 'wspd', 'sky', 'precip_1h', 'precip_6h']:
        df[col] = df[col].replace(MISSING_VALUE, np.nan)

    # Apply scaling (divide by 10 for temp, dewpoint, precipitation)
    df['temp'] = df['temp'] / 10.0  # °C
    df['dewpoint'] = df['dewpoint'] / 10.0  # °C
    df['precip_1h'] = df['precip_1h'] / 10.0  # mm

    # Create datetime
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    df['date'] = df['datetime'].dt.date

    # Cache for future use
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_file, index=False)

    return df


def aggregate_to_daily(hourly_df, station_id, lat, lon, elev):
    """
    Aggregate hourly ISD-Lite data to daily values.

    Produces:
    - tmax: daily max of air_temperature
    - tmin: daily min of air_temperature
    - prcp: daily sum of one_hour_precipitation (require >=18 valid obs)
    - vp: derive from dewpoint using Magnus formula

    Args:
        hourly_df: DataFrame with hourly observations
        station_id: Station ID string
        lat, lon: Station coordinates
        elev: Station elevation (m)

    Returns:
        DataFrame with daily values
    """
    daily_records = []

    for date, group in hourly_df.groupby('date'):
        # Temperature
        valid_temp = group['temp'].dropna()
        if len(valid_temp) >= 6:  # Require at least 6 hourly obs
            tmax = valid_temp.max()
            tmin = valid_temp.min()
        else:
            tmax = np.nan
            tmin = np.nan

        # Precipitation - require >=18 valid hourly obs
        valid_prcp = group['precip_1h'].dropna()
        if len(valid_prcp) >= 18:
            # Sum of hourly values (already in mm)
            prcp = valid_prcp.sum()
            # Sanity check: negative precip indicates missing
            if prcp < 0:
                prcp = np.nan
        else:
            prcp = np.nan

        # Vapour pressure from dewpoint
        valid_dew = group['dewpoint'].dropna()
        if len(valid_dew) >= 6:
            # Daily mean dewpoint in Celsius
            mean_dew_c = valid_dew.mean()
            # Convert to Kelvin for Magnus formula
            mean_dew_k = mean_dew_c + 273.15
            # Magnus formula: vp = 611.2 * exp(17.67 * (Td - 273.15) / (Td - 29.65))
            Td_celsius = mean_dew_k - 273.15
            vp = 611.2 * np.exp(17.67 * Td_celsius / (Td_celsius + 243.5))
        else:
            vp = np.nan

        daily_records.append({
            'station_id': station_id,
            'lat': lat,
            'lon': lon,
            'elevation': elev,
            'date': date,
            'tmax': tmax,
            'tmin': tmin,
            'prcp': prcp,
            'vp': vp,
        })

    return pd.DataFrame(daily_records)


def download_all_stations(station_df, years, output_dir):
    """
    Download and aggregate data for all stations.

    Args:
        station_df: DataFrame with station metadata
        years: Tuple of (start_year, end_year)
        output_dir: Output directory

    Returns:
        Combined DataFrame of all daily observations
    """
    cache_dir = output_dir / "isd_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_daily = []
    n_success = 0
    n_fail = 0

    print(f"\n--- Downloading ISD-Lite Data ({years[0]}-{years[1]}) ---")
    print(f"  Total stations to process: {len(station_df)}")

    for idx, row in station_df.iterrows():
        usaf = str(row['USAF']).zfill(6)
        wban = str(row['WBAN']).zfill(5)
        station_id = f"{usaf}-{wban}"
        lat = row['LAT']
        lon = row['LON']
        elev = row.get('ELEV(M)', row.get('ELEV', np.nan))

        station_hourly_all = []

        for year in range(years[0], years[1] + 1):
            hourly = download_isd_lite_year(usaf, wban, year, cache_dir)
            if hourly is not None:
                station_hourly_all.append(hourly)

        if station_hourly_all:
            combined_hourly = pd.concat(station_hourly_all, ignore_index=True)
            daily = aggregate_to_daily(combined_hourly, station_id, lat, lon, elev)
            all_daily.append(daily)
            n_success += 1
            if n_success % 10 == 0:
                print(f"    Processed {n_success} stations...")
        else:
            n_fail += 1

    print(f"  Successfully downloaded: {n_success} stations")
    print(f"  Failed: {n_fail} stations")

    if all_daily:
        return pd.concat(all_daily, ignore_index=True)
    return pd.DataFrame()


def main():
    print("=" * 60)
    print("ISD Weather Station Data Download for SEA")
    print("=" * 60)
    print(f"Domain: {FINETUNE_DOMAIN['name']}")
    print(f"  Lat: {FINETUNE_DOMAIN['lat_min']}° to {FINETUNE_DOMAIN['lat_max']}°")
    print(f"  Lon: {FINETUNE_DOMAIN['lon_min']}° to {FINETUNE_DOMAIN['lon_max']}°")
    print(f"Years: {FINETUNE_YEARS[0]}-{FINETUNE_YEARS[1]}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Download station inventory
    inventory = download_station_inventory()
    if inventory is None:
        print("[ERROR] Failed to download station inventory. Exiting.")
        return 1

    # Step 2: Filter to domain and years
    filtered, final_domain = expand_domain_if_needed(
        inventory, FINETUNE_DOMAIN, FINETUNE_YEARS, min_stations=20
    )

    if len(filtered) == 0:
        print("[ERROR] No stations found. Exiting.")
        return 1

    print(f"\n--- Station Distribution ---")
    if 'CTRY' in filtered.columns:
        print(filtered['CTRY'].value_counts().head(10))

    # Step 3: Download data for all stations
    daily_df = download_all_stations(filtered, FINETUNE_YEARS, OUTPUT_DIR)

    if len(daily_df) == 0:
        print("[ERROR] No data downloaded. Exiting.")
        return 1

    # Step 4: Save to CSV
    output_file = OUTPUT_DIR / "stations.csv"
    daily_df.to_csv(output_file, index=False)

    # Print statistics
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"Output file: {output_file}")
    print(f"Total observations: {len(daily_df)}")
    print(f"Unique stations: {daily_df['station_id'].nunique()}")
    print(f"Date range: {daily_df['date'].min()} to {daily_df['date'].max()}")

    print("\n--- Variable Statistics ---")
    for var in ['tmax', 'tmin', 'prcp', 'vp']:
        valid = daily_df[var].dropna()
        if len(valid) > 0:
            print(f"  {var}:")
            print(f"    Valid obs: {len(valid)} ({100*len(valid)/len(daily_df):.1f}%)")
            print(f"    Min: {valid.min():.2f}, Max: {valid.max():.2f}")
            print(f"    Mean: {valid.mean():.2f}, Std: {valid.std():.2f}")
        else:
            print(f"  {var}: No valid observations")

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
