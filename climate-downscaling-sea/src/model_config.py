"""
Model configuration for ClimateDiffuse SEA downscaling.

Defines variable mappings between DAYMET targets and ERA5 coarse inputs,
derivation functions for computed variables, and model channel counts.
"""

import numpy as np

# =============================================================================
# TARGET VARIABLES
# =============================================================================
# Pre-training target: DAYMET at 1km resolution (5 variables)
DAYMET_VARIABLES = ['tmax', 'tmin', 'prcp', 'vp', 'srad']

# Fine-tuning target: ISD station observations (4 variables - no srad)
STATION_VARIABLES = ['tmax', 'tmin', 'prcp', 'vp']

DAYMET_VARIABLE_INFO = {
    'tmax': {
        'long_name': 'Daily maximum 2m temperature',
        'units': 'degC',  # DAYMET stores in Celsius
        'description': 'Maximum daily air temperature at 2m height'
    },
    'tmin': {
        'long_name': 'Daily minimum 2m temperature',
        'units': 'degC',  # DAYMET stores in Celsius
        'description': 'Minimum daily air temperature at 2m height'
    },
    'prcp': {
        'long_name': 'Daily total precipitation',
        'units': 'mm',
        'description': 'Total daily precipitation'
    },
    'vp': {
        'long_name': 'Vapour pressure',
        'units': 'Pa',
        'description': 'Daily average vapour pressure'
    },
    'srad': {
        'long_name': 'Shortwave radiation',
        'units': 'W/m2',
        'description': 'Daily average incident shortwave radiation'
    }
}

# =============================================================================
# ERA5-LAND COARSE INPUTS (CDS API variable names)
# =============================================================================
# ERA5-Land variables needed to derive the coarse equivalents of target variables
# Note: ERA5-Land is at 0.1° resolution (~9km), available via 'reanalysis-era5-land'

# List of CDS variable names for ERA5-Land dynamic variables
ERA5_LAND_VARIABLES = [
    '2m_temperature',
    'total_precipitation',
    '2m_dewpoint_temperature',
    'surface_solar_radiation_downwards',
]

# Detailed info for each variable
ERA5_LAND_VARIABLE_INFO = {
    '2m_temperature': {
        'cds_name': '2m_temperature',
        'short_name': 't2m',
        'units': 'K',
        'temporal': 'hourly',
        'derives': ['tmax', 'tmin']  # Used to compute daily max/min
    },
    'total_precipitation': {
        'cds_name': 'total_precipitation',
        'short_name': 'tp',
        'units': 'm',  # ERA5 stores in meters, need to convert to mm
        'temporal': 'hourly',
        'derives': ['prcp']
    },
    '2m_dewpoint_temperature': {
        'cds_name': '2m_dewpoint_temperature',
        'short_name': 'd2m',
        'units': 'K',
        'temporal': 'hourly',
        'derives': ['vp']  # Used to compute vapour pressure via Magnus formula
    },
    'surface_solar_radiation_downwards': {
        'cds_name': 'surface_solar_radiation_downwards',
        'short_name': 'ssrd',
        'units': 'J/m2',  # ERA5 stores accumulated J/m2, need to convert to W/m2
        'temporal': 'hourly',
        'derives': ['srad']
    }
}

# Backwards compatibility alias
ERA5_VARIABLES = ERA5_LAND_VARIABLE_INFO

# =============================================================================
# CHELSA VARIABLES (High-resolution climate data)
# =============================================================================
# CHELSA v2.1 provides daily climate data at ~1km resolution
# Used as additional conditioning channels alongside ERA5-Land

CHELSA_VARIABLES = {
    'tasmin': {
        'long_name': 'Daily minimum near-surface air temperature',
        'units': 'degC',
        'chelsa_units': 'degC * 10',  # Stored as integers
        'description': 'Daily minimum temperature at 2m height (CHELSA)'
    },
    'tasmax': {
        'long_name': 'Daily maximum near-surface air temperature',
        'units': 'degC',
        'chelsa_units': 'degC * 10',
        'description': 'Daily maximum temperature at 2m height (CHELSA)'
    },
    'tas': {
        'long_name': 'Daily mean near-surface air temperature',
        'units': 'degC',
        'chelsa_units': 'degC * 10',
        'description': 'Daily mean temperature at 2m height (CHELSA)'
    },
    'rsds': {
        'long_name': 'Surface downwelling shortwave radiation',
        'units': 'W/m2',
        'description': 'Daily mean shortwave radiation flux (CHELSA)'
    },
    'prec': {
        'long_name': 'Precipitation',
        'units': 'kg/m2/day',  # Equivalent to mm/day
        'description': 'Daily total precipitation (CHELSA)'
    },
    'ps': {
        'long_name': 'Surface air pressure',
        'units': 'Pa',
        'description': 'Daily mean surface pressure (CHELSA)'
    }
}

N_CHELSA_CHANNELS = len(CHELSA_VARIABLES)  # 6

# Static variables (time-invariant) - NOT available on ERA5-Land
# Must be downloaded from 'reanalysis-era5-single-levels' instead
ERA5_STATIC_VARIABLES = {
    'geopotential': {
        'cds_name': 'geopotential',
        'short_name': 'z',
        'units': 'm2/s2',
        'normalize': True,  # Latitude-weighted normalization
        'source': 'reanalysis-era5-single-levels'  # Not on ERA5-Land!
    },
    'land_sea_mask': {
        'cds_name': 'land_sea_mask',
        'short_name': 'lsm',
        'units': '0-1',
        'normalize': False,  # Raw values
        'source': 'reanalysis-era5-single-levels'  # Not on ERA5-Land!
    },
    'elevation_1km': {
        'cds_name': None,  # External DEM data
        'short_name': 'elev',
        'units': 'm',
        'normalize': True,
        'source': 'data/static/elevation_1km.npy'  # High-res DEM at 1km
    },
    'landcover_1km': {
        'cds_name': None,  # External land cover data
        'short_name': 'lc',
        'units': 'class',
        'normalize': True,  # Normalize class indices to 0-1
        'source': 'data/static/landcover_1km.npy'  # Land cover at 1km
    }
}

# =============================================================================
# CHANNEL COUNTS
# =============================================================================
# Pre-training output channels (DAYMET: 5 variables including srad)
N_OUT_CHANNELS_PRETRAIN = len(DAYMET_VARIABLES)  # 5: tmax, tmin, prcp, vp, srad

# Fine-tuning output channels (Stations: 4 variables, no srad)
N_OUT_CHANNELS_FINETUNE = len(STATION_VARIABLES)  # 4: tmax, tmin, prcp, vp

# Default to pretrain for backwards compatibility
N_OUT_CHANNELS = N_OUT_CHANNELS_PRETRAIN

# Coarse input channels: 5 ERA5-Land + 6 static (+ optionally 6 CHELSA)
N_COARSE_CHANNELS = N_OUT_CHANNELS_PRETRAIN  # 5: one coarse equivalent per DAYMET target
N_STATIC_CHANNELS = 6  # z, lsm, elevation, landcover, coast_distance, lapse_rate_residual

# Total input channels for conditioning (defaults include CHELSA for backwards compatibility)
N_IN_CHANNELS = N_COARSE_CHANNELS + N_CHELSA_CHANNELS + N_STATIC_CHANNELS  # 5 + 6 + 6 = 17

# For UNet without diffusion (condition only)
N_CONDITION_CHANNELS = N_IN_CHANNELS  # 17 (with CHELSA) or 11 (without CHELSA)

# For EDM diffusion model (noisy target + condition)
# Pretrain: 5 target + 17 condition = 22 (with CHELSA) or 5 + 11 = 16 (without)
N_IN_CHANNELS_DIFFUSION_PRETRAIN = N_OUT_CHANNELS_PRETRAIN + N_CONDITION_CHANNELS  # 22
# Finetune: 4 target + 17 condition = 21 (with CHELSA) or 4 + 11 = 15 (without)
N_IN_CHANNELS_DIFFUSION_FINETUNE = N_OUT_CHANNELS_FINETUNE + N_CONDITION_CHANNELS  # 21

# Default for backwards compatibility
N_IN_CHANNELS_DIFFUSION = N_IN_CHANNELS_DIFFUSION_PRETRAIN


def get_channel_counts(use_chelsa=True):
    """
    Calculate channel counts based on whether CHELSA data is used.

    Args:
        use_chelsa: Whether to include CHELSA channels

    Returns:
        Dict with channel counts for model initialization
    """
    n_chelsa = N_CHELSA_CHANNELS if use_chelsa else 0
    n_condition = N_COARSE_CHANNELS + n_chelsa + N_STATIC_CHANNELS

    return {
        'n_coarse_channels': N_COARSE_CHANNELS,
        'n_chelsa_channels': n_chelsa,
        'n_static_channels': N_STATIC_CHANNELS,
        'n_condition_channels': n_condition,
        'n_in_channels_diffusion_pretrain': N_OUT_CHANNELS_PRETRAIN + n_condition,
        'n_in_channels_diffusion_finetune': N_OUT_CHANNELS_FINETUNE + n_condition,
        'use_chelsa': use_chelsa,
    }

# =============================================================================
# RESOLUTION SETTINGS
# =============================================================================
# Original ClimateDiffuse resolution ratio
ORIGINAL_SCALE_FACTOR = 8  # 16x32 -> 128x256

# For DAYMET pre-training: ERA5 (0.25°) to DAYMET (1km) is ~25x
# Strategy: Downsample ERA5 further to maintain 8x ratio
# If DAYMET tile is 128x128 at 1km = 128km domain
# ERA5 at 0.25° = ~28km grid spacing
# To get 8x: coarse should be 16x16, fine is 128x128 -> matches 8x ratio

# Patch sizes for training
FINE_PATCH_SIZE = (128, 128)  # H, W in pixels
COARSE_PATCH_SIZE = (16, 16)   # H, W in pixels after downsampling

# Image resolution for model (W, H) format as used by ClimateDiffuse Network
IMG_RESOLUTION = (FINE_PATCH_SIZE[1], FINE_PATCH_SIZE[0])  # (128, 128)

# =============================================================================
# DERIVATION FUNCTIONS
# =============================================================================

def derive_tmax_from_hourly_t2m(t2m_hourly, convert_to_celsius=True):
    """
    Derive daily maximum temperature from hourly 2m temperature.

    Args:
        t2m_hourly: Array of shape (..., 24, lat, lon) with hourly temps in K
        convert_to_celsius: If True, convert output from K to °C

    Returns:
        Array of shape (..., lat, lon) with daily max temperature in °C (or K if convert_to_celsius=False)
    """
    tmax = np.max(t2m_hourly, axis=-3)
    if convert_to_celsius:
        tmax = tmax - 273.15
    return tmax


def derive_tmin_from_hourly_t2m(t2m_hourly, convert_to_celsius=True):
    """
    Derive daily minimum temperature from hourly 2m temperature.

    Args:
        t2m_hourly: Array of shape (..., 24, lat, lon) with hourly temps in K
        convert_to_celsius: If True, convert output from K to °C

    Returns:
        Array of shape (..., lat, lon) with daily min temperature in °C (or K if convert_to_celsius=False)
    """
    tmin = np.min(t2m_hourly, axis=-3)
    if convert_to_celsius:
        tmin = tmin - 273.15
    return tmin


def derive_prcp_from_era5_tp(tp_era5):
    """
    Convert ERA5 total precipitation from metres to mm.

    ERA5 tp is accumulated precipitation in metres.
    For hourly data, sum over 24 hours then convert m -> mm.

    Args:
        tp_era5: Array with precipitation in metres

    Returns:
        Array with precipitation in mm
    """
    # Sum over hours if needed (ERA5 hourly is already per-hour accumulation)
    if tp_era5.ndim > 2 and tp_era5.shape[-3] == 24:
        tp_daily = np.sum(tp_era5, axis=-3)
    else:
        tp_daily = tp_era5
    # Convert m to mm
    return tp_daily * 1000.0


def derive_vp_from_dewpoint(d2m):
    """
    Derive vapour pressure from dewpoint temperature using Magnus formula.

    Magnus formula: vp = 611.2 * exp(17.67 * (Td - 273.15) / (Td - 29.65))
    where Td is dewpoint temperature in Kelvin.

    Reference: Lawrence (2005), "The Relationship between Relative Humidity
    and the Dewpoint Temperature in Moist Air"

    Args:
        d2m: Dewpoint temperature in Kelvin

    Returns:
        Vapour pressure in Pa
    """
    # Daily mean if hourly
    if d2m.ndim > 2 and d2m.shape[-3] == 24:
        Td = np.mean(d2m, axis=-3)
    else:
        Td = d2m

    # Magnus formula
    Td_celsius = Td - 273.15
    vp = 611.2 * np.exp(17.67 * Td_celsius / (Td_celsius + 243.5))
    return vp


def derive_srad_from_ssrd(ssrd):
    """
    Convert ERA5 surface solar radiation downwards from J/m² to W/m².

    ERA5 ssrd is accumulated radiation in J/m² over the accumulation period.
    For hourly data at the surface, divide by seconds to get mean power.

    Args:
        ssrd: Solar radiation in J/m² (accumulated)

    Returns:
        Solar radiation in W/m² (instantaneous equivalent)
    """
    SECONDS_PER_DAY = 86400

    # Sum over hours if needed
    if ssrd.ndim > 2 and ssrd.shape[-3] == 24:
        ssrd_daily = np.sum(ssrd, axis=-3)
    else:
        ssrd_daily = ssrd

    # Convert J/m² (daily total) to W/m² (daily mean)
    return ssrd_daily / SECONDS_PER_DAY


# Dictionary mapping target variable to its derivation function
DERIVATION_FUNCTIONS = {
    'tmax': derive_tmax_from_hourly_t2m,
    'tmin': derive_tmin_from_hourly_t2m,
    'prcp': derive_prcp_from_era5_tp,
    'vp': derive_vp_from_dewpoint,
    'srad': derive_srad_from_ssrd,
}

# =============================================================================
# DOMAIN SETTINGS
# =============================================================================

# Pre-training domain: Mexico and Central America
# Covers Mexico, Guatemala, Belize, Honduras, El Salvador, Nicaragua, Costa Rica, Panama
# Tropical/subtropical climate — better ERA5-DAYMET tmin alignment than PNW,
# monsoon precipitation patterns more similar to SEA finetune target,
# complex terrain (Sierra Madre, volcanic highlands) for rich downscaling signal
PRETRAIN_DOMAIN = {
    'name': 'Mexico and Central America',
    'lat_min': 7.0,    # Southern Panama
    'lat_max': 32.7,   # US-Mexico border
    'lon_min': -118.5, # Baja California
    'lon_max': -77.0,  # Eastern Panama
    'description': 'Mexico and Central America (DAYMET V4 coverage)'
}

# Fine-tuning domain: All of Southeast Asia (SEA)
# Covers mainland SEA (Thailand, Vietnam, Laos, Cambodia, Myanmar)
# and maritime SEA (Malaysia, Indonesia, Philippines, Brunei, Singapore)
FINETUNE_DOMAIN = {
    'name': 'Southeast Asia',
    'lat_min': -10.0,   # Southern Indonesia
    'lat_max': 25.0,    # Northern Myanmar/Vietnam
    'lon_min': 95.0,    # Western Myanmar
    'lon_max': 140.0,   # Eastern Indonesia/Philippines
    'description': 'All of Southeast Asia including mainland and maritime regions'
}

# Training subdomain (smaller spatial crop for memory efficiency during training)
# Full domain is processed and available, but training uses this contiguous subset
# Set 'enabled': False to use full FINETUNE_DOMAIN for training
FINETUNE_TRAINING_DOMAIN = {
    'name': 'Mainland Southeast Asia',
    'lat_min': 5.0,    # Exclude southern Indonesia
    'lat_max': 25.0,   # Keep northern limit
    'lon_min': 95.0,   # Keep western limit (Myanmar)
    'lon_max': 110.0,  # Exclude Philippines (starts ~120°E) and eastern Indonesia
    'description': 'Contiguous mainland SEA: Thailand, Vietnam, Laos, Cambodia, Myanmar, Peninsular Malaysia',
    'enabled': False   # DISABLED - Using full domain with patch-based training
}

# =============================================================================
# TIME PERIODS
# =============================================================================
# Using 2023 for DAYMET (latest available year)
PRETRAIN_YEARS = (2023, 2023) # (2019, 2025)  # Single year for MVP
FINETUNE_YEARS = (2023, 2023) # (2019, 2025)  # Single year for MVP (matches ERA5 data)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_model_config(mode='pretrain', use_chelsa=True):
    """
    Get model configuration for a specific mode.

    Args:
        mode: 'pretrain' or 'finetune'
        use_chelsa: Whether to include CHELSA channels

    Returns:
        Dict with n_out_channels, n_in_channels_diffusion, target_variables
    """
    channel_counts = get_channel_counts(use_chelsa=use_chelsa)

    if mode == 'pretrain':
        return {
            'n_out_channels': N_OUT_CHANNELS_PRETRAIN,
            'n_in_channels_diffusion': channel_counts['n_in_channels_diffusion_pretrain'],
            'n_condition_channels': channel_counts['n_condition_channels'],
            'target_variables': DAYMET_VARIABLES,
            'domain': PRETRAIN_DOMAIN,
            'years': PRETRAIN_YEARS,
            'use_chelsa': use_chelsa,
        }
    elif mode == 'finetune':
        return {
            'n_out_channels': N_OUT_CHANNELS_FINETUNE,
            'n_in_channels_diffusion': channel_counts['n_in_channels_diffusion_finetune'],
            'n_condition_channels': channel_counts['n_condition_channels'],
            'target_variables': STATION_VARIABLES,
            'domain': FINETUNE_DOMAIN,
            'years': FINETUNE_YEARS,
            'use_chelsa': use_chelsa,
        }
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'pretrain' or 'finetune'")


if __name__ == '__main__':
    # Print configuration summary
    print("=" * 60)
    print("MODEL CONFIGURATION SUMMARY")
    print("=" * 60)

    print("\n--- Pre-training (DAYMET) ---")
    print(f"Target variables: {DAYMET_VARIABLES}")
    print(f"Output channels: {N_OUT_CHANNELS_PRETRAIN}")
    print(f"Condition channels: {N_CONDITION_CHANNELS}")
    print(f"Total input channels (diffusion): {N_IN_CHANNELS_DIFFUSION_PRETRAIN}")
    print(f"Domain: {PRETRAIN_DOMAIN['name']}")
    print(f"  Lat: {PRETRAIN_DOMAIN['lat_min']}° to {PRETRAIN_DOMAIN['lat_max']}°")
    print(f"  Lon: {PRETRAIN_DOMAIN['lon_min']}° to {PRETRAIN_DOMAIN['lon_max']}°")
    print(f"Years: {PRETRAIN_YEARS}")

    print("\n--- Fine-tuning (Stations) ---")
    print(f"Target variables: {STATION_VARIABLES}")
    print(f"Output channels: {N_OUT_CHANNELS_FINETUNE}")
    print(f"Condition channels: {N_CONDITION_CHANNELS}")
    print(f"Total input channels (diffusion): {N_IN_CHANNELS_DIFFUSION_FINETUNE}")
    print(f"Domain: {FINETUNE_DOMAIN['name']}")
    print(f"  Lat: {FINETUNE_DOMAIN['lat_min']}° to {FINETUNE_DOMAIN['lat_max']}°")
    print(f"  Lon: {FINETUNE_DOMAIN['lon_min']}° to {FINETUNE_DOMAIN['lon_max']}°")
    print(f"Years: {FINETUNE_YEARS}")

    print("\n--- Common Settings ---")
    print(f"ERA5-Land variables: {ERA5_LAND_VARIABLES}")
    print(f"Static variables: {list(ERA5_STATIC_VARIABLES.keys())}")
    print(f"Image resolution (W, H): {IMG_RESOLUTION}")
    print(f"Scale factor: {ORIGINAL_SCALE_FACTOR}x")
