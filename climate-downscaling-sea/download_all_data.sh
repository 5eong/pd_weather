#!/bin/bash
# Master script to download all data for expanded PNW and SEA domains
# Run from the project root directory

set -e  # Exit on error

# Detect python command
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo "ERROR: Neither python nor python3 found in PATH"
    exit 1
fi

echo "Using Python: $PYTHON ($($PYTHON --version))"
echo ""

echo "========================================================================"
echo "DOWNLOADING ALL DATA FOR EXPANDED DOMAINS"
echo "========================================================================"
echo ""
echo "Domains:"
echo "  Pretrain:  Pacific Northwest (42-52°N, 125-110°W)"
echo "  Finetune:  Southeast Asia (-10-25°N, 95-140°E)"
echo ""
echo "This will download:"
echo "  1. ERA5-Land data (coarse input)"
echo "  2. DAYMET data (pretrain target)"
echo "  3. Weather station data (finetune target)"
echo "  4. Static data (elevation + land cover)"
echo ""
read -p "Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 1
fi

cd data

echo ""
echo "========================================================================"
echo "STEP 1/4: Downloading ERA5-Land data"
echo "========================================================================"
echo ""
echo "This requires CDS API credentials. Make sure you have:"
echo "  1. Created an account at https://cds.climate.copernicus.eu"
echo "  2. Set up ~/.cdsapirc with your API key"
echo ""
read -p "Ready to download ERA5-Land? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading pretrain ERA5-Land (PNW)..."
    $PYTHON download_era5_land.py pretrain --year 2023

    echo ""
    echo "Downloading finetune ERA5-Land (SEA)..."
    $PYTHON download_era5_land.py finetune --year 2023
else
    echo "Skipping ERA5-Land download"
fi

echo ""
echo "========================================================================"
echo "STEP 2/4: Downloading DAYMET data"
echo "========================================================================"
echo ""
echo "Downloading DAYMET for Pacific Northwest..."
echo "This will take a while for the large PNW domain..."
echo ""
read -p "Ready to download DAYMET? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    $PYTHON download_daymet.py --years "2023,2023"
else
    echo "Skipping DAYMET download"
fi

echo ""
echo "========================================================================"
echo "STEP 3/4: Downloading weather station data"
echo "========================================================================"
echo ""
echo "Downloading ISD weather stations for Southeast Asia..."
echo "This will search for all stations in the expanded SEA domain..."
echo ""
read -p "Ready to download station data? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    $PYTHON download_stations.py
else
    echo "Skipping station data download"
fi

echo ""
echo "========================================================================"
echo "STEP 4/4: Downloading static data (elevation + land cover)"
echo "========================================================================"
echo ""
echo "Downloading high-resolution elevation and land cover..."
echo "Note: This will download many tiles for the large domains"
echo ""
read -p "Ready to download static data? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading static data for both domains..."
    $PYTHON download_static_data.py both
else
    echo "Skipping static data download"
fi

echo ""
echo "========================================================================"
echo "DOWNLOAD COMPLETE!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo "  1. Process the downloaded data:"
echo "     cd data"
echo "     $PYTHON process_pretrain_data.py"
echo "     $PYTHON process_finetune_data.py"
echo ""
echo "  2. Train the model:"
echo "     cd .."
echo "     $PYTHON train.py pretrain"
echo "     $PYTHON train.py finetune"
echo ""
echo "Domain sizes:"
du -sh era5_pretrain era5_finetune daymet stations processed 2>/dev/null || echo "  (Run after processing)"
echo ""
