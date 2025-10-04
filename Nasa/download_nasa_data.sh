#!/bin/bash
# Bash script to download NASA data

BASE_URL="https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Create directory
mkdir -p nasa_data

# Confirmed planets
echo "Downloading confirmed planets..."
curl -G "$BASE_URL" \
  --data-urlencode "query=SELECT pl_name,hostname,pl_orbper,pl_rade,pl_trandur,pl_trandep,st_rad,st_teff FROM ps WHERE pl_tranflag=1" \
  --data-urlencode "format=csv" \
  -o nasa_data/confirmed_planets.csv

# False positives  
echo "Downloading false positives..."
curl -G "$BASE_URL" \
  --data-urlencode "query=SELECT kepoi_name,koi_period,koi_prad,koi_duration,koi_depth,koi_disposition FROM cumulative WHERE koi_disposition='FALSE POSITIVE'" \
  --data-urlencode "format=csv" \
  -o nasa_data/false_positives.csv

echo "Download complete!"
