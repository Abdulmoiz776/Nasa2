
# PowerShell script to download NASA data
$baseUrl = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Create directory
New-Item -ItemType Directory -Force -Path "nasa_data"

# Confirmed planets
$query1 = "SELECT pl_name,hostname,pl_orbper,pl_rade,pl_trandur,pl_trandep,st_rad,st_teff FROM ps WHERE pl_tranflag=1 AND pl_orbper IS NOT NULL"
$url1 = "$baseUrl" + "?query=" + [System.Web.HttpUtility]::UrlEncode($query1) + "&format=csv"
Invoke-WebRequest -Uri $url1 -OutFile "nasa_data/confirmed_planets.csv"
Write-Host "Downloaded confirmed_planets.csv"

# False positives
$query2 = "SELECT kepoi_name,koi_period,koi_prad,koi_duration,koi_depth,koi_disposition FROM cumulative WHERE koi_disposition='FALSE POSITIVE'"
$url2 = "$baseUrl" + "?query=" + [System.Web.HttpUtility]::UrlEncode($query2) + "&format=csv"
Invoke-WebRequest -Uri $url2 -OutFile "nasa_data/false_positives.csv"
Write-Host "Downloaded false_positives.csv"

Write-Host "Download complete! Check nasa_data/ folder"
