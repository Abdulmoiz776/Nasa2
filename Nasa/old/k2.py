import lightkurve as lk
import pandas as pd

# List of K2 exoplanet targets
k2_targets = [
    'EPIC 201324549',  # K2-18b

]

def download_k2_data(target_list):
    """Download K2 data for multiple targets"""
    all_data = {}
    
    for target in target_list:
        print(f"📥 Downloading {target}...")
        try:
            # Search for light curves
            search = lk.search_lightcurve(target, mission='K2')
            if len(search) > 0:
                lc = search[0].download()
                all_data[target] = lc
                print(f"✅ Downloaded {target}: {len(lc)} points")
            else:
                print(f"❌ No data found for {target}")
        except Exception as e:
            print(f"❌ Error downloading {target}: {str(e)}")
    
    return all_data

# Download all targets
k2_data = download_k2_data(k2_targets)