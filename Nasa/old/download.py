# prepare_ml_data.py
import lightkurve as lk
import numpy as np
import pandas as pd
import os
from datetime import datetime

def download_k2_for_ml(epic_id, save_dir='k2_data'):
    """Download K2 data and prepare it for ML analysis"""
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    print(f"🚀 Downloading {epic_id} for ML analysis...")
    
    try:
        # Search for light curves
        search_result = lk.search_lightcurve(epic_id, mission='K2')
        
        if len(search_result) == 0:
            print(f"❌ No data found for {epic_id}")
            return None
        
        # Download the first light curve
        lc = search_result[0].download()
        
        # Extract data as regular arrays
        time = lc.time.value
        flux = lc.flux.value
        flux_err = lc.flux_err.value if lc.flux_err is not None else np.full_like(flux, 0.01)
        
        # Remove NaN values
        valid_mask = np.isfinite(time) & np.isfinite(flux)
        time = time[valid_mask]
        flux = flux[valid_mask]
        flux_err = flux_err[valid_mask]
        
        print(f"✅ {epic_id}: {len(time)} clean data points")
        print(f"   Campaign: {lc.campaign}")
        print(f"   Time: {time[0]:.1f} to {time[-1]:.1f} days")
        print(f"   Flux RMS: {np.std(flux):.6f}")
        
        # Save as CSV for your ML model
        csv_filename = f"{save_dir}/{epic_id.replace(' ', '_')}_campaign_{lc.campaign}.csv"
        df = pd.DataFrame({
            'time': time,
            'flux': flux,
            'flux_err': flux_err
        })
        df.to_csv(csv_filename, index=False)
        print(f"💾 Saved: {csv_filename}")
        
        # Also return data in format for your analyzer
        ml_data = {
            'time': time,
            'flux': flux.reshape(-1, 1, 1),  # Convert to 3D for your analyzer
            'flux_err': flux_err.reshape(-1, 1, 1),
            'quality': np.zeros(len(time), dtype=int),
            'data_source': 'REAL_K2_DATA',
            'mission': 'K2',
            'target': epic_id,
            'campaign': lc.campaign
        }
        
        return ml_data
        
    except Exception as e:
        print(f"❌ Error with {epic_id}: {str(e)}")
        return None

def analyze_real_k2_targets():
    """Download and analyze multiple K2 targets"""
    
    # Famous K2 exoplanets
    targets = [
        'EPIC 201324549',  # K2-18b - confirmed exoplanet
        'EPIC 201367065',  # K2-3 - confirmed multi-planet system
        'EPIC 206011691',  # K2-138 - 5-planet resonant chain
        'EPIC 201465501',  # K2-72 - multiple small planets
        'EPIC 206024342',  # K2-136c - super-Earth
    ]
    
    all_data = {}
    
    for target in targets:
        print(f"\n{'='*60}")
        data = download_k2_for_ml(target)
        if data is not None:
            all_data[target] = data
            
            # You can now feed this directly to your ExoplanetAnalyzer
            print(f"🎯 {target} ready for ML analysis!")
            print(f"   Data shape: {data['flux'].shape}")
            print(f"   Source: {data['data_source']}")
    
    print(f"\n📊 Summary: Downloaded {len(all_data)}/{len(targets)} K2 targets")
    return all_data

# Run the download
if __name__ == "__main__":
    k2_data = analyze_real_k2_targets()
    
    if k2_data:
        print(f"\n🌟 Success! You now have real K2 data for your ML model.")
        print(f"📁 Check the 'k2_data' folder for CSV files")
        print(f"🎯 Use this data with your ExoplanetAnalyzer like this:")
        print("""
        analyzer = ExoplanetAnalyzer()
        for target_name, data_dict in k2_data.items():
            results = analyzer.analyze_target(target_name, input_type='dict', data_dict=data_dict)
        """)# prepare_ml_data.py
import lightkurve as lk
import numpy as np
import pandas as pd
import os
from datetime import datetime

def download_k2_for_ml(epic_id, save_dir='k2_data'):
    """Download K2 data and prepare it for ML analysis"""
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    print(f"🚀 Downloading {epic_id} for ML analysis...")
    
    try:
        # Search for light curves
        search_result = lk.search_lightcurve(epic_id, mission='K2')
        
        if len(search_result) == 0:
            print(f"❌ No data found for {epic_id}")
            return None
        
        # Download the first light curve
        lc = search_result[0].download()
        
        # Extract data as regular arrays
        time = lc.time.value
        flux = lc.flux.value
        flux_err = lc.flux_err.value if lc.flux_err is not None else np.full_like(flux, 0.01)
        
        # Remove NaN values
        valid_mask = np.isfinite(time) & np.isfinite(flux)
        time = time[valid_mask]
        flux = flux[valid_mask]
        flux_err = flux_err[valid_mask]
        
        print(f"✅ {epic_id}: {len(time)} clean data points")
        print(f"   Campaign: {lc.campaign}")
        print(f"   Time: {time[0]:.1f} to {time[-1]:.1f} days")
        print(f"   Flux RMS: {np.std(flux):.6f}")
        
        # Save as CSV for your ML model
        csv_filename = f"{save_dir}/{epic_id.replace(' ', '_')}_campaign_{lc.campaign}.csv"
        df = pd.DataFrame({
            'time': time,
            'flux': flux,
            'flux_err': flux_err
        })
        df.to_csv(csv_filename, index=False)
        print(f"💾 Saved: {csv_filename}")
        
        # Also return data in format for your analyzer
        ml_data = {
            'time': time,
            'flux': flux.reshape(-1, 1, 1),  # Convert to 3D for your analyzer
            'flux_err': flux_err.reshape(-1, 1, 1),
            'quality': np.zeros(len(time), dtype=int),
            'data_source': 'REAL_K2_DATA',
            'mission': 'K2',
            'target': epic_id,
            'campaign': lc.campaign
        }
        
        return ml_data
        
    except Exception as e:
        print(f"❌ Error with {epic_id}: {str(e)}")
        return None

def analyze_real_k2_targets():
    """Download and analyze multiple K2 targets"""
    
    # Famous K2 exoplanets
    targets = [
        'EPIC 201324549',  # K2-18b - confirmed exoplanet
        'EPIC 201367065',  # K2-3 - confirmed multi-planet system
        'EPIC 206011691',  # K2-138 - 5-planet resonant chain
        'EPIC 201465501',  # K2-72 - multiple small planets
        'EPIC 206024342',  # K2-136c - super-Earth
    ]
    
    all_data = {}
    
    for target in targets:
        print(f"\n{'='*60}")
        data = download_k2_for_ml(target)
        if data is not None:
            all_data[target] = data
            
            # You can now feed this directly to your ExoplanetAnalyzer
            print(f"🎯 {target} ready for ML analysis!")
            print(f"   Data shape: {data['flux'].shape}")
            print(f"   Source: {data['data_source']}")
    
    print(f"\n📊 Summary: Downloaded {len(all_data)}/{len(targets)} K2 targets")
    return all_data

# Run the download
if __name__ == "__main__":
    k2_data = analyze_real_k2_targets()
    
    if k2_data:
        print(f"\n🌟 Success! You now have real K2 data for your ML model.")
        print(f"📁 Check the 'k2_data' folder for CSV files")
        print(f"🎯 Use this data with your ExoplanetAnalyzer like this:")
        print("""
        analyzer = ExoplanetAnalyzer()
        for target_name, data_dict in k2_data.items():
            results = analyzer.analyze_target(target_name, input_type='dict', data_dict=data_dict)
        """)