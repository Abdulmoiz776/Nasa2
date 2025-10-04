# analyze_real_k2_data.py
import pandas as pd
import numpy as np
import os
from exoplanet_analyzer_app import ExoplanetAnalyzer

def load_k2_csv_data(csv_file):
    """Load K2 CSV data and convert to analyzer format"""
    df = pd.read_csv(csv_file)
    
    # Extract data
    time = df['time'].values
    flux = df['flux'].values
    flux_err = df['flux_err'].values if 'flux_err' in df.columns else 0.01 * np.abs(flux)
    
    # Remove any remaining NaN values
    valid_mask = np.isfinite(time) & np.isfinite(flux)
    time = time[valid_mask]
    flux = flux[valid_mask]
    flux_err = flux_err[valid_mask]
    
    # Convert to 3D format expected by your analyzer
    flux_3d = flux.reshape(-1, 1, 1)
    flux_err_3d = flux_err.reshape(-1, 1, 1)
    
    # Get target name from filename
    target_name = os.path.basename(csv_file).replace('.csv', '').split('_campaign')[0]
    
    data_dict = {
        'time': time,
        'flux': flux_3d,
        'flux_err': flux_err_3d,
        'quality': np.zeros(len(time), dtype=int),
        'data_source': 'REAL_K2_DATA',
        'mission': 'K2',
        'target': target_name
    }
    
    return data_dict

def analyze_all_k2_data(data_folder='k2_data'):
    """Analyze all downloaded K2 data with your ML model"""
    
    if not os.path.exists(data_folder):
        print(f"❌ Data folder '{data_folder}' not found!")
        return
    
    # Initialize your analyzer
    print("🤖 Initializing Exoplanet Analyzer...")
    analyzer = ExoplanetAnalyzer()
    
    # Find all CSV files
    csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    
    if not csv_files:
        print("❌ No CSV files found in data folder!")
        return
    
    print(f"📊 Found {len(csv_files)} K2 datasets to analyze")
    
    results = {}
    
    for csv_file in csv_files:
        file_path = os.path.join(data_folder, csv_file)
        print(f"\n{'='*60}")
        print(f"🔬 Analyzing: {csv_file}")
        
        try:
            # Load the real K2 data
            data_dict = load_k2_csv_data(file_path)
            
            # Analyze with your ML model
            target_name = data_dict['target']
            analysis_results = analyzer.analyze_target(
                target_name, 
                input_type='dict', 
                data_dict=data_dict,
                show_plots=True
            )
            
            results[target_name] = analysis_results
            
            if analysis_results['status'] == 'success':
                ml_result = analysis_results['ml_classification']
                print(f"🎯 ML RESULT: {ml_result['prediction']}")
                print(f"📊 Confidence: {ml_result['confidence']:.1f}%")
            else:
                print(f"❌ Analysis failed: {analysis_results.get('message', 'Unknown error')}")
                
        except Exception as e:
            print(f"❌ Error analyzing {csv_file}: {str(e)}")
    
    return results

def print_summary(results):
    """Print a summary of all analyses"""
    print(f"\n{'='*60}")
    print("📋 ANALYSIS SUMMARY")
    print('='*60)
    
    confirmed_count = 0
    false_positive_count = 0
    
    for target, result in results.items():
        if result['status'] == 'success':
            ml_result = result['ml_classification']
            prediction = ml_result['prediction']
            confidence = ml_result['confidence']
            
            if 'CONFIRMED' in prediction:
                confirmed_count += 1
                status_icon = "✅"
            else:
                false_positive_count += 1
                status_icon = "❌"
            
            print(f"{status_icon} {target}:")
            print(f"   Prediction: {prediction}")
            print(f"   Confidence: {confidence:.1f}%")
            print(f"   Data Points: {result['n_cadences']}")
            print(f"   Mission: {result['mission']}")
            print(f"   RMS Variability: {result['light_curve']['rms_ppm']:.1f} ppm")
            print()
    
    print(f"📈 SUMMARY STATISTICS:")
    print(f"   Total Targets Analyzed: {len(results)}")
    print(f"   Confirmed Exoplanets: {confirmed_count}")
    print(f"   False Positives: {false_positive_count}")
    print(f"   Success Rate: {confirmed_count/len(results)*100:.1f}%")

# Run the analysis
if __name__ == "__main__":
    print("🌟 REAL K2 DATA ANALYSIS")
    print("Loading and analyzing downloaded K2 data with ML model...")
    
    results = analyze_all_k2_data()
    
    if results:
        print_summary(results)
        
        # Save comprehensive results
        import json
        from datetime import datetime
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"k2_analysis_results_{timestamp}.json"
        
        # Convert numpy arrays to lists for JSON
        results_serializable = {}
        for target, result in results.items():
            result_copy = result.copy()
            if 'light_curve' in result_copy:
                for key, value in result_copy['light_curve'].items():
                    if isinstance(value, np.ndarray):
                        result_copy['light_curve'][key] = value.tolist()
            results_serializable[target] = result_copy
        
        with open(results_file, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"💾 Full results saved to: {results_file}")
    else:
        print("❌ No results to analyze!")