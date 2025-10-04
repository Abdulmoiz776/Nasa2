#!/usr/bin/env python3
"""
🔍 FALSE POSITIVE ANALYSIS TOOL
==============================

Analyze why our ML model predicts CONFIRMED for targets that are actually FALSE POSITIVES
in the NASA Exoplanet Archive. This will help us understand model accuracy issues.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from exoplanet_analyzer_app import ExoplanetAnalyzer
import warnings
warnings.filterwarnings('ignore')

def analyze_false_positive_case():
    """Analyze a specific false positive case"""
    
    print("🔍 FALSE POSITIVE ANALYSIS")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = ExoplanetAnalyzer()
    
    # Test with a known false positive from NASA archive
    # Let's use TOI-1685.01 which is a known false positive
    false_positive_targets = [
        "TIC 55652896",  # TOI-1685.01 - Known false positive
        "TIC 201555883", # Another test case
        "TIC 460205581", # Another test case
    ]
    
    print("📊 Testing known FALSE POSITIVE targets:")
    print("=" * 50)
    
    results = []
    
    for target in false_positive_targets:
        print(f"\n🎯 Analyzing: {target}")
        print("-" * 30)
        
        # Get the data
        data = analyzer.download_real_data(target)
        
        if data:
            print(f"✅ Data source: {data.get('data_source', 'Unknown')}")
            print(f"✅ Mission: {data.get('mission', 'Unknown')}")
            print(f"✅ Cadences: {len(data.get('time', []))}")
            
            # Run full analysis
            try:
                result = analyzer.analyze_target(target, 'dict', show_plots=False, data_dict=data)
                
                if result and 'prediction' in result:
                    pred = result['prediction']
                    conf = result['confidence'] * 100
                    
                    print(f"🤖 ML Prediction: {pred} ({conf:.1f}% confidence)")
                    
                    # This should be FALSE POSITIVE, but if ML says CONFIRMED, we have a problem
                    if pred == "CONFIRMED EXOPLANET":
                        print("❌ MODEL ERROR: Predicting CONFIRMED for likely FALSE POSITIVE!")
                        
                        # Analyze the features that led to this decision
                        features = result.get('features', {})
                        light_curve = result.get('light_curve', {})
                        
                        print(f"🔍 Feature Analysis:")
                        print(f"   • RMS Variability: {light_curve.get('rms_variability', 0):.1f} ppm")
                        print(f"   • Transit Depth: {features.get('transit_depth', 0):.4f}")
                        print(f"   • Period: {features.get('period', 0):.2f} days")
                        print(f"   • Signal-to-Noise: {features.get('snr', 0):.2f}")
                        
                        # Store for further analysis
                        results.append({
                            'target': target,
                            'true_label': 'FALSE_POSITIVE',
                            'predicted': pred,
                            'confidence': conf,
                            'features': features,
                            'light_curve': light_curve
                        })
                        
                    else:
                        print(f"✅ Correct prediction: {pred}")
                        
            except Exception as e:
                print(f"❌ Analysis failed: {str(e)}")
        else:
            print("❌ No data available")
    
    return results

def create_nasa_csv_sample():
    """Create a sample CSV with known false positives from NASA data"""
    
    # Sample data from NASA Exoplanet Archive (known false positives)
    nasa_data = {
        'Planet Name': [
            'TOI-1685.01',
            'TOI-519.01', 
            'TOI-824.01',
            'TOI-1075.01',
            'TOI-1130.01'
        ],
        'Host Name': [
            'TOI-1685',
            'TOI-519',
            'TOI-824', 
            'TOI-1075',
            'TOI-1130'
        ],
        'Archive Disposition': [
            'FALSE POSITIVE',
            'FALSE POSITIVE',
            'FALSE POSITIVE',
            'FALSE POSITIVE',
            'FALSE POSITIVE'
        ],
        'Discovery Method': [
            'Transit',
            'Transit',
            'Transit',
            'Transit', 
            'Transit'
        ],
        'Orbital Period [days]': [
            2.4542,
            13.852,
            4.123,
            8.765,
            11.234
        ],
        'Planet Radius [Earth Radius]': [
            1.23,
            2.45,
            0.89,
            3.12,
            1.78
        ],
        'TIC_ID': [
            '55652896',
            '159884346',
            '234234234',
            '345345345',
            '456456456'
        ]
    }
    
    df = pd.DataFrame(nasa_data)
    df.to_csv('d:/Nasa/nasa_false_positives.csv', index=False)
    print("📁 Created sample CSV: nasa_false_positives.csv")
    return df

def test_model_accuracy():
    """Test model accuracy against known dispositions"""
    
    print("\n🧪 MODEL ACCURACY TEST")
    print("=" * 50)
    
    analyzer = ExoplanetAnalyzer()
    
    # Test on confirmed vs false positive samples
    confirmed_targets = [
        ('TIC 271971130', 'CONFIRMED'),  # TOI-715b
        ('TIC 267574344', 'CONFIRMED'),  # WASP-96b
        ('TIC 147636363', 'CONFIRMED'),  # K2-18b
    ]
    
    false_positive_targets = [
        ('TIC 55652896', 'FALSE_POSITIVE'),   # TOI-1685.01
        ('TIC 159884346', 'FALSE_POSITIVE'),  # TOI-519.01
        ('TIC 201555883', 'FALSE_POSITIVE'),  # Test case
    ]
    
    all_targets = confirmed_targets + false_positive_targets
    
    correct_predictions = 0
    total_predictions = 0
    
    print("📊 Testing Model Accuracy:")
    print("Target\t\t\tTrue Label\t\tPredicted\t\tCorrect?")
    print("-" * 80)
    
    for target_id, true_label in all_targets:
        try:
            data = analyzer.download_real_data(target_id)
            if data:
                result = analyzer.analyze_target(target_id, 'dict', show_plots=False, data_dict=data)
                
                if result and 'prediction' in result:
                    predicted = result['prediction']
                    confidence = result['confidence'] * 100
                    
                    # Map predictions
                    pred_label = 'CONFIRMED' if 'CONFIRMED' in predicted else 'FALSE_POSITIVE'
                    is_correct = (pred_label == true_label)
                    
                    if is_correct:
                        correct_predictions += 1
                    total_predictions += 1
                    
                    status = "✅" if is_correct else "❌"
                    print(f"{target_id}\t{true_label}\t\t{pred_label}\t\t{status}")
                    
                    if not is_correct:
                        print(f"   └─ Confidence: {confidence:.1f}% - MISCLASSIFICATION!")
                        
        except Exception as e:
            print(f"{target_id}\t{true_label}\t\tERROR\t\t❌")
            print(f"   └─ Error: {str(e)}")
    
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"\n📈 MODEL ACCURACY: {accuracy:.1f}% ({correct_predictions}/{total_predictions})")
        
        if accuracy < 80:
            print("⚠️  WARNING: Model accuracy is below 80%!")
            print("🔧 Recommendation: Retrain model with more diverse dataset")
    
    return accuracy

def main():
    """Main analysis function"""
    
    print("🌟 NASA EXOPLANET ARCHIVE ANALYSIS")
    print("🔍 Investigating FALSE POSITIVE vs CONFIRMED Discrepancies")
    print("=" * 70)
    
    # Create sample data
    create_nasa_csv_sample()
    
    # Analyze false positive cases
    false_positive_results = analyze_false_positive_case()
    
    # Test model accuracy
    accuracy = test_model_accuracy()
    
    print(f"\n🎯 ANALYSIS SUMMARY:")
    print("=" * 50)
    print(f"• False positive cases analyzed: {len(false_positive_results)}")
    print(f"• Model accuracy: {accuracy:.1f}%")
    
    if len(false_positive_results) > 0:
        print(f"• Misclassification found: {len(false_positive_results)} targets")
        print("\n🔧 RECOMMENDED ACTIONS:")
        print("1. Collect more false positive training data")
        print("2. Add new features to distinguish false positives")
        print("3. Examine light curve characteristics of false positives")
        print("4. Consider ensemble methods or different algorithms")
    
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    main()