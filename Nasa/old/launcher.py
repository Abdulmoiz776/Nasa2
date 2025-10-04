#!/usr/bin/env python3
"""
🚀 EXOPLANET ANALYZER LAUNCHER 🚀
================================

Quick launcher for the Real-Time Exoplanet Analysis Application

This script provides a simple interface to run exoplanet analysis
with just a single command or through an interactive menu.

Usage:
    python launcher.py                    # Interactive mode
    python launcher.py TIC271971130       # Direct analysis
    python launcher.py my_data.csv        # CSV analysis
"""

import sys
import os
from exoplanet_analyzer_app import ExoplanetAnalyzer, print_welcome

def quick_analysis():
    """Quick analysis interface for single targets"""
    if len(sys.argv) < 2:
        print("❌ Please provide a target ID or CSV file")
        print("Usage: python launcher.py TIC271971130")
        print("       python launcher.py my_data.csv")
        return
    
    target = sys.argv[1]
    
    print("🚀 QUICK EXOPLANET ANALYSIS")
    print("=" * 40)
    print(f"Target: {target}")
    print()
    
    # Initialize analyzer
    analyzer = ExoplanetAnalyzer()
    
    if analyzer.ml_model is None:
        print("❌ ML model initialization failed")
        return
    
    # Run analysis
    results = analyzer.analyze_target(target, show_plots=True)
    
    if results['status'] == 'success':
        ml_result = results['ml_classification']
        print(f"\n🎯 QUICK RESULTS:")
        print(f"   Target: {results['target_name']}")
        print(f"   Prediction: {ml_result['prediction']}")
        print(f"   Confidence: {ml_result['confidence']:.1f}%")
        print(f"   Data Source: {results['data_source']}")
        
        # Auto-save results
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        target_clean = target.replace(' ', '_').replace('/', '_')
        filename = f"quick_analysis_{target_clean}_{timestamp}.json"
        
        try:
            import json
            with open(filename, 'w') as f:
                # Prepare results for JSON (convert numpy arrays)
                results_copy = results.copy()
                if 'light_curve' in results_copy:
                    lc = results_copy['light_curve']
                    for key, value in lc.items():
                        if hasattr(value, 'tolist'):
                            lc[key] = value.tolist()
                
                json.dump(results_copy, f, indent=2)
            print(f"💾 Results saved: {filename}")
        except Exception as e:
            print(f"⚠️  Could not save results: {e}")
    else:
        print(f"❌ Analysis failed: {results.get('message', 'Unknown error')}")

def interactive_menu():
    """Interactive menu for multiple analyses"""
    print_welcome()
    
    print("\n🎮 INTERACTIVE MODE")
    print("=" * 30)
    print("1. Analyze TESS target (TIC ID)")
    print("2. Analyze Kepler target (KIC ID)")
    print("3. Analyze K2 target (EPIC ID)")
    print("4. Analyze CSV file")
    print("5. Run demo with sample targets")
    print("6. Exit")
    print()
    
    # Initialize analyzer
    analyzer = ExoplanetAnalyzer()
    
    if analyzer.ml_model is None:
        print("❌ ML model initialization failed")
        return
    
    while True:
        try:
            choice = input("Select option (1-6): ").strip()
            
            if choice == '6':
                print("👋 Goodbye!")
                break
            elif choice == '1':
                tic_id = input("Enter TIC ID (e.g., 271971130): ").strip()
                if not tic_id.startswith('TIC'):
                    tic_id = f"TIC {tic_id}"
                analyzer.analyze_target(tic_id)
            elif choice == '2':
                kic_id = input("Enter KIC ID (e.g., 8462852): ").strip()
                if not kic_id.startswith('KIC'):
                    kic_id = f"KIC {kic_id}"
                analyzer.analyze_target(kic_id)
            elif choice == '3':
                epic_id = input("Enter EPIC ID (e.g., 201367065): ").strip()
                if not epic_id.startswith('EPIC'):
                    epic_id = f"EPIC {epic_id}"
                analyzer.analyze_target(epic_id)
            elif choice == '4':
                csv_file = input("Enter CSV file path: ").strip()
                analyzer.analyze_target(csv_file)
            elif choice == '5':
                run_demo(analyzer)
            else:
                print("❌ Invalid choice. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

def run_demo(analyzer):
    """Run demo with sample targets"""
    print("\n🎬 DEMO MODE: Sample Exoplanet Targets")
    print("=" * 45)
    
    demo_targets = [
        ("TIC 271971130", "TOI-715b - Confirmed Exoplanet"),
        ("TIC 88863718", "TOI-2109.01 - False Positive"),
        ("TIC 267574344", "WASP-96b - Famous Hot Jupiter")
    ]
    
    for i, (target_id, description) in enumerate(demo_targets, 1):
        print(f"\n🎯 Demo {i}/3: {description}")
        print(f"Target: {target_id}")
        
        try:
            results = analyzer.analyze_target(target_id, show_plots=False)
            if results['status'] == 'success':
                ml_result = results['ml_classification']
                print(f"   ✅ Result: {ml_result['prediction']} ({ml_result['confidence']:.1f}% confidence)")
            else:
                print(f"   ❌ Failed: {results.get('message', 'Unknown error')}")
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
        
        if i < len(demo_targets):
            input("   Press Enter to continue...")
    
    print(f"\n✅ Demo completed! Analyzed {len(demo_targets)} targets.")

def create_sample_csv():
    """Create a sample CSV file for testing"""
    import numpy as np
    import pandas as pd
    
    print("📝 Creating sample CSV file...")
    
    # Generate synthetic light curve with transit
    np.random.seed(42)
    n_points = 2000
    time = np.linspace(0, 20, n_points)  # 20 days
    
    # Base flux with noise
    base_flux = 1000.0
    noise = np.random.normal(0, 1, n_points)
    flux = base_flux + noise
    
    # Add transit signal
    period = 4.5  # days
    depth = 8.0   # flux units
    duration = 0.2  # days
    
    for i in range(int(20/period) + 1):
        transit_center = i * period + 2.0
        mask = np.abs(time - transit_center) < duration/2
        flux[mask] -= depth
    
    # Add errors
    flux_err = np.sqrt(flux) * 0.001 + 0.5
    
    # Create quality flags
    quality = np.zeros(n_points, dtype=int)
    bad_indices = np.random.choice(n_points, size=int(0.02*n_points), replace=False)
    quality[bad_indices] = 1
    
    # Create DataFrame and save
    df = pd.DataFrame({
        'time': time,
        'flux': flux,
        'flux_err': flux_err,
        'quality': quality
    })
    
    filename = 'sample_exoplanet_data.csv'
    df.to_csv(filename, index=False)
    
    print(f"✅ Sample CSV created: {filename}")
    print(f"   • {n_points} data points")
    print(f"   • Transit period: {period} days")
    print(f"   • Transit depth: {depth/base_flux*100:.2f}%")
    print(f"   • File size: {os.path.getsize(filename)/1024:.1f} KB")
    
    return filename

def main():
    """Main launcher function"""
    print("🌟 EXOPLANET ANALYZER LAUNCHER")
    print("=" * 35)
    
    # Check if target provided as command line argument
    if len(sys.argv) > 1:
        if sys.argv[1] in ['--help', '-h']:
            print(__doc__)
            return
        elif sys.argv[1] == '--demo':
            interactive_menu()
            return
        elif sys.argv[1] == '--create-sample':
            create_sample_csv()
            return
        else:
            # Direct analysis mode
            quick_analysis()
            return
    
    # Interactive mode
    print("\n🎮 Launch Options:")
    print("1. Interactive Menu")
    print("2. Create Sample CSV")
    print("3. Show Help")
    print("4. Exit")
    print()
    
    while True:
        choice = input("Select option (1-4): ").strip()
        
        if choice == '1':
            interactive_menu()
            break
        elif choice == '2':
            create_sample_csv()
            print("\nYou can now analyze this file:")
            print("python launcher.py sample_exoplanet_data.csv")
            break
        elif choice == '3':
            print(__doc__)
            break
        elif choice == '4':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-4.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        print("Please check your installation and try again.")