import os
import lightkurve as lk

def download_data(object_id, mission, data_type):
    """
    Downloads raw Target Pixel Files (TPFs) or Light Curves (LCs) 
    for a given object_id and mission.
    """
    if data_type == "raw":
        print(f"\n🔎 Searching raw pixel data for {object_id} in {mission}...")
        search = lk.search_targetpixelfile(object_id, mission=mission)
        if len(search) == 0:
            print("❌ No raw data found.")
            return None
        tpf = search[0].download(download_dir="downloads/raw")
        file_path = tpf.filename  # TargetPixelFile has filename
        print(f"✅ Downloaded RAW TPF for {object_id}")
        print(f"   📂 Saved at: {file_path}")
        return file_path

    elif data_type == "lightcurve":
        print(f"\n🔎 Searching light curve data for {object_id} in {mission}...")
        search = lk.search_lightcurve(object_id, mission=mission)
        if len(search) == 0:
            print("❌ No light curve data found.")
            return None
        lc = search[0].download()
        
        # Ensure save directory exists
        save_dir = "downloads/lightcurves"
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f"{object_id.replace(' ', '_')}_lightcurve.fits")
        
        # Save to FITS file
        lc.to_fits(file_path, overwrite=True)
        
        print(f"✅ Downloaded Light Curve for {object_id}")
        print(f"   📂 Saved at: {file_path}")
        return file_path

    else:
        print("❌ Invalid data type.")
        return None


def main():
    print("=====================================")
    print("Options:")
    print(" 1️⃣  Upload CSV file")
    print(" 2️⃣  Provide Object ID (TESS / K2 / Kepler)")
    print("=====================================")
    
    choice = input("👉 Enter choice (1 or 2): ").strip()

    if choice == "1":
        file_path = input("📂 Enter path to CSV file: ").strip()
        if os.path.exists(file_path):
            print(f"✅ CSV file found: {file_path}")
            print("📊 Next step: Parse CSV and extract object IDs...")
        else:
            print("❌ File not found.")
    
    elif choice == "2":
        object_id = input("🔑 Enter Object ID (e.g., EPIC 201324549, KIC 8462852, TIC 307210830): ").strip()

        print("\n🛰️  Select Mission:")
        print(" 1️⃣  Kepler")
        print(" 2️⃣  K2")
        print(" 3️⃣  TESS")
        mission_choice = input("👉 Enter choice (1, 2, or 3): ").strip()

        mission_map = {"1": "Kepler", "2": "K2", "3": "TESS"}
        mission = mission_map.get(mission_choice)

        if mission is None:
            print("❌ Invalid mission choice.")
            return
        
        print("\n=====================================")
        print("Download Options:")
        print(" 1️⃣  Raw Data (Target Pixel Files - TPFs)")
        print(" 2️⃣  Light Curve Data (LCs)")
        print("=====================================")
        data_choice = input("👉 Enter choice (1 or 2): ").strip()

        if data_choice == "1":
            download_data(object_id, mission, "raw")
        elif data_choice == "2":
            download_data(object_id, mission, "lightcurve")
        else:
            print("❌ Invalid choice.")
    else:
        print("❌ Invalid choice.")


if __name__ == "__main__":
    main()
