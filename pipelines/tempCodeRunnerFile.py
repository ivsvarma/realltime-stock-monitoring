import os
import requests
import zipfile
import pandas as pd
import glob
from datetime import datetime, timedelta
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def download_bhavcopy(start_date_str: str, end_date_str: str):
    """
    Downloads NSE Bhavcopies for a date range and merges them.
    Saves to config.CONSOLIDATED_BHAV.
    """
    
    # Create a temp folder for zips inside raw
    TEMP_DOWNLOAD_DIR = os.path.join(config.RAW_DIR, "temp_zips")
    os.makedirs(TEMP_DOWNLOAD_DIR, exist_ok=True)

    # Clean up old temp files
    for f in glob.glob(os.path.join(TEMP_DOWNLOAD_DIR, "*")):
        os.remove(f)

    print(f"⬇️ Starting download: {start_date_str} to {end_date_str}")

    # Generate dates
    s = datetime.strptime(start_date_str, "%d-%b-%Y")
    e = datetime.strptime(end_date_str, "%d-%b-%Y")
    
    date_list = []
    while s <= e:
        date_list.append(s)
        s += timedelta(days=1)

    downloaded_files = []

    with requests.Session() as session:
        session.headers.update(config.NSE_HEADERS)
        
        # Initial handshake
        try:
            session.get("https://www.nseindia.com/", timeout=10)
        except Exception as e:
            print(f"⚠️ NSE Connection Warning: {e}")

        for d in date_list:
            d_str = d.strftime("%d-%b-%Y") # Format: 06-Dec-2025
            
            # API URL for Full Bhavcopy
            api_url = (
                "https://www.nseindia.com/api/reports?"
                "archives=[{\"name\":\"Full%20Bhavcopy%20and%20Security%20Deliverable%20data\","
                "\"type\":\"daily-reports\",\"category\":\"capital-market\","
                "\"section\":\"equities\"}]&"
                f"date={d_str}&type=equities&mode=single"
            )

            try:
                resp = session.get(api_url, timeout=30)
                if resp.status_code == 200:
                    # Get filename from header or default
                    fname = resp.headers.get("Content-Disposition", f"bhav_{d_str}.zip")
                    if "filename=" in fname:
                        fname = fname.split("filename=")[-1].replace('"', '')
                    
                    save_path = os.path.join(TEMP_DOWNLOAD_DIR, fname)
                    
                    with open(save_path, "wb") as f:
                        f.write(resp.content)
                    
                    downloaded_files.append(save_path)
                    print(f"✅ Downloaded: {d_str}")
                else:
                    print(f"❌ No Data/Error: {d_str} (Status: {resp.status_code})")
            except Exception as ex:
                print(f"❌ Failed: {d_str} ({ex})")

    # ---------------------------------------------------------
    # MERGE LOGIC
    # ---------------------------------------------------------
    all_dfs = []
    
    print("🔄 Processing ZIP files...")
    for zip_path in downloaded_files:
        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                csvs = [f for f in z.namelist() if f.endswith(".csv")]
                if csvs:
                    # Read CSV from Zip
                    df = pd.read_csv(z.open(csvs[0]))
                    
                    # Basic standardization
                    df.columns = df.columns.str.strip().str.upper()
                    
                    # Ensure DATE1 is parsed
                    if "DATE1" in df.columns:
                        df["DATE1"] = pd.to_datetime(df["DATE1"])
                    
                    all_dfs.append(df)
        except Exception as e:
            print(f"⚠️ Error reading zip {zip_path}: {e}")

    if not all_dfs:
        print("⚠️ No new data found to merge.")
        return False

    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save to RAW (Temporary Dump)
    final_df.to_csv(config.CONSOLIDATED_BHAV, index=False)
    print(f"💾 Saved merged dump to: {config.CONSOLIDATED_BHAV} ({len(final_df)} rows)")
    
    # Cleanup Temp Zips
    for f in downloaded_files:
        try:
            os.remove(f)
        except:
            pass
            
    return True

if __name__ == "__main__":
    # Test Run
    download_bhavcopy("18-Dec-2025", "19-Dec-2025")