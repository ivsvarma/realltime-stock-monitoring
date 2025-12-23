import os
import requests
import zipfile
import pandas as pd
import glob
from datetime import datetime, timedelta
import sys
import time

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def download_bhavcopy(start_date_str: str, end_date_str: str):
    """
    Downloads NSE Bhavcopies. Handles both ZIP and CSV responses.
    """
    
    # Create a temp folder
    TEMP_DOWNLOAD_DIR = os.path.join(config.RAW_DIR, "temp_zips")
    os.makedirs(TEMP_DOWNLOAD_DIR, exist_ok=True)

    # Clean up old temp files
    for f in glob.glob(os.path.join(TEMP_DOWNLOAD_DIR, "*")):
        try:
            os.remove(f)
        except:
            pass

    print(f"⬇️ Starting download: {start_date_str} to {end_date_str}")

    s = datetime.strptime(start_date_str, "%d-%b-%Y")
    e = datetime.strptime(end_date_str, "%d-%b-%Y")
    
    date_list = []
    while s <= e:
        date_list.append(s)
        s += timedelta(days=1)

    downloaded_files = []

    with requests.Session() as session:
        # Stronger Headers to look like a real browser
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/all-reports",
        })
        
        # 1. Establish Session (Cookies)
        try:
            session.get("https://www.nseindia.com/", timeout=15)
        except Exception as e:
            print(f"⚠️ NSE Connection Warning: {e}")

        for d in date_list:
            d_str = d.strftime("%d-%b-%Y")
            
            api_url = (
                "https://www.nseindia.com/api/reports?"
                "archives=[{\"name\":\"Full%20Bhavcopy%20and%20Security%20Deliverable%20data\","
                "\"type\":\"daily-reports\",\"category\":\"capital-market\","
                "\"section\":\"equities\"}]&"
                f"date={d_str}&type=equities&mode=single"
            )

            try:
                # Small delay to prevent blocking
                time.sleep(1) 
                resp = session.get(api_url, timeout=30)
                
                if resp.status_code == 200:
                    # Check if it's actually an HTML error page masked as 200
                    if b"<!DOCTYPE html>" in resp.content[:100] or b"<html" in resp.content[:100]:
                        print(f"❌ NSE Soft-Block (HTML returned) for {d_str}")
                        continue

                    # Determine filename
                    fname = resp.headers.get("Content-Disposition", "")
                    if "filename=" in fname:
                        fname = fname.split("filename=")[-1].replace('"', '')
                    else:
                        # Fallback naming based on Content-Type
                        if "zip" in resp.headers.get("Content-Type", ""):
                            fname = f"bhav_{d_str}.zip"
                        else:
                            fname = f"bhav_{d_str}.csv"
                    
                    save_path = os.path.join(TEMP_DOWNLOAD_DIR, fname)
                    
                    with open(save_path, "wb") as f:
                        f.write(resp.content)
                    
                    downloaded_files.append(save_path)
                    print(f"✅ Downloaded: {d_str} -> {fname}")
                else:
                    print(f"❌ HTTP {resp.status_code} for {d_str}")
            except Exception as ex:
                print(f"❌ Failed: {d_str} ({ex})")

    # ---------------------------------------------------------
    # MERGE LOGIC (Fixed to handle CSVs directly)
    # ---------------------------------------------------------
    all_dfs = []
    
    print("🔄 Processing files...")
    for f_path in downloaded_files:
        try:
            # Case 1: It is a ZIP file
            if f_path.endswith(".zip"):
                with zipfile.ZipFile(f_path, "r") as z:
                    csvs = [f for f in z.namelist() if f.endswith(".csv")]
                    if csvs:
                        df = pd.read_csv(z.open(csvs[0]))
                        # Standardize columns
                        df.columns = df.columns.str.strip().str.upper()
                        if "DATE1" in df.columns:
                            df["DATE1"] = pd.to_datetime(df["DATE1"])
                        all_dfs.append(df)

            # Case 2: It is already a CSV file
            elif f_path.endswith(".csv"):
                df = pd.read_csv(f_path)
                # Standardize columns
                df.columns = df.columns.str.strip().str.upper()
                if "DATE1" in df.columns:
                    df["DATE1"] = pd.to_datetime(df["DATE1"])
                all_dfs.append(df)
                
        except Exception as e:
            print(f"⚠️ Error reading {f_path}: {e}")

    if not all_dfs:
        print("⚠️ No valid data extracted to merge.")
        return False

    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save to RAW (Temporary Dump)
    final_df.to_csv(config.CONSOLIDATED_BHAV, index=False)
    print(f"💾 Saved merged dump to: {config.CONSOLIDATED_BHAV} ({len(final_df)} rows)")
    
    # Cleanup Temp files
    for f in downloaded_files:
        try:
            os.remove(f)
        except:
            pass
            
    return True

if __name__ == "__main__":
    # Test Run
    download_bhavcopy("18-Dec-2025", "19-Dec-2025") 