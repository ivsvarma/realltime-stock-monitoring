import pandas as pd
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def append_new_data():
    """
    Reads the daily dump (config.CONSOLIDATED_BHAV), 
    filters for FNO symbols present in Master,
    appends to FNO_Master.csv, and removes duplicates.
    """
    print("🚀 Starting FNO Append Process...")

    # 1. Load Master (The Source of Truth)
    if not os.path.exists(config.MASTER_CSV):
        print(f"❌ Master file not found at {config.MASTER_CSV}")
        print("Please ensure you moved 'FNO_Combined_Updated_recent_1.csv' to 'data/processed/FNO_Master.csv'")
        return

    master = pd.read_csv(config.MASTER_CSV, low_memory=False)
    master["DATE1"] = pd.to_datetime(master["DATE1"])
    print(f"📦 Loaded Master: {len(master):,} rows (Last Date: {master['DATE1'].max().date()})")

    # 2. Load New Data (From Step 2)
    if not os.path.exists(config.CONSOLIDATED_BHAV):
        print("⚠️ No new data dump found (daily_bhavcopy_dump.csv). Skipping append.")
        return

    new_data = pd.read_csv(config.CONSOLIDATED_BHAV, low_memory=False)
    # Standardization
    new_data.columns = new_data.columns.str.strip().str.upper()
    new_data["DATE1"] = pd.to_datetime(new_data["DATE1"])

    # 3. Filter for FNO Universe ONLY
    # We only want symbols that already exist in our Master history
    fno_symbols = set(master["SYMBOL"].unique())
    new_data_fno = new_data[new_data["SYMBOL"].isin(fno_symbols)].copy()

    if new_data_fno.empty:
        print("ℹ️ No FNO symbols found in the new downloaded data.")
        return

    # 4. Align Columns
    # Keep only columns that exist in Master to prevent schema mismatch
    common_cols = [c for c in master.columns if c in new_data_fno.columns]
    new_data_fno = new_data_fno[common_cols]

    # 5. Deduplicate (The Safety Check)
    # We must not add a row if (SYMBOL + DATE) already exists in Master
    
    # Create a set of existing keys for fast lookup
    existing_keys = set(zip(master["SYMBOL"], master["DATE1"]))
    
    # Identify rows to append
    new_keys = zip(new_data_fno["SYMBOL"], new_data_fno["DATE1"])
    
    to_append = []
    for row, key in zip(new_data_fno.to_dict('records'), new_keys):
        if key not in existing_keys:
            to_append.append(row)

    if not to_append:
        print("✅ Master is already up to date. No new unique rows found.")
        return

    df_to_append = pd.DataFrame(to_append)

    # 6. Concat and Save
    updated_master = pd.concat([master, df_to_append], ignore_index=True)
    updated_master = updated_master.sort_values(["SYMBOL", "DATE1"]).reset_index(drop=True)

    updated_master.to_csv(config.MASTER_CSV, index=False)

    print(f"✅ Appended {len(df_to_append)} new rows.")
    print(f"💾 Updated Master Saved: {len(updated_master):,} rows total.")
    print(f"📅 New Range: {updated_master['DATE1'].min().date()} to {updated_master['DATE1'].max().date()}")

if __name__ == "__main__":
    append_new_data()