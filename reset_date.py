import pandas as pd
import os
import shutil
import config

# CONFIGURATION
CUTOFF_DATE = "2025-12-05"  # We will delete everything AFTER this date

def rollback_data():
    print(f"⏳ Rolling back Master Data to {CUTOFF_DATE}...")

    if not os.path.exists(config.MASTER_CSV):
        print("❌ Master CSV not found.")
        return

    # 1. Create a Backup first (Safety)
    backup_path = config.MASTER_CSV + ".backup"
    shutil.copy(config.MASTER_CSV, backup_path)
    print(f"📦 Backup created at: {backup_path}")

    # 2. Load and Filter
    df = pd.read_csv(config.MASTER_CSV, low_memory=False)
    df["DATE1"] = pd.to_datetime(df["DATE1"])
    
    initial_rows = len(df)
    
    # KEEP rows where date is <= CUTOFF
    df_filtered = df[df["DATE1"] <= pd.Timestamp(CUTOFF_DATE)].copy()
    
    final_rows = len(df_filtered)
    deleted_rows = initial_rows - final_rows

    if deleted_rows == 0:
        print("⚠️ No future data found. File remains unchanged.")
    else:
        # 3. Save
        df_filtered.to_csv(config.MASTER_CSV, index=False)
        print(f"✅ Deleted {deleted_rows} rows from the future.")
        print(f"📉 Data now ends on: {df_filtered['DATE1'].max().date()}")
        print("🚀 You can now re-train your models!")

if __name__ == "__main__":
    rollback_data()