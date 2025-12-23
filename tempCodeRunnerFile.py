import pandas as pd
from pipelines import features

# Load data
print("Loading data...")
df = features.load_and_process_data()

# Check Dec 5, 2025
target_date = pd.Timestamp("2025-12-05")
row = df[df["DATE1"] == target_date].iloc[0]

print("\n--- DIAGNOSTIC FOR 2025-12-05 ---")
print(f"Date: {row['DATE1']}")
print(f"Regime ID: {row['regime']}")
print(f"Macro Group: {row['macro_group']}")