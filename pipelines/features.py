import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# =========================================================
# 1. CLEAN CORPORATE EVENTS (The "Splitter" Logic)
# =========================================================
def clean_corporate_events(df: pd.DataFrame) -> pd.DataFrame:
    print("🧹 Cleaning Corporate Events & Splits...")
    
    # 1. Data Type Cleanup
    NON_NUMERIC = ["SYMBOL", "DATE", "DATE1"]
    for col in df.columns:
        if col not in NON_NUMERIC and df[col].dtype == 'object':
            df[col] = (
                df[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("%", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["SYMBOL", "DATE1"]).reset_index(drop=True)

    # 2. Detect Abnormal Jumps
    df["ret_1d"] = df.groupby("SYMBOL")["CLOSE_PRICE"].pct_change()
    df["ret_2d"] = df.groupby("SYMBOL")["CLOSE_PRICE"].pct_change(2)

    df["abnormal_jump"] = (
        (df["ret_1d"].abs() > 0.40) | 
        (df["ret_2d"].abs() > 0.60)
    )

    # 3. Verify Stability Post-Jump
    df["post_stable"] = False
    
    # Vectorized stability check is hard, iterating groups for logic accuracy
    # (Optimized for performance compared to row-loop)
    for sym, sub in df.groupby("SYMBOL"):
        jump_indices = sub.index[sub["abnormal_jump"]]
        if len(jump_indices) == 0:
            continue
            
        for i in jump_indices:
            if i + 5 >= sub.index[-1]: 
                continue # Not enough data to verify
            
            # Check next 5 days relative to the day AFTER the jump
            # We look at loc[i+1] as base
            try:
                base_price = df.at[i + 1, "CLOSE_PRICE"]
                future_prices = df.loc[i + 1 : i + 5, "CLOSE_PRICE"]
                
                # If subsequent prices stay within 10% of the new level
                if np.all(np.abs(future_prices / base_price - 1) < 0.10):
                    df.at[i, "post_stable"] = True
            except KeyError:
                continue

    df["suspected_corp_event"] = df["abnormal_jump"] & df["post_stable"]
    
    # 4. Filter Bad Ticks (Spikes that revert immediately)
    df["suspected_bad_tick"] = (
        (df["ret_1d"].abs() > 0.8) &
        (df.groupby("SYMBOL")["ret_1d"].shift(-1).abs() < 0.1)
    )

    # 5. Split Logic
    GAP_DAYS = 10
    EXCLUDE_SPLIT = ["BRITANNIA"] # Known exceptions
    final_chunks = []

    for sym, sub in df.groupby("SYMBOL"):
        sub = sub[~sub["suspected_bad_tick"]].reset_index(drop=True)

        if sym in EXCLUDE_SPLIT:
            final_chunks.append(sub)
            continue

        events = sub.index[sub["suspected_corp_event"]]
        
        if len(events) == 0:
            final_chunks.append(sub)
            continue

        # Split at first major event found
        idx = events[0]
        
        # Pre-Split Data
        pre = sub.iloc[:max(0, idx - GAP_DAYS)].copy()
        if not pre.empty:
            pre["SYMBOL"] = f"{sym}_PRE"
            final_chunks.append(pre)

        # Post-Split Data
        post = sub.iloc[min(len(sub), idx + GAP_DAYS + 1):].copy()
        if not post.empty:
            post["SYMBOL"] = f"{sym}_POST"
            final_chunks.append(post)

    clean_df = pd.concat(final_chunks, ignore_index=True)
    
    # Return specific columns
    cols_to_keep = [
        "SYMBOL", "DATE1", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
        "LAST_PRICE", "CLOSE_PRICE", "AVG_PRICE", 
        "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", 
        "DELIV_QTY", "DELIV_PER"
    ]
    # Ensure columns exist before selecting
    cols_to_keep = [c for c in cols_to_keep if c in clean_df.columns]
    
    return clean_df[cols_to_keep]

# =========================================================
# 2. INTEGRATE REGIMES
# =========================================================
def integrate_regimes(df: pd.DataFrame) -> pd.DataFrame:
    print("🌍 Integrating Market Regimes...")
    
    if not os.path.exists(config.REGIME_TABLE) or not os.path.exists(config.MACRO_MAP):
        print("⚠️ Regime files missing. Skipping regime integration (Setting Default=0).")
        df["regime"] = 0
        df["macro_group"] = 0
        return df

    regime_table = pd.read_csv(config.REGIME_TABLE)
    macro_map = pd.read_csv(config.MACRO_MAP)

    regime_table["start_date"] = pd.to_datetime(regime_table["start_date"])
    regime_table["end_date"]   = pd.to_datetime(regime_table["end_date"])

    # Map function
    def get_regime(d):
        # Find row where date falls between start and end
        r = regime_table[
            (regime_table["start_date"] <= d) & 
            (regime_table["end_date"] >= d)
        ]
        if not r.empty:
            return int(r["regime_id"].iloc[0])
        return np.nan

    # Apply mapping (Optimized via sort could be faster, but apply is safer for gaps)
    # Using a cached lookup for speed if needed, but simple apply is fine for <1M rows
    df["regime"] = df["DATE1"].apply(get_regime)
    
    # Forward fill recent dates if regime table isn't updated for today
    df["regime"] = df["regime"].ffill()

    # Map to Macro Group
    macro_dict = macro_map.set_index("regime_id")["macro_group"].to_dict()
    df["macro_group"] = df["regime"].map(macro_dict).fillna(-1) # -1 for unknown

    return df

# =========================================================
# 3. ADD FEATURES (Technical Indicators)
# =========================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    print("📊 Generating Technical Features...")

    def compute_rolling(g):
        g = g.sort_values("DATE1")
        # Returns
        g["ret_1"]  = g["CLOSE_PRICE"].pct_change(1)
        g["ret_3"]  = g["CLOSE_PRICE"].pct_change(3)
        g["ret_5"]  = g["CLOSE_PRICE"].pct_change(5)
        g["ret_10"] = g["CLOSE_PRICE"].pct_change(10)
        
        # Volatility
        pct_change = g["CLOSE_PRICE"].pct_change()
        g["vol_5"]  = pct_change.rolling(5).std()
        g["vol_10"] = pct_change.rolling(10).std()
        
        # Range
        g["range"]  = (g["HIGH_PRICE"] - g["LOW_PRICE"]) / g["CLOSE_PRICE"]
        
        # Z-Scores (Volume & Delivery)
        g["vol_z"]  = (
            (g["TTL_TRD_QNTY"] - g["TTL_TRD_QNTY"].rolling(20).mean()) /
            (g["TTL_TRD_QNTY"].rolling(20).std() + 1e-6)
        )
        
        # Handle cases where DELIV_PER might be missing
        if "DELIV_PER" in g.columns:
             g["deliv_z"] = (
                (g["DELIV_PER"] - g["DELIV_PER"].rolling(20).mean()) /
                (g["DELIV_PER"].rolling(20).std() + 1e-6)
            )
        else:
            g["deliv_z"] = 0
            
        return g

    df_feat = df.groupby("SYMBOL", group_keys=False).apply(compute_rolling)
    return df_feat.reset_index(drop=True)

# =========================================================
# MAIN PIPELINE WRAPPER
# =========================================================
def load_and_process_data():
    """
    Full pipeline: Load Master -> Clean -> Regimes -> Features
    Returns: Processed DataFrame
    """
    if not os.path.exists(config.MASTER_CSV):
        raise FileNotFoundError(f"Master CSV not found at {config.MASTER_CSV}")

    df = pd.read_csv(config.MASTER_CSV, low_memory=False)
    df["DATE1"] = pd.to_datetime(df["DATE1"])

    # Execute Pipeline
    df_clean = clean_corporate_events(df)
    df_regime = integrate_regimes(df_clean)
    df_final = add_features(df_regime)

    return df_final

if __name__ == "__main__":
    # Test Run
    data = load_and_process_data()
    print(f"✅ Feature Engineering Complete. Data Shape: {data.shape}")
    print("Columns:", data.columns.tolist())