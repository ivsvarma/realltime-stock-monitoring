import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# =========================================================
# TRAIN MODELS
# =========================================================
def train_models(df: pd.DataFrame):
    """
    Trains one XGBoost model per Macro Group found in the data.
    Saves models to config.MODELS_DIR
    """
    print("🧠 Starting Model Training...")
    
    # Create Target: Forward Return (H days)
    # We group by SYMBOL to ensure shift stays within stock
    df = df.sort_values(["SYMBOL", "DATE1"])
    df["target"] = df.groupby("SYMBOL")["CLOSE_PRICE"].shift(-config.H) / df["CLOSE_PRICE"] - 1

    # Drop NaNs created by shifting/rolling
    train_data = df.dropna(subset=config.FEATURES + ["target", "macro_group"]).copy()

    unique_macros = train_data["macro_group"].unique()
    
    for m in sorted(unique_macros):
        # Filter data for this regime
        subset = train_data[train_data["macro_group"] == m]
        
        if len(subset) < config.MIN_TRAIN_ROWS:
            print(f"⚠️ Skipping Macro Group {m}: Not enough data ({len(subset)} rows)")
            continue

        print(f"🏋️ Training Model for Macro {m} ({len(subset)} rows)...")

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1
        )

        model.fit(subset[config.FEATURES], subset["target"])
        
        save_path = os.path.join(config.MODELS_DIR, f"macro_{float(m)}.joblib")
        joblib.dump(model, save_path)
        print(f"✅ Saved: {save_path}")

# =========================================================
# LIVE PREDICTION & SELECTION
# =========================================================
def generate_signals(df: pd.DataFrame, decision_date=None):
    """
    1. Filter data for the Decision Date.
    2. Load ALL trained models.
    3. Run Champion-Challenger (Cluster Selection).
    4. Return Top K trades.
    """
    if decision_date is None:
        decision_date = df["DATE1"].max()

    print(f"🔮 Generating Signals for Decision Date: {decision_date.date()}")

    # Get the slice of data for the decision day
    snap = df[df["DATE1"] == pd.Timestamp(decision_date)].copy()
    
    # Ensure features exist and handle NaNs
    snap = snap.dropna(subset=config.FEATURES)
    
    if snap.empty:
        print(f"❌ No valid data found for date {decision_date}")
        return pd.DataFrame()

    # Load Models
    models = {}
    model_files = [f for f in os.listdir(config.MODELS_DIR) if f.endswith(".joblib")]
    
    if not model_files:
        print("❌ No trained models found! Please run training first.")
        return pd.DataFrame()

    for f in model_files:
        try:
            m_id = float(f.replace("macro_", "").replace(".joblib", ""))
            models[m_id] = joblib.load(os.path.join(config.MODELS_DIR, f))
        except:
            continue

    # -----------------------------------------------------
    # CHAMPION - CHALLENGER SELECTION
    # -----------------------------------------------------
    cluster_scores = {} # Average predicted return of Top K
    cluster_topk = {}   # The actual dataframe of picks

    for m_id, model in models.items():
        tmp = snap.copy()
        tmp["pred"] = model.predict(tmp[config.FEATURES])

        # Pick Top K for this model
        topk = tmp.sort_values(["pred", "SYMBOL"], ascending=[False, True]).head(config.TOP_K)
        
        if len(topk) < config.TOP_K:
            continue # Skip if not enough stocks

        avg_pred = topk["pred"].mean()
        
        cluster_scores[m_id] = avg_pred
        cluster_topk[m_id]   = topk

    if not cluster_scores:
        print("❌ No valid clusters found.")
        return pd.DataFrame()

    # Identify Champion (Highest Average Predicted Return)
    champion_id = max(cluster_scores, key=cluster_scores.get)
    print(f"🏆 Champion Model: Macro {champion_id} (Score: {cluster_scores[champion_id]:.4f})")

    # Final Trades
    final_trades = cluster_topk[champion_id].copy()
    
    # Metadata
    final_trades["strategy_cluster"] = champion_id
    final_trades["decision_date"] = decision_date
    final_trades["weight"] = 1.0 / config.TOP_K
    
    # Reorder for readability
    cols = ["SYMBOL", "DATE1", "CLOSE_PRICE", "pred", "weight", "strategy_cluster" , "decision_date"]
    cols = [c for c in cols if c in final_trades.columns]
    final_trades = final_trades[cols]
    return final_trades

if __name__ == "__main__":
    # Test Import
    print("Models module loaded.")