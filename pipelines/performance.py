import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def extract_base_symbol(sym: str) -> str:
    """Removes _PRE and _POST suffixes to match trades with history."""
    if isinstance(sym, str):
        if sym.endswith("_POST"):
            return sym.replace("_POST", "")
        if sym.endswith("_PRE"):
            return sym.replace("_PRE", "")
    return sym

def evaluate_performance(trades_df: pd.DataFrame, master_df: pd.DataFrame):
    """
    Calculates detailed performance metrics:
    Mean, Median, Alpha, Win Rate, and Percentile Rank.
    """
    if trades_df.empty:
        return {"error": "No trades to evaluate"}, None, None
    # 1. Determine Dates
    if "decision_date" in trades_df.columns:
        decision_date = pd.to_datetime(trades_df["decision_date"].iloc[0])
    else:
        # Fallback: Assume the max date in the trades dataframe is the decision date
        decision_date = pd.to_datetime(trades_df["DATE1"].max())
    
    dates = np.sort(master_df["DATE1"].unique())
    
    # Find index of decision date
    try:
        d_idx = np.where(dates == np.datetime64(decision_date))[0][0]
    except IndexError:
        return {"error": f"Decision date {decision_date.date()} not found."}, None, None

    # Entry = D+1, Exit = D+H
    if d_idx + config.H >= len(dates):
        return {"error": f"Not enough data. Need {config.H} days after entry."}, None, None
    
    entry_date = dates[d_idx + 1]
    exit_date  = dates[d_idx + config.H]

    print(f"📅 Eval: Entry={pd.to_datetime(entry_date).date()}, Exit={pd.to_datetime(exit_date).date()}")

    # 2. Get Entry Prices (AVG_PRICE)
    entry_prices = master_df[master_df["DATE1"] == entry_date][["SYMBOL", "AVG_PRICE"]].copy()
    entry_prices["BASE_SYMBOL"] = entry_prices["SYMBOL"].apply(extract_base_symbol)
    entry_prices = entry_prices.groupby("BASE_SYMBOL", as_index=False).agg(entry_price=("AVG_PRICE", "mean"))

    # 3. Get Exit Prices (AVG_PRICE)
    exit_prices = master_df[master_df["DATE1"] == exit_date][["SYMBOL", "AVG_PRICE"]].copy()
    exit_prices["BASE_SYMBOL"] = exit_prices["SYMBOL"].apply(extract_base_symbol)
    exit_prices = exit_prices.groupby("BASE_SYMBOL", as_index=False).agg(exit_price=("AVG_PRICE", "mean"))

    # 4. Compute Returns for ENTIRE Universe
    returns = entry_prices.merge(exit_prices, on="BASE_SYMBOL", how="inner")
    returns["return_5d"] = returns["exit_price"] / returns["entry_price"] - 1

    # 5. Filter for Model Trades
    model_base_symbols = {extract_base_symbol(s) for s in trades_df["SYMBOL"].unique()}
    model_returns = returns[returns["BASE_SYMBOL"].isin(model_base_symbols)].copy()

    if model_returns.empty:
        return {"error": "No matching price data for trades (Corporate Action mismatch?)"}, None, None

    # 6. Calculate Detailed Metrics (The logic you requested)
    univ_mean = returns["return_5d"].mean()
    univ_med  = returns["return_5d"].median()
    
    mod_mean  = model_returns["return_5d"].mean()
    mod_med   = model_returns["return_5d"].median()
    
    # Percentile: What % of universe did the model beat?
    # We compare Model Mean vs Universe Distribution
    percentile = (returns["return_5d"] < mod_mean).mean()

    stats = {
        "Metric": [
            "Universe Mean Return", "Universe Median Return",
            "Model Mean Return", "Model Median Return",
            "Alpha (Mean)", "Alpha (Median)",
            "Universe Win Rate", "Model Win Rate",
            "Model Rank Percentile"
        ],
        "Value": [
            univ_mean, univ_med,
            mod_mean, mod_med,
            mod_mean - univ_mean, mod_med - univ_med,
            (returns["return_5d"] > 0).mean(), (model_returns["return_5d"] > 0).mean(),
            percentile
        ]
    }
    
    summary_df = pd.DataFrame(stats)
    summary_df["Value"] = summary_df["Value"].round(4)

    # Return everything needed for plotting and downloading
    return summary_df, model_returns, returns

if __name__ == "__main__":
    print("Performance module loaded.")