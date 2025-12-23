import os
import pandas as pd

# =========================================================
# 📂 DIRECTORY PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR       = os.path.join(BASE_DIR, "data")
RAW_DIR        = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR  = os.path.join(DATA_DIR, "processed")
MODELS_DIR     = os.path.join(BASE_DIR, "models")
LOGS_DIR       = os.path.join(DATA_DIR, "logs")
TRADES_DIR     = os.path.join(DATA_DIR, "LIVE_TRADES")

# Ensure directories exist
for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR, LOGS_DIR, TRADES_DIR]:
    os.makedirs(d, exist_ok=True)

# =========================================================
# 📄 FILE PATHS
# =========================================================
# The main master file (accumulated history)
MASTER_CSV = os.path.join(PROCESSED_DIR, "FNO_Master.csv")

# Temporary download file for daily merge
CONSOLIDATED_BHAV = os.path.join(RAW_DIR, "daily_bhavcopy_dump.csv")

# Regime files (You must place these in data/processed/ manually for now)
REGIME_TABLE = os.path.join(PROCESSED_DIR, "regimes_from_breakpoints.csv")
MACRO_MAP    = os.path.join(PROCESSED_DIR, "regime_to_macro_mapping.csv")

# =========================================================
# ⚙️ MODEL & TRADING HYPERPARAMETERS
# =========================================================
H = 5                   # Prediction Horizon (Days)
TOP_K = 5               # Number of stocks to pick
MIN_TRAIN_ROWS = 3000   # Min data required to train a cluster
INITIAL_CAPITAL = 100_000

# Features used for training
FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10",
    "vol_5", "vol_10", "range", "vol_z", "deliv_z"
]

# =========================================================
# 🗓 DATES (Dynamic)
# =========================================================
# In a real run, DECISION_DATE is Today. 
# For your simulation, we can override this in the pipeline.
TODAY = pd.Timestamp.now().normalize()

# NSE Configuration
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/all-reports",
}