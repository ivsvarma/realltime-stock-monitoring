import streamlit as st
import pandas as pd
import os
import joblib
import plotly.express as px
from datetime import datetime, timedelta
import shutil  # <--- Add this

# Import Pipelines
import config
from pipelines import bhavcopy, append_fno, features, models, performance

# =========================================================
# ⚙️ APP CONFIG
# =========================================================
st.set_page_config(
    page_title="Quant Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
    }
    </style>
    """, unsafe_allow_html=True)

# =========================================================
# 📦 DATA LOADING (CACHED)
# =========================================================
@st.cache_data(ttl=3600)  # Cache for 1 hour or until manual clear
def load_master_data():
    if not os.path.exists(config.MASTER_CSV):
        return None
    df = pd.read_csv(config.MASTER_CSV, low_memory=False)
    df["DATE1"] = pd.to_datetime(df["DATE1"])
    return df

@st.cache_data(ttl=3600)
def get_processed_features():
    """
    Loads master and runs feature engineering.
    Cached to avoid re-calculating on every click.
    """
    if not os.path.exists(config.MASTER_CSV):
        return None
    # We use the pipeline function
    return features.load_and_process_data()

# =========================================================
# 🖥️ SIDEBAR & NAVIGATION
# =========================================================
st.sidebar.title("🚀 Quant Monitor")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio("Navigation", [
    "📊 Dashboard",
    "📥 Data Pipeline",
    "🧠 Model Training",
    "⚡ Live Signals",
    "🧪 Performance Lab"
])

st.sidebar.markdown("---")
st.sidebar.info(f"📅 **Config Date:** {datetime.now().strftime('%Y-%m-%d')}")

# =========================================================
# 1. DASHBOARD
# =========================================================
if app_mode == "📊 Dashboard":
    st.title("System Status")
    
    col1, col2, col3 = st.columns(3)
    
    # Check Master Data
    df = load_master_data()
    if df is not None:
        last_date = df["DATE1"].max().date()
        rows = len(df)
        col1.metric("Data Status", "Active", f"Last: {last_date}")
        col1.caption(f"Rows: {rows:,}")
    else:
        col1.metric("Data Status", "Missing", delta_color="inverse")

    # Check Models
    model_count = len([f for f in os.listdir(config.MODELS_DIR) if f.endswith(".joblib")])
    if model_count > 0:
        col2.metric("Models Trained", f"{model_count} Clusters", "Ready")
    else:
        col2.metric("Models Trained", "0", "Needs Training", delta_color="inverse")

    # Check Regimes
    if os.path.exists(config.REGIME_TABLE):
        col3.metric("Regime System", "Active")
    else:
        col3.metric("Regime System", "Offline", "Files Missing", delta_color="inverse")

    st.markdown("### 📉 Recent Market Snapshot")
    if df is not None:
        # Show simple chart of Nifty (or first symbol)
        latest_sym = df["SYMBOL"].iloc[0]
        subset = df[df["SYMBOL"] == latest_sym].tail(100)
        fig = px.line(subset, x="DATE1", y="CLOSE_PRICE", title=f"{latest_sym} Price History")
        st.plotly_chart(fig, use_container_width=True)

# =========================================================
# 2. DATA MANAGEMENT (UPDATED)
# =========================================================
elif app_mode == "📥 Data Pipeline":
    st.title("Data Management Center")
    
    tab1, tab2 = st.tabs(["⬇️ Download & Update", "✂️ Rollback / Truncate"])

    # --- TAB 1: ADD DATA ---
    with tab1:
        st.subheader("Fetch New Data")
        st.info("Download data from NSE and append it to your history.")
        
        c1, c2 = st.columns(2)
        start_d = c1.date_input("Start Date", datetime.now() - timedelta(days=1))
        end_d = c2.date_input("End Date", datetime.now())

        if st.button("🚀 Run Update Pipeline"):
            status_box = st.empty()
            status_box.info("Downloading from NSE...")
            
            success = bhavcopy.download_bhavcopy(
                start_d.strftime("%d-%b-%Y"), 
                end_d.strftime("%d-%b-%Y")
            )
            
            if success:
                status_box.info("Appending to Master DB...")
                append_fno.append_new_data()
                
                # Clear Cache
                load_master_data.clear()
                get_processed_features.clear()
                
                status_box.success("✅ Data Pipeline Completed Successfully!")
            else:
                status_box.error("❌ Download failed or no data found.")

    # --- TAB 2: REMOVE DATA (TIME MACHINE) ---
    with tab2:
        st.subheader("⏳ Time Machine (Truncate Data)")
        st.warning("⚠️ DANGER ZONE: This will DELETE all data after the date you select. Use this to simulate 'being in the past' for model training.")
        
        master_df = load_master_data()
        if master_df is not None:
            max_date = master_df["DATE1"].max().date()
            st.write(f"Current Data Ends On: **{max_date}**")
            
            cutoff_date = st.date_input("Cutoff Date (Keep data UP TO this day)", value=max_date)
            
            if st.button("✂️ Truncate Data Now"):
                if cutoff_date >= max_date:
                    st.error("Cutoff date must be in the past.")
                else:
                    # 1. Create Backup
                    backup_path = config.MASTER_CSV + ".backup"
                    shutil.copy(config.MASTER_CSV, backup_path)
                    
                    # 2. Filter
                    df_filtered = master_df[master_df["DATE1"] <= pd.Timestamp(cutoff_date)].copy()
                    rows_removed = len(master_df) - len(df_filtered)
                    
                    # 3. Save
                    df_filtered.to_csv(config.MASTER_CSV, index=False)
                    
                    # 4. Clear Cache
                    load_master_data.clear()
                    get_processed_features.clear()
                    
                    st.success(f"✅ Success! Removed {rows_removed} rows.")
                    st.success(f"📉 Data now ends on {cutoff_date}. You can now go to 'Model Training'!")
                    st.info(f"📦 A backup was saved to: {backup_path}")

# =========================================================
# 3. MODEL TRAINING
# =========================================================
elif app_mode == "🧠 Model Training":
    st.title("Model Training Studio")
    
    st.warning("⚠️ Training trains on the ENTIRE history available. This can take a few minutes.")
    
    if st.button("🏋️ Train New Models"):
        status_box = st.empty()
        status_box.info("Step 1: generating features (this is heavy)...")
        
        try:
            # 1. Generate Features
            df_feat = features.load_and_process_data()
            
            # 2. Train
            status_box.info("Step 2: Training XGBoost Clusters...")
            models.train_models(df_feat)
            
            status_box.success("✅ Models trained and saved to /models folder!")
            
        except Exception as e:
            status_box.error(f"Error during training: {str(e)}")

# =========================================================
# 4. LIVE SIGNALS
# =========================================================
elif app_mode == "⚡ Live Signals":
    st.title("Live Trade Generation")
    
    # Date Selector (Default Today)
    decision_date = st.date_input("Decision Date", datetime.now())
    
    if st.button("🔮 Generate Signals"):
        with st.spinner("Processing Market Data..."):
            # 1. Get Feature Rich Data
            df_feat = get_processed_features()
            
            if df_feat is None:
                st.error("Master Data not found.")
            else:
                # 2. Generate Signals
                trades = models.generate_signals(df_feat, decision_date=pd.Timestamp(decision_date))
                
                if not trades.empty:
                    st.success(f"Generated {len(trades)} Signals for {decision_date}")
                    
                    # Formatting
                    display_df = trades.copy()
                    display_df["close_price"] = display_df["CLOSE_PRICE"].map("{:.2f}".format)
                    display_df["pred_return"] = (display_df["pred"] * 100).map("{:.2f}%".format)
                    display_df["weight"] = (display_df["weight"] * 100).map("{:.1f}%".format)
                    
                    st.dataframe(
                        display_df[["SYMBOL", "strategy_cluster", "close_price", "pred_return", "weight"]],
                        use_container_width=True
                    )
                    
                    # Download
                    csv = display_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download CSV",
                        csv,
                        f"TRADES_{decision_date}.csv",
                        "text/csv"
                    )
                else:
                    st.warning("No trades generated. (Is the market closed? Or missing data for this date?)")

# =========================================================
# 5. PERFORMANCE LAB (UPDATED)
# =========================================================
elif app_mode == "🧪 Performance Lab":
    st.title("Backtest / Validation")
    st.markdown("Pick a **past date**. We will pretend we are there, generate signals, and check if they made money.")

    master_df = load_master_data()
    if master_df is not None:
        min_date = master_df["DATE1"].min()
        max_date = master_df["DATE1"].max() - timedelta(days=10)
        
        sim_date = st.slider(
            "Select Historical Decision Date",
            min_value=min_date.to_pydatetime(),
            max_value=max_date.to_pydatetime(),
            value=min_date.to_pydatetime(),
            format="YYYY-MM-DD"
        )
        
        if st.button("🧪 Run Backtest Simulation"):
            df_feat = get_processed_features()
            
            st.info(f"Generating signals for {sim_date.date()}...")
            trades = models.generate_signals(df_feat, decision_date=pd.Timestamp(sim_date))
            
            if not trades.empty:
                st.info("Calculating realized returns (Entry vs Exit)...")
                
                # Get Extended Metrics
                summary_df, model_res, univ_res = performance.evaluate_performance(trades, df_feat)
                
                if isinstance(summary_df, dict) and "error" in summary_df:
                    st.error(summary_df["error"])
                else:
                    # 1. DISPLAY METRICS
                    st.markdown("### 🏆 Performance Summary")
                    
                    # Create 3 columns for key stats
                    c1, c2, c3 = st.columns(3)
                    
                    # Extract values for display
                    vals = summary_df.set_index("Metric")["Value"]
                    
                    c1.metric("Model Mean Return", f"{vals['Model Mean Return']:.2%}")
                    c1.metric("Universe Mean", f"{vals['Universe Mean Return']:.2%}")
                    
                    c2.metric("Alpha (Mean)", f"{vals['Alpha (Mean)']:.2%}", delta_color="normal")
                    c2.metric("Model Win Rate", f"{vals['Model Win Rate']:.0%}")
                    
                    c3.metric("Rank Percentile", f"{vals['Model Rank Percentile']:.0%}", 
                              help="Better than X% of the market")
                    c3.metric("Alpha (Median)", f"{vals['Alpha (Median)']:.2%}")

                    # 2. HISTOGRAM (Universe vs Model)
                    st.markdown("### 📊 Distribution of Returns")
                    
                    import plotly.figure_factory as ff
                    import plotly.graph_objects as go

                    # Create Histogram
                    hist_data = [univ_res["return_5d"].dropna()]
                    group_labels = ['Universe Returns']
                    
                    fig = ff.create_distplot(hist_data, group_labels, bin_size=0.005, show_rug=False, show_curve=False)
                    
                    # Add Model Mean Line
                    model_mean = vals['Model Mean Return']
                    fig.add_vline(x=model_mean, line_width=3, line_dash="dash", line_color="red", annotation_text="Model Mean")
                    
                    fig.update_layout(title_text="5-Day Return Distribution", showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                    # 3. DOWNLOADS
                    st.markdown("### 📥 Reports")
                    d1, d2 = st.columns(2)
                    
                    # CSV 1: Summary Stats
                    csv_sum = summary_df.to_csv(index=False).encode('utf-8')
                    d1.download_button(
                        "⬇️ Download Weekly Alpha Check",
                        csv_sum,
                        f"weekly_alpha_check_{sim_date.date()}.csv",
                        "text/csv"
                    )
                    
                    # CSV 2: Stock Level Returns
                    csv_det = model_res.to_csv(index=False).encode('utf-8')
                    d2.download_button(
                        "⬇️ Download Model Stock Returns",
                        csv_det,
                        f"model_stock_returns_{sim_date.date()}.csv",
                        "text/csv"
                    )
                    
                    st.markdown("### 📝 Detailed Trade List")
                    st.dataframe(model_res)
                    
            else:
                st.warning("No valid trades found for this date.")