
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# Set style
# plt.style.use('seaborn-v0_8-paper') # Removed seaborn dependency
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 12

# File Paths
baseline_path = "results/dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deExp_tp1.3_cb0.0_0_test_positions.csv"
sits_path = "research_multimodal_sentiment/results/REAL_COMBINED_dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deSharpeExp_tp1.3_cb0.0_0_test_positions.csv"
vix_path = "asset_data/sentiment_signals_VIX.csv"

def load_and_normalize(path, name):
    try:
        df = pd.read_csv(path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        # Normalize to start at 1.0
        start_val = df['CumulativeCapital'].iloc[0]
        df['NormalizedWealth'] = df['CumulativeCapital'] / start_val
        return df[['NormalizedWealth']]
    except Exception as e:
        print(f"Error loading {name}: {e}")
        return None

# Load Data
df_base = load_and_normalize(baseline_path, "Baseline")
df_sits = load_and_normalize(sits_path, "SIT-S")

if df_base is None or df_sits is None:
    print("Failed to load data. Exiting.")
    exit()

# Align Dates (Inner Join to ensure same period)
df_combined = df_sits.join(df_base, lsuffix='_SITS', rsuffix='_Base', how='inner')

import numpy as np

# Load VIX for shading (Alternative: Calculate Realized Volatility from Baseline)
# Since raw VIX is not easily available, we calculate realized volatility of the Baseline portfolio
df_base_returns = df_combined['NormalizedWealth_Base'].pct_change()
rolling_vol = df_base_returns.rolling(window=21).std() * np.sqrt(252)

# Identify high volatility regimes (Annualized Vol > 30%)
is_high_vol = rolling_vol > 0.30
high_vol_days = is_high_vol[is_high_vol].index

# Plot
fig, ax = plt.subplots()

# Plot Lines
ax.plot(df_combined.index, df_combined['NormalizedWealth_SITS'], 
        color='green', linewidth=2.5, label='SIT-S (Sentiment-Enhanced)')
ax.plot(df_combined.index, df_combined['NormalizedWealth_Base'], 
        color='blue', linewidth=2.0, linestyle='--', label='Baseline Transformer')

# Shade Volatility Regimes
if len(high_vol_days) > 0:
    # Find continuous regions
    regions = []
    in_region = False
    start_date = None
    
    for date, val in is_high_vol.items():
        if val and not in_region:
            in_region = True
            start_date = date
        elif not val and in_region:
            in_region = False
            regions.append((start_date, date))
    
    if in_region:
        regions.append((start_date, df_combined.index[-1]))
        
    # Add label only once
    added_label = False
    for start, end in regions:
        label = 'High Volatility Regime (>30%)' if not added_label else None
        ax.axvspan(start, end, color='grey', alpha=0.2, label=label)
        added_label = True

# Formatting
ax.set_title('Cumulative Wealth Comparison: SIT-S vs Baseline', fontsize=16, fontweight='bold')
ax.set_ylabel('Normalized Wealth ($)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.legend(loc='upper left', frameon=True, framealpha=0.9)
ax.grid(True, linestyle=':', alpha=0.6)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)

# Save
output_path = "SIT_vs_BASELINE_COMPARISON.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300)
print(f"Plot saved to {output_path}")
