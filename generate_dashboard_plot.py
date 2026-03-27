import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.rcParams['figure.figsize'] = (20, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.style.use('ggplot')

# Define Data
data = {
    'Model': [],
    'Sharpe': [],
    'MaxDrawdown': [],
    'AnnualReturn': [],
    'AnnualVol': []
}

files = {
    'Baseline (CVaR)': 'results/dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deExp_tp1.3_cb0.0_0_test_metrics.csv',
    'Sharpe Loss': 'research_sharpe_loss/results/SHARPE_dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deSharpeExp_tp1.3_cb0.0_0_test_metrics.csv',
    'VIX Sentiment': 'research_multimodal_sentiment/results/REAL_VIX_dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deSharpeExp_tp1.3_cb0.0_0_test_metrics.csv',
    'News Sentiment': 'research_multimodal_sentiment/results/REAL_NEWS_dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deSharpeExp_tp1.3_cb0.0_0_test_metrics.csv',
    'Combined SIT-S': 'research_multimodal_sentiment/results/REAL_COMBINED_dp50_Signature_FULL_dp50_sl60_pl20_dm8_nh8_nl2_si2_sc1_hc64_mp5_ff8_deSharpeExp_tp1.3_cb0.0_0_test_metrics.csv'
}

for name, path in files.items():
    try:
        df = pd.read_csv(path)
        metrics = df.iloc[0]
        data['Model'].append(name)
        data['Sharpe'].append(metrics['Sharpe'])
        data['MaxDrawdown'].append(-metrics['MaxDrawdown']) # Make negative
        data['AnnualReturn'].append(metrics['AnnualReturn'])
        data['AnnualVol'].append(metrics['AnnualVol'])
    except Exception as e:
        print(f"Error loading {name}: {e}")

df_res = pd.DataFrame(data)

# Colors
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# Create Dashboard
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# 1. Sharpe Ratio Bar Chart
bars1 = axes[0].bar(df_res['Model'], df_res['Sharpe'], color=colors)
axes[0].set_title('Risk-Adjusted Return (Sharpe Ratio)')
axes[0].set_ylabel('Sharpe Ratio')
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)
# Add values on top
for bar in bars1:
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}',
            ha='center', va='bottom')

# 2. Max Drawdown Bar Chart
bars2 = axes[1].bar(df_res['Model'], df_res['MaxDrawdown'], color=colors)
axes[1].set_title('Maximum Drawdown (Risk)')
axes[1].set_ylabel('Drawdown (%)')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(axis='y', linestyle='--', alpha=0.5)
# Add values on bottom
for bar in bars2:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1%}',
            ha='center', va='top')

# 3. Return vs Volatility Scatter
for i, row in df_res.iterrows():
    axes[2].scatter(row['AnnualVol'], row['AnnualReturn'], s=200, color=colors[i], label=row['Model'])
    axes[2].text(row['AnnualVol']+0.001, row['AnnualReturn'], 
                 row['Model'], fontsize=10, fontweight='bold')

axes[2].set_title('Efficiency Frontier (Return vs Risk)')
axes[2].set_xlabel('Annualized Volatility')
axes[2].set_ylabel('Annualized Return')
axes[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('PERFORMANCE_DASHBOARD.png', dpi=300)
print("Dashboard saved to PERFORMANCE_DASHBOARD.png")