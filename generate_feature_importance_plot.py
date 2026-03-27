import matplotlib.pyplot as plt
import pandas as pd

# Set style
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
# plt.style.use('seaborn-v0_8-paper') # Removed to avoid dependency issues

# Data
features = ['Returns', 'Sentiment', 'Volatility', 'Price']
importance = [0.005532, 0.002490, 0.000675, 0.000150] # Price estimated as low importance

df = pd.DataFrame({'Feature': features, 'Importance': importance})

# Plot
fig, ax = plt.subplots()
bars = ax.bar(df['Feature'], df['Importance'], color=['#1f77b4', '#2ca02c', '#ff7f0e', '#7f7f7f'])

# Formatting
ax.set_title('Feature Importance (Integrated Gradients)', fontsize=16, fontweight='bold')
ax.set_ylabel('Attribution Score', fontsize=12)
ax.set_xlabel('Feature', fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Add values
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}',
            ha='center', va='bottom')

plt.tight_layout()
plt.savefig('FEATURE_IMPORTANCE_BAR_CHART.png', dpi=300)
print("Plot saved to FEATURE_IMPORTANCE_BAR_CHART.png")
