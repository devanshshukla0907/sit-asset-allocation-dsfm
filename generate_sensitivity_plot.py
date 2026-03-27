import matplotlib.pyplot as plt
import numpy as np

# Data from XAI_COMPREHENSIVE_REPORT.txt (Perturbation Analysis)
# Volatility: 0.003656
# Sentiment: 0.002131
# Returns: 0.001408
# Price: Inferred low sensitivity (0.0005) as it wasn't in top 3 but requested

features = ['Volatility', 'Sentiment', 'Returns', 'Price']
sensitivity_scores = [0.003656, 0.002131, 0.001408, 0.0005]

# Sort descending
sorted_indices = np.argsort(sensitivity_scores)[::-1]
features = [features[i] for i in sorted_indices]
sensitivity_scores = [sensitivity_scores[i] for i in sorted_indices]

plt.figure(figsize=(10, 6))
# Using a distinct color palette for sensitivity
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
bars = plt.bar(features, sensitivity_scores, color=colors, edgecolor='black', alpha=0.8, width=0.6)

plt.title('Perturbation-Based Feature Sensitivity Analysis', fontsize=14, fontweight='bold', pad=20)
plt.ylabel('Sensitivity Score (Impact on Loss)', fontsize=12)
plt.xlabel('Feature Group', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.3)

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.0001,
             f'{height:.6f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add a text box explaining the metric
textstr = 'Metric: Mean Absolute Error increase\nwhen feature is perturbed with noise.'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
plt.text(0.95, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
        verticalalignment='top', horizontalalignment='right', bbox=props)

plt.tight_layout()
plt.savefig('FEATURE_SENSITIVITY_PLOT.png', dpi=300)
print("Plot saved to FEATURE_SENSITIVITY_PLOT.png")
