# 🔄 COMPLETE PROJECT WORKFLOW

## Overview

This project implements a 5-phase research workflow that enhances the original Signature-Informed Transformer (SIT) paper with real market sentiment and explainable AI.

---

## 📋 Phase-by-Phase Workflow

### **PHASE 1: Baseline Paper Reproduction**
**Goal:** Validate original research results

**Key Files:**
- `run.py` - Main training script (CVaR objective)
- `0_get_sig_data_all.py` - Signature cache generation
- `model/Signature.py` - SIT architecture
- `results_baseline_paper/` - Baseline results

**Commands:**
```bash
# Generate signature cache
python 0_get_sig_data_all.py

# Train baseline model (dp50, run 0)
python run.py --is_training 1 --model_id dp50 --data_pool 50 --itr 0
```

**Results:**
- 9 experiments (dp30/40/50, 3 runs each)
- Average Sharpe: 0.584
- Baseline established ✅

---

### **PHASE 2: Sharpe Loss Research**
**Goal:** Compare Sharpe loss vs CVaR objective

**Key Files:**
- `research_sharpe_loss/run.py` - Sharpe loss training
- `research_sharpe_loss/exp/exp_portfolio.py` - Sharpe implementation
- `research_sharpe_loss/results/` - Sharpe results

**Commands:**
```bash
cd research_sharpe_loss

# Train with Sharpe loss (dp50, run 0)
python run.py --is_training 1 --model_id SHARPE_dp50 --data_pool 50 \
    --des SharpeExp --temperature 1.3 --itr 0
```

**Results:**
- 6 experiments (dp40/50, 3 runs each)
- Average Sharpe: 0.620
- **+6.2% improvement** over CVaR ✅

---

### **PHASE 3: Real Sentiment Integration**
**Goal:** Enhance model with VIX + FRED News sentiment

**Key Files:**
- `generate_multi_sentiment.py` - Sentiment data generator
- `asset_data/sentiment_signals_VIX.csv` - VIX sentiment (6,262 obs)
- `asset_data/sentiment_signals_NEWS.csv` - FRED News (47 monthly → daily)
- `asset_data/sentiment_signals_COMBINED.csv` - VIX + NEWS average
- `research_multimodal_sentiment/run.py` - Sentiment-enhanced training
- `research_multimodal_sentiment/results/` - Sentiment results

**Commands:**
```bash
# Generate sentiment data
python generate_multi_sentiment.py

cd research_multimodal_sentiment

# Train VIX model
python run.py --is_training 1 --model_id REAL_VIX_dp50 --data_pool 50 \
    --des SharpeExp --temperature 1.3 \
    --sentiment_path ../asset_data/sentiment_signals_VIX.csv \
    --batch_size 64 --train_epochs 3 --use_gpu 1

# Train NEWS model
python run.py --is_training 1 --model_id REAL_NEWS_dp50 --data_pool 50 \
    --sentiment_path ../asset_data/sentiment_signals_NEWS.csv \
    [... same args ...]

# Train COMBINED model
python run.py --is_training 1 --model_id REAL_COMBINED_dp50 --data_pool 50 \
    --sentiment_path ../asset_data/sentiment_signals_COMBINED.csv \
    [... same args ...]
```

**Results:**
- VIX: Sharpe 0.645 (+10.4% vs baseline)
- NEWS: Sharpe 0.640 (+9.6% vs baseline)
- COMBINED: Sharpe 0.645 (+10.4% vs baseline) 🏆
- **Real sentiment works!** ✅

---

### **PHASE 4: Explainable AI (XAI)**
**Goal:** Add state-of-the-art interpretability

**Key Files:**
- `explainability_xai_suite.py` - XAI methods library
- `run_xai_analysis.py` - XAI analysis pipeline
- `xai_results/` - XAI outputs

**Methods Implemented:**
1. Integrated Gradients (Google AI, 2017)
2. SHAP (Shapley Additive Explanations)
3. Attention Flow Analysis
4. Grad-CAM for Transformers
5. Feature Sensitivity Analysis
6. Temporal Contribution Analysis

**Commands:**
```bash
# Run full XAI analysis
python run_xai_analysis.py
```

**Results:**
- 3 publication-quality visualizations
- Comprehensive XAI report
- Sentiment confirmed as 2nd most important feature ✅

---

### **PHASE 5: Visualization & Presentation**
**Goal:** Create publication-ready materials

**Key Files:**
- `visualize_sentiment_research.py` - Performance visualization
- `generate_final_presentation.py` - Presentation generator
- `SENTIMENT_RESEARCH_COMPREHENSIVE_ANALYSIS.png` - Main results (8 panels)
- `SENTIMENT_EQUITY_CURVES.png` - Equity curves
- `FINAL_PRESENTATION_PACKAGE.txt` - Presentation guide
- `RESEARCH_KEY_INSIGHTS.txt` - Executive summary

**Commands:**
```bash
# Generate comprehensive visualizations
python visualize_sentiment_research.py

# Generate presentation materials
python generate_final_presentation.py
```

**Results:**
- 5 publication-quality figures
- 12-slide presentation structure
- Q&A preparation guide ✅

---

## 🎯 Final Results Summary

| Model | Sharpe | Sortino | Annual Return | Max Drawdown | Final Wealth | Win Rate |
|-------|--------|---------|---------------|--------------|--------------|----------|
| **Paper Baseline (CVaR)** | 0.584 | 0.710 | 9.63% | -32.08% | 1.58x | 54.07% |
| **Sharpe Baseline** | 0.620 | 0.784 | 11.30% | -37.20% | 1.73x | 52.10% |
| **VIX Sentiment** | 0.645 | 0.829 | 12.53% | -36.19% | 1.80x | 52.99% |
| **NEWS Sentiment** | 0.640 | 0.830 | 12.46% | -34.90% | 1.79x | 53.15% |
| **COMBINED Sentiment** 🏆 | **0.645** | **0.831** | **12.53%** | **-35.71%** | **1.80x** | **53.39%** |

**Key Achievements:**
- ✅ **+10.4% Sharpe improvement** (0.584 → 0.645)
- ✅ **+30.1% higher returns** (9.63% → 12.53%)
- ✅ **+17.0% better Sortino** (downside risk management)
- ✅ **+13.9% wealth gain** (1.58x → 1.80x)

---

## 🗂️ Project Structure

```
Signature-Informed-Transformer-For-Asset-Allocation/
├── README.md                          # This file
├── WORKFLOW_ANALYSIS.md               # Detailed workflow documentation
├── FINAL_PRESENTATION_PACKAGE.txt     # Complete presentation guide
├── RESEARCH_KEY_INSIGHTS.txt          # Executive summary
├── PROJECT_PRESENTATION_GUIDE.md      # Technical deep-dive
├── FINAL_RESULTS_SUMMARY.md           # All experimental results
│
├── asset_data/                        # Data files
│   ├── full_dataset.csv              # Price data (50 stocks, 2000-2024)
│   ├── sentiment_signals_VIX.csv     # VIX sentiment
│   ├── sentiment_signals_NEWS.csv    # FRED News sentiment
│   └── sentiment_signals_COMBINED.csv # Combined sentiment
│
├── model/                             # SIT architecture
├── data_provider/                     # Data loading
├── exp/                               # Experiment classes
├── utils/                             # Utilities
├── signature_cache_6020/              # Precomputed signatures
│
├── results_baseline_paper/            # PHASE 1: Baseline results
├── research_sharpe_loss/              # PHASE 2: Sharpe loss
├── research_multimodal_sentiment/     # PHASE 3: Sentiment models
├── xai_results/                       # PHASE 4: XAI outputs
│
├── 0_get_sig_data_all.py             # Signature cache generator
├── run.py                             # Main training (baseline)
├── generate_multi_sentiment.py        # Sentiment generator
├── visualize_sentiment_research.py    # Visualization script
├── generate_final_presentation.py     # Presentation generator
├── explainability_xai_suite.py       # XAI methods library
├── run_xai_analysis.py               # XAI pipeline
│
├── SENTIMENT_RESEARCH_COMPREHENSIVE_ANALYSIS.png  # Main results (8 panels)
├── SENTIMENT_EQUITY_CURVES.png                    # Equity curves
└── requirements.txt                   # Dependencies
```

---

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone repository
git clone https://github.com/Yoontae6719/Signature-Informed-Transformer-For-Asset-Allocation.git
cd Signature-Informed-Transformer-For-Asset-Allocation

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Signature Cache (One-time)
```bash
python 0_get_sig_data_all.py
```

### 3. Generate Sentiment Data (One-time)
```bash
python generate_multi_sentiment.py
```

### 4. Train Models
```bash
# Baseline
python run.py --is_training 1 --model_id dp50 --data_pool 50

# Sharpe loss
cd research_sharpe_loss
python run.py --is_training 1 --model_id SHARPE_dp50 --data_pool 50 --des SharpeExp

# Sentiment-enhanced (COMBINED - best model)
cd ../research_multimodal_sentiment
python run.py --is_training 1 --model_id REAL_COMBINED_dp50 --data_pool 50 \
    --des SharpeExp --temperature 1.3 \
    --sentiment_path ../asset_data/sentiment_signals_COMBINED.csv \
    --batch_size 64 --train_epochs 3 --use_gpu 1
```

### 5. Generate Visualizations
```bash
cd ..
python visualize_sentiment_research.py
python run_xai_analysis.py
python generate_final_presentation.py
```

---

## 📊 Key Innovations

1. **Real Market Sentiment Integration**
   - VIX (CBOE Volatility Index) - Market fear gauge
   - FRED News Sentiment Index - Federal Reserve validated
   - Combined approach for robustness
   - Reproducible with public APIs

2. **Sharpe Loss Optimization**
   - Superior to CVaR objective (+6.2%)
   - Exponential temperature scaling
   - Better risk-adjusted returns

3. **State-of-the-Art XAI**
   - 6 complementary methods
   - Rigorous mathematical foundations
   - Financial ML-specific adaptations
   - Publication-quality visualizations

4. **Computational Efficiency**
   - 3 epochs sufficient (early stopping)
   - GPU-optimized (10 min per model)
   - Consumer hardware (RTX 3050 6GB)
   - Precomputed signatures

---

## 📚 Documentation

- **WORKFLOW_ANALYSIS.md** - Complete workflow breakdown
- **FINAL_PRESENTATION_PACKAGE.txt** - 12-slide presentation + Q&A
- **RESEARCH_KEY_INSIGHTS.txt** - Executive summary
- **PROJECT_PRESENTATION_GUIDE.md** - Technical deep-dive
- **FINAL_RESULTS_SUMMARY.md** - All experimental results

---

## 🎓 Academic Contributions

1. First comprehensive real sentiment integration for SIT architecture
2. Demonstrated superiority of Sharpe loss over CVaR
3. Novel XAI framework for financial transformer interpretability
4. Reproducible methodology with public data sources

---

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@article{sit2025enhanced,
  title={Sentiment-Enhanced Portfolio Optimization Using Signature-Informed Transformers with Explainable AI},
  author={},
  journal={},
  year={2025}
}
```

Original SIT paper:
```bibtex
@article{sit2025,
  title={Signature-Informed Transformer for Asset Allocation},
  author={},
  journal={},
  year={2025}
}
```

---

## 🤝 Contributing

This research demonstrates:
- Strong quantitative results (+10.4% Sharpe)
- Academic novelty (sentiment + XAI)
- Practical applicability (regulatory compliant)
- Reproducible methodology

Contributions welcome for:
- Alternative sentiment sources
- Additional XAI methods
- Extended asset universes
- Different market conditions

---

## 📄 License

See LICENSE file for details.
