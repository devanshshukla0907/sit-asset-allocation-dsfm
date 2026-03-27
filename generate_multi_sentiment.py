"""
Generate Multi-Source Real Sentiment Signals
1. VIX (Market Fear Index)
2. FRED News Sentiment Index  
3. Combined (VIX + NEWS)

Usage:
    python generate_multi_sentiment.py --fred_api_key YOUR_KEY
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

# Suppress warnings
warnings.filterwarnings('ignore')

# Check dependencies
try:
    import yfinance as yf
    _HAS_YFINANCE = True
except ImportError:
    _HAS_YFINANCE = False
    print("[WARN] yfinance not installed. Run: pip install yfinance")

try:
    from fredapi import Fred
    _HAS_FREDAPI = True
except ImportError:
    _HAS_FREDAPI = False
    print("[WARN] fredapi not installed. Run: pip install fredapi")


def download_vix_data(start_date='2000-01-01', end_date='2024-11-21'):
    """
    Download VIX (CBOE Volatility Index) from Yahoo Finance
    VIX = Market fear gauge (higher = more fear)
    """
    if not _HAS_YFINANCE:
        raise ImportError("yfinance required. Install: pip install yfinance")
    
    print("\n[VIX] Downloading VIX data from Yahoo Finance...")
    print(f"  Period: {start_date} to {end_date}")
    
    vix = yf.download('^VIX', start=start_date, end=end_date, progress=False)
    
    # Handle multi-index columns if present
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = [col[0] if isinstance(col, tuple) else col for col in vix.columns]
    
    # Reset index and create DataFrame
    vix_df = pd.DataFrame({
        'Date': vix.index.astype(str),
        'VIX': vix['Close'].values.flatten()
    })
    
    print(f"[VIX] Downloaded {len(vix_df)} daily values")
    print(f"  VIX range: [{vix_df['VIX'].min():.2f}, {vix_df['VIX'].max():.2f}]")
    print(f"  VIX mean: {vix_df['VIX'].mean():.2f}")
    
    return vix_df


def vix_to_sentiment(vix_df):
    """
    Convert VIX to sentiment score
    Logic: High VIX (fear) = Negative sentiment
           Low VIX (calm) = Positive sentiment
    
    Normalization: sentiment = -1 * (VIX - mean) / std
    Clip to [-1, 1] range
    """
    print("\n[VIX] Converting to sentiment...")
    
    vix_values = vix_df['VIX'].values
    
    # Normalize: z-score then invert (high VIX = negative sentiment)
    mean_vix = vix_values.mean()
    std_vix = vix_values.std()
    
    sentiment = -1 * (vix_values - mean_vix) / std_vix
    
    # Clip to [-1, 1]
    sentiment = np.clip(sentiment, -1, 1)
    
    vix_df['Sentiment'] = sentiment
    
    print(f"[VIX] Sentiment range: [{sentiment.min():.3f}, {sentiment.max():.3f}]")
    print(f"  Mean sentiment: {sentiment.mean():.3f}")
    
    return vix_df[['Date', 'Sentiment']]


def download_fred_news_sentiment(api_key, start_date='2000-01-01', end_date='2024-11-21'):
    """
    Download FRED News Sentiment Index
    Series: STLENI (St. Louis Fed News Economic Index)
    """
    if not _HAS_FREDAPI:
        raise ImportError("fredapi required. Install: pip install fredapi")
    
    print("\n[FRED] Downloading News Sentiment Index...")
    print(f"  Series: STLENI (St. Louis Fed News Sentiment)")
    print(f"  Period: {start_date} to {end_date}")
    
    fred = Fred(api_key=api_key)
    
    try:
        # Download STLENI series
        news_data = fred.get_series('STLENI', observation_start=start_date, observation_end=end_date)
        
        news_df = pd.DataFrame({
            'Date': news_data.index.strftime('%Y-%m-%d'),
            'NewsIndex': news_data.values
        })
        
        print(f"[FRED] Downloaded {len(news_df)} observations")
        print(f"  Index range: [{news_df['NewsIndex'].min():.3f}, {news_df['NewsIndex'].max():.3f}]")
        
        return news_df
    
    except Exception as e:
        print(f"[ERROR] Failed to download FRED data: {e}")
        print("  Falling back to alternative FRED series...")
        
        # Try alternative: News-based Uncertainty Index
        try:
            uncertainty = fred.get_series('USEPUINDXD', observation_start=start_date, observation_end=end_date)
            news_df = pd.DataFrame({
                'Date': uncertainty.index.strftime('%Y-%m-%d'),
                'NewsIndex': -uncertainty.values  # Invert: high uncertainty = negative
            })
            print(f"[FRED] Using alternative: Economic Policy Uncertainty Index")
            return news_df
        except:
            raise RuntimeError("Could not download any FRED sentiment series")


def fred_to_sentiment(news_df):
    """
    Convert FRED News Index to sentiment score
    Normalize to [-1, 1] range
    """
    print("\n[FRED] Converting to sentiment...")
    
    index_values = news_df['NewsIndex'].values
    
    # Z-score normalization
    mean_idx = np.nanmean(index_values)
    std_idx = np.nanstd(index_values)
    
    sentiment = (index_values - mean_idx) / std_idx
    
    # Clip to [-1, 1]
    sentiment = np.clip(sentiment, -1, 1)
    
    news_df['Sentiment'] = sentiment
    
    print(f"[FRED] Sentiment range: [{np.nanmin(sentiment):.3f}, {np.nanmax(sentiment):.3f}]")
    print(f"  Mean sentiment: {np.nanmean(sentiment):.3f}")
    
    return news_df[['Date', 'Sentiment']]


def combine_sentiments(vix_sent, news_sent):
    """
    Combine VIX and NEWS sentiment
    Method: Simple average (equal weighting)
    """
    print("\n[COMBINE] Merging VIX + NEWS sentiment...")
    
    # Merge on date
    combined = pd.merge(vix_sent, news_sent, on='Date', how='outer', suffixes=('_VIX', '_NEWS'))
    
    # Fill missing values with the other source
    combined['Sentiment_VIX'] = combined['Sentiment_VIX'].fillna(combined['Sentiment_NEWS'])
    combined['Sentiment_NEWS'] = combined['Sentiment_NEWS'].fillna(combined['Sentiment_VIX'])
    
    # Average
    combined['Sentiment'] = (combined['Sentiment_VIX'] + combined['Sentiment_NEWS']) / 2
    
    print(f"[COMBINE] Combined {len(combined)} observations")
    print(f"  Sentiment range: [{combined['Sentiment'].min():.3f}, {combined['Sentiment'].max():.3f}]")
    
    return combined[['Date', 'Sentiment']]


def expand_to_assets(sent_df, max_assets=50, seed=42):
    """
    Expand single sentiment column to 50 asset-specific columns
    Adds small asset-specific jitter
    """
    np.random.seed(seed)
    
    print(f"\n[EXPAND] Creating {max_assets} asset sentiment columns...")
    
    cols = {'Date': sent_df['Date']}
    
    for i in range(max_assets):
        # Add small asset-specific noise (±3% jitter)
        noise = np.random.normal(0, 0.03, size=len(sent_df))
        asset_sentiment = np.clip(sent_df['Sentiment'].values + noise, -1, 1)
        cols[f'Sentiment_Asset_{i}'] = asset_sentiment
    
    return pd.DataFrame(cols)


def align_with_prices(sent_asset_df, price_path='asset_data/full_dataset.csv'):
    """
    Align sentiment dates with price dataset dates
    Forward-fill missing dates
    """
    print(f"\n[ALIGN] Aligning with price data...")
    
    # Load price dates
    prices = pd.read_csv(price_path, parse_dates=['Date'])
    price_dates = prices['Date'].dt.strftime('%Y-%m-%d')
    
    # Set date as index
    sent_asset_df['Date'] = pd.to_datetime(sent_asset_df['Date']).dt.strftime('%Y-%m-%d')
    sent_asset_df = sent_asset_df.set_index('Date')
    
    # Reindex to match price dates
    aligned = sent_asset_df.reindex(price_dates)
    
    # Forward fill
    aligned = aligned.fillna(method='ffill')
    
    # Backfill any remaining
    aligned = aligned.fillna(method='bfill')
    
    # Fill remaining with 0 (neutral)
    aligned = aligned.fillna(0)
    
    aligned = aligned.reset_index()
    aligned.columns = ['Date'] + [f'Sentiment_Asset_{i}' for i in range(50)]
    
    coverage = (aligned.notna().all(axis=1)).sum() / len(aligned) * 100
    print(f"[ALIGN] Coverage: {coverage:.1f}% of trading days")
    print(f"  Total rows: {len(aligned)}")
    
    return aligned


def main():
    parser = argparse.ArgumentParser(description='Generate multi-source sentiment signals')
    parser.add_argument('--fred_api_key', type=str, required=True,
                        help='FRED API key from https://fred.stlouisfed.org/')
    parser.add_argument('--price_path', type=str, default='asset_data/full_dataset.csv',
                        help='Path to price CSV')
    parser.add_argument('--start_date', type=str, default='2000-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, default='2024-11-21',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for asset jitter')
    
    args = parser.parse_args()
    
    print("="*70)
    print("MULTI-SOURCE SENTIMENT GENERATION PIPELINE")
    print("="*70)
    
    # Create output directory
    os.makedirs('asset_data', exist_ok=True)
    
    # ===== STEP 1: VIX SENTIMENT =====
    print("\n" + "="*70)
    print("STEP 1: VIX (Market Fear Index)")
    print("="*70)
    
    vix_df = download_vix_data(args.start_date, args.end_date)
    vix_sentiment = vix_to_sentiment(vix_df)
    vix_expanded = expand_to_assets(vix_sentiment, max_assets=50, seed=args.seed)
    vix_aligned = align_with_prices(vix_expanded, args.price_path)
    
    vix_output = 'asset_data/sentiment_signals_VIX.csv'
    vix_aligned.to_csv(vix_output, index=False)
    print(f"\n[SAVED] {vix_output}")
    
    # ===== STEP 2: FRED NEWS SENTIMENT =====
    print("\n" + "="*70)
    print("STEP 2: FRED News Sentiment Index")
    print("="*70)
    
    news_df = download_fred_news_sentiment(args.fred_api_key, args.start_date, args.end_date)
    news_sentiment = fred_to_sentiment(news_df)
    news_expanded = expand_to_assets(news_sentiment, max_assets=50, seed=args.seed+1)
    news_aligned = align_with_prices(news_expanded, args.price_path)
    
    news_output = 'asset_data/sentiment_signals_NEWS.csv'
    news_aligned.to_csv(news_output, index=False)
    print(f"\n[SAVED] {news_output}")
    
    # ===== STEP 3: COMBINED SENTIMENT =====
    print("\n" + "="*70)
    print("STEP 3: Combined (VIX + NEWS)")
    print("="*70)
    
    combined_sentiment = combine_sentiments(vix_sentiment, news_sentiment)
    combined_expanded = expand_to_assets(combined_sentiment, max_assets=50, seed=args.seed+2)
    combined_aligned = align_with_prices(combined_expanded, args.price_path)
    
    combined_output = 'asset_data/sentiment_signals_COMBINED.csv'
    combined_aligned.to_csv(combined_output, index=False)
    print(f"\n[SAVED] {combined_output}")
    
    # ===== SUMMARY =====
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\n✅ Generated 3 sentiment signal files:")
    print(f"  1. {vix_output}")
    print(f"  2. {news_output}")
    print(f"  3. {combined_output}")
    print(f"\nEach file contains:")
    print(f"  - Date column")
    print(f"  - 50 Sentiment_Asset_* columns")
    print(f"  - {len(vix_aligned)} rows (aligned with price data)")
    print(f"\n🚀 Ready for model training!")
    print(f"   Use --sentiment_path <file> in run.py")
    print("="*70)


if __name__ == "__main__":
    main()
