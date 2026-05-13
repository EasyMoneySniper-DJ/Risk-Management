# Cointegration and Pair Trading Backtest

This project contains a Jupyter notebook for Assignment 1: screening candidate pairs, testing cointegration, and backtesting a ratio-based pair trading strategy.

The main working file is:

- `assignment1_example.ipynb`

The `.py` file is kept as a script version, but the notebook is the current source of work for this project.

## Environment

Use the existing conda environment:

```bash
conda activate myenv
```

The environment should include:

- `yfinance`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `statsmodels`

## How To Run

Open `assignment1_example.ipynb` and run the notebook from top to bottom.

The notebook sections are:

1. Basic imports
2. Configuration
3. Helper functions
4. Price download
5. Preliminary stock screening
6. Preliminary ETF screening
7. Stock pair analysis
8. ETF pair analysis
9. Summary table

## Configuration

Most project settings live in the notebook's `CONFIG` dictionary.

Important fields:

```python
CONFIG = {
    "start_date": "2021-01-01",
    "end_date": "2026-05-01",
    "data_interval": "1d",
    "trading_frequency": "daily",
    "example_pairs": {
        "stock_pair": ("AAPL", "WMT"),
        "etf_pair": ("IVV", "VGT"),
    },
}
```

To change the final pairs used in the backtest, update:

```python
CONFIG["example_pairs"]["stock_pair"]
CONFIG["example_pairs"]["etf_pair"]
```

To tune the trading rules, update:

```python
CONFIG["strategy"]["stock"]
CONFIG["strategy"]["etf"]
```

For example:

```python
CONFIG["strategy"]["etf"] = {
    "entry_z": 1.5,
    "exit_z": 0.75,
    "short_ma_window": 5,
    "long_ma_window": 20,
}
```

## Price Cache

The notebook caches downloaded Yahoo Finance prices locally:

```python
"cache_dir": ".cache/yfinance",
"use_price_cache": True,
"refresh_price_cache": False,
```

If the ticker list, start date, end date, and interval are unchanged, the notebook loads prices from cache instead of downloading again.

To force a fresh download:

```python
CONFIG["refresh_price_cache"] = True
```

After refreshing, set it back to `False` so later parameter tuning uses the cached data.

## Trading Logic

The workflow is:

1. Download adjusted close prices.
2. Screen candidate pairs using return correlation and Engle-Granger cointegration.
3. Select final stock and ETF pairs in `CONFIG`.
4. Compute the price ratio:

```python
ratio = y_ticker_price / x_ticker_price
```

5. Compute a KidQuant-style ratio z-score:

```python
ratio_zscore = (short_ma - long_ma) / rolling_std
```

6. Generate positions:

- If `ratio_zscore < -entry_z`, go long the ratio.
- If `ratio_zscore > entry_z`, go short the ratio.
- If `abs(ratio_zscore) < exit_z`, close the position.

For a pair like `AAPL/WMT`:

- Long ratio means long `AAPL` and short `WMT`.
- Short ratio means short `AAPL` and long `WMT`.

## Screening Notes

Return correlation is used as a preliminary signal, but the strategy should not choose pairs by correlation alone.

A stronger pair trading candidate usually has:

- Low cointegration p-value
- Reasonable economic relationship
- Clear ratio or spread mean reversion
- Positive or stable backtest performance
- Controlled drawdown
- Reasonable number of trades

## Backtest Outputs

For each selected pair, the notebook reports:

- Return correlation
- OLS hedge ratio
- Cointegration test statistic and p-value
- Total return
- Annualized Sharpe ratio
- Maximum drawdown
- Market beta and daily alpha versus the benchmark
- Entry and exit z-score settings
- Number of entry signals
- Number of position flips

The final summary table combines the stock pair and ETF pair results.

## Current Selected Pairs

Current notebook configuration:

- Stock pair: `AAPL / WMT`
- ETF pair: `IVV / VGT`

These can be changed in the `CONFIG["example_pairs"]` section.
