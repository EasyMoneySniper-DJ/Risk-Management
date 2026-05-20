# Risk Management Homework Notebooks

This folder contains the working notebooks for the risk management assignments.

- `Risk_HW1.ipynb`: HW1 cointegration and pairs-trading backtest.
- `Risk_HW2.ipynb`: HW2 ECM-Kalman Filter extension using the same selected pairs from HW1.
- `Demandings.txt`: assignment requirements for HW1 and HW2.
- `Assignment1_Tickers.docx`: ticker pool for HW1.

`assignment1_example.py` is an older script-style reference. The notebooks are the current working files.

## Environment

Use the existing conda environment:

```bash
conda activate myenv
```

Required packages:

- `yfinance`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `statsmodels`

In Google Colab, run the optional install cell at the top of each notebook if needed.

## HW1 Notebook

Open and run:

```text
Risk_HW1.ipynb
```

HW1 workflow:

1. Configure dates, tickers, strategy parameters, and cache settings.
2. Download or load Yahoo Finance adjusted close prices.
3. Screen stock and ETF candidates using return correlation and cointegration.
4. Backtest the selected stock pair.
5. Backtest the selected ETF pair.
6. Compare both results in the summary table.

The main configuration lives in the notebook's `CONFIG` dictionary:

```python
CONFIG["example_pairs"] = {
    "stock_pair": ("AAPL", "WMT"),
    "etf_pair": ("IVV", "VGT"),
}
```

Current selected pairs:

- Stock pair: `AAPL / WMT`
- ETF pair: `IVV / VGT`

HW1 uses a KidQuant-style ratio mean-reversion strategy:

```python
ratio = y_ticker_price / x_ticker_price
ratio_zscore = (short_ma - long_ma) / rolling_std
```

Trading rules:

- If `ratio_zscore < -entry_z`, go long the ratio.
- If `ratio_zscore > entry_z`, go short the ratio.
- If `abs(ratio_zscore) < exit_z`, close the position.

For `AAPL / WMT`:

- Long ratio means long `AAPL` and short `WMT`.
- Short ratio means short `AAPL` and long `WMT`.

HW1 reports:

- Return correlation
- OLS hedge ratio and intercept
- Cointegration test statistic and p-value
- Total return
- Annualized Sharpe ratio
- Maximum drawdown
- Market beta and daily alpha versus `SPY`
- Entry/exit thresholds
- Number of entry signals and position flips

## HW2 Notebook

Open and run:

```text
Risk_HW2.ipynb
```

HW2 extends HW1, so its pair selection and core data settings should remain consistent with `Risk_HW1.ipynb`.

Current HW2 pairs are synced to HW1:

```python
CONFIG["pairs"] = {
    "stock_pair": ("AAPL", "WMT"),
    "etf_pair": ("IVV", "VGT"),
}
```

HW2 compares two hedge-ratio estimation methods:

1. Static OLS hedge ratio baseline.
2. ECM-Kalman Filter dynamic hedge ratio.

The dynamic hedge relationship is:

```text
y_t = alpha_t + beta_t * x_t + error_t
```

The hidden Kalman state is:

```text
theta_t = [alpha_t, beta_t]
```

The ECM-Kalman Filter keeps the ECM adjustment-speed parameter `lambda_ecm` constant, so the system remains a standard linear Kalman Filter.

HW2 reports, for both Static OLS and ECM-Kalman Filter:

- Total return
- Annualized Sharpe ratio
- Maximum drawdown
- Market beta versus `SPY`
- Number of trades
- Final alpha and beta
- Cointegration p-value

The final comparison table combines both pairs and both models.

## Keeping HW1 And HW2 Consistent

Because HW2 is an extension of HW1, update both notebooks if the selected pairs change.

If you change this in `Risk_HW1.ipynb`:

```python
CONFIG["example_pairs"]
```

also update this in `Risk_HW2.ipynb`:

```python
CONFIG["pairs"]
```

The following settings should usually match between HW1 and HW2:

- `start_date`
- `end_date`
- `data_interval`
- `trading_frequency`
- selected stock pair
- selected ETF pair
- `market_benchmark`

## Price Cache

`Risk_HW1.ipynb` caches Yahoo Finance prices locally:

```python
"cache_dir": ".cache/yfinance",
"use_price_cache": True,
"refresh_price_cache": False,
```

To force a fresh download:

```python
CONFIG["refresh_price_cache"] = True
```

After refreshing, set it back to `False` for faster parameter tuning.

## Report Notes

For HW1, emphasize:

- Economic rationale for each pair
- Cointegration results
- Trading rules
- Backtest performance
- Limitations

For HW2, emphasize:

- Why a dynamic hedge ratio may be useful
- How alpha and beta evolve over time
- Whether ECM-Kalman Filter improves total return, Sharpe ratio, drawdown, or market beta
- Parameter sensitivity and limitations
