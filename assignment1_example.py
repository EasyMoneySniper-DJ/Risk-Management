"""
Assignment 1 example: cointegration and pairs-trading backtest.

This file is intentionally editable. Update CONFIG with your team's final
ticker choices from Assignment1_Tickers.docx.

Dependencies:
    pip install yfinance seaborn statsmodels matplotlib pandas numpy
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import yfinance as yf
from statsmodels.tsa.stattools import coint


# ---------------------------------------------------------------------------
# 1. Configuration: edit this section first
# ---------------------------------------------------------------------------

CONFIG = {
    "start_date": "2021-01-01",
    "end_date": "2026-05-01",
    # Yahoo Finance data interval. Assignment baseline is daily: "1d".
    "data_interval": "1d",
    # Options: "daily", "weekly", "monthly".
    "trading_frequency": "daily",
    # Pair 1 should be selected from the stock ticker pool.
    # Pair 2 should be selected from the ETF or currency ticker pool.
    # These are only examples. You should test and justify your own final pairs.
    "example_pairs": {
        "stock_pair": ("KO", "PEP"),
        "etf_pair": ("GLD", "IAU"),
    },
    # Optional screening universes. Keep these small while you are learning the
    # code, then expand them using the ticker pools in the Word document.
    "candidates": {
        "stock": [
            "AAPL", "MSFT", "GOOG", "AMZN", "KO", "PEP", "WMT", "TGT", "XOM", "CVX",
        ],
        "etf": [
            "SPY", "VOO", "IVV", "QQQ", "XLK", "VGT", "XLE", "IYE", "GLD", "IAU",
        ],
    },
    "p_value_threshold": 0.10,
    "rolling_window": 60,
    "strategy": {
        "stock": {
            "entry_z": 1.5,
            "exit_z": 0.75,
            "short_ma_window": 5,
            "long_ma_window": 20,
        },
        # ETFs such as GLD/IAU can have tighter ratios, so the example
        # threshold is less strict than the stock-pair threshold.
        "etf": {
            "entry_z": 1.0,
            "exit_z": 0.5,
            "short_ma_window": 3,
            "long_ma_window": 15,
        },
    },
    "market_benchmark": "SPY",
    # Used to annualize Sharpe ratio. Add another interval here if you
    # experiment with a different Yahoo Finance interval.
    "periods_per_year": {
        "1d": 252,
        "5d": 52,
        "1wk": 52,
        "1mo": 12,
        "3mo": 4,
    },
}


@dataclass
class PairResult:
    name: str
    y_ticker: str
    x_ticker: str
    correlation: float
    hedge_ratio: float
    intercept: float
    coint_stat: float
    coint_pvalue: float
    total_return: float
    annualized_sharpe: float
    max_drawdown: float
    market_beta: float
    market_alpha_daily: float
    entry_z: float
    exit_z: float
    short_ma_window: int
    long_ma_window: int
    min_ratio_zscore: float
    max_ratio_zscore: float
    long_entry_signals: int
    short_entry_signals: int
    number_of_trades: int


# ---------------------------------------------------------------------------
# 2. Data download
# ---------------------------------------------------------------------------

def download_prices(
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval: str = CONFIG["data_interval"],
) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance."""
    raw = yf.download(
        symbols,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if raw.empty:
        raise ValueError("No data returned. Check ticker symbols and dates.")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = symbols

    prices = prices.dropna(how="all").ffill().dropna(axis=1)
    return prices


# ---------------------------------------------------------------------------
# 3. Preliminary screening
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(prices: pd.DataFrame, title: str) -> None:
    """Plot correlation of daily returns for preliminary screening."""
    returns = prices.pct_change().dropna()
    corr = returns.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=0.5, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def find_candidate_pairs(
    prices: pd.DataFrame,
    pvalue_threshold: float = CONFIG["p_value_threshold"],
) -> pd.DataFrame:
    """
    Screen all pairs by return correlation and Engle-Granger cointegration.

    Correlation is only an initial filter. A high correlation does not imply
    cointegration, so the p-value is the more important screening result here.
    """
    rows = []
    tickers = list(prices.columns)
    returns = prices.pct_change().dropna()

    for i, y_ticker in enumerate(tickers):
        for x_ticker in tickers[i + 1:]:
            pair_prices = prices[[y_ticker, x_ticker]].dropna()
            if len(pair_prices) < 100:
                continue

            y = pair_prices[y_ticker]
            x = pair_prices[x_ticker]
            stat, pvalue, _ = coint(y, x)
            model = sm.OLS(y, sm.add_constant(x)).fit()
            corr = returns[y_ticker].corr(returns[x_ticker])

            rows.append(
                {
                    "y_ticker": y_ticker,
                    "x_ticker": x_ticker,
                    "return_correlation": corr,
                    "coint_stat": stat,
                    "coint_pvalue": pvalue,
                    "hedge_ratio": model.params[x_ticker],
                    "passes_threshold": pvalue < pvalue_threshold,
                }
            )

    results = pd.DataFrame(rows)
    return results.sort_values(["coint_pvalue", "return_correlation"], ascending=[True, False])


# ---------------------------------------------------------------------------
# 4. Spread construction and normalization
# ---------------------------------------------------------------------------

def estimate_spread(prices: pd.DataFrame, y_ticker: str, x_ticker: str) -> tuple[pd.Series, float, float]:
    """
    Estimate OLS hedge ratio and construct spread:

        spread = y_price - intercept - hedge_ratio * x_price
    """
    pair_prices = prices[[y_ticker, x_ticker]].dropna()
    y = pair_prices[y_ticker]
    x = pair_prices[x_ticker]

    model = sm.OLS(y, sm.add_constant(x)).fit()
    intercept = model.params["const"]
    hedge_ratio = model.params[x_ticker]
    spread = y - intercept - hedge_ratio * x
    spread.name = f"{y_ticker}_{x_ticker}_spread"
    return spread, hedge_ratio, intercept


def rolling_zscore(series: pd.Series, window: int = CONFIG["rolling_window"]) -> pd.Series:
    """Normalize spread by rolling mean and rolling standard deviation."""
    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()
    return (series - rolling_mean) / rolling_std


def ratio_strategy_signals(
    ratio: pd.Series,
    short_ma_window: int,
    long_ma_window: int,
    entry_z: float,
    exit_z: float,
) -> pd.DataFrame:
    """
    Reproduce the KidQuant ratio strategy signal.

    ratio_zscore = (short moving average of ratio - long moving average of ratio)
                   / rolling standard deviation of ratio
    """
    signals = pd.DataFrame(index=ratio.index)
    signals["ratio"] = ratio
    signals["short_ma"] = ratio.rolling(short_ma_window).mean()
    signals["long_ma"] = ratio.rolling(long_ma_window).mean()
    signals["rolling_std"] = ratio.rolling(long_ma_window).std()
    signals["ratio_zscore"] = (
        signals["short_ma"] - signals["long_ma"]
    ) / signals["rolling_std"]
    signals["long_ratio_signal"] = signals["ratio_zscore"] < -entry_z
    signals["short_ratio_signal"] = signals["ratio_zscore"] > entry_z
    signals["exit_signal"] = signals["ratio_zscore"].abs() < exit_z
    return signals


def plot_ratio_strategy(
    ratio_signals: pd.DataFrame,
    pair_label: str,
    entry_z: float,
    exit_z: float,
) -> None:
    """Plot ratio, ratio moving averages, and the KidQuant rolling z-score."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(ratio_signals.index, ratio_signals["ratio"], color="navy", linewidth=1.2)
    axes[0].plot(ratio_signals.index, ratio_signals["short_ma"], color="orange", linewidth=1.0, label="Short MA")
    axes[0].plot(ratio_signals.index, ratio_signals["long_ma"], color="purple", linewidth=1.0, label="Long MA")
    axes[0].set_title(f"{pair_label}: price ratio with moving averages")
    axes[0].legend()

    axes[1].plot(ratio_signals.index, ratio_signals["ratio_zscore"], color="darkgreen", linewidth=1.2)
    axes[1].axhline(entry_z, color="red", linestyle="--", linewidth=1)
    axes[1].axhline(-entry_z, color="red", linestyle="--", linewidth=1)
    axes[1].axhline(exit_z, color="gray", linestyle=":", linewidth=1)
    axes[1].axhline(-exit_z, color="gray", linestyle=":", linewidth=1)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_title(f"{pair_label}: KidQuant rolling ratio z-score")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 5. Trading strategy and backtest
# ---------------------------------------------------------------------------

def get_trading_dates(
    index: pd.Index,
    trading_frequency: str = CONFIG["trading_frequency"],
) -> pd.Index:
    """
    Select dates when the strategy is allowed to enter or exit trades.

    The assignment baseline is daily trading. Weekly and monthly are included
    only so you can experiment with lower trading frequencies.
    """
    if trading_frequency == "daily":
        return index

    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Weekly/monthly trading frequency requires a DatetimeIndex.")

    if trading_frequency == "weekly":
        periods = index.to_period("W")
    elif trading_frequency == "monthly":
        periods = index.to_period("M")
    else:
        raise ValueError('CONFIG["trading_frequency"] must be "daily", "weekly", or "monthly".')

    is_last_observation_in_period = periods != periods.shift(-1)
    return index[is_last_observation_in_period]


def generate_positions(
    zscore: pd.Series,
    entry_z: float,
    exit_z: float,
    trading_frequency: str = CONFIG["trading_frequency"],
) -> pd.Series:
    """
    Operational strategy rules:

    Signals are checked only on dates allowed by CONFIG["trading_frequency"].

    - If ratio z-score < -entry_z: long the ratio.
      That means long y_ticker and short ratio units of x_ticker.
    - If ratio z-score > entry_z: short the ratio.
      That means short y_ticker and long ratio units of x_ticker.
    - Exit when abs(ratio z-score) < exit_z.

    Position coding:
        +1 = long spread
        -1 = short spread
         0 = flat
    """
    position = pd.Series(0.0, index=zscore.index)
    current_position = 0.0
    trading_dates = set(get_trading_dates(zscore.index, trading_frequency))

    for date, z_value in zscore.dropna().items():
        if date in trading_dates:
            if current_position == 0.0:
                if z_value < -entry_z:
                    current_position = 1.0
                elif z_value > entry_z:
                    current_position = -1.0
            elif abs(z_value) < exit_z:
                current_position = 0.0

        position.loc[date] = current_position

    return position.ffill().fillna(0.0)


def backtest_pair(
    prices: pd.DataFrame,
    y_ticker: str,
    x_ticker: str,
    ratio_signals: pd.DataFrame,
    entry_z: float,
    exit_z: float,
) -> tuple[pd.DataFrame, float, float, float, int]:
    """
    Backtest the spread strategy using daily close-to-close returns.

    The strategy follows the KidQuant ratio rule. Position +1 means long the
    ratio: long y_ticker and short ratio units of x_ticker. Position -1 means
    short the ratio.
    """
    pair_prices = prices[[y_ticker, x_ticker]].dropna()
    returns = pair_prices.pct_change().dropna()
    ratio_signals = ratio_signals.reindex(returns.index)

    zscore = ratio_signals["ratio_zscore"]
    position = generate_positions(
        zscore,
        entry_z=entry_z,
        exit_z=exit_z,
        trading_frequency=CONFIG["trading_frequency"],
    )

    hedge_units = ratio_signals["ratio"].shift(1)
    long_ratio_return = (
        returns[y_ticker] - hedge_units * returns[x_ticker]
    ) / (1.0 + hedge_units.abs())

    strategy_return = (position.shift(1).fillna(0.0) * long_ratio_return).fillna(0.0)
    equity_curve = (1.0 + strategy_return).cumprod()

    drawdown = equity_curve / equity_curve.cummax() - 1.0
    total_return = equity_curve.iloc[-1] - 1.0

    periods_per_year = CONFIG["periods_per_year"].get(CONFIG["data_interval"], 252)

    if strategy_return.std() == 0 or np.isnan(strategy_return.std()):
        annualized_sharpe = np.nan
    else:
        annualized_sharpe = (
            strategy_return.mean() / strategy_return.std() * np.sqrt(periods_per_year)
        )

    number_of_trades = int((position.diff().abs() > 0).sum())

    backtest = pd.DataFrame(
        {
            "position": position,
            "long_ratio_return": long_ratio_return,
            "strategy_return": strategy_return,
            "equity_curve": equity_curve,
            "drawdown": drawdown,
        }
    )

    return backtest, total_return, annualized_sharpe, drawdown.min(), number_of_trades


def estimate_market_exposure(
    strategy_returns: pd.Series,
    market_prices: pd.Series,
) -> tuple[float, float]:
    """
    Estimate strategy market exposure with a simple market-model regression:

        strategy_return = alpha + beta * market_return + error

    Beta close to 0 supports the claim that the pair strategy is approximately
    market-neutral. Alpha is daily average return unexplained by the benchmark.
    """
    market_returns = market_prices.pct_change().dropna()
    strategy_returns = strategy_returns.dropna()
    strategy_returns, market_returns = strategy_returns.align(market_returns, join="inner")

    if len(strategy_returns) < 30 or market_returns.var() == 0:
        return np.nan, np.nan

    model = sm.OLS(strategy_returns, sm.add_constant(market_returns)).fit()
    alpha = model.params["const"]
    beta = model.params[market_returns.name]
    return beta, alpha


def plot_backtest(backtest: pd.DataFrame, pair_label: str) -> None:
    """Plot cumulative performance and drawdown."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(backtest.index, backtest["equity_curve"], color="navy", linewidth=1.5)
    axes[0].set_title(f"{pair_label}: strategy equity curve")
    axes[0].set_ylabel("Growth of $1")

    axes[1].fill_between(
        backtest.index,
        backtest["drawdown"],
        0,
        color="darkred",
        alpha=0.35,
    )
    axes[1].set_title(f"{pair_label}: drawdown")
    axes[1].set_ylabel("Drawdown")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 6. Full analysis for one pair
# ---------------------------------------------------------------------------

def get_strategy_config(name: str) -> dict:
    """Return separate strategy parameters for stock and ETF/currency pairs."""
    if "etf" in name.lower() or "currency" in name.lower() or "forex" in name.lower():
        return CONFIG["strategy"]["etf"].copy()

    return CONFIG["strategy"]["stock"].copy()


def analyze_pair(name: str, prices: pd.DataFrame, y_ticker: str, x_ticker: str) -> PairResult:
    """Run correlation, cointegration, spread construction, and backtest."""
    strategy_config = get_strategy_config(name)
    pair_prices = prices[[y_ticker, x_ticker]].dropna()
    correlation = pair_prices.pct_change().dropna()[y_ticker].corr(
        pair_prices.pct_change().dropna()[x_ticker]
    )

    coint_stat, coint_pvalue, _ = coint(pair_prices[y_ticker], pair_prices[x_ticker])
    spread, hedge_ratio, intercept = estimate_spread(pair_prices, y_ticker, x_ticker)
    ratio = pair_prices[y_ticker] / pair_prices[x_ticker]
    ratio_signals = ratio_strategy_signals(ratio, **strategy_config)
    min_ratio_zscore = ratio_signals["ratio_zscore"].min()
    max_ratio_zscore = ratio_signals["ratio_zscore"].max()
    long_entry_signals = int(ratio_signals["long_ratio_signal"].sum())
    short_entry_signals = int(ratio_signals["short_ratio_signal"].sum())

    pair_label = f"{name}: {y_ticker}/{x_ticker}"
    plot_ratio_strategy(
        ratio_signals,
        pair_label,
        entry_z=strategy_config["entry_z"],
        exit_z=strategy_config["exit_z"],
    )

    backtest, total_return, sharpe, max_drawdown, trades = backtest_pair(
        pair_prices,
        y_ticker,
        x_ticker,
        ratio_signals,
        entry_z=strategy_config["entry_z"],
        exit_z=strategy_config["exit_z"],
    )
    plot_backtest(backtest, pair_label)
    market_beta, market_alpha_daily = estimate_market_exposure(
        backtest["strategy_return"],
        prices[CONFIG["market_benchmark"]],
    )

    return PairResult(
        name=name,
        y_ticker=y_ticker,
        x_ticker=x_ticker,
        correlation=correlation,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        coint_stat=coint_stat,
        coint_pvalue=coint_pvalue,
        total_return=total_return,
        annualized_sharpe=sharpe,
        max_drawdown=max_drawdown,
        market_beta=market_beta,
        market_alpha_daily=market_alpha_daily,
        entry_z=strategy_config["entry_z"],
        exit_z=strategy_config["exit_z"],
        short_ma_window=strategy_config["short_ma_window"],
        long_ma_window=strategy_config["long_ma_window"],
        min_ratio_zscore=min_ratio_zscore,
        max_ratio_zscore=max_ratio_zscore,
        long_entry_signals=long_entry_signals,
        short_entry_signals=short_entry_signals,
        number_of_trades=trades,
    )


def print_pair_result(result: PairResult) -> None:
    """Print a concise report block that can be adapted for the assignment."""
    print("\n" + "=" * 72)
    print(f"{result.name}: {result.y_ticker} / {result.x_ticker}")
    print("=" * 72)
    print(f"Return correlation:        {result.correlation: .4f}")
    print(f"OLS intercept:             {result.intercept: .4f}")
    print(f"OLS hedge ratio:           {result.hedge_ratio: .4f}")
    print(f"Cointegration test stat:   {result.coint_stat: .4f}")
    print(f"Cointegration p-value:     {result.coint_pvalue: .4f}")
    print(f"Total return:              {result.total_return: .2%}")
    print(f"Annualized Sharpe ratio:   {result.annualized_sharpe: .4f}")
    print(f"Maximum drawdown:          {result.max_drawdown: .2%}")
    print(f"Market beta vs {CONFIG['market_benchmark']}:        {result.market_beta: .4f}")
    print(f"Daily alpha vs {CONFIG['market_benchmark']}:        {result.market_alpha_daily: .4%}")
    print(f"Entry z-score:             {result.entry_z: .2f}")
    print(f"Exit z-score:              {result.exit_z: .2f}")
    print(f"Short/long MA windows:     {result.short_ma_window}/{result.long_ma_window}")
    print(f"Min ratio z-score:         {result.min_ratio_zscore: .4f}")
    print(f"Max ratio z-score:         {result.max_ratio_zscore: .4f}")
    print(f"Long entry signal days:    {result.long_entry_signals}")
    print(f"Short entry signal days:   {result.short_entry_signals}")
    print(f"Number of position flips:  {result.number_of_trades}")

    if result.coint_pvalue < CONFIG["p_value_threshold"]:
        print("Interpretation: reject no-cointegration at the selected threshold.")
    else:
        print("Interpretation: do not reject no-cointegration at the selected threshold.")


# ---------------------------------------------------------------------------
# 7. Main script
# ---------------------------------------------------------------------------

def main() -> None:
    """Run example screening and then analyze the two selected pairs."""
    stock_candidates = CONFIG["candidates"]["stock"]
    etf_candidates = CONFIG["candidates"]["etf"]
    example_pairs = CONFIG["example_pairs"]

    all_symbols = sorted(
        set(
            stock_candidates
            + etf_candidates
            + [CONFIG["market_benchmark"]]
            + [ticker for pair in example_pairs.values() for ticker in pair]
        )
    )

    print("Downloading price data from Yahoo Finance...")
    prices = download_prices(
        all_symbols,
        CONFIG["start_date"],
        CONFIG["end_date"],
        CONFIG["data_interval"],
    )
    print(
        f"Loaded {len(prices)} observations at interval={CONFIG['data_interval']} "
        f"for {len(prices.columns)} tickers."
    )
    print(f"Trading frequency: {CONFIG['trading_frequency']}")

    print("\nPreliminary stock screening:")
    stock_prices = prices[[ticker for ticker in stock_candidates if ticker in prices.columns]]
    stock_screen = find_candidate_pairs(stock_prices)
    print(stock_screen.head(10).to_string(index=False))
    plot_correlation_heatmap(stock_prices, "Stock candidates: daily return correlations")

    print("\nPreliminary ETF screening:")
    etf_prices = prices[[ticker for ticker in etf_candidates if ticker in prices.columns]]
    etf_screen = find_candidate_pairs(etf_prices)
    print(etf_screen.head(10).to_string(index=False))
    plot_correlation_heatmap(etf_prices, "ETF candidates: daily return correlations")

    results = []
    for pair_name, (y_ticker, x_ticker) in example_pairs.items():
        result = analyze_pair(pair_name, prices, y_ticker, x_ticker)
        results.append(result)
        print_pair_result(result)

    summary = pd.DataFrame([result.__dict__ for result in results])
    print("\nSummary table:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
