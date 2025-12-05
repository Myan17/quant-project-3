import json
import os

#!/usr/bin/env python3

"""
Efficient Frontier & Random Portfolios Generator

What this script does:
- Ask user for a list of tickers and date range.
- Download Adjusted Close prices using yfinance.
- Compute daily returns, mean vector, and covariance matrix.
- Randomly generate many portfolios (random positive weights that sum to 1).
- For each portfolio, compute:
    - Annualized return
    - Annualized volatility
    - Sharpe ratio (given an annual risk-free rate)
- Plot:
    - Cloud of portfolios in (volatility, return) space
    - Highlight:
        * Max-Sharpe portfolio
        * Min-volatility portfolio
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


TRADING_DAYS = 252


def parse_tickers(raw: str) -> List[str]:
    """
    Convert a space- or comma-separated string of tickers into a clean list.
    Example: "AAPL MSFT,GOOG" -> ["AAPL", "MSFT", "GOOG"]
    """
    if not raw.strip():
        raise ValueError("You must enter at least one ticker.")
    tokens = raw.replace(",", " ").split()
    return [t.upper() for t in tokens]


def download_price_data(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """
    Download Adjusted Close prices for the given tickers and date range using yfinance.
    Returns a DataFrame with Date index and one column per ticker.
    """
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    # yfinance returns a multi-index columns when multiple tickers are used.
    # We only care about the 'Adj Close' level.
    if isinstance(data.columns, pd.MultiIndex):
        adj_close = data["Adj Close"].copy()
    else:
        # Single ticker case: make it a DataFrame with that ticker name.
        adj_close = data.to_frame(name=tickers[0])

    adj_close = adj_close.dropna(how="all")

    # Keep only columns that actually have data
    adj_close = adj_close.dropna(axis=1, how="all")
    return adj_close


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple daily returns from price levels.
    """
    returns = prices.pct_change().dropna(how="all")
    # Drop rows that are entirely NaN (e.g., holidays)
    returns = returns.dropna(how="any")
    return returns


def annualize_return_from_daily(mean_daily: float) -> float:
    """
    Convert mean daily return to annualized return, assuming TRADING_DAYS per year.
    """
    return (1 + mean_daily) ** TRADING_DAYS - 1


def annualize_vol_from_daily(std_daily: float) -> float:
    """
    Convert daily volatility (standard deviation) to annualized volatility.
    """
    return std_daily * np.sqrt(TRADING_DAYS)


def random_weights(n_assets: int) -> np.ndarray:
    """
    Generate a random weight vector of length n_assets:
    - All entries are >= 0
    - Sum of entries is 1
    We do this by sampling positive numbers and normalizing.
    """
    w = np.random.rand(n_assets)
    return w / w.sum()


def portfolio_stats_from_weights(
    weights: np.ndarray,
    mean_daily: np.ndarray,
    cov_daily: np.ndarray,
    risk_free_rate_annual: float = 0.0,
) -> Tuple[float, float, float]:
    """
    Given:
    - weights: shape (N,)
    - mean_daily: mean daily returns, shape (N,)
    - cov_daily: covariance matrix of daily returns, shape (N, N)
    - risk_free_rate_annual: annual risk-free rate in decimal (e.g., 0.05 for 5%)

    Returns:
    - annual_return
    - annual_volatility
    - sharpe_ratio
    """
    # Portfolio daily mean: w^T * mu
    port_mean_daily = float(weights @ mean_daily)

    # Portfolio daily variance: w^T * Sigma * w
    port_var_daily = float(weights @ cov_daily @ weights)
    port_std_daily = np.sqrt(port_var_daily)

    # Annualize
    port_ret_annual = annualize_return_from_daily(port_mean_daily)
    port_vol_annual = annualize_vol_from_daily(port_std_daily)

    if port_vol_annual == 0:
        sharpe = np.nan
    else:
        excess_ret_annual = port_ret_annual - risk_free_rate_annual
        sharpe = excess_ret_annual / port_vol_annual

    return port_ret_annual, port_vol_annual, sharpe


def generate_random_portfolios(
    n_portfolios: int,
    mean_daily: np.ndarray,
    cov_daily: np.ndarray,
    risk_free_rate_annual: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate many random portfolios and compute stats for each.

    Returns:
    - returns_annual: shape (n_portfolios,)
    - vols_annual: shape (n_portfolios,)
    - sharpes: shape (n_portfolios,)
    - weights_all: shape (n_portfolios, n_assets)
    """
    n_assets = mean_daily.shape[0]

    returns_annual = np.zeros(n_portfolios)
    vols_annual = np.zeros(n_portfolios)
    sharpes = np.zeros(n_portfolios)
    weights_all = np.zeros((n_portfolios, n_assets))

    for i in range(n_portfolios):
        w = random_weights(n_assets)
        weights_all[i, :] = w

        r, v, s = portfolio_stats_from_weights(
            w, mean_daily, cov_daily, risk_free_rate_annual
        )
        returns_annual[i] = r
        vols_annual[i] = v
        sharpes[i] = s

    return returns_annual, vols_annual, sharpes, weights_all


def plot_efficient_frontier(
    vols: np.ndarray,
    rets: np.ndarray,
    sharpes: np.ndarray,
    weights_all: np.ndarray,
    tickers: List[str],
    risk_free_rate_annual: float,
) -> None:
    """
    Plot the cloud of random portfolios and highlight:
    - Max-Sharpe portfolio
    - Min-volatility portfolio
    """
    # Find indices of:
    max_sharpe_idx = np.nanargmax(sharpes)
    min_vol_idx = np.nanargmin(vols)

    max_sharpe_vol = vols[max_sharpe_idx]
    max_sharpe_ret = rets[max_sharpe_idx]

    min_vol_vol = vols[min_vol_idx]
    min_vol_ret = rets[min_vol_idx]

    plt.figure(figsize=(10, 7))

    # Scatter all portfolios, colored by Sharpe ratio
    scatter = plt.scatter(
        vols,
        rets,
        c=sharpes,
        cmap="viridis",
        alpha=0.6,
        edgecolor="none",
        label="Random Portfolios",
    )

    plt.colorbar(scatter, label="Sharpe Ratio")

    # Highlight max-Sharpe portfolio
    plt.scatter(
        max_sharpe_vol,
        max_sharpe_ret,
        marker="*",
        s=300,
        edgecolor="black",
        label="Max Sharpe",
    )

    # Highlight min-vol portfolio
    plt.scatter(
        min_vol_vol,
        min_vol_ret,
        marker="X",
        s=200,
        edgecolor="black",
        label="Min Volatility",
    )

    plt.title("Efficient Frontier (Random Portfolios)")
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.legend()

    # Show risk-free rate as a horizontal line (optional visual)
    if risk_free_rate_annual is not None and risk_free_rate_annual > 0:
        plt.axhline(
            y=risk_free_rate_annual,
            linestyle="--",
            linewidth=1,
            label="Risk-free rate",
        )

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Print some info about the special portfolios
    print("\n=== Max-Sharpe Portfolio ===")
    print(f"Annualized Return:     {max_sharpe_ret * 100:.2f}%")
    print(f"Annualized Volatility: {max_sharpe_vol * 100:.2f}%")
    print(f"Sharpe Ratio:          {sharpes[max_sharpe_idx]:.2f}")
    print("Weights:")
    for t, w in zip(tickers, weights_all[max_sharpe_idx]):
        print(f"  {t}: {w:.2%}")

    print("\n=== Min-Volatility Portfolio ===")
    print(f"Annualized Return:     {min_vol_ret * 100:.2f}%")
    print(f"Annualized Volatility: {min_vol_vol * 100:.2f}%")
    print(f"Sharpe Ratio:          {sharpes[min_vol_idx]:.2f}")
    print("Weights:")
    for t, w in zip(tickers, weights_all[min_vol_idx]):
        print(f"  {t}: {w:.2%}")



def save_results_to_json(
    filepath: str,
    tickers,
    risk_free_rate_annual,
    returns_annual,
    vols_annual,
    sharpes,
    weights_all,
):
    """
    Save key efficient frontier results to a JSON file for later use
    by the AI explainer.
    We store:
      - tickers
      - risk-free rate
      - max-sharpe portfolio stats
      - min-vol portfolio stats
    """
    max_sharpe_idx = int(np.nanargmax(sharpes))
    min_vol_idx = int(np.nanargmin(vols_annual))

    def portfolio_dict(idx: int):
        return {
            "return_annual": float(returns_annual[idx]),
            "vol_annual": float(vols_annual[idx]),
            "sharpe": float(sharpes[idx]),
            "weights": {
                t: float(w)
                for t, w in zip(tickers, weights_all[idx].tolist())
            },
        }

    data = {
        "tickers": tickers,
        "risk_free_rate_annual": float(risk_free_rate_annual),
        "max_sharpe": portfolio_dict(max_sharpe_idx),
        "min_vol": portfolio_dict(min_vol_idx),
    }

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nSaved efficient frontier summary to {filepath}")



def main():
    print("=== Efficient Frontier & Random Portfolios ===")

    raw_tickers = input("Enter asset tickers (space- or comma-separated): ").strip()
    tickers = parse_tickers(raw_tickers)

    start = input("Enter START date (YYYY-MM-DD): ").strip()
    end = input("Enter END date (YYYY-MM-DD): ").strip()

    n_portfolios_str = input(
        "Enter number of random portfolios to generate (e.g., 5000): "
    ).strip()
    n_portfolios = int(n_portfolios_str) if n_portfolios_str else 5000

    rf_str = input(
        "Enter annual risk-free rate in % (e.g., 5 for 5%, default 0): "
    ).strip()
    risk_free_rate_annual = float(rf_str) / 100.0 if rf_str else 0.0

    print("\nDownloading price data...")
    prices = download_price_data(tickers, start, end)

    if prices.empty:
        print("No price data downloaded. Check tickers and dates.")
        return

    # Ensure tickers match order of columns actually downloaded
    tickers = list(prices.columns)
    print(f"Using tickers (with data): {tickers}")

    returns = compute_daily_returns(prices)

    # Convert to numpy arrays for speed
    mean_daily = returns.mean().values          # shape (N,)
    cov_daily = returns.cov().values            # shape (N, N)

    print("Generating random portfolios...")
    returns_annual, vols_annual, sharpes, weights_all = generate_random_portfolios(
        n_portfolios, mean_daily, cov_daily, risk_free_rate_annual
    )

    print("Plotting efficient frontier...")
    plot_efficient_frontier(
        vols_annual,
        returns_annual,
        sharpes,
        weights_all,
        tickers,
        risk_free_rate_annual,
    )
        # Save summary for AI explainer
    save_results_to_json(
        filepath="output/ef_results.json",
        tickers=tickers,
        risk_free_rate_annual=risk_free_rate_annual,
        returns_annual=returns_annual,
        vols_annual=vols_annual,
        sharpes=sharpes,
        weights_all=weights_all,
    )



if __name__ == "__main__":
    main()
