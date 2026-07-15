"""
Core analysis: trader performance vs. Bitcoin market sentiment.

Reads data/merged_trades_with_sentiment.csv (produced by 01_merge_data.py)
and prints the summary tables referenced in the report.
"""
import numpy as np
import pandas as pd

IN_PATH = "data/merged_trades_with_sentiment.csv"
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def load():
    df = pd.read_csv(IN_PATH)
    df = df.dropna(subset=["classification"])
    sent_map = {
        "Extreme Fear": "Fear", "Fear": "Fear", "Neutral": "Neutral",
        "Greed": "Greed", "Extreme Greed": "Greed",
    }
    df["sentiment2"] = df["classification"].map(sent_map)
    df["side_simple"] = np.where(
        df["Direction"].str.contains("Long"), "Long",
        np.where(df["Direction"].str.contains("Short"), "Short", "Other"),
    )
    return df


def main():
    df = load()
    closes = df[df["Closed PnL"] != 0].copy()
    closes["win"] = closes["Closed PnL"] > 0
    closes["return_pct"] = closes["Closed PnL"] / closes["Size USD"] * 100

    print("\n=== Profitability & win rate by sentiment ===")
    g = closes.groupby("classification").agg(
        trades=("Closed PnL", "count"),
        total_pnl=("Closed PnL", "sum"),
        avg_pnl=("Closed PnL", "mean"),
        win_rate=("win", "mean"),
    ).reindex(ORDER)
    print(g)

    print("\n=== Return on notional by sentiment ===")
    print(closes.groupby("classification")["return_pct"].mean().reindex(ORDER))

    print("\n=== Long / Short / Other share by sentiment ===")
    print(pd.crosstab(df["classification"], df["side_simple"], normalize="index").reindex(ORDER))

    print("\n=== Trading volume (USD) by sentiment ===")
    print(df.groupby("classification")["Size USD"].sum().reindex(ORDER))

    print("\n=== Daily correlation: FG value vs total PnL / win rate ===")
    daily = closes.groupby("date").agg(total_pnl=("Closed PnL", "sum"), win_rate=("win", "mean"))
    daily = daily.merge(df[["date", "value"]].drop_duplicates(), on="date")
    print(daily[["value", "total_pnl", "win_rate"]].corr())


if __name__ == "__main__":
    main()
