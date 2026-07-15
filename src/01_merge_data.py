"""
Merge Hyperliquid trader data with the Bitcoin Fear & Greed Index by date.

Input:
    data/historical_data.csv      -> raw Hyperliquid trade executions
    data/fear_greed_index.csv     -> daily BTC sentiment classification

Output:
    data/merged_trades_with_sentiment.csv
"""
import pandas as pd

TRADES_PATH = "data/historical_data.csv"
FG_PATH = "data/fear_greed_index.csv"
OUT_PATH = "data/merged_trades_with_sentiment.csv"


def main():
    trades = pd.read_csv(TRADES_PATH)
    fg = pd.read_csv(FG_PATH)

    # Parse dates
    trades["datetime"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M")
    trades["date"] = trades["datetime"].dt.date
    fg["date"] = pd.to_datetime(fg["date"]).dt.date

    # Join trades to that day's sentiment
    merged = trades.merge(fg[["date", "classification", "value"]], on="date", how="left")

    unmatched = merged["classification"].isna().sum()
    print(f"Trades: {len(trades):,} | Unmatched sentiment: {unmatched} "
          f"({unmatched / len(trades):.3%})")

    cols = [
        "Account", "Coin", "Execution Price", "Size Tokens", "Size USD", "Side",
        "Timestamp IST", "Direction", "Closed PnL", "Fee", "date", "classification", "value",
    ]
    merged[cols].to_csv(OUT_PATH, index=False)
    print(f"Saved merged dataset -> {OUT_PATH} ({len(merged):,} rows)")


if __name__ == "__main__":
    main()
