"""
Generate all charts used in the report, saved to outputs/charts/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_PATH = "data/merged_trades_with_sentiment.csv"
OUT_DIR = "outputs/charts"
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
COLORS = ["#8B0000", "#E74C3C", "#95A5A6", "#2ECC71", "#006400"]

plt.rcParams["font.family"] = "DejaVu Sans"


def load():
    df = pd.read_csv(IN_PATH)
    df = df.dropna(subset=["classification"])
    df["side_simple"] = np.where(
        df["Direction"].str.contains("Long"), "Long",
        np.where(df["Direction"].str.contains("Short"), "Short", "Other"),
    )
    return df


def chart_pnl_winrate(df):
    closes = df[df["Closed PnL"] != 0].copy()
    closes["win"] = closes["Closed PnL"] > 0
    g = closes.groupby("classification").agg(mean_pnl=("Closed PnL", "mean"),
                                               win_rate=("win", "mean")).reindex(ORDER)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(ORDER, g["mean_pnl"], color=COLORS, alpha=0.85)
    ax1.set_ylabel("Avg Closed PnL per Trade (USD)")
    ax1.set_xlabel("Market Sentiment")
    ax1.set_title("Average Trade Profitability & Win Rate by Market Sentiment")
    ax2 = ax1.twinx()
    ax2.plot(ORDER, g["win_rate"] * 100, color="black", marker="o", linewidth=2)
    ax2.set_ylabel("Win Rate (%)")
    ax2.set_ylim(60, 100)
    for i, v in enumerate(g["win_rate"] * 100):
        ax2.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(0, 8),
                      ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/chart1_pnl_winrate.png", dpi=150)
    plt.close()


def chart_return(df):
    closes = df[df["Closed PnL"] != 0].copy()
    closes["return_pct"] = closes["Closed PnL"] / closes["Size USD"] * 100
    r = closes.groupby("classification")["return_pct"].mean().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(ORDER, r, color=COLORS, alpha=0.85)
    ax.set_ylabel("Avg Return on Notional (%)")
    ax.set_title("Average Return on Trade Size by Market Sentiment")
    ax.axhline(0, color="gray", linewidth=0.8)
    for i, v in enumerate(r):
        ax.annotate(f"{v:.2f}%", (i, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/chart2_return.png", dpi=150)
    plt.close()


def chart_long_short(df):
    ct = pd.crosstab(df["classification"], df["side_simple"], normalize="index").reindex(ORDER) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(ORDER))
    for col, c in zip(["Long", "Short", "Other"], ["#2ECC71", "#E74C3C", "#95A5A6"]):
        ax.bar(ORDER, ct[col], bottom=bottom, label=col, color=c)
        bottom += ct[col].values
    ax.set_ylabel("Share of Trades (%)")
    ax.set_title("Long vs Short Positioning by Market Sentiment")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/chart3_long_short.png", dpi=150)
    plt.close()


def chart_volume(df):
    vol = df.groupby("classification")["Size USD"].sum().reindex(ORDER) / 1e6
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(ORDER, vol, color=COLORS, alpha=0.85)
    ax.set_ylabel("Total Trading Volume (USD, Millions)")
    ax.set_title("Total Trading Volume by Market Sentiment")
    for i, v in enumerate(vol):
        ax.annotate(f"${v:.1f}M", (i, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/chart4_volume.png", dpi=150)
    plt.close()


def chart_timeseries(df):
    closes = df[df["Closed PnL"] != 0].copy()
    daily = closes.groupby("date").agg(total_pnl=("Closed PnL", "sum")).reset_index()
    daily = daily.merge(df[["date", "value"]].drop_duplicates(), on="date").sort_values("date")
    daily["date"] = pd.to_datetime(daily["date"])
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(daily["date"], daily["total_pnl"], color="#3498DB", alpha=0.6, width=1)
    ax1.set_ylabel("Daily Total Closed PnL (USD)", color="#3498DB")
    ax1.set_xlabel("Date")
    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["value"], color="#E67E22", linewidth=1.2)
    ax2.set_ylabel("Fear & Greed Index Value", color="#E67E22")
    ax1.set_title("Daily Trading PnL vs Fear & Greed Index Over Time")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/chart5_timeseries.png", dpi=150)
    plt.close()


def main():
    df = load()
    chart_pnl_winrate(df)
    chart_return(df)
    chart_long_short(df)
    chart_volume(df)
    chart_timeseries(df)
    print(f"Charts saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
