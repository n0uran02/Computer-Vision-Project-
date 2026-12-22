"""Occupancy-rate chart from a log written by run.py.

  python plot_log.py outputs/lot1_log.csv --out outputs/lot1_chart.png
  python plot_log.py day_log.csv --bin 15min --title "Campus car park, 12 January"
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", default="chart.png")
    ap.add_argument("--title", default="Car park occupancy")
    ap.add_argument("--bin", help="average over this period, e.g. 15min")
    a = ap.parse_args()
    d = pd.read_csv(a.log, parse_dates=["timestamp"]).set_index("timestamp")
    total = int(d["total"].iloc[0])
    simulated = "simulated" in d.columns and bool(d["simulated"].any())
    rate = 100 * d["occupancy_rate"]
    if a.bin:
        rate = rate.resample(a.bin).mean().dropna()
    long = (rate.index[-1] - rate.index[0]) > pd.Timedelta("1h")
    x = rate.index if long else d["time_s"].reindex(rate.index)
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    ax.fill_between(x, rate, step="post", color=BLUE, alpha=0.12, lw=0)
    ax.step(x, rate, where="post", color=BLUE, lw=2)
    i = int(rate.values.argmax())
    ax.plot([x[i] if long else x.iloc[i]], [rate.iloc[i]], "o", ms=8, color=BLUE, mec="white", mew=2)
    ax.annotate(f"Peak {rate.iloc[i]:.0f}%", (x[i] if long else x.iloc[i], rate.iloc[i]),
                xytext=(0, 10), textcoords="offset points", ha="left", color=INK, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    if long:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel("Time of day", color=MUTED)
    else:
        ax.set_xlabel("Seconds into the clip", color=MUTED)
    ax.margins(x=0.01)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    title = ("SIMULATED DATA: " if simulated else "") + a.title
    fig.text(0.06, 0.95, title, color=INK, fontsize=14, weight="bold", va="top")
    sub = f"Share of {total} marked bays occupied, average {rate.mean():.0f}%" + (f", {a.bin} means" if a.bin else "")
    fig.text(0.06, 0.885, sub, color=MUTED, fontsize=10, va="top")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.13)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
