"""Make a FAKE day log, only to show the day chart before you have a day of footage.

Each row is flagged simulated=1 and plot_log.py prints SIMULATED on the chart.
Do not report these numbers as results.
"""
import csv
import sys
from datetime import datetime, timedelta

import numpy as np

rng, total, occ = np.random.default_rng(7), 36, 2
t = datetime(2026, 1, 12, 6, 0)
with open(sys.argv[1] if len(sys.argv) > 1 else "outputs/simulated_day_log.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "time_s", "occupied", "free", "total", "occupancy_rate", "simulated"])
    for m in range(16 * 60):
        h = 6 + m / 60
        target = total * np.clip(np.interp(h, [6, 7.5, 9.5, 12, 13, 14, 16, 18, 22],
                                           [.04, .15, .88, .92, .7, .85, .6, .2, .05]), 0, 1)
        occ += rng.binomial(1, min(.9, .3 + max(0, target - occ) * .3)) - rng.binomial(1, min(.9, .3 + max(0, occ - target) * .3))
        occ = int(np.clip(occ, 0, total))
        w.writerow([(t + timedelta(minutes=m)).isoformat(sep=" "), m * 60, occ, total - occ, total, round(occ / total, 4), 1])
