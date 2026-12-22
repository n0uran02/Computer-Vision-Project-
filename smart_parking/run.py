"""Run the parking counter on a video: annotated clip + occupancy log + event log.

  python run.py --config configs/lot1.yaml --model models/lot1.json --out outputs/lot1
"""
import argparse
import csv
import os
from datetime import datetime, timedelta

import cv2
import numpy as np

from geometry import load_config
from pipeline import Classifier, FeatureExtractor, MotionGate, Smoother, Lens, frames

RED, GREEN, WHITE = (60, 60, 230), (90, 190, 40), (255, 255, 255)


def draw(frame, rois, state, moving, t):
    S = 2 if frame.shape[1] < 1000 else 1
    img = cv2.resize(frame, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    fill = img.copy()
    for (_, quad, _), s in zip(rois, state):
        cv2.fillPoly(fill, [np.round(quad * S).astype(np.int32)], RED if s else GREEN)
    img = cv2.addWeighted(fill, 0.28, img, 0.72, 0)
    for (name, quad, roi), s, m in zip(rois, state, moving):
        col = RED if s else GREEN
        cv2.polylines(img, [np.round(quad * S).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        x, y = (roi.mean(0) * S).astype(int)
        txt = name + ("*" if m else "")
        cv2.putText(img, txt, (x - 12, y + 5), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x - 12, y + 5), 0, 0.5, WHITE, 1, cv2.LINE_AA)
    n, k = len(state), int(np.sum(state))
    cv2.rectangle(img, (0, 0), (560, 74), (25, 25, 25), -1)
    cv2.putText(img, f"Free {n - k}   Occupied {k} / {n}", (14, 32), 0, 0.9, WHITE, 2, cv2.LINE_AA)
    cv2.putText(img, f"{100 * k / n:.0f}% full   t = {t:5.1f} s   red = occupied, green = free, * = motion",
                (14, 60), 0, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--video", help="override the video in the config")
    ap.add_argument("--start", default="2026-01-01 00:00:00", help="clock time of the first frame")
    ap.add_argument("--log-every", type=float, default=1.0, help="seconds between log rows")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    lens, clf = Lens(cfg.get("lens")), Classifier.load(a.model)
    t0 = datetime.fromisoformat(a.start)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fx = gate = smooth = writer = prev = None
    next_log = 0.0
    with open(a.out + "_log.csv", "w", newline="") as fl, open(a.out + "_events.csv", "w", newline="") as fe:
        log, ev = csv.writer(fl), csv.writer(fe)
        ev.writerow(["timestamp", "time_s", "bay", "change"])
        for t, f, fps in frames(a.video or cfg["video"]):
            f = lens(f)
            if fx is None:
                fx = FeatureExtractor(cfg, f.shape)
                gate, smooth = MotionGate(fx.masks, fps), Smoother(len(fx.names), fps)
                log.writerow(["timestamp", "time_s", "occupied", "free", "total", "occupancy_rate"] + fx.names)
            moving, cut = gate(f)
            state = smooth(clf(fx(f)) > 0.5, moving, cut)
            stamp = (t0 + timedelta(seconds=t)).isoformat(sep=" ", timespec="seconds")
            if prev is not None:
                for i in np.flatnonzero(state != prev):
                    ev.writerow([stamp, round(t, 1), fx.names[i], "occupied" if state[i] else "free"])
            prev = state
            if t >= next_log:
                k = int(state.sum())
                log.writerow([stamp, round(t, 1), k, len(state) - k, len(state), round(k / len(state), 4)]
                             + state.astype(int).tolist())
                next_log += a.log_every
            if not a.no_video:
                img = draw(f, fx.rois, state, moving, t)
                if writer is None:
                    writer = cv2.VideoWriter(a.out + "_annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (img.shape[1], img.shape[0]))
                writer.write(img)
    if writer is not None:
        writer.release()
    print(f"done: {int(prev.sum())} of {len(prev)} bays occupied at the end; files at {a.out}_*")


if __name__ == "__main__":
    main()
