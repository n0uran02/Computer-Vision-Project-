"""Calibrate the classifier for a camera and measure every stage against hand labels.

  python evaluate.py --config configs/lot1.yaml --labels labels/lot1.csv --mode bays
  python evaluate.py --config configs/lot1.yaml --labels labels/lot1.csv --mode setup
  python evaluate.py --config configs/lot2.yaml --labels labels/lot2.csv --mode transfer --model models/lot1.json

--mode bays      leave-one-bay-out: every bay is judged by a model that never saw it.
--mode setup     real use: learn from the labels of the first `setup_seconds` only,
                 save the model, score the rest of the clip.
--mode transfer  use a model from another camera unchanged.
"""
import argparse
import csv
import json

import cv2
import numpy as np

from geometry import load_config
from pipeline import Classifier, FeatureExtractor, MotionGate, Smoother, Lens, frames


def read_labels(path, names, times):
    Y = np.full((len(times), len(names)), -1)          # -1 = not scored
    for r in csv.DictReader(open(path)):
        if r["bay"] in names and r["occupied"] != "ignore":
            t = (times >= float(r["start_s"])) & (times < float(r["end_s"]))
            Y[t, names.index(r["bay"])] = int(r["occupied"])
    return Y


def mog2_only(frs, masks, init, learn_s, fps):
    """Baseline: freeze MOG2 after learn_s; a changed bay has flipped its start state."""
    mog = cv2.createBackgroundSubtractorMOG2(500, 25, True)
    out = []
    for i, f in enumerate(frs):
        fg = mog.apply(cv2.GaussianBlur(f, (5, 5), 0),
                       learningRate=-1 if i < learn_s * fps else 0) == 255
        changed = np.array([fg[m].mean() > 0.5 for m in masks])
        out.append(init ^ changed if i >= learn_s * fps else init)
    return np.array(out)


def run_smoother(raw, moving, cuts, fps, gate, use_cuts):
    s = Smoother(raw.shape[1], fps, gate=gate)
    return np.array([s(r, m, c and use_cuts) for r, m, c in zip(raw, moving, cuts)])


def metrics(P, Y):
    k = Y >= 0
    p, y = P[k].astype(bool), Y[k].astype(bool)
    tp, tn, fp, fn = (p & y).sum(), (~p & ~y).sum(), (p & ~y).sum(), (~p & y).sum()
    flips = int((P[1:] != P[:-1]).sum())
    scored = np.flatnonzero(k.any(1))
    count_err = [abs(int(P[t][k[t]].sum()) - int(Y[t][k[t]].sum())) for t in scored]
    return dict(accuracy=(tp + tn) / k.sum(), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), state_changes=flips,
                count_mae=float(np.mean(count_err)), tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", default="models/lot1.json")
    ap.add_argument("--mode", choices=["bays", "setup", "transfer"], default="setup")
    ap.add_argument("--out", help="write the results table as JSON")
    a = ap.parse_args()
    cfg = load_config(a.config)
    lens, fx, gate = Lens(cfg.get("lens")), None, None
    T, X, M, C, frs = [], [], [], [], []
    for t, f, fps in frames(cfg["video"]):
        f = lens(f)
        if fx is None:
            fx = FeatureExtractor(cfg, f.shape)
            gate = MotionGate(fx.masks, fps)
        m, cut = gate(f)
        T.append(t); X.append(fx(f)); M.append(m); C.append(cut); frs.append(f)
    T, X, M = np.array(T), np.array(X), np.array(M)
    Y = read_labels(a.labels, fx.names, T)
    if (Y < 0).all(0).any():
        raise SystemExit("unlabelled bays: " + str([n for n, u in zip(fx.names, (Y < 0).all(0)) if u]))
    n = len(fx.names)
    print(f"{len(T)} frames at {fps:.0f} fps, {n} bays, cuts at {[round(float(T[i]), 1) for i in np.flatnonzero(C)]} s")

    ths = np.linspace(.02, .4, 96)

    def best_edge(k):
        return float(ths[np.argmax([((X[..., 0][k] > h) == Y[k]).mean() for h in ths])])

    Yall = Y.copy()
    if a.mode == "bays":
        edge, prob = np.zeros((len(T), n), bool), np.zeros((len(T), n))
        for j in range(n):
            k = Y >= 0
            k[:, j] = False
            edge[:, j] = X[:, j, 0] > best_edge(k)
            prob[:, j] = Classifier.fit(X[k], Y[k])(X[:, j])
    elif a.mode == "setup":
        k = (Y >= 0) & (T < cfg["setup_seconds"])[:, None]
        if len(np.unique(Y[k])) < 2:
            raise SystemExit("setup needs at least one free and one occupied bay")
        model = Classifier.fit(X[k], Y[k])
        model.edge = best_edge(k)
        model.save(a.model)
        edge, prob = X[..., 0] > model.edge, model(X)
        Y[T < cfg["setup_seconds"]] = -1            # never score the frames we learnt from
        if (Y < 0).all():
            print(f"model saved to {a.model}; no labels after setup, so nothing to score")
            return
    else:
        model = Classifier.load(a.model)
        edge, prob = X[..., 0] > model.edge, model(X)
    raw = prob > 0.5
    first = np.array([Yall[:, j][Yall[:, j] >= 0][0] for j in range(n)]).astype(bool)

    results = {
        "MOG2 only (given the true start state)": mog2_only(frs, fx.masks, first, 5, fps),
        "Edge density, one threshold": edge,
        "Edge density + tonal spread": raw,
        "  + temporal smoothing": run_smoother(raw, M, C, fps, False, False),
        "  + MOG2 motion gate and cut reset (final)": run_smoother(raw, M, C, fps, True, True),
    }
    table = {}
    print(f"{'method':45s} {'acc':>6} {'prec':>6} {'recall':>6} {'changes':>8} {'count MAE':>9}")
    for name, P in results.items():
        r = table[name.strip()] = metrics(P, Y)
        print(f"{name:45s} {r['accuracy']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} {r['state_changes']:8d} {r['count_mae']:9.2f}")
    k = Y >= 0
    P = results["  + MOG2 motion gate and cut reset (final)"]
    err = {fx.names[j]: round(float((P[:, j] != Y[:, j])[k[:, j]].mean()), 3) for j in range(n)}
    print("bays with errors (final):", {b: e for b, e in err.items() if e})
    for j in range(n):
        for i in np.flatnonzero(P[1:, j] != P[:-1, j]):
            print(f"  {T[i + 1]:6.1f}s {fx.names[j]} -> {'occupied' if P[i + 1, j] else 'free'}")
    if a.out:
        json.dump({"stages": table, "bay_error": err}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
