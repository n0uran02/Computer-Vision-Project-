"""Per-bay features, occupancy classifier and temporal logic."""
import json
from collections import deque

import cv2
import numpy as np

from geometry import build_rois

FEATURES = ["edge_density", "tonal_spread"]


class Lens:
    """Optional lens undistortion from calibrate_lens.py output."""
    def __init__(self, path=None):
        self.data = json.load(open(path)) if path else None

    def __call__(self, frame):
        if self.data is None:
            return frame
        return cv2.undistort(frame, np.array(self.data["K"]), np.array(self.data["dist"]))


class FeatureExtractor:
    def __init__(self, cfg, shape):
        self.rois = build_rois(cfg)
        self.names = [n for n, _, _ in self.rois]
        h, w = shape[:2]

        def mask(poly):
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(np.array(poly, float).reshape(-1, 2)).astype(np.int32)], 1)
            if not m.any():
                raise ValueError("a bay lies outside the image")
            return m > 0
        self.masks = [mask(r) for _, _, r in self.rois]
        self.clahe = cv2.createCLAHE(2.0, (8, 8))

    def __call__(self, frame):
        # 1) edge density: cars have many edges, tarmac few. CLAHE lifts dark cars.
        grey = self.clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 50, 150) > 0
        # 2) tonal spread: mean |log brightness - bay median|. A car mixes glass, paint
        #    and shadow; tarmac is even. Taking logs turns a lighting change into a
        #    constant offset, and subtracting the bay's own median removes it.
        logb = np.log(cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
                      .astype(np.float32) + 8)
        out = []
        for m in self.masks:
            v = logb[m]
            out.append([edges[m].mean(), np.abs(v - np.median(v)).mean()])
        return np.array(out)


class MotionGate:
    """MOG2 background model: tells which bays have something moving in them now."""
    def __init__(self, masks, fps, bay_ratio=0.15, cut_diff=12):
        self.masks, self.bay_ratio, self.cut_diff = masks, bay_ratio, cut_diff
        self.prev = None
        self.history = int(10 * fps)
        self.reset()

    def reset(self):
        self.mog = cv2.createBackgroundSubtractorMOG2(self.history, 25, True)
        self.seen = 0

    def __call__(self, frame):
        fg = self.mog.apply(cv2.GaussianBlur(frame, (5, 5), 0)) == 255   # 127 = shadow
        self.seen += 1
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        cut = self.prev is not None and cv2.absdiff(small, self.prev).mean() > self.cut_diff
        self.prev = small
        if cut:                                 # whole view jumped: video cut or camera knock
            self.reset()
            return np.zeros(len(self.masks), bool), True
        if self.seen < 5:                       # model still warming up
            return np.zeros(len(self.masks), bool), False
        return np.array([fg[m].mean() > self.bay_ratio for m in self.masks]), False


class Classifier:
    """Logistic regression on the two cues; calibrated once per camera."""
    def __init__(self, mean, std, w, b, edge=0.1):
        self.mean, self.std, self.w, self.b = map(np.asarray, (mean, std, w, b))
        self.edge = float(edge)         # edge-only threshold, kept for comparison

    @classmethod
    def fit(cls, X, y):
        from sklearn.linear_model import LogisticRegression
        mean, std = X.mean(0), X.std(0)
        m = LogisticRegression().fit((X - mean) / std, y)
        return cls(mean, std, m.coef_[0], m.intercept_[0])

    @classmethod
    def load(cls, path):
        return cls(**json.load(open(path)))

    def save(self, path):
        d = {k: getattr(self, k).tolist() for k in ("mean", "std", "w", "b")}
        with open(path, "w") as f:
            json.dump({**d, "edge": self.edge}, f, indent=1)

    def __call__(self, X):
        return 1 / (1 + np.exp(-(((X - self.mean) / self.std) @ self.w + self.b)))


class Smoother:
    """Sliding majority vote, ignoring moments when something moves through the bay."""
    def __init__(self, n, fps, window_s=3.0, max_hold_s=10.0, gate=True):
        self.win = max(1, int(round(window_s * fps)))
        self.max_hold, self.gate, self.n = int(max_hold_s * fps), gate, n
        self.state = None
        self.clear()

    def clear(self):
        self.votes = [deque(maxlen=self.win) for _ in range(self.n)]
        self.held = np.zeros(self.n, int)

    def __call__(self, raw, moving, cut=False):
        raw = np.asarray(raw, bool)
        if cut or self.state is None:           # restart from what is visible now
            self.clear()
            self.state = raw.copy()
        for i in range(self.n):
            self.held[i] = self.held[i] + 1 if moving[i] else 0
            if self.gate and moving[i] and self.held[i] <= self.max_hold:
                continue
            v = self.votes[i]
            v.append(raw[i])
            if len(v) == self.win:
                share = sum(v) / len(v)
                if share >= 0.7:
                    self.state[i] = True
                elif share <= 0.3:
                    self.state[i] = False
        return self.state.copy()


def frames(path, target_fps=5):
    """Yield (time_s, frame) at about target_fps, plus the real rate used."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / target_fps)))
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                yield i / fps, f, fps / step
        i += 1
    cap.release()
