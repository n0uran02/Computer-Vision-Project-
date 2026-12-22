"""Optional one-time lens calibration from chessboard photos (same camera, same zoom).

  python calibrate_lens.py "calib/*.jpg" --cols 9 --rows 6 --out configs/lens.json

cols/rows = inner corners. Then add  lens: configs/lens.json  to the camera's YAML
BEFORE marking bays, and mark them on an undistorted frame.
"""
import argparse
import glob
import json

import cv2
import numpy as np


def calibrate(images, cols, rows):
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    O, I, size = [], [], None
    for img in images:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, c = cv2.findChessboardCorners(g, (cols, rows))
        if ok:
            c = cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (3, 40, 1e-3))
            O.append(obj); I.append(c); size = g.shape[::-1]
    if len(O) < 5:
        raise SystemExit(f"board found in only {len(O)} photos; need at least 5, ideally 15")
    rms, K, dist, _, _ = cv2.calibrateCamera(O, I, size, None, None)
    return rms, K, dist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out", default="configs/lens.json")
    a = ap.parse_args()
    rms, K, dist = calibrate([cv2.imread(p) for p in sorted(glob.glob(a.images))], a.cols, a.rows)
    json.dump({"K": K.tolist(), "dist": dist.tolist(), "rms_px": rms}, open(a.out, "w"), indent=1)
    print(f"RMS reprojection error {rms:.3f} px -> {a.out}")
