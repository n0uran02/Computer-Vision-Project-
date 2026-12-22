"""One-time bay marking for your own camera (needs a screen).

  python mark_bays.py --video data/mylot.mp4 --name mylot

Click the 4 corners of a bay on the ground, in this order: far-left, far-right,
near-right, near-left. Then press  o = occupied now  or  f = free now.
u = undo   s = save and quit   q = quit without saving
Writes configs/<name>.yaml and labels/<name>.csv (state during the first seconds).
"""
import argparse

import cv2
import numpy as np
import yaml


def save(name, video, bays, setup_s=10):
    """bays: list of (quad as 4 (x, y) points, occupied 0/1)."""
    cfg = {"video": video, "setup_seconds": setup_s,
           "rows": [{"name": "P", "lift": 0, "inset": [0.2, 0.1, 0.15],
                     "quads": [[float(v) for p in q for v in p] for q, _ in bays]}]}
    with open(f"configs/{name}.yaml", "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=None, sort_keys=False)
    with open(f"labels/{name}.csv", "w") as f:
        f.write("bay,start_s,end_s,occupied\n")
        for i, (_, o) in enumerate(bays):
            f.write(f"P{i + 1},0,{setup_s},{int(o)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    ok, frame = cv2.VideoCapture(a.video).read()
    if not ok:
        raise SystemExit("cannot read " + a.video)
    pts, bays = [], []
    cv2.namedWindow("bays", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("bays", lambda e, x, y, *_: pts.append((x, y))
                         if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    while True:
        img = frame.copy()
        for q, o in bays:
            cv2.polylines(img, [np.array(q, np.int32)], True, (0, 0, 255) if o else (0, 200, 0), 2)
        for p in pts:
            cv2.circle(img, p, 4, (0, 255, 255), -1)
        cv2.imshow("bays", img)
        k = cv2.waitKey(30) & 255
        if k in (ord("o"), ord("f")) and len(pts) == 4:
            bays.append((list(pts), k == ord("o")))
            pts.clear()
        elif k == ord("u"):
            pts.pop() if pts else (bays.pop() if bays else None)
        elif k == ord("s"):
            save(a.name, a.video, bays)
            print(f"saved {len(bays)} bays")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
