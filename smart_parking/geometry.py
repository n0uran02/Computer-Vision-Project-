"""Camera calibration and bay geometry (runs once per camera)."""
import cv2
import numpy as np
import yaml



def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def fit_homography(cfg):
    """Ground grid (bay units) -> image pixels, from the clicked reference points.

    Returns H and the per-point reprojection error in pixels.
    """
    pts = np.array(cfg["calibration"]["points"], np.float64)   # col, depth, x, y
    ground, image = pts[:, :2], pts[:, 2:]
    H, _ = cv2.findHomography(ground, image, 0)
    proj = cv2.perspectiveTransform(ground[None], H)[0]
    return H, np.linalg.norm(proj - image, axis=1)


def build_bays(cfg):
    """Return [(bay_id, quad)], quad = far-left, far-right, near-right, near-left."""
    bays = []
    H = fit_homography(cfg)[0] if "calibration" in cfg else None
    for row in cfg["rows"]:
        if "grid" in row:                       # generated from the homography
            g = row["grid"]
            for k, c in enumerate(range(g["cols"][0], g["cols"][1])):
                q = np.array([[c, g["depth"][0]], [c + 1, g["depth"][0]],
                              [c + 1, g["depth"][1]], [c, g["depth"][1]]], float)
                quad = cv2.perspectiveTransform(q[None], H)[0]
                bays.append((f"{row['name']}{k + 1}", quad))
        elif "lines" in row:                    # painted dividers: x_far,y_far,x_near,y_near
            L = row["lines"]
            for k in range(len(L) - 1):
                a, b = L[k], L[k + 1]
                bays.append((f"{row['name']}{k + 1}", np.array(
                    [[a[0], a[1]], [b[0], b[1]], [b[2], b[3]], [a[2], a[3]]], float)))
        else:                                   # free-hand quads
            for k, q in enumerate(row["quads"]):
                bays.append((f"{row['name']}{k + 1}", np.array(q, float).reshape(4, 2)))
    skip = set(cfg.get("skip", []))
    return [(n, q) for n, q in bays if n not in skip]


def inset(quad, mx, top, bottom):
    """Shrink a bay so painted lines and the neighbouring row stay outside it."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(unit, quad.astype(np.float32))
    inner = np.array([[mx, top], [1 - mx, top], [1 - mx, 1 - bottom], [mx, 1 - bottom]], np.float32)
    return cv2.perspectiveTransform(inner[None], H)[0]


def build_rois(cfg):
    """Measurement polygon for every bay: inset, then lifted by the row's `lift` px.

    A car's body projects vertically above its ground footprint, and front-row
    cars hide the near part of the row behind, so we look slightly higher.
    """
    defaults = {"lift": 0, "inset": [0.15, 0.1, 0.1]}
    rowcfg = {r["name"]: {**defaults, **r} for r in cfg["rows"]}
    out = []
    for name, quad in build_bays(cfg):
        r = rowcfg[name.rstrip("0123456789")]
        roi = inset(quad, *r["inset"])
        roi[:, 1] -= r["lift"]
        out.append((name, quad, roi))
    return out
