# -*- coding: utf-8 -*-
"""按线重建：skeleton（中轴）→ 沿中线量半宽 → 两侧偏移合成闭合带子。
块状的（不值得按线）退回外轮廓 + 规则几何识别。"""

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from skimage.morphology import skeletonize

SS = 3


# ---------------- 基础 ----------------
def load_mask(path, alpha_thr=150, color_thr=26):
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im)
    al = arr[:, :, 3]
    if al.min() < 250:
        m = ((al >= alpha_thr).astype(np.uint8)) * 255
        return m, arr
    rgb = arr[:, :, :3].astype(np.int16)
    corners = np.concatenate([
        rgb[:4, :4].reshape(-1, 3), rgb[:4, -4:].reshape(-1, 3),
        rgb[-4:, :4].reshape(-1, 3), rgb[-4:, -4:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    d = np.abs(rgb - bg).max(axis=2)
    return ((d > color_thr).astype(np.uint8)) * 255, arr


def _graph(sk):
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        return [q for q in ((p[0] + a, p[1] + b) for a, b in nb) if q in pts]
    return pts, nbrs


def branches(sk):
    """把骨架切成不含分叉的支路（每支 = 一条线）。"""
    pts, nbrs = _graph(sk)
    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p in pts if deg[p] != 2}
    seen = set()
    out = []
    for start in nodes:
        for first in nbrs(start):
            key = (start, first)
            if key in seen:
                continue
            path = [start]
            prev, cur = start, first
            seen.add(key)
            while True:
                path.append(cur)
                if cur in nodes:
                    seen.add((cur, prev))
                    break
                nxt = [q for q in nbrs(cur) if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            out.append(path)
    if not out:  # 纯环
        p = next(iter(pts))
        path = [p]
        prev, cur = None, p
        while True:
            nxt = [q for q in nbrs(cur) if q != prev]
            if not nxt or (nxt[0] == path[0] and len(path) > 2):
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        out.append(path)
    return out


def _rdp(pts, eps):
    if len(pts) < 3:
        return list(pts)
    a, b = np.array(pts[0], float), np.array(pts[-1], float)
    ab = b - a
    n = np.linalg.norm(ab)
    dmax, idx = -1.0, 0
    for i in range(1, len(pts) - 1):
        p = np.array(pts[i], float)
        r = p - a
        d = abs(ab[0] * r[1] - ab[1] * r[0]) / n if n > 1e-6 else float(np.hypot(*r))
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        return _rdp(pts[:idx + 1], eps)[:-1] + _rdp(pts[idx:], eps)
    return [pts[0], pts[-1]]


def ribbon(path, halfw, eps):
    """一条线 -> 闭合带子的 knots（左右各 N 个，含切线手柄）。"""
    px = [(p[1], p[0]) for p in path]          # (x, y)
    hw = [halfw[i] for i in range(len(path))]
    keep = _rdp(px, eps)
    pos = {}
    for i, q in enumerate(px):
        pos.setdefault(q, i)
    idxs = sorted({pos.get(q, 0) for q in keep})
    if len(idxs) < 2:
        return None
    left, right = [], []
    for j, i in enumerate(idxs):
        x, y = px[i]
        i0, i1 = idxs[max(0, j - 1)], idxs[min(len(idxs) - 1, j + 1)]
        tx, ty = px[i1][0] - px[i0][0], px[i1][1] - px[i0][1]
        L = (tx * tx + ty * ty) ** 0.5 or 1.0
        nx, ny = -ty / L, tx / L
        w = max(0.4, float(np.median([hw[max(0, i - 1)], hw[i], hw[min(len(hw) - 1, i + 1)]])))
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    ring = left + right[::-1]
    knots = []
    n = len(ring)
    for j, (x, y) in enumerate(ring):
        px_, py_ = ring[(j - 1) % n]
        nx_, ny_ = ring[(j + 1) % n]
        dx, dy = (nx_ - px_) / 3.0, (ny_ - py_) / 3.0
        knots.append([(x, y, 0), (x - dx, y - dy), (x + dx, y + dy), "smooth"])
    return knots


def blob_rings(mask_c, eps):
    """块状：外轮廓 + 内孔（简单折线简化，交给上层再做几何识别）。"""
    cnts, _ = cv2.findContours(mask_c, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = []
    for ci, c in enumerate(cnts):
        if len(c) < 8:
            continue
        ap = cv2.approxPolyDP(c, eps, True)
        k = [(float(p[0][0]), float(p[0][1])) for p in ap]
        if len(k) < 3:
            continue
        rings.append({"pts": k, "hole": (cv2.contourArea(c) < 0)})
    return rings


def classify(mask_c, sk):
    """带状 or 块状：L^2/A 越大越像带子。"""
    L = float(sk.sum())
    A = float(mask_c.sum())
    if A <= 0:
        return "blob", 0.0
    score = (L * L) / (A * (SS * SS))
    return ("line" if score >= 9.0 else "blob"), score


def line_spec(path, alpha_thr=150, color_thr=26, min_area=60, eps=None):
    m1, arr = load_mask(path, alpha_thr, color_thr)
    H0, W0 = m1.shape
    big = max(W0, H0)
    k = 3 if big <= 400 else (2 if big <= 700 else 1)
    H, W = H0 * k * (SS // 3), W0 * k * (SS // 3)
    scale = float(H) / H0
    m = cv2.resize(m1, (W, H), interpolation=cv2.INTER_CUBIC)
    m = (m > 127).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    layers = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area * scale * scale:
            continue
        cm = (lab == i).astype(np.uint8)
        sk = skeletonize(cm > 0)
        kind, score = classify(cm, sk)
        e = eps if eps else 1.6 * scale
        if kind == "line":
            for br in branches(sk):
                if len(br) < 6:
                    continue
                hw = [float(dist[p]) for p in br]
                kn = ribbon(br, hw, e)
                if kn and len(kn) >= 6:
                    layers.append({"name": "线%d" % (len(layers) + 1), "kind": "line",
                                   "score": score, "rings": [{"knots": kn, "hole": False}]})
        else:
            rings = blob_rings((cm * 255).astype(np.uint8), e)
            if rings:
                layers.append({"name": "块%d" % (len(layers) + 1), "kind": "blob",
                               "score": score, "rings": rings})
    return {"size": [W0, H0], "scale": scale, "layers": layers, "mask": m, "color": arr}


def _norm_poly(pts, W, H, k):
    return [(x / (W * k), y / (H * k)) for x, y in pts]


def render(spec, out_png, color=(64, 170, 255)):
    W0, H0 = spec["size"]
    sc = spec["scale"]
    canvas = np.zeros((H0 * 2, W0 * 2, 3), np.uint8)
    k = int(round(sc))
    for li, L in enumerate(spec["layers"]):
        col = [((color[i] + li * 47) % 255) for i in range(3)]
        for r in L["rings"]:
            pts = [(x / sc, y / sc) for x, y in r["pts"]] if "pts" in r else [
                (kn[0][0] / sc, kn[0][1] / sc) for kn in r["knots"]]
            pts = [(int(round(x * 2)), int(round(y * 2))) for x, y in pts]
            if len(pts) >= 3:
                cv2.fillPoly(canvas, [np.array(pts)], col)
    Image.fromarray(canvas).save(out_png)
    return out_png
