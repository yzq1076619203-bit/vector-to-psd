# -*- coding: utf-8 -*-
"""把整句四个字都描成"直线 + 三次贝塞尔"锚点，输出 rings JSON（供 _t_shape_from_knots 用）。"""
import json
import os
import sys

import cv2
import numpy as np

import os as _os
if _os.environ.get("UILAYER_PYLIBS"):
    sys.path.insert(0, _os.environ["UILAYER_PYLIBS"])
from PIL import Image

SS = 4
SRC = os.environ.get("ART", "")
OUT = os.environ.get("OUTJSON", r"E:\大肥鱼\data\ui\linearc_all.json")
PREVIEW = os.environ.get("PREVIEW", r"E:\大肥鱼\data\ui\_linearc_all_fill.png")

MIN_CH = int(float(os.environ.get("MIN_CH", 95)))
TOL_LINE = float(__import__("os").environ.get("TL", 1.2))
TOL_CURVE = float(__import__("os").environ.get("TC", 1.5))
RDP_EPS = 1.6
MIN_AREA = int(__import__("os").environ.get("MA", 12000))


def build_mask():
    im = np.asarray(Image.open(SRC).convert("RGB")).astype(np.float32)
    im4 = cv2.resize(im, (im.shape[1] * SS, im.shape[0] * SS), interpolation=cv2.INTER_CUBIC)
    mn = im4.min(axis=2)
    m = (mn > MIN_CH).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((int(__import__("os").environ.get("CK", SS * 5 + 1)),) * 2, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((int(__import__("os").environ.get("OK", SS * 3)),) * 2, np.uint8))
    m_raw = m.copy()
    if int(float(os.environ.get("GROW", 0))):
        # 只从"字身种子"往"够亮"的弱掩膜里连通生长：同笔画能长出去，装饰连不上就排除
        L4 = 0.299 * im4[:, :, 0] + 0.587 * im4[:, :, 1] + 0.114 * im4[:, :, 2]
        weak = (L4 > float(os.environ.get("WEAK_L", 120))).astype(np.uint8) * 255
        nw, labw = cv2.connectedComponents(weak, 8)
        keep_seed = set(np.unique(labw[m > 127]).tolist()) - {0}
        grown = np.zeros_like(weak)
        for k in keep_seed:
            grown[labw == k] = 255
        grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((int(__import__("os").environ.get("CK", SS * 5 + 1)),) * 2, np.uint8))
        grown = cv2.morphologyEx(grown, cv2.MORPH_OPEN, np.ones((int(__import__("os").environ.get("OK", SS * 3)),) * 2, np.uint8))
        print("grow: seeds=%d weak_comps=%d" % (len(keep_seed), nw - 1))
        m = grown
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    kept = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if a < MIN_AREA:
            continue
        if a / float(max(1, w * h)) < 0.12:
            continue
        keep[lab == i] = 255
        kept.append((a, int(stats[i, 0]), int(stats[i, 1]), w, h))
    kept.sort(key=lambda t: -t[0])
    print("kept components:", len(kept))
    for k in kept:
        print("  area=%d bbox=(%d,%d,%dx%d)" % k)
    # 把"字腔里的亮色小块"（比如星字日部里面的十字）也留下：先算被丢弃的小块，后面按"落在洞内"决定
    islands = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 6000 or a >= MIN_AREA:
            continue
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if a / float(max(1, w * h)) < 0.12:
            continue
        m2 = np.zeros_like(m)
        m2[lab == i] = 255
        islands.append(m2)
    print("candidate islands:", len(islands))
    return keep, islands, m_raw


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    return cv2.approxPolyDP(pts.reshape(-1, 1, 2).astype(np.int32), eps, False).reshape(-1, 2).astype(np.float64)


def dev_from_chord(pts, i, j):
    idx = [(i + k) % len(pts) for k in range((j - i) % len(pts) + 1)]
    P = pts[idx]
    a, b = P[0], P[-1]
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-6:
        return None
    n = np.array([-d[1], d[0]]) / L
    dev = np.abs((P - a) @ n)
    return float(dev.max()), idx


def fit_cubic(P):
    n = len(P) - 1
    t = np.linspace(0.0, 1.0, n + 1)
    A = np.zeros((2 * (n + 1), 2))
    b = np.zeros(2 * (n + 1))
    B0 = (1 - t) ** 3
    B1 = 3 * t * (1 - t) ** 2
    B2 = 3 * t * t * (1 - t)
    B3 = t ** 3
    for k in range(n + 1):
        p0, p3 = P[0], P[-1]
        base = B0[k] * p0 + B3[k] * p3
        A[2 * k, 0] = B1[k]
        A[2 * k + 1, 0] = 0.0
        A[2 * k, 1] = 0.0
        A[2 * k + 1, 1] = B1[k]
        A[2 * k, 0] = B1[k]
        A[2 * k + 1, 1] = B1[k]
        A[2 * k, 1] = 0.0
        A[2 * k + 1, 0] = 0.0
        A[2 * k, 0] = B1[k]
        A[2 * k, 1] = B2[k]
        A[2 * k + 1, 0] = B1[k]
        A[2 * k + 1, 1] = B2[k]
        b[2 * k] = P[k][0] - base[0]
        b[2 * k + 1] = P[k][1] - base[1]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    p1 = p0 + sol[0] * (p3 - p0)
    p2 = p0 + sol[1] * (p3 - p0)
    return p1, p2


def bez_err(P, p0, p1, p2, p3):
    n = len(P) - 1
    t = np.linspace(0.0, 1.0, n + 1)
    B0 = (1 - t) ** 3
    B1 = 3 * t * (1 - t) ** 2
    B2 = 3 * t * t * (1 - t)
    B3 = t ** 3
    Q = (np.outer(B0, p0) + np.outer(B1, p1) + np.outer(B2, p2) + np.outer(B3, p3))
    return float(np.abs(Q - P).max())


def fit_ring(pts, tol_line=None, tol_curve=None, rdp_eps=None):
    # 允许外部按"简化力度"覆盖（默认沿用模块常量）
    TL = TOL_LINE if tol_line is None else float(tol_line)
    TC = TOL_CURVE if tol_curve is None else float(tol_curve)
    RE = RDP_EPS if rdp_eps is None else float(rdp_eps)
    P = rdp(pts, RE * SS)
    n = len(P)
    knots = []
    i = 0
    guard = 0
    while i < n and guard < n * 4:
        guard += 1
        best = None
        # 直线：尽量拉长
        jmax = min(n - 1, i + max(3, n // 3))
        for j in range(i + 2, jmax + 1):
            res = dev_from_chord(P, i, j)
            if res is None:
                break
            dev, idx = res
            if dev <= TL * SS:
                best = ("line", j, idx)
            else:
                break
        if best is None and i + 2 <= n - 1:
            for j in range(i + 2, min(n - 1, i + max(3, n // 3)) + 1):
                seg = P[i:j + 1]
                if len(seg) < 3:
                    continue
                p1, p2 = fit_cubic(seg)
                err = bez_err(seg, seg[0], p1, p2, seg[-1])
                if err <= TC * SS:
                    best = ("curve", j, (p1, p2))
                    break
        if best is None:
            best = ("line", min(i + 1, n - 1), None)
        kind, j, extra = best
        if kind == "line":
            knots.append([tuple(P[i]), None, None, "corner"])
            i = j
        else:
            p1, p2 = extra
            knots.append([tuple(P[i]), None, tuple(p1), "curve"])
            knots.append([tuple(P[j]), tuple(p2), None, "curve"])
            i = j
        if i >= n - 1:
            break
    if not knots:
        return []
    knots[-1][2] = None if knots[-1][3] == "corner" else knots[-1][2]
    return knots


def main():
    mask, islands, m_raw = build_mask()
    # 字腔里的亮块：只保留"质心落在某个洞内"的，避免把外面的星芒/弧线带进来
    cont0, hier0 = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier0 = hier0[0] if hier0 is not None else None
    holes = []
    if hier0 is not None:
        for idx, c in enumerate(cont0):
            if hier0[idx][3] >= 0:
                holes.append(c)
    added = 0
    keep_ids = [int(x) for x in os.environ.get("KEEP_ISLANDS", "").replace(",", " ").split() if x.strip()]
    for i, isl in enumerate(islands):
        if i in keep_ids:
            mask = np.maximum(mask, isl)
            added += 1
            print("forced island %d kept" % i)
    for isl in islands:
        ys, xs = np.where(isl > 0)
        if len(xs) == 0:
            continue
        cxy = (float(xs.mean()), float(ys.mean()))
        inside = False
        for hc in holes:
            if cv2.pointPolygonTest(hc, cxy, False) > 0:
                inside = True
                break
        if inside:
            mask = np.maximum(mask, isl)
            added += 1
    print("islands added into holes:", added)

    # 人工白名单：直接按 bbox 把原图亮区补进来（1x 坐标，逗号分隔，分号隔开多个框）
    rects = os.environ.get("EXTRA_RECTS", "")
    for part in [x for x in rects.split(";") if x.strip()]:
        x0, y0, x1, y1 = [int(round(float(v) * SS)) for v in part.split(",")]
        patch = np.zeros_like(mask)
        patch[y0:y1, x0:x1] = m_raw[y0:y1, x0:x1]
        mask = np.maximum(mask, patch)
        print("extra rect kept:", part)

    cont, hier = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    hier = hier[0] if hier is not None else None
    rings = []
    for idx, c in enumerate(cont):
        # 用嵌套深度判断是外轮廓还是字腔（奇数层=洞）
        depth = 0
        if hier is not None:
            p = int(hier[idx][3])
            while p >= 0:
                depth += 1
                p = int(hier[p][3])
        is_hole = (depth % 2) == 1
        area = abs(cv2.contourArea(c))
        if area < 1200:
            continue
        pts = c.reshape(-1, 2).astype(np.float64)
        knots = fit_ring(pts)
        if len(knots) < 3:
            continue
        rings.append({"hole": is_hole, "area": area, "knots": knots})
    total = sum(len(r["knots"]) for r in rings)
    print("rings:", len(rings), "knots:", total)
    if int(float(os.environ.get("SMOOTH", 0))):
        sys.path.insert(0, r"E:\大肥鱼\tools")
        from outline_smooth import smooth_ring, ring_stats
        rings = [smooth_ring(r) for r in rings]
        nk, nc = ring_stats(rings)
        print("smoothed: knots %d corner %d" % (nk, nc))
    json.dump({"ss": SS, "size": [int(mask.shape[1] // SS), int(mask.shape[0] // SS)], "rings": rings},
              open(OUT, "w", encoding="utf-8"), default=lambda o: o.tolist() if hasattr(o, "tolist") else o)

    # 填充预览：用多边形近似画出来，和原图比
    canvas = np.zeros((mask.shape[0], mask.shape[1]), np.uint8)
    for r in rings:
        pts = np.array([[k[0][0], k[0][1]] for k in r["knots"]], np.int32)
        if r["hole"]:
            cv2.fillPoly(canvas, [pts], 0)
        else:
            cv2.fillPoly(canvas, [pts], 255)
    ref = (mask > 127)
    got = (canvas > 127)
    inter = np.logical_and(ref, got).sum()
    union = np.logical_or(ref, got).sum()
    print("fill IoU: %.4f" % (inter / float(union)))
    small = cv2.resize(canvas, (mask.shape[1] // SS, mask.shape[0] // SS), interpolation=cv2.INTER_AREA)
    Image.fromarray(small).save(PREVIEW)


if __name__ == "__main__":
    main()
