# -*- coding: utf-8 -*-
"""轮廓后处理：把折线锚点整理成"平滑点优先"的曲线锚点。

规则（商羊 2026-12-04 定的口径）：
  - 默认平滑点，自动写切线手柄（长度 = 相邻间距 * HANDLE_RATIO）
  - 只有转角 > ANG_MAX 才保留角点
  - 可选轻度 fairing（只动非角点，幅度很小）
knot 结构与 _t_linearc_all 一致：[anchor[x,y], in|[None], out|[None], "corner"|"curve"]
"""
import numpy as np

ANG_MAX = 62.0
FAIR_ROUNDS = 2
HANDLE_RATIO = 0.33


def smooth_ring(ring, ang_max=ANG_MAX, fair=FAIR_ROUNDS, handle_ratio=HANDLE_RATIO):
    knots = ring.get("knots") or []
    n = len(knots)
    if n < 3:
        return ring
    P = np.array([k[0] for k in knots], np.float64)

    ang = np.zeros(n)
    for i in range(n):
        a = P[i] - P[(i - 1) % n]
        b = P[(i + 1) % n] - P[i]
        la, lb = float(np.hypot(*a)), float(np.hypot(*b))
        if la < 1e-6 or lb < 1e-6:
            ang[i] = 180.0
            continue
        ang[i] = float(np.degrees(np.arccos(float(np.clip(float(a @ b) / (la * lb), -1.0, 1.0)))))
    corner = ang > ang_max

    for _ in range(fair):
        Q = P.copy()
        for i in range(n):
            if corner[i]:
                continue
            Q[i] = 0.5 * P[i] + 0.25 * (P[(i - 1) % n] + P[(i + 1) % n])
        P = Q

    out = []
    for i in range(n):
        p = P[i]
        if corner[i]:
            out.append([[float(p[0]), float(p[1])], None, None, "corner"])
            continue
        a, b = P[(i - 1) % n], P[(i + 1) % n]
        t = b - a
        lt = float(np.hypot(*t))
        if lt < 1e-6:
            out.append([[float(p[0]), float(p[1])], None, None, "corner"])
            continue
        t = t / lt
        h = min(float(np.hypot(*(p - a))), float(np.hypot(*(b - p)))) * handle_ratio
        hin, hout = p - t * h, p + t * h
        out.append([[float(p[0]), float(p[1])],
                    [float(hin[0]), float(hin[1])],
                    [float(hout[0]), float(hout[1])], "curve"])
    return {"hole": ring.get("hole", False), "knots": out}


def ring_stats(rings):
    nk = sum(len(r["knots"]) for r in rings)
    nc = sum(1 for r in rings for k in r["knots"] if k[3] == "corner")
    return nk, nc
