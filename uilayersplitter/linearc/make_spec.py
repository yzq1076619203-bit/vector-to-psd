# -*- coding: utf-8 -*-
r"""为 _t_shape_layers.py 生成分层 spec：字形层（旧口径）+ 自由曲线层（A2 平滑）。"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os as _os
if _os.environ.get("UILAYER_PYLIBS"):
    sys.path.insert(0, _os.environ["UILAYER_PYLIBS"])
sys.path.insert(0, r"E:\大肥鱼\tools")

import cv2
import numpy as np
from PIL import Image, ImageDraw

try:
    from . import linearc_all as LL
except Exception:
    import linearc_all as LL
from outline_smooth import ring_stats, smooth_ring

ART = os.environ.get("ART", "")
LETTER_JSON = os.environ.get("LETTER", r"E:/大肥鱼/data/ui/linearc_all.json")
OUT_SPEC = os.environ.get("OUTSPEC", r"E:/大肥鱼/data/ui/layers_spec.json")
MIN_AREA_1X = 2500
LUM_MIN = 90
SS = 4


def rasterize_rings(rings, W, H):
    m = np.zeros((H, W), np.uint8)
    for r in rings:
        pts = [(k[0][0], k[0][1]) for k in r["knots"]]
        if len(pts) < 3:
            continue
        one = Image.new("L", (W, H), 0)
        ImageDraw.Draw(one).polygon(pts, fill=255)
        m = np.bitwise_xor(m, np.asarray(one))
    return m


def main():
    d = json.load(open(LETTER_JSON, encoding="utf-8"))
    ss = float(d["ss"])
    W, H = d["size"]
    letters = d["rings"]
    nk, nc = ring_stats(letters)
    print("字形 rings %d knots %d corner %d" % (len(letters), nk, nc))

    W4, H4 = W * SS, H * SS
    img = np.asarray(Image.open(ART).convert("RGB")).astype(np.float32)
    lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    bright4 = cv2.resize((lum > LUM_MIN).astype(np.uint8) * 255, (W4, H4), interpolation=cv2.INTER_NEAREST)
    letters4 = rasterize_rings(letters, W4, H4)
    letters4 = cv2.dilate(letters4, np.ones((9, 9), np.uint8))
    cand = cv2.bitwise_and(bright4, cv2.bitwise_not(letters4))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    items = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA]) / (SS * SS)
        if a < MIN_AREA_1X:
            continue
        items.append((int(stats[i, cv2.CC_STAT_AREA]), i,
                      [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])]))
    items.sort(reverse=True)
    print("自由曲线候选:", [(round(a / 16), bb) for a, _, bb in items])

    layers = [{"name": "字形", "rings": letters}]
    for k, (a, i, bb) in enumerate(items, 1):
        sub = (lab[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]] == i).astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cont, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cont:
            continue
        c = max(cont, key=cv2.contourArea)
        pts = c.reshape(-1, 2).astype(np.float64)
        pts[:, 0] += bb[0]
        pts[:, 1] += bb[1]
        knots = LL.fit_ring(pts)
        if len(knots) < 3:
            print("  块%d fit 失败, 改用折线" % k)
            knots = [[[float(p[0]), float(p[1])], None, None, "corner"] for p in LL.rdp(pts, 12.0)]
        ring = smooth_ring({"hole": False, "knots": knots})
        rk, rc = ring_stats([ring])
        print("  自由曲线%d area=%d knots=%d corner=%d" % (k, a / 16, rk, rc))
        layers.append({"name": "自由曲线%d" % k, "rings": [ring]})

    json.dump({"ss": ss, "size": [W, H], "layers": layers},
              open(OUT_SPEC, "w", encoding="utf-8"), ensure_ascii=False,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else o)
    print("spec ->", OUT_SPEC, "layers:", [l["name"] for l in layers])


if __name__ == "__main__":
    main()
