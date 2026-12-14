# -*- coding: utf-8 -*-
"""ui2psd 核心：一张图 -> 分层形状 PSD。

流程：读图(RGBA) -> 取实体掩膜(alpha 或与底色色差) -> 4 倍超采样描轮廓
      -> 直线+三次贝塞尔拟合 -> 平滑锚点 -> 按位置角色分组 -> 写多图层形状 PSD

依赖：numpy / opencv-python / Pillow / psd-tools / scikit-image。
写 PSD 用包内自带的形状层模板 assets/template.psd（也可用 UILAYER_TEMPLATE 指定）。
"""
import copy
import io
import json
import os
import struct
import sys

import numpy as np

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_PKG_DIR, os.path.join(_PKG_DIR, "linearc"), os.environ.get("UILAYER_PYLIBS", "")):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
from PIL import Image, ImageChops  # noqa: E402

CACHE = os.path.join(os.environ.get("UILAYER_CACHE") or
                     os.path.join(os.path.expanduser("~"), ".ui-layer-splitter"), "templates")
MASTER_TPL = os.path.join(_PKG_DIR, "assets", "template.psd")
if not os.path.exists(MASTER_TPL):  # PyInstaller onefile/onedir
    _mei = getattr(sys, "_MEIPASS", "")
    for _cand in (os.path.join(_mei, "uilayersplitter", "assets", "template.psd"),
                  os.path.join(_mei, "assets", "template.psd")):
        if _cand and os.path.exists(_cand):
            MASTER_TPL = _cand
            break
PYLIBS = os.environ.get("UILAYER_PYLIBS", "")


# ---------------------------------------------------------------- 掩膜
def load_rgba(path):
    im = Image.open(path)
    return im.convert("RGBA")


def build_mask(im, alpha_thr=150, color_thr=26, ss=4):
    """返回 4 倍超采样的二值掩膜(0/255)。

    关键：先把"连续值"（alpha 或色差）放大到 4 倍再卡阈值，边缘才是亚像素平滑的；
    反过来先二值化再放大，会得到方块边缘、细线整条丢失。
    """
    W, H = im.size
    arr = np.asarray(im).astype(np.float32)
    al = arr[:, :, 3]
    use_alpha = float(al.min()) < 250
    if use_alpha:
        base = al
        thr = float(alpha_thr)
    else:
        blocks = [arr[:4, :4], arr[:4, -4:], arr[-4:, :4], arr[-4:, -4:]]
        corners = np.concatenate([b.reshape(-1, b.shape[-1]) for b in blocks], axis=0)
        bg = np.median(corners[:, :3], axis=0)
        base = np.abs(arr[:, :, :3] - bg).sum(axis=2)
        thr = float(color_thr)

    big = cv2.resize(base, (W * ss, H * ss), interpolation=cv2.INTER_CUBIC)
    m4 = (big >= thr).astype(np.uint8) * 255
    m4 = cv2.morphologyEx(m4, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m4 = cv2.morphologyEx(m4, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m4, use_alpha


def components(m4, ss, min_area=55, max_count=600):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m4, 8)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA] / (ss * ss)
        if a < min_area:
            continue
        out.append(dict(i=i, area=a,
                        x=stats[i, cv2.CC_STAT_LEFT] / ss, y=stats[i, cv2.CC_STAT_TOP] / ss,
                        w=stats[i, cv2.CC_STAT_WIDTH] / ss, h=stats[i, cv2.CC_STAT_HEIGHT] / ss,
                        cx=cents[i][0] / ss, cy=cents[i][1] / ss))
    out.sort(key=lambda c: -c["area"])
    if max_count and len(out) > max_count:
        for c in out[max_count:]:
            c["tiny"] = True
        out = out[:max_count]
    return out


ROLE_RULES = [
    ("顶部装饰", lambda c, W, H, cm: c["cy"] < H * 0.34),
    ("底部装饰", lambda c, W, H, cm: c["cy"] > H * 0.66),
    ("左侧装饰", lambda c, W, H, cm: c["cx"] < W * 0.33),
    ("右侧装饰", lambda c, W, H, cm: c["cx"] > W * 0.67),
    ("中点缀", lambda c, W, H, cm: c["area"] < 260),
    ("中部主体", lambda c, W, H, cm: True),
]


def classify(comps, W, H, max_layers=6):
    """按位置角色分组成图层；面积占比过小的并到点缀层。"""
    main = max(comps, key=lambda c: c["area"]) if comps else None
    groups = {}
    tiny = []
    for c in comps:
        if c is not main and c["area"] < max(120, main["area"] * 0.02 if main else 120):
            tiny.append(c)
            continue
        for name, rule in ROLE_RULES:
            if name == "中点缀":
                continue
            if rule(c, W, H, main):
                groups.setdefault(name, []).append(c)
                break
    if tiny:
        groups.setdefault("点缀", []).extend(tiny)
    # 太多层就合并
    while len(groups) > max_layers:
        small = min(groups.items(), key=lambda kv: sum(c["area"] for c in kv[1]))
        others = [kv for kv in groups.items() if kv[0] == small[0]][0]
        groups.pop(small[0])
        groups.setdefault("其他", []).extend(others[1])
    return groups


# ---------------------------------------------------------------- 拟合
def ellipse_ring(cx, cy, rx, ry, angle_deg=0.0, s=0.5523):
    """4 锚点的真椭圆（旋转用 angle_deg）。"""
    a = np.radians(angle_deg)
    ca, sa = np.cos(a), np.sin(a)

    def rot(u, v):
        return (cx + u * ca - v * sa, cy + u * sa + v * ca)

    hx, hy = rx * s, ry * s
    # 四个极值点：上(cx, cy-ry) 右 下 左，手柄沿切线
    specs = [
        ((0, -ry), (-hx, 0), (hx, 0)),
        ((rx, 0), (0, -hy), (0, hy)),
        ((0, ry), (hx, 0), (-hx, 0)),
        ((-rx, 0), (0, hy), (0, -hy)),
    ]
    knots = []
    for (u, v), (iu, iv), (ou, ov) in specs:
        p = rot(u, v)
        pi = rot(u + iu, v + iv)
        po = rot(u + ou, v + ov)
        knots.append([[p[0], p[1]], [pi[0], pi[1]], [po[0], po[1]], "curve"])
    return {"hole": False, "knots": knots, "geom": "ellipse"}


def rect_ring(pts):
    """4 个角点的折线（矩形/平行四边形）。"""
    knots = [[[float(p[0]), float(p[1])], None, None, "corner"] for p in pts]
    return {"hole": False, "knots": knots, "geom": "poly"}


def try_rect(cnt, ss):
    """轮廓像不像矩形：像就返回 4 锚点矩形，否则 None。"""
    if len(cnt) < 12:
        return None
    peri = cv2.arcLength(cnt, True)
    if peri < 16 * ss:
        return None
    ap = cv2.approxPolyDP(cnt, 0.02 * peri, True).reshape(-1, 2)
    if len(ap) != 4:
        return None
    a_cnt = abs(cv2.contourArea(cnt))
    a_poly = abs(cv2.contourArea(ap.astype(np.float32)))
    if a_cnt < 1 or not (0.96 <= a_poly / a_cnt <= 1.04):
        return None
    pts = ap.astype(np.float64)
    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 2 or n2 < 2:
            return None
        ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))
        if not (78 <= ang <= 102):
            return None
    return rect_ring([tuple(p) for p in pts])


def try_ellipse(cnt, ss, tol=0.90):
    """轮廓像不像椭圆：像就返回 4 锚点椭圆，否则 None。"""
    if len(cnt) < 20:
        return None
    (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(cnt)
    rx, ry = ax1 / 2.0, ax2 / 2.0
    if rx < 2 or ry < 2:
        return None
    tgt = np.zeros((int(ry * 4 + 20), int(rx * 4 + 20)), np.uint8)
    area_c = cv2.contourArea(cnt)
    area_e = np.pi * rx * ry
    if area_e <= 0:
        return None
    ratio = area_c / area_e
    if not (0.92 <= ratio <= 1.08):
        return None
    # 轮廓点到拟合椭圆的偏差
    cntf = cnt.reshape(-1, 2).astype(np.float64)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    dx, dy = cntf[:, 0] - cx, cntf[:, 1] - cy
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    r = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    dev = np.abs(r - 1.0)
    if np.percentile(dev, 90) > (1.0 - tol):
        return None
    return ellipse_ring(cx, cy, rx, ry, ang)


SIMPLE_LEVELS = {
    # 简化力度 0..3 → (直线容差, 曲线容差, 抽稀容差)  单位：超采样前的像素
    0: (0.8, 1.0, 0.8),   # 还原
    1: (1.2, 1.4, 1.2),   # 差不多
    2: (1.8, 2.0, 1.8),   # 一般般（默认）
    3: (2.8, 3.2, 2.8),   # 敷衍
}
SIMPLE_LABELS = {0: "还原", 1: "差不多", 2: "一般般", 3: "敷衍"}


def trace_group(sel, ss, do_smooth=True, geometry=True, simplify=2, k=1.0):
    try:  # 包内相对导入（pip / PyInstaller 打包后用这条）
        from .linearc.linearc_all import fit_ring
    except Exception:  # 直接跑脚本时
        from linearc_all import fit_ring
    from outline_smooth import smooth_ring
    tl, tc, re_ = SIMPLE_LEVELS.get(int(simplify), SIMPLE_LEVELS[2])
    # 内部放大 k 倍后，同一份容差在原图上就是 tl*k 像素；按 k 放宽可让锚点数基本不变
    tl, tc, re_ = tl * k, tc * k, re_ * k
    m = (sel.astype(np.uint8) * 255)
    cont, hier = cv2.findContours(m, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    depth = []
    for i in range(len(cont)):
        d, p = 0, hier[i][3]
        while p != -1:
            d += 1
            p = hier[p][3]
        depth.append(d)
    rings = []
    for i, c in enumerate(cont):
        area = cv2.contourArea(c)
        if area < 40:
            continue
        # 轮廓点太多时先抽稀采样，否则直线/曲线拟合是 O(n^2)，花纹图会跑到天荒地老
        if len(c) > 900:
            step = len(c) // 900 + 1
            c = np.ascontiguousarray(c[::step])
        if geometry and depth[i] % 2 == 0:
            gg = try_rect(c, ss)
            if gg is not None:
                rings.append(gg)
                continue
            el = try_ellipse(c, ss)
            if el is not None:
                rings.append(el)
                continue
        knots = fit_ring(c, tol_line=tl, tol_curve=tc, rdp_eps=re_)
        if not knots or len(knots) < 3:
            continue
        ring = {"hole": depth[i] % 2 == 1, "knots": knots}
        if do_smooth:
            ring = smooth_ring(ring)
            ring["hole"] = depth[i] % 2 == 1
        rings.append(ring)
    rings.sort(key=lambda r: r["hole"])
    return rings


def _color_groups(m4, ss, W, H, max_layers=6, min_area=55):
    """按颜色分块：先 k-means 定几个主色，再按连通块的主流色归组。"""
    lab = cv2.connectedComponentsWithStats(m4, 8)
    n = lab[0]
    if n <= 1:
        return {}
    labels = lab[1]
    comps = components(m4, ss, min_area)
    if not comps:
        return {}
    K = int(max(2, min(8, max_layers)))
    src = _LAST_IMG
    arr = np.asarray(src).astype(np.float32)
    mask = m4 > 127
    pix = arr[:, :, :3][mask]
    if len(pix) < K * 20:
        return {}
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(pix.reshape(-1, 3), K, None, crit, 3,
                               cv2.KMEANS_PP_CENTERS)
    groups = {}
    for c in comps:
        sel = labels == c["i"]
        cols = arr[:, :, :3][sel]
        if len(cols) == 0:
            continue
        mean = cols.mean(axis=0)
        d = np.linalg.norm(centers - mean, axis=1)
        k = int(np.argmin(d))
        rgb = centers[k].astype(int)
        name = "色块%02d_%02x%02x%02x" % (k + 1, rgb[0], rgb[1], rgb[2])
        groups.setdefault(name, []).append(c)
    return groups


def measure_stroke(im, alpha_thr=150, color_thr=26):
    """量一下图里最细的线有多粗（像素）。细线太细就先放大再拆。"""
    m1, _ = build_mask(im, alpha_thr, color_thr, ss=1)
    m = (m1 > 127).astype(np.uint8)
    if int(m.sum()) < 50:
        return 0.0
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    try:
        sk = m.astype(bool)
        sk = cv2.ximgproc.thinning(m) if hasattr(cv2, "ximgproc") else sk
        sk = sk > 0
    except Exception:
        sk = m.astype(bool)
    vals = dt[sk]
    if vals.size == 0:
        return 0.0
    return float(2.0 * np.median(vals))


def resolve_upscale(im, upscale="auto", alpha_thr=150, color_thr=26, W=0, H=0):
    """返回内部放大倍数 k（1 = 不放大）。按尺寸定档，输出画布始终是原尺寸。"""
    W = W or im.size[0]
    H = H or im.size[1]
    if upscale in (None, "", 0, "0", "off", False):
        return 1
    if str(upscale).isdigit():
        k = int(upscale)
    else:  # auto：短边 <400 用 ×3，<700 用 ×2，更大不动
        short = min(W, H)
        k = 3 if short < 400 else (2 if short < 700 else 1)
    k = max(1, min(4, int(k)))
    while max(W, H) * k > 2600 and k > 1:
        k -= 1
    return k


def _scale_knots(spec, f):
    for layer in spec["layers"]:
        for ring in layer["rings"]:
            for kn in ring["knots"]:
                kn[0] = (kn[0][0] * f, kn[0][1] * f)
                if kn[1]:
                    kn[1] = (kn[1][0] * f, kn[1][1] * f)
                if kn[2]:
                    kn[2] = (kn[2][0] * f, kn[2][1] * f)


_LAST_IMG = None


def _color_stats(cs, labels, arr):
    cols = []
    for c in cs:
        sel = labels == c["i"]
        px = arr[sel]
        if len(px):
            cols.append(px.mean(axis=0))
    return np.array(cols, dtype=np.float32) if cols else np.zeros((0, 3), np.float32)


def _hue_span(cols):
    """环形色相跨度（0..180 制），用来判断这块是不是花纹/渐变。"""
    if len(cols) < 3:
        return 0.0
    hsv = cv2.cvtColor(cols.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    hues = np.sort(hsv[:, 0])
    gaps = np.diff(np.concatenate([hues, [hues[0] + 180.0]]))
    return float(180.0 - gaps.max())


def _split_by_color(name, cs, labels, arr, max_parts=4):
    """把"杂色块"（花纹/渐变）再按颜色拆成几个子层；纯色块原样返回。"""
    cols = _color_stats(cs, labels, arr)
    if len(cols) < 6:
        return {name: cs}
    q = len({tuple(int(v) // 32 for v in c) for c in cols})
    span = _hue_span(cols)
    if q < 8 and span < 30.0:      # 颜色不超过 8 种、色相跨度不到 60°
        return {name: cs}
    K = int(max(2, min(max_parts, np.ceil(len(cols) / 2.0))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab_k, centers = cv2.kmeans(cols, K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = {}
    for i, c in enumerate(cs):
        k = int(lab_k[i][0])
        rgb = centers[k].astype(int)
        nm = "%s·色%02x%02x%02x" % (name, rgb[0], rgb[1], rgb[2])
        out.setdefault(nm, []).append(c)
    return out


def _split_mask_by_color(m, arr, kmax=4, min_frac=0.05):
    """在一块 mask 内部按像素颜色再拆（花纹/渐变的细件才会被单独拆出来）。

    返回 [(后缀, mask), ...]；只有一种颜色时返回 None。
    """
    sel = m > 0
    if sel.sum() < 40:
        return None
    px = arr[sel]
    q = (px.astype(np.int32) // 24)
    if len(np.unique(q, axis=0)) < 2:
        return None
    k = int(min(kmax, len(np.unique(q, axis=0))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, lab_px, centers = cv2.kmeans(px.astype(np.float32), k, None, crit, 3,
                                    cv2.KMEANS_PP_CENTERS)
    lab_px = lab_px.reshape(-1)
    counts = np.bincount(lab_px, minlength=k).astype(np.float64)
    frac = counts / counts.sum()
    big = [i for i in range(k) if frac[i] >= min_frac]
    if len(big) < 2:
        return None
    biggest = int(np.argmax(counts))
    remap = np.array([i if i in big else biggest for i in range(k)])
    lab_px = remap[lab_px]
    flat_idx = np.nonzero(sel.reshape(-1))[0]
    h, w = m.shape
    parts = []
    for i in big:
        mm = np.zeros(h * w, np.uint8)
        mm[flat_idx[lab_px == i]] = 255
        mm = mm.reshape(h, w)
        c = centers[i]
        nm = "·色%02x%02x%02x" % (int(c[0]), int(c[1]), int(c[2]))
        parts.append((nm, mm))
    parts.sort(key=lambda p: -int((p[1] > 0).sum()))
    return parts


MERGE_LEVELS = {
    # 合并距离三档：粗=二极管（棕全归棕/绿全归绿）
    "coarse": (20, 130.0, 0.020),
    "mid": (20, 70.0, 0.012),
    "fine": (16, 40.0, 0.008),
}


def _palette(rgb, vis, step=20, min_share=0.008, merge_d=44.0):
    """量化 + 合并相近色 → 色板（按占比降序）。"""
    if not vis.any():
        return []
    q = (rgb / step).astype(np.int32) * step + step // 2
    key = (q[:, :, 0] << 16) | (q[:, :, 1] << 8) | q[:, :, 2]
    ks = key[vis]
    uk, cnt = np.unique(ks, return_counts=True)
    order = np.argsort(-cnt)
    total = float(cnt.sum())
    cols = []
    for i in order:
        c = np.array([(uk[i] >> 16) & 255, (uk[i] >> 8) & 255, uk[i] & 255], np.float32)
        share = cnt[i] / total
        if share < min_share:
            continue
        if any(np.linalg.norm(c - p["color"]) < merge_d for p in cols):
            continue
        cols.append({"color": c, "share": float(share)})
        if len(cols) >= 10:
            break
    return cols



def is_overlay(im):
    """整张图透明度都很低（覆层/光效遮罩）→ 判定拆不了。"""
    a = np.asarray(im.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
    if a.size == 0:
        return False
    strong = float((a >= 0.59).mean())
    mean = float(a.mean())
    return strong < 0.08 and mean < 0.5


def _overlay_error():
    return RuntimeError(
        "这张图是半透明覆层（整张透明度都很低），拆不出形状——"
        "它适合直接在 PS 里当遮罩/光效叠层用，不用拆")


def build_spec_color(path, ss=2, merge="mid", alpha_thr=150, color_thr=26,
                     min_area=55, simplify=2, light_split=False):
    """按色彩范围分色：一个色系一层形状。"""
    global _LAST_IMG
    im = load_rgba(path)
    if is_overlay(im):
        raise _overlay_error()
    W, H = im.size
    step, merge_d, min_share = MERGE_LEVELS.get(merge, MERGE_LEVELS["mid"])
    big = im.resize((W * ss, H * ss), Image.LANCZOS)
    arr = np.asarray(big).astype(np.float32)
    a = arr[:, :, 3] / 255.0
    rgb = arr[:, :, :3]
    inside = a > (alpha_thr / 255.0)
    # 半透明素材（发光/叠层贴图）整张 alpha 都不高：阈值自动降下来，否则一个像素都不剩
    if inside.mean() < 0.02 and (a > 0.06).mean() > 0.05:
        inside = a > 0.06
    core_px = inside & (a >= 0.75)
    if core_px.sum() < 64:
        core_px = inside
    if inside.mean() < 0.004:
        # 无 alpha 的图：用与底色的差
        _, m1 = build_mask(im, alpha_thr, color_thr, ss=ss)
        inside = m1 > 127
        core_px = inside
    cols = _palette(rgb, core_px, step=step, min_share=min_share, merge_d=merge_d)
    if not cols:
        return None, im
    pal = np.array([c["color"] for c in cols], np.float32)
    d = ((rgb[..., None, :] - pal[None, None, :, :]) ** 2).sum(axis=-1)
    lab = np.argmin(d, axis=-1).astype(np.int32)
    lab[~inside] = -1
    min_area_ss = max(24, int(W * H * ss * ss * 0.0008))
    layers = []
    L = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    for ci, c in enumerate(cols):
        m = (lab == ci)
        if int(m.sum()) < 40:
            continue
        groups = [(m, tuple(int(v) for v in c["color"]), "")]
        if light_split:
            Lm = L[m]
            lo, hi, share_lo = _two_means(Lm)
            mid = (lo + hi) / 2.0
            minor = (m & (L <= mid)) if share_lo < 0.5 else (m & (L > mid))
            share_minor = min(share_lo, 1.0 - share_lo)
            er = cv2.erode((minor.astype(np.uint8) * 255), np.ones((3, 3), np.uint8))
            keep = float((er > 0).sum()) / max(1.0, float(minor.sum()))
            if abs(hi - lo) >= 18 and 0.015 <= share_minor <= 0.45 and keep >= 0.25:
                dark = m & (L <= mid)
                light = m & (L > mid)
                cd = tuple(int(v) for v in rgb[dark].mean(axis=0))
                cl = tuple(int(v) for v in rgb[light].mean(axis=0))
                groups = [(dark, cd, "·暗"), (light, cl, "·亮")]
        for mask_i, col_i, suffix in groups:
            m8 = clean_mask((mask_i.astype(np.uint8) * 255), min_area_ss)
            if int((m8 > 0).sum()) < min_area_ss:
                continue
            rings = trace_group(m8 > 0, ss, do_smooth=True, geometry=True,
                                simplify=simplify, k=1.0)
            if not rings:
                continue
            name = "色#%02x%02x%02x%s" % (col_i[0], col_i[1], col_i[2], suffix)
            layers.append({"name": name, "rings": rings, "color": col_i,
                           "knots": sum(len(r["knots"]) for r in rings),
                           "corner": sum(1 for r in rings for k in r["knots"]
                                         if k[3] == "corner"),
                           "subpaths": len(rings)})
    if not layers:
        return None, im
    layers.sort(key=lambda l: -sum(len(r["knots"]) for r in l["rings"]))
    for lo in layers:  # 坐标回到原图尺寸
        for r in lo["rings"]:
            for kn in r["knots"]:
                kn[0] = (kn[0][0] / ss, kn[0][1] / ss)
                if kn[1]:
                    kn[1] = (kn[1][0] / ss, kn[1][1] / ss)
                if kn[2]:
                    kn[2] = (kn[2][0] / ss, kn[2][1] / ss)
    spec = {"ss": 1.0, "size": [W, H], "layers": layers,
            "meta": {"mode": "color", "merge": merge, "levels": len(cols),
                     "light_split": bool(light_split),
                     "simplify": int(simplify)}}
    return spec, im


def _two_means(L, iters=30):
    lo, hi = float(np.percentile(L, 4)), float(np.percentile(L, 96))
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        a, b = L[L <= mid], L[L > mid]
        if len(a) == 0 or len(b) == 0:
            break
        lo, hi = float(a.mean()), float(b.mean())
    mid = (lo + hi) / 2.0
    return lo, hi, float((L <= mid).mean())


def clean_mask(m8, min_area):
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m8, 8)
    keep = np.zeros_like(m8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lb == i] = 255
    return keep



def text_mask(im, thr=95, ss=2, grow=True):
    """美术字取形：按亮度取字身（不是按 alpha / 不是按色差）。"""
    big = im.resize((im.width * ss, im.height * ss), Image.LANCZOS)
    arr = np.asarray(big).astype(np.float32)
    rgb, a = arr[:, :, :3], arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    strong = lum > thr
    if a.max() > 5:
        strong &= a > 60
    m = (strong.astype(np.uint8) * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if grow:
        weak = (lum > max(60, thr - 35)).astype(np.uint8) * 255
        if a.max() > 5:
            weak &= (a > 40).astype(np.uint8) * 255
        n, lb = cv2.connectedComponents(weak, 8)
        seeds = np.unique(lb[m > 0])
        keep = np.zeros_like(weak)
        for sid in seeds:
            if sid == 0:
                continue
            keep[lb == sid] = 255
        if keep.any():
            m = keep
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m, ss


def build_spec_text(path, ss=4, thr=95, min_area=55, simplify=2,
                     light_split=False, max_layers=24, layering="merged"):
    """美术字模式：亮度抠字身 → 平滑锚点 → 按连通块分成"字身 / 飘带 / 点缀"几层。"""
    im = load_rgba(path)
    m, ss = text_mask(im, thr=thr, ss=ss)
    min_area_ss = max(24, int(im.width * im.height * ss * ss * 0.0004))
    m = clean_mask(m, min_area_ss)
    if not m.any():
        return None, im

    H0, W0 = im.height, im.width
    arr2 = np.asarray(im.resize((W0 * 2, H0 * 2), Image.LANCZOS)).astype(np.float32)
    canvas = float(W0 * H0)

    n, lb, stats, cent = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    comps = []
    for ci in range(1, n):
        area = float(stats[ci, cv2.CC_STAT_AREA]) / float(ss * ss)
        if area < 24:
            continue
        comps.append((area, ci))
    if not comps:
        return None, im
    comps.sort(key=lambda t: -t[0])
    main_ci = comps[0][1]

    def mk_layer(name, comp_ids):
        sel = np.zeros_like(m)
        for ci in comp_ids:
            sel[lb == ci] = 255
        rings = trace_group(sel > 0, ss, do_smooth=False, geometry=False,
                            simplify=simplify, k=1.0)
        if not rings:
            return None
        for r in rings:
            for kn in r["knots"]:
                kn[0] = (kn[0][0] / ss, kn[0][1] / ss)
                if kn[1]:
                    kn[1] = (kn[1][0] / ss, kn[1][1] / ss)
                if kn[2]:
                    kn[2] = (kn[2][0] / ss, kn[2][1] / ss)
        rings.sort(key=lambda r: -len(r["knots"]))
        sel2 = cv2.resize(sel, (W0 * 2, H0 * 2), interpolation=cv2.INTER_NEAREST) > 127
        col = arr2[:, :, :3][sel2].mean(0) if sel2.any() else np.array([240, 240, 240])
        return {"name": name, "rings": rings,
                "color": [int(round(v)) for v in col],
                "knots": sum(len(r["knots"]) for r in rings),
                "corner": sum(1 for r in rings for k in r["knots"] if k[3] == "corner"),
                "subpaths": len(rings)}

    layers = []
    if str(layering) == "block":
        # 逐块式（老管线口径）：够大的连通块并成"字形"一层，其余每个各自一层
        body = [ci for area, ci in comps if area >= canvas * 0.02]
        if main_ci not in body:
            body.append(main_ci)
        rest = [ci for area, ci in comps if ci not in body]
        lay = mk_layer("字形（%d 块）" % len(body), body)
        if lay:
            lay["corner"] = lay["corner"]
            layers.append(lay)
        for idx, ci in enumerate(rest):
            sub = mk_layer("自由曲线%d" % (idx + 1), [ci])
            if sub:
                layers.append(sub)
        layers = layers[:max(1, int(max_layers))]
        spec = {"ss": 1.0, "size": [W0, H0], "layers": layers,
                "meta": {"mode": "text", "thr": int(thr), "simplify": int(simplify),
                         "light_split": False, "layering": "block"}}
        return spec, im
    main = mk_layer("美术字·字身", [main_ci])
    if main:
        layers.append(main)
    # 其余连通块：够大的单独成层（最多 3 个），小的并进"点缀"
    big, small = [], []
    for area, ci in comps[1:]:
        (big if area >= canvas * 0.004 else small).append(ci)
    for idx, ci in enumerate(big[:3]):
        lay = mk_layer("美术字·部件%d" % (idx + 1), [ci])
        if lay:
            layers.append(lay)
    for ci in big[3:]:
        small.append(ci)
    if small:
        lay = mk_layer("美术字·点缀", small)
        if lay:
            layers.append(lay)
    if not layers:
        return None, im
    layers = layers[:max(1, int(max_layers))]
    spec = {"ss": 1.0, "size": [W0, H0], "layers": layers,
            "meta": {"mode": "text", "thr": int(thr), "simplify": int(simplify),
                     "light_split": False}}
    return spec, im


def build_spec(*args, **kwargs):
    """统一出口：先按各分支拆，最后过一遍平滑判定（直线尖角 / 曲线手柄）。"""
    spec, im = _build_spec_inner(*args, **kwargs)
    if spec is None:
        return spec, im
    mode = str(kwargs.get("mode", "auto"))
    if "linearc" in mode:
        return spec, im
    ss = spec.get("ss") or 2
    try:
        if isinstance(mode, str) and mode.startswith("text"):
            parts = mode.split(":")
            thr = int(parts[1]) if len(parts) > 1 else 95
            m, _ = text_mask(im, thr=thr, ss=2)
        else:
            _p = args[0] if args else kwargs.get("path")
            _im = load_rgba(_p)
            _a = np.asarray(_im).astype(np.float32)[:, :, 3]
            if float(_a.min()) < 250:
                m = (_a > float(kwargs.get("alpha_thr", 60))).astype(np.uint8) * 255
            else:
                _rgb = np.asarray(_im.convert("RGB")).astype(np.float32)
                _h, _w = _rgb.shape[:2]
                _c = np.median(np.concatenate([_rgb[:_h // 8, :_w // 8].reshape(-1, 3),
                                               _rgb[:_h // 8, -_w // 8:].reshape(-1, 3),
                                               _rgb[-_h // 8:, :_w // 8].reshape(-1, 3),
                                               _rgb[-_h // 8:, -_w // 8:].reshape(-1, 3)]), axis=0)
                _d = np.abs(_rgb - _c).max(2)
                m = (_d > float(kwargs.get("color_thr", 26))).astype(np.uint8) * 255
        polish_rings(spec, im, m, 2)
    except Exception:
        pass
    return spec, im


def build_spec_trace(path, colors=6, min_area=10, ss=2, simplify=2,
                     smooth=True, max_regions=200, alpha_thr=150, color_thr=26):
    """整图描边：把 PNG 里所有看得见的像素沿边缘描成形状。

    做法分两步：
      ① 底层形状 —— 可见像素先去毛边/碎点，再描外轮廓（含孔洞），保证全覆盖
      ② 细节色块 —— 颜色量化后，只把「够大 + 和底层颜色差得明显」的块单独成层
    这样不会因为渐变光晕被切成上百条细条。
    """
    global _LAST_IMG
    im = load_rgba(path)
    W, H = im.size
    big = im.resize((W * ss, H * ss), Image.LANCZOS)
    arr = np.asarray(big).astype(np.float32)
    rgb = arr[:, :, :3]
    a = arr[:, :, 3] / 255.0
    # 主体按 alpha_thr（默认 150）判可见，光晕不会变成实心团
    inside = a > (max(8.0, float(alpha_thr)) / 255.0)
    if inside.mean() < 0.004:
        m1, _ = build_mask(im, alpha_thr, color_thr, ss=ss)
        inside = m1 > 127
    if int(inside.sum()) < 32:
        return None, im

    vis = int(inside.sum())
    min_base = max(16, int(vis * 0.0008))
    min_detail = max(16, int(vis * 0.004))

    # ---------- ① 底层 ----------
    m8 = (inside.astype(np.uint8) * 255)
    k3 = np.ones((3, 3), np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k3)   # 补毛边小洞
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, k3)    # 去毛刺
    layers = []
    n0, cc0, st0, _ = cv2.connectedComponentsWithStats(m8, 8)
    for k in range(1, n0):
        area = int(st0[k, cv2.CC_STAT_AREA])
        if area < min_base:
            continue
        part = (cc0 == k)
        rings = trace_group(part, ss, do_smooth=smooth, geometry=False,
                            simplify=simplify, k=1.0)
        if not rings:
            continue
        c = tuple(int(round(v)) for v in np.median(rgb[part], axis=0))
        layers.append({
            "name": "底层·色#%02x%02x%02x" % c,
            "rings": rings, "color": c, "_area": area,
            "knots": sum(len(r["knots"]) for r in rings),
            "corner": sum(1 for r in rings for kk in r["knots"] if kk[3] == "corner"),
            "subpaths": len(rings),
        })
    if not layers:
        return None, im
    base_cols = [L["color"] for L in layers]
    base_areas = sorted((L["_area"] for L in layers), reverse=True)
    base_main = base_cols[0] if base_cols else (128, 128, 128)

    # ---------- ② 细节色块 ----------
    qim = big.convert("RGB").quantize(colors=max(2, int(colors)), method=Image.MEDIANCUT)
    lab = np.asarray(qim).astype(np.int32)
    pal = qim.getpalette() or []
    detail = []
    for ci in np.unique(lab[inside]):
        m = ((lab == ci) & inside)
        if int(m.sum()) < min_detail:
            continue
        pc = tuple(int(round(v)) for v in rgb[m].mean(axis=0))
        # 和底层主色差不多的块不重复出层（否则就是同一块又描一遍）
        if abs(pc[0] - base_main[0]) + abs(pc[1] - base_main[1]) + abs(pc[2] - base_main[2]) < 42:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats((m.astype(np.uint8) * 255), 8)
        for k in range(1, n):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < min_detail:
                continue
            part = (cc == k)
            rings = trace_group(part, ss, do_smooth=smooth, geometry=True,
                                simplify=simplify, k=1.0)
            if not rings:
                continue
            c = tuple(int(round(v)) for v in rgb[part].mean(axis=0))
            detail.append({
                "name": "细节·色#%02x%02x%02x" % c,
                "rings": rings, "color": c, "_area": area,
                "knots": sum(len(r["knots"]) for r in rings),
                "corner": sum(1 for r in rings for kk in r["knots"] if kk[3] == "corner"),
                "subpaths": len(rings),
            })

    # 大的先出，小的叠在上面；细节优先于底层之外的最大块
    detail.sort(key=lambda L: -L["_area"])
    layers.sort(key=lambda L: -L["_area"])
    out_layers = layers + detail[:max(0, int(max_regions) - len(layers))]
    for L in out_layers:
        L.pop("_area", None)

    # 同名加序号
    seen = {}
    for L in out_layers:
        nm = L["name"]
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            L["name"] = "%s-%d" % (nm, seen[nm])

    spec = {"size": [W, H], "ss": ss, "layers": out_layers,
            "meta": {"mode": "trace:all", "colors": int(colors),
                     "base": len(layers), "detail": len(out_layers) - len(layers),
                     "regions": len(out_layers)}}
    return spec, im


def _band_stats(mask_c, ss):
    """细带判定：返回 (厚度px, 骨架长/厚) 或 (None, 0)。"""
    from skimage.morphology import skeletonize
    if not mask_c.any():
        return None, 0.0
    sk = skeletonize(mask_c)
    slen = float(sk.sum())
    if slen < 8:
        return None, 0.0
    dt = cv2.distanceTransform((mask_c.astype(np.uint8) * 255), cv2.DIST_L2, 5)
    thick = 2.0 * float(np.median(dt[sk])) / ss
    return thick, slen / ss / max(0.5, thick)


def stroke_band_ring(mask_c, ss, eps=None):
    """把一条细带重建成等宽闭合带（中轴 + 实测半宽），返回 (ring, 宽度px)。"""
    from skimage.morphology import skeletonize
    import lineutil as L
    sk = skeletonize(mask_c)
    if sk.sum() < 8:
        return None, 0.0
    brs = L.branches(sk)
    if not brs:
        return None, 0.0
    path = max(brs, key=len)
    if len(path) < 6:
        return None, 0.0
    dt = cv2.distanceTransform((mask_c.astype(np.uint8) * 255), cv2.DIST_L2, 5)
    halfw = [float(dt[p]) for p in path]
    width = 2.0 * float(np.median(halfw)) / ss
    knots = L.ribbon(path, halfw, eps if eps else 1.6 * ss)
    if not knots:
        return None, width
    out = []
    for k in knots:
        out.append([(float(k[0][0]), float(k[0][1])),
                    (float(k[1][0]), float(k[1][1])),
                    (float(k[2][0]), float(k[2][1])),
                    "curve" if k[3] == "smooth" else "corner"])
    return {"knots": out, "hole": False}, width


def _ring_iou(ring, ref):
    """把 ring 画成 mask 与 ref 求 IoU。"""
    from PIL import ImageDraw as _D
    h, w = ref.shape
    mk = Image.new("L", (w, h), 0)
    pts = [(k[0][0], k[0][1]) for k in ring["knots"]]
    if len(pts) >= 3:
        _D.Draw(mk).polygon(pts, fill=255)
    a = np.asarray(mk) > 127
    inter = float((a & ref).sum())
    uni = float((a | ref).sum()) or 1.0
    return inter / uni


def regularize_strokes(spec, im, ss=2, max_thick=6.0, min_ratio=6.0, min_iou=0.55):
    """细长带按实测宽度重画；闭合环只量宽度不重建；重建不达标就回退。"""
    hits = []
    for layer in spec["layers"]:
        mk = Image.new("L", (im.width * ss, im.height * ss), 0)
        for r in layer["rings"]:
            pts = [(k[0][0], k[0][1]) for k in r["knots"]]
            if len(pts) >= 3:
                from PIL import ImageDraw as _DD
        _DD.Draw(mk).polygon(pts, fill=255)
        arr = np.asarray(mk) > 127
        thick, ratio = _band_stats(arr, ss)
        if not thick or thick > max_thick or ratio < min_ratio:
            continue
        # 闭合环：骨架没有端点 → 只记录宽度，不动形状
        from skimage.morphology import skeletonize
        sk = skeletonize(arr)
        nb = np.zeros_like(sk, dtype=np.uint8)
        nb[1:-1, 1:-1] = (sk[:-2, 1:-1].astype(np.uint8) + sk[2:, 1:-1]
                          + sk[1:-1, :-2] + sk[1:-1, 2:]
                          + sk[:-2, :-2] + sk[:-2, 2:] + sk[2:, :-2] + sk[2:, 2:])
        endpoints = int((sk & (nb <= 1)).sum())
        if endpoints <= 0:
            layer["name"] = "%s·闭合w%.1fpx" % (layer["name"], thick)
            continue
        ring, w = stroke_band_ring(arr, ss)
        if not ring:
            continue
        iou = _ring_iou(ring, arr)
        if iou < min_iou:
            layer["name"] = "%s·带w%.1fpx(未重建)" % (layer["name"], thick)
            continue
        for kn in ring["knots"]:
            kn[0] = (kn[0][0] / ss, kn[0][1] / ss)
            if kn[1]:
                kn[1] = (kn[1][0] / ss, kn[1][1] / ss)
            if kn[2]:
                kn[2] = (kn[2][0] / ss, kn[2][1] / ss)
        layer["rings"] = [ring]
        layer["knots"] = len(ring["knots"])
        layer["corner"] = sum(1 for k in ring["knots"] if k[3] == "corner")
        layer["subpaths"] = 1
        layer["name"] = "%s·w%.1fpx" % (layer["name"], w)
        hits.append(layer["name"])
    spec["meta"]["stroke_fixed"] = hits
    return spec

def _build_spec_inner(path, ss=None, alpha_thr=150, color_thr=26, min_area=55, layering='merged',
               max_layers=6, do_smooth=True, simplify=2, mode="auto",
               upscale="auto", pattern=False, light_split=False,
               stroke_fix=False, colors=8):
    global _LAST_IMG
    if isinstance(mode, str) and "linearc" in mode:
        _p2 = mode.split(":")[1] if ":" in mode else "95"
        _thr = int(_p2) if _p2.isdigit() else 95
        return build_spec_linearc(path, thr=_thr)
    if isinstance(mode, str) and mode.startswith("text"):
        parts = mode.split(":")
        thr = int(parts[1]) if len(parts) > 1 else 95
        sp = build_spec_text(path, ss=ss or 4, thr=thr, min_area=min_area,
                             simplify=simplify, max_layers=max_layers,
                             layering=str(layering))
        if sp[0] is not None and stroke_fix:
            regularize_strokes(sp[0], sp[1], ss or 2)
        return sp
    if isinstance(mode, str) and mode.startswith("trace"):
        sp = build_spec_trace(path, colors=int(colors or 8), ss=ss or 2,
                              simplify=simplify, smooth=do_smooth,
                              alpha_thr=alpha_thr, color_thr=color_thr)
        return sp
    if isinstance(mode, str) and mode.startswith("color"):
        lvl = mode.split(":")[1] if ":" in mode else "mid"
        sp = build_spec_color(path, ss=ss or 2, merge=lvl,
                              alpha_thr=alpha_thr, color_thr=color_thr,
                              min_area=min_area, simplify=simplify,
                              light_split=light_split)
        if sp[0] is not None and stroke_fix:
            regularize_strokes(sp[0], sp[1], ss or 2)
        return sp
    im0 = load_rgba(path)
    if is_overlay(im0):
        raise _overlay_error()
    W0, H0 = im0.size
    k = resolve_upscale(im0, upscale, alpha_thr, color_thr, W0, H0)
    im = im0.resize((W0 * k, H0 * k), Image.LANCZOS) if k > 1 else im0
    _LAST_IMG = im
    W, H = im.size
    if not ss:
        big = max(W, H)
        ss = 4 if big <= 700 else (3 if big <= 1300 else 2)
    m4, use_alpha = build_mask(im, alpha_thr, color_thr, ss)
    comps = components(m4, ss, min_area)
    if not comps:
        raise RuntimeError("没找到实体内容：试把阈值调低一点")
    if False:  # 旧 color 分支已由 build_spec_color 接管
        groups = _color_groups(m4, ss, W, H, max_layers, min_area)
        if not groups:
            groups = classify(comps, W, H, max_layers)
    else:
        groups = classify(comps, W, H, max_layers)
    lab = cv2.connectedComponentsWithStats(m4, 8)[1]
    # 小图容差按尺寸收紧，否则 120×40 这种细节会被抹平
    sf = float(min(1.0, max(0.45, min(W0, H0) / 300.0)))
    # 容差换算到 mask 像素：原始 1px = ss*k mask px
    ktol = float(ss) * float(k) * sf
    layers = []
    for name, cs in groups.items():
        sel = np.isin(lab, [c["i"] for c in cs])
        for suffix, mm in [(None, sel)]:
            rings = trace_group(mm, ss, do_smooth, True, simplify, ktol)
            if not rings:
                continue
            layers.append({"name": name + (suffix or ""), "rings": rings,
                           "knots": sum(len(r["knots"]) for r in rings),
                           "corner": sum(1 for r in rings for k in r["knots"] if k[3] == "corner"),
                           "subpaths": len(rings)})
    layers.sort(key=lambda l: -sum(len(r["knots"]) for r in l["rings"]))
    spec = {"ss": ss, "size": [W, H], "layers": layers,
            "meta": {"use_alpha": bool(use_alpha), "components": len(comps),
                     "simplify": int(simplify), "mode": mode, "upscale": k,
                     "pattern": bool(pattern),
                     "stroke": round(float(measure_stroke(im0, alpha_thr, color_thr)), 2)}}
    if k > 1:  # 内部放大拆、输出回原尺寸
        _scale_knots(spec, 1.0 / k)
        spec["size"] = [W0, H0]
    return spec, im0


# ---------------------------------------------------------------- 模板
def master_template():
    """永远用同一张母版（尺寸在写盘时改头），不依赖 PS 造模板。"""
    if not os.path.exists(MASTER_TPL):
        raise RuntimeError("找不到形状层母版：%s" % MASTER_TPL)
    return MASTER_TPL


def ensure_template(W, H):
    """同尺寸的形状层模板：没有就用 PS 造一张并缓存。"""
    os.makedirs(CACHE, exist_ok=True)
    dst = os.path.join(CACHE, "_tpl_%dx%d.psd" % (W, H))
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return dst
    tpl = MASTER_TPL
    if not os.path.exists(tpl):
        raise RuntimeError("找不到形状层模板：%s" % tpl)
    if _template_size(tpl) == (W, H):
        return tpl
    _make_template_ps(W, H, dst)
    return dst


def _template_size(path):
    from psd_tools import PSDImage
    try:
        return PSDImage.open(path).size
    except Exception:
        return None


def _make_template_ps(W, H, dst):
    """用 PS 建 W×H、带一个形状层的空文档。"""
    for p in (os.path.join(PYLIBS, "win32"), os.path.join(PYLIBS, "win32", "lib"),
              os.path.join(PYLIBS, "win32comext")):
        if p not in sys.path:
            sys.path.insert(0, p)
    dll = os.path.join(PYLIBS, "pywin32_system32")
    if os.path.isdir(dll):
        os.add_dll_directory(dll)
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    try:
        app = win32com.client.GetActiveObject("Photoshop.Application")
    except Exception:
        app = win32com.client.Dispatch("Photoshop.Application")
    jsx = """
app.displayDialogs = DialogModes.NO;
var d = app.documents.add(UnitValue(%d,'px'), UnitValue(%d,'px'), 72, 'tpl',
                          NewDocumentMode.RGB, DocumentFill.TRANSPARENT, 1, BitsPerChannelType.EIGHT);
var t = d.artLayers.add();
t.kind = LayerKind.TEXT;
t.textItem.contents = 'A';
t.textItem.size = UnitValue(80,'pt');
t.textItem.font = 'MicrosoftYaHei';
d.activeLayer = t;
var idconv = charIDToTypeID('CnvS');
executeAction(idconv, undefined, DialogModes.NO);
var o = new PhotoshopSaveOptions();
d.saveAs(File('%s'), o, true, Extension.LOWERCASE);
d.close(SaveOptions.DONOTSAVECHANGES);
'ok';
""" % (W, H, dst.replace("\\", "/"))
    f = os.path.join(os.environ.get("TEMP", "."), "_ui2psd_tpl.jsx")
    with open(f, "w", encoding="utf-8-sig", newline="\n") as fh:
        fh.write(jsx)
    try:
        app.DoJavaScriptFile(f)
    except Exception as e:
        msg = str(e)
        if "停放" not in msg and "8800" not in msg:
            raise
        # PS 停放错误：重启 PS 再试一次
        _restart_ps()
        app = win32com.client.Dispatch("Photoshop.Application")
        app.displayDialogs = 3
        app.DoJavaScriptFile(f)
    if not os.path.exists(dst):
        raise RuntimeError("PS 没生成模板：%s" % dst)
    return dst


def _restart_ps(wait_s=60):
    import subprocess
    import time
    subprocess.run(["taskkill", "/F", "/IM", "Photoshop.exe"],
                   capture_output=True, check=False)
    time.sleep(3)
    exe = r"D:\ruanj\Adobe Photoshop 2025\Photoshop.exe"
    if not os.path.exists(exe):
        raise RuntimeError("找不到 Photoshop.exe")
    subprocess.Popen([exe])
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            import win32com.client as w
            app = w.GetActiveObject("Photoshop.Application")
            if app.documents is not None:
                app.displayDialogs = 3
                return True
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("重启 PS 超时")


# ---------------------------------------------------------------- 写 PSD
def _set_fill_color(rec, rgb):
    """把纯色填充写进形状层的 vscg / strokeStyleContent（PS 靠这个显示颜色）。"""
    from psd_tools.psd.descriptor import Double
    r, g, b = [float(v) for v in rgb]

    def paint(desc):
        try:
            inner = desc[b"Clr "]
        except Exception:
            return False
        try:
            inner[b"Rd  "] = Double(r)
            inner[b"Grn "] = Double(g)
            inner[b"Bl  "] = Double(b)
        except Exception:
            return False
        return True

    hit = 0
    for t in list(rec.tagged_blocks):
        nm = str(t)
        try:
            data = rec.tagged_blocks[t].data
        except Exception:
            continue
        if "VECTOR_STROKE_CONTENT_DATA" in nm:
            if paint(data):
                hit += 1
        elif "VECTOR_STROKE_DATA" in nm:
            try:
                if paint(data[b"strokeStyleContent"]):
                    hit += 1
            except Exception:
                pass
    return hit


def write_psd(spec, out, hop=0, base_layer_name="背景"):
    from psd_tools import PSDImage
    from psd_tools.psd.vector import (ClosedKnotLinked, ClosedKnotUnlinked,
                                      ClosedPath, InitialFillRule, Path,
                                      VectorMaskSetting)
    from psd_tools.constants import Tag
    from psd_tools.psd.tagged_blocks import TaggedBlock

    ss = float(spec["ss"])
    W, H = spec["size"]
    tpl_path = master_template()
    psd = PSDImage.open(tpl_path)
    lam = psd._record.layer_and_mask_information
    li = lam.layer_info

    base_i, tag_key = None, None
    for i, rec in enumerate(li.layer_records):
        for t in rec.tagged_blocks:
            if "VECTOR_MASK" in str(t):
                base_i, tag_key = i, t
                break
        if base_i is not None:
            break
    if base_i is None:
        raise RuntimeError("模板里没有形状层记录")
    base = li.layer_records[base_i]
    base_cd = copy.deepcopy(li.channel_image_data[base_i])
    setting = base.tagged_blocks[tag_key].data
    if not isinstance(setting, VectorMaskSetting):
        setting = VectorMaskSetting.read(io.BytesIO(setting))

    records, cds = [], []
    for layer in spec["layers"]:
        rec = copy.deepcopy(base)
        subs = []
        for ring in layer["rings"]:
            knots = []
            for anchor, in_h, out_h, kind in ring["knots"]:
                ax, ay = anchor[0] / ss / W, anchor[1] / ss / H
                px, py = (ax, ay) if in_h is None else (in_h[0] / ss / W, in_h[1] / ss / H)
                qx, qy = (ax, ay) if out_h is None else (out_h[0] / ss / W, out_h[1] / ss / H)
                kls = ClosedKnotLinked if kind == "curve" else ClosedKnotUnlinked
                knots.append(kls(preceding=(py, px), anchor=(ay, ax), leaving=(qy, qx)))
            sp = ClosedPath(knots)
            sp.operation = hop
            subs.append(sp)
        rec.tagged_blocks[tag_key].data = VectorMaskSetting(
            version=setting.version, flags=setting.flags,
            path=Path([InitialFillRule(0)] + subs))
        for t in list(rec.tagged_blocks):
            if "VECTOR_ORIGINATION" in str(t):
                rec.tagged_blocks.pop(t)
        xs = [k[0][0] / ss for r in layer["rings"] for k in r["knots"]]
        ys = [k[0][1] / ss for r in layer["rings"] for k in r["knots"]]
        rec.left, rec.top = max(0, int(min(xs))), max(0, int(min(ys)))
        rec.right, rec.bottom = int(max(xs)), int(max(ys))
        rec.name = layer["name"].encode("ascii", "replace").decode("ascii")
        payload = layer["name"].encode("utf-16-be")
        rec.tagged_blocks[Tag.UNICODE_LAYER_NAME] = TaggedBlock(
            key=Tag.UNICODE_LAYER_NAME,
            data=struct.pack(">I", len(payload) // 2) + payload)
        if layer.get("color"):
            _set_fill_color(rec, layer["color"])
        records.append(rec)
        cds.append(copy.deepcopy(base_cd))

    li.layer_records[base_i] = records[0]
    li.channel_image_data[base_i] = cds[0]
    for k in range(1, len(records)):
        li.layer_records.insert(base_i + k, records[k])
        li.channel_image_data.insert(base_i + k, cds[k])
    # 删掉模板自带的多余层（只保留我们生成的形状层）
    keep = set(range(base_i, base_i + len(records)))
    for i in range(len(li.layer_records) - 1, -1, -1):
        if i in keep:
            continue
        del li.layer_records[i]
        del li.channel_image_data[i]
    li.layer_count = len(li.layer_records)

    # 画布尺寸可直接改头（模板尺寸无所谓），省掉每次叫 PS 造模板
    if (int(W), int(H)) != tuple(getattr(psd, "size", (W, H))):
        from psd_tools.psd.image_data import ImageData
        psd._record.header.width = int(W)
        psd._record.header.height = int(H)
        # 合成图（merged）也要按新画布重建，否则 PS 打开报 8000
        psd._record.image_data = ImageData.new(psd._record.header, 0)

    # 背景层改个名（模板里是 BG）
    for i, rec in enumerate(li.layer_records):
        if rec.name.strip() in ("BG", "背景", "Layer 0", "图层 0"):
            rec.name = "BG"
            payload = base_layer_name.encode("utf-16-be")
            rec.tagged_blocks[Tag.UNICODE_LAYER_NAME] = TaggedBlock(
                key=Tag.UNICODE_LAYER_NAME,
                data=struct.pack(">I", len(payload) // 2) + payload)
            break

    psd.save(out)
    return out


def render_preview(spec, out_png, colors=None, scale=2):
    """用贝塞尔采样把 spec 渲染成彩色分层预览（不依赖 PS）。"""
    from PIL import ImageDraw
    ss = float(spec["ss"])
    W, H = spec["size"]
    while max(W, H) * ss * scale > 2400 and scale > 0.4:
        scale *= 0.7
    K = ss * scale
    palette = colors or [(255, 120, 90), (255, 200, 80), (150, 230, 120),
                         (90, 190, 255), (200, 140, 255), (255, 130, 200),
                         (120, 240, 230), (240, 240, 120)]
    img = Image.new("L", (int(W * K), int(H * K)), 0)
    colors_layer = Image.new("RGB", img.size, (0, 0, 0))
    for li_, layer in enumerate(spec["layers"]):
        mk = Image.new("L", img.size, 0)
        d = ImageDraw.Draw(mk)
        hole_mask = Image.new("L", img.size, 0)
        for ring in layer["rings"]:
            pts = []
            kn = ring["knots"]
            n = len(kn)
            for i in range(n):
                p0 = kn[i][0]
                p3 = kn[(i + 1) % n][0]
                p1 = kn[i][2] or kn[i][0]
                p2 = kn[(i + 1) % n][1] or kn[(i + 1) % n][0]
                for t in np.linspace(0, 1, 14, endpoint=False):
                    x = ((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0]
                         + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0])
                    y = ((1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1]
                         + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
                    pts.append((x * scale, y * scale))
            if len(pts) >= 3:
                if ring.get("hole"):
                    ImageDraw.Draw(hole_mask).polygon(pts, fill=255)
                else:
                    d.polygon(pts, fill=255)
        if hole_mask.getbbox():
            mk = ImageChops.subtract(mk, hole_mask)
        col = palette[li_ % len(palette)]
        tmp = Image.new("RGB", img.size, col)
        colors_layer = Image.composite(tmp, colors_layer, mk)
        img = Image.composite(Image.new("L", img.size, 255), img, mk)
    im = colors_layer.convert("RGBA")
    im.putalpha(img)
    im.save(out_png)
    return out_png


def auto_color(src_im=None, spec=None):
    """自动挑一个跟原图对比明显的纯色：取原图实体均色，色相转 180°，提饱和。"""
    base = np.array([90, 140, 220], np.float32)
    if src_im is not None:
        a = np.asarray(src_im.convert("RGBA")).astype(np.float32)
        m = a[:, :, 3] > 128
        if m.sum() > 30:
            base = a[:, :, :3][m].mean(axis=0)
    c = base.reshape(1, 1, 3).astype(np.uint8)
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV).reshape(3).astype(np.float32)
    hsv[0] = (hsv[0] + 90) % 180
    hsv[1] = min(255.0, max(140.0, hsv[1] * 1.25 + 40))
    hsv[2] = min(255.0, max(180.0, hsv[2] * 0.9 + 60))
    rgb = cv2.cvtColor(hsv.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return tuple(int(v) for v in rgb.reshape(3))


def render_flat(spec, out_png, color=None, src_im=None, scale=2):
    """纯色、透明底的单层预览（给"PSD 预览"用）。"""
    from PIL import ImageDraw
    ss = float(spec["ss"])
    W, H = spec["size"]
    while max(W, H) * ss * scale > 2400 and scale > 0.4:
        scale *= 0.7
    col = color or auto_color(src_im, spec)
    img = Image.new("L", (int(W * ss * scale), int(H * ss * scale)), 0)
    for layer in spec["layers"]:
        hole_mask = Image.new("L", img.size, 0)
        for ring in layer["rings"]:
            pts = []
            kn = ring["knots"]
            n = len(kn)
            for i in range(n):
                p0 = kn[i][0]
                p3 = kn[(i + 1) % n][0]
                p1 = kn[i][2] or kn[i][0]
                p2 = kn[(i + 1) % n][1] or kn[(i + 1) % n][0]
                for t in np.linspace(0, 1, 14, endpoint=False):
                    x = ((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0]
                         + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0])
                    y = ((1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1]
                         + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
                    pts.append((x * scale, y * scale))
            if len(pts) >= 3:
                if ring.get("hole"):
                    ImageDraw.Draw(hole_mask).polygon(pts, fill=255)
                else:
                    ImageDraw.Draw(img).polygon(pts, fill=255)
        if hole_mask.getbbox():
            img = ImageChops.subtract(img, hole_mask)
    out = Image.new("RGBA", img.size, col + (0,))
    out.putalpha(img)
    out.save(out_png)
    return out_png, col


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--alpha", type=int, default=150)
    ap.add_argument("--color", type=int, default=26)
    ap.add_argument("--min-area", type=int, default=55)
    ap.add_argument("--layers", type=int, default=6)
    a = ap.parse_args()
    spec, im = build_spec(a.src, alpha_thr=a.alpha, color_thr=a.color,
                          min_area=a.min_area, max_layers=a.layers)
    print("layers:", [(l["name"], l["subpaths"], l["knots"], l["corner"]) for l in spec["layers"]])
    write_psd(spec, a.out)
    print("saved", a.out, round(os.path.getsize(a.out) / 1024.0, 1), "KB")
    pv = os.path.splitext(a.out)[0] + "_preview.png"
    render_preview(spec, pv)
    print("preview", pv)
# ---------------- 统一平滑判断（所有分支最后都过一遍） ----------------
POLISH_STRAIGHT = 0.9   # 弧矢 < 这个像素当直线（保形优先，别把微弧拉直）
POLISH_SHARP = 58.0     # 转角大于这个度数一律留尖角
POLISH_RATIO = 0.33     # 手柄长度 = 相邻间距 × 这个比例
POLISH_FAIR = 1         # 轻量 fairing 轮数


def _inside(ms, x, y):
    h, w = ms.shape
    xi, yi = int(round(x)), int(round(y))
    if xi < 0 or yi < 0 or xi >= w or yi >= h:
        return False
    return ms[yi, xi]


def _seg_bulge(ms, a, b, span=5):
    """这一段的实际边界相对直线段的最大外凸（像素）。"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = (dx * dx + dy * dy) ** 0.5
    if L < 1e-6:
        return 0.0
    nx, ny = -dy / L, dx / L
    best = 0.0
    for t in (0.25, 0.5, 0.75):
        cx, cy = ax + dx * t, ay + dy * t
        for sgn in (1.0, -1.0):
            got = 0.0
            k = 0.5
            while k <= span:
                if _inside(ms, cx + nx * k * sgn, cy + ny * k * sgn):
                    got = k
                    k += 0.5
                else:
                    break
            best = max(best, got)
    return best


def polish_rings(spec, im, mask_ss=None, ss=2):
    """统一最后一遍平滑：只做一次 fairing + 切线手柄（A2 口径，62 度判角）。"""
    from outline_smooth import smooth_ring
    nc = ns = 0
    for layer in spec["layers"]:
        out_rings = []
        for ring in layer["rings"]:
            r = smooth_ring(ring)
            for k in r["knots"]:
                if k[3] == "corner":
                    nc += 1
                else:
                    ns += 1
            out_rings.append(r)
        layer["rings"] = out_rings
        layer["corner"] = sum(1 for r in out_rings
                              for k in r["knots"] if k[3] == "corner")
    spec["meta"]["polish"] = {"corner": nc, "curve": ns}
    return spec


def build_spec_linearc(path, thr=95, grow=0, weak_l=120, keep="", extra="",
                       smooth=1, timeout=900):
    """直接跑老管线：linearc_all.py → make_spec.py → spec。"""
    import json
    import os as _os
    import subprocess
    import tempfile

    tools = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "linearc")
    py = _os.path.abspath(sys.executable)
    tmp = tempfile.mkdtemp(prefix="linearc_")
    letters = _os.path.join(tmp, "letters.json")
    spec_p = _os.path.join(tmp, "spec.json")
    prev = _os.path.join(tmp, "fill.png")

    env = dict(_os.environ)
    env["PYTHONPATH"] = _os.pathsep.join(
        [_os.path.dirname(tools), tools] + [p for p in [env.get("PYTHONPATH", "")] if p])
    env.update({
        "PYTHONIOENCODING": "utf-8",
        "ART": path,
        "OUTJSON": letters,
        "PREVIEW": prev,
        "MIN_CH": str(int(thr)),
        "GROW": str(int(grow)),
        "WEAK_L": str(int(weak_l)),
        "KEEP_ISLANDS": str(keep),
        "EXTRA_RECTS": str(extra),
        "SMOOTH": str(int(smooth)),
    })
    r1 = subprocess.run([py, _os.path.join(tools, "linearc_all.py")],
                        env=env, capture_output=True, text=True, timeout=timeout,
                        encoding="utf-8", errors="replace")
    if r1.returncode != 0 or not _os.path.exists(letters):
        raise RuntimeError("老管线第 1 步失败：" + (r1.stderr or r1.stdout or "")[-400:])
    env2 = dict(_os.environ)
    env2["PYTHONPATH"] = env["PYTHONPATH"]
    env2.update({"PYTHONIOENCODING": "utf-8", "ART": path,
                 "LETTER": letters, "OUTSPEC": spec_p})
    r2 = subprocess.run([py, _os.path.join(tools, "make_spec.py")],
                        env=env2, capture_output=True, text=True, timeout=timeout,
                        encoding="utf-8", errors="replace")
    if r2.returncode != 0 or not _os.path.exists(spec_p):
        raise RuntimeError("老管线第 2 步失败：" + (r2.stderr or r2.stdout or "")[-400:])
    sp = json.load(io.open(spec_p, encoding="utf-8"))
    im = load_rgba(path)
    sp["size"] = [im.width, im.height]
    # 老管线的 spec 坐标可能是 0..1 归一化，统一还原成像素
    _mx = 0.0
    for _l in sp.get("layers", []):
        for _r in _l.get("rings", []):
            for _k in _r.get("knots", []):
                _mx = max(_mx, float(_k[0][0]) if not isinstance(_k[0], (int, float)) else float(_k[0]))
    _sc = 1.0
    _ss = float(sp.get("ss") or 4)
    if _mx > max(im.width, im.height) * 1.05 and _ss > 1.01:
        _sc = _ss
    if 0.0 < _mx <= 2.0:
        _W, _H = float(im.width), float(im.height)
        for _l in sp.get("layers", []):
            for _r in _l.get("rings", []):
                for _k in _r.get("knots", []):
                    _k[0] = (float(_k[0][0]) * _W, float(_k[0][1]) * _H)
                    if _k[1]:
                        _k[1] = (float(_k[1][0]) * _W, float(_k[1][1]) * _H)
                    if _k[2]:
                        _k[2] = (float(_k[2][0]) * _W, float(_k[2][1]) * _H)
    if _sc > 1.01:
        for _l in sp.get("layers", []):
            for _r in _l.get("rings", []):
                for _k in _r.get("knots", []):
                    _k[0] = (float(_k[0][0]) / _sc, float(_k[0][1]) / _sc)
                    if _k[1]:
                        _k[1] = (float(_k[1][0]) / _sc, float(_k[1][1]) / _sc)
                    if _k[2]:
                        _k[2] = (float(_k[2][0]) / _sc, float(_k[2][1]) / _sc)
    for layer in sp.get("layers", []):
        layer.setdefault("corner", sum(1 for r in layer["rings"]
                                       for k in r["knots"] if k[3] == "corner"))
        layer.setdefault("knots", sum(len(r["knots"]) for r in layer["rings"]))
        layer.setdefault("subpaths", len(layer["rings"]))
        if not layer.get("color"):
            rgb = np.asarray(im.convert("RGB")).astype(np.float32)
            cols = []
            for r in layer["rings"]:
                pts = [(k[0][0], k[0][1]) for k in r["knots"] if len(k[0]) == 2]
                if len(pts) < 3:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                for (ax, ay) in pts[::max(1, len(pts) // 8)]:
                    xi = int(min(max(ax, 0), im.width - 1))
                    yi = int(min(max(ay, 0), im.height - 1))
                    cols.append(rgb[yi, xi])
            layer["color"] = ([int(round(v)) for v in np.mean(cols, axis=0)]
                              if cols else [230, 230, 230])
    sp["ss"] = 1.0  # 已还原成图像像素，write_psd 只按 W/H 归一化
    sp.setdefault("meta", {})
    sp["meta"]["pipeline"] = "linearc"
    return sp, im
