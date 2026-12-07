# -*- coding: utf-8 -*-
"""ui_fx.py — 素材特效层（外发光/描边/投影/调色/九宫格）。

设计原则：
  1) 所有函数输入输出都是 PIL RGBA Image，不改原文件；
  2) 参数全部可用 JSON 描述，方便 layout.json 里写特效；
  3) 需要外扩画布的效果（发光/投影）自动 pad，并返回偏移量，合成时不跑位。

给 UI 合成器（ui_build.py）和预览渲染用；PSD 最终稿由 PS 的图层样式重做一遍，
保证在 PS 里还能改参数。
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- 基础

def load(p):
    return Image.open(p).convert("RGBA")


def _alpha(im):
    return im.getchannel("A")


def _px(v):
    """把 #rrggbb / (r,g,b) 统一成 (r,g,b,a)。"""
    if isinstance(v, str):
        s = v.lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
    v = tuple(v)
    return v + (255,) if len(v) == 3 else v


def _pad(im, pad):
    """四周留白，返回 (新图, (dx,dy))。"""
    if pad <= 0:
        return im, (0, 0)
    w, h = im.size
    out = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    out.paste(im, (pad, pad))
    return out, (pad, pad)


# ---------------------------------------------------------------- 调色

def _hsv_shift(im, hue_deg=0.0, sat=1.0, val=1.0):
    """色相偏移 + 饱和/明度比例。色相只影响有彩度的像素，白灰不受影响。"""
    a = _alpha(im)
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    d = mx - mn
    # 标准 HSV 转换（向量化）
    h = np.zeros_like(mx)
    nz = d > 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    m = nz & (mx == r)
    h[m] = ((g[m] - b[m]) / d[m]) % 6
    m = nz & (mx == g)
    h[m] = (b[m] - r[m]) / d[m] + 2
    m = nz & (mx == b)
    h[m] = (r[m] - g[m]) / d[m] + 4
    h = (h / 6.0 + hue_deg / 360.0) % 1.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0) * sat
    s = np.clip(s, 0, 1)
    v = np.clip(mx * val, 0, 1)
    # HSV -> RGB
    i = np.floor(h * 6.0).astype(np.int32) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    pp = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    out = np.zeros_like(rgb)
    for k, (rr, gg, bb) in enumerate(((v, t, pp), (q, v, pp), (pp, v, t),
                                      (pp, q, v), (t, pp, v), (v, pp, q))):
        m = i == k
        out[..., 0][m] = rr[m]
        out[..., 1][m] = gg[m]
        out[..., 2][m] = bb[m]
    res = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(a)
    return res


def _levels(im, brightness=1.0, contrast=1.0):
    if brightness == 1.0 and contrast == 1.0:
        return im
    a = _alpha(im)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    arr = arr * brightness
    arr = (arr - 128.0) * contrast + 128.0
    res = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(a)
    return res


def _tint(im, color, amount=1.0):
    """染色：用颜色给像素整体上色，保留原图明暗（滤镜→颜色 + 柔光）。"""
    c = _px(color)
    a = _alpha(im)
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    lum = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114)[..., None]
    # 用亮度调制目标色：暗处更暗、亮处保持色相
    target = lum / 255.0 * np.array(c[:3], dtype=np.float32)
    out = rgb * (1 - amount) + target * amount
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(a)
    return res


def _gradient(im, colors, angle=90.0, amount=0.4):
    """叠一层线性渐变（线性加深/柔光近似）。colors=[起色, 止色]。"""
    w, h = im.size
    c1, c2 = _px(colors[0])[:3], _px(colors[1])[:3]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle)
    t = (xx * np.cos(rad) + yy * np.sin(rad))
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    grad = np.zeros((h, w, 3), dtype=np.float32)
    for k in range(3):
        grad[..., k] = c1[k] + (c2[k] - c1[k]) * t
    a = _alpha(im)
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    out = rgb * (1 - amount) + (rgb * grad / 255.0) * amount
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(a)
    return res


# ---------------------------------------------------------------- 描边 / 发光 / 投影

def _stroke(im, color, width, opacity=1.0):
    """外描边：画在 alpha 边缘外侧，不遮住原图。"""
    from PIL import ImageChops
    if width <= 0:
        return im
    a = _alpha(im)
    k = max(3, width * 2 + 1)
    grown = a.filter(ImageFilter.MaxFilter(k))
    ring = ImageChops.subtract(grown, a)
    if opacity < 1.0:
        ring = ring.point(lambda v: int(v * opacity))
    out, _ = _pad(im, width)
    ring_big = Image.new("L", out.size, 0)
    ring_big.paste(ring, (width, width))
    c = _px(color)
    layer = Image.merge("RGBA", (Image.new("L", out.size, c[0]),
                                 Image.new("L", out.size, c[1]),
                                 Image.new("L", out.size, c[2]), ring_big))
    return Image.alpha_composite(out, layer)


def glow(im, color="#ffd76a", radius=12, opacity=0.8, expand=2.0):
    """外发光：alpha 模糊后染色，垫在原图下方。返回 (图, pad)。"""
    if radius <= 0:
        return im, 0
    pad = int(radius * expand) + 2
    a = _alpha(im)
    big = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0)
    big.paste(a, (pad, pad))
    # 向外膨胀一点，让光晕离边缘近
    big = big.filter(ImageFilter.MaxFilter(3))
    big = big.filter(ImageFilter.GaussianBlur(radius / 2.0))
    if opacity < 1.0:
        big = big.point(lambda v: int(v * opacity))
    c = _px(color)
    gl = Image.merge("RGBA", (*[Image.new("L", big.size, ch) for ch in c[:3]], big))
    base = Image.new("RGBA", big.size, (0, 0, 0, 0))
    base.paste(im, (pad, pad))
    out = Image.alpha_composite(gl, base)
    return out, pad


def shadow(im, color="#000000", offset=(4, 6), blur=8, opacity=0.5):
    if opacity <= 0:
        return im, 0
    pad = int(max(abs(offset[0]), abs(offset[1])) + blur * 2) + 2
    a = _alpha(im)
    big = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0)
    big.paste(a, (pad + offset[0], pad + offset[1]))
    big = big.filter(ImageFilter.GaussianBlur(blur))
    big = big.point(lambda v: int(v * opacity))
    c = _px(color)
    sh = Image.merge("RGBA", (*[Image.new("L", big.size, ch) for ch in c[:3]], big))
    base = Image.new("RGBA", big.size, (0, 0, 0, 0))
    base.paste(im, (pad, pad))
    return Image.alpha_composite(sh, base), pad


# ---------------------------------------------------------------- 九宫格

def nine_slice(im, left, top, right, bottom, w, h):
    """按九宫格拉伸：四角不缩放，边和中心只在一个方向拉伸。

    目标尺寸比四角之和小的时候，四角按比例缩下来，保证输出正好是 w×h。
    参数写成相对比例（0~1）也支持：四个值都 <=1 时按图宽高换算。
    """
    W, H = im.size
    if max(left, top, right, bottom) <= 1.0:
        left, right = left * W, right * W
        top, bottom = top * H, bottom * H
    left, right = max(1, int(left)), max(1, int(right))
    top, bottom = max(1, int(top)), max(1, int(bottom))
    # 四角之和不能超过目标尺寸，超了按比例压
    if left + right > w - 1:
        k = (w - 1) / float(left + right)
        left, right = max(1, int(left * k)), max(1, int(right * k))
    if top + bottom > h - 1:
        k = (h - 1) / float(top + bottom)
        top, bottom = max(1, int(top * k)), max(1, int(bottom * k))
    left, right = min(left, W // 2), min(right, W - left)
    top, bottom = min(top, H // 2), min(bottom, H - top)
    xs_src = [(0, left), (left, W - right), (W - right, W)]
    ys_src = [(0, top), (top, H - bottom), (H - bottom, H)]
    new_w = [left, max(w - left - right, 1), right]
    new_h = [top, max(h - top - bottom, 1), bottom]
    out = Image.new("RGBA", (sum(new_w), sum(new_h)), (0, 0, 0, 0))
    oy = 0
    for j, (y0, y1) in enumerate(ys_src):
        ox = 0
        for i, (x0, x1) in enumerate(xs_src):
            piece = im.crop((x0, y0, x1, y1))
            tw, th = new_w[i], new_h[j]
            if tw > 0 and th > 0 and piece.size != (tw, th):
                piece = piece.resize((tw, th), Image.LANCZOS)
            out.paste(piece, (ox, oy))
            ox += tw
        oy += new_h[j]
    return out


# ---------------------------------------------------------------- 统一入口

def apply(im, fx):
    """按 fx 字典顺序执行，返回 (图, 需要排除的 pad)。fx 为 None/{} 时原图返回。"""
    if not fx:
        return im
    im = _levels(im, float(fx.get("brightness", 1.0)), float(fx.get("contrast", 1.0)))
    if fx.get("hue") or fx.get("sat", 1.0) != 1.0 or fx.get("val", 1.0) != 1.0:
        im = _hsv_shift(im, float(fx.get("hue", 0)), float(fx.get("sat", 1.0)), float(fx.get("val", 1.0)))
    if fx.get("tint"):
        color, amount = _tint_args(fx["tint"])
        im = _tint(im, color, amount)
    if fx.get("gradient"):
        g = fx["gradient"]
        cols = g[0] if isinstance(g[0], (list, tuple)) else [g[0], g[1]]
        ang = float(g[2]) if len(g) > 2 else 90.0
        amt = float(g[3]) if len(g) > 3 else 0.4
        im = _gradient(im, cols, ang, amt)
    if fx.get("stroke"):
        color, width, op = _triple(fx["stroke"])
        im = _stroke(im, color, int(width), float(op))
    if fx.get("shadow"):
        args = fx["shadow"]
        color, off, blur, op = (list(args) + ["#000000", [4, 6], 8, 0.5])[:4]
        im, _ = shadow(im, color, tuple(off), int(blur), float(op))
    if fx.get("glow"):
        color, radius, op = _triple(fx["glow"], "#ffd76a")
        im, _ = glow(im, color, int(radius), float(op))
    return im


def _triple(v, default_color="#ffffff"):
    v = list(v)
    color = v[0] if v else default_color
    width = v[1] if len(v) > 1 else 2
    op = v[2] if len(v) > 2 else 1.0
    return color, width, op


def _tint_args(v):
    if isinstance(v, list):
        return v[0], (v[1] if len(v) > 1 else 1.0)
    return v, 1.0


def render_element(path, fx=None, size=None, nine=None):
    """给合成器用：读图 → 九宫格拉伸（可选）→ 特效。"""
    im = load(path)
    if size and nine:
        im = nine_slice(im, *nine, size[0], size[1])
    elif size:
        im = im.resize(size, Image.LANCZOS)
    return apply(im, fx)


if __name__ == "__main__":
    pass
