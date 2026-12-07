# -*- coding: utf-8 -*-
"""命令行：一张图 -> 分层形状 PSD。

用法：
    python -m uilayersplitter 输入.png -o 输出.psd
    python -m uilayersplitter 输入.png --mode color:mid
    python -m uilayersplitter 输入.png --mode text:linearc
"""
import argparse
import os
import sys

from .core import build_spec, render_preview, write_psd


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m uilayersplitter",
        description="把一张 UI 图拆成可编辑的分层形状 PSD（全本地运行，不上传）。")
    ap.add_argument("input", help="输入图片（PNG/JPG/WebP）")
    ap.add_argument("-o", "--out", help="输出 PSD 路径（默认与输入同名 .psd）")
    ap.add_argument("--mode", default="auto",
                    help="拆法：auto=按位置角色 | color:coarse|mid|fine=按颜色 | "
                         "text:linearc=美术字(老管线) | text:95=美术字(快速)")
    ap.add_argument("--merge", default="mid", choices=["coarse", "mid", "fine"],
                    help="按颜色拆时的合并力度（仅 color 模式）")
    ap.add_argument("--layers", type=int, default=6, help="最多层数（位置模式）")
    ap.add_argument("--min-area", type=int, default=55, help="最小面积（像素）")
    ap.add_argument("--simplify", type=int, default=2, choices=[0, 1, 2, 3],
                    help="简化档位：0 还原 / 1 差不多 / 2 一般般 / 3 敷衍")
    ap.add_argument("--alpha", type=int, default=150, help="透明阈值")
    ap.add_argument("--no-smooth", action="store_true", help="关闭锚点平滑")
    ap.add_argument("--stroke", action="store_true", help="细长描边按实测宽度规整")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.input):
        ap.error("找不到输入文件：%s" % args.input)
    out = args.out or os.path.splitext(args.input)[0] + ".psd"

    mode = args.mode
    if mode == "color":
        mode = "color:" + args.merge

    spec, im = build_spec(args.input, mode=mode, min_area=args.min_area,
                          simplify=args.simplify, alpha_thr=args.alpha,
                          do_smooth=not args.no_smooth, stroke_fix=args.stroke,
                          max_layers=args.layers)
    if spec is None:
        print("没拆出任何形状：这张图透明度太低或颜色过于单一。", file=sys.stderr)
        return 2

    write_psd(spec, out)
    preview = os.path.splitext(out)[0] + "_preview.png"
    try:
        render_preview(spec, preview)
    except Exception as exc:  # 预览失败不影响 PSD
        print("预览生成失败：%s" % exc, file=sys.stderr)
        preview = None

    total = sum(l.get("knots", 0) for l in spec["layers"])
    print("完成：%d 层 / %d 锚点" % (len(spec["layers"]), total))
    for l in spec["layers"]:
        print("  %-16s 子路径 %3d  锚点 %4d" % (l.get("name", ""), l.get("subpaths", 0),
                                                l.get("knots", 0)))
    print("PSD：%s" % out)
    if preview:
        print("预览：%s" % preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
