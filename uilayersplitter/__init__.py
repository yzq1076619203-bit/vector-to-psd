# -*- coding: utf-8 -*-
"""uilayersplitter —— 单张 UI 图拆成可编辑的分层形状 PSD。"""

from .core import (build_spec, build_spec_color, build_spec_linearc, build_spec_text,
                   render_flat, render_preview, write_psd)

__all__ = ["build_spec", "build_spec_color", "build_spec_text", "build_spec_linearc",
           "write_psd", "render_preview", "render_flat"]
__version__ = "0.1.0"
