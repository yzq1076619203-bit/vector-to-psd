"""PyInstaller 入口：双击直接起图形界面。

打包示例：
    pyinstaller --noconfirm --clean --onedir --name vector-to-psd ^
      --add-data "uilayersplitter/assets/template.psd;uilayersplitter/assets" ^
      --collect-all psd_tools --collect-all skimage ^
      px_entry.py
"""
import os
import sys


def _bootstrap_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    mei = getattr(sys, "_MEIPASS", "")
    if mei:
        for cand in (mei, os.path.join(mei, "uilayersplitter")):
            if os.path.isdir(cand) and cand not in sys.path:
                sys.path.insert(0, cand)


def main():
    _bootstrap_paths()
    from uilayersplitter.server import main as server_main
    server_main()


if __name__ == "__main__":
    main()
