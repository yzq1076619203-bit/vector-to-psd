# -*- coding: utf-8 -*-
"""打开界面：优先 Chrome 的应用窗口（--app），没有就用默认浏览器。

用法：
    python ui2psd_open.py                # 只打开工具
    python ui2psd_open.py D:\a\b.png     # 打开并自动转换这张图
"""
import os
import subprocess
import sys
import urllib.parse
import webbrowser

PORT = 8791
BASE = "http://127.0.0.1:%d/" % PORT

CHROME_CANDIDATES = [
    os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                 r"Google\Chrome\Application\chrome.exe"),
    os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                 r"Google\Chrome\Application\chrome.exe"),
    os.path.join(os.environ.get("LocalAppData", ""),
                 r"Google\Chrome\Application\chrome.exe"),
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def find_browser():
    for p in CHROME_CANDIDATES:
        if p and os.path.exists(p):
            return p
    return None


def main():
    args = [a for a in sys.argv[1:] if a.strip()]
    url = BASE
    if args:
        path = os.path.abspath(args[0])
        url = BASE + "?open=" + urllib.parse.quote(path, safe="")
        print("open:", path)
    exe = find_browser()
    if exe:
        cmd = [exe, "--app=" + url, "--window-size=1280,860"]
        try:
            subprocess.Popen(cmd, close_fds=True)
            print("launched:", os.path.basename(exe))
            return
        except Exception as e:
            print("launch failed:", e)
    webbrowser.open(url)
    print("launched: default browser")


if __name__ == "__main__":
    main()
