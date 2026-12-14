# -*- coding: utf-8 -*-
"""ui2psd 桌面小工具：本地 HTTP 服务 + 单页界面（拖图 -> 分层 PSD）。

只依赖标准库 + 本机已有的 numpy/opencv/Pillow/psd_tools。
启动：python -m uilayersplitter.server（默认 http://127.0.0.1:8791）
"""
import base64
import json
import os
import socket
import subprocess
import sys
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOLS = r"E:\大肥鱼\tools"
PORT = int(os.environ.get("UILAYER_PORT", "8791"))
OUTROOT = os.environ.get("UILAYER_OUT") or os.path.join(os.getcwd(), "out")

KEEP_DAYS = 14


def cleanup_old(days=None):
    """删掉 OUTROOT 下超过 N 天没动过的输出文件夹，返回 (删了几个, 释放 MB)。"""
    days = KEEP_DAYS if days is None else days
    import shutil
    import time
    if not os.path.isdir(OUTROOT):
        return 0, 0.0
    limit = time.time() - days * 86400
    removed, freed = 0, 0
    for name in os.listdir(OUTROOT):
        p = os.path.join(OUTROOT, name)
        if not os.path.isdir(p):
            continue
        try:
            if os.path.getmtime(p) >= limit:
                continue
            for root, _dirs, files in os.walk(p):
                for f in files:
                    try:
                        freed += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
        except OSError:
            continue
    return removed, freed / 1048576.0

PORT_DEFAULT = 8791

if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

try:
    from . import core  # noqa: E402
except ImportError:  # 直接 python server.py 时
    import core  # noqa: E402

STATE = {"last": None}

def safe_name(s):
    keep = []
    for ch in s:
        if ch.isalnum() or ch in "-_. ":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip() or "image"

def convert(src_path, params):
    name = safe_name(os.path.splitext(os.path.basename(src_path))[0])
    out_dir = os.path.join(OUTROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    psd_path = os.path.join(out_dir, name + ".psd")

    spec, im = core.build_spec(
        src_path,
        ss=int(params.get("ss",
            colors=int(params.get("colors", 8)) or 0) or None,
        alpha_thr=int(params.get("alpha", 150)),
        color_thr=int(params.get("color", 26)),
        min_area=int(params.get("min_area", 55)),
        max_layers=int(params.get("layers", 6)),
        do_smooth=bool(params.get("smooth", True)),
        simplify=int(params.get("simplify", 2)),
        mode=str(params.get("mode", "auto")),
        upscale=str(params.get("upscale", "auto")),
        pattern=bool(params.get("pattern", False)),
        light_split=bool(params.get("light_split", False)),
        stroke_fix=bool(params.get("stroke", False)),
        layering=str(params.get("layering", "merged")),
    )
    if spec is None:
        raise RuntimeError("这张图没拆出任何形状：透明度太低或颜色太单一，试试换\"按位置角色\"或把 alpha 阈值调低")
    try:
        cleanup_old()
    except Exception:
        pass
    core.write_psd(spec, psd_path)
    pv = os.path.join(out_dir, name + "_preview.png")
    core.render_preview(spec, pv)
    flat, flat_col = core.render_flat(spec, os.path.join(out_dir, name + "_psd.png"), None, im)

    src_copy = os.path.join(out_dir, name + "_src.png")
    im.save(src_copy)

    layers = [{"name": l["name"], "subpaths": l["subpaths"], "knots": l["knots"],
               "corner": l["corner"]} for l in spec["layers"]]
    res = {"ok": True, "psd": psd_path, "preview": pv, "flat": flat, "src": src_copy,
           "dir": out_dir, "size": spec["size"], "layers": layers,
           "psd_size": os.path.getsize(psd_path), "flat_color": list(flat_col),
           "meta": spec.get("meta", {})}
    STATE["last"] = res
    return res

PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>矢量图转 PSD</title>
<style>
:root{--bg:#12141a;--panel:#1b1f27;--panel2:#222835;--line:#2f3745;--txt:#e7ecf3;
--dim:#93a0b4;--acc:#4ea1ff;--ok:#3ddc84;--warn:#ffb020}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.5 "Microsoft YaHei",system-ui,sans-serif;
height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{padding:11px 18px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:12px}
header h1{font-size:15px;margin:0;font-weight:600;letter-spacing:.5px}
header .tag{font-size:12px;color:var(--dim);border:1px solid var(--line);border-radius:999px;padding:1px 8px}
main{flex:1;display:flex;min-height:0}
#drop{flex:1;margin:18px;border:2px dashed #39465c;border-radius:16px;display:flex;
flex-direction:column;align-items:center;justify-content:center;gap:10px;cursor:pointer;
transition:.18s;position:relative;overflow:hidden;text-align:center}
#drop.hot{border-color:var(--acc);background:#16202e}
#drop .big{font-size:20px;font-weight:600}
#drop .sub{color:var(--dim)}
#drop input{display:none}
#preview{flex:1;min-height:0;display:none;padding:14px;gap:12px}
#preview.show{display:flex}
#preview .pane{flex:1;min-width:0;background:#0d1016;border:1px solid var(--line);border-radius:12px;
display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative}
#preview .pane img{max-width:100%;max-height:100%;object-fit:contain;
background:repeating-conic-gradient(#1a1f28 0 25%,#141920 0 50%) 0 0/18px 18px}
#preview .cap{position:absolute;left:10px;top:8px;font-size:12px;color:var(--dim);
background:#0d1016cc;padding:2px 8px;border-radius:999px}
aside{width:342px;border-left:1px solid var(--line);padding:14px;overflow:auto;background:var(--panel)}
aside h2{font-size:12px;color:var(--dim);margin:16px 0 8px;font-weight:600;letter-spacing:1px}
aside h2:first-child{margin-top:0}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:7px 0}
.row label{color:var(--dim)}
input[type=range]{width:150px;accent-color:var(--acc)}
input[type=number],select{background:var(--panel2);border:1px solid var(--line);color:var(--txt);
border-radius:6px;padding:3px 6px}
input[type=number]{width:70px}
select{width:130px}
button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:8px;
padding:7px 12px;cursor:pointer;font:inherit}
button:hover{border-color:#4a5b76}
button.pri{background:var(--acc);border-color:var(--acc);color:#06121f;font-weight:600}
button:disabled{opacity:.45;cursor:not-allowed}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:5px 4px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.hint{color:var(--dim);font-size:12px;line-height:1.6}
#status{font-size:12.5px;color:var(--dim);min-height:18px}
#status.err{color:#ff7a7a}
#status.ok{color:var(--ok)}
.spin{display:inline-block;width:12px;height:12px;border:2px solid #3b4a60;border-top-color:var(--acc);
border-radius:50%;animation:s .8s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
#path{font-size:12px;color:#9fd0ff;word-break:break-all;background:#101720;border:1px solid var(--line);
border-radius:8px;padding:7px 8px;cursor:pointer;margin:6px 0}
#path:hover{border-color:var(--acc)}
#queue{font-size:12.5px;color:var(--dim)}
#queue div{padding:2px 0;border-bottom:1px dashed #26303d}
#queue .done{color:var(--ok)}
#queue .bad{color:#ff7a7a}
#queue .now{color:var(--warn)}
</style></head><body>
<header><h1>矢量图转 PSD</h1>
<span class="tag">本地运行 · 不联网</span>
<span id="status" style="margin-left:auto"></span></header>
<main>
  <div id="drop">
    <div class="big">把图片拖进来</div>
    <div class="sub">或者点这里选文件 · 支持 PNG / JPG / WebP · 可以一次拖多张</div>
    <div class="hint" id="dropinfo">生成的 PSD 会存到 E:\大肥鱼\data\ui\out\图片名\</div>
    <input type="file" id="file" accept="image/*" multiple>
  </div>
  <section id="preview">
    <div class="pane"><span class="cap">原图</span><img id="imgSrc"></div>
    <div class="pane"><span class="cap">分层形状（每层异色）</span><img id="imgPv"></div>
    <div class="pane"><span class="cap">PSD 预览（纯色 · 透明底）</span><img id="imgFlat"></div>
  </section>
  <aside>
    <h2>参数</h2>
    <div class="row"><label>透明阈值 alpha</label><input id="alpha" value="150"></div>
    <div class="row"><label>色差阈值（无 alpha 时）</label><input id="color" value="26"></div>
    <div class="row"><label>最小面积</label><input id="min_area" value="55"></div>
    <div class="row"><label>层数上限</label><input id="layers" value="6"></div>
        <div class="row"><label>描边色数（整图描边用）</label><input id="colors" type="number" min="2" max="32" value="8"></div>
    <div class="row"><label>简化档位</label>
      <select id="simplify"><option value="0">0 · 还原（最贴）</option><option value="1">1 · 差不多</option><option value="2" selected>2 · 一般般（默认）</option><option value="3">3 · 敷衍（最少）</option></select></div>
    <div class="row"><label>分块方式</label>
      <select id="mode"><option value="auto">按位置角色</option><option value="color:coarse">按颜色·粗（二极管）</option><option value="color:mid" selected>按颜色·中</option><option value="color:fine">按颜色·细</option>\n        <option value="trace:all">整图描边（每块像素一个形状）</option><option value="text:linearc">美术字·老管线（推荐）</option><option value="text:95">美术字·快速档</option></select></div>
    <div class="row"><label>同色系再分亮暗</label><input type="checkbox" id="lsplit"></div>
    <div class="row"><label>描边按实测宽度规整</label><input type="checkbox" id="stroke"></div>
    <div class="row"><label>美术字分层</label><select id="layering"><option value="merged" selected>合并式（字身/部件/点缀）</option><option value="block">逐块式（字形 + 每条曲线各一层）</option></select></div>
    <div class="row"><label>内部放大</label>
      <select id="upscale"><option value="auto">自动</option><option value="0">不放大</option>
      <option value="2">×2</option><option value="3">×3</option><option value="4">×4</option></select></div>
    <div class="row"><label>平滑锚点</label><input type="checkbox" id="smooth" checked></div>
    <h2>图层</h2>
    <table id="tbl"><thead><tr><th>名称</th><th class="n">子路径</th><th class="n">锚点</th><th class="n">角点</th></tr></thead><tbody></tbody></table>
    <h2>输出</h2>
    <div id="path">（还没生成）</div>
    <div class="row"><button class="pri" id="btnPsd">在 PS 打开</button><button id="btnDir">打开文件夹</button></div>
    <h2>操作</h2>
    <div class="row"><button id="btnAgain">重新生成</button><button id="btnPick">换图片</button><button id="btnClear">清除当前图片</button></div>
    <h2>批量队列</h2>
    <div id="queue"><div class="hint">还没排任务</div></div>
    <p class="hint">拖进来的图不会上传，全部在本机处理。</p>
  </aside>
</main>
<script>
const $=s=>document.querySelector(s);
let cur=null, last=null, busy=false, queue=[], running=false;

function setStatus(t,cls){const s=$('#status');s.className=cls||'';s.innerHTML=t}
function params(){return{alpha:+$('#alpha').value,color:+$('#color').value,
 min_area:+$('#min_area').value,layers:+$('#layers').value,
 simplify:+$('#simplify').value,mode:$('#mode').value,light_split:$('#lsplit').checked,stroke:$('#stroke').checked,colors:parseInt($('#colors').value||'8',10),layering:$('#layering').value,
 upscale:$('#upscale').value,smooth:$('#smooth').checked}}

function paintQueue(){
  const q=$('#queue');
  if(!queue.length){q.innerHTML='<div class="hint">还没排任务</div>';return}
  q.innerHTML=queue.map((it,i)=>{
    const cls=it.state==='done'?'done':it.state==='now'?'now':it.state==='bad'?'bad':'';
    const tail=it.state==='done'?(' · '+it.layers+' 层 / '+it.knots+' 锚点'):
      it.state==='bad'?(' · '+it.msg):it.state==='now'?' · 处理中…':' · 等待';
    return `<div class="${cls}">${i+1}. ${it.name}${tail}</div>`}).join('');
}
function show(meta){
  $('#imgSrc').src='/api/file?p='+encodeURIComponent(cur.src)+'&t='+Date.now();
  $('#imgPv').src='/api/file?p='+encodeURIComponent(cur.preview)+'&t='+Date.now();
  $('#imgFlat').src='/api/file?p='+encodeURIComponent(cur.flat)+'&t='+Date.now();
  $('#preview').classList.add('show'); $('#drop').style.display='none';
  const tb=$('#tbl tbody'); tb.innerHTML='';
  cur.layers.forEach(l=>{const tr=document.createElement('tr');
    tr.innerHTML=`<td>${l.name}</td><td class="n">${l.subpaths}</td>
    <td class="n">${l.knots}</td><td class="n">${l.corner}</td>`; tb.appendChild(tr)});
  $('#path').textContent=cur.psd;
  const m=meta||{};
  setStatus(`完成 · ${cur.size[0]}×${cur.size[1]} · ${cur.layers.length} 层 · `+
    `放大${m.upscale||1}× · 简化${m.simplify} · ${(cur.psd_size/1048576).toFixed(2)}MB`,'ok');
}
async function doBytes(bytes,name){
  const r=await fetch('/api/convert',{method:'POST',headers:{'X-Name':encodeURIComponent(name),
    'X-Params':JSON.stringify(params())},body:bytes});
  const j=await r.json();
  if(!j.ok)throw new Error(j.error||'失败');
  cur=j; return j;
}
async function doPath(p){
  const r=await fetch('/api/convert_path',{method:'POST',headers:{'X-Params':JSON.stringify(params())},
    body:JSON.stringify({path:p})});
  const j=await r.json();
  if(!j.ok)throw new Error(j.error||'失败');
  cur=j; return j;
}
async function runQueue(){
  if(running)return; running=true;
  for(const it of queue){
    if(it.state!=='wait')continue;
    it.state='now'; paintQueue(); setStatus('<span class="spin"></span>正在拆 '+it.name+' …');
    try{
      const j=it.bytes?await doBytes(it.bytes,it.name):await doPath(it.path);
      it.state='done'; it.layers=j.layers.length;
      it.knots=j.layers.reduce((a,b)=>a+b.knots,0); show(j.meta);
    }catch(e){it.state='bad'; it.msg=e.message; setStatus('出错：'+e.message,'err')}
    paintQueue();
  }
  running=false;
  const ok=queue.filter(q=>q.state==='done').length;
  setStatus(`全部完成 · 成功 ${ok} / ${queue.length} 张`, ok?'ok':'err');
}
function addFiles(fs){
  if(!fs.length)return;
  queue=[]; 
  for(const f of fs) queue.push({name:f.name,state:'wait',file:f});
  paintQueue();
  (async()=>{
    for(const it of queue){ it.bytes=await it.file.arrayBuffer() }
    await runQueue();
  })();
  last=fs[0];
}
const dz=$('#drop');
dz.addEventListener('click',()=>$('#file').click());
$('#file').addEventListener('change',e=>addFiles([...e.target.files]));
['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('hot')}));
['dragleave'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('hot')}));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('hot');
  addFiles([...e.dataTransfer.files].filter(f=>/\.(png|jpe?g|webp)$/i.test(f.name)||f.type.startsWith('image/'))) });
$('#btnAgain').onclick=()=>{ if(cur){(async()=>{
    queue=[{name:cur.psd.split('\\').pop().replace(/\.psd$/,''),state:'wait',path:cur.src}];
    paintQueue(); await runQueue(); })()} else setStatus('先拖一张图进来','err') };
$('#btnPick').onclick=()=>$('#file').click();
$('#btnClear').onclick=()=>{
  cur=null; last=null; queue=[]; paintQueue();
  const tb=$('#tbl tbody'); if(tb) tb.innerHTML='';
  $('#preview').classList.remove('show'); $('#drop').style.display='';
  $('#path').textContent='（还没生成）'; $('#file').value='';
  setStatus('已清空，可以再拖一张进来');
};
window.addEventListener('paste',e=>{
  const items=(e.clipboardData||{}).items||[];
  for(const it of items){
    if(it.type&&it.type.indexOf('image/')===0){
      e.preventDefault();
      const f=it.getAsFile();
      if(f){
        const ext=(f.type.split('/')[1]||'png').replace('jpeg','jpg');
        const named=new File([f],'粘贴_'+Date.now()+'.'+ext,{type:f.type});
        addFiles([named]);
      }
      return;
    }
  }
});
$('#path').onclick=()=>{ if(cur) $('#btnDir').onclick() };
$('#btnPsd').onclick=()=>{ if(!cur)return setStatus('还没生成','err');
  fetch('/api/open',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({path:cur.psd,how:'open'})}).then(r=>r.json())
    .then(j=>setStatus(j.ok?'已交给 PS 打开':'打不开：'+(j.error||'未知原因'),j.ok?'ok':'err'))
    .catch(e=>setStatus('打不开：连接不上本地服务（窗口关掉了吗）','err')) };
$('#btnDir').onclick=()=>{
  if(!cur) return setStatus('还没生成，先拖一张图进来','err');
  fetch('/api/open',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({path:cur.dir,how:'folder'})})
    .then(r=>r.json())
    .then(j=>setStatus(j.ok?'已在资源管理器里打开':'打不开：'+(j.error||'未知原因'),j.ok?'ok':'err'))
    .catch(e=>setStatus('打不开：连接不上本地服务（窗口关掉了吗）','err'));
};
const q=new URLSearchParams(location.search);
// 兼容两种写法：URL 编码过的，以及 bat 直接塞进来的原始路径（含反斜杠/中文）
let rawOpen=q.get('open');
if(rawOpen){
  let cand=rawOpen;
  try{ cand=decodeURIComponent(rawOpen) }catch(e){}
  if(!/[\\/]/.test(cand)) cand=rawOpen;
  window.__curPath=cand;
  queue=[{name:cand.split(/[\\/]/).pop(),state:'wait',path:cand}];
  paintQueue(); runQueue(); }
window.addEventListener('dragover',e=>{e.preventDefault()});
window.addEventListener('drop',e=>{e.preventDefault()});
</script></body></html>
"""

class Handler(BaseHTTPRequestHandler):
    server_version = "ui2psd/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/api/file":
            qs = urllib.parse.parse_qs(u.query)
            p = qs.get("p", [""])[0]
            if p and os.path.exists(p):
                ext = os.path.splitext(p)[1].lower()
                ctype = {".png": "image/png", ".jpg": "image/jpeg",
                         ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "application/octet-stream")
                with open(p, "rb") as fh:
                    return self._send(200, fh.read(), ctype)
            return self._send(404, json.dumps({"ok": False, "error": "no file"}))
        if u.path == "/api/health":
            return self._send(200, json.dumps({"ok": True}))
        return self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            if u.path == "/api/convert":
                name = urllib.parse.unquote(self.headers.get("X-Name", "drop.png"))
                params = json.loads(self.headers.get("X-Params") or "{}")
                os.makedirs(os.path.join(OUTROOT, "_inbox"), exist_ok=True)
                tmp = os.path.join(os.path.join(OUTROOT, "_inbox"), safe_name(name))
                with open(tmp, "wb") as fh:
                    fh.write(raw)
                res = convert(tmp, params)
                return self._send(200, json.dumps(res, ensure_ascii=False))
            if u.path == "/api/convert_path":
                body = json.loads(raw.decode("utf-8") or "{}")
                params = json.loads(self.headers.get("X-Params") or "{}")
                src = body.get("path") or ""
                if not src or not os.path.exists(src):
                    return self._send(200, json.dumps({"ok": False, "error": "文件不存在"}))
                res = convert(src, params)
                return self._send(200, json.dumps(res, ensure_ascii=False))
            if u.path == "/api/open":
                body = json.loads(raw.decode("utf-8") or "{}")
                p, how = body.get("path", ""), body.get("how", "open")
                if not p or not os.path.exists(p):
                    return self._send(200, json.dumps({"ok": False, "error": "路径不存在"}))
                if how == "folder":
                    # 目录：直接打开这个文件夹；文件：打开所在文件夹并选中
                    if os.path.isdir(p):
                        subprocess.Popen(["explorer", os.path.normpath(p)])
                    else:
                        subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
                else:
                    os.startfile(p)  # noqa: S606
                return self._send(200, json.dumps({"ok": True}))
        except Exception as e:
            traceback.print_exc()
            return self._send(200, json.dumps(
                {"ok": False, "error": str(e)}, ensure_ascii=False))
        return self._send(404, json.dumps({"ok": False, "error": "unknown"}))

def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0

def main():
    port = int(os.environ.get("UILAYER_PORT") or os.environ.get("UI2PSD_PORT") or PORT_DEFAULT)
    if port_in_use(port):
        # 已经有实例在跑：直接把界面打开，不静默退出
        print("already running on", port, flush=True)
        try:
            import webbrowser
            webbrowser.open("http://127.0.0.1:%d" % port)
        except Exception:
            pass
        return
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("ui2psd on http://127.0.0.1:%d" % port, flush=True)
    try:
        import webbrowser
        webbrowser.open("http://127.0.0.1:%d" % port)
    except Exception:
        pass
    srv.serve_forever()

if __name__ == "__main__":
    try:
        _n, _mb = cleanup_old()
        if _n:
            print('已清理 %d 个旧输出文件夹，释放 %.1f MB' % (_n, _mb))
    except Exception:
        pass
    main()
