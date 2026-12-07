# 矢量图转 PSD / vector-to-psd

把**一张位图 / UI 图**（按钮、面板、条带、页签、美术字）拆成**可编辑的分层形状 PSD**：每层都是 Photoshop 里的**形状图层**（矢量蒙版），不是位图。

全本地运行，不上传任何图片；不需要云端模型；写 PSD 不依赖 Photoshop。

```
输入 PNG ──► 取实体掩膜 ──► 4× 超采样描轮廓 ──► 直线 + 三次贝塞尔拟合
        ──► 平滑/角点判定 ──► 按颜色或位置分层 ──► 分层形状 PSD
```

## 效果预览

> **现阶段能力边界**：对 PNG 素材、或纯色背景上的矢量图，基本能做到还原；美术字只能做到**大体形状**（笔画边缘会略钝，细节需要人工微调）；**带渐变的背景、或透明度较低的图形（半透明覆层、光效）会失败**——这类目前拆不出可信的形状层。

左→右：位图原件 / 描出来的轮廓与锚点 / PS 里的形状路径。锚点是拟合出来的，不是逐像素描边，所以能直接拖：

![轮廓与锚点](docs/preview_1_anchor.png)

美术字：左边是原图，右边是从同一张图里拆出来的纯形状层（透明底，可继续加图层样式）：

![美术字拆层](docs/preview_2_logo.png)

装饰件分层（上：原图；下左：整件形状；下右：细节层丢失时的坏例，用来对照说明"同色系细节会被并掉"这个已知缺点）：

![装饰件分层](docs/preview_3_decor.png)

## 安装（三种，挑一种）

**① 免安装版（不需要 Python，推荐给只想用的人）**

去 [Releases](https://github.com/yzq1076619203-bit/vector-to-psd/releases) 下载 `vector-to-psd-0.0.1-win64.zip`，解压后双击 `vector-to-psd.exe`，浏览器会自动打开 `http://127.0.0.1:8791`。

**② 一键安装（本机已有 Python 3.9 ~ 3.13）**

双击 `install_windows.bat`（自动建虚拟环境并装依赖），装完双击 `run_server.bat` 启动界面。

**③ pip 安装**

```bash
# 从 Releases 下载 vector_to_psd-0.0.1-py3-none-any.whl 后本地安装
pip install vector_to_psd-0.0.1-py3-none-any.whl
vector-to-psd examples/demo_button.png --mode color:fine
vector-to-psd-server          # 启动网页界面
```

兼容性：Windows 10 / 11（64 位）；Python 3.9 ~ 3.13 均可，依赖按 Python 版本自动选（例如 psd-tools 在 3.11+ 装新版、3.9/3.10 自动装 1.24）。macOS / Linux 未测试，理论可用。

## 快速开始

```bash
pip install -r requirements.txt

# 按位置角色拆（默认）
python -m uilayersplitter examples/demo_panel.png

# 按颜色拆，合并力度 fine
python -m uilayersplitter examples/demo_button.png --mode color:fine

# 美术字（亮度判据 + 老管线）
python -m uilayersplitter examples/demo_art_text.png --mode text:linearc
```

输出 `xxx.psd` 和 `xxx_preview.png`。也可以起图形界面：

```bash
python -m uilayersplitter.server     # http://127.0.0.1:8791
```

## 拆法一览

| 档位 | 参数 | 适合 | 特点 |
|---|---|---|---|
| 按位置角色 | `--mode auto` | 面板、卡片、整屏 UI | 按画面上/中/下、左/中/右分组，层名是「顶部装饰 / 中部主体 / 底部装饰」 |
| 按颜色 | `--mode color:coarse\|mid\|fine` | 两三个主色为主的件 | 每个颜色一层，层名带 `色#rrggbb`；`coarse` 合并最狠（棕全归棕），`fine` 拆最细 |
| 美术字·老管线 | `--mode text:linearc` | 艺术字、logo 字 | 亮度判据抠字形，字形层 + 每条曲线各一层，锚点按"直线+贝塞尔"拟合 |
| 美术字·快速 | `--mode text:95` | 同上，要快 | 同一套亮度判据，但用内置简化，不调外部脚本 |

简化档位 `--simplify 0..3`：0 最还原、3 最敷衍。细长描边加 `--stroke` 会按实测宽度重画成等宽带。

## 优点

- **输出是真形状图层**：在 PS 里能用直接选择工具拖锚点、改填充、缩放不糊。这一点比"抠成透明 PNG"实用得多。
- **锚点少**：矩形 4 个、椭圆 4 个、圆角矩形 8 个；实测一张 212×56 的按钮能压到 10～20 个锚点，面板一百来个。
- **纯本地、零依赖云服务**：只看 alpha 和颜色，没有模型下载，没有显卡要求，CPU 上 3～30 秒。
- **不依赖 Photoshop**：写 PSD 用包内自带的形状层模板（`assets/template.psd`），开源版不要求装 PS。
- **可复现的参数**：所有阈值都在命令行里，同样的图同样的参数出同样的结果。

## 缺点（请先看这段）

- **它认的是像素边界，不是语义**。同一个颜色的花纹和底板会被并成一层；被遮挡的部件补不出来；半透明叠加、发光羽化的地方会变成"糊边"或者丢细节。
- **读不出图层样式**：导出的层是纯色形状，没有描边/外发光/内阴影。原本靠图层样式堆出来的立体感会变平。
- **层名没有语义**：只有「中部主体 / 自由曲线3 / 色#a86852」这种机械名，不会叫「左飘带」。想要语义名得人工改，或者等你自己的模板库。
- **渐变字会被拍成单色**：每层只取一个平均色，渐变要靠事后加图层样式补。
- **大图慢**：4 倍超采样下，2000px 宽的图要几十秒。
- **它不适合替代 See-through 那类模型**：像 [See-through](https://github.com/shitagaki-lab/see-through) 这种「单张立绘拆 20 多层语义部件」的效果，是海量成对数据训练出来的先验，靠规则永远追不上。这个工具解决的是**工程件**（按钮/面板/条带）的拆层，不是角色立绘。

## 环境变量

| 变量 | 作用 |
|---|---|
| `UILAYER_TEMPLATE` | 指定自己的形状层模板 PSD（默认用包内 `assets/template.psd`） |
| `UILAYER_OUT` | 服务端输出目录（默认 `./out`） |
| `UILAYER_PORT` | 服务端端口（默认 8791） |
| `UILAYER_PYLIBS` | 额外的库目录（比如你把依赖装到自定义路径） |
| `UILAYER_CACHE` | 模板缓存目录 |

## 原理

1. **掩膜**：有 alpha 就用 `alpha > 阈值`；没有 alpha 就用四角底色做参照算色差。
2. **超采样**：把掩膜放大 4 倍再描边，等于"先想清楚边界，再落回原分辨率"，边缘更准。
3. **描轮廓**：`cv2.findContours` 取 RETR_CCOMP，外轮廓与内洞分开；内洞用子路径的「排除重叠」保持挖空（字腔、回纹镂空靠它）。
4. **拟合**：RDP 抽稀 → 每段先试"直线"（偏离小于容差就留两个角点）→ 不行再试三次贝塞尔（闭式最小二乘求两个手柄）→ 仍不行才继续分段。
5. **平滑/尖角**：转角大于 62° 判角点（保留硬边），否则写切线手柄（长度取相邻锚点间距 1/3），再做 2 轮轻度 fairing。
6. **分层**：位置模式按画面分区；颜色模式按量化色板聚类，每色一层。
7. **写 PSD**：读包内模板的形状层记录，复制 N 份，逐层替换矢量蒙版（`vmsk`）与图层包围盒，填充色写进 `vscg`/`strokeStyleContent`。

## 已知坑（踩过的）

- 形状层的颜色**不在** `SoCo`（SOLID_COLOR_SHEET_SETTING）里，在 `VectorStrokeContentData` 的 `Clr ` 与 `VectorStrokeData` 的 `strokeStyleContent`；
- 自己造 `SoCo` 会让 `psd-tools` 报 `Invalid data section size`；
- 必须删掉 `vogk`（VECTOR_ORIGINATION_DATA），否则 Photoshop 报「错误 8000: 无法打开文件」；
- knot 坐标是 `(y, x)`，且按整幅画面归一化，不是按图层包围盒。

## 许可

MIT，见 [LICENSE](LICENSE)。示例图（`examples/demo_*.png`）是脚本自绘的几何图形，可自由使用。
