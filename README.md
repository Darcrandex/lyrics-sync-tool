# lyrics-sync

为 **AI 生成歌曲** 生成带时间戳的歌词文件：标准 LRC（行级）＋ 增强 LRC（逐字）＋ 质检报告。

核心原则：**语音识别只当“时间探针”，文字永远以原歌词为准。**
ASR 的错字、漏字、间奏幻听只影响时间锚点，不会改变输出的歌词文字。

实现原理见下文「工作原理」，关键取舍见「相对技术方案的补充与取舍」。

---

## 操作手册：从克隆到第一份歌词文件

本手册面向第一次接手本项目的开发者，按顺序执行即可从零得到带时间戳的 LRC / 增强 LRC 与质检报告。全流程：

```text
确认前置环境 → 克隆仓库 → 一键初始化 → 激活虚拟环境 → 放入音频与歌词 → 生成歌词 → 查看质检报告 → 按需微调
```

### 步骤 0：确认前置条件

| 依赖 | 要求 | 安装方式 |
|---|---|---|
| Python | ≥ 3.10（3.13 实测所有依赖都有预编译 wheel，无需源码编译） | Windows：`winget install -e --id Python.Python.3.13`；Ubuntu/Debian：`sudo apt install python3 python3-venv`；macOS：`brew install python@3.13` |
| ffmpeg / ffprobe | 用于统一解码音频、探测时长 | Windows：`winget install -e --id Gyan.FFmpeg`；Ubuntu/Debian：`sudo apt install ffmpeg`；macOS：`brew install ffmpeg` |
| NVIDIA GPU + CUDA | 可选，但强烈建议（有 GPU 识别快十几倍） | 装好显卡驱动即可，cuBLAS / cuDNN 9 由初始化脚本自动装入 `.venv`；无显卡可走 CPU |

装完**重开终端**，逐条验证：

```bash
python --version    # Python 3.10.x 或更高
ffmpeg -version     # 能打印版本号即可
```

> Windows 常见坑：若 `python --version` 报 `Python was not found; run without arguments to install from the Microsoft Store...`，说明命中的是系统「应用执行别名」占位符而非真解释器，按上表安装正式 Python 并重开终端即可；也可在「设置 → 应用 → 高级应用设置 → 应用执行别名」中关闭 `python.exe` / `python3.exe` 别名。
> 若 ffmpeg 装在非标准位置，设环境变量 `LYRICS_SYNC_FFMPEG_DIR` 指向其 `bin` 目录。

### 步骤 1：克隆仓库

```bash
git clone <repo-url> lyrics-sync
cd lyrics-sync
```

把 `<repo-url>` 换成实际仓库地址。以下命令默认都在项目根目录执行。

### 步骤 2：一键初始化

```bash
python scripts/setup.py
```

脚本只依赖 Python 标准库，跨 Windows / macOS / Linux，依次完成 8 件事：

1. 检查 Python 版本；2. 创建/复用 `.venv`；3. `pip install -r requirements.txt` + `pip install -e .`（注册 `lyrics-sync` 命令）；
4. 检测 NVIDIA GPU 并装 cuBLAS/cuDNN 9（`--cpu` 跳过）；5. 检查 ffmpeg/ffprobe（找不到时给出各平台安装命令）；
6. 生成**本机专属** `config.yaml`（模型缓存指向项目内 `.cache/models`，语种默认 `auto`）；
7. 确保 `input/`、`output/` 存在；8. 可选预下载模型；最后跑一遍 142 项单元测试并打印下一步命令。

看到单测全部通过即初始化成功。脚本是**幂等**的：已有 `.venv` / `config.yaml` 不会被覆盖，依赖已满足时 pip 直接跳过，可反复运行；pip 缓存与临时文件都放在项目 `.cache/` 下，不会撑爆系统盘。

按你的机器情况按需加参数：

| 场景 | 命令 |
|---|---|
| 常规启动 | `python scripts/setup.py` |
| 顺便预下载模型（约 3.1 GB，省得首次运行等） | `python scripts/setup.py --with-model` |
| 国内网络下载模型 | `python scripts/setup.py --with-model --mirror` |
| 没有 NVIDIA 显卡 / 只想用 CPU | `python scripts/setup.py --cpu` |
| 连 ffmpeg 一起装（可能需要管理员权限） | `python scripts/setup.py --install-ffmpeg` |
| 只体检、不安装 | `python scripts/setup.py --check` |
| 虚拟环境放在别处 | `python scripts/setup.py --venv D:\envs\lyrics-sync` |
| 环境坏了重建 | `python scripts/setup.py --force` |
| 兼容旧参数（测试只用标准库 `unittest`） | `python scripts/setup.py --dev` |

> `.venv/`、`.cache/`、`config.yaml`、`input/*`（音频与歌词）、`output/` 都已在 `.gitignore` 中，本机相关文件不进仓库，由每位开发者各自生成。
>
> **整目录搬移**（换盘 / 换机器）：连同 `.cache/models` 一起拷走即可，缓存路径是相对路径（以 `config.yaml` 所在目录为基准）不用改；`.venv` 里的路径是机器绑定的，`setup.py` 会检测到旧路径并自动重建。`ffmpeg` 走 `PATH` / `LYRICS_SYNC_FFMPEG_DIR`，不随目录走。

### 步骤 3：激活虚拟环境

初始化已在项目根目录建好 `.venv`，激活后 `python` 与 `lyrics-sync` 才会指向这个环境：

| 终端 | 激活命令 |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Git Bash / MSYS2 | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

激活后提示符前出现 `(.venv)`，用 `deactivate` 退出。确认解释器指向虚拟环境：

```powershell
python -c "import sys; print(sys.executable)"
# 应输出 <项目目录>\.venv\Scripts\python.exe
```

不想激活也可以直接调用虚拟环境中的可执行文件：Windows 用 `.\.venv\Scripts\python.exe` / `.\.venv\Scripts\lyrics-sync.exe`，macOS/Linux 用 `.venv/bin/python` / `.venv/bin/lyrics-sync`。激活只在当前终端窗口生效，新开窗口需重新激活。

> 若 PowerShell 提示禁止运行脚本，先执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` 临时放开当前窗口。

### 步骤 4：准备输入素材

把**音频**与**一字不差的纯文本歌词**放进 `input/`，建议同名以便对应：

```text
input/
├── song.mp3      # mp3 / wav / m4a / flac 等 ffmpeg 可解码的格式均可
└── song.txt      # UTF-8 纯文本歌词，与音频逐字对应
```

歌词要求：

- **文字永远以原歌词为准**：ASR 只当「时间探针」取锚点，错字不会写进输出，所以歌词本身要写对。
- 保留分段空行（会作为分段标记写入 LRC 并补时间戳）；`[Intro]`、`[Verse 1]` 这类中括号制作说明默认删除（可用 `--keep-square-brackets` 保留），详见「歌词清洗规则」。
- 不需要手写时间戳；若输入歌词已带 `[mm:ss.xx]` 标签，会被剥掉后重新对齐。

**还没准备素材？** 可先用仓库自带的 `samples/` 跑一遍**无需模型**的冒烟流程，验证环境是否正常：

```bash
lyrics-sync realign --asr samples/fake_asr_words.json \
                    --lyrics samples/demo_lyrics.txt \
                    --outdir output/demo_realign --title 夜航星
```

约 0.1 秒完成，生成 `夜航星.lrc`、`夜航星.enhanced.lrc`、`夜航星.srt`、`report.md`、`report.json` 和 `debug/`（预期 OK 5 / CHECK 1）。

### 步骤 5：生成歌词文件（核心命令）

```bash
lyrics-sync run --audio input/song.mp3 --lyrics input/song.txt \
                --outdir output/song --lang en --title "Song Title"
```

其他语种同理，路径含空格时加引号：

```bash
# 日语歌（完整流水线：预处理 → 识别 → 对齐 → 渲染与质检）
lyrics-sync run --audio "input/雪だるまの一夜.mp3" --lyrics "input/雪だるまの一夜.txt" \
                --outdir output/yukidaruma --lang ja --title 雪だるまの一夜
```

参数要点：

- `--audio` / `--lyrics`：音频与歌词路径；`run` 会先用 ffmpeg 统一解码为 16 kHz 单声道 PCM，再识别、对齐、渲染、打分。
- `--outdir`：产物目录，不存在会自动创建；`--title` 用于输出文件名与 LRC 标题。
- `--lang`：显式固定语种（`zh` / `en` / `ja` / `ko` / `auto` 等）。
- `--model`：默认 `large-v3`（约 3.1 GB，首次运行自动下载到 `.cache/models`）；国内网络可设 `HF_ENDPOINT=https://hf-mirror.com`，或用 `python scripts/setup.py --with-model --mirror` 预下载；下载支持断点续传，也可复用已下载模型，见「环境安装（手动方式）」。
- 无 NVIDIA 显卡：加 `--device cpu --compute-type int8`（慢很多，但流程与结果口径一致）。

> ⚠️ **务必显式传 `--lang`**。`setup.py` 生成的 `config.yaml` 里语种默认是 `auto`，若本机手动改成了固定语种（如 `zh`），不传 `--lang` 时日语/英语歌会按中文拼音口径处理，锚定率会明显变差。语种不确定就用 `--lang auto`（按歌词文本判定）。

常用参数速查：

| 参数 | 说明 |
|---|---|
| `--lang` | 语种（`zh`/`en`/`ja`/`ko`…）；`auto` = 按歌词文本判断语种并让 Whisper 自检测。优先级最高，会同时覆盖 `asr.language` 与 `lyrics.language` |
| `--model` | `large-v3`（默认）/ `large-v3-turbo` / `medium` |
| `--engine` | `faster-whisper`（默认）/ `mlx-whisper`（Apple Silicon） |
| `--device` / `--compute-type` | `cuda`+`float16` / `cpu`+`int8` / 留空自动 |
| `--resume` | 已有识别结果且音频哈希一致时跳过识别（改歌词、调参时省掉几十秒） |
| `--from-asr <json>` | 导入外部引擎或在线 API 的词级时间戳，走同一套对齐 |
| `--separate-vocals` | 先用 Demucs 分离人声再识别（需 `pip install demucs`） |
| `--vad` / `--no-vad` | 开启 / 关闭 VAD 过滤（默认跟随配置，通常关；**歌唱场景实测会严重掉锚点**，仅在幻听失控时试）。`--no-vad` 可覆盖 `config.yaml` 里的 `asr.vad_filter: true` |
| `--shift <秒>` | 整体平移时间，正数后移 |
| `--no-enhanced` / `--no-srt` / `--vtt` | 控制额外产物 |
| `--keep-square-brackets` | 保留中括号 `[...]` / `［...］` 内的内容并作为歌词（**默认一律删除**；LRC 元信息标签与时间戳仍丢弃） |
| `--no-blank-lines` | 不保留歌词原文的空行（默认保留，并补时间戳写入 LRC） |
| `--drop-unknown-markers` | 整行被圆括号 / `【】` 包住且不是已知标记词时也丢弃 |
| `--config <path>` | 指定配置文件（默认 `./config.yaml` 或项目根 `config.yaml`） |

### 步骤 6：查看产物与质检

运行结束后，全部产物写入 `output/<歌名>/`：

| 文件 | 用途 |
|---|---|
| `<歌名>.lrc` | **主要交付物**：标准 LRC，行级时间戳 |
| `<歌名>.enhanced.lrc` | 增强 LRC：逐字 / 逐词时间戳，适合卡拉 OK |
| `<歌名>.srt` / `.vtt` | 字幕，便于导入剪映 / Premiere（加 `--vtt` 额外输出 WebVTT） |
| `report.md` / `report.json` | 逐行质检报告，**先看这个** |
| `debug/asr_words.json` | 识别原始词表，供后续秒级重对齐复用 |
| `debug/aligned.json` 等 | 逐字时间、来源（锚定 / 插值）、歌词单元等调试数据 |

打开 `output/<歌名>/report.md`：判定分 `OK` / `WARN` / `CHECK` 三档，`CHECK` 与 `WARN` 行置顶；行首是**插值**的行时间戳不可靠，`WARN`/`CHECK` 行务必人工回听。判级依据见「质检判级」，精度边界见「准确性边界（先看这段）」——**歌词文字有硬保证，时间戳精度无硬保证**。

### 步骤 7：微调与复用（可选）

识别是最慢的一步，结果已缓存在 `debug/asr_words.json`。整体偏早/偏晚、改歌词或调阈值时不必重新识别：

```bash
lyrics-sync realign --asr output/yukidaruma/debug/asr_words.json \
                    --lyrics "input/雪だるまの一夜.txt" \
                    --outdir output/yukidaruma --lang ja --title 雪だるまの一夜 --shift 0.12
```

`--shift` 单位为秒，正数后移；直接重跑 `run` 时加 `--resume`，音频哈希一致也会自动跳过识别。

### 出错时先看这里

| 现象 | 处理 |
|---|---|
| `python` 报 `Python was not found` | 安装正式 Python 并重开终端，或激活 `.venv`，见步骤 0 / 步骤 3 |
| 找不到 ffmpeg | 装 ffmpeg 后重开终端，或设置 `LYRICS_SYNC_FFMPEG_DIR`；也可 `setup.py --install-ffmpeg` |
| 模型下载慢 / HTTP 429 / 断网 | 用 `--mirror` 或 `HF_ENDPOINT=https://hf-mirror.com`；支持断点续传，详见「环境安装（手动方式）」 |
| CUDA 报缺 DLL | `setup.py` 会自动装入 cuBLAS/cuDNN；仍不行就 `--device cpu --compute-type int8` |
| 锚定率低、大量 `CHECK` | 确认 `--lang` 正确、歌词与音频逐字对应；再试 `--separate-vocals` 或提高 `beam_size`；**歌唱场景不要开 `--vad`** |
| 更多排错项 | 见文末「常见问题」 |

---

## 目录结构

```text
lyrics-sync/
├── README.md
├── requirements.txt
├── pyproject.toml              # 提供 lyrics-sync 命令
├── .gitignore / .gitattributes # 本机文件不入库；统一 LF 换行
├── config.example.yaml         # 全部可调参数（带注释）
├── config.yaml                 # 本机配置（setup.py 生成，不提交）
├── scripts/
│   └── setup.py                # 一键初始化（venv + 依赖 + GPU/ffmpeg 检测 + 单测）
├── input/                      # 放你的音频与歌词（同名 .mp3 + .txt 最省事；内容不提交）
├── output/                     # 运行产物（不提交）
├── samples/                    # 冒烟测试素材（假识别结果、合成语音、示例歌词、备用配置）
├── .cache/                     # pip 缓存、临时文件、模型缓存（可整目录删除）
├── src/lyrics_sync/
│   ├── cli.py                  # 命令行入口（run / realign）
│   ├── config.py               # 默认值 + YAML + CLI 覆盖
│   ├── lang.py                 # 语种判定与文字规范化（拼音/读音/词形/数字）
│   ├── preprocess.py           # ① ffmpeg 解码、探测时长、可选人声分离
│   ├── transcribe.py           # ② ASR：faster-whisper / mlx-whisper，统一词级时间表
│   ├── lyrics.py               # 歌词清洗（中括号/标记/空行）、切分对齐单元、拼音/读音化
│   ├── align.py                # ③ Needleman–Wunsch（Gotoh 仿射空位）+ 锚点 + 插值
│   ├── timeline.py             # 单调性约束、极短间隙均摊、行级时间与尾音
│   ├── render.py               # ④ LRC / 增强 LRC / SRT / WebVTT（含空行时间戳）
│   ├── report.py               # 置信度评分与质检报告
│   └── __main__.py             # python -m lyrics_sync
└── tests/                      # 单元测试（142 项）
```

---

## 环境安装（手动方式）

> 一般直接按上面的「操作手册」跑 `python scripts/setup.py` 即可；本节是脚本内部步骤的说明，便于排查或自定义环境。


### 1. Python 依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .            # 安装 lyrics-sync 命令
```

Python 3.10+ 即可；本机实测 **3.13.14** 下全部依赖都有预编译 wheel，无需源码编译。

### 2. ffmpeg

| 平台 | 命令 |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| Ubuntu / Debian | `sudo apt update && sudo apt install -y ffmpeg` |
| macOS | `brew install ffmpeg` |

装完重开终端。程序会自动发现 winget 安装的 ffmpeg；若仍找不到，用环境变量
`LYRICS_SYNC_FFMPEG_DIR` 指向其 `bin` 目录。

### 3. NVIDIA GPU（可选，但强烈建议）

```bash
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

Windows 上**无需手工改 PATH**：`transcribe.py` 会在加载模型前自动把这些包里的
`nvidia/*/bin` 目录加入 DLL 搜索路径。Linux 上如报缺库，再设：

```bash
export LD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/nvidia/cublas/lib:.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
```

配不通就直接退回 CPU：`--device cpu --compute-type int8`，流程不受影响（只是慢很多）。

### 4. 模型

首次运行自动从 HuggingFace 下载 `Systran/faster-whisper-large-v3`（约 3.1 GB）。

- 国内网络：启动前设 `HF_ENDPOINT=https://hf-mirror.com`（Windows: `setx HF_ENDPOINT "https://hf-mirror.com"` 后重开终端）
- 指定缓存目录：`config.yaml` 的 `asr.model_cache_dir`，或环境变量 `LYRICS_SYNC_MODEL_DIR`（配置值优先；配置里的相对路径以 **config.yaml 所在目录**为基准，不随当前工作目录变化，整目录搬移不用改）
  （C 盘空间紧张时务必指到其他盘）
- 镜像限流（HTTP 429）时重试即可，模型支持断点续传
- **复用已下载的模型**：把模型按 HF 缓存结构放到缓存目录（`models--Systran--faster-whisper-large-v3/`，至少含 `snapshots/<rev>/model.bin` 等文件），
  `setup.py`（含 `--with-model`）与 `--check` 会检测到并直接跳过下载、不访问网络；运行时自动带 `local_files_only=True`，断网也能启动。
  如果手动下载的是平铺文件夹（目录里直接有 `model.bin`、`config.json`），把 `asr.model` 设为该目录路径即可（支持相对 `config.yaml` 的路径），同样离线加载。
  下载中断/文件不全的缓存不会被误判为可用，仍会正常补齐下载。

---

---

## 歌词清洗规则

输入是「一字不差的纯文本歌词」，但 AI 生成的歌词常混着制作说明。清洗在 `lyrics.py`：

| 内容 | 默认行为 | 开关 |
|---|---|---|
| 中括号 `[...]` / `［...］` | **一律删除**（整行、行内、未闭合跨行都删）；它们是给 AI 的制作说明（`[Intro]`、`[Music Box and Soft Room Tone]`、`[Soft, Storytelling]`…），不是歌词。关闭开关后整行按歌词保留（含 `[Intro]` 等段落标记词），仅 LRC 元信息标签与时间戳仍丢弃 | `--keep-square-brackets` / `lyrics.drop_square_brackets` |
| 圆括号 / `【】` | 只丢**已知标记词**（`（间奏）`、`【副歌】`、`(Chorus)`…）；未知内容默认保留，避免误删真歌词 | `--drop-unknown-markers` / `lyrics.drop_unknown_markers` |
| LRC 元信息行、纯时间戳行 | 删除（输入若已带 `[mm:ss.xx]` 会被剥掉时间戳后重新对齐） | — |
| 纯标点 / 纯符号行 | 不算有效行，丢弃 | — |
| **空行** | **保留为分段标记**，并补时间戳写入 LRC / 增强 LRC | `--no-blank-lines` / `lyrics.keep_blank_lines` |

### 空行的时间戳规则

空行输出为**只有时间戳、没有文字**的一行，语义是「上一段唱完」：

| 位置 | 时间 |
|---|---|
| 段间空行 | 第一个落在上一行的行尾（`line_end`）；连续多个则在「上一行行尾 → 下一行开始」之间均分 |
| 段首空行（第一个歌词行之前） | 落在 `[0, 第一行开始]` 之间（单条即 `[00:00.00]`） |
| 段尾空行（最后一行之后） | 落在 `[最后一行行尾, 音频时长]` 之间 |

保证**严格递增、不与任何歌词行时间戳重复、不超出音频时长**。空行不参与对齐，不算有效行，
不影响时间轴与质检判定。SRT / WebVTT **不写**空行（空行在这两种格式里是块分隔符）。

效果：

```text
[00:44.98]きみの声だけ ちょうど入る
[00:47.45]                          ← 空行分段（上一行唱完时刻）
[00:47.46]鐘がゆっくり 屋根を越えてく
```

> 若歌曲段落首尾相接（上一行 47.46 结束、下一行 47.46 开始），空行会紧贴下一行、在播放器里几乎一闪而过——
> 这是歌曲本身没有间奏造成的。空行取「上一段唱完」而不是提前，是为了不提前清掉上一句歌词。

---

## 多语种支持

对齐单元与相似度口径按语种切换（实现在 `lang.py` + `lyrics.py` + `align.py`）：

| 语种 | 切分单元 | 相似度口径 | 能容忍的差异 |
|---|---|---|---|
| 中文 `zh` | 汉字按单字 | 字面 1.0 → 无声调拼音 0.9 → 拼音模糊 ×0.8 | 同音/近音错字（星/心、在/再） |
| 日语 `ja` | 汉字/假名按单字 | 字面 1.0 → 假名读音 0.9 → 多读音候选 0.85 → 读音前缀 0.7 → 模糊 | 汉字↔假名、片假名↔平假名、半角假名、长音符、复合词读音 |
| 韩语 `ko` | 谚文按音节 | 字面 1.0 → 字面模糊 | 空格与标点差异 |
| 英语 `en` | 按单词 | 词形等价 0.9 → fuzzy ≥ 0.75 | 词形（walk/walking、love/loved）、撇号（don't/dont）、重音（café/cafe）、数字词（seven/7） |
| 其它拉丁语种 | 按单词 | 同英语（不做数字词归一） | 词形、重音、撇号 |
| 其它文字（西里尔/希腊/泰…） | 按连续字母数字成词 | 字面 fuzzy | 标点与空格 |

要点：

- **日语不套中文拼音**：汉字的「心」中文读 xin、日语读 こころ；拼音只在 `zh` 下计算，日语改用 pykakasi 读音。
- **读音按整行取**：单字取读音会丢上下文（君 单独读 くん），按整行分词后再把读音摊到每个字上。
- **多读音候选**：pykakasi 自带的 Kanwa 词典存有多读音（君 → くん/きみ），用于候选匹配，
  所以歌词写假名「きみ」而识别输出汉字「君」也能锚定；单假名候选（生 → き/は/う）会被丢弃以免制造假锚点。
- **`--lang auto`**：按歌词文本判定单元语种（出现假名→ja、谚文→ko、汉字→zh、拉丁→en），同时让 Whisper 自检测识别语种。
- `asr.language`（识别用）与 `lyrics.language`（单元规范化用）可以分开设，例如识别用 `auto`、歌词固定 `ja`。
- **时间戳塌缩降权**：faster-whisper 偶尔会把一整句的词时间戳塌缩到同一时刻（时长≈0），
  同时前面还留着一份正常展开的副本。这类单元标记为 `degenerate`，对齐时权重 ×`align.degenerate_weight`（默认 0.25），
  避免抢走正常副本的锚点（实测可把行首偏差从 3.76s 压到 0.72s 以内）。

已知局限：

- **弱匹配有假锚风险**：日语「读音前缀包含」（sim=0.7）与模糊匹配偏松，实测占锚点 6.5%，个别会配到不相干的字
  （如歌词「や」配到识别「柔」）。这类锚点时间仍取自识别结果，但**建议对 WARN 行人工回听**。
- **多读字仍不保证准确**：pykakasi 的上下文读音判断不保证对，候选读音只是兜底；稳妥做法是把歌词统一成假名。
- **日英混排有缺口**：词形等价（walk/walking）对所有「词」单元都生效，但**数字词归一（seven↔7）只在 `--lang en` 下生效**，
  日语歌里的英文数字词会失去这层容错。
- 英语多词数字（twenty one ↔ 21）不做合并；泰文等无空格文字按连续字母成词，粒度偏粗。

---

## 准确性边界（先看这段）

| 层 | 是否保证 | 说明 |
|---|---|---|
| 歌词文字 | ✅ 硬保证 | 输出永远是原歌词，ASR 错字不会进 LRC |
| 结构 | ✅ 硬保证 | 有效行数与歌词严格一致（重复副歌逐行展开）、时间严格单调、都在音频时长内 |
| 时间戳精度 | ❌ **无硬保证** | 完全取决于识别质量；只能给出锚定率 + 逐行 `OK`/`WARN`/`CHECK` 自检 |

实测（日语真实歌《雪だるまの一夜》）中，57 行的行首时间来源：**41 行**是字面强锚点、**11 行**是弱锚点（读音前缀，sim=0.7）、
**5 行**是插值（时间不可靠，需人工）。另有 3 个锚点落在塌缩时间戳上、15 个锚点识别置信度 < 0.5。

**目前整条链路没有任何真值（ground truth）验证**——「两次识别交叉比对一致」只说明结果稳定，不等于结果正确。
因此：把 `report.md` 当验收依据，`WARN`/`CHECK` 行务必回听；行首是插值的行不要直接用于逐字卡拉 OK。

---

## 输出文件

| 文件 | 说明 |
|---|---|
| `<歌名>.lrc` | 标准 LRC，行级时间戳，重复副歌展开为多条；歌词原文的空行保留并补时间戳（`[mm:ss.xx]` 空文本行） |
| `<歌名>.enhanced.lrc` | A2 增强版：`[行开始]<字开始>字…<行结束>`，英文按单词挂标签；空行同样带时间戳 |
| `<歌名>.srt` / `.vtt` | 字幕（便于导入剪映 / Premiere 做歌词短视频）；空行是块分隔符，故**不**写入原文空行 |
| `report.md` / `report.json` | 逐行质检：`CHECK`/`WARN` 行置顶，含锚定率、平均相似度、ASR 平均概率、弱锚点率、低置信率、备注；`report.json` 每行另带 `blank_before` |
| `debug/asr_words.json` | 识别原始词表（**慢**，可复用；含 `unit_language`、`norm_version`） |
| `debug/lyric_units.json` | 歌词解析出的对齐单元（含空行标记） |
| `debug/aligned.json` | 逐字时间、来源（`anchor` 识别锚定 / `interp` 插值）、匹配对、`degenerate` 标记 |
| `debug/audio_16k.wav` | 统一解码后的 16kHz 单声道音频（可删） |

---

## 工作原理

1. **预处理**：ffmpeg 统一转 16kHz 单声道 PCM，记录音频总时长；
2. **识别**：Whisper `word_timestamps=True` 拿逐词时间；多字词块按字数均分拆成单字 → `asr_words.json`；
3. **对齐**：原歌词清洗成规范化单元序列（中日韩按字、其余按词），用 **Needleman–Wunsch 全局 DP（仿射空位）** 做单调序列比对——
   - 中文：字相同 1.0；拼音相同 0.9（解决“在/再”“星/心”类近音错字）；拼音模糊相似度 ×0.8
   - 日语：字相同 1.0；假名读音相同 0.9（汉字↔假名、片假名↔平假名）；多读音候选 0.85；读音前缀包含 0.7
   - 英文：词形等价 0.9（walk/walking、don't/dont、seven/7）；否则 fuzzy ≥ 0.75
   - 副歌重复 N 遍就顺序匹配 N 遍；间奏幻听因“后面已无对应歌词副本”被 DP 自动丢弃
   - 命中字取 ASR 时间作锚点，未命中字在相邻锚点间线性插值
4. **规整与渲染**：强制单调、极短间隙均摊、行尾尾音余量、空行补时间戳，输出 LRC 并逐行打分。

设计要点：识别一次（慢）可复用，对齐与渲染（快）可反复调参；每个字是“识别匹配”还是“插值推断”全部可查。

---

## 质检判级

| 判定 | 条件 | 处理 |
|---|---|---|
| `OK` | 锚定率 ≥ 0.6、平均相似度 ≥ 0.7、弱锚点占比 < 0.4、低置信锚点占比 < 0.3 | 可直接用 |
| `WARN` | 锚定率 0.3–0.6、相似度 0.5–0.7、弱锚点占比 ≥ 0.4 或低置信锚点占比 ≥ 0.3 | 抽听确认 |
| `CHECK` | 锚定率 < 0.3、相似度 < 0.5、弱锚点占比 ≥ 0.6 或低置信锚点占比 ≥ 0.5 | 强烈建议人工回听 |

阈值在 `config.yaml` 的 `report.*` 中可调（`weak_sim` / `low_prob` 定义单个弱锚点、低置信锚点，
`warn_weak_ratio` / `check_weak_ratio` / `warn_low_prob_ratio` / `check_low_prob_ratio` 控制占比阈值）。
判定不只看均值：即使平均相似度/概率不低，**接近一半的锚点是弱锚点（sim < 0.75）或三成锚点识别置信度 < 0.5** 也会被标 `WARN`；
`report.md` 因此新增「弱锚点率」「低置信率」两列，并在被占比规则抬级时于备注列写明具体数量。

---

## 常见问题

| 现象 | 处理 |
|---|---|
| 间奏幻听、重复复读 | DP 归为删除丢弃；必要时 `--vad`（歌唱场景慎用，见下） |
| 识别错漏多、锚定率低 | `--separate-vocals`；提高 `beam_size`；`initial_prompt` 已自动取歌词开头 |
| 整行漏识别 | 插值补位并标 `CHECK` |
| 整体偏早/偏晚 | `--shift +0.15`（秒，正数后移）后 `realign` 秒级重出 |
| 重复行只识别出一遍 | 另一遍走插值并标 `CHECK`（DP 歧义时优先匹配靠前的一遍） |
| 逐字末字略早 | 固有现象（拖长音/气声），增强版行尾已加 `tail` 余量 |
| 日语汉字↔假名对不上 | 确认已装 `pykakasi`；多读字（君/きみ）靠候选读音兜底，仍不行就把歌词统一成假名 |
| 英语词形/数字对不上 | 已内置词形与数字词归一；多词数字（twenty one↔21）不支持，可把歌词改成一致写法 |
| 语种不确定 | `--lang auto` 按歌词文本判定；也可在 `config.yaml` 里分开设 `asr.language` 与 `lyrics.language` |
| 歌词里的 `[Intro]` 之类进了 LRC | 默认已删除；若确实是歌词，加 `--keep-square-brackets` |
| LRC 里的分段空行没显示 | 部分播放器会忽略只有时间戳的空行；空行仍在文件里，播放器不支持时改用增强 LRC 或自行处理 |
| 开了 `--vad` 反而更差 | 预期行为：歌唱气声/拖长音会被 VAD 切掉（实测锚点 612 → 123）。用 `--no-vad` 关闭（或删掉配置里的 `asr.vad_filter: true`） |

---

## 开发与测试

```bash
python -m unittest discover -s tests -v     # 142 项单测（只用标准库 unittest，无需 pytest）
python samples/make_fake_asr.py             # 重新生成带噪声的假识别结果
```

### 协作开发约定

| 项 | 约定 |
|---|---|
| 环境 | 每人各自 `python scripts/setup.py`；**不要**提交 `.venv/`、`.cache/`、`config.yaml`、`input/` 里的素材 |
| 配置 | 新增可调参数时：同时改 `src/lyrics_sync/config.py` 的 `DEFAULTS` 与 `config.example.yaml`（带中文注释），CLI 覆盖项在 `cli.py` |
| 改动必测 | 改 `align.py` / `lyrics.py` / `lang.py` / `timeline.py` / `render.py` 都要补单测，提交前 `python -m unittest discover -s tests` 必须全绿 |
| 中间产物 | 改规范化规则（拼音/读音/折叠）时**必须提升 `transcribe.py` 的 `NORM_VERSION`**，否则旧的 `asr_words.json` 会被错误复用 |
| 真实歌曲回归 | 手上有歌就顺手跑一遍，把 `report.md` 的锚定率/判定分布贴到 PR 里（比单测更能暴露问题） |
| 提交信息 | 用中文或英文均可，按模块写清「改了什么 + 为什么」，例如 `fix(align): 弱匹配锚点降权，避免假锚` |
| 大文件 | 音频、模型、产物一律不进仓库；需要共享素材时走网盘/对象存储 |

冒烟素材：

```bash
# 不需要模型：验证对齐 / 渲染 / 质检
lyrics-sync realign --asr samples/fake_asr_words.json --lyrics samples/demo_lyrics.txt \
                    --outdir output/demo_realign --title 夜航星

# 需要模型：端到端（ffmpeg + 识别 + 对齐），samples/demo_speech.wav 由 ffmpeg flite 合成
lyrics-sync run --audio samples/demo_speech.wav --lyrics samples/demo_en_lyrics.txt \
                --outdir output/demo_en --lang en --title DemoEn

# 多语种端到端（samples/ja_speech.mp3、en_speech2.mp3 由 edge-tts 合成）
lyrics-sync run --audio samples/ja_speech.mp3 --lyrics samples/ja_lyrics.txt \
                --outdir output/demo_ja --lang ja --title DemoJa
lyrics-sync run --audio samples/en_speech2.mp3 --lyrics samples/en_lyrics2.txt \
                --outdir output/demo_en2 --lang en --title DemoEn2
```

`samples/config_beam1.yaml` 是交叉验证用的第二套识别配置（beam1 + 长 prompt），
可用于「两次独立识别比对行首时间」的稳定性检查。

---

## 本机实测记录（2026-12-22）

| 项 | 值 |
|---|---|
| 系统 | Windows 11 专业版（build 26300） |
| CPU / 内存 | i7-12700KF（12C/20T）/ 31.8 GB |
| GPU | RTX 4090 24GB，驱动 621.47 |
| Python | 3.13.14（venv；依赖全部有预编译 wheel，无需源码编译） |
| 依赖 | faster-whisper 1.2.1、ctranslate2 4.9.4、av 19.1.0、numpy 2.5.5、rapidfuzz 4.0.1、pypinyin 0.56.0、onnxruntime 1.32.0、pykakasi 2.3.0 |
| CUDA 运行库 | nvidia-cublas-cu12 12.9.2.10、nvidia-cudnn-cu12 9.29.0.40 |
| ffmpeg | 9.1-full_build（winget Gyan.FFmpeg） |
| 模型 | `Systran/faster-whisper-large-v3`，缓存在 `.cache/models`（相对 `config.yaml` 所在目录） |

验证结果：

- 单元测试 **142 项**全部通过（DP 对齐、相似度矩阵与逐对计算一致、单行/单列与首尾缺口边界、幻听丢弃、重复副歌、插值、单调性、尾音、时间格式、渲染与表头转义、多语种、歌词清洗与空行、CLI 参数覆盖与 `--vad/--no-vad`、错误处理无 traceback、质检置信度判级、MLX 数组解码路径、音频读取无临时文件残留、配置样例与默认值一致性、配置合并/规整、`load_asr` 版本重建、ffmpeg 工具发现与哈希）；
- `realign` 冒烟（人工构造的带噪声识别结果）：6 行 → OK 5 / CHECK 1；间奏幻听被 DP 丢弃、近音错字（星/心）仍成功锚定、漏识别整行正确标 `CHECK`；
- `run` 端到端（ffmpeg flite 合成的 7.05s 英文语音）：CUDA float16 识别 21 词，**21/21 全部锚定**，3 行全 `OK`；首次运行含模型加载约 92s；
- **英语端到端**（edge-tts 合成，歌词故意写成 `7 years ago I was walk down…` 而音频读 `Seven years ago I was walking down…`）：**19/19 全部锚定**；
- **日语端到端**（edge-tts 合成，含片假名长音 ラーメン/コーヒー 与汉字）：**29/29 全部锚定**，3 行全 `OK`；
- `--resume` 复用识别结果重跑全程 0.2s；`--shift 0.10` 平移生效。

### 真实歌曲实测：日语《雪だるまの一夜》（273s，48kHz 立体声 MP3）

素材在 `input/`（音频 + 纯文本歌词，歌词含 `[Verse 1]`、`[Music Box and Soft Room Tone]` 等制作标记与 11 个分段空行）：

```bash
lyrics-sync run --audio "input/雪だるまの一夜.mp3" \
                --lyrics "input/雪だるまの一夜.txt" \
                --outdir output/yukidaruma --lang ja --title 雪だるまの一夜
```

| 项 | 结果 |
|---|---|
| 有效行 | 57 行（= 歌词非标记行数，逐行对应，无丢行/多行） |
| 判定 | **OK 55 / WARN 2 / CHECK 0** |
| 锚点 | 612/683 字（89.6%）；行锚定率中位数 0.917，满锚定行 19/57 |
| 锚点构成 | 字面一致 569（93.0%）、读音前缀弱匹配 40（6.5%）、读音一致 2、多读音候选 1 |
| 行首 | 41 行字面强锚点 / 11 行弱锚点 / **5 行插值**（第 11、17、37、38、53 行，需人工） |
| 耗时 | 识别约 40–49s（RTX 4090，large-v3 fp16），对齐+渲染 0.4s |
| 幻听 | 结尾「ご視聴ありがとうございました」（264.8s）被 DP 丢弃，未污染任何歌词行 |
| 空行 | 原文 11 个全部保留并带时间戳；LRC 正文 68 行，时间戳严格递增，范围 0.00s ~ 248.34s |

两个 `WARN` 行：第 38 行「さよならは言わない」被识别成「彷徨いはない」、第 53 行「ぼくは冬じゅう そこにいる」被识别成「もう冬中そこにいる」——
都是识别内容本身与歌词不符，插值补位后建议人工回听。

**稳定性交叉验证**（两次独立识别：默认 beam5 vs `samples/config_beam1.yaml`）：
行首时间差中位数 0.000s、均值 0.030s、最大 0.72s，**55/57 行 ≤ 0.2s**。
注意这只证明两次识别**结果一致**，不等于**结果正确**（无真值验证）。
对照：开 `--vad` 会把这首歌的锚点打到 123/683（歌唱气声被切掉），**歌唱场景不要开 VAD**。

### 相对技术方案的补充与取舍

1. **自行解码音频**：faster-whisper 1.2.1 内部用 PyAV 解码，而 `av 19.1.0` 已不接受其 `metadata_errors` 参数；因此统一由 ffmpeg 转 16k PCM 后**以数组喂给模型**，解码路径完全可控（也更符合方案“避免引擎内部各自解码出现差异”的原则）。
2. **CUDA DLL 自动发现**：Windows 上自动把 `site-packages/nvidia/*/bin` 加入 DLL 搜索路径，免去手工改 PATH（方案 §5.3 仍适用）。
3. **歧义位置偏置**：重复段落只识别出一遍时 DP 得分完全相同，加了 1e-10 量级的位置偏置，优先匹配靠前的一遍，其余走插值并标 `CHECK`。
4. **ffmpeg 自动发现**：除 PATH 外还会查找 winget 安装目录，并支持 `LYRICS_SYNC_FFMPEG_DIR`。
5. **中括号内容一律删除**：`[...]` / `［...］` 里的内容是给 AI 的制作说明，不作为歌词——整行删除、行内删除、未闭合时跨行删除（`lyrics.drop_square_brackets`，默认 `true`，可用 `--keep-square-brackets` 关闭）。关闭后，方括号整行（包括 `[Intro]`、`[Verse 1]` 这类段落标记）都作为歌词保留，仅 LRC 元信息标签（`[ti:...]` 等）与纯时间戳仍丢弃。圆括号 / `【】` 仍只丢弃已知标记词（`（间奏）`、`【副歌】`），未知内容默认保留，可用 `lyrics.drop_unknown_markers: true` 改为全部丢弃。
6. **空行保留并补时间戳**：原文空行作为分段标记写入 LRC / 增强 LRC（时间规则见上文），可用 `--no-blank-lines` 关闭；SRT / WebVTT 不写空行。
7. **多读音候选 + 塌缩降权**：日语用 pykakasi 的 Kanwa 多读音词典做候选匹配（君 → くん/きみ），把该曲锚点从 593 提到 612；对 faster-whisper 的时间戳塌缩副本打 `degenerate` 标记并降权（默认 0.25），避免抢走正常副本的锚点。
8. **CLI 增加 `--config`**：方案 §8 未列该参数，但配置调参是核心用法，已补上（默认自动读取 `./config.yaml` 或项目根 `config.yaml`）。
9. **多语种口径**：方案只写了中文拼音与英文 fuzzy；实现补上了日语读音（pykakasi，按整行取读音）、韩语音节、其它文字的成词规则，以及英文词形/撇号/重音/数字词归一。`asr_words.json` 记录 `unit_language` 与 `norm_version`，复用时会按当前规则重建规范形。
10. **DP 对角线向量化**：`align.py` 的 Gotoh DP 改为按反对角线（`i+j=d`）推进的 NumPy 实现——同一对角线上的单元互不依赖，整条一次算完，逐元素运算顺序与逐格顺序 DP 相同，结果（`pairs` 与 `score`）逐位一致；状态表只保留相邻三条对角线（`O(min(m,n))` 内存），回溯表按对角线存 `uint8`。实测（《雪だるまの一夜》2848×2732 规模）：4.5s→1.0s，进程峰值内存增量约 1.0GB→0.12GB。
11. **相似度矩阵批量化**：`build_sim_matrix` 不再对唯一文本对逐个调用 `_sim_keys`——`fuzz.ratio` 走 `rapidfuzz.process.cdist`（float64，与标量逐位一致），中文按拼音词表、日语按候选读音稀疏索引 + 前缀枚举、英文按词干/前缀索引批量标记，展开阶段按连续段切片写回。结果矩阵与逐对计算**逐位一致**。实测《雪だるまの一夜》712×683：37ms→5.7ms；400 唯一字/800 单元合成规模：中文 65→8ms、日语 166→12ms、英文 133→5ms。
12. **质检纳入锚点质量分布**：除锚定率/平均相似度外，新增弱锚点占比（`sim < weak_sim`）与低置信锚点占比（`prob < low_prob`），按 `report.*` 阈值参与 `WARN/CHECK` 判定并在 `report.md` 增列；默认阈值下真实歌曲判定仍为 OK 55 / WARN 2 / CHECK 0（不打破既有产物）。同时 `--vad` / `--no-vad` 改为三态可关闭配置里的 VAD；CLI 对外部命令失败与 YAML 错误统一输出 `[error]`（含 ffmpeg stderr 摘要、返回码 2）；MLX 后端与 faster-whisper 共用 `load_audio_16k` 数组解码；LRC 头部标签值与 Markdown 表格单元做转义；时间轴最小行距推移与行尾余量在音频末尾处截断，保证不越界、单调。
13. **配置可迁移**：`asr.model_cache_dir` 支持相对路径，以 `config.yaml` 所在目录为基准解析（无配置文件时为项目根目录），不依赖当前工作目录；`samples/config_beam1.yaml` 用 `../.cache/models`（相对 `samples/`，仍指向项目根 `.cache/models`），仓库内配置不再写死 `D:/...` 绝对路径（有单测防回归）。`samples/config_beam1.yaml` 与 `config.yaml` 的 `device` / `compute_type` 用 `auto`（有 CUDA 用 cuda/float16，无 GPU 退化 cpu/int8），换无卡机器不用改。`scripts/setup.py` 会检测 `.venv` 的 activate 是否指向旧路径，目录搬移后自动重建而不是复用带旧入口的环境。
14. **本地模型检测与离线加载**：`setup.py` 按 HF 缓存结构检查 `model.bin` 等关键文件是否齐全（不完整不算命中），命中时 `--with-model` 直接跳过下载不联网，`--check` 也会报告模型状态；运行时 `_run_faster_whisper` 在检测到完整本地快照（或 `asr.model` 直接指向平铺模型目录）时传 `local_files_only=True`，避免联网校验与断网失败。`setup.py` 生成的 `config.yaml` 也改为相对缓存路径。
