# realtime-lyrics (Rust)

离线整首歌词生成库与 CLI：输入一个或多个音频文件/目录，输出完整的标准或增强 `.lrc` 文件。

- 库：`realtime-lyrics-core`（`crates/core`）
- CLI：`lyrics-lrc-rs`（`crates/cli`）
- 许可证：**MIT OR Apache-2.0**（见 [LICENSE-MIT](LICENSE-MIT)、[LICENSE-APACHE](LICENSE-APACHE)）
- 运行时不依赖 Python / PyTorch；推理通过 Rust 调用原生库：OpenVINO（SCNet 人声分离、wav2vec2 对齐）与 `whisper-rs`（whisper.cpp ASR）

> 本 README 中的命令均以 **Rust workspace 根目录**为当前目录：独立发布仓库的根目录，或 monorepo 中的 `rust/`。模型权重、音频素材和内部基准数据不随源码发布。

## 功能

- **ASR 模式**：Symphonia 解码 → SCNet 人声分离（OpenVINO）→ whisper.cpp 转写（DTW 时间戳，CPU 或可选 Vulkan GPU）→ wav2vec2 CTC forced alignment → 切行/后处理 → LRC
- **参考歌词模式**（`--lyrics`）：跳过 ASR，用 wav2vec2 CTC 全局对齐已知歌词并保留参考歌词分行；支持纯文本或 `.lrc` 输入
- **参考 + ASR 混合**（`--lyrics-hybrid`）：参考歌词漏行时用 ASR 补行并重新对齐
- **对齐模型 INT8 权重量化**：可选自动优先加载本地 `.int8.xml`，显著减小模型并加速 CPU 对齐（缺失自动回退 fp32 ONNX）
- **输出格式**：默认完整标准 LRC；可选增强 LRC / 拆行；新增 **W3C TTML2** 整文件输出（`--format ttml`，`hh:mm:ss.mmm` 时间、行级 `<p>` 与可选词/词组 `<span>`，无 Apple Music/iTunes 扩展）
- **文本处理**：OpenCC 兼容简繁转换（`--zh-convert`）、可选标点恢复（`--restore-punctuation`）、增强 LRC（逐词/词组）、按词组拆行（`--split-lines`）
- **批处理与常驻服务**：多文件/目录批处理、单进程模型复用、`--jobs N` 并发 worker；`serve` 为 stdin/stdout JSONL 常驻 worker
- **缓存**：进程级模型缓存、默认开启的 OpenVINO 编译缓存
- **原子输出**：默认输出标准 LRC；每个文件完整写入（临时文件 + `fsync` + rename），不产生半截文件

## 流程

```
输入音频
  ├─ ASR 模式（默认）
  │    解码 → SCNet 人声分离 → whisper.cpp 转写 → wav2vec2 CTC 对齐 → 切行
  └─ 参考歌词模式（--lyrics）
       解码 → SCNet 人声分离 → wav2vec2 全局对齐参考行
  → 可选简繁转换 / 标点恢复 / 增强 LRC / 拆行
  → 渲染完整 LRC → 原子写盘
```

## 环境要求

- Rust ≥ 1.85（edition 2024）
- Linux；`clang`、`cmake`（构建 `whisper-rs-sys` 时编译 whisper.cpp）
- OpenVINO 运行时（见下方 staging）
- 可选 Vulkan GPU 构建：`vulkan-headers`、`shaderc`（`glslc`）、Vulkan loader + ICD（如 `vulkan-intel`）

```bash
# CachyOS / Arch 可选 GPU 依赖
sudo pacman -S --needed vulkan-headers shaderc vulkan-icd-loader vulkan-intel vulkan-tools
```

## 构建

```bash
# 默认 CPU 构建
cargo build --release

# 可选：Vulkan GPU ASR
./scripts/build_vulkan.sh
#   --check 仅检查依赖；--debug 构建 debug；--clean 清理 whisper-rs-sys CMake 缓存
#   其他平台/工具链：VULKAN_SDK=/path/to/sdk GLSLC=/path/to/glslc 可覆盖

# 直接 cargo 构建 Vulkan 也可以（无需手动设置 VULKAN_SDK）
cargo build --release --features vulkan
# 自定义 RUSTFLAGS / target / build-std 同样适用，例如：
RUSTFLAGS="-C target-cpu=native" cargo +nightly build --release \
  --target x86_64-unknown-linux-gnu -Zbuild-std --features vulkan

# 可选：Intel oneAPI SYCL 后端（需 oneAPI 工具链；未在本地验证）
cargo build --release -p realtime-lyrics-cli --features intel-sycl
```

产物：`target/release/lyrics-lrc-rs`（使用 `--target` 时为 `target/<triple>/release/lyrics-lrc-rs`）。

Vulkan 构建说明：`glslc 2026.5`（shaderc）在优化 `RTE16` 着色器时会失败并留下 `set_rows_*_rte_*` 未定义符号。工作区在 `.cargo/config.toml` 中默认把 `VULKAN_SDK` 指向提交的包装器 `scripts/vulkan-sdk/bin/glslc`（系统头文件/`libvulkan` 仍自动查找；外部显式 `VULKAN_SDK` 优先），因此直接 `cargo build --features vulkan` 和 `scripts/build_vulkan.sh` 都会自动对带 `-DRTE16=1` 的着色器去掉 `-O`。如果此前失败构建留下了旧的 `whisper-rs-sys` CMake 缓存，请运行 `./scripts/build_vulkan.sh --clean` 或删除对应 `target/**/build/whisper-rs-sys` 目录后重建。

## 模型资产

模型权重与导出文件**不在仓库中**。Rust 运行时只需要准备好的文件；只有资产准备脚本（以及可选的导出/量化步骤）会用到 Python/`uv`。

### 1. 准备模型文件

```bash
./scripts/prepare_models.sh
```

默认下载/生成到 `~/.cache/realtime-lyrics/models`：

- whisper.cpp GGML：`models/whisper/ggml-large-v3-turbo-q5_0.bin`（约 574 MB）
- wav2vec2 对齐模型：`models/align/wav2vec2_{en,zh,ja}.onnx` + `.json`（共约 2.0 GB）
- 随后尝试用 NNCF 生成对应的 `.int8.{xml,bin,json}`（约 15 s，失败仅警告，fp32 仍可用）
- **SCNet ONNX core**：`models/scnet_openvino/scnet_core_w220500.onnx`

> 独立 Rust-only 源码仓库不包含 Python SCNet 导出器。如果该 ONNX 不存在，请通过 `RL_SCNET_ONNX=/path/to/scnet_core_w220500.onnx` 提供预构建文件；只处理已分离人声时可使用 `--no-separate` 跳过 SCNet。

跳过/覆盖环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `RL_MODEL_DIR` | `~/.cache/realtime-lyrics/models` | 模型根目录 |
| `RL_SCNET_ONNX` | `$RL_MODEL_DIR/scnet_openvino/scnet_core_w220500.onnx` | SCNet 5 s 固定窗 ONNX core |
| `RL_WHISPER_MODEL` | `$RL_MODEL_DIR/whisper/ggml-large-v3-turbo-q5_0.bin` | whisper.cpp GGML 模型 |
| `RL_ALIGN_DIR` | `$RL_MODEL_DIR/align` | wav2vec2 对齐模型目录 |
| `RL_SKIP_ALIGN_MODELS=1` | — | 跳过 wav2vec2 对齐资产（可用 `--align off`，或 ASR 模式 auto 回退 DTW） |
| `RL_SKIP_ALIGN_QUANTIZATION=1` | — | 跳过对齐模型量化 |

单独导出/量化对齐模型：

```bash
# 导出（已有文件会跳过；--force 重建）
uv run --with "torch>=2.16" --with "transformers>=5.27" --with "onnx>=1.24" --with "onnxscript>=0.7" \
  python scripts/export_align_models.py --langs en zh ja

# 量化为 int8 OpenVINO IR
uv run --with "nncf>=3.5" python scripts/quantize_align_models.py --langs en zh ja
```

| 语言 | 默认对齐模型 | 大小 | 许可 |
|---|---|---:|---|
| en | `facebook/wav2vec2-base-960h` | ~378 MB | Apache-2.0 |
| zh | `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` | ~1.27 GB | Apache-2.0 |
| ja | `reazon-research/japanese-wav2vec2-base-rs35kh` | ~387 MB | Apache-2.0 |

每个 ONNX 旁有同 stem 的 `.json` sidecar（`blank_id`、`do_normalize`、`sample_rate`、`vocab` 等）。量化后的 `.int8.xml` 使用 `.int8.json` sidecar，缺失时回退基础 `.json`。

### 2. 准备 OpenVINO 运行时

```bash
./scripts/stage_openvino_runtime.sh
# 显式指定源目录与目标目录：
./scripts/stage_openvino_runtime.sh /path/to/openvino/libs /path/to/runtime
```

脚本复制 OpenVINO 共享库（从可导入的 `openvino` Python 包或显式目录），生成无版本 `.so` 软链与 `plugins.xml`，并把 OpenVINO wheel 的 `licenses/`（Apache-2.0 + oneDNN/TBB/runtime 第三方声明）复制到 `<runtime>/licenses/openvino/`。默认目标：`~/.cache/realtime-lyrics/openvino-runtime`（可用 `RL_OPENVINO_RUNTIME` 覆盖）。CLI 启动时若默认 runtime 已就绪会自动 re-exec 并设置环境变量；使用系统 OpenVINO 时需自行导出 `OPENVINO_INSTALL_DIR` / `LD_LIBRARY_PATH`（CLI 不覆盖已有设置）。

### 3. 自检

```bash
./target/release/lyrics-lrc-rs doctor
./target/release/lyrics-lrc-rs doctor --json
```

## CLI 用法

### 基本生成

```bash
BIN=./target/release/lyrics-lrc-rs

# 输入 song.flac -> 同路径 song.lrc（默认标准 LRC，原子覆盖）
$BIN lrc song.flac --language zh

# W3C TTML2 整文件输出（默认 .ttml 扩展名）
$BIN lrc song.flac --language zh --format ttml -o out/song.ttml

# 指定输出与元数据 + 导出 JSON
$BIN lrc song.flac -o out/song.lrc --language zh \
  --title "Title" --artist "Artist" --album "Album" \
  --json-out out/song.json

# 仅打印 LRC 到 stdout，不写文件
$BIN lrc song.flac --language en --dry-run

# 输入已是分离人声（跳过 SCNet/OpenVINO 分离）
$BIN lrc vocals.wav --language ja --no-separate
```

退出码：`0` 成功；`1` 运行时/IO/模型/显式对齐失败；`2` 参数错误；`3` 结果为空且未指定 `--allow-empty`（ASR 模式识别为纯音乐时会生成纯音乐标记，不再触发）。

### 纯音乐（无歌词）

ASR 模式成功运行但未识别出可用歌词时，视为纯音乐：跳过强制对齐/切行，直接生成一条完整标记行并返回成功；`stats.instrumental` 为 `true`，`stats.aligner` 为 `none`。

```lrc
[00:00.00]♪ 纯音乐，请欣赏
```

TTML 中同样输出为一条 `<p begin="00:00:00.000" end="<曲长>">`，不引入 Apple/iTunes 扩展。标记文本按识别语言选择默认值：中文 `♪ 纯音乐，请欣赏`、日文 `♪ インストゥルメンタル`、其他 `♪ Instrumental`。参考歌词模式不受影响。

### 参考歌词模式

```bash
# 跳过 ASR；保持参考歌词分行与文字；纯文本或 .lrc 均可
$BIN lrc song.flac --language zh --lyrics lyrics.txt -o song.lrc
$BIN lrc song.flac --lyrics old_timed.lrc --dry-run

# 省略 --language 时按文字类型自动判断：假名→ja，汉字→zh，拉丁→en
$BIN lrc song.flac --lyrics lyrics_en.txt -o song.lrc

# 注意：纯汉字日文请显式 --language ja
$BIN lrc song.flac --language ja --lyrics lyrics.txt

# 低置信/低能量行（疑似参考中多出的未唱行）
$BIN lrc song.flac --language zh --lyrics lyrics.txt --low-confidence-lines warn   # 默认：告警并保留
$BIN lrc song.flac --language zh --lyrics lyrics.txt --low-confidence-lines drop   # 删除并重对齐剩余行
$BIN lrc song.flac --language zh --lyrics lyrics.txt --low-confidence-lines off    # 关闭检查

# 参考 + ASR 混合：参考漏行时用 ASR 补行并重新对齐
$BIN lrc song.flac --language en --lyrics lyrics.txt --lyrics-hybrid
```

参考模式要点：

- 输入 `.lrc` 时忽略旧时间戳，按原顺序/时间戳顺序取文字重新对齐；支持元数据行与增强词标签剥离；UTF-8/UTF-16 BOM，非法 UTF-8 回退 GB18030。
- `--lyrics` 下 `--align off` 被拒绝；参考模式要求对齐成功（`--align auto` 也等同严格 wav2vec2，没有 DTW 回退）。
- 默认一条参考行对应一条输出行，不再按 `--max-line-s` / `--max-line-chars` / `--line-gap-s` 自动切行；`--split-lines`、`--zh-convert t2s|s2t`、`--restore-punctuation`、`--offset-ms` 仍可显式使用。
- 低置信行阈值：`--min-line-confidence`（默认 0.35）、`--min-line-energy`（默认 0.15）；`--relative-line-confidence`（0.5）、`--relative-line-energy`（0.25）在 ≥3 行时按曲目分布自适应下调阈值，设为 0 禁用。`drop` 会用剩余参考行重新跑一遍全局对齐，计入 `align_s`。

### 对齐与模型选择

```bash
# 对齐控制
$BIN lrc song.flac --language zh --align auto       # 默认：wav2vec2，ASR 模式下失败回退 DTW + warning
$BIN lrc song.flac --language zh --align wav2vec2   # 严格要求对齐成功
$BIN lrc song.flac --language zh --align off        # 只用 whisper DTW 时间（参考模式不允许）
$BIN lrc song.flac --language ja \
  --align-device cpu \
  --align-quantized auto \
  --align-dir ~/.cache/realtime-lyrics/models/align

# --align-quantized auto（默认）：优先 .int8.xml，缺失回退 .onnx；int8 缺失报错；fp32 强制 ONNX
# 显式模型（.onnx 或 OpenVINO .xml + .bin，同 stem sidecar .json）
$BIN lrc song.flac --language ja --align-model /path/to/wav2vec2_ja.onnx
```

### GPU ASR 与 OpenVINO 缓存

```bash
# 需要先以 --features vulkan 构建；auto 自动选择 GPU，gpu 严格失败
$BIN lrc song.flac --language en --whisper-device auto
$BIN lrc song.flac --language en --whisper-device gpu --whisper-gpu-device 0
$BIN lrc song.flac --language en --whisper-device cpu

# OpenVINO 编译缓存默认开启：~/.cache/realtime-lyrics/openvino-cache/{scnet,align}
$BIN lrc song.flac --language zh --no-openvino-cache       # 禁用
$BIN lrc song.flac --language zh --align-cache-dir /tmp/a  # 仅覆盖对齐缓存目录
$BIN lrc song.flac --language zh --scnet-cache-dir /tmp/s  # 仅覆盖 SCNet 缓存目录
# 环境变量 RL_OPENVINO_CACHE_DIR=/path 或 off/none/0 可全局覆盖/禁用
```

### 文本与输出样式

```bash
$BIN lrc song.flac --language zh --enhanced           # 逐词/逐字 <mm:ss.xx>
$BIN lrc song.flac --language zh --enhanced-group     # 按词组 <mm:ss.xx>
$BIN lrc song.flac --language zh --split-lines \
  --phrase-gap-s 0.30 --phrase-max-chars 12           # 一行拆成多个短语子行
$BIN lrc song.flac --language zh --lyrics lyrics.txt \
  --zh-convert t2s --restore-punctuation --punctuation-gap-s 0.50 --enhanced
```

- `--zh-convert auto`（默认）：中文 ASR 输出转简体；参考歌词保留原字；`t2s` / `s2t` / `off` 可显式控制。
- `--restore-punctuation`：基于停顿/行尾的启发式标点恢复，默认关闭（不判断疑问/感叹语气）。

### TTML2 输出（W3C）

```bash
# 行级 TTML2：每个 lyric line 一个 <p begin end>
$BIN lrc song.flac --language zh --format ttml -o song.ttml

# 词/字级时间：--enhanced 生成内联 <span begin end>
$BIN lrc song.flac --language zh --format ttml --enhanced -o song.ttml

# 词组级时间：--enhanced-group 生成短语 <span begin end>
$BIN lrc song.flac --language zh --format ttml --enhanced-group -o song.ttml

# 批处理同样按 --format 写 <stem>.ttml
$BIN lrc songs/ --language zh --format ttml --output-dir out/ttml
```

输出为最小 **W3C TTML2** 文档（`xmlns="http://www.w3.org/ns/ttml"`，`ttp:timeBase="media"`，声明标准 `ttml2-presentation` content profile；不使用 Apple Music/iTunes 的 `itunes:*` 扩展）：
- `<head><metadata>` 写入 `<ttm:title>`（标题）与 `<ttm:desc>`（artist — album）
- `<body><div>` 中每行一个 `<p begin="hh:mm:ss.mmm" end="hh:mm:ss.mmm" xml:space="preserve">`
- 默认 `<p>` 只含纯文本；`--enhanced` 按词/字生成 `<span begin end>`（CJK 保留 `space_before` 空格），`--enhanced-group` 按词组生成 `<span begin end>`
- 时间统一为毫秒精度 `hh:mm:ss.mmm`；XML 字符正确转义，非法 XML 1.0 控制字符会替换为空格；空行跳过
- 默认输出路径/批处理文件名扩展名随 `--format` 变为 `.ttml`（`-o` 显式路径保持用户指定）；`--dry-run` 输出 TTML 文本；`--json-out` 的 `render.format` 为 `ttml`
- `serve` 同样支持 `--format ttml`；响应中 `lrc` 字段承载当前格式的完整渲染文本，`format` 字段标明格式

### 批处理与常驻 worker

```bash
# 多文件/目录：目录非递归、按文件名排序；单进程复用模型
$BIN lrc songs/ --language zh --output-dir out/lrc --json-dir out/json

# 目录批处理 + 并发 worker（建议 --jobs 2）
$BIN lrc songs/ --language zh --output-dir out/lrc --jobs 2 --whisper-device gpu

# 跳过已分类为纯音乐的目录（按目录名或路径匹配，可重复）
$BIN lrc library/ --language zh --skip-dir 纯音乐 --skip-dir library/instrumental \
  --output-dir out/lrc

# 多文件参考歌词批处理：--lyrics-dir 按 <stem>.lrc 优先，其次 <stem>.txt
$BIN lrc song1.flac song2.flac --lyrics-dir refs/ --output-dir out/lrc
```

- 多文件/目录时不能使用单文件专用的 `-o` / `--json-out` / `--dry-run` / `--lyrics`（改用 `--output-dir` / `--json-dir` / `--lyrics-dir`）。
- `--skip-dir DIR` 可重复：匹配输入路径中的同名目录组件，或匹配显式路径前缀，用于跳过已归类的纯音乐目录；目录内音频全被跳过时忽略该目录，全部输入被跳过会报参数错误。
- 批处理逐文件隔离错误：失败会打印 `error: <input>: ...` 并继续；最终有错误 exit 1，仅空结果被拒 exit 3，否则 0。
- `--jobs 0` 报错；默认 1（顺序）。`--jobs N` 共享同一 pipeline，模型内部推理串行化，2 worker 通常有收益，4+ 受模型/GPU 串行限制无明显额外收益。

常驻 JSONL worker：

```bash
$BIN serve --language zh --whisper-device gpu --output-dir out/lrc --json-dir out/json
# 启动后从 stdin 逐行读 JSON，向 stdout 逐行写 JSON（日志只走 stderr）
```

请求字段：`id, input, lyrics, output, json_out, write, title, artist, album, by, shutdown`。

响应字段：`ok, id, input, output, json_out, lrc, document, stats, render`；错误为 `{ "ok": false, "error": "..." }`。

EOF 或 `{"shutdown":true}` 正常退出；`write:false` 只返回不写文件；请求可带 `lyrics` 切换到参考模式。`serve` 单线程顺序处理请求，但模型跨请求常驻并复用全局缓存。

### 其他常用选项

| 选项 | 说明 |
|---|---|
| `--device auto\|gpu\|cpu` | SCNet OpenVINO 设备（默认 auto，优先 GPU） |
| `--threads N` | whisper.cpp 线程数（默认 min(可用并行度, 8)） |
| `--beam-size N` | whisper beam size（默认 5） |
| `--dtw-preset auto\|...` | whisper DTW head preset（按模型文件名自动识别） |
| `--no-dtw` | 关闭 DTW（使用 whisper t0/t1，不推荐） |
| `--max-line-s / --max-line-chars / --line-gap-s` | ASR 模式基础切行参数 |
| `--format lrc\|ttml` | 输出格式（默认 lrc；ttml 为 W3C TTML2 整文件） |
| `--offset-ms` | 所有时间戳平移（毫秒） |
| `--skip-dir DIR` | 跳过匹配目录（按路径或目录名，可重复），如 `--skip-dir 纯音乐` |
| `--allow-empty` | 空结果时仍写 header-only 文件（纯音乐默认生成标记行） |
| `--quiet` | 仅输出 error 级别日志 |
| `--json-out FILE` | 导出 `document`、`stats`、`render` |
| `doctor [--json]` | 检查 OpenVINO/whisper/对齐模型/GPU/缓存状态 |

## 作为库使用

`crates/core/src/lib.rs` 是公开入口；`AudioDecoder`、`VocalSeparator`、`Transcriber`、`LyricAligner` 都是 trait，可替换组件或注入自定义实现。

```rust
use std::sync::Arc;
use realtime_lyrics_core::{
    LyricsPipeline, MetadataOverrides, ScnetConfig, ScnetOpenVinoSeparator,
    Wav2Vec2AlignConfig, Wav2Vec2Aligner, WhisperConfig, WhisperTranscriber,
};

fn main() -> Result<(), realtime_lyrics_core::Error> {
    let separator = Arc::new(ScnetOpenVinoSeparator::new(ScnetConfig::default())?);
    let transcriber = Arc::new(WhisperTranscriber::new(
        WhisperConfig::default().language(Some("zh")).beam_size(5),
    )?);
    let aligner = Arc::new(Wav2Vec2Aligner::new(
        Wav2Vec2AlignConfig::default().language(Some("zh")),
    )?);

    let pipeline = LyricsPipeline::builder()
        .separator(separator)
        .transcriber(transcriber)
        .aligner(aligner) // 省略 = NoopAligner（只用 DTW）
        .build()?;

    let result = pipeline.generate_file(
        std::path::Path::new("song.flac"),
        &MetadataOverrides::new().title("Song").artist("Singer"),
    )?;
    result.write_lrc("song.lrc")?; // 完整 LRC，原子替换
    Ok(())
}
```

参考歌词模式（跳过 ASR）：

```rust
use std::path::Path;
use std::sync::Arc;
use realtime_lyrics_core::{
    LyricsPipeline, MetadataOverrides, NoopSeparator, Wav2Vec2AlignConfig, Wav2Vec2Aligner,
    parse_reference_lyrics_file,
};

let aligner = Arc::new(Wav2Vec2Aligner::new(
    Wav2Vec2AlignConfig::default().language(Some("zh")),
)?);
let pipeline = LyricsPipeline::builder()
    .separator(Arc::new(NoopSeparator)) // 或 ScnetOpenVinoSeparator
    .aligner(aligner)
    .build()?;
let lines = parse_reference_lyrics_file(Path::new("lyrics.txt"))?;
let result = pipeline.generate_file_with_reference_lyrics(
    Path::new("song.flac"),
    &lines,
    &MetadataOverrides::new(),
)?;
result.write_lrc("song.lrc")?;
```

其他库能力：

- **参考 + ASR 混合**：`.fill_missing_reference_lines(true)` + `.transcriber(...)`；补行阈值见 `ReferenceQualityConfig`（`min_confidence`、`min_energy`、`fill_min_duration_s`、`relative_confidence`、`relative_energy`）。
- **渲染选项**：`result.render_lrc_with_options(&LrcRenderOptions { style: LrcStyle::Standard | Enhanced | EnhancedGroup, phrase_gap_s, phrase_max_chars })` 或 `write_lrc_with_options`；`LineBuildOptions::split_lines(true)`、`.restore_punctuation(true)`、`.chinese_conversion(ChineseConversion::...)`。
- **GPU ASR 配置**：`WhisperConfig::default().device(WhisperDevice::Gpu).gpu_device(0)`；诊断函数 `compiled_gpu_backend()`、`whisper_gpu_devices()`、`whisper_system_info()`。
- **进程级模型缓存**：`WhisperTranscriber`、`ScnetOpenVinoSeparator`、`Wav2Vec2Aligner` 的已加载模型按配置缓存在进程内；`clear_model_caches()` 可清空全局缓存（已有实例继续持有其 `Arc`）。
- **对齐配置**：`Wav2Vec2AlignConfig { model_dir, model_path, device, quantization: AlignQuantization (Auto | Int8 | Fp32), cache_dir, language, pad_left_s, pad_right_s }`。
- **OpenVINO 默认缓存**：`$RL_OPENVINO_CACHE_DIR`（`off`/`none`/`0` 禁用）或 `~/.cache/realtime-lyrics/openvino-cache/{scnet,align}`；配置中设 `cache_dir = None` 可禁用。

## 模块结构

```
crates/core/src/
├── lib.rs            # 公开 API 与文档示例
├── error.rs          # Error / Result
├── model.rs          # TimedWord / LyricLine / LyricsDocument / Transcription
├── audio.rs          # AudioBuffer、SymphoniaDecoder、rubato 重采样
├── separator/        # VocalSeparator trait；scnet.rs（OpenVINO + STFT/ISTFT + 滑窗）
├── asr/              # Transcriber trait；whisper.rs（whisper-rs、DTW、设备选择）
├── align.rs          # LyricAligner trait、NoopAligner、FallbackAligner
├── align/wav2vec2.rs # OpenVINO wav2vec2 + CTC Viterbi（分段对齐 + 参考全局对齐）
├── reference.rs      # 参考歌词解析（文本 / LRC / BOM / GB18030）
├── quality.rs        # 参考行置信度与能量质量检查
├── zh.rs             # OpenCC 兼容简繁转换
├── punctuation.rs    # 可选启发式标点恢复
├── line_builder.rs   # 停顿切行、词组分组、拆行
├── lrc.rs            # 标准/增强 LRC 渲染与原子写盘
├── pipeline.rs       # LyricsPipeline / Builder / PipelineStats
├── lang.rs           # 语言代码归一化
└── paths.rs          # 模型/运行时/缓存路径
```

OpenCC 词典位于 `crates/core/dictionaries/opencc/`（Apache-2.0，附 `LICENSE.txt` + `NOTICE.txt`）。

## 性能与行为说明

- 模型/运行时缓存：同一进程内模型只加载一次；批处理与 `serve` 跨文件复用 SCNet、whisper context、按语言的 wav2vec2 模型；OpenVINO 编译缓存默认开启（清空后热缓存可显著缩短模型加载时间，缓存体积随模型/语言/设备增长）。
- 批处理并发 `--jobs 2` 在本地 5 片段测试中约 1.3–1.4× 提速；4+ worker 受单进程模型推理串行限制无额外收益。`serve` 单线程顺序处理。
- 对齐模型 INT8 权重量化（`scripts/quantize_align_models.py`）将模型约缩小 4×，CPU 对齐约 1.4–1.7× 提速；缺失 int8 模型自动回退 fp32 ONNX。
- whisper.cpp Vulkan GPU 在 Intel Arc iGPU 上本地测试约 5× CPU 转写速度，文本准确率接近 CPU（GPU 浮点路径可能有少量 token 差异）；ASR 默认 `--align auto` 在失败时保留 DTW 时间并告警。
- 所有日志走 stderr；LRC 默认完整文件原子写出，目标平台 Unix/Linux。

## 已知限制

- **ASR 错字/漏词**：ASR 模式仍可能出现同音/近形错字；对齐只针对已有文本，不修正文本。使用参考歌词模式（`--lyrics`）可消除 ASR 文本错误，但要求参考歌词与演唱一致。
- **参考模式**：额外未唱行/错句会被强制对齐到邻近帧；默认只告警，`--low-confidence-lines drop` 可删除并重对齐，但阈值是启发式，极短/极安静真实行可能误报，异常行接近分布上四分位时可能漏检。参考模式跳 ASR 后没有 DTW 时间可回退，模型缺失或字符数超过帧数会直接失败。
- **混合模式**：`--lyrics-hybrid` 只补充参考中缺少的文字，不替换参考已有错字；ASR 长幻觉若置信度/能量都高仍可能误补；需要额外跑 ASR 与重对齐。
- **语言**：默认 en/zh/ja 对齐模型；其他语言可透传 `--language` 给 Whisper，但无默认对齐模型时 ASR 模式自动回退 DTW（显式 `--align-model` 可提供自定义模型）。纯汉字日文需显式 `--language ja`。
- **简繁/标点**：覆盖 OpenCC t2s/s2t 主词典，非所有地区变体；标点恢复是停顿/行尾启发式，不判断语义。
- **GPU**：Vulkan 构建需要可用 Vulkan loader + ICD（坏/无 ICD 时 ggml 可能 abort，Rust 无法捕获；无 Vulkan 环境请用默认 CPU-only 构建）；flash attention 关闭（与 DTW 互斥）；`intel-sycl` 未在本地验证；对齐主基准以 CPU 为主（`--align-device gpu` 可用但未做 GPU 基准）。
- **批处理/服务**：目录批处理非递归；同名 stem 写入同一目录会在加载模型前报错；`serve` 为 stdin/stdout JSONL、无 HTTP/socket 服务、单线程顺序；跨进程不共享模型。
- **模型资产**：不随源码发布；完整歌曲分离需要预构建 SCNet ONNX core（见“模型资产”）。

## 测试与开发

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --all -- --check

# 更新 Rust 第三方许可证包（依赖变更后运行）
python3 scripts/generate_rust_licenses.py
```

## 许可与发布

本项目采用 **MIT OR Apache-2.0** 双许可。第三方组件与完整许可证文本：

- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：第三方代码/模型归属、WhisperX BSD-2-Clause 与 whisper.cpp MIT 全文、模型权重说明
- [licenses/THIRD_PARTY_LICENSES.md](licenses/THIRD_PARTY_LICENSES.md)：122 个 Rust 依赖 crate 的完整许可/版权文本（`scripts/generate_rust_licenses.py` 生成）
- [licenses/openvino/](licenses/openvino/)：OpenVINO Apache-2.0 及 oneDNN/TBB/runtime 第三方声明
- [crates/core/dictionaries/opencc/](crates/core/dictionaries/opencc/)：OpenCC 词典 `LICENSE.txt` 与 `NOTICE.txt`
- [RELEASING.md](RELEASING.md)：公开发布范围、归档生成与二进制再分发检查清单

注意：

- `symphonia*` 依赖为 **MPL-2.0**（文件级弱 copyleft）；分发二进制时需附带 MPL-2.0 文本并提供未修改源码的获取方式。
- 模型权重不随源码发布。若分发含 SCNet/Whisper/wav2vec2 权重或导出 ONNX/INT8 IR 的离线包/容器，请附对应上游许可证/归属；SCNet 权重涉及 MUSDB18 训练数据条款，商用前请单独确认（详见 `THIRD_PARTY_NOTICES.md`）。
- Python 原型、内部基准素材/结果和模型文件不属于公开 Rust 源码发布范围；公开源码归档不包含它们。
