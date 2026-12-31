# realtime-lyrics Rust 生产链路（v3）

纯 Rust 编排的**离线整首歌词生成**库 + CLI：

```
Symphonia 解码 → SCNet 人声分离（OpenVINO）→
  ├─ ASR 模式（默认）：whisper.cpp 转写（whisper-rs，DTW；CPU 或 Vulkan/SYCL GPU）
  │                    → wav2vec2 CTC forced alignment（按 Whisper segment，LyricAligner）
  │                    → 切行（停顿/标点/行长）
  └─ 参考歌词模式（--lyrics）：跳过 ASR
                       → wav2vec2 CTC 全局对齐（分块 logits + 整段 Viterbi）
                       → 保持参考歌词分行
  → 可选简繁转换 / 标点恢复 / 词组拆行
  → 渲染标准或增强 LRC → 原子写出完整文件
```

- 库 crate：`realtime-lyrics-core` 0.3.0（`crates/core`）
- CLI crate：`realtime-lyrics-cli`，二进制 `lyrics-lrc-rs`（`crates/cli`）
- 状态：v3 可用（2026-12-30）。v2 在 5 个本地中/英/日片段上端到端验证，CTC 对齐结果与 Python+CTC 基准逐词差基本 ≤0.02 s；**v3 新增 `--lyrics` 参考歌词模式**（已知歌词直接强制对齐，消除 ASR 错字并保留原歌词分行），在 en/zh/ja 参考歌词上验证与全曲 Python CTC 探针行首差：en/zh ≤0.02 s，ja 除「月」外 ≤0.04 s（「月」受分块上下文影响为 -0.25 s，30.58 vs 30.83，更接近 v2 ASR 对齐的 30.60 s）。参考模式后处理带 **CTC 置信度 + 人声能量质量检查**：默认对疑似未唱的低置信行告警（`--low-confidence-lines warn`），可 `drop` 剔除并自动重对齐剩余行，或 `off` 关闭；**`--lyrics-hybrid` 参考 + ASR 混合**可在参考歌词漏行时跑 ASR 补行并重新对齐全部行。文本/输出层已补齐：**OpenCC 兼容简繁转换**（`--zh-convert auto|t2s|s2t|off`，ASR 中文默认 t2s、参考模式默认保留）、**增强 LRC**（`--enhanced` 逐词 / `--enhanced-group` 词组）、**拆行**（`--split-lines` + `--phrase-gap-s/--phrase-max-chars`）以及**可选启发式标点恢复**（`--restore-punctuation`）。**whisper.cpp GPU 后端（Vulkan）**已接入并验证：`--features vulkan` 构建 + `--whisper-device auto|cpu|gpu`，Intel Arc iGPU 上 5 片段转写 0.11–0.18× 实时（较 CPU 快约 5.3×），macro WER/CER 0.1109 vs CPU 0.1113（详见 `benchmarks/results/gpu_vulkan/summary.md`）。CLI 支持多文件/目录批处理并在单进程内复用 SCNet/whisper/wav2vec2 模型（5 片段批处理输出与单文件 GPU 结果逐字段一致，模型加载累计 15.77 s → 4.56 s；批处理支持 `--jobs N` 并发 worker，2 worker 同 5 片段 104.3→75.5 s / 1.38×，4 worker 无额外收益）；新增**常驻 JSONL worker `serve`**（stdin 请求/stdout 响应，模型跨请求常驻）与**库级进程共享模型缓存**（新建多个组件/ASR+参考双 pipeline 也复用已加载模型）；**OpenVINO 编译缓存默认开启**（SCNet/wav2vec2 编译产物写入 `~/.cache/realtime-lyrics/openvino-cache/{scnet,align}`，冷→热加载示例 zh SCNet 1.86→1.06 s、wav2vec2 3.87→1.60 s）；**对齐模型 INT8 权重量化**（`rust/scripts/quantize_align_models.py`，en/zh/ja 模型体积约 4× 缩小，默认 `--align-quantized auto` 自动优先加载 `.int8.xml`，参考模式对齐耗时 1.46–1.66×、ASR 模式 en 1.59×，端到端参考模式 3 片段行文本/行首与 fp32 一致，详见 `benchmarks/results/align_quantization/summary.md`）。

> **“纯 Rust”边界**：运行时不依赖 Python/PyTorch；推理通过 Rust crate 调用原生推理库：`openvino`（OpenVINO C API，SCNet + wav2vec2 对齐）与 `whisper-rs`（编译 whisper.cpp，ASR）。SCNet ONNX、whisper.cpp GGML、wav2vec2 ONNX+vocab 是一次性准备的资产（见“准备”）。

## 版本范围

**v2/v3 已包含：**

- 一个或多个输入音频文件/目录 → 每个输入一个**完整** `.lrc` 文件：默认标准 `[mm:ss.xx]text` 行（带可选 `[ti]/[ar]/[al]/[by]/[length]` 头），可选增强 LRC（逐词/词组 `<mm:ss.xx>` 标签）或按词组拆成多个带时间戳子行；每个文件仍原子落盘一份完整文件，批处理在单进程内顺序执行并复用已加载模型。
- 库优先：`AudioDecoder` / `VocalSeparator` / `Transcriber` / `LyricAligner` 都是 trait；`LyricsPipeline::builder()` 组合它们并返回 `LyricsDocument` / `GenerationResult`；LRC 渲染与原子写盘是独立 API。
- **v2 `Wav2Vec2Aligner`**：OpenVINO 上运行 wav2vec2 CTC 模型（en/zh/ja），按 Whisper segment 对识别文本做 Viterbi forced alignment，把词/字起点修正到 CTC 发射位置；`--align auto`（默认，失败回退并告警）、`--align wav2vec2`（严格要求成功）、`--align off`。**对齐模型量化（v3）**：`rust/scripts/quantize_align_models.py` 用 NNCF 做 data-free INT8 非对称逐通道权重量化（激活保持 fp32），生成 `wav2vec2_<lang>.int8.{xml,bin,json}`（模型体积约 4× 缩小：en 378→95 MB、zh 1.28 GB→321 MB、ja 387→97 MB）；`--align-quantized auto|int8|fp32`（默认 auto 优先 int8 IR，缺失自动回退 fp32 ONNX；`serve`/批量同样可用），显式 `--align-model` 也支持 `.xml`+`.bin`；加载日志记录 `quantization=int8_weights`，`doctor` 报告 `int8_exists/ready` 与 `int8: en/zh/ja`。实测（`benchmarks/results/align_quantization/summary.md`）：参考模式热缓存对齐 en 4.15→2.84 s（1.46×）/ zh 8.62→5.55 s（1.55×）/ ja 5.41→3.27 s（1.66×），模型加载快 2–4×；端到端 3 片段行文本/行首与 fp32 及已提交参考结果逐项一致（词起点最大差 0.02 s）；en GPU ASR 模式 align 4.35→2.73 s、文档 8 行/69 词时间完全一致。完整 INT8 PTQ（激活量化）虽快 2–3×但会把非 blank 帧压成 blank，已实测并弃用；FP16/INT4 也不采用。
- **whisper.cpp GPU 后端（可选编译 feature `vulkan` / `intel-sycl`）**：`--whisper-device auto|cpu|gpu`（默认 `auto`：带 GPU 后端且可见设备时用 GPU，否则 CPU）、`--whisper-gpu-device N`；`stats.transcriber_backend` 记录实际后端/设备（如 `vulkan:0 Intel(R) Arc(tm) Graphics (MTL)` 或 `cpu`），`doctor` 列出编译后端与 Vulkan GPU 设备列表；CPU-only 构建下 `gpu` 请求报配置错误。已验证 Vulkan on Intel Arc iGPU（5 片段一致性与性能见 `benchmarks/results/gpu_vulkan/summary.md`）；`intel-sycl` feature 仅转发，当前机器无 oneAPI 工具链未验证。
- **v3 参考歌词模式 `--lyrics <PATH>`**：
  - 输入纯文本歌词（每行一句，空行忽略）或 `.lrc`（忽略/重算旧时间戳，支持 `[ti:]/[ar:]/[length:]/[offset:]` 等元数据跳过、多时间戳行、增强 `<mm:ss.xx>` 词标签剥离；UTF-8/UTF-16 BOM，非法 UTF-8 回退 GB18030）。LRC 输入按原时间戳排序后只取文字。
  - **完全跳过 ASR**（不加载 whisper.cpp 模型）：对参考歌词全部文字做一次 wav2vec2 CTC 全局强制对齐（分块推理 + 单个整段 Viterbi），输出**保持参考歌词的行切分与文字**（不再按停顿/行长启发式重切）。
  - 对齐结果必须成功：`--lyrics` 下 `--align auto` 等同严格的 `wav2vec2`（没有 Whisper DTW 可回退），`--align off` 直接报参数错误；模型缺失/文本超长等返回 exit 1。
  - 未指定 `--language` 时按参考文本文字类型自动猜语言：假名→ja、汉字→zh、拉丁字母→en（纯汉字日文请显式 `--language ja`）；语言决定对齐模型与是否按 CJK 逐字切分。
  - **低置信行质量检查（含自适应校准）**：对齐后逐行计算 CTC 平均置信度与逐词人声活跃比例；置信度 `< --min-line-confidence`（默认 0.35）或能量 `< --min-line-energy`（默认 0.15）判为可能未唱。**当一首歌测到 ≥3 行时按曲目分布自适应下调阈值**：`effective = min(configured, p75 * relative_factor)`（取行置信度/能量的 75 分位/上四分位，线性插值），置信度默认 `--relative-line-confidence 0.5`、能量默认 `--relative-line-energy 0.25`（0 禁用相对项；不足 3 行不校准），避免低置信度语言/模型把整首真实行全标告警，同时保留“整体低尺度里的异常低行”检出；用 75 分位而非中位数，半首以上是低置信未唱行时也不会把基线拉低而漏检；下调时日志打印 `calibrated reference line quality thresholds from track distribution`。`--low-confidence-lines warn`（默认）打印 WARN 并保留；`drop` 打印 WARN、移除这些行并**用剩余参考行重新跑一次全局对齐**（第二遍对齐，避免多出行挤占的相邻行尾/行首时间残留；第二遍失败则告警并保留第一遍剩余行的原时间）；`off` 跳过检查；阈值设 0 可禁用对应指标。`stats.low_confidence_lines` 记录告警行数、`stats.dropped_lines` 记录剔除行数；`align_s` 包含第二遍对齐耗时。
  - **参考 + ASR 混合 `--lyrics-hybrid`**（可选，需同时给 `--lyrics`）：在参考对齐后仍运行配置的 ASR（whisper.cpp），对参考词序列与 ASR 词序列做 Needleman-Wunsch 词级 diff：只有 ASR **插入**（参考文本中没有的词）且连续时长 ≥ `--min-fill-duration`（默认 0.5 s）、人声活跃比例 ≥ 当前校准后的 `min_energy`（默认 0.15）的片段才作为漏行候选（ASR 在已有参考行上的错字/替换不算）；候选片段经 `build_lines` 形成补行，按插入位置（不是初始参考时间）与参考行合并，用 `align_lyrics` 重对齐全部行，并对补行再用**同一套校准后**的 CTC 置信度/能量阈值复检（低于阈值则拒绝，只保留通过者重对齐；全部拒绝回退纯参考结果）。`stats.filled_lines` 记录最终补入行数、`stats.rejected_fill_lines` 记录被拒绝补行数；混合模式 `stats.transcriber` 为实际 ASR 名（`whisper.cpp`）、`transcribe_s` 为 ASR 耗时；无漏行时不跑合并对齐第二遍（仅一次参考对齐）。
  - 文档 `stats.transcriber = "reference-lyrics"`、`stats.transcribe_s = 0`、`stats.aligner = "wav2vec2"`；默认 LRC 仍只包含标准标签，增强/拆行仅在显式传 `--enhanced/--enhanced-group/--split-lines` 时启用。
- **文本与输出样式**：
  - 简繁转换（`zh.rs` + `dictionaries/opencc/`）：内嵌 OpenCC Apache-2.0 `TSPhrases/TSCharacters` 与 `STPhrases/STCharacters`，实现与 OpenCC 一致的词组优先最长匹配 `t2s`/`s2t`；`--zh-convert auto`（中文 ASR 默认转简体，参考歌词模式保留原文）、`t2s`、`s2t`、`off`；转换保持逐字符长度，同步更新行文本与逐词文本，不影响时间戳（参考模式也可显式转换）。
  - 增强 LRC / 词组：`--enhanced` 为每个词/字打 `<mm:ss.xx>`；`--enhanced-group` 按词组（停顿/强标点/字数）每组打一个 `<mm:ss.xx>`；`--split-lines` 把每行按同一词组规则拆成多个 `[mm:ss.xx]phrase` 子行（可与增强组合）。默认仍为标准 LRC。
  - 标点恢复（可选，`--restore-punctuation`）：按人声能量停顿在行内加 `，`/`,`、行尾补 `。`/`.`（已有标点不重复；默认关闭，启发式规则不识别疑问/感叹语气）。
  - 短语参数：`--phrase-gap-s`（默认 0.30 s）、`--phrase-max-chars`（默认 en 24 / zh,ja 12）；标点停顿参数 `--punctuation-gap-s`（默认 0.50 s）。
- **常驻 worker（`serve`）与库级进程缓存**：`lyrics-lrc-rs serve [与 lrc 相同的配置参数]` 启动后预加载默认 pipeline，从 stdin 逐行读 JSON 请求、向 stdout 写 JSON 响应，模型常驻进程内跨请求复用；请求字段 `id, input, lyrics, output, json_out, write, title, artist, album, by, shutdown`；响应含 `ok, id, lrc, document, stats, render, output, json_out`（错误 `ok:false,error`）；EOF 或 `{"shutdown":true}` 退出。库级：`WhisperTranscriber`/`ScnetOpenVinoSeparator`/`Wav2Vec2Aligner` 对加载后的 context/runtime/model 做进程级 key 缓存，新建组件/双 pipeline 也复用；`clear_model_caches()` 可清空（已有实例持有 Arc 不受影响）。详见 `benchmarks/results/serve/summary.md`。
- **批处理与模型进程内复用**：`lrc` 位置参数接受多个文件或目录（目录非递归扫描音频扩展名并排序）；单进程只构建一次 pipeline，跨文件复用 SCNet OpenVINO 编译模型、whisper.cpp context、按语言缓存的 wav2vec2 模型；`--output-dir`/`--json-dir` 批量落盘、`--lyrics-dir` 按 `<stem>.lrc`（优先）或 `<stem>.txt` 匹配参考歌词；`--jobs N`（默认 1）启用 N 个 scoped-thread worker 并发处理多文件（共享同一 pipeline；模型内部推理串行化/阶段重叠；2 worker 实测 1.38×，4 worker 因 GPU/模型串行无额外收益）；单文件失败不中断批次（最终 exit 1/3，错误/结果按输入顺序报告），输出路径冲突与缺失参考在加载模型前报错。旧单文件 `-o/--json-out/--lyrics/--dry-run` 行为不变。详见 `benchmarks/results/batch/summary.md`。
- CLI：`lrc` 与 `doctor` 子命令、JSON 导出（含 `render` 配置）、`--dry-run`（单文件）、OpenVINO 运行时自动 re-exec。
- 原子落盘：同目录临时文件 + `fsync` + `rename` 覆盖目标；失败不会留下半截 `.lrc`。目标平台为 Unix（Linux），输出权限 `0644`。
- 默认中文/英文/日文；其他语言可用 `--language` 透传 Whisper 支持的语言（没有默认对齐模型时 ASR 模式自动回退 DTW）。

**仍不做（后续版本）：**

- 不做流式/部分输出、`partial`/`final` 事件、片段歌词——增强 LRC / 拆行 / 简繁 / 标点只作为整首完整文件的输出选项，仍一次原子写完整文件。
- 参考歌词模式的质量检查是启发式（阈值可调）：默认只告警不删除；`drop` 会删除已标记行并重对齐剩余行（多跑一遍全局 wav2vec2 推理，约使对齐耗时翻倍；若第二遍失败则告警并保留第一遍剩余行时间）；不做人工确认。
- 参考 + ASR 混合是启发式补行：候选要求插入片段时长 ≥ `--min-fill-duration`（默认 0.5 s）且能量活跃 ≥ `--min-line-energy`（默认 0.15），合并对齐后还会用 CTC 置信度/能量（`--min-line-confidence` 0.35 / `--min-line-energy` 0.15）复检补行并拒绝低置信补行（最多 4 轮；全部拒绝回退纯参考；`--low-confidence-lines off` 时关闭复检）；只补参考里**没有的文字**，不修正参考歌词里已有的错字；ASR 在间隙里的长幻觉若同时通过候选与复检阈值仍可能被补入；ASR/合并对齐失败时整体报错；需要跑 ASR（混合模式总耗时 ≈ v2 ASR 转写 + 2 遍 wav2vec2 全局对齐，仅参考模式 1 遍）。
- 不做自动模型下载（用 `scripts/prepare_models.sh` 一次性准备）；不做 HTTP/Unix-socket 网络守护服务（常驻用 stdin/stdout JSONL `serve`），新进程仍重新加载模型；批处理/serve 均顺序处理（暂不并发），批处理目录不递归。
- 不做按对齐后词边界重切基础行（基础行仍由 ASR 停顿/标点/行长启发式决定；`--split-lines` 可按对齐后的词/字时间与停顿再拆成短语子行）；不做混合模式模糊匹配/用 ASR 替换参考错字。

## 准备（一次性）

前置：Rust ≥ 1.85（edition 2024）、`clang`、`cmake`（`whisper-rs-sys` 构建时编译 whisper.cpp）、Linux + OpenVINO 运行时（`stage_openvino_runtime.sh` 可从 Python wheel 或系统安装整理）。可选 GPU 构建需要 Vulkan 头文件（`vulkan/vulkan.h`）、`glslc` 和运行时 Vulkan loader + ICD：

```bash
# CachyOS / Arch（Vulkan GPU 构建）
sudo pacman -S --needed vulkan-headers shaderc vulkan-icd-loader vulkan-intel vulkan-tools
```

非标准路径可设 `VULKAN_SDK`（含 `include/`、`lib/libvulkan.so`、可选 `bin/glslc`），或用 `GLSLC=/path/to/glslc` 指定 shader 编译器。

```bash
cd ~/projects/realtime-lyrics

# 1) 构建（首次约 1 分钟；生成 rust/target/release/lyrics-lrc-rs）
cd rust
cargo build --release
# 可选 GPU（Vulkan）：脚本先检查依赖/运行期 ICD、生成 glslc wrapper 处理
# shaderc 2026.5 RTE16 bug，再以 --features vulkan 构建（推荐）
./scripts/build_vulkan.sh
#   --check 只检查依赖；--debug 构建 debug；--clean 清 whisper-rs-sys CMake 缓存
# 手动等价：VULKAN_SDK=... cargo build --release -p realtime-lyrics-cli --features vulkan
# 可选：Intel oneAPI SYCL 后端（需 icpx/oneAPI 环境，本机未验证）
# cargo build --release -p realtime-lyrics-cli --features intel-sycl

# 2) 准备模型资产（默认到 ~/.cache/realtime-lyrics/models）
rust/scripts/prepare_models.sh
#   - whisper.cpp GGML 模型 ggml-large-v3-turbo-q5_0.bin (~574 MB) -> models/whisper/
#   - SCNet fixed-window ONNX（若缺）-> models/scnet_openvino/scnet_core_w220500.onnx（Python 原型导出一次）
#   - wav2vec2 CTC 对齐模型（若缺）-> models/align/wav2vec2_{en,zh,ja}.{onnx,json}（共 ~2.0 GB）
#     随后默认用 uv run --with nncf 量化为 .int8.{xml,bin,json}（约 15 s；失败仅 warning，fp32 仍可用）
#     跳过对齐资产：RL_SKIP_ALIGN_MODELS=1 rust/scripts/prepare_models.sh（之后用 --align off，或让 ASR 模式 auto 回退 DTW；--lyrics 参考模式必须有对齐模型）
#     跳过量化：RL_SKIP_ALIGN_QUANTIZATION=1 rust/scripts/prepare_models.sh

# 3) 准备 OpenVINO 运行时（从已安装的 Python wheel 或系统 OpenVINO 整理共享库）
rust/scripts/stage_openvino_runtime.sh
#   默认源：当前环境可 import 的 openvino 包（或项目 .venv 的 openvino/libs）
#   默认目标：~/.cache/realtime-lyrics/openvino-runtime
#   也可显式：rust/scripts/stage_openvino_runtime.sh /path/to/openvino/libs /path/to/runtime

# 4) 自检
./target/release/lyrics-lrc-rs doctor
```

对齐模型导出独立脚本（`prepare_models.sh` 会调用；已存在会跳过）：

```bash
# 导出全部（默认 en/zh/ja；HF 缓存中已有模型则直接复用）
uv run python rust/scripts/export_align_models.py --out-dir ~/.cache/realtime-lyrics/models/align
# 只补某个语言 / 强制重导
uv run python rust/scripts/export_align_models.py --langs zh --force
# 覆盖某语言模型仓库（LANG=HF_REPO）
uv run python rust/scripts/export_align_models.py --langs en --model en=facebook/wav2vec2-base-960h
```

对齐模型量化独立脚本（由 `prepare_models.sh` 自动调用；运行时不需要 Python/NNCF）：

```bash
# 生成 wav2vec2_{en,zh,ja}.int8.{xml,bin,json}（已存在且匹配会跳过）
uv run --with nncf python rust/scripts/quantize_align_models.py
# 只量化某个语言 / 强制重建 / 指定输入输出目录
uv run --with nncf python rust/scripts/quantize_align_models.py --langs zh --force --align-dir ~/.cache/realtime-lyrics/models/align
```

| 语言 | 对齐模型（ONNX） | 大小 | 许可 |
|---|---|---:|---|
| en | `facebook/wav2vec2-base-960h` | ~378 MB | Apache-2.0 |
| zh | `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` | ~1.27 GB | Apache-2.0 |
| ja | `reazon-research/japanese-wav2vec2-base-rs35kh` | ~387 MB | Apache-2.0 |

每个 ONNX 旁边有 `wav2vec2_<lang>.json` sidecar：模型名、`blank_id`、`do_normalize`、`sample_rate`、`vocab`（Rust 端用于 CTC token 映射；空白字符用 `|` 表示）。

`stage_openvino_runtime.sh` 复制共享库（真实文件）、为带版本号的 `.so` 建无版本软链、生成 `plugins.xml` 指向 CPU/GPU 插件，并把 OpenVINO wheel 自带的 `licenses/`（Apache-2.0 + oneDNN/TBB/runtime 第三方声明）复制到 `<runtime>/licenses/openvino/`。CLI 启动时若发现默认 runtime 目录已就绪、且用户没有设置 `OPENVINO_INSTALL_DIR`，会自动带着 `LD_LIBRARY_PATH` / `OPENVINO_INSTALL_DIR` **re-exec 自身**，日常直接运行 `lyrics-lrc-rs` 即可；使用系统 OpenVINO 时按常规设置环境变量（CLI 不覆盖已有 `OPENVINO_INSTALL_DIR`）。

模型路径覆盖：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `RL_MODEL_DIR` | `~/.cache/realtime-lyrics/models` | 模型根目录 |
| `RL_SCNET_ONNX` | `$RL_MODEL_DIR/scnet_openvino/scnet_core_w220500.onnx` | SCNet 5 s 固定窗 ONNX core |
| `RL_WHISPER_MODEL` | `$RL_MODEL_DIR/whisper/ggml-large-v3-turbo-q5_0.bin` | whisper.cpp GGML 模型 |
| `RL_ALIGN_DIR` | `$RL_MODEL_DIR/align` | wav2vec2 对齐 ONNX + JSON 目录 |
| `RL_OPENVINO_RUNTIME` | `~/.cache/realtime-lyrics/openvino-runtime` | CLI 自动 re-exec 的 OpenVINO 运行目录 |
| `RL_OPENVINO_CACHE_DIR` | `~/.cache/realtime-lyrics/openvino-cache` | OpenVINO 编译缓存根目录；子目录 `scnet/`、`align/`；设为 `off`/`none`/`0` 禁用（默认开启；`--no-openvino-cache` 临时关闭，`--scnet-cache-dir`/`--align-cache-dir` 覆盖） |

## CLI

```bash
cd ~/projects/realtime-lyrics/rust

# 最小用法：输入 song.flac -> 默认同路径 song.lrc（完整文件，原子覆盖；默认 --align auto）
./target/release/lyrics-lrc-rs lrc song.flac --language zh

# 指定输出/元数据/JSON 导出
./target/release/lyrics-lrc-rs lrc song.flac -o out/song.lrc --language zh \
  --title "歌名" --artist "歌手" --album "专辑" \
  --json-out out/song.json

# 仅打印到 stdout，不写文件
./target/release/lyrics-lrc-rs lrc song.flac --language en --dry-run

# 关闭人声分离（直接转写混音或已分离人声；不加载 SCNet/OpenVINO）
./target/release/lyrics-lrc-rs lrc vocals.wav --language ja --no-separate

# 参考歌词模式（v3）：跳过 ASR，wav2vec2 CTC 全局对齐，保持参考歌词分行
./target/release/lyrics-lrc-rs lrc song.flac --language zh --lyrics lyrics.txt -o song.lrc
./target/release/lyrics-lrc-rs lrc song.flac --language zh --lyrics old_timed.lrc --dry-run  # LRC 输入：旧时间戳忽略并重算
# 省略 --language 时按参考文本自动猜语言（假名→ja / 汉字→zh / 拉丁→en；纯汉字日文请显式 --language ja）
./target/release/lyrics-lrc-rs lrc song.flac --lyrics en_lyrics.txt -o song.lrc
# --lyrics 与 --align off 互斥；参考模式下 --align auto 也要求对齐成功（无 DTW 可回退）
./target/release/lyrics-lrc-rs lrc song.flac --lyrics lyrics.txt --align wav2vec2 --align-device cpu

# 参考 + ASR 混合：参考歌词漏行时用 ASR 补行（重新对齐合并后的全部行）
./target/release/lyrics-lrc-rs lrc song.flac --language en --lyrics lyrics.txt --lyrics-hybrid

# 低置信/低能量行（疑似参考里多出但没唱的行）：默认 warn；drop 剔除并重对齐剩余行；off 关闭
./target/release/lyrics-lrc-rs lrc song.flac --language zh --lyrics lyrics.txt --low-confidence-lines warn
./target/release/lyrics-lrc-rs lrc song.flac --language zh --lyrics lyrics.txt \
  --low-confidence-lines drop --min-line-confidence 0.35 --min-line-energy 0.15 \
  --min-fill-duration 0.5   # 混合模式候选补行最短时长（秒；0 = 不禁）
# 自适应校准（>=3 行时 effective=min(绝对阈值, 75分位*系数)；0 禁用）
#   --relative-line-confidence 0.5 --relative-line-energy 0.25

# 批量/目录（单进程复用 SCNet + whisper + 按语言缓存的 wav2vec2 模型；目录非递归排序）
./target/release/lyrics-lrc-rs lrc songs/ --language zh
./target/release/lyrics-lrc-rs lrc songs/ --output-dir out/lrc --json-dir out/json --whisper-device gpu
./target/release/lyrics-lrc-rs lrc songs/ --output-dir out/lrc --jobs 2 --whisper-device gpu  # 并发 worker（建议 2；4 无额外收益）
./target/release/lyrics-lrc-rs lrc song1.flac song2.flac --lyrics-dir refs/ --output-dir out/lrc
#   多文件/目录：用 --output-dir 与 --json-dir，不能再用单文件 -o / --json-out / --dry-run / --lyrics
#   --lyrics-dir 匹配 <输入文件 stem>.lrc（优先）或 <stem>.txt；缺失参考或输出同名冲突会在加载模型前报错
#   批处理中单文件失败会打印错误并继续其余文件，最终有错误 exit 1、仅空结果被拒 exit 3

# 常驻 JSONL worker（模型常驻进程；stdin 请求，stdout 每行一个 JSON 响应）
./target/release/lyrics-lrc-rs serve --language zh --whisper-device gpu
# 示例请求（每行一个 JSON）：
# {"id":1,"input":"song.flac","output":"song.lrc","json_out":"song.json"}
# {"id":2,"input":"song2.flac","lyrics":"song2.txt","write":false}
# {"id":3,"shutdown":true}
# 启动参数与 lrc 共用；--output-dir/--json-dir 作为请求默认输出目录；请求 lyrics 可切换参考模式

# 文本/输出样式（v3 新增）
./target/release/lyrics-lrc-rs lrc song.flac --language zh --enhanced          # 逐词/逐字 <mm:ss.xx>
./target/release/lyrics-lrc-rs lrc song.flac --language zh --enhanced-group  # 按词组 <mm:ss.xx>
./target/release/lyrics-lrc-rs lrc song.flac --language zh --split-lines \
  --phrase-gap-s 0.30 --phrase-max-chars 12                                    # 一行拆多个短语子行
./target/release/lyrics-lrc-rs lrc song.flac --language zh --lyrics ref.txt \
  --zh-convert t2s --restore-punctuation --punctuation-gap-s 0.50 --enhanced   # 参考歌词转简体+补标点+增强
# --zh-convert auto（默认）：中文 ASR 转简体，参考歌词保留原字；off 关闭；s2t 繁化

# 对齐控制（v2）
./target/release/lyrics-lrc-rs lrc song.flac --language zh --align auto      # 默认：wav2vec2，失败回退 DTW + warning
./target/release/lyrics-lrc-rs lrc song.flac --language zh --align wav2vec2  # 严格要求对齐成功，失败 exit 1
./target/release/lyrics-lrc-rs lrc song.flac --language zh --align off       # 只用 whisper.cpp DTW 时间（v1 行为）
./target/release/lyrics-lrc-rs lrc song.flac --language ja \
  --align-device cpu        # cpu（默认，推荐）| auto（当前等同 cpu）| gpu
  --align-dir ~/.cache/realtime-lyrics/models/align
  --align-quantized auto    # auto（默认）：优先 .int8.xml，缺失回退 ONNX；int8（强制，缺失报错）；fp32（强制 ONNX）
  --align-model /path/to/wav2vec2_ja.onnx   # 显式模型（.onnx 或 OpenVINO .xml+.bin；同 stem 的 .json sidecar）

# whisper.cpp GPU（需先以 --features vulkan 或 intel-sycl 构建；auto 自动选择）
./target/release/lyrics-lrc-rs lrc song.flac --language en --whisper-device auto
./target/release/lyrics-lrc-rs lrc song.flac --language en --whisper-device gpu --whisper-gpu-device 0
./target/release/lyrics-lrc-rs lrc song.flac --language en --whisper-device cpu   # 强制 CPU（可用于 A/B 对照）

# OpenVINO 编译缓存（默认开启）：
#   默认写到 ~/.cache/realtime-lyrics/openvino-cache/{scnet,align}
#   --scnet-cache-dir DIR / --align-cache-dir DIR 覆盖；--no-openvino-cache 禁用
./target/release/lyrics-lrc-rs lrc song.flac --language zh
./target/release/lyrics-lrc-rs lrc song.flac --language zh --no-openvino-cache

# 其他常用调参
./target/release/lyrics-lrc-rs lrc song.flac --language ja \
  --device auto            # SCNet 的 OpenVINO 设备：auto | gpu | cpu（auto 优先 GPU）
  --threads 8              # whisper.cpp 线程数（默认 min(可用并行度, 8)；16 在本机反而更慢）
  --beam-size 5            # 1 = 贪心；默认 5
  --dtw-preset auto        # auto | large-v3-turbo | large-v3 | small ...（按模型文件名自动识别）
  --no-dtw                 # 关闭 DTW（用 whisper.cpp t0/t1 连续时间戳，不推荐）
  --max-line-s 8 --max-line-chars 18 --line-gap-s 0.5 --offset-ms 0
  --quiet                  # 只输出 error 日志

# 自检（JSON 可机读，含对齐模型检查）
./target/release/lyrics-lrc-rs doctor
./target/release/lyrics-lrc-rs doctor --json
```

参考歌词模式要点：

- 输入文件每行一条歌词（纯文本）或标准/增强 `.lrc`；LRC 元数据行（`[ti:]`/`[ar:]`/`[length:]`/`[offset:]` 等）被跳过，`<mm:ss.xx>` 词标签被剥离，带时间戳的行按时间戳升序取文字；**时间戳本身不参与输出**，最终时间全部由 wav2vec2 对齐得到。
- 默认一条参考行对应一条输出行：不再应用 `--max-line-s` / `--max-line-chars` / `--line-gap-s` 的自动切行（这些参数仍用于 ASR 模式）；但 `--split-lines` 可按参考对齐后的词/字时间与停顿把参考行再拆成短语子行，`--zh-convert t2s|s2t` 可显式转换参考文字，`--restore-punctuation` 可补标点；`--offset-ms`、`--title/--artist/--album/--by`、`--json-out`、`--dry-run` 照常生效。
- 语言自动检测只据文字类型猜测：含假名判 ja；否则含汉字判 zh；否则含拉丁字母判 en。纯汉字日文（如没有假名）会被判成 zh，需显式 `--language ja`。
- `--lyrics-hybrid` 需同时给 `--lyrics`（单文件）或 `--lyrics-dir`（批处理）；CLI 会加载 Whisper 并跑 ASR，混合模式 `transcriber=whisper.cpp`，`filled_lines` 为补入行数。补行检测基于 ASR/reference 的词级序列 diff（非时间覆盖），因此参考行初始被拉长跨过漏句时也不会漏检/错序（见实测）。
- 对齐文本必须与演唱一致；参考歌词若包含未唱段落/漏句，对应行会被挤到邻近帧、置信分偏低。默认对这类行打印 `WARN` 并保留；`--low-confidence-lines drop` 时从输出移除并用剩余参考行重新全局对齐（第二遍），在 `stats.low_confidence_lines` / `stats.dropped_lines` 计数。能量比例是逐词 `[start_s,end_s]` 的活跃帧占比（20 ms 帧/10 ms hop，RMS ≥ 全曲峰值 5% 为活跃）按词时长加权，行内长停顿不会拉低能量分。

退出码：`0` 成功；`1` 运行时/IO/模型/显式对齐失败；`2` 命令行参数错误（clap）；`3` 识别结果为空且未指定 `--allow-empty`（不写空文件）。

行为要点：

- 默认输出路径：单文件 `<input 去掉扩展名>.lrc`，多文件/目录与输入同目录（同名会冲突则需 `--output-dir`）；中间产物**不落盘**（音频在内存中解码/分离/转写/对齐）。批处理目录只扫描一层（不递归），按文件名排序；`--output-dir`/`--json-dir` 下同名 stem 冲突检测在模型加载前完成。
- `--lyrics` 模式下不加载 whisper.cpp 模型（`--whisper-model` 等 ASR 参数被忽略），`stats.transcriber="reference-lyrics"`；未指定 `--language` 时按参考文本猜语言，其余完整行为见下文“参考歌词模式要点”。
- `--align auto` 默认：若对齐模型缺失、语言无默认模型或某段对齐失败，会打印 warning 并保留 Whisper DTW 时间戳（不会阻止 LRC 落盘）；JSON `stats.aligner = "wav2vec2-auto"`。显式 `--align wav2vec2` 时 `stats.aligner = "wav2vec2"` 且任何对齐失败都返回错误。`--align off` 时 `stats.aligner = "none"`。
- `--json-out` 写 `{ "document": {...}, "stats": {...}, "render": { "style", "split_lines", "phrase_gap_s", "phrase_max_chars", "restore_punctuation", "punctuation_gap_s" } }`（stats 含 `align_s`、`aligner` 与 `transcriber_backend`）；`document` 始终是最终拆行/转换后的逐行逐词数据。`doctor --json` 的 `whisper` 字段含 `compiled_gpu_backend`、Vulkan `gpu_devices`（id/name/显存）与 `system_info`。
- 所有日志走 stderr（`tracing`）；stdout 仅在 `--dry-run` 时输出 LRC。
- 输入格式由 Symphonia 解码（WAV/FLAC/MP3/OGG/Vorbis/AAC/M4A/ALAC 等，feature `all`）；采样率自动重采样到 SCNet 需要的 44.1 kHz 与 ASR 需要的 16 kHz。

## 作为库使用

`crates/core/src/lib.rs` 为 crate 根，主要公开项：

```rust
use std::sync::Arc;
use realtime_lyrics_core::{
    LyricsPipeline, MetadataOverrides, ScnetConfig, ScnetOpenVinoSeparator,
    Wav2Vec2AlignConfig, Wav2Vec2Aligner, WhisperConfig, WhisperTranscriber,
};

fn main() -> Result<(), realtime_lyrics_core::Error> {
    // 组件可替换：VocalSeparator / Transcriber / LyricAligner / AudioDecoder 都是 trait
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

    println!("{} lines, {} words, total {:.2}s", result.stats.lines, result.stats.words, result.stats.total_s);
    result.write_lrc("song.lrc")?; // 完整 LRC，原子替换
    Ok(())
}
```

- 最佳努力回退：`FallbackAligner::new(Arc::new(Wav2Vec2Aligner::new(config)?))`（CLI ASR 模式 `--align auto` 用的就是它；`name()` 为 `wav2vec2-auto`）。`FallbackAligner` 不实现 `align_lyrics`（没有可回退的 DTW 时间戳）。
- 参考歌词模式（v3）参考 + ASR 混合（builder 选项，默认关）：

```rust
let pipeline = LyricsPipeline::builder()
    .separator(separator)
    .transcriber(transcriber) // 混合模式必须；纯参考模式可省略
    .aligner(aligner)
    .fill_missing_reference_lines(true) // 对应 CLI --lyrics-hybrid
    .build()?;
let result = pipeline.generate_file_with_reference_lyrics(
    Path::new("song.flac"),
    &reference_lines,
    &MetadataOverrides::new(),
)?;
println!("filled {} lines from ASR", result.stats.filled_lines);
```

  - `fill_missing_reference_lines(true)` 但未提供 transcriber 时 `build()` 返回 `Error::Config`。`stats.filled_lines` 记录最终补入行数、`stats.rejected_fill_lines` 记录合并校验拒绝的补行数；混合模式 `stats.transcriber` 为 transcriber 名称、`stats.transcribe_s` 记录 ASR 耗时；无补行时不额外做合并对齐。补行阈值来自 `ReferenceQualityConfig`：`min_energy`（默认 0.15，候选能量门槛 + 补行复检）、`min_confidence`（默认 0.35，补行复检）、`fill_min_duration_s`（默认 0.5，候选最短时长；builder `.fill_min_duration(0.5)` / CLI `--min-fill-duration`）、`relative_confidence`（默认 0.5；CLI `--relative-line-confidence`）、`relative_energy`（默认 0.25；CLI `--relative-line-energy`）。`generate_audio_with_reference_lyrics` 行为一致。

- 参考歌词模式（v3）质量控制（默认 `LowConfidenceAction::Warn`；可设 `Drop`/`Off`）：

```rust
use realtime_lyrics_core::{LowConfidenceAction, ReferenceQualityConfig};

let quality = ReferenceQualityConfig::new(LowConfidenceAction::Drop)
    .min_confidence(0.35)
    .min_energy(0.15)
    .fill_min_duration(0.5)
    .relative_confidence(0.5) // >=3 行时按曲目 75 分位自适应下调；0 禁用
    .relative_energy(0.25);
let pipeline = LyricsPipeline::builder()
    .separator(separator)
    .aligner(aligner)
    .reference_quality(quality)
    .build()?;
```

  - `VocalActivity::from_samples(samples, sample_rate)` 可单独计算能量活跃比例；`evaluate_line(&words, Some(&activity), &config)` 返回 `LineQuality { confidence, energy, low_confidence, low_energy }`（`flagged()` 为两者或）。
  - `warn` 模式在日志打印 `WARN low-confidence reference lyric line (possibly unsung); keeping line=… start_s=… end_s=… confidence=… energy=… reason=low-confidence|low-energy|low-confidence+low-energy text=…`；`drop` 模式改为 `dropping …`，随后 `re-aligning remaining reference lyric lines after dropping low-confidence lines` 用剩余参考行重跑 `align_lyrics`（第二遍），并从 `document`/`transcription` 使用重对齐结果（同步 `stats.words`/`lines` 与 JSON；第二遍失败时回退为移除该行后第一遍的时间并打 WARN）。
  - 阈值在 `LyricsPipelineBuilder::build` 校验（必须为有限且 ≥0 的数）；`0` 禁用对应指标，`action=Off` 跳过全部检查且不计算能量。

- 参考歌词模式（v3）：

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
    .aligner(aligner)                   // 不设 transcriber：参考模式跳过 ASR
    .build()?;
let lines = parse_reference_lyrics_file(Path::new("lyrics.txt"))?; // 或 parse_reference_lyrics(&text)
let result = pipeline.generate_file_with_reference_lyrics(
    Path::new("song.flac"),
    &lines,
    &MetadataOverrides::new(),
)?;
assert_eq!(result.document.lines.len(), lines.len()); // 一行参考歌词 -> 一行 LRC
result.write_lrc("song.lrc")?;
```

  - `LyricAligner::align_lyrics(audio_16k_mono, lines, language)`：默认返回“不支持”，`Wav2Vec2Aligner` 实现全局对齐；返回的 `Transcription` 每个参考行对应一个 segment（`TimedWord.segment_index = 行号`），`build_lines_from_segments` 据此直接生成 `LyricLine`。自定义对齐器实现该 trait 方法即可接入参考模式。
  - `LyricsPipelineBuilder::transcriber` 现在是可选的：ASR 模式必须提供（否则 `generate_file`/`generate_audio` 返回配置错误），参考模式不需要。
- 测试/无模型场景：`LyricsPipeline::builder().separator(Arc::new(NoopSeparator)).transcriber(...)`，或自己实现 trait 注入；`NoopAligner` 保持 DTW 时间。
- 已有解码音频：`pipeline.generate_audio(&AudioBuffer, &MetadataOverrides)`。
- 只要字符串：`result.render_lrc()`；只写文件：`realtime_lyrics_core::write_lrc_atomic(&doc, path)`。增强/拆行/简繁/标点对应的库 API：`LrcRenderOptions { style: LrcStyle::Standard|Enhanced|EnhancedGroup, phrase_gap_s, phrase_max_chars }` + `result.render_lrc_with_options(&opts)` / `result.write_lrc_with_options(path, &opts)`（或 `render_lrc_with_options(&doc, &opts)` / `write_lrc_atomic_with_options`）；`LineBuildOptions::split_lines(true).phrase_gap_s(0.30).phrase_max_chars(12)`、`.restore_punctuation(true).punctuation_gap_s(0.50)`；pipeline builder `.chinese_conversion(ChineseConversion::Auto|Off|T2s|S2t)`。独立函数：`split_lines_by_phrase`、`group_words_by_phrase`、`restore_punctuation`、`to_simplified`、`to_traditional`、`convert_chinese`。
- whisper.cpp 设备选择（`WhisperConfig` 默认 `WhisperDevice::Auto`）：
```rust
let transcriber = WhisperTranscriber::new(
    WhisperConfig::default()
        .language(Some("en"))
        .device(WhisperDevice::Gpu) // Auto / Cpu / Gpu；Gpu 严格失败
        .gpu_device(0),
)?;
println!("{}", transcriber.runtime_info().device_label());
// 例：vulkan:0 Intel(R) Arc(tm) Graphics (MTL) 或 cpu
```
  辅助诊断：`compiled_gpu_backend()`、`whisper_gpu_devices()`、`whisper_system_info()`；`WhisperTranscriber::runtime_info()` / `using_gpu()`；`Transcriber::backend_info()` 由 pipeline 写入 `PipelineStats.transcriber_backend`。
- **进程级模型缓存**：`WhisperTranscriber` 的 whisper context、`ScnetOpenVinoSeparator` 的 OpenVINO compiled runtime、`Wav2Vec2Aligner` 的按语言 ONNX 模型都在首次构造/使用时加载进进程级 `OnceLock<Mutex<HashMap>>`；之后同进程新建同配置组件（或 ASR + 参考两套 `LyricsPipeline`）直接复用并记录 `reused cached ...` 日志。缓存 key 覆盖模型路径/设备/DTW/缓存目录等配置；`clear_model_caches()`（或分别 `clear_whisper_model_cache()` / `clear_scnet_model_cache()` / `clear_wav2vec2_model_cache()`）清空全局缓存，已存在实例继续持有其 `Arc`。
- `Wav2Vec2Aligner` 按语言懒加载模型并在进程内缓存；`Wav2Vec2AlignConfig { model_dir, model_path, device, quantization: AlignQuantization (Auto|Int8|Fp32, 默认 Auto), cache_dir, language, pad_left_s=0.9, pad_right_s=0.8 }`，`ScnetConfig { model_path, device, cache_dir, hop_s, lag_s, fade_ms }`。**两者默认 `cache_dir = Some(default_openvino_cache_dir()/{align,scnet})`**（`$RL_OPENVINO_CACHE_DIR` 或 `~/.cache/realtime-lyrics/openvino-cache`）；需要禁用时显式设 `cache_dir = None`。自定义对齐器只需实现 `LyricAligner::align(audio_16k_mono, transcription) -> Transcription`。

模块结构：

```
rust/crates/core/src/
├── lib.rs            # 公开 API 重导出 + 文档示例
├── error.rs          # Error / Result（含 Alignment 变体）
├── model.rs          # TimedWord / LyricLine / LyricsDocument / Transcription / MetadataOverrides
├── audio.rs          # AudioBuffer（planar f32）、SymphoniaDecoder、rubato 重采样（延迟补偿）
├── separator/
│   ├── mod.rs        # VocalSeparator trait、NoopSeparator
│   └── scnet.rs      # SCNet 5 s 固定窗：OpenVINO core + Rust STFT/ISTFT + 滑窗拼接
├── asr/
│   ├── mod.rs        # Transcriber trait
│   └── whisper.rs    # whisper-rs：CPU/Vulkan/SYCL 设备选择、DTW token timestamps、UTF-8 重组、词/字切分
├── align.rs          # LyricAligner trait（align / align_lyrics）、NoopAligner、FallbackAligner
├── align/wav2vec2.rs # Wav2Vec2Aligner：OpenVINO wav2vec2 + CTC Viterbi；ASR 分段对齐 + 参考歌词全局分块对齐
├── reference.rs      # --lyrics 参考歌词文件解析（纯文本/标准·增强 LRC、BOM/GB18030、时间排序）
├── quality.rs        # 参考模式质量检查：CTC 行置信度 + VocalActivity 能量比例 + warn/drop/off
├── zh.rs             # OpenCC 兼容简繁转换（t2s/s2t，逐词映射保持时间）
├── punctuation.rs    # 可选启发式标点恢复（停顿→逗号、行尾→句号/句点）
├── line_builder.rs   # PauseMap + ASR 行切分启发式 + 参考行组装 + 词组分组/拆行
├── lrc.rs            # 标准/增强/词组增强 LRC 渲染、时间格式化、原子写盘
├── pipeline.rs       # LyricsPipeline / Builder / GenerationResult / PipelineStats
├── lang.rs           # 语言代码归一化
├── paths.rs          # 默认模型/运行时路径
└── ../dictionaries/opencc/   # OpenCC 简繁词典（Apache-2.0，随 crate 嵌入）
```

## 实现要点（踩过的坑）

### 音频 / SCNet / whisper.cpp

- **SCNet 的 STFT 是矩形窗**：训练代码调用 `torch.stft` 未传 `window`，PyTorch 默认是矩形窗而不是 Hann。Rust 端必须同样用全 1 窗与对应 ISTFT 归一化；最初用 Hann 导致输出幅度约 1.85×、Whisper 甚至输出全小写无标点。改为矩形窗后，单窗与 Python OpenVINO 参考的余弦相似度 0.999998、SI-SDR ≈55 dB；整段 40 s 输出 SI-SDR ≈55.5 dB。
- **RMS 归一化**：每个 5 s 窗口对双声道平均后的 mono 求 mean/std（总体 std + 1e-8），输入归一化、vocals 输出反归一化，与 Python 原型一致。
- **SCNet 滑窗**：5.0 s 窗、hop 1.5 s、lag 0.4 s、8 ms 线性淡入淡出；离线等价于 Python 流式版（先零填充尾部再 flush）。输出长度强制与输入一致。
- **OpenVINO core 输出布局**：`[1,16,2049,218]` 中每源每声道占 2 个通道（real/imag）；vocals 是 source index 3（out channels 12–15）。ISTFT 时 DC/Nyquist 虚部需清零（`realfft` 要求，torch 忽略）。
- **whisper.cpp DTW**：`WhisperContextParameters.dtw_parameters = DtwMode::ModelPreset{ ... }`（自动按模型文件名选 preset）；读 `token_data().t_dtw`（centisecond）作为 token 起点，`-1` 时回退 `t0`。`t0/t1` 是连续铺满段落的，不能用做词首。
- **UTF-8 字节重组**：whisper.cpp 的 CJK token 可能把一个汉字的 UTF-8 字节拆到多个 token；`build_timed_words` 持有不完整尾部字节直到组成完整字符，再在 token 区间内线性分配字符时间。每个 `TimedWord` 还带 `word_start`（是否 token 开头）与 `segment_index`（所属 Whisper 段，供对齐分组）。
- **CJK 词边界**：每个汉字是一个 `TimedWord`（便于按字符计数/暂停），但带 `word_start` 标记表示它是否是一个 Whisper token 的开头；行长切分只在 token 末尾判断并保留整个越界 token，避免把「没有」「生活」拆成两行（与 Python 启发式对齐，另保留句尾单字虚词后移）。
- **停顿检测**：whisper.cpp 的词内没有真实间隔，因此 `PauseMap` 对 16 kHz 人声做 20 ms/10 ms RMS，低于峰值 5% 且 ≥80 ms 的段合并为静音区间；每个静音按“离区间结束最近的词/ token 起点”映射到一个切行边界（前导/尾部静音忽略，容差 0.8 s 吸收 DTW 滞后）。中文/日语只用 `PauseMap`；英文同时保留词尾间隙判定。
- **重采样延迟**：rubato `FftFixedInOut` 有 `output_delay()`（半个输出块）；必须丢弃输出的前 delay 帧并额外喂零块冲刷尾部，否则 44.1k→16k 会整体错位（ASR 会明显劣化）。
- **OpenVINO runtime-linking**：`openvino` crate 需要 `libopenvino_c.so` 无版本软链与 `plugins.xml`；`stage_openvino_runtime.sh` 已处理，CLI 自动 re-exec 设置环境。直接使用库时需自行设置环境或先准备并由 shell 导出。

### whisper.cpp GPU 后端（Vulkan / Intel SYCL）

- **编译期 feature**：核心 crate 已有 `vulkan = ["whisper-rs/vulkan"]`、`intel-sycl = ["whisper-rs/intel-sycl"]`；CLI crate 也转发同名 feature。默认构建 CPU；Vulkan 构建还需系统 Vulkan headers/`glslc`/loader/ICD（`VULKAN_SDK` 可指向自定义 SDK 前缀）。
- **设备选择**：`WhisperDevice::{Auto, Cpu, Gpu}`（CLI `--whisper-device`）+ `WhisperConfig.gpu_device`（`--whisper-gpu-device`，默认 0）。`new()` 中：CPU-only 构建 `Gpu` 直接 `Error::Config`；Vulkan 构建枚举 `whisper-rs::vulkan::list_devices()`（名称/ID/显存），校验设备索引并设置 `WhisperContextParameters.use_gpu(true).gpu_device(idx)`；`Auto` 在编译了 GPU 且设备可用时选 GPU，否则 CPU；可捕获的 GPU context 初始化错误在 `Auto` 下回退 CPU（记录 `fallback_reason` 与 WARN），`Gpu` 严格报错。DTW 始终保留（不启用与 DTW 互斥的 flash attention）。
- **可观测性**：`WhisperRuntimeInfo { requested_device, backend, compiled_gpu_backend, using_gpu, gpu_device, device_name, fallback_reason }`，`runtime_info().device_label()` 形如 `vulkan:0 Intel(R) Arc(tm) Graphics (MTL)` / `cpu`；加载与转写日志带 `backend=`；`Transcriber::backend_info()` 写入 `PipelineStats.transcriber_backend`（JSON 可核对实际后端）。`doctor` 输出 `whisper.cpp backend`、GPU 列表及 `whisper_print_system_info()`。
- **实测（5 片段，Intel Arc iGPU Vulkan）**：GPU 转写 2.44–5.88 s（0.11–0.18× 实时，CPU 14.82–31.39 s，平均 5.3×）；端到端 11.91–20.51 s vs CPU 25.54–44.80 s（约 2.3×）。macro WER/CER **0.1109** vs CPU **0.1113**；个别 token 因 GPU 浮点路径差异不同（见 `benchmarks/results/gpu_vulkan/summary.md`），行首时间基本 ≤0.01 s 差异。
- **边界**：带 Vulkan 的二进制运行时依赖可用 Vulkan loader/ICD；若系统 Vulkan 初始化在 ggml C++ 层抛异常（坏/无 ICD），Rust 无法捕获，会 abort（请用 CPU-only 构建）；`intel-sycl` 未在本机验证；flash attention 关闭（DTW 依赖）。构建工具链坑：`glslc 2026.5` 对 `RTE16` shader 加 `-O` 失败会导致 `set_rows_*_rte_*` 未定义；`scripts/build_vulkan.sh` 自动在 `target/vulkan-sdk/` 生成只对 `-DRTE16=1` 去掉 `-O` 的 glslc wrapper、检查系统依赖/ICD 并清理过期的 whisper-rs-sys CMake 缓存（`VULKAN_SDK`/`GLSLC`/`CARGO_TARGET_DIR` 可覆盖，`--check` 只预检）。

### OpenVINO 编译缓存（默认开启）

- **默认路径**：`paths::default_openvino_cache_dir()` 返回 `$RL_OPENVINO_CACHE_DIR`（值 `off`/`none`/`0` 返回 `None`）或 `~/.cache/realtime-lyrics/openvino-cache`；SCNet 使用 `<root>/scnet`，wav2vec2 对齐使用 `<root>/align`（`default_scnet_cache_dir()`/`default_align_cache_dir()`）。`ScnetConfig::default()`/`Wav2Vec2AlignConfig::default()` 默认带上这些 `Some(dir)`；OpenVINO `CompiledModel` 通过 `core.set_property(device, CacheDir, dir)` 在 `compile_model` 前启用磁盘缓存，目录按需创建。
- **CLI/协议**：`--no-openvino-cache` 禁用两者（与 `--scnet-cache-dir`/`--align-cache-dir` 冲突）；`--scnet-cache-dir`/`--align-cache-dir` 分别覆盖；CLI 的 `lrc`/`serve` 共用 `SharedOpts` 因此同样生效；`doctor` 输出 `OpenVINO cache root` 与 JSON `openvino_cache.{root,scnet,align}`；`RL_OPENVINO_CACHE_DIR=off` 可在环境层彻底关闭（`default_*` 返回 `None`，library 默认也不写盘）。加载/复用日志带 `cache_dir=`。
- **实测**（`benchmarks/results/openvino_cache/summary.md`，清空缓存后连续两个独立进程、zh 参考模式含 SCNet + wav2vec2）：冷缓存 SCNet 1.86 s + wav2vec2 3.87 s = 5.73 s → 热缓存 1.06 s + 1.60 s = 2.66 s（省 3.07 s / 54%）；SCNet 缓存 151 MB，zh wav2vec2 缓存 1.2 GB（共 1.4 GB，54 文件）。缓存大小随语言/模型/设备增长，磁盘紧张可用 `--no-openvino-cache` 或 `RL_OPENVINO_CACHE_DIR=off`；缓存缺失会用当前 ONNX/OpenVINO 版本重新编译。

### 批处理与模型进程内复用

- **输入展开**（CLI `expand_inputs`/`plan_jobs`）：位置参数 1..N 个文件或目录；目录按扩展名（wav/flac/mp3/ogg/oga/opus/m4a/mp4/aac/aiff/aif）扫描直接子文件并排序，不递归；规范化路径去重；所有作业在加载模型前完成参考歌词解析、输出/JSON 路径计算和冲突/缺失校验（同名 stem 写同目录报错）。
- **输出契约**：单文件保持 `-o <file>` / `--json-out <file>` / `--lyrics <file>` / `--dry-run`；多文件或目录必须用 `--output-dir <dir>`（否则默认写各输入旁）、`--json-dir <dir>`、`--lyrics-dir <dir>`（`<stem>.lrc` 优先、再 `<stem>.txt`）；`--output-dir`/`--json-dir` 可与单文件共用。多文件时 `-o`/`--json-out`/`--dry-run`/`--lyrics` 直接报参数错误，避免语义歧义。
- **模型复用**：`run_lrc` 只调用一次 `build_pipeline`（创建一次 `ScnetOpenVinoSeparator`、`WhisperTranscriber`、`Wav2Vec2Aligner`），随后对每个 `LrcJob` 调用同一 `LyricsPipeline::generate_file[_with_reference_lyrics]`；pipeline 内部状态按调用独立（每次创建 whisper state、解码/分离新音频），wav2vec2 已按语言在 `Wav2Vec2Aligner` 内缓存（zh/en/ja 每种语言只编译一次），SCNet 复用同一 OpenVINO compiled model/infer request。
- **错误隔离与退出码**：批处理逐文件捕获错误并打印 `error: <input>: ...` 后继续后续文件；全部完成打印 `batch finished files=… workers=… succeeded=… failed=… errors=… empty=… elapsed_s=…`；有显式错误 exit 1，仅空歌词被拒（`--allow-empty` 未给）exit 3，否则 0。`--allow-empty`、`--quiet`、`--json-dir` 均按文件生效。
- **并发 worker（`--jobs N`，默认 1）**：`run_lrc` 用 `std::thread::scope` 启动 `min(jobs, files)` 个 worker，`AtomicUsize` 取任务索引，`Vec<Mutex<Option<Result<JobOutcome, String>>>>` 回收结果，主线程按输入顺序打印错误并汇总（保证确定性 exit code/日志顺序；`--jobs 0` 报错 `--jobs must be >= 1`）。所有 worker 共享同一 `Arc<LyricsPipeline>`；`WhisperTranscriber` 增 `run_lock` 串行化共享 context 上的解码（避免同 context 并发 state），wav2vec2 `LoadedModel.runtime` 与 SCNet `Runtime` 已有 Mutex 串行推理，SCNet DSP 只读共享；三个全局模型缓存都加 single-flight load 锁，防止并发首批请求重复编译大模型。阶段可跨任务重叠（例如一个 job 对齐时另一个分离/转写），但单进程单模型推理仍串行，所以 2 worker 收益明显、4 worker 受 GPU/模型串行限制无额外收益（实测 5 片段：1 worker 104.3 s、2 workers 75.5 s、4 workers 76.3 s，输出均与逐文件基线逐字段一致；并发错误隔离按输入顺序报告 exit 1）。`serve` 仍单线程顺序处理。
- **自动语言修复**：`WhisperTranscriber` 不再设置 whisper.cpp 的 `detect_language=true`（该标志是 detection-only，`whisper_full` 会直接返回 0 段）；改为 `language=None` 自然触发 auto-detect 后继续解码，并解析 `[_LANG_xx]` / `<|xx|>` 语言 token。批处理默认 `--language auto` 时每个文件的 ASR/对齐/简繁语言都独立正确。
- **实测**（`benchmarks/results/batch/summary.md`）：5 片段 GPU 批量与逐文件独立运行的 `document.lines` 逐字段一致；模型加载累计从独立进程的 15.77 s（5×SCNet + 5×whisper + 5×wav2vec2）降到 4.56 s（1×SCNet + 1×whisper + 3 种语言 wav2vec2），节省约 11.2 s；2 文件参考批量只加载 1 次 zh wav2vec2（1.61 s）；坏文件 + 好文件混合批次继续处理并 exit 1。

### 常驻 worker `serve` 与进程级模型缓存

- **进程缓存**（core）：
  - `WhisperTranscriber`：`CachedWhisper { context: Arc<WhisperContext>, runtime, dtw_active }` 存 `OnceLock<Mutex<HashMap<key, Arc<CachedWhisper>>>>`；key = 规范化模型路径 + dtw + dtw preset + requested device + gpu_device + 编译后端。命中直接 clone Arc（`load_s=0`，日志 `reused cached whisper.cpp model`）。注意 beam/threads/language/prompt 是每次 `FullParams`，不参与 key。
  - `Wav2Vec2Aligner`：全局 `HashMap<lang|onnx|device|cache_dir, Arc<LoadedModel>>`，不同 aligner 实例共享；`LoadedModel` 内 `Mutex<InferRuntime>` 串行推理。`clear_wav2vec2_model_cache()`。
  - `ScnetOpenVinoSeparator`：`RuntimeState { runtime: Mutex<Runtime>, dsp, device_name, load_s }` 改为 `Arc<RuntimeState>` 并缓存 `HashMap<model|device|cache, Arc<RuntimeState>>`；不同 separator/pipeline 实例共享同一 compiled model/InferRequest/DSP；`clear_scnet_model_cache()`。
  - `clear_model_caches()` 统一清空三个缓存；模型在进程生命周期内常驻，正是常驻服务所需。测试中不依赖真实模型加载，实际复用用 serve/批处理日志验证。
- **`serve` 协议**（CLI）：
  - 启动参数复用 `SharedOpts`（由 `LrcArgs`/`ServeArgs` flatten 共享：模型/KV/quality/render 选项全部一致），`ServeArgs` 额外有 `--output-dir/--json-dir`（请求默认目录）。启动时校验参数并**预加载默认 pipeline**（默认 ASR；启动带 `--lyrics`/`--lyrics-dir` 则为 reference），日志 `serve pipeline ready` + `serve ready`。
  - stdin 逐行 JSON 请求：`id`（任意 JSON，回显）、`input`（普通请求必填）、`lyrics`（可选，显式参考文件，切换 reference 模式）、`output`、`json_out`、`write`（默认 true；false 只返回不写 LRC）、`title/artist/album/by`、`shutdown`。stdout 每行一个 JSON 响应：成功 `{id, ok:true, input, output, json_out, lrc, document, stats, render}`；失败 `{id, ok:false, input?, error}`；`shutdown:true` 回复 `{id, ok:true, shutdown:true}` 后退出；EOF 正常退出。
  - ASR/reference pipeline 分槽懒建（`asr_pipeline`/`reference_pipeline`），都会经 `build_pipeline` 新建组件，但底层模型用上面全局缓存复用；日志会显示 `reused cached SCNet core` / `reused cached wav2vec2 ...`。每请求独立 state，模型常驻于进程。
  - 错误不终止 worker：缺文件、无效请求、空歌词都返回 `ok:false` 错误对象并继续下一条；输出目录在启动时创建；请求路径相对服务进程 cwd；不支持并发（单线程顺序处理），stdin/stdout 纯 JSONL，无日志混入（日志走 stderr）。
  - 实测（`benchmarks/results/serve/summary.md`）：一次进程发送 5 条（r1/r2 ASR + r3 参考 + bad + shutdown）：SCNet/whisper 启动各加载一次（1.60 s/0.30 s），zh wav2vec2 首次 1.63 s；r2 复用 wav2vec2（日志 `reused cached ...`），r3 懒建 reference pipeline 复用 SCNet + wav2vec2；r2 对齐耗时 4.54 s（r1 6.07 s）；bad 返回 `ok:false` 后进程继续并响应 shutdown；r1/r2 的 `document` 完全一致，r1 写 LRC+JSON，r2 写 LRC，r3 `write:false` 不写文件但返回 `lrc/document/stats`。

### 文本/行切分（简繁转换 / 标点恢复 / 增强 LRC / 拆行）

- **简繁转换**（`zh.rs`）：`ConversionTable` 从 `include_str!` 的 OpenCC `TSPhrases/TSCharacters`（t2s）与 `STPhrases/STCharacters`（s2t）构建；词组表按首字分桶且按 key 字符数降序，扫描时优先最长词组、否则查单字表；词典 value 有多个空格分隔候选时取第一个（与 OpenCC 默认一致）。所有词条保持字符数不变，因此 `convert_line_words` 可依据行文本中的字符偏移直接切分并替换每个 `TimedWord.text`，不改变词数/时间；`Auto` 规则为「zh ASR → t2s，参考模式 → 原样」，显式 `T2s/S2t` 对参考模式也生效。与 Python OpenCC 抽样 1384 条（含词典词组/单字/混合标点）双向 0 差异。
- **词组分组/拆行**（`line_builder.rs`）：`group_words_by_phrase` 在强句末标点（`。！？!?;；`，英文含 `.`）、相邻词时间间隙 `>= phrase_gap_s` 或当前文本达到 `phrase_max_chars` 时切组；达到字数上限时若末尾是单字虚词先移到下一组，避免行尾孤字。`split_lines_by_phrase` 把每组的首词时间/末词时间作为子行 `[start]`/`end`，文本用同一 `render_text`（CJK 保留 `space_before`、英文单空格），并保持子行起点单调。参考模式与 ASR 模式都走同一分组。
- **增强 LRC 渲染**（`lrc.rs`）：`LrcRenderOptions { style, phrase_gap_s, phrase_max_chars }`；`Standard` 保持原有 `[ts]text` 字节级输出；`Enhanced` 输出 `[ts]<w0>word0 <w1>word1`（英文空格分隔、CJK 无空格，标签取词/字起点）；`EnhancedGroup` 先按词组分组，再输出 `[ts]<g0>phrase0 <g1>phrase1`；无词时回退行文本。`write_lrc_atomic_with_options` 复用同一渲染 + 临时文件/fsync/rename 原子写。
- **标点恢复**（`punctuation.rs`）：可选 `--restore-punctuation`。用 `PauseMap::boundary_indices`（能量静音，不是字间发射间隙）找行内停顿，在前一词尾部追加 `，`/`,`；行尾无任何标点则追加 `。`/`.`；已有标点不重复追加，引号后标点也能识别；修改后重渲染行文本。默认关闭，属于启发式而非语义标点模型。
- **流水线顺序**（`finalize_lines`）：标点恢复 → 简繁转换 → 拆行 → 渲染；因此 `--split-lines` 的每个子行文本/词文本已同步转换并带标点（终末标点位于原基础行末尾；行内标点随其词进入对应子行）。`LineBuildOptions` 新增 `split_lines/phrase_gap_s/phrase_max_chars/restore_punctuation/punctuation_gap_s`，builder 校验参数有限且 ≥0（`phrase_max_chars >= 1`）。

### v2: wav2vec2 CTC forced alignment

- **ONNX 资产**：每个语言一个动态 shape ONNX：`input_values [1, N] f32 → logits [1, T, V] f32`；sidecar JSON 保存 vocab/blank_id/do_normalize。预处理与 transformers 一致：窗口整体零均值单位方差 `(x-mean)/sqrt(var+1e-7)`；`do_normalize=false` 时直传。`wav2vec2_*.onnx` 不随仓库分发。
- **分组**：按 `TimedWord.segment_index` 把词分到 Whisper segment；`Transcription` 没有 segment_index（自定义 transcriber）时按词中点落入的 segment 时间范围分组；没有任何可用 segment 时退化为「整段一个窗口」。每段用 `TimedWord` 重建文本（英文词间加空格；CJK 逐字拼接并保留 `space_before`），并记录每个词覆盖的字符区间。
- **窗口**：`start = first_word_dtw_start - 0.9 s`，并钳制为 `≤ first_word_dtw_start` 且 `≥ previous_word_dtw_end - 0.35 s`；`end = segment.end + 0.8 s`（均限制在音频时长内）。0.9 s 前导上下文避免 DTW 偏晚裁掉真实起音（如 ja「月」DTW 31.22 s、真实 ~30.6 s）；「不早于前词结束 −0.35 s」避免窗口吞进前词而把首词对齐错（如 en “here” 后的 “You're” 被对齐到 23.51 s；修复后 23.96 s，与 Python+CTC 一致）。
- **CTC Viterbi（`align/wav2vec2.rs`）**：
  - 字符清洗：英文空格映射为 `|`（词表有 `|` 时），zh/ja 跳过空白；词表外的标点/符号映射到 wildcard 列（每帧取非 blank 的最大 logit）；大小写统一小写；`blank_id` 来自 sidecar（不是 tokenizer `<pad>`）。
  - 逐帧计算 log-softmax 的 `blank` 与文本中出现的 token 的 log 概率（f64）；构建 `(T+1)×(L+1)` trellis，列 0 前向累加 blank、最后 L 行置 `+inf`；回溯时区分「该帧真正发射 token」与「停留在 token 上发射 blank」，前者决定 token 的实际发射段（起点/短终点）。
  - 字符起点 = token 发射首帧 × `window_duration / T` + 窗口起点；置信分 = WhisperX 式合并重复段（同一 token index 的连续 path 点，含 blank）的平均概率；每个词的起点/终点 = 词覆盖字符的 min start / max end，词置信分 = 字符平均。
  - 最终组装与 Python 版一致：词首用 CTC，做 `+0.01 s` 单调修正；词尾若原 Whisper 与下一词间隔 ≤0.15 s 则延伸到下一对齐词首，否则 `max(CTC 发射结束, 原结束 + 局部平移)` 并夹在下一词首前。段 `start_s/end_s` 同步为对齐后首/末词时间。
  - 单段对齐失败只跳过该段（告警），其他段照常对齐；若全部失败返回 `Alignment` 错误，由 `FallbackAligner` 回退整段 DTW（`--align auto`）或报错（`--align wav2vec2`）。
- **正确性**：Rust 对齐结果与 Python+CTC 基准（同 wav2vec2 模型、相同/相近文本）逐词差大多 ≤0.02 s；`cargo test` 内含 toy logits 的 CTC 时间/通配符/无空格语言测试、`FallbackAligner` 测试。
- **模型加载**：wav2vec2 ONNX 用 OpenVINO CPU 编译加载（en 0.57 s / ja 0.54 s / zh 1.54–1.62 s），按语言缓存于 `Wav2Vec2Aligner` 内；CPU 推理每个片段 3.5–9 s（按片段文本/长度）。`--align-device gpu` 可切 GPU，但本机基准用 CPU（默认；对齐发生在 ASR 之后，CPU 很快且不占 GPU）。
- **模型量化（`quantize_align_models.py` + `AlignQuantization`）**：
  - 离线脚本加载 `wav2vec2_<lang>.onnx`，用 `nncf.compress_weights(mode=INT8_ASYM)`（逐通道非对称权重 INT8、激活 fp32；data-free）保存 OpenVINO IR `wav2vec2_<lang>.int8.xml/.bin` + 元数据 copy `.int8.json`（含 `quantization`/`source_onnx`/`quantization_mode`）；临时文件写完再原子 rename，已存在且匹配则跳过。
  - `Wav2Vec2Aligner::model_for` 解析顺序：显式 `model_path`（`.xml` 时自动传同 stem `.bin` 给 `read_model_from_file`；`.int8.xml` 缺 `.int8.json` 时回退基础 `.json`）→ 否则在 `model_dir` 按 `quantization`：`Auto`/`Int8` 若 `.int8.xml` + `.bin` + sidecar 都存在用 int8 否则 `Auto` 回退 `.onnx`（`Int8` 缺失报错），`Fp32` 强制 `.onnx`。缓存 key 包含最终模型路径/设备/缓存目录，日志打印 `model_path` 与 `quantization=int8_weights|fp32`。
  - 为什么不做激活量化：完整 NNCF PTQ 在 en wav2vec2 上虽 2.2–3.5× 快，但 `blank` 帧比例 0.735→0.997、argmax 一致率仅 0.73，会破坏对齐；INT8 权重量化 argmax 0.978、blank 比例基本一致，对齐 1.4–1.8×。FP16 权重 CPU 无提速，INT4 质量/速度不稳，均未采用。
  - 实测（`benchmarks/results/align_quantization/summary.md`）：参考模式预分离人声热缓存 align en 4.15→2.84 s（1.46×）、zh 8.62→5.55 s（1.55×）、ja 5.41→3.27 s（1.66×）；冷缓存首跑含加载/编译 1.3–2.0×；模型加载热缓存 zh 1.27→0.30 s；端到端 3 片段 SCNet+参考 align 1.37/1.50/1.79×，总计 10.94→9.99 / 14.77→11.77 / 14.50→12.03 s，行文本/行首与 fp32 及已提交结果一致；en ASR GPU 模式 align 4.35→2.73 s（1.59×），8 行/69 词时间一致；`--align-quantized int8` 缺失报错 exit 1，GPU 对齐设备也可加载 int8 IR。

### v3: 参考歌词模式（`--lyrics`）

- **解析**（`reference.rs`）：纯文本每非空行一句；LRC 行剥离多个前导 `[mm:ss(.xxx)]` 时间戳（按首个/每个时间戳展开排序，保留同时间原顺序）和增强 `<mm:ss.xx>` 词标签，跳过 `[ti:]/[ar:]/[al:]/[au:]/[by:]/[re:]/[ve:]/[length:]/[offset:]/[id:]/[la:]/[kana:]/[words:]/[lang:]/[tool:]/[encoding:]/...` 元数据行；UTF-8（含 BOM）、UTF-16 BOM，非法 UTF-8 回退 GB18030（中文旧 LRC 常见）。
- **参考文本布局**（`build_reference_units`）：按语言决定 token 单位——非 CJK 按空白拆词（词间在 CTC 文本中用单个空格，映射为 `|`）；zh/ja 逐非空白字符（保留 `space_before` 供输出行还原空格；CTC 文本直接拼接、空格被 `build_clean_tokens` 跳过）。每个单位记录所属行号与在整段对齐字符串中的字符区间；所有行拼成**一个**对齐文本，行号即 `segment_index`。
- **分块 logits + 全局 CTC**：
  - 不再需要 Whisper 的估计时间：wav2vec2 按 20 s 核心块（`REFERENCE_CHUNK_CORE_FRAMES = 1000` 帧，20 ms/帧 = 320 样本）切分整首歌，每块两侧额外送 3 s 上下文（150 帧）再丢弃，只保留核心帧；全局音频只做一次零均值/单位方差统计（与 transformers `Wav2Vec2FeatureExtractor` 一致），避免块边界统计跳变。
  - 每块 `with_logits` 拿到 `[1, frames, vocab]` 后只保留核心帧并压成 blank/文本 token 的 f64 log-prob（wildcard 处理同 v2）；帧时间映射到全局 20 ms 网格（`frame_index * 0.02 s`，连续拼接）。
  - 对整首歌参考文本做**一次** `viterbi_token_spans`：`(frames+1) × (tokens+1)` trellis，回溯记录发射帧；重复副歌/重复字按文本顺序唯一确定，不需要逐行猜窗口。
  - 字符对齐时间 → 每个单位（min start / max end、平均置信分）→ 每行 segment（首词 start / 末词 end）；词首做 `+0.01 s` 单调修正，词尾至少 `start+0.01`；任何没有可对齐字符的单位用前一个词尾回退。
  - **长歌曲内存优化**：`CompactTokens` 把参考文本按唯一词表 token 去重（`columns` 映射每个字符 → 唯一列），每帧只存 `frames × unique_count` 个 f64 log-prob（英文重复字母约 30–50 列、CJK 歌词约数百唯一字符），而非 `frames × 字符数`；Viterbi 不再分配完整 `(frames+1)×(tokens+1)` f64 trellis，改为**两行滚动 DP（`O(tokens)` f64）+ 打包位回溯（`ceil(frames×tokens/8)` 字节）**，回溯/发射段/合并置信度与旧实现逐位一致（相同 tie-breaking：相等时按 blank/停留处理）。估算 4 分钟歌（约 12k 帧、600 token）：旧实现 token_logp + trellis ≈ 115 MB；新实现中文（~300 唯一字符）≈ 30 MB、英文（~40 唯一列）≈ 5 MB（含回溯位图约 0.9 MB），降低约 4×–20×；Viterbi 时间仍为 `O(帧数 × token 数)`。ASR 分段对齐与参考全局对齐共用该 Viterbi。
  - 等价性验证：改前/改后 en/zh 参考模式与 en ASR 模式的 `document.lines`（文字、行首/行尾、词置信度）逐字段完全一致；单测含唯一 token 列去重与 40 字符重复 token 的 compact Viterbi 测试。
  - 长歌曲实测（真实完整曲目，`benchmarks/results/long_song/summary.md`）：4m06s 中文完整歌 12292 帧 / 347 token / 73 唯一 token → compact 表约 **7.7 MB**（旧实现 68.3 MB，~8.9×）；3m20s 英文完整歌 10016 帧 / 1211 token / 28 唯一列 → 约 **3.8 MB**（旧实现 194.0 MB，~51×）；两首均 100% 行/字符对齐并成功落盘。
- **行组装**（`build_lines_from_segments` + pipeline `generate_*_with_reference_lyrics`）：每个参考行一个 segment，`build_lines_from_segments` 按 `segment_index` 取词、用与 ASR 相同的 `render_text` 渲染（CJK 保留 `space_before`、英文单空格）、应用 `offset_ms` 并保持行首单调；不再跑 `build_lines` 的停顿/行长切分。`LyricsPipelineBuilder` 的 transcriber 变为可选。
- **严格性/自动语言**：参考模式没有 Whisper DTW 原始时间可回退，所以 CLI 在 `--lyrics` 下把 `auto` 当严格 wav2vec2（模型缺失/文本字符多于帧数/无可用语言直接报错），`--align off` 提前报错；pipeline 在未配置语言时用 `detect_language_from_text`（假名→ja / 汉字→zh / 拉丁→en）。
- **参考 + ASR 补行（`--lyrics-hybrid`）**：
  - 流程：参考模式初始对齐 →（若有 `drop` 先过滤）→ 运行 ASR（与 ASR 模式同一 `Transcriber`，whisper DTW 词时间）→ 找参考缺失片段 → 合并行顺序 → 最终合并 `align_lyrics` 重对齐（1 次额外全局对齐）；若同时有 drop 且检测到漏行，合并对齐同时充当 drop 重对齐（总对齐遍数仍为 2）。
  - 词级 diff：参考词与 ASR 词按语言归一化成 token（非 CJK 为整词去标点小写字母数字；zh/ja 为逐字字母数字、忽略空白/标点）；Needleman-Wunsch（match 0 / substitution 1 / insertion 1 / deletion 1，回溯优先 substitution 而非删除+插入）找出 ASR **插入** token；ASR 在已有参考行上的替换（错字/近音）不算插入。连续且同一参考 token 位置的插入 ASR 词组成 run。
  - 过滤：run 总时长 `>= fill_min_duration_s (默认 0.50 s，--min-fill-duration)` 且逐词能量活跃比例 `>= min_energy (默认 0.15，--min-line-energy；0 禁用)`（`VocalActivity` 20 ms/10 ms 帧、峰值 5% 阈值）；过滤后 runs 用 `build_lines`（同一 `PauseMap`/标点/行长参数，`offset_ms=0`）生成补行。阈值从 0.10 提到 0.15 用于减少短/低能量幻觉漏补。
  - 顺序合并：每个补行记录插入发生前已消费的参考 token 数 `ref_pos`；参考行按行首 token 位置、补行按 `ref_pos` 排序（同位置补行排在参考行前）。**不用初始参考时间排序**：参考漏行时初始对齐可能把相邻参考行拉长跨过漏句（例如 en 漏掉一行时相邻行初对齐 18.10–23.84 覆盖漏句 19.06–21.48），按时间排序会错序；按 token 位置则正确把补行插在它前面。
  - 合并后的全部行文本（参考行保持原文 + ASR 补行文本）再调 `align_lyrics` 做一次全局 wav2vec2 对齐；这是补行的最终时间来源，也恢复被漏行挤占的参考行时间。合并对齐失败直接返回 `Alignment` 错误；无补行时不跑这一步。
  - **补行复检（误报抑制）**：合并对齐后只对补行（`merged_lines` 标注 `fill_index`）用同一 `VocalActivity` + `evaluate_line` 复检：补行置信度 `< min_confidence` 或能量 `< min_energy` 即标记拒绝并打 `WARN rejecting low-confidence ASR fill line …`；全部/部分拒绝时用剩余补行重新合并对齐（每轮至少删一行，最多 4 轮；全部拒绝则回退 `filtered_reference` 并保留纯参考输出）。`stats.rejected_fill_lines` 记录拒绝数；`--low-confidence-lines off` 或阈值均为 0 时跳过复检。补行置信度来自其合并后的 CTC 对齐；被 ASR 严重错识/落在无歌词片段上的假补行通常置信度低而被拒。
- **低置信行检查**（`quality.rs`）：
  - 行置信度 = 该行词置信度的算术平均（词置信度来自对齐器对字符 CTC 发射段合并概率的平均；缺失置信度的词忽略，整行无置信度则该项中性）。
  - 行能量 = 该行各词 `[start_s, end_s]` 的活跃帧占比按词时长加权平均。`VocalActivity` 用与 `PauseMap` 相同的 20 ms 帧/10 ms hop 计算 RMS，以全曲峰值 5% 为活跃阈值；逐词（而非整行跨度）衡量，避免参考行内合法长停顿被判低能量。
  - **自适应阈值**：`measure_line` 先量出每行原始 `LineMetrics { confidence, energy }`；`ReferenceQualityConfig::effective_thresholds` 在测得 ≥3 行时计算 75 分位（排序后位置 `0.75*(n-1)` 线性插值），令 `effective_conf = min(min_confidence, p75_conf * relative_confidence)`、`effective_energy = min(min_energy, p75_energy * relative_energy)`（默认 0.5 / 0.25；相应相对系数为 0 则不改）。下调时打印 INFO `calibrated reference line quality thresholds from track distribution`；校准后的阈值继续用于 ASR 补行候选能量门槛和补行复检。低尺度曲目（真实行置信 0.22–0.26）默认绝对阈值 0.35 会全标，校准时 p75 = 0.2425×0.5 = 0.12125，只标出 0.08 的异常行；≥3 行才校准（1–2 行仍用绝对阈值）。多数异常场景 [0.05,0.10,0.15,0.90] 若用中位数会被拉到 0.125×0.5=0.0625 而漏掉 0.10/0.15，改用 p75=0.3375×0.5=0.16875 仍能标出全部三条假行，同时保留高置信真实行。
  - 任一指标低于有效阈值即 `flagged()`：默认 `min_confidence=0.35`、`min_energy=0.15`；`warn` 打印 WARN 保留，`drop` 过滤 segment、取剩余原始参考行再调用一次 `align_lyrics` 重对齐（无剩余行时跳过；第二遍失败则落回过滤第一遍结果并告警），`off` 跳过；检查在应用 `offset_ms` 之前基于原始对齐时间进行；第二遍耗时计入 `align_s`，无剔除时没有额外开销。
  - 实测（本地片段真实行）：行置信度 en 0.737–0.887 / zh 0.879–0.954 / ja 0.737–0.969；逐词能量 en 0.97–1.00 / zh 0.94–1.00 / ja 0.60–0.90。在 en 参考歌词中插入两条未唱行时，这两条被强制对齐后平均置信度仅 0.143 / 0.188（能量 0.87/1.00，因挤占了真实人声帧），默认阈值下均被标记；其余真实行最低 0.695。`warn` 输出 11 行并告警；`drop` 删除 2 行并重对齐剩余 9 行，输出 9 行 / 67 词，**每行文字、行首、行尾均与干净 9 行参考直接对齐的结果完全一致**（对齐跑了两遍：初遍 3.25 s + 重对齐 3.13 s）。
- **与全曲单窗 Python 探针对比**（参考歌词、整段音频一次前向，无分块）：en/zh 行首差 ≤0.02 s；ja 7 行中 4 行差 ≤0.03 s、2 行 -0.04 s，某单字 30.58 vs 30.83（-0.25 s，分块自注意力上下文比整曲短；与 v2 按段对齐的 30.60 一致），另一行 21.26 vs 21.29（-0.03 s）。说明分块 20 s + 3 s 上下文在本地样本上足够稳定。

## 实测（v2 ASR 模式，5 个本地片段）

环境：CachyOS，Intel Core Ultra 7 155H，Intel Arc iGPU（OpenVINO GPU 用于 SCNet），30 GB RAM，无 CUDA；Rust 1.102 nightly；`lyrics-lrc-rs 0.2.0`（v2 历史基准；v3 仅新增 `--lyrics` 参考模式，ASR 模式代码未变）；whisper.cpp `ggml-large-v3-turbo-q5_0.bin`（beam 5，DTW，8 线程）；wav2vec2 对齐 OpenVINO CPU。最终产物与逐项数据见 `benchmarks/results/`（LRC/JSON）与 `benchmarks/results/summary.md`。

| case | 语言 | 时长 | 分离 (GPU) | 转写 (8 线程) | CTC 对齐（含加载） | 总计 | 行数 | 词/字 | WER/CER | Python+CTC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `en_top_of_the_world_40s` | en | 40.0 s | 7.1 s | 31.4 s | 4.8 s | 43.3 s | 8 | 68 词 | 0.041 | 0.027 |
| `zh_shuohao_bukuai_25_57` | zh | 32.5 s | 5.5 s | 29.6 s | 9.7 s | 44.8 s | 5 | 87 字 | 0.081 | 0.081 |
| `zh_dengni_xiake_12_46` | zh | 34.6 s | 6.0 s | 29.6 s | 9.0 s | 44.6 s | 5 | 60 字 | 0.150 | 0.167 |
| `zh_buai_wo_jiu_la_dao_9_31` | zh | 22.5 s | 4.0 s | 14.8 s | 6.7 s | 25.5 s | 4 | 32 字 | 0.094 | 0.094 |
| `ja_nirinsou_0_48` | ja | 48.5 s | 8.2 s | 29.2 s | 4.8 s | 42.3 s | 7 | 77 字 | 0.191 | 0.176 |
| **macro** | | | **0.16× 实时** | **0.76× 实时** | | | | | **0.111** | **0.109** |

- 文本准确度与 Python+CTC 版相当（macro 0.111 vs 0.109）；v2 对齐不改变文本，只修正时间戳。
- 对齐效果（LRC 行首 / 词首，秒；`v1 DTW` 为未对齐旧输出，`Python+CTC` 为 Python 基准）：
  - en：0.62/5.97/9.88/14.05/19.24/24.31/29.24/35.08 → **0.52/5.73/9.41/13.87/19.06/23.96/29.16/34.81**（Python 0.54/5.74/9.40/13.89/19.06/23.96/29.18/34.83）。
  - zh_shuohao：1.76/7.96/14.24/20.58/26.90 → **1.50/7.80/14.12/20.46/26.80**（Python 1.50/7.80/14.13/20.46/26.81）。
  - zh_buai：2.30/6.52/13.52/17.68 → **2.16/6.37/13.34/17.54**（Python 2.17/6.38/13.33/17.55）。
  - ja：1.14/5.90/10.82/21.50/31.22/38.66/43.68 → **0.80/5.59/10.56/21.27/30.60/38.44/43.17**（Python 0.80/5.59/10.46/21.27/30.58/38.45/43.16）。
  - zh_dengni 词锚点（你/为/高/没/我）：3.72/11.04/16.72/23.74/28.82 → **3.54/10.84/16.57/23.66/28.50**（Python 3.54/10.85/16.57/23.66/28.50）。
- 对齐覆盖：5 片段全部 `failed_groups=0`，en 68/68 词，zh 87/87、60/60、32/32 字，ja 77/77 字（CJK 空格不计入对齐字符）。
- 性能：总耗时约 25–45 s/片段（22.5–48.5 s 音频），SCNet GPU 约 0.16× 实时，whisper.cpp CPU 约 0.76× 实时，wav2vec2 对齐 3.5–9 s（zh 最大模型最久）。无并发干扰时数据稳定；负载高时耗时 ±20–30%。

### v3 参考歌词模式（`--lyrics`，`lyrics-lrc-rs` 0.3.0，3 个片段）

参考歌词 `benchmarks/refs/<case>.txt`（一行一句，保留原 LRC 分行）；产物与对比明细见 `benchmarks/results/reference/`。SCNet OpenVINO GPU + wav2vec2 OpenVINO CPU，**不加载 whisper.cpp**：

| case | 语言 | 时长 | 参考行/LRC 行 | 词/字 | 分离 | CTC 全局对齐（含加载） | 转写 | 总计 | 对齐推理 | 对齐 vs 全曲 Python 探针 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `en_top_of_the_world_40s` | en | 40.0 s | 9 / 9 | 67 词 | 6.98 s | 3.29 s | 0 | **10.29 s** | 2.66 s | 9 行全部差 ≤0.02 s |
| `zh_shuohao_bukuai_25_57` | zh | 32.5 s | 5 / 5 | 87 字 | 5.67 s | 8.81 s | 0 | **14.51 s** | 7.05 s | 5 行全部差 ≤0.02 s |
| `ja_nirinsou_0_48` | ja | 48.5 s | 7 / 7 | 75 字 | 8.44 s | 3.46 s | 0 | **11.94 s** | 2.89 s | 6 行差 ≤0.04 s；「月」-0.25 s |

> 以上三次为无并发负载测量；机器有其他负载时耗时会上浮（例如一次带后台应用的复测为 11.3 / 19.5 / 13.8 s），相对关系不变。3 个真实片段默认质量检查均 0 告警（`low_confidence_lines=0, dropped_lines=0`）。

- 相对 v2 ASR 模式（43.29 / 44.80 / 42.26 s）端到端快约 3–4 倍（跳过 whisper.cpp）；参考歌词文字原样保留，消除了 ASR 错字（具体样本歌词不在此公开；公开文档只保留统计），且英文参考 9 行全部保留（v2 ASR 输出 8 行）。
- 行首逐项：en `0.52/3.52/9.40/13.88/19.06/21.62/24.12/29.18/34.62`（Python 探针 `0.52/3.52/9.38/13.89/19.07/21.63/24.13/29.19/34.64`）；zh `1.50/7.80/14.12/20.46/26.80`（Python `1.50/7.80/14.13/20.47/26.82`）；ja `0.80/5.58/10.46/21.26/30.58/38.44/43.16`（Python `0.82/5.58/10.46/21.29/30.83/38.48/43.20`）。
- 对齐模型加载（已缓存、OpenVINO CPU）：en ~0.57 s、zh ~1.6 s、ja ~0.54 s；字符覆盖 en 325/325、zh 87/87、ja 75/75。

### v3 长歌曲端到端验证（真实完整曲目）

本地音乐库两首完整 FLAC（与同目录本地 LRC；版权音频与完整歌词不入库，统计见 `benchmarks/results/long_song/summary.md`）：

| case | 语言 | 时长 | 参考/输出行 | 词/字 | token / 唯一 token | 帧数 | 分离 | 对齐（含加载） | 总计 | 峰值 RSS | 对齐 vs LRC（median / max） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 不爱我就拉倒（完整） | zh | 245.85 s | 49 / 49 | 347 字 | 347 / 73 | 12292 | 44.59 s | 87.79 s（推 86.18） | **132.65 s** | 4301 MB | 0.23 / 3.15 s |
| Cozy（完整） | en | 200.34 s | 40 / 40 | 235 词 | 1211 / 28 | 10016 | 36.18 s | 24.63 s（推 24.08） | **61.06 s** | 2029 MB | 0.074 / 2.42 s |

- 两首均 100% 行/字符对齐、行首单调、`low_confidence_lines=0`、`dropped_lines=0`；zh 从 GB18030 LRC 读取参考（去 metadata/credit 行），en 从 UTF-8 BOM 双语 LRC 过滤中文翻译行；分块 13 块/8 块无边界错位。
- 对齐质量：zh 42/49 行在 LRC ±0.5 s、46/49 在 ±1 s；en 35/40 在 ±0.5 s、38/40 在 ±1 s。偏差 >1 s 来自全局 CTC 在长音/停顿处把个别首字放到前句尾或末字拉长（zh 一行首字 97.56 s 而后续 5 字 100.86–102.94 s，仍置信 0.959 未被质量过滤；en 2 行因 LRC 滚动时间或长音）；属已知边界，后续可加行内时间跳变/起音能量校正。
- 对齐耗时：zh ~0.35× 实时（1.3 GB 中文模型 CPU）、en ~0.12× 实时；峰值 RSS 主要由 SCNet/OpenVINO + 模型 + 整首音频缓冲占（zh 4.3 GB / en 2.0 GB），Viterbi compact 表仅 7.7 / 3.8 MB。
- 对齐完成日志新增 `unique_tokens` 字段便于核对 compact 表规模；`token_logp` 公式内存实测与旧实现对比见上。

### v3 whisper.cpp Vulkan GPU 实测（5 片段）

构建 `cargo build --release -p realtime-lyrics-cli --features vulkan`（默认 CPU 对照见上文 v2 表）；产物与逐项数据见 `benchmarks/results/gpu_vulkan/`（JSON 含 `transcriber_backend="vulkan:0 Intel(R) Arc(tm) Graphics (MTL)"`）：

| case | 语言 | 时长 | GPU 转写 | CPU 转写 | 加速 | GPU 总计 | CPU 总计 | GPU WER/CER | CPU WER/CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `en_top_of_the_world_40s` | en | 40.0 s | 5.71 s | 31.39 s | 5.5× | 16.31 s | 43.29 s | 0.0411 | 0.0411 |
| `zh_shuohao_bukuai_25_57` | zh | 32.5 s | 5.81 s | 29.56 s | 5.1× | 19.15 s | 44.80 s | 0.0805 | 0.0805 |
| `zh_dengni_xiake_12_46` | zh | 34.6 s | 5.88 s | 29.59 s | 5.0× | 20.51 s | 44.63 s | 0.1333 | 0.1500 |
| `zh_buai_wo_jiu_la_dao_9_31` | zh | 22.5 s | 2.44 s | 14.82 s | 6.1× | 11.91 s | 25.54 s | 0.0938 | 0.0938 |
| `ja_nirinsou_0_48` | ja | 48.5 s | 5.57 s | 29.21 s | 5.2× | 18.66 s | 42.26 s | 0.2059 | 0.1912 |
| **macro** | | | **25.41 s 合计** | **134.57 s 合计** | **5.3×** | **86.54 s 合计** | **200.52 s 合计** | **0.1109** | **0.1113** |

- GPU 转写 0.11–0.18× 实时（CPU 0.62–0.78×）；首次 GPU 推理（构建后第一次）转写 8.58 s（3.4×），后续稳定约 5.7 s（含 Vulkan 管线/GPU 预热）。
- 文本/时间：macro 基本持平；英文 1 处功能词/行边界差异（WER 仍 0.0411）、中文若干同音/近形字差异（GPU 略好）、日文若干近形字与末尾省略号差异（GPU 略差）；同文本行首差 ≤0.01 s。对齐仍用 OpenVINO CPU wav2vec2。
- 设备选择验证：`auto` 自动选 Vulkan（JSON backend 字段）、`cpu` 强制 CPU（29.28 s，文本与 v2 基准一致）、CPU-only 构建 `gpu` 报错 exit 1、`--whisper-gpu-device 5` 越界报错 exit 1；`doctor` 列出 `Intel(R) Arc(tm) Graphics (MTL)` 显存约 free 17.9 GB / total 24.8 GB。

### v3 OpenVINO 编译缓存实测

见 `benchmarks/results/openvino_cache/summary.md`：默认 `~/.cache/realtime-lyrics/openvino-cache/{scnet,align}`；清空后连续两个独立进程（zh 参考模式，SCNet GPU + wav2vec2 CPU）：

| 进程 | SCNet 加载 | wav2vec2 zh 加载 | 加载合计 |
|---|---:|---:|---:|
| 冷缓存首次 | 1.86 s | 3.87 s | **5.73 s** |
| 热缓存第二次 | 1.06 s | 1.60 s | **2.66 s** |

- 编译加载时间省 3.07 s（约 54%）：SCNet -43%，zh wav2vec2 -59%。
- 缓存体积：SCNet 约 151 MB、zh wav2vec2 约 1.2 GB（总 1.4 GB，54 文件）；可用 `--no-openvino-cache` / `RL_OPENVINO_CACHE_DIR=off` 禁用，`--scnet-cache-dir` / `--align-cache-dir` 自定义目录；`doctor` 显示缓存根目录。

### v3 对齐模型 INT8 权重量化实测

见 `benchmarks/results/align_quantization/summary.md`：`rust/scripts/quantize_align_models.py` 生成 OpenVINO IR INT8 权重（en 378→95 MB、zh 1.28 GB→321 MB、ja 387→97 MB，均约 4× 缩小）；默认 `--align-quantized auto` 自动优先加载。参考模式预分离人声/热缓存中位对齐：en 4.15→2.84 s（1.46×）、zh 8.62→5.55 s（1.55×）、ja 5.41→3.27 s（1.66×），热加载 0.43→0.18 / 1.27→0.30 / 0.43→0.18 s；端到端 3 片段 SCNet+参考 align en 3.57→2.61 s / zh 8.78→5.84 s / ja 5.59→3.13 s，总计 10.94→9.99 / 14.77→11.77 / 14.50→12.03 s，文档行文本与行首与 fp32 及已提交参考结果完全一致（词起点最大差 0.02 s）；en GPU ASR 模式 align 4.35→2.73 s（1.59×），8 行/69 词时间一致。完整 INT8 PTQ（激活量化）2–3× 快但 blank 帧 0.735→0.997、argmax 0.73，会破坏对齐，未采用；FP16 CPU 无提速，INT4 不采用。

### v3 常驻 worker `serve` 与模型缓存实测

见 `benchmarks/results/serve/summary.md`：单进程 `serve --whisper-device gpu` 收到 5 条 JSONL（2 次同文件 ASR、1 次参考模式、1 次坏输入、shutdown），全部正确处理并 exit 0。SCNet/whisper 启动各加载 1 次（1.60/0.30 s），zh wav2vec2 首次 1.63 s；第二次 ASR 日志 `reused cached wav2vec2`，参考模式懒建 reference pipeline 时 `reused cached SCNet core` 并复用 wav2vec2；r1/r2 ASR `document` 完全一致，r1→r2 对齐耗时 6.07→4.54 s；坏请求返回 `ok:false` 不中断；`write:false` 不落盘但返回 `lrc/document/stats`。

### v3 批处理与模型复用实测

完整记录见 `benchmarks/results/batch/summary.md`：

- 5 片段目录批量（GPU Vulkan，`--language auto --output-dir --json-dir`）：5/5 成功，`document.lines` 与逐文件 GPU 结果（`benchmarks/results/gpu_vulkan/`）逐字段一致；模型加载累计 **15.77 s → 4.56 s**（SCNet 5→1 次、whisper 5→1 次、wav2vec2 5→3 次按语言缓存），约省 11.2 s；自动语言逐文件正确（en/ja/zh）。
- 2 文件参考歌词批量（`--lyrics-dir` + `--no-separate`）：2/2 成功，zh wav2vec2 只加载 1 次（1.61 s），两个 LRC 正常写盘。
- 错误隔离：目录含 1 个坏音频 + 1 个静音 WAV → 坏文件报错并继续，其他文件落盘；`batch finished files=2 succeeded=1 failed=1 errors=1 empty=0`、exit 1。
- 并发：`--jobs N`（默认 1）；同一 5 片段热缓存目录 `--jobs 1` 104.32 s / `--jobs 2` 75.54 s（1.38×）/ `--jobs 4` 76.29 s（无额外收益，受单进程 SCNet GPU、whisper context、同语言 wav2vec2 推理串行限制）；三档 5/5 `document` 均与逐文件 GPU 基线逐字段一致；并发坏文件 + 好文件混合仍按输入顺序报错、好文件落盘、exit 1。
- 限制：`serve` 仍单线程顺序处理；批处理目录不递归；同名 stem 写同一输出目录会在加载模型前报错；跨 CLI 调用仍重新加载模型（同进程复用）；4+ worker 无额外加速，建议 `--jobs 2`。

### v3 参考 + ASR 混合实测（en 参考漏 1 行）

参考文件 `benchmarks/refs/en_top_of_the_world_40s_missing_line.txt`（从 `en_top_of_the_world_40s.txt` 去掉第 5 行，共 8 行；内部基准歌词不随公开源码发布）；产物见 `benchmarks/results/reference/en_top_of_the_world_40s_missing_line.hybrid.{lrc,json}`。

- 纯参考模式（无 hybrid）：输出 8 行；缺少参考中本应存在的一行，且相邻行被初始对齐到错误时间（18.10 s，正常 21.62 s），说明漏行还会拉偏邻行时间。
- `--lyrics-hybrid`：ASR 识别出缺行（补行初时间 19.23–21.70，`adding missing line from ASR ...`（具体歌词不公开））→ `re-aligning combined reference + ASR lines lines=9 filled=1 attempt=1` → 合并 9 行重对齐（3.25 s；初遍 3.14 s）并通过补行复检 → 输出 **9 行 / 67 词**，文字与行首（`0.52/3.52/9.40/13.88/19.06/21.62/24.12/29.18/34.62`）与干净 9 行参考直接对齐结果一致；`stats.filled_lines=1`、`rejected_fill_lines=0`、`transcriber="whisper.cpp"`、`transcribe_s=30.17`、`align_s=6.92`（两遍对齐）、`total_s≈44.4 s`（由 ASR 转写主导）。
- 正常参考（不缺行）在单元测试中验证 `filled_lines=0`、不调用合并对齐第二遍。完整参考开 hybrid 仍会跑 ASR（开销约等于 ASR 转写）；ASR 在行尾多出的短碎片（如 en “Is the” 0.33 s / ja “忘れ” 0.18 s）会被 ≥0.5 s 时长阈值滤掉。
- **完整参考 3 片段 hybrid 误报统计**（`--lyrics-hybrid` + 原始完整参考，产物 `benchmarks/results/reference/<case>.hybrid-full.{lrc,json}`）：en/zh_shuohao/ja 均 `filled_lines=0, rejected_fill_lines=0, low_confidence_lines=0, dropped_lines=0`；输出 `document.lines` 与纯参考模式**逐字段完全一致**；耗时 en 42.49 s（ASR 30.09 + 对齐 3.90）、zh 45.92 s（28.17 + 11.75）、ja 42.27 s（28.34 + 4.91），混合模式不产生误补行但需付 ASR 成本。
- **自适应校准验证**：单测构造 4 行低尺度曲目（行置信 0.24/0.26/0.25/0.05，能量均活跃）：默认绝对阈值 0.35 会标 4 行；校准后（p75=0.2525×0.5=0.12625）只标 1 行（0.05），`warn` 保留 4 行/告警 1 行、`drop` 删 1 行后重对齐 3 行；把相对系数设为 0 则恢复标 4 行；多数假行场景 [0.05,0.10,0.15,0.90] 用 p75 阈值 0.16875 仍标出 3 条假行（避免中位数被拉低而漏检）。

## 测试与检查

```bash
cd ~/projects/realtime-lyrics/rust
cargo test --workspace          # 77 个单元测试（core 73 + CLI 4）+ 1 个 doctest（Vulkan feature 下同为 77）
cargo clippy --workspace --all-targets
cargo fmt --all -- --check
```

覆盖：LRC 时间格式化/渲染/原子写/权限、SCNet STFT/ISTFT 恒等与反射填充、重采样时长/对齐相关、行切分与 PauseMap、whisper UTF-8 跨 token 重组/词切分/DTW preset、CTC toy logits（时间/通配符/无空格）、FallbackAligner 回退、管线组件注入、参考歌词文件解析（纯文本/LRC 元数据/多时间戳/增强标签/GB18030）、参考单位切分（英文词/CJK 逐字与 `space_before`）、语言自动检测、参考模式管线（保持参考行、偏移、跳过 transcriber、`align_lyrics` 默认不支持）、质量检查（静音/音调活跃比例、CTC 置信度/能量阈值、warn 保留、drop 删除并重映射 segment、drop 后二次对齐成功/失败回退、阈值校验）、参考 + ASR 混合（漏行插入并重对齐、短片段忽略、低能量候选忽略、补行复检拒绝低置信补行（全部拒绝回退/部分拒绝保留其余并再次对齐）、参考行时间被拉长时仍按词序插入、CJK 逐字插入位置、纯参考不调用 transcriber、启用混合必须有 transcriber）、fill_min_duration 阈值校验、自适应阈值校准（高/低尺度 75 分位、多数假行不被中位数带偏、异常行检出、<3 行不校准、相对系数 0 禁用）与低尺度曲目管线集成（warn 仅标异常行、drop 只删异常行并重对齐、关闭校准恢复绝对阈值）、参考行全部被 drop 时 hybrid 用 ASR 补回全部行并合并对齐、compact 唯一 token 列去重与重复 token Viterbi 行为、简繁转换（模式解析、OpenCC t2s/s2t 样例、逐词切片）、词组分组（停顿/标点/字数/虚词后移）、拆行子行时间、标准/增强/词组增强渲染与原子写、ASR 中文 auto t2s 与 off 保留、参考模式显式 t2s/s2t、拆行接入 ASR/参考模式、标点恢复（合成静音停顿、CJK/英文、已有标点不重复）、builder 对 phrase/punctuation 参数校验、whisper 设备解析/后端元数据/system info、whisper 自动语言 token 解析、CLI 批处理作业规划（目录展开/排序/参考匹配/输出与 JSON 路径、冲突/缺失参考/多文件参数校验）、serve 参数 flatten 与 JSON 请求解析（含 shutdown 无 input）、OpenVINO 缓存参数解析/冲突校验。

端到端复现（需要模型资产 + OpenVINO 运行时已准备）：

```bash
for spec in "en_top_of_the_world_40s:en" "zh_shuohao_bukuai_25_57:zh" "zh_dengni_xiake_12_46:zh" "zh_buai_wo_jiu_la_dao_9_31:zh" "ja_nirinsou_0_48:ja"; do
  cid=${spec%%:*}; lang=${spec##*:}
  ./target/release/lyrics-lrc-rs lrc ../benchmarks/clips/$cid.wav --language $lang \
    -o benchmarks/results/$cid.lrc --json-out benchmarks/results/$cid.json
done
```

验证过的边界行为：

- ASR 模式：`--align auto` + 缺失/不存在的对齐模型 → warning 并回退 DTW，exit 0（3 s 测试音频 + `/tmp/.../does-not-exist.onnx` 验证）；`--align wav2vec2` 同条件 → exit 1。
- 参考歌词模式：`--lyrics ... --align off` → exit 1 且不写文件；`--lyrics ... --align auto` + 缺失模型 → exit 1（不回退，报缺失 ONNX 路径）；LRC 输入（含 `[length:]` 头与旧时间戳）忽略时间戳重算成功；省略 `--language` 时自动识别语言并成功。
- 质量检查：en 参考歌词插入 2 条未唱行的 11 行文件，默认 `warn` 告警 2 行并保留 11 行 / 84 词；`--low-confidence-lines drop` 告警、删除 2 行并重对齐剩余 9 行，输出 9 行 / 67 词且每行文字/行首/行尾与干净 9 行参考直接对齐结果完全一致；`--low-confidence-lines bogus` → exit 1 参数错误；负阈值由 clap 参数解析拒绝（用 `--min-line-confidence=-1` 则会由 builder 返回配置错误）。
- 参考 + ASR 混合：`--lyrics-hybrid` 无 `--lyrics`/`--lyrics-dir` → 参数错误 exit 1；en 漏 1 行参考 → 自动补行 1 行并重对齐，9 行结果与干净 9 行参考一致，`rejected_fill_lines=0`；完整参考 3 片段 hybrid 均 `filled_lines=0/rejected_fill_lines=0`；`--min-fill-duration`/`--min-line-confidence`/`--min-line-energy`/`--relative-line-confidence`/`--relative-line-energy` 可调，非法负值由参数解析或 builder 校验拒绝。
- 3 s FLAC 48 kHz / MP3 测试输入可解码落盘；`--dry-run` 只输出 LRC 到 stdout；`--allow-empty` 写 header-only LRC；`doctor --json` 列出对齐模型就绪状态。

## 已知限制（v3）

- **ASR 模式**仍可能出现同音/近形错字（具体文本取决于音频）；对齐只对齐已有文本，不能修正错字/漏词。**参考歌词模式**跳过 ASR 可消除这些错字，但要求参考歌词文本与演唱一致；多出的未唱行/错句会被强制对齐到邻近帧：默认 `--low-confidence-lines warn` 逐行告警但保留，`drop` 可剔除并重对齐剩余行（阈值可调；自适应校准只在 ≥3 行时用 75 分位下调阈值、不会提高绝对阈值，多数假行不会拉低基线，但整首真实行置信度都极低或异常行也接近上四分位时仍可能误判，极短行/低音量行可能误报，建议先 warn 观察再决定 drop；`drop` 会额外跑一遍全局对齐，耗时约 +1 次对齐）。**`--lyrics-hybrid` 只补参考缺失的文字**：不会用 ASR 替换参考中已有错字；补行需通过候选阈值（时长/能量）与合并后的 CTC 置信度/能量复检，但 ASR 在真实人声上的长幻觉若置信度也高仍可能被补入；ASR 漏识/严重错识缺行或词序差异大（重复副歌/即兴）时仍可能漏补/错位；混合模式必须跑 ASR（总耗时约 ASR 转写 + 2 遍全局对齐）；被 `drop` 的参考行若被 ASR 识别出来且通过阈值，会作为补行重新加入（文本以 ASR 为准）。
- 参考歌词模式为全局 CTC：参考字符数多于模型帧数（极短音频+长歌词）直接失败；长歌曲内存已优化为 compact 唯一 token logp + 两行滚动 DP + 位回溯（4 分钟约 5–30 MB，不再随字符数×帧数双倍 f64 增长），但 Viterbi 时间仍为 `O(帧数 × token 数)`，分块推理在每 20 s 核心块外各多跑 3 s 上下文，CPU 耗时约为音频时长的 0.1–0.4×（zh 大模型更慢）。
- 参考歌词语言自动检测仅按文字类型（假名→ja、汉字→zh、拉丁→en）；纯汉字日文需显式 `--language ja`；不支持的歌词语言没有默认对齐模型（需 `--align-model` 自带同 stem 的 `.json`）。
- 中文/日文基础行切分仍依赖停顿 + 标点 + 字数；`zh_dengni` 后两行仍被 18 字上限切在词/短语中间；`--split-lines` 只按最终词时间/停顿/标点把行再拆成短语子行，不重新评估基础行的语义边界（可用 `--phrase-gap-s/--phrase-max-chars` 调整）；拆行后的 CJK 子行时间可能仍受长音/停顿处对齐误差影响。
- 简繁转换覆盖 OpenCC t2s/s2t 主词典（与 Python 抽样一致，非全量所有地区变体配置）；`--restore-punctuation` 是基于停顿/行尾的启发式（不判断疑问/感叹、不补句内逗号到每个语义停顿），默认关闭；whisper.cpp GPU 仅 Vulkan 路径已实测（Intel Arc iGPU），`intel-sycl` 未验证；Vulkan 构建运行时必须有可用的 Vulkan loader + ICD（ggml Vulkan 在坏/无 ICD 时 C++ 异常会导致 abort，无法由 Rust 捕获；无 Vulkan 环境请用默认 CPU-only 构建）；GPU 数值路径与 CPU 有少量 token 差异；flash attention 关闭（与 DTW 互斥）；不支持 GPU 上的 wav2vec2 主基准（`--align-device gpu` 可试，但默认 CPU 已验证；int8 IR 在 GPU 可加载/对齐但未做 GPU 基准）；对齐量化为权重量化（激活 fp32，CPU 对齐约 1.4–1.8×，非完整 INT8 的 3×；完整 INT8 会破坏 CTC 发射）；批处理默认顺序（`--jobs N` 可并发；受共享模型内部锁/GPU 串行限制，建议 2 worker，4+ 无额外加速；批处理目录不递归、同名 stem 冲突报错），`serve` 在同一进程内顺序复用模型（stdin/stdout JSONL 常驻 worker，无 HTTP/socket 服务，单线程顺序处理，请求路径相对 cwd），跨 CLI 进程仍重新加载模型；OpenVINO 编译缓存默认开启（约 150 MB/SCNet、1.2 GB/zh wav2vec2，随模型/语言/设备增长；`--no-openvino-cache` 或 `RL_OPENVINO_CACHE_DIR=off` 可禁用，`--scnet-cache-dir`/`--align-cache-dir` 可覆盖；缓存文件不随仓库分发）。
- 音频解码依赖 Symphonia（MPL-2.0，非 GPL，但为弱 copyleft）；若要求全 permissive，可替换 `AudioDecoder`。
- 模型 ONNX 资产不在仓库中，需要 `prepare_models.sh` 导出/下载；首次准备约 2.6 GB 模型（含 ASR/对齐/SCNet）。

## 许可（Rust 侧）

Rust workspace 采用 **MIT OR Apache-2.0** 双许可（Copyright (c) 2026 swordreforge）：
- [`LICENSE-MIT`](LICENSE-MIT)
- [`LICENSE-APACHE`](LICENSE-APACHE)
- 项目声明：[`NOTICE`](NOTICE)

第三方组件与许可证全文：
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)：范围说明、上游代码/模型归属、WhisperX BSD-2-Clause 与 whisper.cpp MIT 全文；
- [`licenses/THIRD_PARTY_LICENSES.md`](licenses/THIRD_PARTY_LICENSES.md)：122 个 Rust 依赖 crate 的表格与完整许可/版权文本（由 `scripts/generate_rust_licenses.py` 生成）；
- [`licenses/openvino/`](licenses/openvino/)：OpenVINO runtime 的 Apache-2.0 及 oneDNN/TBB/runtime 第三方声明（`scripts/stage_openvino_runtime.sh` 也会复制到 staged runtime 的 `licenses/openvino/`）；
- OpenCC 词典：`crates/core/dictionaries/opencc/LICENSE.txt` + `NOTICE.txt`（Apache-2.0，随 core crate 打包）。

要点：
- 122 个第三方 Rust crate 全部有 SPDX license 元数据；无 GPL/AGPL/SSPL 运行时依赖。
- `symphonia*` 16 个 crate 为 **MPL-2.0**（文件级弱 copyleft）；分发二进制时需附带 MPL-2.0 文本并提供未修改源码的获取方式（见 `THIRD_PARTY_NOTICES.md` / `licenses/THIRD_PARTY_LICENSES.md`）。
- `whisper-rs` 为 Unlicense，内嵌 `whisper.cpp` 为 MIT；`openvino` crates 为 Apache-2.0；对齐 Viterbi 思路/trellis 改编自 WhisperX（BSD-2-Clause）。
- 模型权重不随仓库/源码发行（见 `THIRD_PARTY_NOTICES.md`）；离线包或容器若捆绑 SCNet/whisper/wav2vec2 权重或导出 ONNX/INT8 IR，需附对应许可证/归属，并先确认 SCNet/MUSDB18 训练数据条款的商用风险。
- **公开源码发行范围**：仅 `rust/` 目录（见 [`RELEASING.md`](RELEASING.md)）。Python 原型、模型资产、`rust/benchmarks/` 中的受版权歌词/结果不进入公开产物；不要直接把内部仓库完整公开。

## 后续路线（v3 已完成首项）

1. ~~**参考歌词输入**~~（v3 已完成）：`--lyrics` 跳 ASR + wav2vec2 全局对齐 + 保持参考排版；低置信行可 warn/drop，drop 后自动重对齐剩余行。
2. **参考模式完善**：更自适应的置信/能量阈值（当前按曲目 75 分位做下界校准，下一步可按语言/模型先验与分位数组合校准）；混合模式模糊匹配与 ASR 错字替换参考行（可选）；更多真实样本验证补行误报率；行内单字长间隙/起音能量校正以减少长歌曲个别行首偏差；>5 分钟歌曲与长歌曲 hybrid/ASR 模式实测。
3. ~~**文本/行切分（v3 已完成主体）**~~：OpenCC 兼容简繁转换（`--zh-convert`）、可选标点恢复（`--restore-punctuation`）、增强 LRC（`--enhanced/--enhanced-group`）与按词组拆行（`--split-lines`），标准完整 LRC 仍为默认输出；剩余：按对齐后词边界与停顿重切基础行（当前基础行仍来自 ASR 启发式，拆行用 `--split-lines` 实现）。验证见 `benchmarks/results/text/summary.md`。
4. ~~**whisper.cpp GPU 后端（Vulkan，v3 已完成）**~~：`--features vulkan` + `--whisper-device auto|cpu|gpu`，Intel Arc iGPU 5 片段转写 5.3× 加速、WER/CER 基本持平；验证见 `benchmarks/results/gpu_vulkan/summary.md`。~~**批处理与进程内模型复用（v3 已完成）**~~：多文件/目录顺序批处理复用 SCNet/whisper/wav2vec2，`--output-dir/--json-dir/--lyrics-dir`，错误隔离；验证见 `benchmarks/results/batch/summary.md`。~~**模型常驻/进程内复用（v3 已完成）**~~：core 进程级模型缓存（whisper context / SCNet runtime / wav2vec2 按语言，`clear_model_caches()`）+ `serve` stdin/stdout JSONL 常驻 worker（跨请求复用，实测见 `benchmarks/results/serve/summary.md`）。~~**OpenVINO 编译缓存默认开启（v3 已完成）**~~：`~/.cache/realtime-lyrics/openvino-cache/{scnet,align}`，冷→热加载 5.73→2.66 s（验证见 `benchmarks/results/openvino_cache/summary.md`）。~~**目录批处理并发（v3 已完成）**~~：`--jobs N` 多 worker 共享 pipeline，2 worker 实测 1.38×（4 worker 受模型/GPU 串行无额外收益），输出与串行逐字段一致，见 `benchmarks/results/batch/summary.md`。~~**对齐模型量化（v3 已完成）**~~：NNCF INT8 权重量化 OpenVINO IR，约 4× 缩小，自动优先加载；参考模式对齐 1.46–1.66×、端到端输出与 fp32 一致，见 `benchmarks/results/align_quantization/summary.md`；完整 INT8 激活量化会破坏 CTC 发射，未采用。剩余性能/服务化：`intel-sycl` 环境验证、HTTP/socket 守护封装、serve 并发请求、对齐 GPU 基准。
