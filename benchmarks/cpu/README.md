# Intel AMX 上的 MOSS 会议转写实验

**原版实测（21df3cb）** 8 vCPU Xeon 处理连续一小时，三次中位用时 3 分 1.07 秒，最慢 182.16 秒。[整场实测](../../docs/amx.md#xeon-连续一小时实测)使用 `xeon-8-draft` 和默认 120 秒窗，包含加载完整混合量化模型、转写、时间戳、全场声纹匹配和 JSON 写盘。S01 每次自动得到 4 人，逐窗词元和最终分段与逐步解码一致。词错误率 39.17%，按人拼接的词错误率 40.27%，说话人分离错误率 41.17%。[逐轮计时与核对](results/xeon-s01-draft.csv) · [首次十轮选窗](results/xeon-s01-auto.csv)

[AMX 设计和验证](../../docs/amx.md) · [离线镜像](linux.md) · [早期实验](../../docs/cpu-performance.md) · [云机器型与报价](../../docs/cpu-cloud.md) · [结果索引](results/README.md)

## 1. 真机快速开始

新开的实例可以先在仓库根目录运行 `python3 -S benchmarks/cpu/probe_amx.py`。它只用 Python 标准库，在下载模型前检查 CPU 指令和 Linux 权限。`candidate=true` 后还要在实际运行环境中通过指令自检。[如何读检查结果](../../docs/amx.md)。

从仓库根目录执行。Ubuntu 24.04 示例使用 Python 3.12、GCC 13、CMake 和 util-linux。已有 `uv` 时安装脚本优先使用它创建独立环境。程序不修改主项目的 Python 路径和默认推理行为。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git curl patch python3.12-venv util-linux
BENCH="$PWD/benchmarks/cpu"
WORK="$PWD/runs/amx-1"
bash "$BENCH/setup.sh" "$WORK" amx
source "$WORK/venv/bin/activate"

# 可选的 10 分钟公开样本，下载 AISHELL-4 单场多声道文件后取第一声道
python "$BENCH/prepare_audio.py" --sample --download --raw "$WORK/raw" --out "$WORK/sample"
python "$BENCH/benchmark.py" "$WORK" "$WORK/sample/meeting.wav" "$WORK/screen"
cat "$WORK/screen/comparison.csv"
```

`setup.sh` 会检查来宾 CPU 特性、构建本机程序、执行 AMX 完整自检，再下载并校验模型。首次准备需要访问 GitHub、PyPI 和 Hugging Face。模型准备完成后可断网推理。纯 CPU 构建与仿真使用新的工作目录，把最后一个参数改成 `cpu` 或 `simulate`。仿真可在 Apple Silicon 上运行，计时不能代表 Xeon。CPU 模式仅跑基线。

### 会议热词

把项目名、人名或术语写入 UTF-8 文本，每行一个词。使用更新后构建的程序。默认提示词和 120 秒窗口沿用原配置。

```bash
printf '%s\n' '语音识别' 'MOSS AMX' > "$WORK/terms.txt"
python "$BENCH/benchmark.py" "$WORK" meeting.wav "$WORK/with-terms" \
  --preset xeon-8-draft --no-reference --hotwords-file "$WORK/terms.txt"
```

`run.py`、`sweep.py` 和 `benchmark.py` 都接受 `--hotwords-file`。`run.py` 在启动识别进程前读一次，忽略空行，用中文逗号连接各行。若已有一行用逗号分隔的词表，行内标点会保留。程序将 `热词提示：` 和词表追加到原提示末尾，逐窗使用。词表通过标准输入送入原生程序。测试计划会包含文件路径，转写正文和可选的词元轨迹仍可能包含这些词。

文件和拼接后的词表分别最多 25 KiB。空词表、控制字符、保留标记和超过实际窗口提示预算的输入会报错。若直接运行原生程序，可用 `printf '%s' '语音识别，MOSS AMX' | "$WORK/build/moss-transcribe" transcribe "$WORK/models/mixed.gguf" meeting.wav --hotwords-stdin` 传入单行词表。

带热词的非静音窗口若直接以 `[S` 开头，解码器会从 `[` 继续生成时间戳。遇到提前结束时，只有解析器已经读到起点、说话人和非空正文且尚在等待终点，才允许每窗再提示一次 `[`。时间、编号和正文均由模型生成。逐词解码和格式提议使用同一规则。原生输出保留原始时间，`run.py` 合并各窗时按实际时长裁剪并记录时间异常。省略词表时不引导起止时间戳。

对于带热词的窗口，如果一段发言的起点已经超出最后一个非零采样至少 80 毫秒，且起点仍在窗内，程序会忽略这段落在纯数字静音尾部的发言。合成录音有时在补零前留下少量舍入残值。只有窗内已有转写、尾部连续全零至少 320 毫秒时，才会向前检查最多 80 毫秒、幅值不超过两个 PCM16 量化单位的连续残值。忽略的段数记录在对应窗口的 `silent_tail_segments` 中。开启 `--trace-tokens` 时仍保存原始生成词元。

长静音保护对有无热词都生效。窗口尾部必须有至少 30 秒连续精确全零的采样。无热词时，只过滤已有发言之后、起点晚于最后一个非零采样至少 80 毫秒且仍在窗内的后续片段。保留全部原始采样和窗口边界。若已经有真实采样范围内的转写，随后在这段全零区内连续生成两段完整、按时序排列且不重叠的发言，解码器可以引导结束，避免在静音里耗尽生成预算。触发的窗会标记 `silent_tail_stop`，整场的 `guided_padding_stops` 统计这些窗口数。它们计入完成的窗口。低音量、短暂停顿和单个异常时间戳不会触发这个提前结束条件。

`build.sh` 会编译并执行无需模型的 `moss-check-hotwords` 测试，覆盖起止时间戳、每窗续写次数、静音和输入边界。可用 `python -m unittest discover -s "$BENCH" -p test_cpu.py` 复查 Python 参数和分窗处理。

### 用一小时连续会议复测 Xeon

下列命令从原始 S01 录音取前 3,600 秒，保留四人的自然交接和重叠。转写时不传入人数或标注。换成自己的 16 kHz 单声道 PCM16 WAV 时，略过第一行并替换输入路径即可。

```bash
python "$BENCH/prepare_audio.py" --continuous --download --raw "$WORK/raw" --out "$WORK/wav"
python "$BENCH/benchmark.py" "$WORK" "$WORK/wav/s01-1h.wav" "$WORK/hour" \
  --preset xeon-8-draft --no-reference
cat "$WORK/hour/comparison.csv"
# 仅在有人工标注时运行这一步
python "$BENCH/choose_meeting.py" "$WORK/raw/S01.TextGrid" "$WORK/hour/int8-int8"
```

这些预设均使用 2 进程、每进程 4 线程、120 秒窗、按活跃度调度、AMX INT8 编码投影、两段 BF16 注意力和 AVX-512 GELU、VNNI 解码投影。全场声纹由 CAM++ 离线匹配。转写结果在 `$WORK/hour/int8-int8/2x4x16-0.json`，各段的 `local_speaker` 是局部编号，`speaker` 是跨窗匹配后的编号。`profile.output_speakers` 是全场实际出现的编号总数。

| 预设 | 每进程槽数 | AMX 预填充投影 | 每块上限 | 解码 KV |
|---|---:|---|---:|---|
| `xeon-8-draft` | 16 | INT8 | 1,024 行 | F16，共享历史，批量校验格式 |
| `xeon-8-meeting` | 16 | INT8 | 1,024 行 | F16，固定容量 |
| `xeon-8-fast` | 16 | BF16 | 1,024 行 | INT8 |
| `xeon-8-f16` | 8 | INT8 | 512 行 | F16 |

所有 Xeon 预设都默认用 `--link recurrent` 复核跨窗声纹。可显式指定 `--link offline` 对照基础聚类的结果。`xeon-8-draft` 和 `xeon-8-meeting` 还打开 `--static-kv`，每组最多 120 窗，推荐使用 32 GiB 级别的实例。预设使用相同的混合量化权重，支持覆盖 `--link`、`--chunk-sec`、`--prefill` 和 `--schedule`。自定义投影或线程布局时使用显式开关。默认不启用预设。

`xeon-8-draft` 会在两个识别进程中的一个先结束时，提前提取它所负责的各窗声纹。仅在 CAM++ 使用不少于两个单线程任务时启用。提取过程最多占用该进程释放的线程数，且不超过声纹任务数的一半。等所有窗口结束后，程序按原始时间顺序做一次全场匹配。输出的 `profile.early_voice_windows` 记录提前处理的窗口数，`link_and_merge_s` 只计最后一个识别进程结束后的剩余耗时。整场墙钟覆盖全部步骤。

加载时各进程并行准备 AMX 和 VNNI 投影，使用该进程的线程预算，最多 4 个线程。启用格式提议、AMX 预填充、VNNI 解码和 `--repack` 时，大块预填充和增量解码各有专用的权重布局。程序先重排词表，保留 ggml 备用布局的地址空间。如果出现不足 16 行的预填充块，再一次性重排需要的语言层投影。该机制保留对短输入的支持。

### 复核加速前后的原始输出

在上面的工作目录用同一 WAV 运行两种配置。校验时才提供 TextGrid。下面的命令会重新启动模型四次，保留每一次输出。

```bash
python "$BENCH/benchmark.py" "$WORK" "$WORK/wav/s01-1h.wav" "$WORK/control" \
  --preset xeon-8-meeting --no-reference --trace-tokens
python "$BENCH/benchmark.py" "$WORK" "$WORK/wav/s01-1h.wav" "$WORK/verified" \
  --preset xeon-8-draft --no-reference --trace-tokens --repeats 3
python "$BENCH/choose_meeting.py" "$WORK/raw/S01.TextGrid" \
  "$WORK/control/int8-int8" "$WORK/verified/int8-int8" --require-identical
```

`--require-identical` 核对音频 SHA-256、每窗原始 token 序列、最终片段和时间戳异常。每轮都须满足时间线完整、人数与标注相同、双方按发言重合时长互为最佳匹配。任一轮失败即返回非零退出码。只比较文本或总人数容易漏掉说话人错配。`--trace-tokens` 会把可还原语音内容的 token ID 写入本地 JSON，日常转写可省略。开启后，`sweep.py` 还会记录按原始窗口顺序计算的 `raw_tokens_sha256`，`unique_token_traces` 表示同一配置有多少种不同的原始输出。

- `--format-draft time` 根据已确认的格式和时间前缀提议后续 token。每个候选都要通过完整模型的全词表贪心校验，首个分歧处采用模型预测。`tags` 只尝试分隔符与标签前缀。两者都保留 F16 KV，要求 `--static-kv --paired-gqa --vnni-decode`。`--separate-draft-kv` 用于对照实验，逐行重复扫描历史。
- 共享历史时，同窗最多 4 行查询共用一段 F16 缓存。键按 16 个位置分块，计算分数的同时记录每个查询头的最大值。值按 48 个位置分块，按时间顺序用 FP32 累加，在每行最后一块做归一化。每一行的历史只到该行所在位置。
- `--simd-mel` 用 AVX-512 同时计算独立的音频帧。比较程序会先将静音和随机波形的 480,000 个特征值与原标量实现逐位核对。
- `--huge-kv` 请求 Linux 为 KV 缓冲区使用透明大页。实际页大小由系统决定，常驻内存可能增加。`xeon-8-draft` 默认发出请求，可加 `--no-huge-kv` 取消。两种方式都不修改系统配置。
- `--spread-smt` 让两个进程分别使用每核的一个逻辑线程。比如同核线程为 0/4、1/5、2/6、3/7，两个进程分别绑定 0–3 和 4–7。先结束的进程会让出所有物理核上的同核线程。`xeon-8-draft` 默认启用。用 `benchmark.py --no-spread-smt` 可对照把同核线程放在同一进程的布局。单独运行 `sweep.py` 用 `--pin --smt --spread-smt`。实际分配从允许的 CPU 集合和 Linux 拓扑推导，物理核充足时先用独立核。
- 统计时区分生成量和计算量。`verify_groups + draft_accepted` 为非 EOS 输出数，`verify_groups + draft_proposed` 为 `verify_rows`。每个计算行都应有 224 对注意力查询和 113 行 VNNI 投影。解码调用次数见 `decode_steps`。

### 推理后按人工标注选窗

人数来自各窗的说话人标签和 CAM++ 全场匹配。`--link recurrent` 检查只出现过一个窗口的声纹，如果它与跨窗反复出现的声纹足够相似，就合并编号。差异明显的独立发言者可以保留。下例用 `--no-reference` 禁用同名标注的自动发现，推理过程中不输入人数。所有测试结束后再让 `choose_meeting.py` 读取 TextGrid，核对实际输出。

```bash
for sec in 30 60 90 120; do
  python "$BENCH/benchmark.py" "$WORK" "$WORK/wav/s01-1h.wav" "$WORK/auto-$sec" \
    --no-reference --preset xeon-8-f16 --chunk-sec "$sec" --group-chunks 120 --link recurrent
done
python "$BENCH/choose_meeting.py" "$WORK/raw/S01.TextGrid" \
  "$WORK"/auto-{30,60,90,120}/int8-int8
```

仅比较同一录音、同一标注的实验。结果中的 `input_group` 按参数顺序从 1 编号。任一轮人数不符、按发言时段一对一配对后有参考说话人找不到交集、有空窗、未匹配发言、丢段或原始时间越界超过 0.25 秒，整组退出候选。标注短于音频时只对覆盖区间计算错误率，同时检查覆盖区间与全文件的人数。程序依次比较文字编辑数、分说话人编辑数、DER 错误秒数，各自取同组最差值。三项持平才比较耗时中位数。没有合格方案时 `selected` 为 `null`。人数相同也可能存在错分，请核对 cpCER 和 DER。`time_matched_speakers` 是一对一匹配后发言时间有交集的人数。`mutual_best_speakers` 统计其中双方互为唯一最长交集的配对数。`min_speaker_recall_pct` 是逐人找回的发言时长占比中的最低值，未匹配的真人计零。后两项只作诊断。该筛选独立于一小时的计时验收。

新生成的 `plan.json` 记录 WAV 的 SHA-256。不同音频会中止比较，即使时长相同。旧记录没有输入摘要时，结果中的 `audio_digest_verified` 为 `false`，请自行确认来自同一录音。选窗使用了这份标注，不能用入选结果推断对陌生会议的准确率。

### 自选内核和线程布局

默认依次运行 `baseline`、`int8-off`、`int8-int8`、`int8-bf16`、`bf16-bf16`。模式的前后部分分别是编码器和预填充。可用 `--mode` 指定其他组合，`int8g` 按 256 个输入通道分别缩放。对照组沿用同一个二进制、同一份 Q8/Q4 模型和同一批量解码实现。单独加 `--amx-attn` 时，仅对照组以外的配置切换到 BF16 注意力。默认 120 秒切窗，2 进程 × 每进程 4 线程 × 4 个解码槽。槽位共享一个线程池。

```bash
# 用入围的格式继续测注意力与并行度，示例用 int8-bf16
python "$BENCH/benchmark.py" "$WORK" "$WORK/sample/meeting.wav" "$WORK/topology" \
  --mode int8-bf16 --amx-attn --config 1x4x4 --config 1x8x4 --config 2x4x4 --config 1x8x8

# 上线前使用真实、连续、未经拼接的 1 小时会议，按初筛结果替换模式和配置
python "$BENCH/benchmark.py" "$WORK" meeting.wav "$WORK/hour" \
  --mode int8-bf16 --config 2x4x4 --repeats 3
cat "$WORK/hour/comparison.csv"
```

单独验证注意力时用 `--mode baseline --mode attn-only`。两组投影都沿用 ggml，只有第二组使用 AMX BF16 注意力。再在同一组参数中加入 `--mode int8-int8 --amx-attn`，可以把整体变化分解到注意力和两个阶段的矩阵计算。`--bwin 2` 合并相邻两个 30 秒编码窗，`--static-kv` 一次性分配 KV 容量。每次改变一个选项以便归因。

优先看 `max_s`、`max_cer`、`max_cpcer`、`max_der` 和窗口异常数。10 分钟输入在 15 分钟目标下的等比例预算为 150 秒，在 3 分 30 秒目标下为 35 秒。只有满足输入、声纹和 8 个逻辑 CPU 等检查条件的整场数据才填写 `hour_within_210s` 和 `hour_within_900s`，另需核对供应商规格、实际内存、CPU 限额和输出质量。可用同名 `.TextGrid` 或 `--textgrid` 提供参考标注。未提供标注时错误率列为空。汇总只含数值和配置，子目录中的详细 JSON 含语音内容，请妥善保存。

### AVX-512 VNNI 解码

可选的 `--vnni-decode` 只处理逐词元解码。它保留原始 Q4_0 的四位系数、分块尺度和 ggml 的 Q8_0 激活量化，在内存中另存一份按 16 个输出通道交错的权重。28 层各有 4 个融合投影，再加共享词表，每个解码输入行要经过 113 个投影。普通逐步解码按非 EOS 词元数计算，格式验证按 `verify_rows` 计算，包含被否决的提议。运行器逐进程核对矩阵数、调用数、行数和已打包字节数。与 `--amx-encoder`、`--amx-prefill`、`--amx-attn`、`--paired-gqa` 可组合。整模型 `--amx` 和 Q8_0 词表不支持该路径。

每个进程支持 1 至 16 个解码槽。`--group-chunks` 控制每次加载模型后最多处理多少个窗口，默认 30。增加槽位和每组窗口数会改变内存占用及尾部负载。格式验证支持每进程每批最多 32 行，仍然走解码分支。用同一个配置加减 `--vnni-decode` 做对照，比较 `decode_s`、`outer_wall_s` 和输出质量。

```bash
"$WORK/build/moss-kernel-bench" --check-vnni
python "$BENCH/benchmark.py" "$WORK" meeting.wav "$WORK/vnni" \
  --mode int8-int8 --amx-attn --paired-gqa --vnni-decode --config 1x8x16 --group-chunks 60
```

基准程序启用该选项时先执行数值自检。以独立反量化的双精度点积为参考，覆盖三种输入宽度、1 至 32 行、非均匀线程分区及零输入。非 AVX-512 VNNI 构建会明确拒绝此项。其余配置默认保持原计算方式。

### 解码用 INT8 KV 缓存（实验选项）

`--vnni-gqa` 配合 `--paired-gqa --kv f16` 使用。每个进程用一个 F16 临时槽做预填充，然后将有效前缀压入各解码槽。解码时在整数点积前量化查询和键，按每个头、每个位置分别缩放。值向量从 INT8 解包，softmax 和加权求和保留 FP32。每头每位置的有效载荷从 512 字节降至 268 字节，另有临时槽、尾块填充和预留容量。它与 `--vnni-decode` 独立，后者只加速线性投影。

```bash
"$WORK/build/moss-check-gqa" --check-vnni-gqa
```

自检用独立的量化实现和双精度参考核对多槽换位、重填和不整块的尾部。另用长度 1 至 48 的输入逐位核对值向量的加权和与顺序 FP32 乘加结果。每次推理再核对前缀长度及逐层头数。INT8 会改变生成内容，个别窗口可能出现严重时间越界。用相同输入对比 F16 解码，检查原始时间、识别和说话人错误后再选择。默认关闭。

### 编码器激活和预填充注意力

- `--simd-gelu` 在 Whisper 的 24 层前馈网络内融合第一层偏置和 GELU。AVX-512 内核按半个单位分区计算七阶多项式，卷积层保持原实现。先用 `"$WORK/build/moss-kernel-bench" --check-gelu` 逐项核对 262,144 个样本和双精度参考。启用时也会影响 `baseline`。
- `--amx-prefill-attn` 用 BF16 矩阵块算 Qwen3 的因果注意力，按每个位置的有效前缀归一化。相邻两个查询头共用一次 K/V 打包，使用 F16 缓存和 FP32 累加。`--amx-attn` 独立控制 Whisper 的双向注意力。两种选项均跳过 `baseline`，可和 `--paired-gqa`、`--vnni-decode` 组合。
- `benchmark.py` 先执行所需自检。运行器按有效音频窗核对 GELU 行数，按实际提示长度和分块大小核对预填充的查询行数、注意力头数。归档后用 `review.py` 可再次检查。不同舍入方式可能改变逐词解码结果，请用同一段人工标注复核。

### 可复现的依赖和权重

构建脚本从公开的 [LocalAI moss-transcribe.cpp](https://github.com/localai-org/moss-transcribe.cpp/tree/190a569c13b4b247450f2fb3b2a431244e84833e) 和 [ggml](https://github.com/ggml-org/ggml/tree/eced84c86f8b012c752c016f7fe789adea168e1e) 固定提交导出源码，再构建本目录的 CPU 入口。若已有这两个提交的本地检出，设置 `MOSS_CPP_SOURCE` 指向带 `third_party/ggml` 子模块的检出目录。仅构建二进制可用 `MTD_NATIVE_AMX=ON bash "$BENCH/build.sh" "$WORK"`。

[模型准备](prepare_models.py)从 [OpenMOSS 固定版本](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) 下载五个数据文件，使用 safetensors、NumPy 和 gguf 转换，无需 Torch。声纹使用 [sherpa-onnx 发布的 3D-Speaker CAM++ 中文模型](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)。脚本校验文件 SHA-256，模型、原始音频和转写内容不进入 Git。已有快照可设置 `MOSS_CHECKPOINT`。下载中断后用 `"$WORK/venv/bin/python" "$BENCH/prepare_models.py" "$WORK"` 继续准备，已验证的文件可以复用。提前放入两个模型文件并设置 `MOSS_OFFLINE_MODELS=1` 可跳过模型下载。

```bash
CLI="$WORK/build/moss-transcribe"
MODEL="$WORK/models/mixed.gguf"
CAM="$WORK/models/campplus.onnx"
HF="${MOSS_CHECKPOINT:-$WORK/checkpoint}"
# 可选。比较共享词表保留 Q8_0 时的识别质量和解码成本
python "$WORK/source/scripts/convert_moss_transcribe_to_gguf.py" \
  "$HF" --dtype q8q4h8 -o "$WORK/head-q8.gguf"
python "$BENCH/weights.py" --source "$WORK/source" \
  --reference "$HF/model-00000-of-00001.safetensors" "$MODEL" > "$WORK/weights.csv"
```

| 转换选项 | 编码器和适配器的目标线性层 | Qwen3 目标线性层 | 共享词嵌入与输出投影 |
|---|---|---|---|
| `q8_0` | Q8_0 | Q8_0 | Q8_0 |
| `q8q4` | Q8_0 | Q4_0 | Q4_0 |
| `q8q4h8` | Q8_0 | Q4_0 | Q8_0 |
| `bf16q4` | BF16 | Q4_0 | Q4_0 |
| `q4_0` | Q4_0 | Q4_0 | Q4_0 |
| `f16` | F16 | F16 | F16 |

沿用原转换器的张量白名单和维度约束。其余小张量保留 F32。历史 Q4_K 对照使用另一个预转换文件。分块量化含缩放因子，4 位文件实际大于参数数乘 0.5 字节。

### 对照逐 token 解码速度

`--paired-gqa` 只改变解码注意力。每两个查询头共用一次 K/V 读取，使用 F16 缓存和 FP32 累加。可与 AMX 编码器、预填充及 Whisper 注意力组合。它应用于命令中所有模式，包含 `baseline`。下面先固定同一个编码与预填充实现，再单独开关这个选项。纯 CPU 构建将 `int8-bf16` 改为 `baseline`。

```bash
"$WORK/build/moss-check-gqa" --full
"$WORK/build/moss-check-gqa" --bench 4 9 > "$WORK/gqa-kernel.csv"
python "$BENCH/benchmark.py" "$WORK" "$WORK/sample/meeting.wav" "$WORK/decode-ggml" \
  --mode int8-bf16 --config 2x4x4
python "$BENCH/benchmark.py" "$WORK" "$WORK/sample/meeting.wav" "$WORK/decode-paired" \
  --mode int8-bf16 --config 2x4x4 --paired-gqa
python "$BENCH/check_slots.py" "$WORK" "$WORK/sample/meeting.wav" --paired-gqa
# AMX 真机。验证跨窗复用解码槽以及静态与动态缓存的输出
python "$BENCH/check_slots.py" "$WORK" "$WORK/wav/s01-1h.wav" \
  --threads 8 --amx --paired-gqa --vnni-decode --check-static-kv --check-format-draft
```

`--static-kv` 预留每个槽的最大上下文。通过 `--amx-prefill-attn --paired-gqa` 使用 F16 解码缓存时，预填充和逐词元注意力都只会读取已经写入的前缀。该组合的固定容量缓存省去初始化时的大块清零，未用页面不必提前驻留。使用 ggml 掩码、可扩容缓存或 INT8 解码缓存时仍保留初始化。检查脚本在两个槽内处理三个 30 秒窗，换一次相邻发言，逐次核对静态和动态分配下的完整局部片段、词元数、结束标记与注意力执行计数。

`--bench 4 9` 使用 4 个线程，五组交替排序的测试每组各重复 9 次，报告组内平均耗时的中位数，单位为微秒。它只测一层的单步注意力。整场选型应比较两份 `comparison.csv`，同时检查 `median_decode_s`、输出长度、错误率和总用时。`runs[].gqa_pairs` 必须等于该进程的计算行数乘 224。逐步解码用非 EOS token 数，格式验证用 `verify_rows`。`--kv q8` 与此选项不兼容。

## 2. 处理一条录音

CPU 转写默认每 120 秒生成一次。连续一小时共 30 窗，尾段不足 120 秒时保留实际长度。C++ 命令行、`run.py`、`sweep.py`、`benchmark.py`、离线镜像和 `hf_cpu.py` 的会议模式都使用这个默认值。需要其他窗长时传 `--chunk-sec`，例如 `--chunk-sec 60`。模型内部的 30 秒声学块保持不变。

输入限定 16 kHz 单声道、16 位有符号 PCM WAV。其他格式先转为规范 WAV，例如 `ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le meeting.wav`。下面示例适合开始测试，线程和槽位还需根据机器调整。

```bash
python "$BENCH/run.py" meeting.wav --cli "$CLI" --model "$MODEL" \
  --workers 2 --threads 4 --slots 4 --kv f16 --repack \
  --cam "$CAM" --cam-workers 8 --cam-threads 1 --logs "$WORK/logs" --out "$WORK/meeting.json"
```

- 文件中有 `profile`、每次 CLI 执行的 `runs`、逐窗口 `windows`、带绝对时间戳的 `segments`。输出文件存在时停止，便于留存对照。逐窗片段从 0 开始编号。 `speaker` 为合并后的说话人，`local_speaker` 保留原标签。发言人编号不代表实名。
- `--workers` 创建多个独立 CLI 进程，`--threads` 指每个进程的 ggml 线程数，`--slots` 指每个进程并行解码的片段数。解码槽共享权重，不单独拥有一组 CPU 线程。脚本会清除继承的 `MTD_*` 环境变量，显式选择 CPU 和参数。槽位不符、缺段、缺少结束标记或超出生成预算时会返回失败。
- `--group-chunks` 默认 30。一个进程一次最多读入这么多窗口，再依次处理它负责的其余窗口组。降低它可以减少 PCM 峰值，但会增加模型加载次数。跨组使用同一录音的声纹。当前按时间均分任务，各进程结束后集中合并。
- `--max-new` 是每片段的生成上限，默认 120 秒对应 2,880 个词元。指定 60 秒时为 1,440。多槽最多 3072。密集语音触顶时先缩短窗口或增加预算，禁止把截断输出当加速结果。`--prefill` 默认 512，`--bwin` 是编码器一次合并的 30 秒窗口数，默认 1。
- 指定 `--cam` 时，`run.py` 和 `sweep.py` 默认使用 `--link recurrent`，与会议预设一致。省略 `--cam` 时只保留窗内编号。
- `--link offline` 对同一窗口内同一说话人的干净发言提取 CAM++ 特征，在全场按余弦距离做平均连接层次聚类。默认以至少 5 秒的发言建簇，相似度阈值 0.55，短发言分配给最近的中心。孤立短应答与所有中心的相似度都低于 0.15 时，若最相似者已在该应答的大半时间里发言，优先考虑有正相似度且没有这类时间冲突的候选人。有效样本太少时回退到顺序匹配。`run.py --link online` 可用作逐窗贪心匹配对照。`--cam` 接受输入 `x [N,T,80]` 或 `fbank [1,1,300,80]`、输出 192 维的 CAM++ ONNX。
- `offline` 和 `recurrent` 从整窗净语音中最多选三段，同一局部编号的重叠时间只计一次。检查待合并的两组长发言，统计各自覆盖的不同窗口。允许一次局部误拆。剩余窗口中，按两组仅出现其一的窗口占比折算平均相似度。同窗分开的证据足以使相似度低于原阈值时，去掉同窗不同编号间的正相似度，重算一次聚类。仍有冲突时保留两组。这样既能区分反复同窗的相似声音，也能容忍长会议中偶发的误拆。
- `--link recurrent` 还会复核只在一窗有长发言的簇。只有与反复出现的声纹中心的余弦相似度达到 0.36，才沿用最相近者的编号。对跨窗出现的每组声纹，保留最接近中心的一条长发言，迭代复核其余归属，稳定后停止，最多八轮。单窗簇不参与重算中心。算法不需要人数。验收时建议同时检查 `hyp_speakers`、`mutual_best_speakers`、`min_speaker_recall_pct` 以及按人拼接的错误率。总人数相同也可能存在误合并，特别是在重叠发言和短暂来宾较多的录音中。
- `recurrent` 会复核同窗多条长发言归到一个人的情况。只有原说话人与候选人曾在至少两个其他窗口分别出现、而候选人在当前窗口没有长发言时，才考虑调整。比较时扣除当前整窗的贡献，避免用发言自身证明其归属。候选余弦相似度须达到 0.36，与原声纹的相似度相比最多低 0.10。最佳调整与次佳调整的差距不足 0.01 时保留原归属。每组最多改一条，多个组争用同一编号时均不改。这个步骤不增减全场人数，也不更新中心。
- 对只在一窗出现的长发言，假如初步匹配的常驻者在这窗已有独立的长发言，只有与其全场声纹中心或同窗长发言的相似度达到常规聚类阈值（默认 0.55），才合并编号。否则保留访客的独立编号，其他窗口的短应答也能匹配到这名访客。常驻者在这窗缺席时，仍允许依据较低的回归阈值 0.36 沿用原编号。
- 当两名常驻者音色相似时，访客与其中一人的相似度也可能超过 0.55。程序要求所有已分配的长声轨组均有至少两窗的独立证据，且当前窗口每人各有一条独立长声轨，只多出一条待核对的长声轨。同窗和全场比较中，这条声轨都要以至少 0.01 的优势匹配同一常驻者。如果另一个与该常驻者至少两窗分别发言的人，在两种比较中的相似度都比访客和常规阈值高至少 0.01，就保留访客的独立编号。全场有多处符合条件时维持原分组，避免按处理顺序取舍。
- 重算有时会把同一人拆成多个编号。若第一次分组的常驻人数等于单窗长声轨数的峰值，且至少有两个窗口将这些人全部分开，则复核重算新增的分组。当分组总数和常驻人数都变多，并且重算后有两组常驻声纹相似、却从未或仅一次出现在同一窗时，保留第一次分组。这个判断只用于两种分组之间的选择。人员轮换时，全场人数可以超过任何一个窗口的人数。
- 若某人的每窗净发言都不足 5 秒，`recurrent` 会复核被分给同窗长发言者的短声轨。候选声轨至少有 2 秒净语音，与所分配的中心和同窗各条长声轨均不够相似。只有不同窗口的候选声轨两两相似、每窗至多一条且累计达到建簇时长（默认 5 秒），才建立独立声纹。只有原匹配较弱且与新声纹的相似度达到常规阈值（默认 0.55）的短应答可以改用该编号。复核保留原有长发言和强匹配，候选超过 3,072 条时跳过以限制内存。单次短应答仍可能无法单独识别。
- 某位访客可能只在一窗有长发言，另一次发言不足 5 秒。若各常驻者都有独立的长声轨，且只多出一条可疑声轨，程序会查看其他窗口中至少 2 秒的短发言。它与可疑声轨的相似度须比常规阈值、已知声纹中心、短发言同窗的各条长声轨以及原合并对象的局部相似度都高至少 0.01。只有一个候选得到支持时才恢复访客编号。若两条长声轨的独立证据已经给出了结论，短发言不改变该结论。
- 有时两人在两窗中都有发言，一人的短应答未达到 5 秒，导致长声轨合并。对只在两窗出现的同一全局编号，程序会检查各条至少 2 秒的局部声轨能否在另一窗逐一配对。每对都要互为最相似的声纹，达到常规阈值并领先其他候选至少 0.10。每对至少一侧有长发言，且要同时存在两侧都长的配对和一侧较短的配对。任意两对之间须有至少一次 250 毫秒的同时发言，在至少一窗的相似度低于常规阈值，且两对各自的余弦距离之和须小于最近的交叉距离。更短的片段只参与最后的归属判断。若匹配不明确，保留原分组。
- 只采到中间一段的长声轨也会让同一人被拆成两人。以默认配置为例，净发言达到 5 秒且不足 6.03 秒时，CAM++ 通常只看中间的 3.015 秒。若两组长声轨均属于这种情况、从未同窗出现、至少一组只有一条长声轨，且所有相关窗口均有另一位共同的长发言者，程序会检查两组间的余弦相似度。各项都在 0.36 以上且低于聚类阈值、全场仅一对符合条件时，再取每条声轨的开头和结尾各 3.015 秒。三段声纹合并后，各项相似度都须至少提升 0.10 并达到阈值，且至少一对首尾样本的余弦距离须在常规上限的一半以内（默认相似度至少 0.775）。复查上限为 32 条长声轨。若两组在同一窗中各有发言，即使其中一条很短，也保留各自的编号。
- 若短发言与所有长声轨的相似度均低于 0.55，却被分给同窗已在发言的常驻者，程序会复核该常驻者在其他窗口的独立语句。只检查两侧至少有 100 毫秒间隔、时长至少 2 秒的整句。两句相似度须比常规阈值和这条整句与各长声轨的相似度都高至少 0.10，分离后两人各自的有效语音须达到 5 秒。只有一对语句满足时才单独更正这两句。候选检查超过 64 次就放弃本轮更正。相互重叠的语音和缺少独立证据的单次应答仍可能分错。 上述数值采用默认设置。原始编号保存在分段的 `local_speaker` 中。调用 `CamPlus.link` 时，窗口映射的字符串键表示局部编号，整数键表示只对该段生效的从零开始的段序号，后者优先。
- 如果短发言者在其他窗口已被识别，程序还能检查同窗另一人的声轨中是否混入了他的一句话。两人要在至少两个其他窗口都各有一条独立的长声轨，且分别与当前两人吻合。仅复核前后留有 100 毫秒间隔、时长至少 3.015 秒、移除后原声轨仍有至少 5 秒的整句。该句与原声轨的相似度须低于 0.36，与短发言及至少两个佐证窗口中的目标声纹均须达到 0.55，在佐证窗口中还要领先原说话人至少 0.10。同窗其他声纹或全场其他长声轨达到匹配阈值时放弃。每窗只接受一个明确的更正，保留原有总人数。全场有新增访客的逐句更正、局部声轨超过 3,072 条或本轮需复核超过 64 句时跳过这一步。
- 如果同窗的不同局部编号被合并，`recurrent` 会检查两个非空窗口是否能独立确认彼此的说话人。顺序匹配和按长声轨建簇后都做这项检查。例如，一人连续两窗各讲 10 秒，另一人先后只讲 1.5 秒、3.5 秒，仍然可以分开。要求全场恰有两个非空声纹窗口，两窗的局部声轨数相同。每条声轨须在另一窗有唯一对应，两条发言合计达到建簇时长，且余弦距离不超过通常阈值的一半。默认要求合计至少 5 秒、相似度至少 0.775，其他任意两条声轨的相似度均低于 0.36。同窗有竞争声纹、缺少配对或声轨超过 3,072 条时保留原分组。两窗人数相同但有人换席时，音色接近的两人仍可能被误认。
- 对两窗中至少一窗末尾连续 30 秒都是数字零、同窗的不同说话人仍被合并的录音，程序可以退回原有的顺序匹配。两窗局部声轨数必须相同，且有一窗每条声轨至少 2 秒。先从这窗建立声纹。仍要求每人只有一个可能的搭档，至少一对达到前述严格门槛。随后用至少 320 毫秒的连续数字零分出完整发言，重新核对 CAM++ 声纹。每段至少 0.25 秒，只能对应一个局部编号，每个候选人都要在两窗中出现，累计时长默认至少 5 秒。最多一人只有两段证据，其余人各须至少三段。最多核查 32 段。完整片段和首尾采样都要支持同一分组，组内相似度默认至少 0.55，组间相似度低于 0.36。最弱两组的组内余弦距离之和还要比最近的组间距离小 0.10 以上。任一条件不满足即保留原分组。这个回退只调整说话人，不改变转写正文和时间。
- `--cam-workers` 控制同时提取声纹的窗口数，源码默认 1。`--cam-threads` 为 ONNX 会话内部并行度，源码默认 2。镜像默认 `--cam-workers 8 --cam-threads 1`。声纹阶段在 ASR 结束后运行。使用 `--static-kv` 可以提前预留单个槽位的 KV 上限，适用于频繁扩容的密集语音。
- `--schedule contiguous` 将原始音频分成若干连续区间，再按相同规则分窗。`--schedule interleave` 将各窗按原时间依次轮流交给进程。在聚类之前还原每一窗的绝对时间和全场次序。交替分配可能改善负载平衡，也可能导致每批最后一个槽位等待更久。编码器每次仍以 30 秒为单位处理。
- `--schedule activity` 在计时内预读完整窗口。每 20 毫秒计算一次对数能量，根据全场和本窗的能量分位数估计活跃帧数。窗口按活跃帧数降序分配，每轮反转进程顺序，末尾不足一窗的音频仍放在最后。仅改变处理次序，不读取参考标注，不删除静音或修改采样点。依赖 NumPy。噪声、音乐和发言密度会影响估计，使用相同参数与 `interleave` 对照 `worker_gap_s` 和完整墙钟时间。
- `--schedule balanced` 是 `xeon-8-draft` 的默认调度。两个进程分到相同窗数且最后一窗较短时，按平均活跃度估计尾窗缺少的工作量。如果估计差距大于所有完整窗活跃帧数相对均值的绝对偏差之和，就把包含较多活跃音频的完整窗分给有短尾窗的进程。排序时按 100 毫秒统计是否存在活跃帧。其他情况沿用 `activity`。调度只改变处理顺序，不能保证每场都更快。
- `empty_chunks`、`bad_timestamps`、`dropped_segments`、`unmatched_segments` 是复核提示。越界时间裁到窗口内，无效区间被丢弃。原始时间和原文在 `timestamp_anomalies`，可据此复查。极短应答仅在提取声纹时循环补齐，聚类使用真实时长。缺少声纹映射的发言会保留带窗口前缀的局部编号并计入未匹配数。空输出可能来自静音，也可能是推理失败。请同时看最后一句和质量指标。
- `hour_within_210s` 和 `hour_within_900s` 分别判断最慢一轮是否在 3 分 30 秒和 15 分钟以内。任一轮有丢弃、未匹配或裁剪前越界超过 0.25 秒，整组留空。旧结果记录了异常但缺少原始时间时也留空。0.25 秒是基准的筛查容差，允许窗口边缘的小幅偏移，不代表时间戳精度或识别质量合格。
- `elapsed_s` 从 WAV 检查前到合并完毕，包含进程启动、模型加载、切段及声纹，不包含外部格式转换、写最终 JSON 和参考标注评分。`peak_single_child_mib` 为最大单个子进程峰值，不能当成并发总内存。多进程的 `sum_*_s` 是进程时间合计，不可直接与墙钟时间相加。

## 3. 在候选服务器上找出最快配置

```bash
lscpu -e=CPU,CORE,SOCKET,NODE
grep Cpus_allowed_list /proc/self/status
cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
"$WORK/build/moss-kernel-bench" 1 9 > "$WORK/kernel.csv"
cmake --build "$WORK/build" --target moss-check-int8
"$WORK/build/moss-check-int8"
"$WORK/build/moss-kernel-bench" 8 3 encoder w7a8 head > "$WORK/encoder.csv"
python "$BENCH/sweep.py" meeting.wav --cli "$CLI" --model "$MODEL" \
  --config 1x4x4 --config 1x8x1 --config 1x8x4 --config 1x8x8 --config 2x4x4 \
  --pin --smt --repeats 3 --repack --kv f16 --cam "$CAM" --cam-workers 8 --cam-threads 1 \
  --amx-encoder int8 --amx-prefill bf16 --hourly-usd 0.184 \
  --out "$WORK/sweep"
```

每项配置的顺序为 **进程数 × 每进程线程数 × 每进程解码槽位**。该例最多用 8 个逻辑 CPU，价格换成实付每机时美元。先加 `--dry-run` 检查计划。Linux 的 `--pin` 每个物理核选一个逻辑 CPU，先按 NUMA 和 socket 排序，再用 taskset 绑核。加 `--smt` 后，按需使用同核的其他线程。若已有 CPU 划分，用 `--pin --cores 0,2,4,6` 指定实际列表，并调整线程数。macOS 去掉 `--pin --smt`。建议每个 NUMA 节点单独跑一轮。容器的允许列表可能大于 CPU 配额。

`sweep.py` 以外部进程启动至 JSON 写完的时间计算成本和目标。直接调用时 `--target-min` 默认为 15。使用 `benchmark.py --preset xeon-8-draft` 时默认传入 3.5。每个配置所有轮次都达标时 `all_within_time_budget` 为真。短录音按时长折算，仅供初筛。仍需确认整场结果和准确率。Linux 的 `sampled_tree_rss_mib` 每 250 ms 采样一次进程树 RSS 之和，可能重复计算共享页并漏掉短时峰值。独占容器可同时记录 `memory.peak`。

每轮打乱配置顺序，保留各次输出和按中位耗时排序的 `summary.csv`。先用 8 至 15 分钟代表片段筛选，再对入围项跑整场。请用全新输出目录分别测试 F16 与 Q8 KV、有无重排。使用 `--textgrid` 时，输入录音须从对应标注第 0 秒开始。不同机器应采用相同的语料、输出完整性检查、权重与音频通道。

`stages.csv` 给出各轮墙钟贡献。编码、预填充、解码取耗时最长的工作进程。声纹与合并一项只计识别结束后的剩余耗时，提前提取声纹的时间已与识别重叠。启动开销和计时残差进入 `other_s`。`worker_gap_s` 是最长和最短进程的时间差。`margin_s` 用按音频时长折算的目标减去最慢一轮。多次复测 `unique_outputs` 大于 1 时，可根据 `segments_sha256` 和 JSON 查找变化。

`measurements.jsonl` 还记录子进程及其已回收后代消耗的 CPU 秒、平均占用逻辑 CPU 数、主缺页次数。Linux 能读取时另记来宾全局 `guest_steal_pct`、所处 cgroup 的 `cgroup_throttled_s` 和 `cgroup_lifetime_peak_mib`。后者跨越该 cgroup 的整个生命周期，可能包括更早的任务。RSS 每 250 毫秒抽样，短峰值可能漏计，共享页可能重复计数。

### 用一次完整结果回放不同槽数

```bash
python "$BENCH/decode_replay.py" "$WORK/hour/int8-bf16/2x4x4-0.json" > "$WORK/slots.csv"
```

把示例路径改为实际那轮输出。脚本从 `profile.chunk_seconds` 读取窗长，支持本分支默认提示和混合 Q8/Q4 模型的完整 120 秒窗或 60 秒窗。带有不足整窗的尾段时会报错。该脚本在原始 JSON 上校验 EOS、每个窗口的生成量、输入分组和记录的活跃槽均值，只导出数值及调度名称。输出列 `total_steps`、`max_worker_steps`、`mean_active` 分别是解码总步数、最忙进程步数、平均活跃槽数。默认每进程每次最多 30 窗，可用 `--group-chunks` 改变假设。GB 各列的计算口径与限制见[一小时回放](../../docs/amx.md)。

### CPU 内核选择

- `--amx-encoder int8 --amx-prefill bf16` 只替换大矩阵。两者可分别省略，或选 `int8`、`int8g`、`bf16`。`--amx-attn` 独立替换 Whisper 自注意力，可与任一大矩阵模式同用。软件仿真构建直接调用 `run.py` 和 `sweep.py` 时需再加 `--simulate-amx`。不要在硬件测试中加此选项。
- 同一输入并排测量合成矩阵时，使用 `"$WORK/build/moss-kernel-bench" 4 3 encoder int8 tile-attn` 或 `"$WORK/build/moss-kernel-bench" 4 3 bf16`。后一条只比较预填充里的 gate/up 投影。测试忽略模型加载，时间只用于阶段筛选。

- `--int8-encoder` 对 Q8_0 编码器 24 层共 96 个投影做 W7A8。运行时保留原始权重，再按每组 128 元素量化，AVX2、AVX-512 VNNI 与 NEON dot 使用同样的缩放和偏移。`--head-attn` 用按头分配的 Whisper 自注意力。加速与误差见[原生 AMD 实验](../../docs/cpu-engine.md)。源码和镜像默认都不开这两项。二者可分别启用或同时启用，`--int8-encoder` 与 `--amx` 互斥。
- `moss-kernel-bench THREADS REPEATS encoder` 测一个真实尺寸的合成编码层，普通与打包布局按相同权重比较。加 `w7a8 head` 切到 Q8_0、仅按头、仅整数投影、二者组合的对照。该模式所有误差以第一行 Q8_0 为参考。`encoder amx` 单独测 AMX，需 CPU 和 OS 支持。每组都先预热，计时不含权重打包。

- 普通模式沿用 ggml。 `--repack` 从 CPU backend 获得 `CPU_REPACK` 缓冲区，额外保存兼容线性权重的打包副本。原权重保留给张量视图与 token 查表。混合文件在 AVX2 上重排 113 个矩阵，约多用 320 MiB。当前版本的 x86 重排内核覆盖 Q4_K 和 Q4_0，纯 Q8_0 或 F16 在 x86 上先去掉 `--repack`。
- `--amx` 与 `--repack` 互斥，实验性使用 ggml 的 AMX INT8 权重布局。需在支持指令集的 Linux Intel 服务器上本地编译，并在 CPU 和操作系统都允许时使用。先运行 `"$WORK/build/moss-kernel-bench" 1 9 amx` 检查可用性、用时与数值误差，再对比真实录音。没有匹配的布局时会报错。编译通过不代表原生性能已验证。AVX2 通用二进制不会在新机器上自动增加 AMX 指令。
- `kernel.cpp` 对单层 1024 × 6144 的合并 FFN 投影做驻留内存测试，输入行数是 1、2、4、8、128。计时前运行一次，`relative_l2` 表示打包与普通同精度权重输出的相对误差。单层时间受缓存命中、抢占和线程调度影响，不可直接外推端到端时间。
- 如需官方模型对照，先在独立环境安装本仓库的 `torch-runtime` 和声纹依赖，下载并审查包含 Python 文件的完整 HF 快照，再将 `$HF` 指向该快照。此路径会运行模型代码。用 `python "$BENCH/hf_cpu.py" short.wav --model "$HF" --threads 8 --dtype fp32` 测官方 Transformers FP32 基线。将参数换为 `bf16` 可绕开应用层的强制 FP32。先确认主机有高效 BF16 指令，检查真实算子，再比较速度和质量。长会议加 `--cam "$CAM" --meeting-out "$WORK/hf-m0.json"`，默认每 120 秒生成一次，每窗上限为 2,880 个词元。复现早期 60 秒对照时显式加 `--chunk-sec 60 --max-new 1440`。

单独测 1,024 × 151,936 的共享词表投影可运行 `"$WORK/build/moss-kernel-bench" 4 5 vocab`。它重复 128 行权重构造同样尺寸的矩阵，避免先创建完整的浮点副本。[老款 EPYC 结果](results/oci-vocab.csv)仅适用于对应的 CPU 和进程配置。

## 4. 复现样本与评分

```bash
python "$BENCH/prepare_audio.py" --raw "$WORK/raw" --out "$WORK/wav" --download
python "$BENCH/prepare_audio.py" --raw "$WORK/raw" --out "$WORK/wav" --download --holdout
python "$BENCH/prepare_audio.py" --raw "$WORK/raw" --out "$WORK/wav" --download --continuous
python "$BENCH/run.py" "$WORK/wav/m0.wav" --cli "$CLI" --model "$MODEL" \
  --workers 2 --threads 4 --slots 4 --chunk-sec 60 --kv f16 --repack \
  --cam "$CAM" --link offline --out "$WORK/m0.json"
python "$BENCH/score.py" "$WORK/m0.json" "$WORK/raw/L_R003S01C02.TextGrid"
```

要避免只用一场会议选型，先用 `--sample` 初筛，再换两场录音，每次取前 600 秒。`--sample` 默认取 m0，接受 m0 至 m3。在已运行 `setup.sh` 的环境下执行以下命令，样本标注会自动配对。

```bash
for sample in m2 m3; do
  python "$BENCH/prepare_audio.py" --raw "$WORK/raw" --download \
    --sample "$sample" --out "$WORK/$sample"
  python "$BENCH/benchmark.py" "$WORK" "$WORK/$sample/meeting.wav" "$WORK/$sample-screen" \
    --mode baseline --mode int8-int8 --mode int8-bf16 --mode int8g-bf16 --amx-attn
  python "$BENCH/benchmark.py" "$WORK" "$WORK/$sample/meeting.wav" "$WORK/$sample-ggml" \
    --mode int8-int8 --mode int8-bf16
done
```

[数据集](https://huggingface.co/datasets/AISHELL/AISHELL-4)由脚本固定版本，校验 SHA-256 后取 8 声道输入的第 0 声道、前 1800 秒。m0、m1 分属两场会议，m2、m3 用于独立复测。每次处理一条录音，跨会议不合并说话人。评分按中文单字、连续英文或数字串计数，忽略大小写、标点和空白。总体 CER 与 cpCER 按参考字词数加权，DER 按参考说话人时长加权。

`handy-timing.patch` 仅用于 [Handy 的固定版本](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866) 单请求对照。它推迟 KV 初次分配并打印阶段时间，使用该项目[配套 GGUF](https://huggingface.co/handy-computer/moss-transcribe-diarize-gguf/tree/5780e665a3eb60694e0402ed25b6775ee587681b)。云端小样本命令使用 `--backend cpu --threads 2 --diarize --timestamps segment --kv-type f16 --n-ctx 768`，仅适用该 30 秒切片。不要给长音频沿用如此小的上下文。

`--continuous` 另从 [MS-Bench](https://huggingface.co/datasets/ASLP-lab/MS-Bench/tree/cfdd0f6fca0dd8d4391788a8dd2bd39b08c15ef6) 的 4 人英语对话 S01 取前 3600 秒，输出 `s01-1h.wav`。输入未经拼接，声纹聚类覆盖这一小时。标注文件是 `S01.TextGrid`。评分脚本的 `cer`、`cpcer` 对该文件按连续英文数字串计算，与中文字符错误率分开解释。

用 `python "$BENCH/meeting_report.py" transcript.json reference.TextGrid` 离线复核。输入为 `run.py` 保存的整场 JSON 和同一时间原点的 TextGrid。报告仅含计数与错误率。

- `full` 保留原评分口径，包含插入、删除、替换次数和 DER 的漏检、误检、混淆秒数。重叠语音计入，边界容差为零。
- S01 的 `[laughs]`、`[noise]`、`[inaudible 时间]` 会被普通分词器拆成字词或数字。`lexical` 额外对两侧剔除这些事件字符串后计分，保留同段可辨认的词。DER 仍以原始发言时段为准。
- `lexical_deletions` 把同一次最小编辑距离对齐中的漏词按参考发言归组。短发言指不超过 1 秒。重叠组指该段与别的说话人有交集。没有单词级时间戳，因此交集之外的词也会计入该组。时长和重叠是两种分组方式，各组比例不能相加。
- `overlap_s` 和 `hyp_overlap_s` 分别统计标注和输出中同时有至少两位不同说话人的时长，`shared_overlap_s` 是两者时间上的交集。交集除以标注重叠时长可估计重叠检测的召回率，不要求身份正确。`overlap_speaker_s` 和 `local_missed_during_overlap_s` 则按人秒累计。
- 若标注结束早于音频，另报 `annotated`。它排除整段都在标注末端之后的预测，对横跨末端的段只裁时间、保留该段文字。报告列出两类段数。原始转写和基准计时不变。

连续中文压力测试使用 [LongAudioSpan 的三条长录音](https://huggingface.co/datasets/holvan/LongAudioSpan/blob/4c9956be3e4fb99e9050b7f09d059786cc789916/metadata/media/native/L.jsonl)。请遵守[研究评测用途和音频限制](https://huggingface.co/datasets/holvan/LongAudioSpan#license-and-data-use)。本包不分发这些录音或转写。已有获准使用的原始文件时，在仓库根目录指定解出的原始 FLAC 目录，按整秒偏移截取。校验值见[003](results/m3-zh-hour.json)和[054、055](results/m3-zh-multi.json)。

```bash
python - audio/native "$WORK" <<'PY'
import hashlib
import sys
from pathlib import Path
import soundfile as sf

root, dest = map(Path, sys.argv[1:])
for code, start in [("003", 0), ("054", 1920), ("055", 0)]:
    path = dest / f"cn-{code}-1h.wav"
    with sf.SoundFile(root / f"L_ZH_{code}.flac") as src:
        assert (src.samplerate, src.channels, src.subtype) == (16000, 1, "PCM_16")
        assert src.frames >= (start + 3600) * 16000
        src.seek(start * 16000)
        with sf.SoundFile(path, "x", 16000, 1, subtype="PCM_16") as out:
            for _ in range(120):
                out.write(src.read(30 * 16000, dtype="int16"))
    with path.open("rb") as f:
        print(code, hashlib.file_digest(f, "sha256").hexdigest())
PY
zh_hour() {
  local file=$1
  local name=$2
  shift 2
  python "$BENCH/sweep.py" "$WORK/cn-$file-1h.wav" --cli "$CLI" --model "$MODEL" \
    --config 2x4x4 --cam "$CAM" --cam-workers 8 --cam-threads 1 --repack \
    --out "$WORK/$name" "$@"
}
zh_hour 003 zh-interleave --schedule interleave --repeats 3
zh_hour 055 zh-055 --repeats 3
zh_hour 054 zh-054 --repeats 1
zh_hour 055 zh-055-fast --repeats 1 --int8-encoder --head-attn
```

## 5. 制作可搬运的 amd64 镜像

以下在本地 Docker 中编译 Linux AVX2、AVX-512 VNNI/BF16 和 AMX INT8 三套程序。编译容器使用宿主架构，支持 x86-64 主机和 Apple Silicon。只在本地构建，默认不推送。需要在有模型使用权限的环境操作。

```bash
# 沿用第 1 节生成的 WORK/source。如仅做交叉编译，可使用
# SOURCE_ONLY=1 bash "$BENCH/build.sh" "$WORK"
docker build -t moss-x86-builder:local -f "$BENCH/Dockerfile.cross" "$BENCH"
mkdir "$WORK/bin"
docker run --rm --network none \
  -v "$WORK/source:/src:ro" -v "$WORK/bin:/out" \
  -v "$BENCH/compile-x86.sh:/build.sh:ro" \
  moss-x86-builder:local sh /build.sh /src /out

bash "$BENCH/bundle.sh" "$WORK/source" "$WORK/bin" "$MODEL" "$CAM" "$WORK/linux"
mkdir "$WORK/linux/wheels"
docker run --rm --platform linux/amd64 -v "$WORK/linux:/bundle" \
  python:3.12-slim-bookworm python -m pip download --disable-pip-version-check \
  --no-cache-dir --only-binary=:all: --require-hashes \
  -r /bundle/requirements-linux.txt -d /bundle/wheels
docker build --network none --platform linux/amd64 -t moss-cpu:8vcpu "$WORK/linux"
docker save -o "$WORK/moss-cpu-8vcpu.tar" moss-cpu:8vcpu
python "$BENCH/image_ids.py" "$WORK/moss-cpu-8vcpu.tar" > "$WORK/moss-cpu-8vcpu.id"
cp "$BENCH/verify-8vcpu.sh" "$BENCH/review.py" "$WORK/"
```

[镜像内运行及 8 vCPU 验收](linux.md)。原生部署请让选择器根据实际硬件选指令集。仅在支持 AVX2 转译的 OrbStack 上做功能测试时，容器的 CPU flags 可能缺失，可显式使用 `-e MOSS_TRANSLATED_TEST=1`。该模式强制 AVX2，不得将耗时作为云机原生数据。

使用支持 `COPY --chmod` 的 Docker BuildKit。`setup.sh` 生成的权重在宿主机上可保持仅所有者可读。镜像内的副本对容器用户只读，构建过程使用 UID 10001 核对全部文件的 SHA-256 及推理程序的执行权限。更新 Dockerfile 后需在新目录重新运行 `bundle.sh`，确保校验清单随之更新。

打包时从最终的 tar 提取 Linux amd64 镜像对应的配置、清单和索引摘要。重新载入后，Docker 使用的 ID 可能和构建时不同，按平台导出时尤其容易遇到。若重新导出 tar，先用上面的 `image_ids.py` 更新同目录的 ID 文件。脚本兼容之前仅有一行的 ID 文件。

将 `verify-8vcpu.sh` 与导出的 `moss-cpu-8vcpu.tar`、`moss-cpu-8vcpu.id` 放在同一目录，可直接用 `bash verify-8vcpu.sh meeting.wav new-result`，默认测试一次 2×4×4。脚本按 ID 复用已载入的镜像，缺少 ID 文件时按标签选择。默认带 `--pin --smt`，传 `--no-pin` 可取消绑核。`--cores` 显式指定次序时自动用 `--pin`。同名 `.TextGrid` 会自动挂载并在计时结束后评分。结果保存在 `new-result/bench/`。测试镜像离线启动，不连接任何云厂商 API。

## 6. 通过 Kubernetes 验证

[Job 模板](job.yaml)用于在已装有离线镜像的 Linux amd64 节点上跑同一套 `sweep`。它不包含分发镜像的逻辑，不连接云账号，也不创建存储。模板运行一次，先根据测试环境修改以下部分。

- 在目标节点的容器运行时预载 `moss-cpu:8vcpu`，核对镜像 ID。默认 `imagePullPolicy: Never`。Pod 使用非 root UID 和 GID 10001，根文件系统只读，不挂载服务账号令牌。
- 将 `moss-benchmark-input` 替换成已有输入 PVC，确认根目录包含可读的 `meeting.wav`。将 `moss-benchmark-results` 换成该 UID 可写的独立输出 PVC。结果写入输出卷的 `<Pod UID>/bench/`。在参数列表末尾添加 `--textgrid` 和 `/input/meeting.TextGrid` 可在计时后评分。
- 请求和限制均为 8 CPU、12 GiB。12 GiB 是给这套配置起测的容器限额，节点仍按 32 GB 规格选择。检查节点的可分配量和已分配量。标称 8 vCPU 的节点扣除系统预留后可能无法调度请求 8 CPU 的 Pod。这时优先在独立 8 vCPU 实例上用 Docker 做验收。在更大节点使用相同配额仅作补充对照。CPU 独占还取决于 [CPU Manager 策略](https://kubernetes.io/docs/tasks/administer-cluster/cpu-management-policies/)。
- 原生验收保持 `amd64` 选择条件且不设置转译标志。修改 `--repeats` 后面的次数可做多轮计时。仅在已确认的集群和命名空间应用模板。使用前可执行 `kubectl create --dry-run=server -f "$BENCH/job.yaml"` 校验，真实运行时取掉 `--dry-run=server`。默认不自动重试，结果目录包含转写文本。
