# MOSS 转写、说话人匹配与 CPU 推理源码导读

MOSS 在一次生成中写出时间、说话人编号和正文。`amx-cpu` 的独立 CPU 引擎把长录音分窗并行生成。每个窗口有各自的上下文，跨窗编号由 CAM++ 声纹和聚类结果统一。

[CPU 快速开始](../benchmarks/cpu/README.md) · [AMX 实测](amx.md) · [评分和测量记录](../benchmarks/cpu/results/README.md)

## 1　从哪里开始读

| 要弄清的问题 | 入口 | 输出或下一步 |
|---|---|---|
| 本地音视频怎样变成字幕 | [app/cli.py](../moss_transcribe_diarize/app/cli.py#L47) | HF 或 vLLM → 原文、片段 JSON、SRT、ASS，可选 FFmpeg 烧录 |
| 浏览器任务怎样执行 | [server.py](../moss_transcribe_diarize/app/server.py#L109) → [jobs.py](../moss_transcribe_diarize/app/jobs.py#L350) | 上传后入队，转写完成进 `waiting_review`，渲染后进 `done` |
| 本地模型怎样理解声音 | [inference_utils.py](../moss_transcribe_diarize/inference_utils.py#L159) → [处理器](../moss_transcribe_diarize/processing_moss_transcribe_diarize.py#L216) → [模型](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L205) | 把语音投影到文本嵌入空间，整条音频调用一次 `generate` |
| 怎样用独立 CPU 引擎转写 | [run.py](../benchmarks/cpu/run.py) → [cpu_main.cpp](../benchmarks/cpu/cpu_main.cpp) → [speaker.py](../benchmarks/cpu/speaker.py#L152) | 每窗局部片段 → 全场 JSON，声纹按需启用 |
| 怎么对比不同加速方案 | [benchmark.py](../benchmarks/cpu/benchmark.py) → [sweep.py](../benchmarks/cpu/sweep.py) → [review.py](../benchmarks/cpu/review.py) | 相同音频、不同配置的耗时、完整性和可选参考评分 |
| 如何训练 | [finetune.py](../finetune.py#L46) | JSONL → 提示和音频加目标文本 → 监督微调 |

**`mtd-subtitle --device cpu` 仍然走 PyTorch FP32。** 想调试 AMX，从 `run.py` 和 `cpu_main.cpp` 开始。

[ModelRunner](../moss_transcribe_diarize/app/model_runner.py#L127) 首次请求才加载模型，同一实例用锁串行执行。CUDA 环境有对应依赖时先尝试 FlashAttention-2，失败后按 SDPA、eager 的顺序回退。Web 的生成进度按已输出 token 数和预算估算，无法据此定位当前音频时间。

[VllmRunner](../moss_transcribe_diarize/app/vllm_runner.py#L51) 在本地把媒体转换为 WAV，通过 multipart 把音频发往配置的 `/v1/audio/transcriptions` 端点，支持 SSE 和普通 JSON。它转发输出预算，忽略本地 `max_length`。两种后端最终都返回 `TranscriptionResult`，后续的解析、编辑和导出共用同一套逻辑。

## 2　跟着 125 秒音频走一次

以单声道 16 kHz 为例，原始音频共 2,000,000 个采样点。下面的时间维度来自本地合成输入验证，网络宽度采用[正式模型配置](../moss_transcribe_diarize/configuration_moss_transcribe_diarize.py#L23)。

| 步骤 | 数据形状或数值 | 为什么 |
|---|---|---|
| [切声学块](../moss_transcribe_diarize/processing_moss_transcribe_diarize.py#L51) | 30、30、30、30、5 秒 | 尾块补到 30 秒。先算真实长度，再补零 |
| [提取 log-Mel](../moss_transcribe_diarize/processing_moss_transcribe_diarize.py#L72) | `[5, 80, 3000]` | 每 160 个采样点一步，每秒 100 帧 |
| [Whisper 编码](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L119) | `[5, 1500, 1024]` | 卷积将时间长度减半，24 层编码器在各块内部计算注意力 |
| [去除填充并重组](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L132) | 每块有效音频位置 `[375, 375, 375, 375, 63]` | 每个位置对应 160 × 2 × 4 = 1,280 个采样点，按块向上取整 |
| [合帧与投影](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L26) | `[1, 1563, 4096] → [1, 1563, 1024]` | 每 4 帧沿通道拼接。两层线性变换之间用 SiLU，末尾做 LayerNorm。`VQAdaptor` 在这里没有离散码本 |
| [注入提示](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L182) | 替换 1,563 个音频占位，数字和提示词另计 | `masked_scatter` 把连续向量写到 `audio_token_id` 的位置 |
| [Qwen3 生成](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L251) | 28 层，自回归生成，词表 151,936 | 输入嵌入和输出投影共用权重，解码出形如 `[0.50][S01]你好[1.20]` 的文本 |

**关键约束**　`audio_feature_lengths` 指每个声学块的有效音频位置数。`audio_chunk_mapping` 指这些块各属于批中的哪条音频。本例后者为 `[0, 0, 0, 0, 0]`。处理器按归属累加长度，展开模板里唯一的 `<|audio_pad|>`。模型按同一顺序拼回特征，核对占位总数后再写入。改合帧比例时应同时检查 [`time_merge`](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L85)、[写死的 `token_len * 4`](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L137)、适配器输入宽度和每秒音频位置数。

**时间标记**　[处理器构造函数](../moss_transcribe_diarize/processing_moss_transcribe_diarize.py#L134)默认间隔 2 秒。[CPU 转换脚本指定的快照](../benchmarks/cpu/prepare_models.py#L10)经校验为 5 秒。两者都允许在音频向量之间插入表示秒数的数字 token。每秒 12.5 个音频位置，5 秒的步长经 `int` 截为 62。用局部 Python 与固定上游的 [C++ 实现](https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/src/audio_span.cpp#L20) 对照，60 秒标记均在第 744 个音频位置之后，末尾还有 6 个位置。这个差值描述输入排列，不能直接当成字幕偏移量。实际起止时间由模型生成。

**缓存验证**　用单层、隐藏维度 16 的随机初始化小模型，输入上述音频特征和人工构造的占位序列，强制生成 3 个 token。开启 KV 缓存，Whisper 执行 1 次，语言模型三次输入长度为 `1565 → 1 → 1`。关闭缓存，Whisper 执行 3 次，输入长度为 `1565 → 1566 → 1567`。这里的 1,565 只包含音频和两个测试 token。对应条件在 [`prepare_inputs_for_generation`](../moss_transcribe_diarize/modeling_moss_transcribe_diarize.py#L351)。

## 3　在哪里切窗，决定了谁能看到前文

| 处理层次 | 125 秒的例子 | 影响 |
|---|---|---|
| Whisper 声学块 | 5 块，每块按 30 秒计算 | 编码工作量按块计，最后 5 秒也要算一整块 |
| 原应用 HF 解码 | 1 个上下文，1,563 个音频位置 | Qwen3 可利用全场前文，KV 随输入与输出长度增长 |
| CPU 默认解码窗 | 两个上下文，120 秒和 5 秒各有 1,500 和 63 个音频位置 | 每窗时间从零开始，编号可重置。跨窗句子可能在切点断开 |
| CPU 预填充块 | 默认每批至多 512 行，120 秒的 1,638 行提示分为 512、512、512 和 102 | 同窗内连续写入同一份 KV，只有最后一块算首个输出 token |
| CPU 解码槽 | `2×4×4`、连续调度时两个进程各得到 1 窗 | 每个进程最多 4 槽，每槽持有独立历史，开始时共有 2 个活跃槽 |

[`plan`](../benchmarks/cpu/run.py) 用采样点区间分配工作。默认连续划分，`--schedule interleave` 将相邻窗口轮流分给不同进程。`--schedule activity` 预读完整窗口，统计能量高于背景阈值的 20 毫秒帧数，再按帧数降序分配，每轮反转进程顺序。估计工作量不依赖标注，不足一窗的尾段保留在所属进程末尾。所有音频都会送进模型。

`xeon-8-draft` 默认用 `--schedule balanced`。例如 5 个完整窗外加一个短窗，两个进程各收 3 窗，其中一个进程的总音频更短。如果按平均活跃度估算的尾窗缺口大于各完整窗的绝对偏差之和，程序就按包含活跃帧的 100 毫秒区间数排序，把最繁忙的两个完整窗与短窗交给同一进程。其余情况按 `activity` 的顺序分配。进程结束后，仍按原始起点还原时间线，再做全场声纹匹配。

每次启动 CLI 默认最多处理 30 窗，超过后再启动并重新加载模型。[`worker`](../benchmarks/cpu/run.py) 传入 WAV、明确的 `MTD_*` 环境变量和命令行参数。只有按原序处理整个文件时才能直接传入源 WAV。C++ 在临时 WAV 内从零计时，Python [核对长度、结束标记和相对偏移](../benchmarks/cpu/run.py) 后替换为原录音的起点，在匹配说话人之前恢复时间顺序。

注意三个入口的默认值。直接运行 [`run.py`](../benchmarks/cpu/run.py) 为 1 进程 × 8 线程 × 1 槽，未指定 `--cam` 时保留局部编号。直接调用 [C++ CLI](../benchmarks/cpu/cpu_main.cpp) 默认 4 槽。[`benchmark.py`](../benchmarks/cpu/benchmark.py) 默认 2 进程 × 4 线程 × 4 槽，开启权重重排和 CAM++。另有 [`hf_cpu.py`](../benchmarks/cpu/hf_cpu.py#L24) 给 HF 加相同的分窗及声纹匹配，专用于公平对照。

## 4　独立 CPU 引擎怎样工作

[`build.sh`](../benchmarks/cpu/build.sh#L15) 从固定提交导出 LocalAI 的 `moss-transcribe.cpp` 和 ggml，应用[转换器补丁](../benchmarks/cpu/converter.patch)和[可选的 SIMD Mel 路径](../benchmarks/cpu/mel.patch)，用本分支的 `cpu_main.cpp` 替换上游 CLI。模型加载、标量 Mel、适配器、分词器和 C++ 文本解析来自上游。单看本仓库会找不到 `mt::build_input_ids`、`mt::parse_transcript` 等实现。组装后的源码位于构建工作目录的 `source/`。

### 权重、编码、预填充和逐步解码

1. [`Weights::fuse`](../benchmarks/cpu/cpu_weights.hpp) 合并两套网络的 Q/K/V 矩阵，再合并 Qwen3 的 gate/up。`raw` 保留查表需要的权重，`linear` 可换成适合矩阵乘的重排副本。默认混合 GGUF 中，编码器和适配器的目标线性层用 Q8_0，语言模型和共享词表用 Q4_0。
2. [`Audio::prompt`](../benchmarks/cpu/cpu_audio.hpp) 按 30 秒切块。`--bwin 2` 可合批计算两个声学块，注意力仍各自独立。编码后按真实长度保留有效部分，适配器完成合帧投影，再与模板嵌入融合。
3. [`Decoder::prefill`](../benchmarks/cpu/cpu_decode.hpp) 将槽位偏移重置为 0，逐块写入提示。末块只对最后一行做词表投影。每个进程依次完成各槽的初始编码和预填充，随后才批量解码。
4. [`Graph::run`](../benchmarks/cpu/cpu_decode.hpp) 默认将 K/V 写入 `slot × capacity + position`，按槽构建因果掩码。开启成对查询时改用 `(slot × heads + head) × capacity + position`，单头相邻时间点的间距从 2,048 字节降至 256 字节。各槽共享权重和线程池，读取各自的 K/V。F16 的每个位置占 28 层 × 2 份 × 8 个 KV 头 × 128 维 × 2 字节 = 112 KiB。每槽容量 2,048 时，4 槽的 KV 共 896 MiB。
5. [`advance`](../benchmarks/cpu/cpu_decode.hpp) 每步输入每个活跃槽的一个 token，贪心选出下一个。默认路径在活跃槽数和按 64 向上对齐的上下文长度不变时复用计算图。缓存容量不足时重新分配、复制并重建图。
6. [`transcribe` 主循环](../benchmarks/cpu/cpu_main.cpp) 在遇到 EOS 时给空槽补入下一窗。队列耗尽后把最后一个活跃槽的 KV、位置和待消费 token 移到空位。最终按原始窗序输出。触及生成上限会留下 `eos=0`，Python 将本轮判为失败。

### 一次验证多个位置

`--preset xeon-8-draft` 在逐步解码上加了可选的格式提议。假设某窗已经输出了开始时间 `[12.34`，[FormatDraft](../benchmarks/cpu/cpu_draft.hpp) 可提议三个 token，即 `]`、`[S` 和 `0`。模型在前缀后实际生成的 token 边界可能和把整段字符串重新编码的结果不同。时间数字也只从本窗已经确认的时间提议。

同一槽位通过一次前向计算验证这些候选。每行只读自己和之前的历史，第一行预测第一个候选，全部通过时末行还能给出下一个 token。若第三个候选被模型否决，主循环只接受前两个和模型给出的替代 token。下次计算从替代位置继续，覆盖任何被否决的 KV。模型仍可生成十号或更高的编号，整场人数由后续声纹匹配决定。

[Verify](../benchmarks/cpu/cpu_verify.hpp) 让相邻查询按块读取同一段 F16 历史，保持逐步路径的 FP32 归约顺序。逻辑槽位通过索引定位物理缓存，移除槽位时交换索引即可。计算图按总行数复用。运行记录包含 `verify_groups`、`verify_rows`、`draft_proposed` 和 `draft_accepted`。正常结束时，生成量等于组数加接受数，实际计算行数等于组数加提议数。只有把相同输入交给两条路径，配合 `--trace-tokens` 和离线 `--require-identical` 复核，才能判断这些录音的输出是否一致。

### 如何控制缓存占用

同时启用格式校验和 `--huge-kv` 时，[解码器](../benchmarks/cpu/cpu_decode.hpp)一次预留完整的 F16 缓冲区。120 秒默认窗允许 1,808 个提示位置和 2,880 个生成位置，按 256 对齐后每个头预留 4,864 个位置。初始相邻头只间隔 3,584 个位置，少触碰暂时用不到的页面。这里的间隔不会截断输出。

一旦某个窗口连同本次候选跨过初始间隔，程序释放引用旧布局的计算图，按物理地址从高到低原地移动活跃前缀，再按完整间隔重建图。只有已经确认的前缀会移动。日志中的 `kv_initial_stride`、`kv_reserved_stride` 和 `kv_expanded` 可用来复核。Linux 是否满足透明大页请求取决于来宾配置和当时的可用内存。

### AMX 究竟在哪一步生效

| 开关 | 真正被替换的运算 | 源码 |
|---|---|---|
| `--amx-encoder` | Whisper 每层 QKV、输出、FFN 两次投影，24 × 4 = 96 个矩阵 | [构造阶段](../benchmarks/cpu/cpu_weights.hpp) · [编码调用](../benchmarks/cpu/cpu_audio.hpp) |
| `--amx-prefill` | Qwen3 每层 QKV、输出、gate/up、down，28 × 4 = 112 个矩阵。只接收至少 16 行的预填充块 | [分派条件](../benchmarks/cpu/cpu_weights.hpp) |
| `--amx-attn` | Whisper 非因果注意力的 QKᵀ 和概率乘 V。BF16 输入，FP32 累加和 softmax，按 32 行处理并屏蔽补齐的键 | [注意力实现](../benchmarks/cpu/amx_attention.hpp) |
| `--amx-prefill-attn` | Qwen3 预填充的因果注意力。每对查询头共享一份 K/V 打包，只算有效前缀，按行屏蔽未来位置 | [注意力实现](../benchmarks/cpu/amx_attention.hpp) · [解码图](../benchmarks/cpu/cpu_decode.hpp) |
| `--simd-mel` | 用 AVX-512 并行处理独立的音频帧，保留原有加法顺序。可以用 `check-mel` 和标量结果逐位比较 | [Mel 特征](../benchmarks/cpu/cpu_mel.hpp) |
| `--simd-gelu` | AVX-512 的偏置加 GELU。与 AMX 编码投影组合时，每个线程在临时行上计算激活，随后直接打包给 FFN 的第二次投影 | [激活与打包](../benchmarks/cpu/cpu_gelu.hpp) |
| `--amx` | ggml 自带的 AMX 权重布局，和自定义 AMX 开关互斥 | [参数校验](../benchmarks/cpu/run.py) · [权重重排](../benchmarks/cpu/cpu_weights.hpp) |

**逐 token 解码用哪些内核？** 预填充通常一次处理数百行，可复用打包后的权重。逐步解码每槽 1 行，格式验证每槽 1 至 4 行，每进程最多 [16 槽](../benchmarks/cpu/cpu_main.cpp)。同批最多验证 32 行，均不计入 AMX 预填充。默认用 ggml 计算语言层、词表投影及 Flash Attention。加 `--vnni-decode` 后，[VNNI 内核](../benchmarks/cpu/cpu_vnni.hpp)按 16 个输出通道重排 Q4_0 系数，用 Q8_0 激活计算全部 113 个投影。每个 32 元素块只需一次零点校正，累加器保留 FP32。每组 256 字节系数和 32 字节尺度分别连续存放，使 64 字节载入不跨缓存行，权重总字节数不变。多批激活按约 128 KiB 的权重条带交替计算，减少重读整张词表的流量。

加 `--paired-gqa` 时，[成对查询实现](../benchmarks/cpu/cpu_gqa.hpp)用每个 KV 头同时服务两个查询头。它只在逐 token 解码阶段启用，要求 F16 KV，按各槽的有效位置读取历史，不再为每个槽构建掩码。[`gqa_evidence`](../benchmarks/cpu/run.py) 按实际计算的行数核对每行 28 层 × 8 个 KV 头，共 224 次查询对计算。启用格式验证后，被否决的候选也会产生计算量。判断收益时要同时看活跃槽数、KV 长度、输出 token 数和总时间。

[AVX-512F 与 DQ 路径](../benchmarks/cpu/cpu_gqa.hpp#L155)一次对八个位置计算两行分数，按原有加法顺序归约，剩余位置逐个计算。两行结果各占八个向量寄存器，按时间顺序累加值向量。[自检](../benchmarks/cpu/test_gqa.cpp)同时比较旧路径与新路径的浮点位模式，并用独立 FP64 算法检查完整注意力输出。[AMX 注意力](../benchmarks/cpu/amx_attention.hpp)的键、值、概率和分数按 64 字节对齐，尾块补零。

`--static-kv` 启动时预留最大上下文。F16 缓存配合 AMX 预填充注意力和成对解码时，内核只读取已写的有效前缀，槽位移动也只复制有效行。这个组合可[省去整块清零](../benchmarks/cpu/cpu_decode.hpp)，降低短窗口实际驻留的内存。Linux 下还可用 `--huge-kv` 请求透明大页。内核可能忽略请求，分配大页还可能增加驻留内存。[槽位测试](../benchmarks/cpu/check_slots.py)对比动态与固定分配，使用三个窗口填充两个槽，并改变第二个槽的内容。

再加 `--vnni-gqa` 会改变解码精度。[紧凑缓存](../benchmarks/cpu/cpu_gqa_int8.hpp)为每个进程复用一个 F16 预填充槽。每层的有效前缀随后写入目标槽，每个头把 16 个相邻位置的键排成 VNNI 整数点积所需的字节顺序。每头每位置存 256 个有符号字节、2 个 FP32 尺度和 1 个整数校正项，共 268 字节。每个位置约 58.6 KiB，另计临时槽和填充。槽位压紧只交换持有缓存的对象。[`compact_evidence`](../benchmarks/cpu/run.py) 分别核对写入的前缀和生成的查询对。数值自检只验证量化后的运算，整场还需检查文本、说话人和裁剪前时间戳。

[`Projection`](../benchmarks/cpu/amx_projection.hpp#L81) 在加载阶段把 GGUF 权重逐行解量化再打包。`int8` 按整行缩放，`int8g` 按 256 通道分组。`bf16` 无法恢复先前写入 Q4/Q8 时损失的信息。[`Session::multiply`](../benchmarks/cpu/amx_ops.hpp#L75) 使用 8 个 tile 计算 32 × 32 输出，INT8 或 BF16 每次分别沿归约维处理 64 或 32 个值。按[记录的打包字节数](../benchmarks/cpu/results/amx-quality.csv#L7)，双 INT8 每进程额外占约 710 MiB，双 BF16 占 1,416 MiB，另计原模型、融合副本、KV 和工作区。

**如何确认开关真的生效？** [`Stage` 析构时](../benchmarks/cpu/amx_model.hpp#L37) 汇报矩阵使用数、调用数、行数及字节。[`tile_evidence`](../benchmarks/cpu/run.py) 校验硬件或仿真身份、格式和计数。[600 秒双 INT8 记录](../benchmarks/cpu/results/amx-quality.csv#L7)里，20 个 30 秒块 × 96 得 1,920 次编码投影。10 个 60 秒窗 × 2 个预填充块 × 112 得 2,240 次预填充投影。两个数字均与记录一致。该组注意力仍为 ggml。

## 5　说话人、时间戳和字幕怎样还原

同一位发言人在第一窗叫 `S01`，第二窗可能变成 `S02`。只按数字合并会把人弄混。CPU 代码先完成所有窗口的转写，再执行以下处理。

- [`clean_audio`](../benchmarks/cpu/speaker.py) 按窗口和局部编号收集语音。先合并本人的重叠区间，再尽量剔除其他人的发言及两侧各 0.1 秒，只拼接至少 0.25 秒的净语音。净语音不足半秒时改取本人最长的原始发言。
- [`CamPlus.extract`](../benchmarks/cpu/speaker.py) 从整窗的净语音中取最多 3 个约 3 秒的片段，计算 80 维滤波器组特征，用 ONNX 提取 192 维声纹并归一化。短应答可循环补齐到模型输入长度，聚类仍按实际发言时长判断。
- [`cluster`](../benchmarks/cpu/speaker.py) 默认以累计至少 5 秒的局部声轨建簇，按余弦距离做平均连接，默认距离阈值为 0.45。若两组人反复在同窗被区分开，程序会复核合并决定。长声轨不足两条时先做顺序匹配。
- [`--link recurrent`](../benchmarks/cpu/README.md) 是启用 CAM++ 后的默认方式。它利用其他窗口的独立声纹复核重复编号、孤立来宾和短回答。只有两窗含有效声纹且同窗的不同编号被合并时，程序会复核顺序匹配或长声轨聚类的结果。即使短回答不足 2 秒，两窗的声纹只要全部逐一对应、没有竞争且每对累计时长和相似度都足够，仍可分开。没有足够的语音、两人音色过于接近或局部发言已混在一起时仍可能分错。全局编号只在当前录音中有效，推理不需要预设人数。
- 两个窗口中初次匹配丢失短回答时，仅在有连续 30 秒数字零结尾的录音上尝试从发言更完整的一窗重新顺序匹配。程序还会按数字静音分隔核对完整发言、开头与结尾。证据矛盾时保留原分组。普通停顿和背景噪音不会满足条件。
- [`merge`](../benchmarks/cpu/run.py) 把片段裁到窗内，再加上原始偏移。以第二个 60 秒窗为例，`[59.12, 60.02]` 变为 `[119.12, 120.00]`。有单句更正时优先取该句的归属，其次取局部编号映射。未开声纹或映射缺失时保留带窗口前缀的编号，如 `C0001-S02`。启用声纹后缺失的映射会增加 `unmatched_segments`，应当复核。

原应用另有[逐字符解析器](../moss_transcribe_diarize/transcript_parser.py#L19)。读到候选结束时间后，等待下一个 `[` 或 `close()` 才提交片段，这样正文中的部分数字方括号能保留。CLI 和 Web 都显式传入 [`postprocess=False`](../moss_transcribe_diarize/app/jobs.py#L395)，保留原始分段。[ASS 导出](../moss_transcribe_diarize/subtitle/export.py#L65) 通过不同垂直位置显示重叠发言。Web 每个 `JobManager` 有一个后台工作线程，重启后中断任务标为失败，已保存片段可直接编辑和重新渲染。

**若要让 Web 使用这套 CPU 引擎**，适合从 [`JobManager._process_job`](../moss_transcribe_diarize/app/jobs.py#L375) 接收结果的地方改起。目前它读取 `TranscriptionResult.text` 再解析，而 CPU 已产出按全场时间排序的 `segments`。优先保留结构化片段、局部编号和异常信息。还要处理非 WAV 转码、进度口径和自定义提示。C++ 目前使用 GGUF 内的默认提示和贪心解码。此处是接入建议，当前分支尚未提供该入口。

## 6　质量和速度如何判断

[评分实现](../benchmarks/cpu/score.py#L41) 按汉字、连续字母数字串计数。CER 按时间拼接比较文本。cpCER 按人拼接后求使编辑距离最小的说话人对应关系，重叠发言时它可以低于 CER。DER 按时间计算漏检、误检和说话人混淆，包含重叠语音，边界容差为零。评测还会核对全文件与标注范围内的标签数，以及按发言时间一对一配对后有多少人的发言时段有交集。这个配对与 cpCER 的最优配对可能不同，两者都不会改变实际输出。

| 仓库记录 | CER | cpCER | DER | 可支持的结论 |
|---|---:|---:|---:|---|
| [600 秒宿主 CPU 基线](../benchmarks/cpu/results/amx-quality.csv#L2) | 14.874% | 14.316% | 11.049% | 同一段 AISHELL-4 中文音频，10 窗、4 名说话人 |
| [同一输入，双 INT8 仿真](../benchmarks/cpu/results/amx-quality.csv#L7) | 15.002% | 14.445% | 11.171% | CER 增加 0.128 个百分点。单场数据不足以推断其他录音的质量 |

[早期 M3 Max 原型](../docs/cpu-performance.md#L26)曾将两场各 30 分钟会议的合计用时从 1,124.55 秒降到 234.88 秒。按[最慢进程分解](../benchmarks/cpu/results/m3-stages.csv#L2)，编码和预填充合计占约 70%，解释了优先优化这两段的原因。缩短到 30 秒窗只省 14.50 秒，却把 cpCER 从 19.54% 提到 23.68%。该原型使用旧版声纹实现，Xeon 上的性能需单独测量。

**怎样验收整场速度？** 在 8 vCPU、32 GB 上计时单条连续一小时会议，包含加载、切窗、转写、声纹、合并和写盘。[`outer_wall_s`](../benchmarks/cpu/sweep.py) 记录外层耗时，参考评分另计。并发进程的 `sum_*_s` 有重叠。[计时检查](../benchmarks/cpu/benchmark.py)先核对运行环境和输出完整性。符合条件时，`hour_within_210s` 和 `hour_within_900s` 分别用最慢一轮判断能否在 3 分 30 秒和 15 分钟内完成。内存、复测次数和准确率需另行核对。参见 [Xeon 计时、原始越界和质量复测](amx.md#xeon-连续一小时实测)。

[按质量选窗](../benchmarks/cpu/choose_meeting.py)在推理结束后才读取标注。先核对哈希、窗口、时间戳、结束标记和匹配计数，再核对完整输出及标注覆盖区间内的实际人数。两项均符合参考人数且每位参考说话人经配对后至少有一段发言时间交集的完整结果才参与文字、说话人错误和耗时比较。用于选窗的录音属于调参数据。

## 7　已验证的边界与排查顺序

| 现象 | 本地复现或源码依据 | 首先检查 |
|---|---|---|
| HF 长音频尾句缺失 | [默认生成上限](../moss_transcribe_diarize/app/cli.py#L39) 2,048。给解析器一条完整发言加一条未闭合发言，只保留第一条 | 对比 `raw_transcript.txt` 和 `segments.json`，查生成数及 EOS。加大 `max_length` 不会自动提高输出预算 |
| 窗口边界的极短片段 | [`merge`](../benchmarks/cpu/run.py) 处理 60 秒窗内的 `[60.00, 60.01]` 时会裁去整段 | 即使越界不足 10 毫秒，零长度区间也会计入 `dropped_segments`。查看 `timestamp_anomalies` 中的原始时间 |
| 同一个人跨窗换号 | 局部编号会重置，声纹相似或证据不足时仍可能误并或误拆 | 核对 `local_speaker`、`speaker` 和净发言时长。若 `unmatched_segments` 非零，检查保留窗口前缀的片段。人数正确时也要检查逐人对应 |
| 改了本地模型代码却无变化 | [模型](../moss_transcribe_diarize/app/model_runner.py#L33)与[处理器](../moss_transcribe_diarize/app/model_runner.py#L191)通过 Auto 类和 `trust_remote_code=True` 加载 | 对照运行时类的模块路径及模型快照，确认实际加载哪份实现 |
| 加速开关开了但耗时未降 | 预填充小尾块会走常规运算，独立解码批量也受槽数限制 | 核对 `amx_stages`、`mean_active_slots`、`worker_gap_s`、输出 token 总数和峰值内存 |

### 微调和推理怎样对应

[`ConversationDataset`](../finetune.py#L46) 要求每条记录依次包含用户文本、用户音频和助手文本。[`DataCollator`](../finetune.py#L81) 混成单声道、按需重采样，把提示、目标和 EOS 组合起来。它用同一套音频展开规则定位目标起点，将提示、音频位置及批内补齐的标签置为 `-100`，只让目标回复和 EOS 参与损失。训练时关闭缓存并绑定词表权重，脚本没有显式冻结编码器或配置 LoRA。CPU 运行器的[模型准备脚本](../benchmarks/cpu/prepare_models.py#L79)会校验指定快照及转换结果，使用自训权重时需独立转换、核对张量规格并验证质量。
