# CPU 计时和评分记录

[报告与结论](../../../docs/cpu-performance.md) · [命令和复现](../README.md) · [Linux 验收](../linux.md)

这里保留测量值、输入校验值、校验计数及公开来源。无录音、转写正文、声纹向量或主机地址。本页的 Xeon 测试包括首轮选窗和后续解码优化。云机、Apple CPU 和转译环境分别记录。时间单位由字段末尾的 `_s` 或 `_ms` 指定，内存为 MiB。评分用百分数，降幅用百分点。资料中的 `2x4x4` 依次是进程数、每进程推理线程数、每进程同时解码的窗口数。

## 公开版 AMX

[逐词元复核与 210 秒计时](xeon-s01-draft.csv)只收录公开的 MS-Bench S01 前一小时。每行是一轮完整转写，`phase` 区分开发实验、原版可执行文件和发布构建。实验行使用过不同的开发版本，不能将不同标签当作同一配置的多次复测。用 `experiment=xeon-8-draft` 读取发布预设的重复成绩。`xeon-8-meeting` 是同一构建上的逐步对照。

- `cpu_lists` 用加号连接单个进程的逻辑 CPU，用竖线分开多个进程。四线程对照只改变识别进程的线程数和绑核，声纹阶段仍用 8 个单线程任务。没有修改系统 SMT。
- `prompt_kv` 指增量解码访问的已预填充历史。`k16-v8` 和 `k8-channel-v16` 分别是只量化值或只按通道量化键的开发实验。两者都未通过质量检查。发布预设保留 F16。`huge_hint` 表示向 Linux 请求透明大页，实际页大小由内核决定。
- `steps` 是各识别进程的解码轮数之和。`groups` 是各轮活跃窗口数之和。`verified_rows` 是实际计算的总行数，包含被否决的候选。`hit_pct` 是接受的候选数除以提出的候选数。`encoder_calls` 和 `prefill_calls` 统计 AMX 投影，增量阶段列出 `vnni_rows` 与 `gqa_pairs`。
- `token_changed_windows` 将各窗原始序列与逐步解码的记录逐一比较。未留存 token 的轮次留空。窗口顺序与录音一致，`raw_tokens_sha256` 是嵌套整数列表按紧凑 JSON 序列化后的摘要，`segments_sha256` 还包括最终时间和说话人。原始序列与转写正文只在本地复核。
- `outer_wall_s` 包含模型加载、转写、说话人匹配和结果写盘。`within_210s` 逐行列出时间是否达标，验收取同一发布预设的最慢一轮。只为单轮执行的发布命令记录 `compare_command_s`，另含启动前检查和汇总。多轮命令共享这些开销，表中不做均摊。
- `kv_initial_stride` 与 `kv_reserved_stride` 分别表示相邻 KV 头初始和预留的词元间距。`kv_expansion_workers` 统计实际扩展间距的进程数。`forced_growth` 是验证搬移逻辑的开发构建。缩短初始间距保留原有生成上限。
- `early_rules` 是最初的格式草稿规则，`kernel_probe` 含分项计时开销。`combined_10`、`combined_12` 和 `generic_12` 的数字是 VNNI 投影一次处理的最大行数。`query_k16_v48` 系列的 16 和 48 分别指键和值在时间轴上的分块长度。两者均保留 F16 精度。
- `quality_maintained` 要求普通文字错误、按人拼接错误和 DER 均不高于首轮选窗的第 9 组，人数正确且参考说话人与不同的输出编号互为时间交集最大者，并通过 `timing_integrity` 的分段与时间边界检查。`same_segments_and_anomalies` 单独核对分段和时间修正是否完全相同。只有保存了词元的运行才能进一步检查原始序列。
- `parallel_amx_setup` 在加载时并行准备各层 AMX 投影权重。`parallel_all_setup` 也并行准备 VNNI 解码投影。`parallel_setup_voice` 在 `parallel_amx_setup` 的基础上，等首个进程结束就提取它所负责各窗的声纹，在两个进程都结束后按时间顺序匹配。该实验的 `speaker_merge_s` 只计识别结束后剩余的声纹和合并耗时。

`early_voice_windows` 记录提前提取声纹的窗口数。对启用这项重叠执行的发布轮次，`speaker_merge_s` 也只计识别结束后剩余的时间。比较整场用时请用 `outer_wall_s`。

`on_demand_repack` 在 `parallel_all_setup` 的基础上推迟备用布局的写入。`packed_matrices` 统计所有识别进程为 ggml 重排的矩阵数，其中 `late_packed_matrices` 是遇到不足 16 行的预填充块时才重排的数量。AMX 与 VNNI 各自的权重布局和调用计数单独记录。

## 首轮选窗与早期实验

- [自动识别人数的十轮对照](xeon-s01-auto.csv)均使用同一小时的公开录音。推理时不给定人数，结束后用人工标注核对。`count_matches` 要求文件和标注区间的输出人数都正确。`timing_integrity` 检查窗口、时间戳和发言映射。两项同时通过，且参考说话人经一对一匹配均有时间交集，才有资格参加排序（`eligible`），`selected` 标记依次按转写、按人拼接、分离错误和耗时选出的结果。`cli_sha256` 标识本轮实际使用的可执行文件。`output_group` 仅在同一张表内比较。
- `amx_engine` 来自每个进程上报的硬件计数。`encoder_calls` 和 `prefill_calls` 是两阶段所有进程的投影调用次数。`amx_attention_heads` 与 `amx_prefill_attention_rows` 记录实际处理的编码注意力头和因果预填充查询行。解码阶段逐个非 EOS 词元校验 113 行 VNNI 投影和 224 对注意力查询。`vnni_gqa_pairs` 是 `gqa_pairs` 中使用 INT8 KV 的子集。
- [前期 Xeon 计时实验](xeon-s01.csv)逐轮记录 MS-Bench S01 的前 3,600 秒。[实验设置及结论](../../../docs/amx.md#xeon-连续一小时实测)。`mode` 依次表示编码和预填充投影，`decode_kv` 指增量解码缓存。窗口、量化、调度和线程布局都可能影响结果。相同 `output_group` 表示序列化片段的 SHA-256 相同，覆盖文字、时间、局部和全局说话人及窗口编号。
- `outer_wall_s` 是单轮耗时，`encode_s`、`prefill_s` 和 `decode_s` 取自累计用时较长的进程。`speaker_merge_s` 是声纹与合并，`other_s` 含加载、切窗和写盘等其余时间。`hour_within_900s` 衡量一小时的速度及完整性，前期实验按同一方案各轮的最慢时间判定，十轮对照按每次独立运行判定。它不检查人数。空值表示缺少验收条件，保留这些行以便排查。完整性与识别准确度分开衡量。
- 英语按连续字母数字串计算，`wer`、`cpwer` 包含事件标记，`lexical_wer`、`lexical_cpwer` 额外去除标记。所有错误率单位为百分数。`speech_s`、`missed_s`、`false_alarm_s` 和 `confusion_s` 的单位为说话人秒。DER 计入重叠发言，不留边界容差。

- [AMX 质量比较](amx-quality.csv)记录同一条 600 秒中文会议上不同计算路径的 EOS、输出、错误率和矩阵计数。基线在宿主机原生运行，其余使用软件 tile 仿真，均不提供目标机器的速度排名。方法与适用范围见 [AMX 说明](../../../docs/amx.md)。
- [三场会议复测](amx-meetings.csv)按 m0、m2、m3 的前 600 秒列出 20、6、6 组原始计数。首场与上一项重合。合并同一方案时对分子分母分别求和，依次计算 `edits / units`、`speaker_edits / units` 和 `der_error_s / speech_s`。
- [说话人错误分解](amx-speaker-errors.csv)与上表逐行配对。`missed_s`、`false_alarm_s`、`confusion_s` 相加为 `der_error_s`。`local_missed_s` 是固定时间和局部标签、每个局部标签只能对应一个全场编号时必然保留的漏检量，已含在 `missed_s` 内。`overlap_s` 统计多人重叠的墙钟秒，`local_missed_during_overlap_s` 统计其间缺失的说话人秒，可能大于墙钟秒。[计算方法](../speaker_errors.py)。
- [解码调度回放](amx-decode-replay.csv)基于公开版仿真对 L_ZH_055 的 60 窗输出长度，比较 1 或 2 个进程、1 到 8 个槽和两种调度。GB 各列按逻辑矩阵大小汇总，详见[解码回放](../../../docs/amx.md)。
- [端到端功能验证](amx-integration.json)包括 10 个用例、Linux amd64 与 macOS arm64 转换得到的相同权重校验值、三个 Linux 推理程序、离线镜像恢复和 Kubernetes 检查。`other_platform` 是 M3 Max 原生 CPU，`tile_simulation` 为同宿主机的 AMX 软件仿真，`translation` 为 OrbStack 的 Linux amd64 AVX2。转译 600 秒和 3,600 秒的任务在前一镜像上启动，CLI 与当时的归档逐字节一致，镜像 ID 分开记录。这组结果来自加入成对查询之前的版本。
- [每槽缓存和并行度](m3-public-hour.csv)是在 M3 Max 原生 CPU 上对同一小时 L_ZH_055 轮换三种配置的九次完整运行，使用 `bbd489c` 版、动态 CAM++ 和默认 ggml 解码。`total_steps` 是两个进程的解码步数之和，`mean_active` 按步数加权。详见[运行条件](../../../docs/amx.md)。
- [成对查询验证](paired-gqa.json)记录 `c3a9992` 的 CPU 自检、镜像校验值、恢复测试及 m0 前十分钟的端到端比较。仿真仅记录质量和调用量。[单层注意力计时](paired-kernel.csv)来自 `moss-check-gqa --bench 1 9`（EPYC 7551）和 `--bench 4 9`（M3 Max）。`ratio` 为 ggml 耗时除以成对查询耗时。两个 `max_abs` 均相对 FP64 参考，`mean_abs_diff` 是两条路径相互比较。
- [指令验证](amx-check.json)区分软件 tile 仿真、Bochs 模拟的 Linux x86-64 与原生 Xeon。模拟环境见[复现说明](../emulation/README.md)。
- [Xeon 编码层](xeon-amx-encoder.csv)与[预填充投影](xeon-amx-prefill.csv)为单线程合成测试。编码层只收录每轮重置输入的复测。版本、命令和误差基线见[实测说明](../../../docs/amx.md#xeon-单线程实测)。
- [源码快速开始](../README.md)使用公开上游和动态形状 CAM++。下文的其他记录来自早期实验，含原型与旧版固定形状声纹模型。不同后端上的时长不能相互代替。

## 输入和对照

- [inputs.csv](inputs.csv) 列出关键文件的字节数和 SHA-256。镜像里的 `mixed.gguf` 对应 `mr-q8q4.gguf`。模型与数据的快照号见[复现说明](../README.md)。
- [AISHELL-4 测试集](https://huggingface.co/datasets/AISHELL/AISHELL-4/tree/aada72727856313b19d4a030383c426364931dbf/test)的 m0、m1、m2、m3 依次为 `L_R003S01C02`、`L_R004S01C01`、`M_R003S05C01`、`S_R004S02C01`。均为第 0 声道、前 1,800 秒，每次重新进行说话人匹配。合计一小时的数据是 m0 + m1 或 m2 + m3。`m0-30.wav`、`m0-120.wav`、`m0-240.wav` 和 `m0-480.wav` 都从 60 秒处开始，后缀表示长度。镜像包的十分钟初筛样本取 m0 的 0 至 600 秒。
- 表中 `meeting.wav` 对应 `--sample m0`。`m2-600.wav`、`m3-600.wav` 是 `--sample m2`、`--sample m3` 输出的十分钟音频在清单中的别名。TextGrid 为整场原标注，评分时按实际录音长度裁切。
- [MS-Bench](https://huggingface.co/datasets/ASLP-lab/MS-Bench/tree/cfdd0f6fca0dd8d4391788a8dd2bd39b08c15ef6) 的 S01 为连续一小时英语。评分时按连续英文与数字串分词，报告 WER 与 cpWER。中文按单字和连续英文数字串处理。[评分代码](../score.py)对每场找最优说话人排列。DER 含重叠、不设边界容差。
- [LongAudioSpan](https://huggingface.co/datasets/holvan/LongAudioSpan/tree/4c9956be3e4fb99e9050b7f09d059786cc789916) 连续中文各取 3,600 秒。003 和 055 从开头，054 从 1,920 秒处开始。输入散列在对应的记录中。没有逐段说话人、时间和文字联合标注，输出人数、覆盖和文本摘要只能用于一致性检查。

## 原生 AMD EPYC 7551，OCI E2 Micro

| 文件 | 内容 |
|---|---|
| [oci.json](oci.json) | 真实 30 秒转写，Handy Q4_K_M，300 MiB 人为上限下的阶段和换页数据 |
| [oci-kernels.csv](oci-kernels.csv) | 1024 × 6144 的合成 gate / up 投影，三轮中位和最大相对误差 |
| [oci-vocab.csv](oci-vocab.csv) | 1024 × 151936 的合成输出投影，单线程三轮，各轮的内存及主缺页数在同轮各行重复记录 |
| [oci-encoder.csv](oci-encoder.csv) | 整个 Whisper 合成层，常规权重类型及布局 |
| [oci-w7a8.csv](oci-w7a8.csv) · [oci-attention.csv](oci-attention.csv) | 分别测试整数投影和注意力。前者计完整合成层，后者只计注意力 |
| [oci-custom-encoder.csv](oci-custom-encoder.csv) | 公开版 AVX2 二进制，四种编码内核同轮比较。`packed=1` 在 W7A8 行指自定义整数布局 |

编码层的三组结果（常规布局、W7A8、四路对照）已使用修复输入复用问题后的程序重测，细节见[合成层说明](../../../docs/cpu-engine.md)。各单层测试使用随机输入，`relative_l2` 为输出差值的 L2 范数除以参考输出的 L2 范数。比较打包和原布局时，参考为同量化类型的普通布局。比较多个实验内核时，参考为首行。合成层没有转写、声纹或真实模型质量数据。

## Apple M3 Max 原生 CPU

| 文件 | 内容 |
|---|---|
| [m3-hf-hour.json](m3-hf-hour.json) · [m3-hours.json](m3-hours.json) | 官方 FP32 与 C++ 各组合。`eight60` 为 2×4×4、连续 60 秒窗、1 个双线程声纹任务，`eight60-fast` 改为 8 个单线程声纹任务。`-hold` 用 m2 + m3。具体开关以记录字段为准 |
| [m3-stages.csv](m3-stages.csv) · [m3-quality.csv](m3-quality.csv) | 分别按最长进程拆解阶段和按录音分解评分。`speech_s` 为参考说话人秒数，重叠分别计入，`ref_active_s` 为发言区间并集，`ref_overlap_s` 为至少两位参考说话人同时发言的秒数 |
| [m3-link-diagnostic.csv](m3-link-diagnostic.csv) | 只有 `output` 为实际输出。`local` 和 `segment` 分别按每窗局部说话人、按每条发言选择与参考人发言总重合时间最大的人，无重合时指向出现次数最多的参考人。两者仅用于分析，不能用于推理或称作精度上限 |
| [m3-timestamps.json](m3-timestamps.json) | 复跑检查原始边界和裁剪。旧记录缺少原始越界信息时，`quality_audit.anomalies` 为 null |
| [m3-zh-hour.json](m3-zh-hour.json) · [m3-zh-multi.json](m3-zh-multi.json) | 连续中文计时与完整性检查。`union_s` 为输出发言时间并集，`largest_gap_s` 含开头与结尾间隙，`longest_exact_consecutive_repeat` 为相邻非空原文完全相同的最长连续段数 |
| [s01-eight.json](s01-eight.json) · [s01-alt.json](s01-alt.json) | 连续英语，连续分窗与交替分窗。两组成绩都已按处理 TextGrid 转义引号后的规则重算 |
| [m3-weights.csv](m3-weights.csv) · [m3-clips.csv](m3-clips.csv) | 8 线程各模型 120 秒对照，以及早期 CLI 测试。`build` 是构建代号，重排是否启用看 `packed`。`sha_prefix` 是合并文本的 SHA-256 前 10 个十六进制字符 |
| [m3-sweep-eight.csv](m3-sweep-eight.csv) · [m3-runs-eight.csv](m3-runs-eight.csv) | 480 秒同一片段，最多 8 线程，各三轮，汇总及原始进程内计时 |
| [m3-sweep-release.csv](m3-sweep-release.csv) · [m3-runs-release.csv](m3-runs-release.csv) | 同一片段，最多 12 线程，另一次三轮测试 |
| [m3-cam.json](m3-cam.json) · [m3-30s-link.json](m3-30s-link.json) | 固定已有 ASR 结果，比对声纹并行、分段与聚类参数 |
| [m3-30s.json](m3-30s.json) · [m3-handy.json](m3-handy.json) | HF、Handy 的 30 秒及 Handy Q8 按 120 秒单独启动的结果 |

`outer_wall_s` 从启动推理程序到退出，含写出 JSON，评分另计。`elapsed_s` 是程序内部计时。早期 12 线程 `mixed-b4`、`q8-b4` 单独重跑离线声纹，因此外部墙钟留空，使用 `asr_plus_separate_offline_s` 只作分项比较。`sum_*_s` 及 `*_process_sum_s` 是进程时间之和。`peak_single_child_mib` 是最大单个子进程 RSS。`segments_sha256` 对排序键、紧凑 JSON 编码的完整片段列表取 SHA-256，包括时间与说话人。不同配置可有数值差异，比较质量需用标注。

[十分钟基准](m3-screen.json)及[连续中文多人](m3-zh-multi.json)作为早期原型的补充。另有[多配置的量化权重误差](weight-layout.csv)。

## 兼容性和云机参考资料

- [同一代理模型的本地校准](m3-llama.json)与[敏感性分析](cloud-sensitivity.csv)由 [budget.py](../budget.py) 使用。假设与限制见[机器对照](../../../docs/cpu-cloud.md)。

- [amd64-compat.json](amd64-compat.json) 是本机 OrbStack 在 Apple Silicon 上转译 Linux amd64、选择 AVX2 后的功能验证。`cpu_quota` 为 cgroup v2 的 `cpu.max`，`800000 100000` 允许总计 8 份逻辑 CPU 时间。RSS 是进程树抽样，共享页可能重复计算。原生 Intel 或 AMD 目标延迟需在目标机另测。
- [cloud-bf16.csv](cloud-bf16.csv) 收录其中五个同规格机型的 BF16 vLLM 测试。`strategy` 区分同步单请求、高负载和固定到达率三个阶段。`ttft` 指首 token 延迟，`tpot` 为每个输出 token 的时间，`e2e` 为整请求延迟，`rps` 为每秒请求数。测试不含语音编解码。
- [cloud-proxy.csv](cloud-proxy.csv) 包含公开的 Qwen1.5-0.5B 代理测试，输入与生成吞吐单位为 token/s，内存带宽为 MB/s。`source` 链接到指定快照。[prices.csv](prices.csv) 是部分厂商的美元单价快照，计费单位见 `unit`。[选机及成本分析](../../../docs/cpu-cloud.md)列出时间、地区、来源与假设。
