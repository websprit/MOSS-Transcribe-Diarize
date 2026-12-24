# MOSS 离线转写 · 8 vCPU / 32 GB

在 8 vCPU Xeon 上验证 60 分钟录音能否在 3 分 30 秒内生成带时间戳和全场说话人编号的 JSON。镜像包含完整的混合量化模型、声纹模型和运行环境，可离线使用。基础路径需要 Linux amd64、Docker 和 AVX2、FMA、F16C、SSE4.2 指令。下面的 Xeon 预设还需要 AVX-512 VNNI 和可用的 AMX。

## 优先用离线包

如果拿到的是 `moss-cpu-8vcpu-kit.tar.gz`，先解包。已有 `verify-8vcpu.sh` 和同目录镜像 tar 时可跳到校验这一步。

```bash
tar -xzf moss-cpu-8vcpu-kit.tar.gz
cd moss-cpu-8vcpu-kit
sha256sum -c SHA256SUMS

# 支持 AMX 的 Xeon，使用自己的单声道 PCM16、16 kHz 录音
bash verify-8vcpu.sh --check-amx
bash verify-8vcpu.sh --check-mel
bash verify-8vcpu.sh --no-reference --compare /path/to/meeting.wav hour --preset xeon-8-draft
cat hour/compare/comparison.csv
```

转写结果在 `hour/compare/int8-int8/2x4x16-0.json`。默认跑一次，验收时可加 `--repeats 3`。`xeon-8-draft` 使用 120 秒窗、2 个进程、每进程 4 个线程和最多 16 个解码槽。它向完整模型提交少量格式候选，逐项核对全词表最大值，并用 CAM++ 跨窗匹配声纹，自动估计人数。建议使用 32 GiB 级别的实例。加 `--no-huge-kv` 可取消 KV 缓冲区的透明大页请求，减少内存压力。

要对比 INT8 解码缓存，可在新目录用 `--preset xeon-8-fast --link recurrent`。对应文件在 `compare/int8-bf16/2x4x16-0.json`。内存较少时可用 `--preset xeon-8-f16 --link recurrent` 将每进程槽数降到 8。精度与耗时会随录音变化。

在 4 核 8 线程的来宾系统上，`xeon-8-draft` 默认给两个进程各分配每个物理核上的一个线程。用 `--no-spread-smt` 可对照把同核线程放在同一进程的方式。用 `--no-pin` 则交给 Linux 调度。程序不会更改主机 SMT 设置。

### 会议热词

使用包含热词支持的同版镜像和脚本。将热词逐行写入 UTF-8 文本后，脚本只读挂载指定文件。词表应用于所有窗口。

```bash
printf '%s\n' '语音识别' 'MOSS AMX' > terms.txt
bash verify-8vcpu.sh --no-reference --compare meeting.wav with-terms \
  --preset xeon-8-draft --hotwords-file terms.txt
```

文件和拼接后的词表分别最多 25 KiB，编码后的提示还需满足模型的窗口预算。对照不同解码方式时请使用同一份词表。

### 核对加速前后每个 token

准备与录音对应的人工标注，先跑一次逐步解码，再跑三次加速版。只在最后一步挂载标注。目录名不能与已有结果重复。

```bash
bash verify-8vcpu.sh --no-reference --compare /path/to/meeting.wav control \
  --preset xeon-8-meeting --trace-tokens
bash verify-8vcpu.sh --no-reference --compare /path/to/meeting.wav verified \
  --preset xeon-8-draft --trace-tokens --repeats 3
bash verify-8vcpu.sh --choose-meeting /path/to/meeting.TextGrid \
  control/compare/int8-int8 verified/compare/int8-int8 --require-identical
```

只有音频摘要、逐窗词元、全场片段和时间戳异常一致，且每轮的时间线及说话人检查都通过，才会得到 `identical_outputs=true`。完整标注中每名说话人都必须与输出按发言重叠时间互为最佳匹配。仍需查看逐轮的文字和说话人错误率，确认基线本身是否可用。原始词元可以还原发言内容，按会议原文保管。

### 自动识别人数并在转写后核对

`--link recurrent` 用 CAM++ 从整窗提取声纹。聚类会同时考虑音色相似度和两组人反复在同一窗口被区分开的比例。发现冲突时仅重算一次聚类，复用现有声纹。仍有冲突时会保留两组。随后用反复出现的声纹复核发言归属，不需要指定人数。对于每窗不足 5 秒的参与者，程序会寻找跨窗重复出现、与同窗常驻者明显不同的短声轨。每条至少 2 秒、累计达到 5 秒且彼此吻合时，可以保留独立编号。跨窗短发言也可为只出现过一次的长发言提供独立证据。

当同一人被误标在别人的局部编号下，程序会在其他窗口寻找独立的短发言作为证据。两句声纹都能与其他人区分时，程序可以单独更正这两句。每次检查最多重新提取 64 条语句的声纹。输出中的 `local_speaker` 保留解码原编号，`speaker` 表示最终归属。重叠发言或只有一次短应答时仍可能分错。

若短发言者和另一人曾在至少两个其他窗口中被分别识别，程序会检查后者的声轨中是否混入了短发言者的一句话。只有整句前后没有其他发言干扰、声纹与原说话人明显不符、同窗短发言与其他窗口均印证归属时，才会单独调整这一句。不会因此增加或减少人数。

当所有常驻者都在当前窗口发言，还多出一条长声轨时，程序也会比较曾在多窗被区分开的常驻者。如果两名常驻者彼此的音色比额外声轨更相似，这条声轨可能属于访客。只有同窗和全场证据一致且全场只有一处符合条件时，才按此规则单独保留访客。

窗口尾部如有至少 30 秒连续全零采样，转写过有效语音后，程序会检查后续发言是否已落入全零区。若模型在其中连续生成两段完整且不重叠的发言，可以引导解码结束。`profile.guided_padding_stops` 记录触发窗口数。非零的微弱语音仍会保留。

在只有两个窗口有发言、长声轨不足两条的对话中，第一窗的短回答可能被并入主讲人。程序会用下一窗的独立发言复核。两窗的声纹必须逐一对应，每对累计至少 5 秒，且没有其他相似声纹，才会调整归属。静音窗口不影响复核。

短应答可能让两个相似声纹被合并。程序会核对两窗的发言能否逐一配对，并检查是否有至少 250 毫秒的同时发言。证据不足时保留原分组。

当一名发言人被拆成两个编号时，程序也会复查只采到中间约 3 秒的一对可疑声轨。两组人从未同窗出现、有关窗口均有另一位共同发言人，且首尾补采得到充分支持时，才可能重新合并。此检查最多补采 32 条声轨，每条在首尾各取一次。

验收时还要核对按人拼接的错误率、能与标注互为最佳匹配的人数和最低个人发言召回率。下列命令先用同一段音频转写，再单独给评分程序提供标注。

```bash
for sec in 30 60 90 120; do
  bash verify-8vcpu.sh --no-reference --compare meeting.wav "run-$sec" \
    --preset xeon-8-f16 --chunk-sec "$sec" --group-chunks 120 --link recurrent
done
bash verify-8vcpu.sh --choose-meeting meeting.TextGrid \
  run-{30,60,90,120}/compare/int8-int8 > selection.json
```

`--no-reference` 阻止脚本自动挂载同名标注。`--choose-meeting` 仅读取标注与各次的结果目录，检查相同音频、逐窗完整性和全场人数。只有人数相符、一对一匹配后每位真人都有发言时间交集、无丢段、无未匹配发言、无空窗、正常结束且原始时间越界不超过 0.25 秒的配置才进入排序。依次比较文字错误、按人拼接错误、分离错误和耗时。`min_speaker_recall_pct` 给出匹配后最容易漏听的那个人有多少比例的发言时间被找回。每个目录应包含 `plan.json`、`measurements.jsonl` 和转写 JSON。返回的 `selected.input_group` 从第一个目录起按 1 编号。没有合格配置时 `selected` 为 `null`。没有人工标注时可只运行第一步，仍然自动输出人数，准确性需人工核实。

### 可选样本与常规 CPU 路径

以下示例使用另行准备的 `moss-cpu-sample` 目录。没有样本时将文件名换成自己的 WAV。

```bash
# 一次 10 分钟标注录音初筛。首次按需载入本地镜像。
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav screen
cat screen/bench/summary.csv
cat screen/bench/stages.csv

# 同一份录音对比不同解码并行度。数字依次是进程数、每进程线程数、每进程槽位数。
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav compare \
  --config 1x4x4 --config 1x8x4 --config 2x4x4 --config 1x8x8
```

离线包的 `moss-cpu-8vcpu.id` 可包含多行，每行一个可用的镜像 ID。校验器只接受与该归档匹配的 ID。若加载后仍然报错，先核对 `sha256sum -c SHA256SUMS`，确保镜像 tar、ID 文件和验证脚本来自同一批导出。

默认只跑一轮 `2x4x4`，120 秒连续分窗，编码器及适配器 Q8_0，解码器和词表 Q4_0，F16 KV，CPU 权重重排。可用 `--chunk-sec 60` 切换到 60 秒窗。声纹阶段在语音识别结束后启动 8 个单线程任务，按整场聚类。直接调用源码里的 `run.py` 和 `sweep.py` 时，须显式设置 `--cam-workers 8 --cam-threads 1` 才与镜像一致。

按一小时 3 分 30 秒的目标折算，10 分钟音频的预算为 35 秒。沿用一小时 15 分钟的旧目标时，预算为 150 秒。短片段能用于初筛，最终请用连续一小时的音频复测。改变内核会影响数值，选最快配置时一起看 CER、cpCER 和 DER。旁边有同名 `.TextGrid` 标注文件时，脚本会自动挂载并在计时后评分。录音、结果都只保存在本地。

### Intel AMX 真机的优先测试

先确认云厂商标称为 8 vCPU、32 GB，记录实际型号、每核线程数和可用内存。推荐先跑 AMX 自检，再用相同音频、相同二进制和相同线程布局分别测量各阶段。以下命令在解包目录中执行。每条命令都使用新的输出目录。

```bash
lscpu | grep -Ei 'model name|thread|core|socket|amx'
bash verify-8vcpu.sh --check-amx
bash verify-8vcpu.sh --compare moss-cpu-sample/meeting.wav screen-amx
cat screen-amx/compare/comparison.csv
# 同一组矩阵配置，再独立测量 BF16 注意力
bash verify-8vcpu.sh --compare moss-cpu-sample/meeting.wav attn-amx \
  --mode int8-int8 --mode int8-bf16 --amx-attn
# 以 int8-bf16 为例，比较 4 个物理核、8 个逻辑核和多进程
bash verify-8vcpu.sh --compare moss-cpu-sample/meeting.wav topology \
  --mode int8-bf16 --config 1x4x4 --config 1x8x4 --config 2x4x4 --config 1x8x8
# 把模式和并行度换成前面实测且质量可接受的组合
bash verify-8vcpu.sh --compare meeting.wav hour-amx \
  --mode int8-bf16 --config 2x4x4 --repeats 3
cat hour-amx/compare/comparison.csv
```

`--compare` 默认跑 `baseline`、`int8-off`、`int8-int8`、`int8-bf16`、`bf16-bf16`。第一项为重排后的 Q8/Q4 对照，其他名称的前后部分依次表示编码器和预填充，用 `off` 关闭某一阶段的专用内核。`int8g` 每 256 个输入通道独立缩放。自回归解码保留压缩权重。`--amx-attn` 只作用于对照组以外的配置。要单独隔离注意力收益，使用 `bash verify-8vcpu.sh --compare moss-cpu-sample/meeting.wav only-attn --mode baseline --mode attn-only`。原始输出中 `runs[].amx_stages` 和 `amx_attention_heads` 提供执行计数。

`hour_within_210s` 和 `hour_within_900s` 仅在 Linux x86 可见且允许 8 个逻辑 CPU、无已知更低配额、录音恰好 3,600 秒、启用跨窗声纹、没有丢段或未匹配片段且时间越界最多 0.25 秒时给出判断。两项都使用最慢一轮的时间。短录音的折算速度不能用来判定整小时达标。仍需核对实例规格、内存、语音内容和说话人质量。比较结果仅含数值及运行模式，详细 JSON 包含会议原文。

在支持 AMX 的 Xeon 上可用以下组合对照精度和速度。先检查 `--check-amx`，再把 `meeting.wav` 替换为 16 kHz 单声道 PCM16 录音。若有同名 `.TextGrid`，脚本会在推理计时结束后对全场打分。

```bash
# F16 解码缓存，保留每个窗口的精度对照
bash verify-8vcpu.sh --compare meeting.wav hour-f16 \
  --mode int8-int8 --amx-attn --amx-prefill-attn --simd-gelu \
  --paired-gqa --vnni-decode --config 2x4x8 --schedule activity \
  --chunk-sec 120 --group-chunks 30

# BF16 预填充投影和 INT8 解码缓存，双进程各 16 槽
bash verify-8vcpu.sh --compare meeting.wav hour-compact \
  --mode int8-bf16 --amx-attn --amx-prefill-attn --simd-gelu \
  --paired-gqa --vnni-decode --vnni-gqa --config 2x4x16 \
  --schedule activity --prefill 1024 --chunk-sec 120 --group-chunks 30 --repeats 3
cat hour-compact/compare/comparison.csv
```

两条命令同时改变了预填充、缓存和并行策略。若想只测缓存，在两组中都使用 `--config 2x4x8` 以控制内存，保持第二条命令的其他参数不变，另建输出目录并去掉 `--vnni-gqa`。该选项的 `--kv f16` 指预填充临时槽。逐词元解码使用量化后的历史，可能改变文字、时间和归属。即使输出时间已裁到音频范围内，也要检查 `max_timestamp_overshoot_s` 和原始异常。

需要针对一个配置单独计时或更改预填充大小、KV 格式时，可直接使用 `bash verify-8vcpu.sh meeting.wav trial --amx-encoder int8 --amx-prefill bf16 --amx-attn --prefill 1024`。日志缺少任何指定阶段或出现仿真回退都会使运行失败。来宾 CPU 需要暴露 AMX-TILE、AMX-INT8、AMX-BF16、AVX-512 VNNI 和 BF16，并允许 Linux [动态启用 XTILEDATA](https://docs.kernel.org/arch/x86/xstate.html)。具体以自检结果为准。

### 单独比较解码注意力

使用相同的 F16 KV、样本、窗口、进程数、线程数和槽位。先在装好的镜像上执行自检。下面最后一条命令启用 `--paired-gqa`，两个查询头共享 K/V 读取。它只改变逐 token 解码。AMX 机器也可在这两条转写命令末尾都加上同一组 `--amx-encoder int8 --amx-prefill bf16 --amx-attn`。

```bash
bash verify-8vcpu.sh --check-gqa
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav decode-ggml
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav decode-paired --paired-gqa
```

支持 AVX-512 VNNI 的构建可以运行下文「直接使用 Docker」中的 `check-vnni` 自检。解码对照命令可追加 `--vnni-decode`。它使用混合模型的 Q4_0 语言层和 Q4_0 词表。逐词元解码最多支持 16 槽，`--group-chunks` 控制单进程每次加载后连续处理的窗口数。

比较两个输出目录内的 `bench/stages.csv` 和 `bench/summary.csv`。`--compare` 中添加 `--paired-gqa` 会对所有模式生效。它无法与 `--kv q8` 同时使用。具体收益受到缓存、内存通道和有效批大小影响。即使内核用时下降，如果选字不同导致总用时增加或质量变差，也应重新权衡。

### 在同一台实例上测试编码优化

```bash
# 和上面的 screen 使用相同配置，仅切换编码器计算方式。
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav heads --head-attn
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav proj --int8-encoder
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav both --int8-encoder --head-attn

# 仅在有 AMX 的 Linux Intel 机器验证。先确认 OS 已允许 tile 状态。
bash verify-8vcpu.sh moss-cpu-sample/meeting.wav tiles --amx
```

- `--head-attn` 让每个任务独立计算完整的 Whisper 注意力头，复用整理好的 K、V 数据。保留 F16 K/V、F32 累加。浮点运算顺序有变化。该选项不修改语言模型的注意力。
- `--int8-encoder` 把 Q8_0 编码器 96 个投影转为 W7A8，重新量化会影响文字、时间戳及说话人。避免与 `--amx` 同用。两个实验选项均默认关闭。日志不符合所请求的计算路径时，脚本会报错。
- `--amx` 是独立的整模型对照选项，将支持的量化权重交给 ggml AMX INT8 后端。纯 Q8 文件在通用 x86 上可用 `--plain` 关闭重排。以 `MOSS_ISA=avx2 bash verify-8vcpu.sh ...` 可强制选 AVX2。默认自动检查来宾可见指令，满足 VNNI、BF16 等条件才选择 AVX-512 版。
- `--schedule interleave` 可测试把相邻窗口交给不同进程。`--prefill 1024` 调整预填充块大小，`--bwin 2` 让编码器合算两块 30 秒输入。每次改变一个变量，观察耗时和质量。
- `--schedule activity` 按音频能量估计窗口工作量，优先分配较密集的窗口。预读计入墙钟时间，保留全部采样点和原时间轴。对比 `--schedule interleave` 时检查 `worker_gap_s`、`outer_wall_s` 和 `segments_sha256`。估计对所有输入不保证有效。
- `--schedule balanced` 是 `xeon-8-draft` 的默认调度。两个进程分到相同窗数且最后一窗较短时，按平均活跃度估计尾窗缺少的工作量。如果估计差距大于所有完整窗活跃帧数相对均值的绝对偏差之和，就把包含较多活跃音频的完整窗分给有短尾窗的进程。排序时按 100 毫秒统计是否存在活跃帧。其他情况沿用 `activity`。调度只改变处理顺序，不能保证每场都更快。

### 一小时验收

使用单声道、16 kHz、PCM16 WAV。若从其他格式转换，单独记录 `ffmpeg -i meeting.m4a -ac 1 -ar 16000 -c:a pcm_s16le meeting.wav` 的时间。以下使用默认计算路径，按初筛结果替换配置和选项。

```bash
bash verify-8vcpu.sh meeting.wav full --config 2x4x4 --repeats 3
cat full/bench/summary.csv
cat full/bench/stages.csv
```

1. 确认 `plan.json` 的处理器、核心分组、内存、CPU 配额及命令，`translated_test` 必须为 false。脚本默认按拓扑绑核，物理核不够时才用 SMT 兄弟线程。无法获取拓扑时加 `--no-pin`，或用 `--cores 0,2,4,6,1,3,5,7` 手动指定顺序。该序列仅为示例。`--cpus 8` 限制累计 CPU 时间，机器的物理核数和内存上限需另行核对。
2. 在 `summary.csv` 看 `audio_s=3600` 和最慢一轮的 `max_s`。3 分 30 秒目标要求 `max_s<=210`，15 分钟目标要求 `max_s<=900`。计时包含 Python 启动、模型加载、分段、语音识别、声纹处理及 JSON 写盘。镜像载入、容器启动、上传、转码和排队另计。`--hourly-usd` 可填实际每机时美元单价，成本按中位墙钟折算。三轮足以初步观察波动，P95 需覆盖更多会议。
3. `stages.csv` 按耗时最长的进程拆分编码、预填充、解码。`worker_gap_s` 反映收尾差距，`other_s` 为墙钟余量，含启动和 I/O。`measurements.jsonl` 还记录进程树 RSS 抽样、子进程 CPU 时间、主缺页、可读的来宾 steal 和 cgroup 限流时间。共享页可重复计入 RSS，抽样可能错过短峰值。cgroup 峰值涵盖该组整个生命周期，来宾计数可能含其他作业。
4. 检查 `*.json` 的末段、空白窗、重复、人数、跨片段身份和 `timestamp_anomalies`。`dropped` 表示原始片段没有进入正常时间线。不同轮次 `unique_outputs` 大于 1 时检查输出差异。计时达标仍需检查质量。结果目录含转写原文，须妥善保管。

### 一次检查多组结果

离线包附带 `review.py`。在宿主机用 Python 3.9 或更新版本执行，不需要额外依赖。传入任意一组或多组上述目录。

```bash
python3 review.py screen both full > comparison.csv
```

`input_group` 对应参数的先后顺序，从 1 开始。每个配置占一行，`time_margin_s` 为按录音时长分配的预算减去最慢一轮的时间。核对以下信息后再判断是否适合业务。

- `environment=x86_8_logical` 仅表示记录中是 Linux x86、系统可见 8 个逻辑处理器且未标记为转译。另核实实例规格、`guest_gib`、`allowed_cpus`、`quota_cpus`、`pin_groups` 和 `cgroup_limit_gib`。大机器设置 `--cpus 8` 仍然是大机器。`translation` 或 `other_platform` 只能作为验证参考。脚本不能独立识别所有虚拟化方式。
- 核对 `full_3600s_with_speakers=True`、`time_margin_s>=0` 和计划的每小时分钟数。`xeon-8-draft` 的默认值为 `target_minutes_per_hour=3.5`，其余配置默认 15。确认配置质量时，先看所有轮次最坏的空窗、最长空白、重复、丢弃和未归并发言数，再检查实际录音和结果。`min_union_s` 是输出时间区间并集的最小长度，包含停顿的录音通常低于 3,600 秒。
- 检查程序会校验分窗编号对应的时间、计时记录与发言列表摘要、目标轮数和 EOS 数。CSV 仅汇总配置和数值，省略文件路径、发言、声纹、摘要和主机名称。要比较不同机器，记录每个 `input_group` 对应的机器与输入。原始输出目录仍含会议内容。

## 直接使用 Docker

在离线包目录核对校验和后，先载入本次导出的镜像。按归档提供的 ID 选镜像，可以在同一主机保留多个版本。后续示例共用当前 Bash 会话里的 `image`。

```bash
sha256sum -c SHA256SUMS && docker load -i moss-cpu-8vcpu.tar
image=$(
  while IFS= read -r candidate; do
    if docker image inspect "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      break
    fi
  done < moss-cpu-8vcpu.id
)
docker image inspect --format '{{.Id}}' "$image"
```

确认打印了镜像 ID 后，可以挂载录音和结果目录。

```bash
mkdir -p results
moss_cpu() {
  docker run --rm --platform linux/amd64 --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" --cpus 8 --tmpfs /tmp:rw,nosuid,size=1g \
    -v "$PWD/meeting.wav:/input.wav:ro" -v "$PWD/results:/work" \
    "$image" "$@"
}
moss_cpu run /input.wav --out /work/meeting.json
moss_cpu sweep /input.wav --config 2x4x4 --pin --smt --repeats 3 --out /work/validation
```

上面两条可以单独使用。每次复测请指定新的输出目录。内核自检不需要音频文件。

```bash
docker run --rm --network none "$image" check-int8
docker run --rm --network none "$image" check-vnni
docker run --rm --network none "$image" kernel 4 9 > kernel.csv
docker run --rm --network none "$image" kernel 4 3 --encoder \
  --int8-encoder --head-attn > encoder.csv
docker run --rm --network none "$image" kernel 4 3 --vocab > vocab.csv
docker run --rm --network none "$image" check-amx --full
docker run --rm --network none "$image" kernel 4 3 --amx-encoder int8 --amx-attn > encoder-amx.csv
docker run --rm --network none "$image" kernel 4 3 --amx-prefill bf16 > prefill-amx.csv
```

最后三行仅适用于支持 AMX 的机器。`kernel` 默认模拟单个 Qwen3 投影。`--encoder` 模拟一个 30 秒输入对应的 Whisper 层，未计卷积、加载及语言模型。单层用时只能用于初筛。苹果电脑上的 amd64 转译用于验证功能，转译耗时不能代表原生 x86 性能。

## 不使用容器

若拥有解包后的 Linux 目录，可在 Debian 12 或兼容 glibc 环境使用 CPython 3.12 和目录内的 wheels。可执行文件须保留执行权限。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes \
  --no-index --find-links=wheels -r requirements-linux.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python launch.py run meeting.wav --out result.json
```

模型来自 [OpenMOSS 快照](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910)，CAM++ 取自 [sherpa-onnx 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)。CPU 程序基于 [LocalAI 190a569](https://github.com/localai-org/moss-transcribe.cpp/tree/190a569c13b4b247450f2fb3b2a431244e84833e) 和 [ggml eced84c](https://github.com/ggml-org/ggml/tree/eced84c86f8b012c752c016f7fe789adea168e1e)。本包供本地验证，模型、声纹、样本及依赖的对外分发权未作独立审查。
