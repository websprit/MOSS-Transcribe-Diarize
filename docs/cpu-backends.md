# MOSS-Transcribe-Diarize 0.9B 的 x86 CPU 后端核查

核查时间为 2026-12-22，仓库版本为 `79c675f`。下表引用各移植作者的测试。自测数据、适用硬件、复现实验和报价见[中文 CPU 性能报告](cpu-performance.md)。Xeon AMX、AMD 桌面 CPU 和通用 x86 路线都有可运行实现。这些公开结果的负载不同，无法直接比较高端 Xeon 与 EPYC 的性价比。

## 实测能说明什么

RTF = 处理秒数 / 音频秒数。小于 1 表示离线处理快于播放速度。各行的音频、计时范围与实现不同，只做同行内对照。

| 来源与条件 | 实测 | 使用边界 |
|---|---|---|
| [SGLang Omni Intel CPU 验证][sgl-tested]，Xeon 6980P、BF16、PyTorch 2.14.0+cpu、SGLang 1.0.0 | 单请求 60 / 120 / 600 秒音频用时 9.3 / 25.5 / 200 秒，四路并发 13.2 秒，顺序 33.3 秒 | 10 分钟 AMI 四人会议 cpWER 6.9%。四路音频长度未列。机器有其他任务，修正了线程亲和性，突发并发后观察到解码降速 |
| [LocalAI moss-transcribe.cpp 基准][local-bench]，未注明型号的 20 核 x86，8 线程、FP32，预热后扣除加载 | 11 / 44 / 132 秒音频，ggml 的 RTF 为 0.59 / 0.55 / 0.78，PyTorch 为 0.96 / 0.98 / 1.23 | 三段输出一致。作者报告 20 线程反而更慢，线程数应按机器重测 |
| [LocalAI 量化卡][local-gguf]，同类配置，11 秒 JFK 样本，**包含加载** | Q8_0 用时 3.97 秒，Q5_K 用时 4.47 秒，Q4_0 用时 3.57 秒 | 前两者在该样本逐字节一致。Q4_0 有一处时间戳偏移 0.07 秒。更低位宽不保证更快 |
| [Handy transcribe.cpp][handy-bench]，AMD Ryzen 7 PRO 4750U，纯 CPU，预热一次后取三次均值 | 11 / 35.3 秒音频，Q8_0 用时 7.54 / 21.08 秒，Q4_K_M 用时 6.90 / 19.24 秒 | 计时含 mel、编码、解码。取结构化说话人须打开 `--diarize`。该测试未报告多人分离准确率 |
| [Soniqo ONNX INT8-ENC][ort]，ONNX Runtime CPU，24 核、算子内 12 线程，型号未披露 | 作者标为 “20 s decode” 的耗时从 4.140 降至 3.118 秒，峰值驻留内存从 5274 降至 3251 MB | 编码器 MatMul 动态 INT8，解码器同时从 FP16 改为 FP32，无法单独归因。FLEURS 普通话 50 条两版 CER 均为 9.99%，均为单人朗读 |

**量化要看失败样本。** Handy 去除说话人和时间戳后，LibriSpeech test-clean 的 BF16 / Q8_0 / Q4_K_M 英文 WER 分别为 2.08% / 1.93% / 2.59%，Q4_K_M 出现空输出、语言切换与重复。这组[质量测试][handy-quality]用的是 CUDA L4。建议用真实多人会议另测中文 CER、按说话人匹配的 cpCER、时间戳误差与截断率。[评测口径][handy-bench]

## 长会议的关键差别

按[发布配置][config]及[处理器配置][processor]，一小时音频有 45,000 个音频 token。每 5 秒[写入秒数的各位数字](../moss_transcribe_diarize/processing_moss_transcribe_diarize.py#L174-L196)，额外增加 2,661 个 token，另计提示词及生成文本。每个 token 的 KV 缓存含 `2 × 28 层 × 8 个 KV 头 × 128` 个元素。以下是单请求的理论张量大小，实际进程内存还受分配策略、工作区等影响。

- **LocalAI `190a569`** 的[预填充][local-prefill]一次处理全部输入，[注意力][local-attn]显式构建分数矩阵。即使只计 45,000 个音频 token，一份 FP32 分数矩阵也约为 `16 × 45000² × 4 B ≈ 120.7 GiB`。该版[缓存为 FP32][local-kv]，每 token 224 KiB，按[输入长度加生成上限再加 16][local-size]预留。量化模型权重不会消除这两项开销。
- **Handy `fcdf11c`** 的[单条推理][handy-one]默认每 [2,048 个 token][handy-chunk]分块预填充并保留同一份 KV，无需切断说话人上下文。分块降低工作区峰值，全注意力总计算量仍随长度平方增长。[生成预算][handy-budget]按音频 token 数的两倍加 128 估算，再受剩余上下文限制。若上下文上限取 131,072，一小时输入会让 FP16 KV 预留达到 14 GiB，远高于仅计音频 token 的 4.81 GiB。还要注意，只要一条提示超过分块阈值，该版本就将[整批转为串行][handy-batch]。建议长短录音分队列，长录音单独测多进程吞吐与内存。

## 平台与接入选择

比较不同 CPU 时，先在各台机器上跑相同的 Handy [命令行参数][handy-cli]。以下示例使用该项目自带的 CLI、配套的 Q8_0 文件和 16 kHz 单声道 WAV。8 线程只是起测点，分别试 4、8、16 和更多物理核，记录首轮及后续耗时、峰值内存、最后一个时间戳和说话人标签。

```bash
build/bin/transcribe-cli -m MOSS-Transcribe-Diarize-Q8_0.gguf \
  --backend cpu --threads 8 --kv-type f16 --repeat 4 \
  --diarize --timestamps segment meeting.wav
```

| 平台或后端 | 已核实的兼容性与优先试验 |
|---|---|
| SGLang Omni | [Intel CPU 指南][sgl-guide]给出了 AMX 运行方式。默认 4 路会为 KV 池预留约 56 GiB，可限制总 token 数。先复核[线程绑定问题][sgl-affinity]和长时间运行稳定性 |
| Intel Xeon | [第 4、5 代可扩展至强和 Xeon 6 P 核系列支持 AMX BF16 / INT8][intel]。先在编码和预填充对照 [PyTorch + oneDNN 的 BF16 路径][torch]。本仓库 [ModelRunner](../moss_transcribe_diarize/app/model_runner.py#L191-L205) 在 CPU 强制 FP32，要绕过或调整此处。用 [`ONEDNN_VERBOSE=profile_exec`][verbose] 核查实际执行的矩阵算子和精度，正式计时关闭日志 |
| AMD EPYC | [9004 Zen 4][zen4] 支持 AVX-512 BF16、VNNI，使用 256 位数据通路分两次执行。[9005 Zen 5][zen5] 支持完整 512 位数据通路及 [VNNI、BF16][zen5-ai]。可测 ggml Q8_0 和 BF16 线性层。检查实际内存通道填充与 NUMA 绑定，单条解码与多路吞吐分别扫线程数。[AMD 内存指南][dimm] |
| vLLM CPU | [模型总表][vllm-all]已列 MOSS，但 [Xeon CPU 验证表][vllm-cpu]未列。AMD Zen 4/5 的 CPU 版可在检测到 AVX-512 且装有 `zentorch` 时走 [ZenDNN 线性层][vllm-zen]。需先验证音频输入、长上下文、带说话人的完整输出，再投入并发调优 |
| OpenVINO / ONNX Runtime | [Safenotes][ov] 提供 FP16 音频编码器、INT8 权重的有状态语言模型及词嵌入，提示词组装和解析需另接，未给出 Xeon 实测。[Moonbox][moon] 提供含 CPU 入口的 ONNX 三图及 Python 代码，公布的 RTF 来自 CUDA。[其脚本][moon-code]每 2 秒插入标记，与上述权重配置的 5 秒不同，比较前要对齐输入 token |

[local-bench]: https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/benchmarks/BENCHMARK.md
[local-gguf]: https://huggingface.co/mudler/moss-transcribe.cpp-gguf/blob/54e4bbd17da3f84adf1c1bcf7791b9b9266f741e/README.md
[handy-bench]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/docs/models/moss-transcribe-diarize.md
[handy-cli]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/examples/cli/main.cpp#L55-L88
[handy-quality]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/docs/porting/families/moss.md#L166-L190
[ort]: https://huggingface.co/soniqo/MOSS-Transcribe-Diarize-0.9B-ONNX-INT8-ENC/blob/39edd23a9a41ac418844f34178aa3140374070ca/README.md
[config]: https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/10304d926740cf5a5cee05a268086e3265197910/config.json
[processor]: https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/10304d926740cf5a5cee05a268086e3265197910/processor_config.json
[local-prefill]: https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/src/qwen3_decoder.cpp#L150-L154
[local-attn]: https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/src/qwen3.cpp#L130-L142
[local-kv]: https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/src/qwen3_decoder.cpp#L58-L72
[local-size]: https://github.com/localai-org/moss-transcribe.cpp/blob/190a569c13b4b247450f2fb3b2a431244e84833e/src/transcribe.cpp#L48-L55
[handy-one]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/src/arch/moss/model.cpp#L884-L943
[handy-chunk]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/src/causal_lm/causal_lm.h#L190-L198
[handy-budget]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/src/transcribe-decode-budget.h#L29-L37
[handy-batch]: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/src/arch/moss/model.cpp#L1212-L1250
[intel]: https://www.intel.com/content/www/us/en/products/docs/accelerator-engines/what-is-intel-amx.html
[torch]: https://pytorch.org/blog/empowering-pytorch-on-intel-xeon-scalable-processors-with-bfloat16/
[verbose]: https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html
[zen4]: https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/58015-epyc-9004-tg-architecture-overview.pdf#page=16
[zen5]: https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/user-guides/58462_amd-epyc-9005-tg-architecture-overview.pdf#page=10
[zen5-ai]: https://www.amd.com/en/developer/resources/technical-articles/2025/speculative-llm-inference-on-the-5th-gen-amd-epyc-processors-wit.html
[dimm]: https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/58476_amd-epyc-9005-tg-vmware-network.pdf#page=8
[vllm-all]: https://docs.vllm.ai/en/stable/models/supported_models/
[vllm-cpu]: https://docs.vllm.ai/en/stable/models/hardware_supported_models/cpu/
[vllm-zen]: https://docs.vllm.ai/en/stable/getting_started/installation/cpu/#amd-zen-optimizations
[ov]: https://huggingface.co/johnpattern/safenotes-moss-hq/blob/5a00a83d944fe2590a49dbaf13271ed657dd5b31/README.md
[moon]: https://huggingface.co/moonbox-dev/MOSS-Transcribe-Diarize-ONNX/blob/31cef6bda556ba4b7af6bdec36e04d97dd790211/README.md
[moon-code]: https://huggingface.co/moonbox-dev/MOSS-Transcribe-Diarize-ONNX/blob/31cef6bda556ba4b7af6bdec36e04d97dd790211/int4/pipeline.py#L52

[sgl-tested]: https://github.com/sgl-project/sglang-omni/pull/5286
[sgl-guide]: https://sgl-project.github.io/sglang-omni/cookbook/moss_transcribe_diarize.html#intel-cpu
[sgl-affinity]: https://github.com/sgl-project/sglang-omni/pull/4733
