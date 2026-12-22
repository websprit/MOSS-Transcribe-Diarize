# 为 MOSS 选择 Intel 或 AMD 机器

**目标是云厂商标称 8 vCPU、32 GB，单条 60 分钟会议录音在 900 秒内完成，包括说话人合并。** 这要求全流程达到 4 倍实时，RTF ≤ 0.25。两个用户各等 30 分钟的并发吞吐即使相同，也无法满足这个要求。以下是选机顺序和成本预算。原生云测试只使用了已有的 OCI E2 Micro，未租用其他规格。价格取自 2026-12-22 的公开目录。

本分支聚焦 [AMX 专用内核](amx.md)。先用可验证 AMX 权限的机器测整场，再用 AMD 或其他云机价格和性能做横向校准。通用 LLM 跑分只用于估算压力，当前没有同口径的原生 8 vCPU MOSS 排名。

## 优先选这些 8 vCPU 实例

| 优先级 | 8 vCPU、32 GB 档 | CPU 拓扑 | 先跑哪些组合 |
|---|---|---|---|
| 本分支首测 Intel AMX | [AWS m8i.2xlarge 或 m7i.2xlarge](https://docs.aws.amazon.com/ec2/latest/instancetypes/gp.html)、[阿里云 ecs.g9i.2xlarge](https://help.aliyun.com/zh/ecs/user-guide/cpu-options-of-general-purpose-instance-families) | AWS 为 Granite Rapids 或 Sapphire Rapids，4 核 × 2。阿里云按默认每核 2 线程 | 先用 4 核，比较重排基线、AMX INT8 和 BF16。再开 SMT，计入声纹成本 |
| 8 个物理核对照 | [AWS m8a.2xlarge](https://docs.aws.amazon.com/ec2/latest/instancetypes/gp.html)、[阿里云 ecs.g9ae.2xlarge](https://help.aliyun.com/zh/ecs/user-guide/general-purpose-instance-families/) | 第五代 AMD EPYC，物理核设计。AWS 9R45 是 8 核 × 1 | 1 × 8 × 4、2 × 4 × 4、1 × 8 × 8，测混合量化与 BF16 编码器 |
| 已有 OCI 账号，优先控价 | [OCI VM.Standard.E6.Flex 或 E5.Flex](https://docs.oracle.com/en-us/iaas/Content/Compute/References/computeshapes.htm)，**4 OCPU + 32 GB** | AMD EPYC 9J45 或 9J14，4 核 × 2。8 OCPU 会超出目标 | 1 × 4 × 4 先占不同物理核，再比 1 × 8 × 4、2 × 2 × 4 与 2 × 4 × 4 |
| 在腾讯云部署 | [标准型 SA9e.2XLARGE32、S9.2XLARGE32](https://cloud.tencent.com/document/product/213/11518) | 两者均为 8 vCPU、32 GB。SA9e 为 AMD EPYC Turin-Classic | 核对[超线程设置](https://cloud.tencent.com/document/product/213/103798)和来宾可用物理核，按相同预算比较 4 与 8 线程 |
| 上一代备选 | [AWS m7a.2xlarge](https://docs.aws.amazon.com/ec2/latest/instancetypes/gp.html) | AMD EPYC 9R14，8 核 × 1 | 与 m8a 完全相同的测试。观察折扣能否抵消耗时差 |
| 在 Azure 优先速度 | [F8ads_v7](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/compute-optimized/fadsv7-series) 与 [F8as_v6](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/compute-optimized/fasv6-series) | 分别为 EPYC 9005 和 9004，8 核 × 1 | 对照 M8a 的配置。Spot 与按需价差较大 |
| 在 Azure 评估 4 核 SMT | [D8as_v7](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dasv7-series)、[D8s_v7](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dsv7-series) 与 [D8s_v6](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dsv6-series) | 分别为 EPYC 9005、Xeon 6 与 Xeon Platinum 8573C，均 8 vCPU、32 GiB | 实测来宾核拓扑与 AMX 能力 |
| 在 Google Cloud 部署 | [n4d-standard-8、n4-standard-8 及 t2d-standard-8](https://docs.cloud.google.com/compute/docs/general-purpose-machines) | 前两者一般为 4 核 × 2。较老的 Tau T2D 为[每 vCPU 一物理核](https://docs.cloud.google.com/compute/docs/cpu-platforms) | 在同一地区比较新一代 AMD、Intel AMX 与 8 个老一代 AMD 核 |
| 长时间有任务 | [Hetzner CCX33](https://www.hetzner.com/cloud/general-purpose/) | 8 个专属 AMD vCPU，32 GB，具体 CPU 型号需实机确认 | 按实际月度已完成录音小时摊销，核查所在地区及 CPU |

组合顺序为进程数 × 每进程 ggml 线程数 × 每进程解码槽数。厂商列的物理核心拓扑不保证独享宿主机的缓存、频率或内存带宽。云上还需检查来宾 CPU 指令、CPU 配额、steal 和持续负载。上表没有假设 8 物理核必然胜过 4 核 AMX，最终排序取决于实测。以价格看，美东 m8a 只比 m7a 贵约 5%，快 5% 便能接近同一录音成本。

[AWS M8i 系列支持 AMX](https://aws.amazon.com/ec2/instance-types/general-purpose/)，仍须检查来宾及 OS 权限。Google Cloud 的 [c4d-standard-8 和 c4-standard-8](https://docs.cloud.google.com/compute/docs/general-purpose-machines) 分别为 31 和 30 GiB，未列入严格 32 GB 档。

## 在同为 8 vCPU 的机器上比较输入和输出

[Spare Cores 的固定数据快照](https://github.com/SpareCores/sc-inspector-data/tree/a6729338aab590696ffebf197d8897e579a4968f/data)中有 16 个候选规格的 CPU 拓扑、内存和小语言模型实测。这里选择同一 llama.cpp 版本 `51f311e0` 和同一个 6.20 亿参数的 Qwen1.5-0.5B-Chat Q4_K_M，CPU 模式、F16 KV、Flash Attention，每种测试跑 5 次。**这些是选机参考，测试程序不含 MOSS 或 Whisper。** 各行来自不同日期和主机，详见[原始记录链接、标准差及日期](../benchmarks/cpu/results/cloud-proxy.csv)。

- [输入 P、生成 D](https://docs.sparecores.com/images/benchmark-llm/workloads)分别为独立的 PP1024 与 TG1024 测试平均 token/s。使用的推理线程数等于所见核数，即 8 核用 8 线程、4 核用 4 线程。后者仍要对照 SMT。TG1024 没有先填入 859 个音频和提示 token，也没有并行解码多个窗口。
- [读带宽](https://docs.sparecores.com/benchmarks/memory-bandwidth)取 `bw_mem rd 512.00` 的 MB/s 除以 1,000，用作大工作集的参考。独立带宽测试、语音转写、语言模型测试并不同时运行。高读带宽不会自动带来高算子吞吐。
- 最后两列回答“如果语言模型部分达到参考速度，编码器还剩多少时间”。每小时留 50 秒给其他环节。用第一组中文的 51,540 个输入、24,506 个输出和 120 个编码窗计算，**每 30 秒编码窗的上限**为 `(900 − 50 − 51540/(a×P) − 24506/(a×D)) / 120`。a 取 1 和 0.7 作为两种假设。0.7 仅用于敏感度分析，并非实测折扣或置信下界。并行时按整机折算，不能直接拿单个进程的耗时比较。

| 机型与原始数据 | 核/线程 | P | D | 读 GB/s | a=1 编码秒/窗 | a=0.7 编码秒/窗 |
|---|---:|---:|---:|---:|---:|---:|
| [AWS m8a.2xlarge](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m8a.2xlarge/0/llm__qwen_0_5b/stdout) | 8/8 | 842.3 | 123.1 | 55.9 | 4.91 | 3.98 |
| [Azure F8ads_v7](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/azure/Standard_F8ads_v7/0/llm__qwen_0_5b/stdout) | 8/8 | 726.7 | 132.7 | 64.0 | 4.95 | 4.04 |
| [OCI E6 4 OCPU](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/oci/VM.Standard.E6.Flex.4-32/0/llm__qwen_0_5b/stdout) | 4/8 | 371.3 | 121.8 | 90.3 | 4.25 | 3.04 |
| [AWS m7a.2xlarge](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m7a.2xlarge/0/llm__qwen_0_5b/stdout) | 8/8 | 554.0 | 89.7 | 40.5 | 4.03 | 2.72 |
| [Azure D8as_v7](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/azure/Standard_D8as_v7/0/llm__qwen_0_5b/stdout) | 4/8 | 407.4 | 104.2 | 50.4 | 4.07 | 2.78 |
| [GCP n4d-standard-8](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/gcp/n4d-standard-8/0/llm__qwen_0_5b/stdout) | 4/8 | 380.7 | 107.9 | 49.8 | 4.06 | 2.77 |
| [GCP t2d-standard-8](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/gcp/t2d-standard-8/0/llm__qwen_0_5b/stdout) | 8/8 | 373.2 | 95.6 | 95.1 | 3.80 | 2.39 |
| [Azure D8s_v7](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/azure/Standard_D8s_v7/0/llm__qwen_0_5b/stdout) | 4/8 | 435.2 | 71.1 | 95.8 | 3.22 | 1.57 |
| [AWS m8i.2xlarge](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m8i.2xlarge/0/llm__qwen_0_5b/stdout) | 4/8 | 452.5 | 59.7 | 71.3 | 2.71 | 0.84 |
| [Hetzner CCX33](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/hcloud/ccx33/0/llm__qwen_0_5b/stdout) | 4/8 | 221.8 | 71.2 | 39.3 | 2.28 | 0.22 |
| [OCI E4 4 OCPU](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/oci/VM.Standard.E4.Flex.4-32/0/llm__qwen_0_5b/stdout) | 4/8 | 199.0 | 60.0 | 38.6 | 1.52 | 预算已用尽 |

**如何用这些数据决策。** M8a 与 E6 的单路生成接近，M8a 的输入处理约为 E6 的 2.27 倍，前者更适合优先冲速度。Azure F8ads_v7 也有 8 个物理核，适合对照。已有 OCI 用户仍值得先测 E6，尤其当推理可以有效利用多槽共享权重时。4 核 Intel 的普通生成数据压力较大，AMX 若能压低编码与预填充时间，结论可能改变。这些行没有单独验证 MOSS 的 AMX 加速。

若改用 S01 的 35,191 个有效输出，其他条件不变，仅 a=1 时 M8a、E6 的每窗编码预算就分别降到约 4.19、3.52 秒。说话密度和输出长度对达标影响很大。拿到实机后，应把上述假设替换为本机实测的输入、生成及编码耗时，再以全流程时间验收。

### 换 BF16 和高并发后，机型排序会变化

再用同一快照中[另一套 CPU 评测](https://docs.sparecores.com/images/vllm-common/)交叉检查。筛选 8 vCPU 的同版 vLLM 0.27.1、GuideLLM 0.7.3、自动配置版本 9、BF16、Qwen2.5-0.5B-Instruct，16 个候选中 5 个符合。RAG 负载为 1,024 输入和 256 输出。下表的首 token 等待与请求完成均为单请求中位数。高负载吞吐取 `throughput` 阶段，所有吞吐单位均为输出 token/s。每行链接为原始记录。[筛选结果、日期、并发量与延迟分布](../benchmarks/cpu/results/cloud-bf16.csv)

| 机器 | 绑定 CPU | 首 token 毫秒 | 单请求完成秒 | 单路吞吐 | 高负载吞吐 | 高负载平均并发 |
|---|---|---:|---:|---:|---:|---:|
| [AWS m8a](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m8a.2xlarge/0/vllm__qwen_0_5b/stdout) | 0–6 | 329 | 6.48 | 39.7 | 243.9 | 26.2 |
| [AWS m8i](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m8i.2xlarge/0/vllm__qwen_0_5b/stdout) | 0–2 | 311 | 7.72 | 33.1 | 257.4 | 27.7 |
| [OCI E6 4 OCPU](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/oci/VM.Standard.E6.Flex.4-32/0/vllm__qwen_0_5b/stdout) | 0、2、4 | 782 | 5.96 | 43.3 | 140.4 | 22.8 |
| [AWS m7a](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m7a.2xlarge/0/vllm__qwen_0_5b/stdout) | 0–6 | 753 | 9.63 | 26.7 | 150.3 | 24.2 |
| [AWS m7i](https://github.com/SpareCores/sc-inspector-data/blob/a6729338aab590696ffebf197d8897e579a4968f/data/aws/m7i.2xlarge/0/vllm__qwen_0_5b/stdout) | 0–2 | 576 | 12.65 | 20.6 | 204.0 | 27.1 |

这一组中 E6 单请求完成最快，M8i 高负载吞吐最高，M8a 在两种条件下都靠前。Intel 机型值得做 BF16 或 AMX 对照。这里的绑定列表指推理用的 OpenMP 线程，来自 `omp_threads_bind`。同一服务还有前端和压测客户端。每轮的请求并发、模型、精度和执行栈与本项目不同。数据没有记录每个算子的指令，用它不能判断 AMX 单独贡献了多少。尤其不能拿 20 多个在途请求的聚合吞吐，替代本项目一条录音的 4 或 8 个槽。

## 超出 8 vCPU 时的扩展备选

如果 8 vCPU 的所有组合都未达标，先分清编码、预填充、逐 token 解码、声纹与异常重试的耗时。编码或预填充最慢时测更快的矩阵内核，解码最慢时测批量与内存带宽。继续增大实例仅作为条件改变后的备选。

### 云实例与裸机

| 场景 | 硬件与可核查的区别 | 第一轮实验 |
|---|---|---|
| [OCI Standard E6 / E5](https://docs.oracle.com/en-us/iaas/Content/Compute/References/computeshapes.htm) | E6 为 EPYC 9J45，E5 为 9J14。现有 E2 Micro 属于另一档共享 CPU | 用同一镜像和相同 OCPU 数比较，运行时重新检查可见的 AVX-512、VNNI、BF16 和 NUMA |
| [AWS C8a / C7a](https://docs.aws.amazon.com/ec2/latest/instancetypes/co.html) | 8xlarge 均为 32 vCPU、32 核、64 GiB，分别为 EPYC 9R45 和 9R14 | 每进程 4、8、16 核，优先测试 Q4_K 重排、Q8_0 普通布局及混合布局 |
| [AWS C8i](https://docs.aws.amazon.com/ec2/latest/instancetypes/co.html) | Xeon Granite Rapids。8xlarge 为 32 vCPU、16 核、64 GiB，16xlarge 为 64 vCPU、32 核、128 GiB | 先每核一个线程。64 GiB 不宜直接沿用 SGLang 约 56 GiB 的默认 KV 池 |
| [阿里云 ECS](https://help.aliyun.com/zh/ecs/user-guide/compute-optimized-instance-families) | c9ae 是 AMD Turin 物理核规格，c9a 也用 Turin，c9i 用 Intel Granite Rapids | 比较 c9ae.8xlarge 与 c9i.8xlarge 及 16xlarge，核实[物理核与超线程设置](https://help.aliyun.com/zh/ecs/user-guide/cpu-options-of-compute-optimized-instance-families)和当地库存 |
| [Google Cloud C4D / C4](https://docs.cloud.google.com/compute/docs/general-purpose-machines) | C4D 是第五代 EPYC Turin，C4 可能是 Intel Emerald Rapids 或 Granite Rapids | 记录 guest CPU 型号，固定机型、区域、内存配比再比较 |
| [Hetzner AX162](https://www.hetzner.com/dedicated-rootserver/ax162/) | 独占 EPYC 9454P，48 核 | 业务全天有队列时，测 6 × 8 核对 3 × 16 核。月租与部署费按实际处理的录音时长摊销 |

### 自有机器

- [Ryzen 9 9950X](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x.html) 有 16 核、双通道内存。先比较单进程 8、12、16 线程和双进程各 8 线程。[Core Ultra 9 285K](https://www.intel.com/content/www/us/en/products/sku/241060/intel-core-ultra-9-processor-285k-36m-cache-up-to-5-70-ghz/specifications.html) 有 8 个性能核和 16 个能效核。先测仅性能核，再把独立进程分配给能效核，比较总完成时间。
- [Threadripper PRO 9975WX](https://www.amd.com/en/products/processors/workstations/ryzen-threadripper/9000-wx-series/amd-ryzen-threadripper-pro-9975wx.html) 为 32 核、8 通道。[EPYC 9555 和 9655](https://www.amd.com/en/partner/articles/epyc-9005-series-processors.html) 分别为 64 和 96 核、12 通道。选购时核实 DIMM 实际填充。更多核心能否带来更低耗时，要结合每个 NUMA 节点实测内存带宽和处理速度。
- [Xeon 6980P](https://www.intel.com/content/www/us/en/products/sku/240777/intel-xeon-6980p-processor-504m-cache-2-00-ghz/specifications.html) 有 128 核，上游给出了[同模型 BF16 实测](https://github.com/sgl-project/sglang-omni/pull/5286)。验证机的线程数、NUMA 局部性和其他任务会影响结果，无法将数字直接套到一台 16 核虚机。

## 成本怎么算

单条录音在独占实例上用时 T 分钟，纯计算费为 `小时价 × T / 60`。同时开 P 台等价机器再乘 P。若一个实例混跑多条录音，改用整个计费时段的总费用除以验收通过的录音小时数。下表给出 **15 分钟的成本预算** 和更快完成时的对比。两列用时均是假设，未计磁盘、网络、税、最低计费、冷启动与空闲。

| 8 vCPU、32 GB 规格 | 美元 / 机时 | 15 分钟时美元 / 录音小时 | 10 分钟时美元 / 录音小时 | 若 G6 用 3 分钟，CPU 同价耗时 |
|---|---:|---:|---:|---:|
| OCI E6 或 E5 · 4 OCPU | 0.18400 | 0.04600 | 0.03067 | 13.12 分钟 |
| Azure D8as_v7 | 0.36300 | 0.09075 | 0.06050 | 6.65 分钟 |
| Azure D8s_v6 | 0.40300 | 0.10075 | 0.06717 | 5.99 分钟 |
| AWS m7i.2xlarge | 0.40320 | 0.10080 | 0.06720 | 5.99 分钟 |
| AWS m8i.2xlarge | 0.42336 | 0.10584 | 0.07056 | 5.70 分钟 |
| AWS m7a.2xlarge | 0.46368 | 0.11592 | 0.07728 | 5.21 分钟 |
| AWS m8a.2xlarge | 0.48688 | 0.12172 | 0.08115 | 4.96 分钟 |
| Azure D8s_v7 | 0.52900 | 0.13225 | 0.08817 | 4.56 分钟 |
| Azure F8as_v6 | 0.54600 | 0.13650 | 0.09100 | 4.42 分钟 |
| Azure F8ads_v7 | 0.68600 | 0.17150 | 0.11433 | 3.52 分钟 |

AWS g6.xlarge 的美东按需价为 0.80480 美元/机时。假设 L4 处理一小时用 3 分钟，单条计算费为 0.04024 美元。如果 L4 实际用时 6 分钟，最后一列全部翻倍。代入 `GPU 分钟数 × GPU 小时价 / CPU 小时价` 即得同价分界。OCI 达标用足 15 分钟时，L4 要超过 3 分 26 秒，OCI 的运行费才更低。已有空闲 CPU、包年服务器或 GPU 有较长启动等待时，应按实际账单另算。

- OCI E6 和 E5 的 OCPU 是 0.03 美元/小时，内存为 0.002 美元/GB 小时。已核对 [Oracle 官方说明](https://blogs.oracle.com/cloud-infrastructure/oci-launches-e6-standard-compute-powered-by-amd)和[官方报价 API](https://apexapps.oracle.com/pls/apex/cetools/api/v1/products/?currencyCode=USD) 的按需项目 B111129、B111130、B97384、B97385。
- Azure 采用 [Microsoft 零售价格 API](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices) 的美国东部 eastus、Virtual Machines、Linux、Consumption 项，按 `armSkuName` 过滤。当次 D8as_v7 与 D8s_v6 的 Spot 分别为 0.067954、0.084993 美元/机时。若 15 分钟完成且未遭回收，约为 0.0170、0.0212 美元/录音小时。[Azure Spot 没有可用性 SLA](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms)，可能被回收，适合容许重试的队列。压测脚本未实现自动恢复，重跑时要计入此前已消耗的机时。
- AWS 使用美国北弗吉尼亚 `us-east-1`，Linux 共享租用、无捆绑软件、OnDemand、RunInstances、Used。见 [AWS 价格目录说明](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/price-changes.html)、[EC2 同区域版本目录](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261222000154/us-east-1/index.csv)和 [G6 规格](https://aws.amazon.com/ec2/instance-types/g6/)。[筛选后的 SKU 与价格](../benchmarks/cpu/results/prices.csv)保留了价格版本。地区、促销和折扣均会改变结果。

### 用同一模型的 H100 实测再核一次

[仓库快照](../README_zh.md#L319-L338)和 [SGLang Omni 的 aishell4_long 对照](https://sgl-project.github.io/sglang-omni/cookbook/moss_transcribe_diarize.html#aishell4-long)给出单张 H100 80 GB、并发 1、未启用草稿模型时的平均 RTF 0.0197。若保持该速率，一小时对应 **70.92 秒**。这是不同录音上服务端 RTF 的等比例换算，不是一小时单文件的实测。其测试条件也不同于分窗加 CAM++。

以 [Lambda 单卡 H100 SXM 80 GB](https://lambda.com/instances)当日页面的每机时 4.89 美元为**价格情景**。假设能在这台机器复现上述速率、持续满载并按有效时间摊销，计算费是每录音小时 0.0963 美元。对应的 CPU 同价时间为 M8a 11.87 分钟、M8i 13.65 分钟、E6 31.41 分钟。**E6 若达到 15 分钟，费用也有优势。M8a 在该情景下需要跑进约 11 分 52 秒，才同时满足时限和费用目标。** 未在 Lambda 自测。这里比较按需价与服务端基线，不能据此替用户选择供应商或认定自己租到的 GPU 一定更贵。

[Lambda 按分钟计费](https://docs.lambda.com/platform/billing/)，实例健康检查通过后至终止前的时间都计入账单。若只开一次且花 70.92 秒，单算这段至少要付两分钟约 0.163 美元，还需留加载、部署与空闲成本。长队列中，GPU 并发和投机解码也可能压低单条成本。实际决策时将两边的总账单除以通过质量检查的总录音小时。

## 多核与多机的边界

- 一条 60 分钟会议切成 60 段时，单段的逐 token 生成仍依赖前文。4 路解码共享一份模型，编码器和预填充可能仍逐段运行。第二个进程可以并行编码，但要额外分配内存。并行度超过可用片段数不会有额外收益。
- 先把一个推理进程和它的内存放在同一 NUMA 节点，随后在其他节点放副本。检查 `lscpu -e=CPU,CORE,SOCKET,NODE`、容器 CPU 配额和 `/proc/self/status` 的允许列表。不要假设连续逻辑核编号对应不同物理核。K8s 的 CPU limit 单独不能保证物理核独占，需查[CPU Manager 策略](https://kubernetes.io/docs/tasks/administer-cluster/cpu-management-policies/)。
- 一台机器有 P 个进程，每进程 B 路、每批实测 t 秒。固定等长、同步批次的粗估为 `启动 + ceil(60 / (P × B)) × t + 合并`。连续补位时记录实际时间。以 15 分钟为目标，给启动和说话人合并留 60 秒，ASR 共剩 840 秒。单进程 4 路有 15 批，每批预算 56 秒。2 进程各 4 路有 8 批，每批并行墙钟预算 105 秒。调度、抢占和尾批也要从该预算中扣除。
- 多台机器处理一条会议时，按片段编号提交。优先给空闲进程补下一段，每片带原始偏移、说话人局部编号和录音 ID。调度方按录音分组后统一做一次声纹聚类，失败只重跑对应片段。不要把每段的相同说话人编号直接当成同一个人。
