# 在没有 AMX 的机器上验证

两条路径解决不同的问题。主机软件仿真用于跑完整模型和标注音频，Bochs 用于验证编译器生成的真实 x86 指令以及 Linux 的 XTILEDATA 权限。两者都不能给出原生 Xeon 的吞吐或价格性能结论。

## 软件 tile 仿真

在仓库根目录使用单独的构建目录。需要 C++17、CMake、Git、patch 和 Python 3.12。支持 ARM NEON 和标量实现。

```bash
BENCH="$PWD/benchmarks/cpu"
WORK="$PWD/runs/sim-amx"
MTD_AMX_SIMULATE=ON bash "$BENCH/build.sh" "$WORK"
"$WORK/build/moss-check-amx" --full
"$WORK/build/moss-kernel-bench" 4 1 encoder int8 tile-attn
```

仿真构建不会发出 AMX 指令。完整语音测试可在另一新目录运行 `bash "$BENCH/setup.sh" "$PWD/runs/sim-full" simulate` 并照[主说明](../README.md)运行 `benchmark.py`。直接用 `run.py` 或 `sweep.py` 时显式传入 `--simulate-amx` 和所需的 AMX 选项。日志缺少执行计数或引擎不匹配时返回失败。

## 指令级测试

[Bochs 固定版本](https://github.com/bochs-emu/Bochs/tree/cd8828ff9a2d9c0cc35075aba8ac53a9029cce72) 内运行 Debian 的 x86-64 Linux 云内核和 BusyBox initramfs。默认只送入 `moss-check-amx` 和运行库，不需要权重、音频、特殊内核模块或特权容器。示例在 macOS arm64、Clang、Docker 上验证过，构建配置使用 GCC 12 的 Linux x86-64 交叉编译器。依赖 Docker、Git、CMake、make 和本机 C/C++ 编译器。首次下载源码、工具与内核需要联网。

```bash
BENCH="$PWD/benchmarks/cpu"
WORK="$PWD/runs/verify-isa"
SOURCE_ONLY=1 bash "$BENCH/build.sh" "$WORK"
docker build -f "$BENCH/Dockerfile.cross" -t moss-cross:local "$BENCH"
mkdir "$WORK/bin"
docker run --rm --network none -v "$WORK/source:/src:ro" -v "$WORK/bin:/out" \
  -v "$BENCH/compile-x86.sh:/build.sh:ro" moss-cross:local sh /build.sh /src /out
CC=clang CXX=clang++ bash "$BENCH/emulation/run.sh" \
  "$WORK/bin/amx/moss-check-amx" "$WORK/vm"
```

可选地在最后一条命令前设置 `MOSS_TEST_PROBE=1`。此时还要求 Docker 能运行 `linux/amd64` 的 `python:3.12-slim-bookworm`。脚本复制其中的 Python、标准库、lscpu 和必要的动态库，在模拟的 Linux 下先用 `python3.12 -S` 执行原样的 [probe_amx.py](../probe_amx.py)。来宾只有 1 个虚拟核，应同时看到 `candidate=true`、`guest_cpus=1` 和 `eight_vcpu_visible=false`，随后由单独的 C++ 进程重新申请权限并执行指令测试。

还可以设置 `MOSS_GQA_CHECK="$WORK/bin/amx/moss-check-gqa"`，同时在模拟器内验证 AVX-512 的解码注意力。此时来宾会分别运行两个可执行文件，脚本检查 24 组用例、196,608 个数值和 `width=16`，以免误跑标量后端。可与 `MOSS_TEST_PROBE=1` 组合。

若已有原生 Linux 包，直接将 `bin/amx/moss-check-amx` 传给最后一条命令即可。`BOCHS_REPO` 可设为含固定提交的本地 Git 仓库，`BOCHS_TOOLS` 可指定本地已构建的工具镜像。复用目录时会复用编好的 Bochs。更改补丁后使用新目录。Dockerfile 使用 Debian 12 当期云内核，记录的软件包校验值对应本次运行，之后的 APT 镜像可能提供更新的内核。

`run-*/serial.log` 记录来宾内核和自检结果。`engine=hardware` 表示来宾执行了编译为硬件指令的分支。这里的 CPU 仍是软件模拟的 Sapphire Rapids。`vm.log` 中出现 `AMX first-use XFD #NM`，随后两组检查完成且来宾返回零才视为通过。Bochs 收到 ACPI 关机命令后可能以非零值退出，因此脚本检查来宾的完成标志和具体计数。不要将模拟器的 IPS、时钟或来宾运行时间用于性能推算。

两次来宾验证分别使用离线包的 AMX 二进制，以及 GCC 12.2 开启 `MTD_NATIVE_AMX=ON`、将 `-march=native` 替换为 `-march=sapphirerapids` 的交叉编译版本。两个版本都通过了相同测试，均记录到 6 次 XFD 首次使用异常。[编译版本及自检计数](../results/amx-check.json)中保存了各自的可执行文件 SHA-256。

## 补丁范围和局限

- 该修订的 [AMX 指令实现](https://github.com/bochs-emu/Bochs/blob/cd8828ff9a2d9c0cc35075aba8ac53a9029cce72/bochs/cpu/avx/amx.cc) 将有符号分量按无符号字节扩展，正负交替用例首先暴露了偏差。补丁在所有带符号输入位置显式转为 8 位有符号值。计算参考逻辑独立于 Bochs。指令语义参见 [Intel 软件开发手册](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)。
- 补丁补入本测试需要的 XFD 能力位、XTILEDATA 的 XSTATE 属性、两个 MSR 和首次使用的设备不可用异常。来宾的 Linux 内核及应用权限检查保持原样，参见 [Linux XSTATE 文档](https://docs.kernel.org/arch/x86/xstate.html)。这里只覆盖需要的指令以及单个虚拟核的使用场景，未实现通用 XFD 虚拟化。
- 启动参数 `clearcpuid=580` 只用于这个模拟器，关闭会影响该组合引导的 FSRM 快速短字符串特性。不要应用到真机。
- [测试](../test_amx.cpp)覆盖零值、正负值、末尾不足 32 行、不同通道和分组。常规投影检查用串行调用重现 1、8 份任务的索引分配。注意力检查包含多头、双窗和 1,500 帧，另用两条 ggml 工作线程检查小尺寸。独立参考实现没有复用内核打包。长序列选择性核对输出行。
- [补丁](bochs-amx.patch)仅用于单独构建 Bochs，按上游 GNU LGPL 2.1 或后续版本提供，版权归 Bochs 贡献者和相应修改者。见 [COPYING.LGPL](COPYING.LGPL)。它不编入 MOSS，也不包含在推理镜像中。
