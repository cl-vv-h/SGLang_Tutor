# TileLang Ascend 01：跟着向量加法读懂分块、SIMT 与 SIMD

**简体中文** | [English](../../../en/ascend-kernel-infra/tilelang-ascend/01-vector-add-and-tile-model.md)

两个长度相同的向量相加，数学上只需逐元素执行加法。写成 TileLang kernel 时，要指定**每块处理哪一段、数据放在哪里、块内怎样完成加法**。本讲用上游 Ascend 950 的真实样例从 Python tensor 一直追到设备侧 UB 和寄存器。

源码固定为 `tile-ai/tilelang@e5a02f9aab3f2648b2a5b530b904312333f5fa1f`，使用显式 `tilelang.ascend.language` 方言与 `target="ascend"`。上游将这条路径面向 **Ascend 950**，默认架构为 `dav-3510`。下文的 API、SIMD 寄存器宽度和命令均按这条路径解释。[后端编程指南](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md) · [官方向量加法](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_vecadd.py)

## 1. 一次调用的输入和输出

Host 中的 `a`、`b` 是两个连续的一维 NPU tensor。设备函数声明 `A`、`B`、`C` 三个全局缓冲区参数，均为 FP32、形状 $`[N]`$。设备把结果写进 `C`。编译包装器用 `out_idx=-1` 把最后一个参数标为输出，因此 Python 调用传入两个输入并接收输出。样例用 PyTorch 的加法结果作参考。

```math
C_i=A_i+B_i,\qquad i\in\{0,\ldots,N-1\}.
```

源码入口的两行调用如下。`vector_add(n, mode)` 在 Host 侧构造 `PrimFunc`，其中 `n` 与 `mode` 用于生成专门化的程序。`kernel(a, b)` 才把实际 tensor 交给编译后的可调用对象。[样例入口](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_vecadd.py)

```python
kernel = tilelang.compile(vector_add(n, mode), target="ascend", out_idx=-1)
torch.testing.assert_close(kernel(a, b), a + b)
```

同一个已编译 kernel 可以反复接收形状和 dtype 匹配的输入。若要换样例长度或切换 SIMT/SIMD，就用相应配置重新构建函数，再交给编译器。CANN、毕昇及设备二进制在部署中的位置见 [CCE 与毕昇](../03-cce-bisheng-and-kernel-toolchains.md)。

## 2. 一个 block 怎样拿到自己的 tile？

样例固定 64 个逻辑 block，每 tile 含 8192 个元素。`T.Kernel(num_blocks) as bx` 给出一个 block 的逻辑编号 `bx`，然后该 block 在同一次 kernel 调用内执行若干轮。用 $`G`$ 表示 block 数，$`Q`$ 表示每 tile 的元素数，$`S`$ 表示每个 block 的迭代次数。

```math
G=64,\qquad Q=8192,\qquad S=\frac{N}{GQ}.
```

一次迭代处理一个 tile。同一 block 在两轮之间跳过其他 block 负责的 $`G-1`$ 个 tile。轮次 $`s`$ 和 block 编号 $`b`$ 共同决定 tile 编号与全局起点。

```math
t=sG+b,\qquad \mathrm{begin}=tQ,\qquad \mathrm{end}=\mathrm{begin}+Q,\qquad
b\in\{0,\ldots,G-1\},\quad s\in\{0,\ldots,S-1\}.
```

先拿一个小尺寸手算。设 $`G=2,Q=4,N=16`$，则 $`S=2`$。

| 执行实例 | 第 0 轮 | 第 1 轮 |
|---|---|---|
| block 0 | tile 0，元素 $`[0,4)`$ | tile 2，元素 $`[8,12)`$ |
| block 1 | tile 1，元素 $`[4,8)`$ | tile 3，元素 $`[12,16)`$ |

每轮把相邻 tile 分给相邻 block，每个 block 继续处理下一轮。图中的箭头只表示**同一 block 内的逻辑迭代顺序**。各 block 可以独立推进。

```mermaid
flowchart LR
  B0["block 0"] --> T0["step 0 · tile 0<br/>元素 0 到 3"] --> T2["step 1 · tile 2<br/>元素 8 到 11"]
  B1["block 1"] --> T1["step 0 · tile 1<br/>元素 4 到 7"] --> T3["step 1 · tile 3<br/>元素 12 到 15"]
```

回到官方脚本。`--no-bench` 运行的正确性样例使用 $`N=2^{20}=1048576`$。共有 128 个 tile，所以每个 block 处理 2 轮。

| 执行实例 | 第 0 轮 | 第 1 轮 |
|---|---|---|
| block 0 | tile 0，$`[0,8192)`$ | tile 64，$`[524288,532480)`$ |
| block 1 | tile 1，$`[8192,16384)`$ | tile 65，$`[532480,540672)`$ |
| block 63 | tile 63，$`[516096,524288)`$ | tile 127，$`[1040384,1048576)`$ |

这个映射覆盖整个一维张量且没有重复写入。反过来看任意 tile，编号除以 $`G`$ 的商给出轮次，余数给出 block。样例检查 $`N`$ 是 $`GQ=524288`$ 的正整数倍，所以每次搬运都恰好是一整块。要扩展到任意长度，需要处理末尾范围，确保输入和输出的 GM 访问都在界内，再为无效 lane 提供掩码或填充。

## 3. 一个 tile 如何从全局内存流经 UB？

下面只画某一个 block 的某一轮。GM（Global Memory）保存完整张量。`T.copy` 按源码中的切片搬运数据，`T.alloc_shared` 在这个 Ascend 方言里为向量核 AIV 准备 UB（Unified Buffer）片上缓冲。用任意有效的 `begin` 代入，就能跟着一个元素走完整条路径。

```mermaid
flowchart TB
  GA["GM · A 的当前切片<br/>8192 × FP32"] -->|T.copy| A["UB · a<br/>8192 × FP32"]
  GB["GM · B 的当前切片<br/>8192 × FP32"] -->|T.copy| B["UB · b<br/>8192 × FP32"]
  A --> VF["AIV · Vector Function<br/>SIMT / SIMD 逐元素相加"]
  B --> VF
  VF --> C["UB · c<br/>8192 × FP32"]
  C -->|T.copy| GC["GM · C 的同一切片<br/>8192 × FP32"]
```

| 程序中的量 | 所在位置 | shape 或含义 |
|---|---|---|
| `A`、`B`、`C` | GM | 各 $`[N]`$，每元素 4 字节 |
| `begin` | 设备程序中的索引 | 此轮第一个元素的全局下标 |
| `a`、`b`、`c` | 每个 block 的 UB | 每个版本各 $`[8192]`$，每个缓冲区版本占 32 KiB |
| `i` | 当前 tile 内 | 对应全局下标 $`\mathrm{begin}+i`$ |

样例把循环标成 `T.Pipelined(..., num_stages=2)`，并用 `T.annotate_buffer_versions` 显式为三个 UB 缓冲各申请两个版本。这样某轮的结果还在从 UB 写回 GM 时，另一轮的数据可以准备到不同版本。编译器根据读写依赖安排可重叠的任务，并在同一版本重用前安排同步。冷启动、流水收尾和实际指令调度都会影响重叠程度。[后端调度说明](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#writing-ascend-kernels) · [搬运、计算与流水](../foundations/03-memory-pipeline-and-sync.md)

按源码缓冲声明估算，两个版本共占用以下 UB 有效载荷。编译器实际分配还要考虑对齐、生成的临时量和架构保留空间。

```math
3\times2\times8192\times4\ \mathrm{B}=196608\ \mathrm{B}=192\ \mathrm{KiB}.
```

这里的两个 stage 与上一节算出的两轮碰巧相同。stage 数决定流水缓冲和可并行安排的窗口，迭代数取决于输入长度。固定源码中的回归测试使用 $`N=2^{21}`$，每个 block 跑四轮，覆盖两个版本被复用的情况。[上游回归测试](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/test_vecadd.py)

## 4. 相同数据、两种 AIV 计算写法

两种模式使用同样的 64 个 block、同样的切片公式和 GM 与 UB 搬运。差异发生在图中的 **Vector Function（VF）**，也就是 AIV 的向量计算区域。

| | SIMT | 显式 SIMD |
|---|---|---|
| VF 声明 | `T.SimtVF(threads=2048)` | `T.SimdVF()` |
| 编程对象 | 将 `T.Parallel(tile)` 的逐元素工作映射到线程 | 使用 SIMD 寄存器与 lane 掩码 |
| 相加 | 每个逻辑索引计算自己的一个 FP32 和 | `T.simd.vld` 把 UB 数据装入寄存器，`vadd` 对多 lane 相加，`vsts` 存回 UB |
| 当前 tile 大小 | $`8192/2048=4`$ 个元素/线程（按工作量平均） | $`8192/64=128`$ 组，每组 64 个 FP32 元素 |

SIMT 中，`T.Parallel` 描述的是索引空间。TileLang 编译器负责线程映射，源码无需为每个线程手算它的下标。这里的 2048 是单个 block 中 VF 的逻辑线程数。一次 kernel launch 启动 64 个这样的逻辑 block。

显式 SIMD 中，Ascend 950 的向量寄存器宽度为 256 字节，所以一个 FP32 向量有 $`256/4=64`$ 个 lane。`T.simd.pset(32)` 中的 32 是**元素位宽**。默认模式为 `PAT_ALL`，这个样例的一组 64 个 lane 全部参与计算。内层循环第 $`j`$ 组在 UB 从 $`64j`$ 开始读写，然后外层 `T.copy` 把完整的结果 tile 写回 GM。[寄存器宽度](https://asc.gitcode.com/api/SIMD-API/c_api/defs/type/data_type_definition.html) · [TileLang 的 SIMD 接口定义](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/simd.py)

## 5. 跟自己的代码对照

| 写法 | 你描述的内容 | 继续阅读 |
|---|---|---|
| TileLang Ascend | 声明 GM 切片、UB 缓冲、搬运与 VF，再由默认调度路径安排流水与必要同步 | [上游 Ascend 方言说明](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#writing-ascend-kernels) |
| Triton-Ascend | 用 program ID 构造一组地址，用 `tl.load`、元素表达式和 `tl.store` 描述 tile，再由后端降低到设备执行 | [Triton 的向量加法](../triton-ascend/01-program-grid-tile.md) |
| Ascend C | 使用 `GlobalTensor`、`LocalTensor`、`DataCopy` 显式表达地址域和搬运。队列式写法会管理 `TPipe`、`TQue` | [Ascend C 的 Add 工程](../ascend-c/02-add-operator-end-to-end.md) |

`tile-ai/tilelang-ascend` 也提供了 Ascend 适配，文档中的 `T.Kernel(..., is_npu=True)` 和 `T.alloc_ub` 属于它自己的方言和版本。读代码先对照仓库、分支与 import，确认在跟哪条实现路径。[独立适配仓库](https://github.com/tile-ai/tilelang-ascend)

## 6. 运行正确性样例与理解带宽结果

在配套的 Ascend 950 主机上，按固定提交的指南安装匹配的驱动、CANN（含 `bisheng` 与配套 `ld.lld`）、PyTorch、`torch_npu`，并构建启用了 Ascend 的 TileLang。从 **TileLang 源码仓库根目录**运行上游示例。本文核对了命令与源码，未在 NPU 上执行。[上游安装与构建](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#installation) · [样例运行说明](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/README.md)

```bash
python examples/ascend/example_vecadd.py --mode all --no-bench
```

两种模式都通过 `torch.testing.assert_close` 时，上游脚本会各输出一条 `correctness passed`。样例的可选性能测试使用 $`N=2^{30}`$，单算两份输入和一份输出的 FP32 有效载荷就需要 12 GiB。

对向量加法，样例的有效带宽按两次读取和一次写回计算。下式用毫秒表示设备耗时 $`\tau_{\mathrm{ms}}`$，用十进制 GB/s 报告带宽。

```math
\mathrm{bytes}_{\mathrm{logical}}=3N\times4,\qquad
\mathrm{BW}_{\mathrm{effective}}=\frac{3N\times4}{10^6\tau_{\mathrm{ms}}}\ \mathrm{GB/s}.
```

以正确性样例的尺寸做数量级演示，$`N=2^{20}`$ 对应 12 MiB 有效载荷。若设备耗时 $`0.1\ \mathrm{ms}`$，式子给出约 $`125.8\ \mathrm{GB/s}`$。这是代入假设值的手算，实际值须从设备计时取得。有效带宽按逻辑张量大小记账，真实 HBM 流量和 L2、UB、寄存器之间的数据流量要分别看 profiler。

下一讲把「一个 block 多轮处理 tile」用到矩阵乘法，并继续追输出 tile、K 归约、Cube/Vector 搬运和 JIT 的启动过程。[TileLang Ascend 02 · GEMM 流水与 JIT](./02-gemm-pipeline-and-jit.md)
