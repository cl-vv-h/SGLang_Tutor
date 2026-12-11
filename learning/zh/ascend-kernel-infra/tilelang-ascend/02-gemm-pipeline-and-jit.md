# TileLang-Ascend 02：从 GEMM 的输出块到 Cube–Vector 融合与 JIT

**简体中文** | [English](../../../en/ascend-kernel-infra/tilelang-ascend/02-gemm-pipeline-and-jit.md)

第一讲的向量加法中，每个元素都能独立算完。矩阵乘法多了两层依赖：一个输出块要读完所有归约块，随后才可以执行 ReLU。我们沿着 Ascend 950 上游样例里 **第 5 号输出块** 走一遍，再回到 Python，区分第一次 JIT 调用和后续调用。样例及实现固定在 TileLang 提交 `e5a02f9aab3f2648b2a5b530b904312333f5fa1f`。[上一讲：向量加法与 tile](./01-vector-add-and-tile-model.md) · [固定上游 GEMM + ReLU 样例](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L53-L127)

## 1. 先找出第 5 号输出块

样例的右矩阵沿输出列编号存放，每一行存一个输出列需要的全部权重。由 `transpose_B=True` 指定乘法的方向，核内可以直接从该布局读入块。

```math
A\in\mathbb{R}^{M\times K},\qquad B\in\mathbb{R}^{N\times K},
\qquad C_{i,j}=\max\left(0,\sum_{k=0}^{K-1}A_{i,k}B_{j,k}\right).
```

| 对象 | 样例 shape | dtype |
|---|---|---|
| GM 中的输入 `A` | $`[256,2048]`$ | BF16 |
| GM 中的输入 `B` | $`[7168,2048]`$ | BF16 |
| GM 中的输出 `C` | $`[256,7168]`$ | FP32 |
| 一块输出，按行列切分 | $`[B_M,B_N]=[256,224]`$ | FP32 |
| 一步归约的输入宽度 | $`B_K=128`$ | BF16 输入 |

先仅沿输出的两个轴分块。令 $`T_N=N/B_N`$，把二维输出块编号展开成一维的 $`t`$。$`m_0,n_0`$ 是对应输出块在整个矩阵中的起始位置。

```math
T_N=32,\quad T_M=1,\quad
m_0=\left\lfloor t/T_N\right\rfloor B_M,\qquad n_0=(t\bmod T_N) B_N.
```

第 5 号块从 $`(m_0,n_0)=(0,1120)`$ 开始，覆盖所有 256 行和连续 224 列，即列区间 $`[1120,1344)`$。第 6 号块从第 1344 列接着写。各块负责的输出区间互不重叠。

### Block ID 怎样拿到 tile ID？

`T.Kernel(32)` 提供 32 个逻辑 block。样例用一维 `T.Persistent([T_M * T_N], 32, bx)`，当前 block 的编号是 `bx`。对这个一维域，block $`b`$ 按以下顺序处理仍在域内的输出块。

```math
t=b+32w,\qquad w=0,1,\ldots,\qquad t\lt T_M T_N.
```

| 情形 | 输出块总数 | block 5 执行的 tile ID | 这两个 tile 的起点 |
|---|---|---|---|
| 上游样例 | 32 | 5 | $`(0,1120)`$ |
| 只把样例的 $`M`$ 改为 512 的教学推演 | 64 | 5、37 | $`(0,1120)`$、$`(256,1120)`$ |

因此原样例的每个 block 实际只做一块。改变输出行数后，仍然是同一批逻辑 block，各自继续执行下一个 tile。这就是这里的 **persistent**。上面的公式针对这个一维域，多维的 `T.Persistent` 还可以按组改变遍历顺序。若最后一轮不足 32 块，部分 block 没有下一块可执行。这个调度边界和矩阵维度无法整除 tile 造成的残块是两件事。[固定版本的 Persistent 覆盖测试](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/testing/python/language/test_tilelang_language_persistent.py#L34-L101)

## 2. 一个输出块为何要做 16 次 Cube GEMM？

第 5 号块的行列范围已确定。每一步都读取这批行列在归约轴上的一个切片。归约步 $`q=2`$ 时，两块输入从 $`k_0=256`$ 开始，读取到第 383 个归约元素。整个输出块的累加过程是：

```math
K/B_K=16,\qquad k_0=qB_K,\qquad
S^{(q+1)}=S^{(q)}+
A[m_0:m_0+B_M,\ k_0:k_0+B_K]\,
B[n_0:n_0+B_N,\ k_0:k_0+B_K]^{\mathsf T}.
```

| 片上对象 | 每步涉及的数据 | shape | 元素类型 |
|---|---|---|---|
| `A_l1` | GM 中当前归约块的左切片 | $`[256,128]`$ | BF16 |
| `B_l1` | GM 中当前归约块的右切片 | $`[224,128]`$ | BF16 |
| `C_l0c` | 同一个输出块的部分和 | $`[256,224]`$ | FP32 |

`T.copy` 从 GM 准备 L1 输入，`T.gemm` 让 Cube 累加。样例把 `clear_accum` 设为 `k == 0`，对应每个**新输出块**的首次归约从零开始。即使同一 block 的下一个输出块使用原来的片上缓冲区，它的第一步也会重新清空逻辑累加值。[GEMM 循环源码](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L82-L100)

ReLU 必须等到 16 步加完。如果某个元素从两个归约块分别得到 $`2`$ 和 $`-3`$，正确结果是 $`\max(0,2-3)=0`$。若先对每个部分和做 ReLU 再相加，会得到 $`2`$。

## 3. 两阶段流水把哪些工作重叠起来？

读块和算块用不同执行单元。当前归约块已备好后，Cube 可以计算它，同时为下一个归约块预取两块输入。样例用 `T.Pipelined(..., num_stages=2)` 表达这个循环的缓冲和调度意图。下图是两组逻辑输入槽的教学时间线，每列仅表示依赖允许的重叠，真实硬件时长和编译后的事件需以产物或 trace 为准。[`T.Pipelined` 固定 API 定义](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/language/loop.py#L112-L186)

| 逻辑时间 | 搬运流水 | Cube 流水 |
|---|---|---|
| 预热 | 将归约块 0 的两个输入装入槽 0 | 等输入就绪 |
| 重叠 1 | 将归约块 1 装入槽 1 | 从槽 0 读取，累加归约块 0 |
| 重叠 2 | 复用已读完的槽 0 装入归约块 2 | 从槽 1 读取，累加归约块 1 |
| 排空 | 最后一个归约块已搬完 | 累加最后一步，再交给 Vector |

同步要守住三条具体依赖。输入已准备好，Cube 才能读。Cube 已经不再读取一个槽，搬运才可以覆盖它。属于同一输出块的所有累加已经完成，才能把它交给 Vector。TileLang 在这一自动调度路径中负责插入相应依赖，读 IR 和生成源码时可以沿这三条边找等待与信号。

一对逻辑输入块的载荷是 $`(256\times128+224\times128)\times2\ \mathrm{B}=120\ \mathrm{KiB}`$。如果做两份完整的输入槽，载荷就为 $`240\ \mathrm{KiB}`$，这还没计物理布局、对齐或其他缓冲区。增加阶段数时，先核对编译器实际分配的片上空间和搬运、计算的重叠。这里的两阶段始终围绕**同一输出块的 K 循环**。沿 K 把计算交给不同 block 后再合并部分和是另一种切分方法，见[固定版本的 split-K 示例](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_gemm_splitk.py)。

## 4. 为什么半个 UB 能接下一整个输出块？

代码里 `C_l0c` 的 shape 为 $`[256,224]`$，`C_ub` 只分配了 $`[128,224]`$。这是**每个 AIV 的本地 UB** 视角。第一次 `T.dual_copy` 从 Cube 的 L0C 把结果按 M 轴一分为二，分别送到两路 Vector core 的 UB。每路执行一次本地的 SIMT ReLU。第二次 `T.dual_copy` 让两个 AIV 写回同一输出块中各自负责的行。源码用两个缓冲区的 shape 推断分割轴，L0C 到 UB 用硬件双目的搬运，UB 到 GM 则按 AIV 的子核编号各自搬运。[固定的 dual_copy 契约](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/copy_op.py#L53-L106)

```mermaid
flowchart TD
    A["Cube L0C<br/>累加输出块 256 × 224，FP32"]
    A -->|"按 M 切分：0 至 127 行"| V0["AIV 0 的 UB<br/>128 × 224，FP32"]
    A -->|"按 M 切分：128 至 255 行"| V1["AIV 1 的 UB<br/>128 × 224，FP32"]
    V0 --> R0["SIMT ReLU，原处更新"]
    V1 --> R1["SIMT ReLU，原处更新"]
    R0 -->|"写上半块"| C["GM 中对应的输出块"]
    R1 -->|"写下半块"| C
```

第一路写 $`[m_0,m_0+128)`$ 行，第二路写 $`[m_0+128,m_0+256)`$ 行，列范围相同。每路的 `T.SimtVF(threads=128)` 在自己的 UB 上覆盖全部 $`128\times224`$ 个位置，128 个 SIMT 线程和 128 行是本例恰好相同的两项配置。片上 FP32 结果在 L0C 到 UB 的搬运中保持类型。固定版本的 API 会拒绝该方向双目的搬运中不同的源/目标 dtype。[固定的 dtype 检查](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/copy_op.py#L136-L150)

分开启动 GEMM 和 ReLU，若中间矩阵需要在 GM 物化，将先写出再读回 $`[256,7168]`$ 的 FP32 数据。本样例省去了这趟中间张量的逻辑读写，共 $`2\times256\times7168\times4=14\ \mathrm{MiB}`$。实际 HBM 流量取决于缓存，最终延迟还取决于搬运和 Cube、Vector 间的等待。样例的 L2 cache hints 对应这里的 shape，可用 profile 判断其他 shape 是否合适。[样例的数据搬运与流水](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L111-L127)

## 5. 第一次调用和第二次调用分别做什么？

样例用 `T.const("M, N, K")` 表达专门化的尺寸。首次遇到一组输入 shape 和 tile 常量时，`@tilelang.jit` 解析参数，准备对应的内核对象。有缓存时可以复用。这个样例用 eager 的写法，`matmul_relu(a, b)` 会执行 launcher 并返回输出张量。同一 shape 的 `a`、`b` 可以换数值，launcher 会拿到新的输入地址。[固定 JIT 调用流程](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/jit/__init__.py#L519-L564)

```mermaid
flowchart TD
    P["Python 调用<br/>输入张量和 tile 参数"] --> J{"当前进程已有此专门化的 callable？"}
    J -->|有| L["调用 Host launcher<br/>向当前 Stream 提交 kernel"]
    J -->|没有| H{"完整 kernel 的磁盘缓存命中？"}
    H -->|命中| R["恢复 callable"]
    R --> L
    H -->|未命中| G["降低 TIR，生成 Host 和设备代码"]
    G --> D{"设备 .aibin 缓存命中？"}
    D -->|命中| B["用设备 ELF 组装完整产物"]
    D -->|未命中| C["bisheng 编译，ld.lld 链接"]
    C --> B
    B --> L
```

这张图对应固定版本的普通 Ascend 目标和默认 `tvm_ffi` 执行后端。完整缓存有 Host 可执行产物，设备缓存则独立保存可复用的 `.aibin`。完整缓存命中时可以跳过设备编译回调。固定版设备缓存键包括设备源码哈希、目标架构和编译／链接选项，`bisheng --version` 的输出未被纳入这一版的键。换 CANN 工具链做对比时，在新进程中将 `TILELANG_CACHE_DIR` 指向一个新的目录，并记录编译器版本。[后端选择](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/execution_backend.py#L5-L21) · [缓存键](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/cache/ascend_binary_cache.py#L22-L42) · [编译与链接过程](../03-cce-bisheng-and-kernel-toolchains.md)

| 你想看什么 | 对应入口或文件 |
|---|---|
| TileLang 已解析的 TIR | 在装饰器中设置绝对的 `debug_root_path`，成功取得编译对象时会写出 `tilelang_jit_program_matmul_relu.py`。 |
| 实际生成的核函数文本 | 同一 debug 目录还写出 `tilelang_jit_kernel_matmul_relu.c`。也可用 `matmul_relu.compile(a, b).get_kernel_source()` 取得文本。工具链的实际输入以设备编译路径为准。 |
| Host 包装与设备缓存 | 普通 Ascend `tvm_ffi` 完整缓存的名字包括 `host_kernel.c`、`device_kernel.asc` 和 `executable.so`。设备缓存用 `ascend-binaries` 下的 `kernel.aibin`。 |
| 比较 cold 与 warm | 用相同参数分别做新进程空缓存、新进程保留磁盘缓存、同进程重复调用。导入和首次 NPU 初始化放到计时之外，三个时间都等待设备计算完成。 |

如果编译失败，先看报错发生在 TIR 降低、设备编译还是设备链接。TIR 仍可通过 `matmul_relu.get_tir(a, b).script()` 单独检查。生成源码和编译器诊断里的目标架构、buffer scope、dtype 和同步位置能帮助定位是哪份输入出了问题。[固定 debug 导出源码](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/jit/__init__.py#L466-L509) · [完整缓存文件名](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/kernel_cache.py#L7-L19)

## 6. 在 Ascend 950 上验证正确性，再比较时间

安装要求以[固定版本的官方指南](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L10-L51)为准。把上游样例的 imports 和 `matmul_relu` 定义复制到新脚本，再用下面的主体替换样例结尾的测试代码。本教程的 shape、索引与源码已核对，NPU 执行和耗时需在配套环境验证。

```python
from time import perf_counter

m, n, k = 256, 7168, 2048
a = torch.randn((m, k), device="npu", dtype=torch.bfloat16)
b = torch.randn((n, k), device="npu", dtype=torch.bfloat16)
torch.npu.synchronize()

start = perf_counter()
c = matmul_relu(a, b)
torch.npu.synchronize()
first_ms = (perf_counter() - start) * 1000

assert c.shape == (m, n)
assert c.dtype == torch.float32
expected = torch.relu(a.float() @ b.float().T)
torch.testing.assert_close(c, expected, rtol=1e-2, atol=1e-2)
torch.npu.synchronize()

calls = 20
start = perf_counter()
for _ in range(calls):
    c = matmul_relu(a, b)
torch.npu.synchronize()
warm_ms = (perf_counter() - start) * 1000 / calls
print(f"first call: {first_ms:.3f} ms, warm mean: {warm_ms:.3f} ms")
```

这两个数都含 Python、输出分配和 launch 等 Host 开销。若要看设备 kernel 本身，用 profile 的 kernel 时间线观察 Cube、Vector 和搬运，与 Host 等待时间分开。[SGLang NPU Profiling 指南](../../sglang-ascend-npu/12-npu-profiling-guide.md)

先跑原始 shape，再用 $`M=512`$ 覆盖同一 block 的第二个输出 tile。对比整份矩阵，尤其是第 128/256 行和第 224 列两侧。要检查 ReLU 是否发生在最终累加之后，可以把 `B` 填成全一，每行 `A` 的头两个归约块分别填 $`1`$ 和 $`-2`$，其余位置填零。这样每个元素的前两步分别贡献 $`128`$ 和 $`-256`$，所有输出应为零。对于非整块的 shape，这份样例里的 `//` 会跳过尾部，例如 $`N=7169`$ 时末列没有对应的计算块。需先为 tile 计数、输入搬运以及输出写回设计并验证尾块方案，再把整除约束放宽。

| 现象 | 先检查哪里 |
|---|---|
| 整列块都错或围绕第 224 列发生错位 | 从 tile ID 还原 $`m_0,n_0`$，检查 `B` 的存储方向和 `transpose_B`。 |
| 上半块对，下半块有误 | 确认 L0C 到 UB 的分割轴，顺着子核编号核对 UB 到 GM 的写回偏移。 |
| 单个输出 tile 对，第二个输出 tile 错 | 检查每个 tile 的首个归约步是否清空部分和，以及复用缓冲区前是否等到上个 tile 的最后一次访问。 |
| 只有首次调用慢 | 用新的进程和独立缓存目录区分编译、链接、载入和稳态执行。 |

继续读[内存、流水与同步基础](../foundations/03-memory-pipeline-and-sync.md)，可把这里的 tile、slot 和依赖与 Ascend C 的显式队列联系起来。
