# 02. CANNBot-DSL：缓冲区、同步与 Attention 输出投影

**简体中文** | [English](../../../en/ascend-kernel-infra/cannbot-dsl/02-buffer-sync-and-fused-operators.md)

[上一讲的向量加法](./01-vector-add-from-python-to-ascend-c.md)处理一块输入时，数据经过 GM、UB 和矢量寄存器。现在让同一个核连续处理多个块，再让 Cube 与 Vector 交换中间结果。我们用官方缓冲区示例理解同步，再追踪一个真实的量化 Attention 输出投影。

算子源码固定于 CANNBot-DSL 提交 `660c21b996db197e69502af3430996ff13c01614`，分析该提交的 Ascend 950PR/950DT 路线和 ND FP8 权重用例。官方网页与固定源码可能分别更新，涉及 shape 特化和分支时以下面的固定源码为准。[上游源码](https://gitcode.com/cann/cannbot-dsl/tree/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue) · [官方算子说明](https://cannbot-dsl.gitcode.com/zh/guide/attention-output-projection.html)

## 1. 同一块 UB 什么时候能再用？

想象一个核要搬运 $`384`$ 个连续 FP32 元素。把 GM 输入切成三个 $`[128]`$ 的 tile，每块先从 GM 搬进 UB，再搬到 GM 输出。一个 UB 槽位占 $`128\times4=512`$ 字节。如果只分配一个槽位，搬入 tile 1 必须等搬出 tile 0 的任务读完 UB。

使用 `RingBuffer` 的双槽位示例时，每轮 `next_write()` 和 `next_read()` 各领取当前槽位的视图。实际访问发生在 `mem_copy` 或计算操作中。对于读写游标各推进一次的这个例子，轮次 $`t`$ 使用 $`t\bmod 2`$ 号槽位。[官方 RingBuffer 例子](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html)

| 轮次 | GM 切片，右端不含 | UB 槽位 | 需要满足的顺序 |
|---|---|---|---|
| 0 | $`[0,128)`$ | 0 | 搬入 tile 0 完成后，才能读它。 |
| 1 | $`[128,256)`$ | 1 | 搬入 tile 1 完成后，才能读它。 |
| 2 | $`[256,384)`$ | 0 | tile 0 的最后一次读取完成后，才能覆盖槽位 0。 |

```mermaid
flowchart LR
  W0["写槽位 0<br/>搬入 tile 0"] -->|写入完成后读取| R0["读槽位 0<br/>搬出 tile 0"]
  R0 -->|读完才能覆盖| W2["写槽位 0<br/>搬入 tile 2"]
  W2 --> R2["读槽位 0<br/>搬出 tile 2"]
  W1["写槽位 1<br/>搬入 tile 1"] --> R1["读槽位 1<br/>搬出 tile 1"]
```

第一条依赖保证消费者读到本轮数据，第二条保证上一轮消费者读完之前不会被覆盖。若同一个 tile 有两个消费者，应让它们读取同一次 `next_read()` 得到的视图，等两个消费者都读完才能复用槽位。增加深度可减少因槽位复用产生的等待，但也要为每多一个槽位付出 $`512`$ 字节，实际重叠还取决于搬运和计算的发起顺序。[缓冲区复用与同步](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html) · [流水基础](../foundations/03-memory-pipeline-and-sync.md)

| 依赖发生在哪 | 此时怎么表达 |
|---|---|
| 核内的搬入、计算、搬出访问受框架管理的缓冲区 | 用 `Buffer` / `RingBuffer` 的 Tensor 视图表达真实读写，框架据此插入支持的同步。 |
| 一个矢量函数内部访问重叠的 UB 区域 | 按该矢量访存接口的顺序约束处理。 |
| 不同 Block 通过 GM 交接 | 明确哪一组核发布数据、哪一组核等待。框架管理的 UB 槽位顺序只覆盖对应缓冲区依赖。 |

[官方缓冲区同步范围](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html) · [核间同步概述](https://cannbot-dsl.gitcode.com/zh/api/simd/execution/synchronization/system-sync-overview.html)

## 2. 真实算子算的是什么？

这个样例接收 **已经完成注意力计算**的输出 $`x`$，对每个 head 的最后 $`64`$ 个元素做逆 RoPE，再做两次低精度投影。这里有 $`17`$ 个 token、$`16`$ 个 head、每个 head $`512`$ 维。每 $`8`$ 个 head 为一组，每组先把 $`4096`$ 维投影为 $`1024`$，最后合并两组投影到 $`5120`$ 维。

逆旋转按相邻元素对计算。以 $`(u,v)=(2,3)`$ 为例，若 $`\sin\theta=1,\ \cos\theta=0`$，结果是 $`(3,-2)`$。这个例子可以用来核对奇数位置的减号。

```math
(u',v')=(u\cos\theta+v\sin\theta,\ v\cos\theta-u\sin\theta).
```

沿归约轴每 $`32`$ 个 FP8 元素共用一个 E8M0 scale。下面用波浪号表示按各自 scale 恢复的**数值语义**，设备可在低精度乘加中应用 scale。组内投影的结果先舍入到 BF16，再量化成第二次投影所用的激活。

```math
Y_g=\widetilde A_g\widetilde W_{a,g}^{\mathsf T},
\qquad
U=\mathrm{concat}_{\mathrm{col}}\!\left(
  \mathrm{round}_{\mathrm{BF16}}(Y_0),\
  \mathrm{round}_{\mathrm{BF16}}(Y_1)\right),
\qquad
O=\mathrm{round}_{\mathrm{BF16}}\!\left(\widetilde U\widetilde W_b^{\mathsf T}\right).
```

$`\widetilde A_g`$ 来自逆 RoPE 后组内激活的量化，$`\widetilde U`$ 来自第二次量化。$`W_{a,g}`$ 和 $`W_b`$ 的逻辑存储形状分别是 $`[1024,4096]`$ 和 $`[5120,2048]`$。对某个 token，第二次投影的前半段输入来自组 0，后半段来自组 1。$`\mathrm{concat}_{\mathrm{col}}`$ 表达列布局，源码让两个组写入 GM 中不同的切片。

| 位置 | shape | dtype 与存放方式 |
|---|---|---|
| 输入 `x`、`rope_sin`、`rope_cos` | $`[17,16,512]`$、两个 $`[17,64]`$ | 激活为 BF16，RoPE 表为 FP32，同一 token 各 head 共用一行表。 |
| 权重 `woa` / `wob` | $`[2,1024,4096]`$ / $`[5120,2048]`$ | ND FP8。权重 scale 为 $`[2,1024,64,2]`$ / $`[5120,32,2]`$，末维两个因子打成一对。 |
| `gm_aq` / `gm_asc` | $`[64,4096]`$ / $`[64,128]`$ | 第一次投影的数据与 scale。每组预留 $`32`$ 行，两个组从行 0 和行 32 开始写。 |
| `gm_yq` / `gm_ysc` | $`[32,2048]`$ / $`[32,64]`$ | 第二次投影的数据与 scale，两组共用行，分占前后两段列。 |
| `gm_out` | $`[17,5120]`$ | 最终的 BF16 输出，公开接口保留 $`17`$ 行。 |

工作区由 Host 用 `torch.uint8` 分配，存放 FP8 数据或 E8M0 scale 的字节。设备侧会用相应的浮点类型视图读取这些字节。行容量来自 $`16\lceil17/16\rceil=32`$，尾块仍需只消费真实 token。继续读 [FP8 与 MXFP8 基础](../../ai-infra-basic/Quantization/04-activation-kv-fp8-quantization.md)。[固定源码中的工作区规格](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue.py#L56-L87)

## 3. 一次 launch，设备上有哪些数据交接？

```mermaid
flowchart TB
  X["GM：Attention 输出与 RoPE 表"] --> VA["AIV / UB：逆 RoPE 与 MX 量化"]
  VA --> AQ["GM：gm_aq 与 gm_asc"]
  AQ --> C1["AIC：组内投影，沿 K 累加到 L0C"]
  C1 -->|Fixpipe，沿行分半| VY["两个 AIV / UB：BF16 舍入，再量化"]
  VY --> YQ["GM：gm_yq 与 gm_ysc"]
  YQ -->|发布完成后由 AIC 读取| C2["AIC：跨组投影，累加到 L0C"]
  C2 --> OUT["GM：BF16 输出"]
```

1. `_rope_run_with_quant_a` 读取实际 token 和其 sin/cos，处理 head 内的 RoPE 维，再把第一次投影所需的量化激活、scale 按组写到 GM。
2. `_mm1_run_with_quant_y` 让 Cube 从 GM 取相应分组的激活和权重，先入 L1，再分批入 L0A/L0B。一个输出 tile 在 L0C 中依次累加各段 K，后续 K 段保留前面的部分和。
3. `_quant_y_run_tile` 通过 `l0c.partition(dim=0)` 把行分给两侧 AIV 的 UB。两侧对各自收到的 FP32 数据先做 BF16 舍入，再量化，有效结果写入 `gm_yq` / `gm_ysc`。第一组占前 $`1024`$ 列。
4. `_quant_publish_activation` 确认第二次投影所需数据可以被 Cube 消费。`_mm2_run` 按输出行、列取 tile，沿 $`2048`$ 个 K 元素累加，把有效切片写到 `gm_out`。

[固定设备源码](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_kernel.py)

**尾块也有两个独立任务。** 假设某次交接的行块从行 0 开始，Cube tile 的行数为 $`32`$，两侧各接收 $`16`$ 行。这是为了读公式选的示例 tile，实际大小由 Tiling 选择。$`17`$ 个 token 时，两侧分别写 $`16`$ 行和 $`1`$ 行。若某个尾块最多只有 $`16`$ 行有效输入，并沿用这一分半方式，后一侧写回 $`0`$ 行，仍须参与对应的片上缓冲区交接。源码用有效行数来控制 GM 写回的范围。

```math
r_a=r+a\frac{B_M}{2},
\qquad
v_a=\max\left(0,\min\left(\frac{B_M}{2},T-r_a\right)\right),
\qquad a\in\{0,1\}.
```

下面两行是固定 kernel 中的计算。`self.t` 是实际 token 数，`self.quant_y_recv_rows` 是每侧 Vector 接收的行数，`row` 是设备侧以 token 行为单位的索引。

```python
row += cbd.get_subblock_id() * self.quant_y_recv_rows
valid_rows = max(0, min(self.quant_y_recv_rows, self.t - row))
```

[固定 Tiling 源码](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_tiling.py) · [Fixpipe 交接与有效行](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_kernel.py#L309-L355)

融合节省的是**组内投影的 FP32 中间结果**从 L0C 写到 GM 再读入 UB 的往返。以 $`[17,2048]`$ 的 FP32 有效元素为基准，若先写 GM 再读回，逻辑数据量为 $`2\times17\times2048\times4=278528`$ 字节。实际版本仍用 GM 传递两次量化后的激活和 scale，Profiler 上的流量还会受到布局、分块和缓存影响。[输出投影算子说明](https://cannbot-dsl.gitcode.com/zh/guide/attention-output-projection.html)

## 4. 同样的 kernel，怎么接进 PyTorch？

| 时刻 | 发生什么 |
|---|---|
| 导入 `attn_epilogue.py` | `torch.library.custom_op` 注册 `cannbotdsl::attn_epilogue`，并关联 NPU 实现。 |
| 准备程序 | Host 读 shape、dtype、format 及当前流可用的 Cube 核数。`_compile` 用这些规格选 Tiling、构造 `TensorSpec`，再获得 `launch`。 |
| 执行 | 按本轮实际 token 数分配工作区和输出，用本轮的七个输入启动。缓存的是程序与工作区规格。 |
| 构图 | `register_fake` 提供与实际实现一致的 BF16 shape $`[T,5120]`$。具体数值由执行时的 NPU 实现产生。 |

固定源码在 $`T\leq 256`$ 时按 $`16`$ 行一组对编译 key 分桶，例如 $`17`$ 和 $`24`$ 都进容量 $`32`$ 的同一规格。除此之外，还要匹配分组、权重布局、dtype、设备与核数。程序里的 `cbd.Dim` 保留运行时的真实 $`T`$，所以两次调用的输出分别是 $`[17,5120]`$ 和 $`[24,5120]`$。源码同时给 $`T\geq257`$ 建立下界为 $`257`$ 的动态区间。AOT 入口可以预先导出某些规格的程序。是否命中仍要按本次调用的规格确认。[规格、缓存与注册源码](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue.py#L30-L192)

这里展示的是上游样例自己的 PyTorch 注册。若在 SGLang 中追踪实际启用的实现，从 SGLang 调用处和 dispatcher 记录找提供方。不同注册方式与设备程序加载的关系见 [CCE 和毕昇](../03-cce-bisheng-and-kernel-toolchains.md) 与 [PyTorch Custom Op 边界](../torch_npu/01-dispatch-aclnn-and-custom-op-boundaries.md)。

## 5. 在匹配的机器上怎样核对？

完成[官方配套环境](https://cannbot-dsl.gitcode.com/zh/guide/environment.html)后，在固定的 CANNBot-DSL 仓库根目录可以运行上游的两组定向测试。第一组覆盖两个组的 ND 尾块，第二组覆盖一个组的 NZ 路径及图模式。测试的 BF16 位模式比较仍以同一量化顺序的参考实现为基准。

```bash
python3 -m pytest -q \
  'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng2_nd_tail]' \
  'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng1_nz_t16]'
```

若只有尾块结果不对，先跟踪两侧 AIV 的起始行、有效行数与 scale 的目标切片。若普通调用正常但图模式报错，先检查 schema、FakeTensor 规格、图后端和同一环境里的预热。若结果正确但没有达到预期速度，分别看编译耗时、预热后的设备耗时、GM 临时数据及 Cube/Vector 等待。[固定上游测试](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/test/attention/attn_epilogue/test_attn_epilogue.py#L107-L176) · [Stream 与 Graph 章节](../torch_npu/02-stream-events-and-graph-capture.md)

本讲核对了固定源码和示例算术。NPU 测试与性能需要在目标机器上复现。
