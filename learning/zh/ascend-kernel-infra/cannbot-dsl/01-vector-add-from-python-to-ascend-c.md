# CANNBot-DSL 01 · 从 Python 矢量加法读到 Ascend C

**简体中文** | [English](../../../en/ascend-kernel-infra/cannbot-dsl/01-vector-add-from-python-to-ascend-c.md)

计算两个向量的和只需要一行数学公式。在昇腾上实现它时，还要决定数据放在哪里、何时搬运、谁来启动计算。本讲用一个逻辑 block 处理 64 个 FP32 元素，把输入和输出的地址、形状及执行顺序一一对应到可查看的 Ascend C 源码。CCE 和毕昇在整套工具链里的位置见 [03 · CCE、毕昇与昇腾算子的编译执行链](../03-cce-bisheng-and-kernel-toolchains.md)。

本讲按 Ascend 950PR/950DT 上的官方 SIMD 快速入门编写。上游的接口示例固定在提交 `660c21b996db197e69502af3430996ff13c01614`，数据及验证代码为本讲的教学例子。运行需要对应型号的昇腾 Linux 环境、相互配套的驱动/固件、CANN、CANNBot-DSL、PyTorch 和 `torch_npu`。CANNBot-DSL 环境指南说明，CANN 9.3.0 起 Toolkit 随附 DSL，也可以使用与 Toolkit 配套的独立 Python 包。[固定版本的官方 SIMD 样例](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/docs/zh/guide/getting-started/add-simd.md) · [官方环境准备](https://cannbot-dsl.gitcode.com/zh/guide/environment.html)

## 1. 从算子公式到张量规格

令两个输入为 $`x,y\in\mathbb{R}^{64}`$。输出和输入具有相同的形状，第 $`i`$ 个位置只读取两个输入的第 $`i`$ 个元素。

```math
z_i=x_i+y_i,\qquad 0\le i\lt 64.
```

| 参数 | 逻辑 shape | dtype | stride | 核函数入口的位置 |
| --- | --- | --- | --- | --- |
| `x` | $`[64]`$ | `float32` | $`[1]`$ | GM 中的输入 |
| `y` | $`[64]`$ | `float32` | $`[1]`$ | GM 中的输入 |
| `out` | $`[64]`$ | `float32` | $`[1]`$ | GM 中预分配的输出 |

GM（Global Memory）是设备全局内存，传入的三个 PyTorch 张量都在同一张 NPU 上。stride 是以**元素**为单位的步长，$`[1]`$ 表示相邻位置的元素紧挨在一起。每个 FP32 元素占四字节，因此第 $`i`$ 个元素的字节偏移是 $`4i`$。本讲固定使用一维连续张量。

## 2. 三层 Python 代码在什么时候运行？

| 代码 | 谁负责执行 | 本例职责 |
| --- | --- | --- |
| 普通 Python 函数 `add64` | CPU 上的 Python | 用 `torch.empty_like` 在设备上分配输出，再调用 Host 入口。 |
| `@cbd.host` 函数 `launch_add64` | DSL 的 Host 入口 | 按参数规格取得匹配程序，并按启动配置提交设备任务。 |
| `@cbd.kernel` 函数 `vec_add64` | DSL 前端处理设备函数，AI Core 执行生成的程序 | 搬入两个向量，执行 SIMD 加法，再把结果写回 GM。 |

```mermaid
flowchart TD
  P["CPU 上的 add64<br/>分配 NPU 输出 out"] --> H["Host 入口 launch_add64<br/>设定本次启动参数"]
  H --> S["在 stream 上提交一个逻辑 block"]
  S --> D["一个 Vector Core 执行 vec_add64<br/>读 x、y 并写 out"]
  D --> C["out.cpu() 等待并取回结果"]
```

启动行 `vec_add64[1](x, y, out)` 中的 `[1]` 是**逻辑 block 数**。这个纯向量例子由一个 Vector Core 执行。64 对应一个矢量寄存器的 FP32 lane 数，一条向量加法对这些 lane 做同一种运算。把 `[1]` 改成 `[2]` 会提交两个逻辑 block。要让它们各算不同数据，还需要用 block ID 计算各自的 GM 偏移，并处理尾块。本例把输出地址作为参数传给 kernel，`add64` 返回的张量就是这块地址对应的输出对象。[Kernel 启动配置](https://cannbot-dsl.gitcode.com/zh/api/simd/execution/launch.html)

## 3. 在 GM、UB 和寄存器之间跟踪数据

UB（Unified Buffer）是 Vector Core 的片上缓冲区。`cbd.Buffer` 为输入和输出各声明一块 UB 存储。`cbd.mem_copy(to, from)` 的第一个参数是目的地，框架根据源和目标的存储位置生成对应的搬运代码。

```mermaid
flowchart TD
  GX["GM · x · 64 个 FP32"] -->|mem_copy| UX["UB · x_ub · 64 个 FP32"]
  GY["GM · y · 64 个 FP32"] -->|mem_copy| UY["UB · y_ub · 64 个 FP32"]
  UX -->|vload| RX["寄存器 x · 64 lanes"]
  UY -->|vload| RY["寄存器 y · 64 lanes"]
  RX --> ADD["vadd · 同位置相加"]
  RY --> ADD
  ADD --> RZ["寄存器结果 · 64 lanes"]
  RZ -->|vstore| UZ["UB · out_ub · 64 个 FP32"]
  UZ -->|mem_copy| GZ["GM · out · 64 个 FP32"]
```

1. **搬入。** 两次 `mem_copy` 把 $`[64]`$ 的 GM 输入分别搬到 $`[64]`$ 的 UB 区域，数值和逻辑索引不变。
2. **加载寄存器。** `vload` 从各自 UB 起点读取数据。这里的 `vf(mode="simd")` 标出一段 Vector Function。Ascend 950PR/950DT 上，本例每个矢量寄存器有 256 字节，对应 $`256/4=64`$ 个 FP32 lane。
3. **逐 lane 计算。** `update_mask(64, elem_bits=32)` 让全部 64 个 FP32 lane 都参与。其第二个返回值表示本次向量宽度处理后剩下的元素数，本例是 0。`vadd` 将两组寄存器的同位置元素相加，结果仍是 64 个 lane。
4. **写回。** `vstore(out_ub, 0, result, mask)` 写到 UB 输出的元素偏移 0，最后一次 `mem_copy` 把这个 $`[64]`$ 的向量写回 GM 的 `out`。

每块 UB 的有效载荷是 $`64\times4=256`$ 字节，三块合计 $`3\times256=768`$ 字节。单次执行在 GM 上请求读取两块、写回一块，逻辑搬运载荷也是 768 字节。实际硬件流量还取决于对齐和缓存。Vector Core 的寄存器计算必须等输入搬入完成，搬出必须等 UB 结果写完。对本例的 `Buffer`，框架根据支持的读写依赖生成同步。多块数据复用槽位时，等待关系会变得更复杂。[编译过程与同步](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) · [02 · 缓冲区同步与融合算子](./02-buffer-sync-and-fused-operators.md)

### 一个可运行的教学脚本

把下面的代码保存为 `add_simd.py`。CPU 端准备校验数据，送入 NPU 后由 `vec_add64` 执行加法。回到 CPU 后用 PyTorch 参考值比较整个输出。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def vec_add64(x, y, out):
    layout = cbd.make_layout((64,))
    x_ub = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
    y_ub = cbd.Buffer(cbd.MemLoc.UB, y.dtype, layout)
    out_ub = cbd.Buffer(cbd.MemLoc.UB, out.dtype, layout)
    cbd.mem_copy(x_ub, x)
    cbd.mem_copy(y_ub, y)

    with cbd.vf(mode="simd"):
        valid, _ = cbd.reg.update_mask(64, elem_bits=32)
        x_reg = cbd.reg.vload(x_ub)
        y_reg = cbd.reg.vload(y_ub)
        z_reg = cbd.reg.vadd(x_reg, y_reg, mask=valid)
        cbd.reg.vstore(out_ub, 0, z_reg, valid)

    cbd.mem_copy(out, out_ub)


@cbd.host
def launch_add64(x, y, out):
    vec_add64[1](x, y, out)


def add64(x, y):
    out = torch.empty_like(x)
    launch_add64(x, y, out)
    return out


if __name__ == "__main__":
    host_x = torch.arange(64, dtype=torch.float32)
    host_y = 2 * host_x + 5
    result = add64(host_x.to("npu:0"), host_y.to("npu:0")).cpu()
    torch.testing.assert_close(result, host_x + host_y, rtol=0, atol=0)
    print(result[:4].tolist(), result[-1].item())
```

在已加载 CANN 环境变量的 Linux shell 里，先核对 Python 实际导入的 DSL 包和设备可用性，再运行脚本。第一条命令打印包版本、路径和 NPU 可用性，最后一项预期为 `True`。

```bash
python -c 'import cannbotdsl as cbd, torch, torch_npu; print(cbd.__version__, cbd.__file__, torch.npu.is_available())'
python add_simd.py
```

手算任意位置，输入是 $`x_i=i`$ 和 $`y_i=2i+5`$，所以 $`z_i=3i+5`$。例如索引 3 的两个输入是 3 和 11，输出是 14。最后一个索引是 63，输出是 194。这里所有整数运算结果都能用 FP32 精确表示，因此例子使用零容差比较。预期打印如下。

```text
[5.0, 8.0, 11.0, 14.0] 194.0
```

## 4. 实际提交任务前，框架如何取得程序？

调用 `launch_add64(x, y, out)` 时，框架有三个实际参数，可用其 shape、dtype、stride 和存储格式匹配现有程序。在默认策略下，先检查匹配的预编译产物，再查编译缓存，均未命中才做后端编译。第二组值不同的输入可以复用同规格的程序。编译选项和目标设备也会影响匹配。[编译与运行概述](https://cannbot-dsl.gitcode.com/zh/guide/compilation-model.html) · [编译结果复用](https://cannbot-dsl.gitcode.com/zh/guide/compilation-cache.html)

```mermaid
flowchart TD
  A["Host 入口收到参数规格"] --> B{"预编译或缓存有匹配产物？"}
  B -->|有| E["提交本次设备任务"]
  B -->|无，走在线编译| C["Python DSL 到 IR<br/>分析布局、搬运及依赖"]
  C --> S["生成 Ascend C 源码"]
  S --> D["毕昇编译设备程序"]
  D --> E
  E --> R["AI Core 读本次输入并写回"]
```

也可以显式按规格取得程序，在同一进程复用它。下面的 `x`、`y` 和 `out` 都是上述规格对应的 NPU 张量。

```python
spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(launch_add64, spec, spec, spec)
program(x, y, out)
```

三个 `spec` 按参数顺序描述输入、输入、输出。`TensorSpec` 描述数据的契约，不分配张量，也不包含要相加的数值。`cbd.compile` 返回的 `program` 才是本次复用的对象。保留它之后，每次只传实际数据调用。把长度改成 128 时还需要设计额外的向量段或新增 block。静态写死的 `64` 决定了本例的 UB 容量和掩码，修改输入 shape 本身不会扩充计算逻辑。[TensorSpec](https://cannbot-dsl.gitcode.com/zh/api/compilation/host/specs/tensor_spec.html) · [在线编译与调用](https://cannbot-dsl.gitcode.com/zh/guide/jit-compilation.html)

## 5. 把 DSL 代码和生成的 Ascend C 对照起来

在脚本目录运行下列命令。用一个单独的目录保存此次调试的源码和其他诊断文件。

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

如果本次命中已有设备产物而找不到 `kernel.asc`，用固定版本支持的开关为这一次运行跳过产物和编译缓存。它们只应用于这一条命令。源码导出开关需在生成新程序前打开。[源码归档开关](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/docs/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)

```bash
CANNBOTDSL_BINARY_MODE=off CANNBOTDSL_CACHE_MEM_DISABLE=1 \
    CANNBOTDSL_CACHE_DISK_DISABLE=1 python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

选择本次生成的 `kernel.asc`，在同一段 Vector Function 中找 `asc_add` 及其周围的数据依赖。下表对应上游生成代码示例中的名称。生成的寄存器编号和包装函数随版本及配置而变。

| 在 DSL 里看到 | 在官方 `kernel.asc` 示例里找 | 数值流向 |
| --- | --- | --- |
| `vload(x_ub)` 和 `vload(y_ub)` | 两次 `asc_loadalign` | UB 的两个输入分别读到寄存器。 |
| `vadd(x_reg, y_reg, mask=valid)` | `asc_add`，检查两个源寄存器和掩码 | 读对应 lane，写结果寄存器。 |
| `vstore(out_ub, 0, z_reg, valid)` | `asc_storealign`，检查是否读取刚写出的寄存器 | 从结果寄存器写回 UB 输出。 |
| 两处 GM/UB 搬运和相关等待 | 调用该 Vector Function 的外层核函数 | 从核函数入口的 GM 参数追到 UB，再追到全局输出。 |

当日志说 `kernel.asc`，它指的是框架生成的 Ascend C 文本。毕昇在随后的阶段编译设备二进制，运行时拿的是编译产物。诊断导出会改变缓存路径并增加开销，正常测量前应关掉导出并重新预热。这个脚本同时包含 CPU 准备和结果回读，测量设备 kernel 时应把这两部分与设备执行分开。[官方源码导出与逐行对照](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) · [编译配置参考](https://cannbot-dsl.gitcode.com/zh/guide/compiler-options.html)
