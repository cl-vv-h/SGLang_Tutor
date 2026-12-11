# 第三讲：CCE、毕昇与昇腾算子的编译执行链

**简体中文** | [English](../../en/ascend-kernel-infra/03-cce-bisheng-and-kernel-toolchains.md)

读昇腾算子时，你可能在同一个工程里看到 `kernel.asc`、`--cce-aicore-only`、`libsgl_kernel_npu.so` 和 `torch.ops.npu.xxx`。它们分别对应**源码、编译选项、Host 扩展、PyTorch 调用入口**。本讲跟着源码把这些环节接起来。CANN 各组件的全景见 [02 · CANN 全栈与边界](./02-cann-stack-and-boundaries.md)。

## 1. CCE 在算子栈的哪一层？

CANN 早期术语表把 CCE 展开为 *Cube-based Computing Engine*。旧版 TBE 的 CodeGen 会生成类 C 的 CCE 源码，再由 CCEC 编译为昇腾设备可执行程序。CANN 5.0.4.6 的文档已记载这条路径。[CANN 术语表](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC3alpha003/quickstart/quickstart/quickstart_18_0014.html) · [TBE 的 CCEC 说明](https://www.hiascend.com/document/detail/zh/canncommercial/5046/operatordev/tbedevg/tbedevg_000141.html)

| 写法 | 所在环节 | 如何理解 |
|---|---|---|
| CANN | 平台 | 昇腾软件栈，包含编译工具、运行时和库。 |
| Ascend C | 算子编程 | 用 C/C++ 与 Ascend C API 写核函数。 |
| `.cce` / `-x cce` | 编译输入 | `.cce` 是源码后缀，`-x cce` 是编译输入模式。源码使用哪套 API，可以从头文件和函数调用确认。 |
| `ccec` / `bisheng` | 编译工具 | 旧版 TBE 文档使用 `ccec`，毕昇现行指南以 `bisheng` 为入口。具体程序和选项由工程的构建命令决定。 |
| `--cce-*` | 编译配置 | 要看完整选项。例如 `--cce-aicore-only` 用于设备侧构建，`--cce-auto-sync` 控制自动同步。 |
| CCE ELF | 设备产物 | TileLang 的构建代码用这个称呼描述设备对象和设备程序，其中可重定位对象还要链接才能供该执行路径加载。 |

CANN 8.0 的官方向量加法样例使用 Ascend C API，源文件名是 `QuickStartDemoVecAdd.cce`。当前 Ascend C 指南又使用 `.asc` 和 `-x asc`。阅读不同年代的工程时，以其构建命令和头文件为准。[旧版向量加法样例](https://www.hiascend.com/document/detail/en/canncommercial/800/opdevg/BishengCompiler/atlas_bisheng_10_0002.html) · [Ascend C 编译指南](https://asc.gitcode.com/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.html) · [毕昇编译选项](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/compiler/BishengCompiler/atlas_bisheng_10_0010.html)

比较近的变化发生在**前端和后端支持**。TileLang 在 2026 年 9 月底合入 Ascend 950 后端，CANN 9.3.0-beta.1 在 11 月的文档中把面向 Ascend 950PR/950DT 的 **CANNBot-DSL** 列为新增特性。第 3 节和第 5 节分别跟踪它们的构建路径。[TileLang 合入记录](https://github.com/tile-ai/tilelang/pull/3308) · [昇腾版本公告](https://www.hiascend.com/productbulletins) · [CANN 9.3.0-beta.1 特性](https://www.hiascend.com/cann/document)

## 2. 一个算子里的 Host 和 Device

以 `z = x + y` 为例。Host 上的代码检查输入、决定本次启动的工作块数、准备设备地址，并向当前 stream 提交任务。Device 核函数拿到这些参数，处理自己负责的元素。毕昇支持同一工程包含两侧的代码，也支持分步编译和链接。[毕昇概述](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/compiler/BishengCompiler/atlas_bisheng_10_0001.html)

```mermaid
flowchart TB
  subgraph Build["构建或 JIT 缓存未命中"]
    H["Host 源码<br/>校验、参数、launch"] --> HO["Host 编译与链接"]
    D["Device 源码或生成代码<br/>搬运、计算、写回"] --> DO["毕昇等设备工具链"]
    DO --> BIN["设备二进制"]
    HO --> CALL["Host 可执行文件 / 扩展 / launcher"]
  end
  subgraph Run["执行"]
    APP["调用方，例如 SGLang worker"] --> CALL
    CALL --> RT["CANN Runtime<br/>定位设备程序，提交到 stream"]
    BIN --> RT
    RT --> NPU["NPU 执行核函数"]
  end
```

图把设备二进制单独画出，便于跟踪职责。实际工程可把它嵌入 Host 库或可执行文件，也可独立保存，由 launcher 加载。官方 Ascend C 样例展示了单条命令与分步编译的写法。[AI Core 编译基本用法](https://asc.gitcode.com/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.html)

### 2.1 从 Tensor 读到 launch 参数

令三个向量的逻辑 shape 都为 $`[N]`$。在这个教学切分中，每块最多处理 $`T`$ 个元素，第 $`b`$ 块的起点是 $`bT`$。

```math
z_i=x_i+y_i,\qquad
B=\left\lceil\frac{N}{T}\right\rceil,\qquad
bT\leq i\lt\min\bigl((b+1)T,N\bigr).
```

取 $`N=10,\ T=4`$，三块分别处理索引 0–3、4–7、8–9。Host 从实际输入取长度，按切分方案准备 launch 参数。Device 根据 block ID 确定读写的片段，最后一块只写两个元素。生产算子还要考虑 DMA 对齐、片上容量和核内循环。这个算例中的三块是逻辑任务数，实际设备有多少物理核由平台决定。[Ascend C Add 端到端](./ascend-c/02-add-operator-end-to-end.md) · [Platform、Tiling 与 Workspace](./ascend-c/04-platform-tiling-and-workspace-contracts.md)

Python 里的 `torch.Tensor` 带有 shape、dtype、stride 等信息。设备核函数按自身接口收到地址和需要的参数。比如 `__gm__` 指针指向全局内存，kernel 把自己负责的片段搬进片上缓冲再执行运算。这个接口把 Python 的张量运算接到设备侧的 `CopyIn → Compute → CopyOut`。[Global/Local Tensor、TPipe 与 TQue](./ascend-c/01-global-local-tensor-pipe-queue.md)

## 3. 实际编译记录：TileLang 如何生成设备二进制

这一节固定到 TileLang 提交 `e5a02f9aab3f2648b2a5b530b904312333f5fa1f`，跟踪 `compile_ascend(..., target_format="aibin")`。它把生成代码写入 `tl_kernel.asc`，调用 `bisheng` 并传入 `--cce-aicore-only`，生成可重定位的 `tl_kernel.rel.o`，再用该工具链的 `ld.lld` 链接成供执行侧加载的设备 ELF。[固定版本的编译函数](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/contrib/bisheng.py#L156-L191)

```mermaid
flowchart LR
  T["TileLang kernel"] --> S["生成 Ascend C<br/>tl_kernel.asc"]
  S -->|bisheng| O["设备对象<br/>tl_kernel.rel.o"]
  O -->|ld.lld| B["设备程序<br/>tl_kernel.aibin"]
  B --> L["运行时加载并 launch"]
```

| 手上有什么 | 接下来查看什么 |
|---|---|
| `.asc` / `.cce` / `.cpp` | 头文件、kernel 声明、输入模式与目标架构。 |
| `.bc` / `.mlir` | 后续由哪个编译阶段消费，是否继续降级或链接。 |
| `.o` | 对象文件的目标与链接方式。Host 和 Device 对象都可能用这个后缀。 |
| `.aibin` | 设备程序针对的架构，以及哪个组件加载、启动它。 |
| `.so` | Host 共享库的依赖与注册入口。设备程序可以内嵌，也可能由其他组件提供。 |

AscendNPU IR 自定义算子示例展示了另一种产物。它以 `ccec -x cce` 和 `-emit-llvm` 把设备实现编成 `.bc`，再由 IR 中的 `bitcode` 和 `symbol` 引用实现。这里的 CustomOp 发生在**编译器降级过程中**。第 4 节的 PyTorch Custom Op 则在 Python 进程中注册 schema 与实现。[AscendNPU IR CustomOp 示例](https://ascendnpu-ir.gitcode.com/zh_cn/developer_guide/features/CustomOp/CustomOp.html)

### 3.1 设备程序如何交给 Runtime？

官方文档列了两种直接启动方式。用 `kernel<<<...>>>(...)` 写异构程序时，编译器生成 Host 侧的启动代码，应用可通过 kernel 符号调用。构建独立设备程序时，Host 则可以显式用 `aclrtBinaryLoadFromFile` 加载，通过 `aclrtBinaryGetFunction` 解析 kernel，再用 `aclrtLaunchKernelWithConfig` 启动。调用现成 `aclnn*` 算子时，算子库可以封装参数准备、实现选择和启动过程。[CANN 9.1 Kernel 加载与执行](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/others/acldevg/runtime_doc_dev_0019.html)

**JIT 描述编译发生的时机。** 例如首次遇到新的 kernel 特化时，前端可能先编译再加载，随后复用已有产物。**NPU Graph capture/replay 处理提交的任务序列。** 如果你追的是捕获、重放或图编译，继续看 [NPU Graph 源码串讲](../sglang-ascend-npu/source-code-walkthrough/05-npu-graph-and-compilation.md)。

## 4. 沿 SGLang 的 token bitmask 走过构建、导入与执行

SGLang 的 XGrammar 分支在采样前屏蔽非法 token。NPU 分支导入 `sgl_kernel_npu` 后调用 `torch.ops.npu.apply_token_bitmask(logits, vocab_mask)`。这里追踪 `sgl-kernel-npu` 固定提交 `b2378ee` 的原生实现。位运算及流水细节见 [Token Bitmask 专章](./sgl-kernel-npu/03-ascend-c-apply-token-bitmask.md)。[SGLang 调用点](https://github.com/cl-vv-h/SGLang_Tutor/blob/e64900929c04a58a0e7fb9ecf038e978f18c88d9/python/sglang/srt/constrained/xgrammar_backend.py#L112-L121)

```mermaid
sequenceDiagram
    participant B as CMake 和 Ascend C 工具链
    participant S as libsgl_kernel_npu.so
    participant P as SGLang Python worker
    participant T as PyTorch dispatcher
    participant H as Host wrapper 和 launch stub
    participant N as CANN Runtime 和 NPU
    Note over B,S: 构建 wheel 之前
    B->>S: 编译设备 kernel 和 Host 代码，再链接
    Note over S,T: 进程首次导入
    P->>S: import 触发 torch.ops.load_library
    S->>T: 注册 schema 和 PrivateUse1 实现
    Note over P,N: 运行本次算子
    P->>T: apply_token_bitmask 调用
    T->>H: 传入 NPU tensor
    H->>N: 用当前 stream 提交 FP16 kernel
    H-->>T: 返回 logits tensor
    T-->>P: 返回 Python 调用
    Note over H,N: 设备任务可在 Host 返回后继续
```

1. **构建时，Host 和 Device 各编译一份代码。** `csrc/CMakeLists.txt` 把 `op_host/apply_token_bitmask.cpp` 和 `pytorch_extensions.cpp` 纳入 `OP_SRCS`。它把 `op_kernel/apply_token_bitmask.cpp` 纳入 `NO_WORKSPACE_KERNEL_SRCS`，用 `ascendc_library` 建立静态目标 `no_workspace_kernel`，然后把它与 Host 代码及 `torch_npu`、`ascendcl` 等依赖一起链接成 `libsgl_kernel_npu.so`。Host 文件包含的 `aclrtlaunch_apply_token_bitmask_fp16.h` 是构建生成的 launch 接口头文件。[CMake 构建图](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/CMakeLists.txt) · [Host 源码](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_host/apply_token_bitmask.cpp) · [官方 Kernel 直调说明](https://asc.gitcode.com/guide/programming_guide/appendix/kernel_direct_call_from_sample.html)
2. **导入时，进程加载已经编译的产物，执行 PyTorch 注册。** `__init__.py` 导入 `torch_npu`，找到包里的 `lib/libsgl_kernel_npu.so`，并调用 `torch.ops.load_library`。加载共享库时，`m.def` 声明 `npu::apply_token_bitmask` 的参数和返回值，`TORCH_LIBRARY_IMPL(npu, PrivateUse1, ...)` 把 NPU 实现绑定到 Host 函数。[包初始化](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/python/sgl_kernel_npu/sgl_kernel_npu/__init__.py) · [PyTorch 注册](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/pytorch_extensions.cpp)
3. **调用时，Host 准备这批数据的参数并提交任务。** Host 根据 dtype 选择 FP32、FP16 或 BF16 入口，按行数、可用 AIV 核数和 UB 容量计算 `blockDim`、每核行数及 tile 长度。`EXEC_KERNEL_CMD` 获取当前 NPU stream，用 `data_ptr()` 取工作 tensor 已有的设备地址，保留标量值，再经 `OpCommand::RunOpApi` 执行 `ACLRT_LAUNCH_KERNEL` 对应的 stub。运行时收到提交后安排设备程序读取 GM 数据并把屏蔽后的工作 logits 写回 GM。[Host 源码](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_host/apply_token_bitmask.cpp) · [launch 宏及参数转换](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/utils/torch_helper.h) · [Device 入口](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_kernel/apply_token_bitmask.cpp)

### 4.1 跟一次调用的参数

下面是固定版本的 FP16 launch 源码摘录。第一个 `blockDim` 由宏用于启动任务。后面的 `blockDim` 随其他标量传入设备函数，用于在设备端划分行。两个工作 Tensor 会在宏中转换为设备指针。

```cpp
    EXEC_KERNEL_CMD(apply_token_bitmask_fp16, blockDim, workingLogits, workingBitmask, numRowsU32, vocabSizeU32,
                    logitsStrideU32, bitmaskStrideU32, baseRows, extraCores, tileLength, blockDim, dtypeSizeU32);
```

假设有两行 FP16 logits，词表大小为 1000，`indices=None`，且有至少两个 AIV 核。每个 `int32` 保存 32 个 token 的许可位。Host 按 256 个词表元素对齐工作行，调用后剪去填充列并写回原 logits。

```math
V_{\mathrm{pad}}=256\left\lceil\frac{1000}{256}\right\rceil=1024,\qquad
\left\lceil\frac{1000}{32}\right\rceil=\frac{1024}{32}=32.
```

| 层 | 此次调用的值或参数 |
|---|---|
| Python 参数 | FP16 `logits` 形状 $`[2,1000]`$，INT32 `vocab_mask` 形状 $`[2,32]`$ |
| Host 工作数据 | `workingLogits` 形状 $`[2,1024]`$，`workingBitmask` 仍为 $`[2,32]`$。launch 选择 `apply_token_bitmask_fp16` |
| stub 前两个参数 | launch 实例数 `blockDim=2` 和当前 `aclrtStream` |
| Device 函数参数 | 两个 GM 地址，另加行数 2、工作词表长度 1024、logits/mask 行步长（分别为 1024 个 FP16 元素、32 个 INT32 元素）和切分标量。设备形参还有一份同值的 `blockDim`，供按行分工使用 |
| 返回给 Python | 原 logits tensor，形状 $`[2,1000]`$。被 mask 屏蔽的位置更新为 $`-\infty`$ |

构建时找不到 `aclrtlaunch_*.h`，先看 kernel 是否加入 Ascend C 目标，以及 Host 能否找到生成的头文件。导入时报缺共享库或符号，先查进程实际加载的 `.so` 和依赖。进入 Host wrapper 后若在提交或同步时报错，再查 stream、设备入口与参数表，最后核对 GM 地址、stride 和 tile。[算子生命周期详解](./sgl-kernel-npu/01-repository-and-op-lifecycle.md) · [Stream 与异步执行](./torch_npu/02-stream-events-and-graph-capture.md)

## 5. Ascend C、Triton、TileLang 和其他前端怎么选？

先找现成实现。已有合适的算子时，SGLang 可以经 `torch_npu`/ACLNN 或专用库调用。需要新增 kernel 或做融合时，再看问题需要哪一级的控制以及该路线对目标型号的支持。

| 路线 | 开发者写什么、主要控制什么 | 源码或文档入口 |
|---|---|---|
| **Ascend C** | C/C++ 核函数。可显式安排搬运、缓冲与同步，也可调用高阶算子 API。 | [Ascend C 学习路径](https://asc.gitcode.com/guide/getting_started/ascend_c_overview_and_learning_path.html) |
| **PyASC** | 在 Python 中写 Ascend C 风格的 kernel。发行包叫 `pyasc`，示例使用 `import asc`。 | [PyASC Quick Start](https://gitcode.com/cann/pyasc/blob/master/docs/quick_start.md) |
| **Triton-Ascend** | 用 `tl.load`、`tl.store` 等表达 tile 的地址和计算。架构文档展示 TTIR 经 Linalg 和 AscendNPU IR 到设备产物的路径。 | [Triton-Ascend 编译串讲](./triton-ascend/04-ttir-mlir-driver-and-cache.md) · [上游架构说明](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/architecture_design_and_core_features.md) |
| **TileLang** | 用 `T.Kernel`、`T.copy`、`T.gemm` 表达 tile、计算与流水。第 3 节追踪固定版本的 Ascend C 路线，当前上游指南还记录了 PTO 代码生成选项。 | [TileLang Ascend 指南](https://github.com/tile-ai/tilelang/blob/main/tilelang/ascend/README.md) |
| **PyPTO / PTO-ISA** | PyPTO 是以 Tensor/Tile 为中心的 Python 框架。PTO-ISA 是 tile 级虚拟指令集及实现。TileLang 的 PTO 后端是 TileLang 自己的一条代码生成路线。 | [PyPTO](https://gitcode.com/cann/pypto) · [PTO-ISA](https://gitcode.com/cann/pto-isa) |
| **CANNBot-DSL** | 面向 Ascend 950PR/950DT 的 Python 算子 DSL，也为 Agent 编写算子的场景设计。可表达内存、分块及流水。 | [CANNBot-DSL 编译过程](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) |
| **CATLASS / DeepGEMM-Ascend** | 复用已有模板或 kernel。CATLASS 提供矩阵乘类算子模板，DeepGEMM-Ascend 提供含 JIT 实现的矩阵乘等 kernel。 | [CATLASS](https://gitcode.com/cann/catlass) · [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) |

两条路线都可从官方向量加法样例入手。[TileLang Ascend 系列](./tilelang-ascend/01-vector-add-and-tile-model.md)从 tile 分工读到 GEMM 和 JIT，[CANNBot-DSL 系列](./cannbot-dsl/01-vector-add-from-python-to-ascend-c.md)从生成的 Ascend C 读到缓冲区同步和量化输出投影。

### 5.1 CANNBot-DSL 具体生成什么？

以官方的 AI Core 路线为例。开发者用 Python 写 Host 入口和 kernel。DSL 前端按参数规格生成 IR，框架根据布局、存储位置和支持的读写依赖生成 Ascend C。使用 Buffer 或 RingBuffer 等接口时，框架能基于其支持的依赖插入同步。最后由毕昇生成设备程序。[CANNBot-DSL 编译过程](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html)

```mermaid
flowchart LR
  P["Python kernel 与参数规格"] --> I["IR：循环、搬运、计算"]
  I --> S["Ascend C<br/>生成 kernel.asc"]
  S -->|bisheng| B["设备二进制"]
  B --> R["Host 提交到 AI Core"]
```

还是向量加法。两个输入 tile 到 UB 后，官方 SIMD 示例把 64 个 FP32 元素装入两组寄存器，再加法并写回输出 UB。源码的 `cbd.reg.vload`、`vadd`、`vstore` 对应生成代码中的 `asc_loadalign`、`asc_add`、`asc_storealign`。这里看到的是 **UB ↔ 寄存器** 这段，GM 与 UB 的搬运和同步可以沿外层 kernel 查。在匹配环境中运行官方样例时，`CANNBOTDSL_DUMP_ASCENDC=1` 可以导出 `kernel.asc` 供对照。[DSL 与生成代码对照](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html)

官方环境指南注明从 CANN 9.3.0 起 Toolkit 随附 CANNBot-DSL，项目也发布过独立的 wheel。阅读其量化 Lightning Indexer 或 Sparse Flash MLA 样例时，分别查三件事：样例采用的版本、目标机器是否在支持范围、SGLang 在你的配置里是否实际调用了该实现。最后一项需要从 SGLang 调用点或 profiler 核名取证。[环境准备](https://cannbot-dsl.gitcode.com/zh/guide/environment.html) · [样例仓库](https://gitcode.com/cann/cannbot-dsl/tree/master)

## 6. 跟着一次融合，看懂 shape 和性能来源

TileLang 的固定版 Ascend 950 指南给出了 **GEMM + ReLU**。输入用 BF16，右矩阵存成 $`[N,K]`$，计算时做转置，累加和输出使用 FP32。

```math
A\in\mathbb{R}^{M\times K},\quad B\in\mathbb{R}^{N\times K},\quad
Y_{i,j}=\max\!\left(0,\sum_{k=0}^{K-1}A_{i,k}B_{j,k}\right),\qquad
\mathrm{shape}(Y)=[M,N].
```

| 阶段 | 固定样例中一个输出 tile 的 shape | 源码操作 |
|---|---|---|
| 取输入 | 每个归约步从 GM 读 $`[256,128]`$ 的 A tile 和 $`[224,128]`$ 的 B tile。 | `T.copy` 将两个 tile 搬到 L1。 |
| 矩阵乘 | Cube 在 L0C 累加 $`[256,224]`$ 的 FP32 tile。 | `T.gemm(..., transpose_B=True)`，首个归约步清零。 |
| 激活与回写 | Vector 每份 UB 管 $`[128,224]`$，两份合起来覆盖完整输出 tile。 | `T.dual_copy` 传递结果，`T.SimtVF` 执行 ReLU，再写回 GM。 |

```mermaid
flowchart LR
  A["GM：BF16 输入 tile"] --> B["Cube：L0C 内累加 FP32 tile"]
  B -->|Cube 到 Vector| C["Vector：在 UB 做 ReLU"]
  C --> D["GM：最终 FP32 输出"]
```

样例的 $`K=2048`$，按 $`128`$ 切为 16 个归约步，全部累加后才做 ReLU。整个输出 shape 是 $`[256,7168]`$。这一实现减少了一次单独的 ReLU 启动，也省去中间矩阵写入 GM 再读回的过程。实际速度还取决于数据布局、tile 大小和 Cube/Vector 的等待。该样例使用整块尺寸，在其他 shape 上需要检查尾块处理，在其他硬件上需要重新查搬运与同步能力。[固定版本的 GEMM + ReLU](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#quick-start) · [搬运、计算、同步与流水](./foundations/03-memory-pipeline-and-sync.md)

## 7. 遇到异常，从第一个失败的环节查起

| 现象 | 优先确认 | 需要的证据 |
|---|---|---|
| 编译器报未知选项、缺头文件或不支持目标架构 | 实际调用了哪个编译器，目标 NPU 与 SDK 头文件是什么 | 完整命令、`bisheng --version`、目标型号和第一条诊断 |
| 链接失败，或者导入扩展时提示找不到依赖或符号 | 报错来自 Device 链接，还是加载 Host `.so` 的动态链接器 | 正在处理的文件、未解析符号和目标库。Host 库可用 `readelf -d` 查看直接声明的依赖。 |
| `torch.ops.custom.xxx` 找不到，或提示当前 backend 没有实现 | 先查 schema，再查当前设备的 dispatch 实现 | 在同一 worker 环境核对 schema、dispatch 表、导入顺序和扩展路径。参见 [Custom Op 定位案例](./torch_npu/01-dispatch-aclnn-and-custom-op-boundaries.md)。 |
| 已能调用，随后出现设备异常或结果错误 | 参数、dtype/stride、tiling、workspace、地址有效期和同步 | 用最小输入对照参考输出，区分 launch 位置与异步错误被观察到的位置。 |
| 只有第一次调用慢 | 是否发生 JIT、设备程序载入或图捕获 | 分别记录首次和预热后的耗时，对照编译日志、缓存和 profiler 时间线。 |

可以用两个问题自查：

1. `tl_kernel.rel.o` 已生成但缺少 `.aibin`，应查哪里？查 Device 链接命令、对象文件与链接器诊断。
2. `torch.ops.custom.xxx` 找不到，应怎么定位提供方？从当前进程的 schema 和导入链查起，再用注册源码与已加载的库确认。

本文按各节注明的源码版本解读。示例验证了代码路径和参数关系，设备行为与性能需要在匹配的昇腾环境中实测。
