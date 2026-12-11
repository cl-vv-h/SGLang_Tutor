# 03. CCE, BiSheng, and Ascend Kernel Toolchains

[简体中文](../../zh/ascend-kernel-infra/03-cce-bisheng-and-kernel-toolchains.md) | **English**

An Ascend operator project can contain `kernel.asc`, `--cce-aicore-only`, `libsgl_kernel_npu.so`, and `torch.ops.npu.xxx`. These names identify **source code, a compiler option, a host extension, and a PyTorch entry point**. This lesson connects those stages using real source code. For a map of the rest of the CANN components, see [02 · CANN Stack and Boundaries](./02-cann-stack-and-boundaries.md).

## 1. Where does CCE fit in the operator stack?

An early CANN glossary expands CCE as *Cube-based Computing Engine*. In the historical TBE path, CodeGen generated C-like CCE source, and CCEC compiled it into a program for the Ascend device. This path was already documented in CANN 5.0.4.6. [CANN glossary](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC3alpha003/quickstart/quickstart/quickstart_18_0014.html) · [CCEC in the TBE guide](https://www.hiascend.com/document/detail/zh/canncommercial/5046/operatordev/tbedevg/tbedevg_000141.html)

| Name | Stage | What it tells you |
|---|---|---|
| CANN | Platform | The Ascend software stack, including compiler tools, a runtime, and libraries. |
| Ascend C | Operator programming | The C/C++ language and Ascend C APIs used to write kernels. |
| `.cce` / `-x cce` | Compiler input | `.cce` is a source suffix and `-x cce` selects an input mode. Read the includes and function calls to identify the APIs used. |
| `ccec` / `bisheng` | Compiler tools | The historical TBE docs use `ccec`. The current BiSheng guide uses `bisheng` as its entry point. The build command gives the actual program and flags for an individual project. |
| `--cce-*` | Compiler configuration | Read the full option. For example, `--cce-aicore-only` selects a device build, whereas `--cce-auto-sync` controls automatic synchronization. |
| CCE ELF | Device artifact | TileLang's build code uses this name for device objects and executables. A relocatable object still needs linking for the execution path described here. |

The official CANN 8.0 vector-add sample uses Ascend C APIs in a file called `QuickStartDemoVecAdd.cce`. The current Ascend C guide uses `.asc` and `-x asc`. Follow each project's build commands and headers when reading examples from different releases. [Older vector-add example](https://www.hiascend.com/document/detail/en/canncommercial/800/opdevg/BishengCompiler/atlas_bisheng_10_0002.html) · [Ascend C build guide](https://asc.gitcode.com/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.html) · [BiSheng compiler options](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/compiler/BishengCompiler/atlas_bisheng_10_0010.html)

Recent changes include **new frontend and backend support**. TileLang merged an Ascend 950 backend in late September 2026. The November CANN 9.3.0-beta.1 documentation lists **CANNBot-DSL** for Ascend 950PR/950DT as a new feature. Sections 3 and 5 trace their respective build paths. [TileLang merge](https://github.com/tile-ai/tilelang/pull/3308) · [Ascend release announcements](https://www.hiascend.com/productbulletins) · [CANN 9.3.0-beta.1 features](https://www.hiascend.com/cann/document)

## 2. The host and device sides of one operator

Consider `z = x + y`. Host code checks the inputs, decides how many work blocks to launch, prepares device addresses, and submits the task to the current stream. The device kernel gets those arguments and processes the elements assigned to it. BiSheng supports host and device code in one project, as well as separate compilation and linking. [BiSheng overview](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/compiler/BishengCompiler/atlas_bisheng_10_0001.html)

```mermaid
flowchart TB
  subgraph Build["Build or JIT cache miss"]
    H["Host source<br/>checks, arguments, launch"] --> HO["Host compilation and linking"]
    D["Written or generated device source<br/>copy, compute, store"] --> DO["Device toolchain such as BiSheng"]
    DO --> BIN["Device binary"]
    HO --> CALL["Host executable / extension / launcher"]
  end
  subgraph Run["Execution"]
    APP["Caller, e.g. an SGLang worker"] --> CALL
    CALL --> RT["CANN Runtime<br/>find program and submit to stream"]
    BIN --> RT
    RT --> NPU["NPU executes kernel"]
  end
```

The diagram draws the device binary separately to show its role. A project can embed it in the host library or executable, or keep it in a separate file for a launcher to load. The official Ascend C samples show both single-command and staged compilation. [AI Core compilation guide](https://asc.gitcode.com/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.html)

### 2.1 From tensors to launch arguments

Let the three vectors have logical shape $`[N]`$. In this teaching example, a work block handles up to $`T`$ elements, and block $`b`$ starts at $`bT`$.

```math
z_i=x_i+y_i,\qquad
B=\left\lceil\frac{N}{T}\right\rceil,\qquad
bT\leq i\lt\min\bigl((b+1)T,N\bigr).
```

For $`N=10,\ T=4`$, three work blocks handle indices 0–3, 4–7, and 8–9. The host reads the length from the input and prepares launch arguments using the partition plan. The kernel uses the block ID to find its slice. The last block writes two elements. Production kernels also account for DMA alignment, on-chip capacity, and loops within a core. The three blocks here count logical work, and the number of physical cores comes from the platform. [Ascend C Add end to end](./ascend-c/02-add-operator-end-to-end.md) · [Platform, Tiling, and Workspace](./ascend-c/04-platform-tiling-and-workspace-contracts.md)

A Python `torch.Tensor` carries shape, dtype, stride, and other metadata. A device kernel receives the addresses and arguments defined by its interface. For example, a `__gm__` pointer addresses global memory, and the kernel copies its slice into on-chip buffers before computing. This interface connects the Python tensor operation to the device-side `CopyIn → Compute → CopyOut` sequence. [Global and Local Tensor, TPipe, and TQue](./ascend-c/01-global-local-tensor-pipe-queue.md)

## 3. A real build trace: how TileLang produces a device binary

This section uses TileLang commit `e5a02f9aab3f2648b2a5b530b904312333f5fa1f` and follows `compile_ascend(..., target_format="aibin")`. It writes the generated code to `tl_kernel.asc` and invokes `bisheng` with `--cce-aicore-only` to produce the relocatable `tl_kernel.rel.o`. The toolchain's `ld.lld` then links it into a device ELF that can be loaded for execution. [Pinned compiler function](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/contrib/bisheng.py#L156-L191)

```mermaid
flowchart LR
  T["TileLang kernel"] --> S["Generated Ascend C<br/>tl_kernel.asc"]
  S -->|bisheng| O["Device object<br/>tl_kernel.rel.o"]
  O -->|ld.lld| B["Device executable<br/>tl_kernel.aibin"]
  B --> L["Runtime load and launch"]
```

| Artifact | What to inspect next |
|---|---|
| `.asc` / `.cce` / `.cpp` | Includes, kernel declarations, input mode, and target architecture. |
| `.bc` / `.mlir` | The compiler stage that consumes it and any remaining lowering or linking. |
| `.o` | The object's target and linking step. Host and device objects can share this suffix. |
| `.aibin` | The target architecture and the component that loads and launches the program. |
| `.so` | The host library's dependencies and registration entry point. It can embed device code or rely on another provider. |

The AscendNPU IR custom-op example produces a different artifact. It uses `ccec -x cce` with `-emit-llvm` to compile a device implementation to `.bc`, then references the implementation through `bitcode` and `symbol` in the IR. This CustomOp participates in **compiler lowering**. The PyTorch custom operator in Section 4 registers its schema and implementation in a Python process. [AscendNPU IR CustomOp example](https://ascendnpu-ir.gitcode.com/zh_cn/developer_guide/features/CustomOp/CustomOp.html)

### 3.1 How does the device program reach the runtime?

The official guide describes two ways to launch kernels directly. In a mixed host/device program using `kernel<<<...>>>(...)`, the compiler generates host launch code and the application refers to the kernel by symbol. A host loading a standalone device program can call `aclrtBinaryLoadFromFile`, resolve the kernel with `aclrtBinaryGetFunction`, and launch it with `aclrtLaunchKernelWithConfig`. With a library call through an `aclnn*` API, the library can handle argument preparation, implementation selection, and launch. [CANN 9.1 kernel loading and execution](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/others/acldevg/runtime_doc_dev_0019.html)

**JIT describes when compilation occurs.** A frontend can compile and load a new kernel specialization on first use and reuse the artifact afterward. **NPU Graph capture and replay handle the sequence of submitted tasks.** For capture, replay, and graph compilation, see the [NPU Graph walkthrough](../sglang-ascend-npu/source-code-walkthrough/05-npu-graph-and-compilation.md).

## 4. Follow SGLang's token bitmask through build, import, and execution

SGLang's XGrammar branch masks disallowed tokens before sampling. The NPU branch imports `sgl_kernel_npu` and calls `torch.ops.npu.apply_token_bitmask(logits, vocab_mask)`. This trace uses the native implementation in `sgl-kernel-npu` at commit `b2378ee`. For the bit operations and pipeline, see the [Token Bitmask chapter](./sgl-kernel-npu/03-ascend-c-apply-token-bitmask.md). [SGLang call site](https://github.com/cl-vv-h/SGLang_Tutor/blob/e64900929c04a58a0e7fb9ecf038e978f18c88d9/python/sglang/srt/constrained/xgrammar_backend.py#L112-L121)

```mermaid
sequenceDiagram
    participant B as CMake and Ascend C toolchain
    participant S as libsgl_kernel_npu.so
    participant P as SGLang Python worker
    participant T as PyTorch dispatcher
    participant H as Host wrapper and launch stub
    participant N as CANN Runtime and NPU
    Note over B,S: Before packaging the wheel
    B->>S: Compile device kernel and host code, then link
    Note over S,T: First import in the process
    P->>S: Import triggers torch.ops.load_library
    S->>T: Register schema and PrivateUse1 implementation
    Note over P,N: This operator invocation
    P->>T: Call apply_token_bitmask
    T->>H: Pass NPU tensors
    H->>N: Submit FP16 kernel on the current stream
    H-->>T: Return the logits tensor
    T-->>P: Return from the Python call
    Note over H,N: Device work can continue after the host returns
```

1. **At build time, the host and device code are compiled separately.** `csrc/CMakeLists.txt` adds `op_host/apply_token_bitmask.cpp` and `pytorch_extensions.cpp` to `OP_SRCS`. It adds `op_kernel/apply_token_bitmask.cpp` to `NO_WORKSPACE_KERNEL_SRCS`, builds the static target `no_workspace_kernel` with `ascendc_library`, and links it with the host code and dependencies including `torch_npu` and `ascendcl` into `libsgl_kernel_npu.so`. The host file includes the generated launch interface header `aclrtlaunch_apply_token_bitmask_fp16.h`. [CMake build graph](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/CMakeLists.txt) · [Host source](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_host/apply_token_bitmask.cpp) · [Official direct launch guide](https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0056.html)
2. **At import time, the process loads the compiled artifact and runs PyTorch registration.** `__init__.py` imports `torch_npu`, finds the package's `lib/libsgl_kernel_npu.so`, and calls `torch.ops.load_library`. When the shared library loads, `m.def` declares the arguments and return type for `npu::apply_token_bitmask`, and `TORCH_LIBRARY_IMPL(npu, PrivateUse1, ...)` binds the NPU implementation to the host function. [Package initialization](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/python/sgl_kernel_npu/sgl_kernel_npu/__init__.py) · [PyTorch registration](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/pytorch_extensions.cpp)
3. **On each call, the host prepares arguments for this batch and submits work.** The host selects the FP32, FP16, or BF16 entry point by dtype. It uses row count, available AIV cores, and UB capacity to determine `blockDim`, rows per core, and tile length. `EXEC_KERNEL_CMD` gets the current NPU stream, reads the tensors' existing device addresses with `data_ptr()`, and keeps scalar values. It invokes the stub for `ACLRT_LAUNCH_KERNEL` via `OpCommand::RunOpApi`. The runtime schedules device work to read GM data and write masked working logits back to GM. [Host source](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_host/apply_token_bitmask.cpp) · [Launch macro and argument conversion](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/utils/torch_helper.h) · [Device entry points](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/apply_token_bitmask/op_kernel/apply_token_bitmask.cpp)

### 4.1 Follow the arguments for one call

The pinned FP16 launch excerpt below passes `blockDim` twice. The macro uses the first value to launch the task. The second travels with the other scalars into the device function, which uses it to partition rows. The macro converts the two working tensors to device pointers.

```cpp
    EXEC_KERNEL_CMD(apply_token_bitmask_fp16, blockDim, workingLogits, workingBitmask, numRowsU32, vocabSizeU32,
                    logitsStrideU32, bitmaskStrideU32, baseRows, extraCores, tileLength, blockDim, dtypeSizeU32);
```

Suppose there are two rows of FP16 logits, the vocabulary size is 1000, `indices=None`, and there are at least two AIV cores. Each `int32` holds the permission bits for 32 tokens. The host aligns each working row to 256 vocabulary elements. After the call, it slices off the padding and copies back into the original logits.

```math
V_{\mathrm{pad}}=256\left\lceil\frac{1000}{256}\right\rceil=1024,\qquad
\left\lceil\frac{1000}{32}\right\rceil=\frac{1024}{32}=32.
```

| Layer | Values or arguments for this call |
|---|---|
| Python arguments | FP16 `logits` of shape $`[2,1000]`$, INT32 `vocab_mask` of shape $`[2,32]`$ |
| Host working data | `workingLogits` has shape $`[2,1024]`$ and `workingBitmask` stays at $`[2,32]`$. The selected entry point is `apply_token_bitmask_fp16` |
| First two stub arguments | The number of launch instances `blockDim=2` and the current `aclrtStream` |
| Device function arguments | Two GM addresses, row count 2, working vocabulary size 1024, logits and mask row strides (1024 FP16 elements and 32 INT32 elements), and tiling scalars. The device parameters also carry the same `blockDim` for splitting the rows |
| Result returned to Python | The original logits tensor of shape $`[2,1000]`$. Masked positions were updated to $`-\infty`$ |

If the build cannot find `aclrtlaunch_*.h`, check that the kernel belongs to the Ascend C target and the host can find the generated header. If import reports a missing shared library or unresolved symbol, inspect the actual `.so` that the process loads and its dependencies. If submission or synchronization fails after entering the host wrapper, check the stream, device entry point, and arguments, then verify the GM addresses, strides, and tiles. [Operator lifecycle](./sgl-kernel-npu/01-repository-and-op-lifecycle.md) · [Streams and asynchronous execution](./torch_npu/02-stream-events-and-graph-capture.md)

## 5. Choosing among Ascend C, Triton, TileLang, and other routes

Start with the available implementations. If a suitable operator exists, SGLang can call it through `torch_npu`/ACLNN or a specialized library. If you need a new or fused kernel, compare how much control your problem requires and whether the route supports the target hardware.

| Route | What you write and control | Where to start |
|---|---|---|
| **Ascend C** | C/C++ kernels. You can specify data movement, buffers, and synchronization, or use higher-level operator APIs. | [Ascend C learning path](https://asc.gitcode.com/guide/getting_started/ascend_c_overview_and_learning_path.html) |
| **PyASC** | Ascend C-style kernels in Python. The distribution is named `pyasc` and examples use `import asc`. | [PyASC Quick Start](https://gitcode.com/cann/pyasc/blob/master/docs/quick_start.md) |
| **Triton-Ascend** | Tile addressing and computation through operations such as `tl.load` and `tl.store`. The architecture guide shows TTIR lowering through Linalg and AscendNPU IR to a device artifact. | [Triton-Ascend compilation walkthrough](./triton-ascend/04-ttir-mlir-driver-and-cache.md) · [Upstream architecture guide](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/architecture_design_and_core_features.md) |
| **TileLang** | Tiles, computation, and pipelines through constructs such as `T.Kernel`, `T.copy`, and `T.gemm`. Section 3 followed Ascend C code generation at a pinned commit. The current upstream guide also describes a PTO code generation option. | [TileLang Ascend guide](https://github.com/tile-ai/tilelang/blob/main/tilelang/ascend/README.md) |
| **PyPTO / PTO-ISA** | PyPTO is a Python framework for Tensor/Tile programming. PTO-ISA provides a virtual tile instruction set and implementations. TileLang's PTO backend is a code generation route within TileLang. | [PyPTO](https://gitcode.com/cann/pypto) · [PTO-ISA](https://gitcode.com/cann/pto-isa) |
| **CANNBot-DSL** | A Python operator DSL targeting Ascend 950PR/950DT and designed to support agent-assisted authoring. It exposes memory, tiling, and pipeline choices. | [CANNBot-DSL compilation process](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) |
| **CATLASS / DeepGEMM-Ascend** | Reuse templates or kernels. CATLASS supplies matmul operator templates. DeepGEMM-Ascend supplies matmul and other kernels, including JIT-built implementations. | [CATLASS](https://gitcode.com/cann/catlass) · [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) |

Both tracks start with an upstream vector-add example. The [TileLang Ascend lessons](./tilelang-ascend/01-vector-add-and-tile-model.md) follow work assignment into GEMM and JIT. The [CANNBot-DSL lessons](./cannbot-dsl/01-vector-add-from-python-to-ascend-c.md) follow generated Ascend C into synchronization and quantized output projection.

### 5.1 What does CANNBot-DSL generate?

In the official AI Core path, the developer writes a Python host entry point and kernel. The frontend generates IR from the argument specifications. The framework uses layout, memory placement, and the supported read/write dependencies to generate Ascend C. With supported Buffer or RingBuffer usage, it can insert synchronization based on those dependencies. BiSheng builds the device program. [CANNBot-DSL compilation process](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html)

```mermaid
flowchart LR
  P["Python kernel and argument specs"] --> I["IR: loops, copies, compute"]
  I --> S["Ascend C<br/>generated kernel.asc"]
  S -->|bisheng| B["Device binary"]
  B --> R["Host submits to AI Core"]
```

Return to vector addition. With both input tiles in UB, the official SIMD example loads 64 FP32 elements per input into registers, adds them, and stores the result to the output UB. The DSL calls `cbd.reg.vload`, `vadd`, and `vstore` correspond to `asc_loadalign`, `asc_add`, and `asc_storealign` in generated code. These operations cover **UB ↔ registers**. Follow the surrounding kernel to find GM/UB copies and synchronization. When running the official sample in a matching environment, `CANNBOTDSL_DUMP_ASCENDC=1` exports `kernel.asc` for inspection. [DSL and generated code comparison](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html)

The official environment guide says that the Toolkit bundles CANNBot-DSL starting with CANN 9.3.0. The project has also distributed standalone wheels. For its quantized Lightning Indexer or Sparse Flash MLA examples, check the example's version, whether the target machine is supported, and whether SGLang actually calls that implementation in your configuration. The last point requires evidence from an SGLang call site or a profiler kernel name. [Environment guide](https://cannbot-dsl.gitcode.com/zh/guide/environment.html) · [Sample repository](https://gitcode.com/cann/cannbot-dsl/tree/master)

## 6. Trace the shapes and performance of a fused kernel

The pinned TileLang Ascend 950 guide implements **GEMM + ReLU**. The inputs use BF16, and the right operand is stored as $`[N,K]`$ and used transposed. Accumulation and output use FP32.

```math
A\in\mathbb{R}^{M\times K},\quad B\in\mathbb{R}^{N\times K},\quad
Y_{i,j}=\max\!\left(0,\sum_{k=0}^{K-1}A_{i,k}B_{j,k}\right),\qquad
\mathrm{shape}(Y)=[M,N].
```

| Stage | Shapes for one output tile in the pinned sample | Source operation |
|---|---|---|
| Load inputs | Each reduction iteration reads an A tile of $`[256,128]`$ and a B tile of $`[224,128]`$ from GM. | `T.copy` moves the tiles into L1. |
| Matrix multiply | Cube accumulates a $`[256,224]`$ FP32 tile in L0C. | `T.gemm(..., transpose_B=True)` clears the accumulator at the first reduction step. |
| Activate and store | Each Vector UB slice holds $`[128,224]`$. Two slices cover the output tile. | `T.dual_copy` transfers the tile, `T.SimtVF` runs ReLU, and the result is written to GM. |

```mermaid
flowchart LR
  A["GM: BF16 input tiles"] --> B["Cube: FP32 accumulation in L0C"]
  B -->|Cube to Vector| C["Vector: ReLU in UB"]
  C --> D["GM: final FP32 output"]
```

The sample divides $`K=2048`$ into 16 reduction steps of $`128`$ elements before ReLU. The full output shape is $`[256,7168]`$. This implementation saves a separate ReLU launch and a round trip through GM for the intermediate matrix. Actual speed also depends on layout, tile size, and stalls between Cube and Vector. The sample uses full tiles. Check tail handling for other shapes and the copy and synchronization capabilities of other hardware targets. [Pinned GEMM + ReLU sample](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#quick-start) · [Data movement, compute, and synchronization](./foundations/03-memory-pipeline-and-sync.md)

## 7. Diagnose the first stage that failed

| Symptom | Where to look first | Evidence |
|---|---|---|
| Unknown compiler option, missing header, or unsupported architecture | The compiler invoked, target NPU, and SDK headers | Full command, `bisheng --version`, target model, and first diagnostic |
| Link failure, or missing dependency or symbol on import | Determine whether the error comes from device linking or the dynamic loader opening a host `.so` | The artifact, unresolved symbol, and target library. For a host library, `readelf -d` shows its declared direct dependencies. |
| `torch.ops.custom.xxx` is missing, or the current backend lacks an implementation | Check the schema first and then the dispatch implementation for the execution device | Inspect the schema, dispatch table, import order, and extension path in the same worker environment. See the [custom op case study](./torch_npu/01-dispatch-aclnn-and-custom-op-boundaries.md). |
| The call resolves but device execution fails or gives a wrong result | Arguments, dtype/stride, tiling, workspace, address lifetime, and synchronization | Compare a minimal input with a reference. Distinguish where the kernel launches from where the async failure becomes visible. |
| Only the first call is slow | Check for JIT compilation, device program loading, or graph capture | Measure the first call and the warmed-up path separately, then correlate with compiler logs, cache behavior, and the profiler timeline. |

Try these two checks:

1. `tl_kernel.rel.o` exists, but `.aibin` is missing. Look at the device link command, its input objects, and linker diagnostics.
2. `torch.ops.custom.xxx` is missing. Identify the provider by checking the schema and import chain in the current process, then use registration source and loaded libraries to confirm it.

The source references use the versions noted in each section. The examples establish source paths and argument contracts. Device behavior and performance still require measurement on the target Ascend environment.
