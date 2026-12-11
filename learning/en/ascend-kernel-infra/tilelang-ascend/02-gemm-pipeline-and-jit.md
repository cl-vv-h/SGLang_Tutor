# TileLang-Ascend 02: From GEMM Output Tiles to Cube–Vector Fusion and JIT

[简体中文](../../../zh/ascend-kernel-infra/tilelang-ascend/02-gemm-pipeline-and-jit.md) | **English**

Each element in the vector addition lesson can be computed independently. A matrix multiplication output tile, by contrast, needs every reduction tile before ReLU can run. This lesson follows **output tile 5** through the upstream Ascend 950 example, then traces what happens on the first and subsequent JIT calls. The example and implementation are pinned to TileLang commit `e5a02f9aab3f2648b2a5b530b904312333f5fa1f`. [Previous lesson: Vector Add and the Tile Model](./01-vector-add-and-tile-model.md) · [Pinned upstream GEMM + ReLU example](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L53-L127)

## 1. Locate output tile 5

The right matrix stores one row of weights per output column. The `transpose_B=True` argument specifies how to multiply it, so the kernel can load tiles directly from this storage layout.

```math
A\in\mathbb{R}^{M\times K},\qquad B\in\mathbb{R}^{N\times K},
\qquad C_{i,j}=\max\left(0,\sum_{k=0}^{K-1}A_{i,k}B_{j,k}\right).
```

| Object | Example shape | Dtype |
|---|---|---|
| Input `A` in GM | $`[256,2048]`$ | BF16 |
| Input `B` in GM | $`[7168,2048]`$ | BF16 |
| Output `C` in GM | $`[256,7168]`$ | FP32 |
| One output tile, split across rows and columns | $`[B_M,B_N]=[256,224]`$ | FP32 |
| Input width per reduction step | $`B_K=128`$ | BF16 inputs |

First, divide the two output axes into tiles. Let $`T_N=N/B_N`$ and flatten the two tile coordinates into one ID $`t`$. The output tile starts at the row and column $`m_0,n_0`$.

```math
T_N=32,\quad T_M=1,\quad
m_0=\left\lfloor t/T_N\right\rfloor B_M,\qquad n_0=(t\bmod T_N) B_N.
```

Tile 5 starts at $`(m_0,n_0)=(0,1120)`$. It covers all 256 rows and 224 consecutive columns in $`[1120,1344)`$. Tile 6 starts at column 1344. Each tile writes its own distinct output region.

### How does a block ID select a tile ID?

`T.Kernel(32)` supplies 32 logical blocks. The example calls one-dimensional `T.Persistent([T_M * T_N], 32, bx)`, where `bx` is the current block ID. For this one-dimensional domain, block $`b`$ processes the following tile IDs while they remain in range.

```math
t=b+32w,\qquad w=0,1,\ldots,\qquad t\lt T_M T_N.
```

| Case | Total output tiles | Tile IDs for block 5 | Tile origins |
|---|---|---|---|
| Upstream example | 32 | 5 | $`(0,1120)`$ |
| Worked example changing only $`M`$ to 512 | 64 | 5, 37 | $`(0,1120)`$, $`(256,1120)`$ |

Each block in the original example processes one tile. With more output rows, the same logical blocks continue on to their next tiles. This is the **persistent** loop. The formula above applies to this one-dimensional domain. In multiple dimensions, `T.Persistent` can group coordinates and change the traversal order. If a final wave has fewer than 32 tiles, some blocks have no further tile to process. This scheduling boundary is separate from partial matrix tiles caused by dimensions that are not divisible by the tile size. [Pinned Persistent coverage tests](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/testing/python/language/test_tilelang_language_persistent.py#L34-L101)

## 2. Why does one output tile need 16 Cube GEMMs?

Tile 5 already fixes the output rows and columns. Each step reads a slice along the reduction axis for those rows and columns. At reduction step $`q=2`$, both input slices start at $`k_0=256`$ and read through reduction index 383. The output tile accumulates as follows.

```math
K/B_K=16,\qquad k_0=qB_K,\qquad
S^{(q+1)}=S^{(q)}+
A[m_0:m_0+B_M,\ k_0:k_0+B_K]\,
B[n_0:n_0+B_N,\ k_0:k_0+B_K]^{\mathsf T}.
```

| On-chip object | Data involved in each step | Shape | Element type |
|---|---|---|---|
| `A_l1` | Left slice of the current reduction tile in GM | $`[256,128]`$ | BF16 |
| `B_l1` | Right slice of the current reduction tile in GM | $`[224,128]`$ | BF16 |
| `C_l0c` | Partial sums for the same output tile | $`[256,224]`$ | FP32 |

`T.copy` prepares the inputs in L1 from GM. `T.gemm` accumulates on Cube. The example sets `clear_accum` to `k == 0`, so the first step of **each new output tile** starts from zero. Even when a block reuses its on-chip buffers for the next output tile, that tile starts with a fresh logical accumulator. [GEMM loop source](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L82-L100)

ReLU waits until all 16 steps finish. If two reduction tiles contribute $`2`$ and $`-3`$ to one element, the correct result is $`\max(0,2-3)=0`$. Applying ReLU to the partial results before adding gives $`2`$.

## 3. What overlaps in the two-stage pipeline?

Input movement and matrix multiplication use different execution units. With the current reduction tile ready, the Cube can compute it while the next pair of slices is transferred. The example uses `T.Pipelined(..., num_stages=2)` to express the buffering and scheduling intent. The table illustrates two logical input slots and the overlap the dependencies permit. The generated code and device trace show the actual events and their timing. [Pinned T.Pipelined API definition](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/language/loop.py#L112-L186)

| Logical time | Data movement pipeline | Cube pipeline |
|---|---|---|
| Fill | Load both inputs for reduction tile 0 into slot 0 | Wait for the inputs |
| Overlap 1 | Load reduction tile 1 into slot 1 | Read slot 0 and accumulate tile 0 |
| Overlap 2 | Load reduction tile 2 into slot 0 once it is free | Read slot 1 and accumulate tile 1 |
| Drain | The last input tile is ready | Finish the final accumulation and hand the output to Vector |

Three dependencies matter. Cube can read a slot after the inputs are ready. The copy pipeline can overwrite a slot after Cube finishes reading it. Vector can consume the output tile after all its accumulations are complete. In this automatic scheduling path, TileLang inserts the dependencies. Follow these three edges when looking for wait and signal operations in lowered IR or generated source.

A pair of logical input tiles occupies $`(256\times128+224\times128)\times2\ \mathrm{B}=120\ \mathrm{KiB}`$. Two full slots would occupy $`240\ \mathrm{KiB}`$ of payload before layout, alignment, and other buffers. When increasing the stage count, check the generated on-chip allocation and the overlap in a trace. The two stages here cover the **K loop of one output tile**. Split-K distributes the reduction across blocks and combines partial sums afterward. [Pinned split-K example](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_gemm_splitk.py)

## 4. How does a half-size UB buffer receive a full output tile?

The shape of `C_l0c` is $`[256,224]`$, and `C_ub` allocates $`[128,224]`$ **in each AIV's local UB**. The first `T.dual_copy` splits the Cube result along the M axis and sends one half to each Vector core. Each AIV runs SIMT ReLU on its local buffer. The second `T.dual_copy` writes each AIV's half to its own rows of the output tile. The API infers the split axis from the two buffer shapes. L0C to UB uses a hardware dual-destination copy. UB to GM uses separate copies indexed by the AIV subcore ID. [Pinned dual_copy contract](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/copy_op.py#L53-L106)

```mermaid
flowchart TD
    A["Cube L0C<br/>Accumulated output tile 256 × 224, FP32"]
    A -->|"Split M: rows 0 to 127"| V0["AIV 0 UB<br/>128 × 224, FP32"]
    A -->|"Split M: rows 128 to 255"| V1["AIV 1 UB<br/>128 × 224, FP32"]
    V0 --> R0["SIMT ReLU in place"]
    V1 --> R1["SIMT ReLU in place"]
    R0 -->|"Store upper half"| C["Destination output tile in GM"]
    R1 -->|"Store lower half"| C
```

The first AIV stores rows $`[m_0,m_0+128)`$. The second stores rows $`[m_0+128,m_0+256)`$ in the same column range. Each `T.SimtVF(threads=128)` region covers all $`128\times224`$ positions in its UB. Both the thread count and the number of rows happen to be 128 in this example. The on-chip result stays FP32 in the L0C-to-UB copy. The pinned API rejects a change of dtype during this dual-destination transfer. [Pinned dtype check](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/copy_op.py#L136-L150)

Separate GEMM and ReLU launches that materialize the intermediate would first write and then read the FP32 matrix of shape $`[256,7168]`$ in GM. The fused example avoids this intermediate round trip, or $`2\times256\times7168\times4=14\ \mathrm{MiB}`$ of logical reads and writes. Actual HBM traffic depends on caching. Latency also depends on transfers and waits between Cube and Vector. Profile any new shape before choosing L2 cache hints. [Example data movement and scheduling](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L111-L127)

## 5. What happens on the first and second calls?

The example uses `T.const("M, N, K")` for dimensions specialized to the inputs. On the first encounter with a set of shapes and tile constants, `@tilelang.jit` parses the arguments and prepares a kernel object, reusing a cached one when available. This example uses eager JIT syntax. Calling `matmul_relu(a, b)` invokes the launcher and returns an output tensor. For a new pair of tensors with the same shape, the launcher receives their input addresses. [Pinned JIT call flow](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/jit/__init__.py#L519-L564)

```mermaid
flowchart TD
    P["Python call<br/>Input tensors and tile parameters"] --> J{"Callable for this specialization exists in process?"}
    J -->|Yes| L["Host launcher submits kernel<br/>to the current stream"]
    J -->|No| H{"Full kernel disk cache hit?"}
    H -->|Hit| R["Restore callable"]
    R --> L
    H -->|Miss| G["Lower TIR and generate Host and device code"]
    G --> D{"Device .aibin cache hit?"}
    D -->|Hit| B["Assemble complete artifact with device ELF"]
    D -->|Miss| C["Compile with bisheng and link with ld.lld"]
    C --> B
    B --> L
```

The diagram describes the pinned plain Ascend target with its default `tvm_ffi` execution backend. The full cache includes the Host executable artifact. The device cache separately stores a reusable `.aibin`. A full cache hit can bypass the device compilation callback. In this revision, the device cache key includes the device source hash, architecture, and compiler and linker options. The output of `bisheng --version` is absent from this revision's key. When comparing CANN toolchains, point `TILELANG_CACHE_DIR` to a new directory in a fresh process and record the compiler version. [Backend selection](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/execution_backend.py#L5-L21) · [Cache key](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/cache/ascend_binary_cache.py#L22-L42) · [Compilation and linking walkthrough](../03-cce-bisheng-and-kernel-toolchains.md)

| What you want to inspect | Where to look |
|---|---|
| The TIR parsed by TileLang | Set an absolute `debug_root_path` in the decorator. When a compiled object is available, the debug export writes `tilelang_jit_program_matmul_relu.py`. |
| Generated device source | The same directory receives `tilelang_jit_kernel_matmul_relu.c`. You can also obtain the text with `matmul_relu.compile(a, b).get_kernel_source()`. Follow the device build path to see the compiler's actual input file. |
| Host wrapper and device cache | The plain Ascend `tvm_ffi` full cache uses names such as `host_kernel.c`, `device_kernel.asc`, and `executable.so`. The device cache stores `kernel.aibin` under `ascend-binaries`. |
| Cold and warm time | Compare the same inputs in a fresh process with an empty cache, a fresh process with the disk cache retained, and repeated calls within the same process. Keep imports and initial NPU initialization outside the measurement and wait for device work to finish in each case. |

On a compile failure, identify whether the error occurred in TIR lowering, device compilation, or device linking. You can inspect the TIR separately with `matmul_relu.get_tir(a, b).script()`. Check the target architecture, buffer scopes, dtypes, and synchronization points visible in the generated source and compiler diagnostics. [Pinned debug export](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/jit/__init__.py#L466-L509) · [Full cache file names](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/kernel_cache.py#L7-L19)

## 6. Verify correctness and compare timings on Ascend 950

Use the [installation requirements for the pinned example](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#L10-L51). Copy the imports and `matmul_relu` definition to a new script, then substitute this body for the original test at the end. The shapes, indices, and source have been checked for this lesson. Device execution and timings require the matching NPU environment.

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

Both numbers include Host overhead such as Python, output allocation, and launch. Use a profiler's kernel timeline to examine Cube, Vector, and data movement separately from Host waiting. [SGLang NPU profiling guide](../../sglang-ascend-npu/12-npu-profiling-guide.md)

Start with the original shape. Then use $`M=512`$ to exercise a second output tile in each block. Compare the entire matrix, with special attention to rows around 128 and 256 and columns around 224. To check that ReLU runs after the final accumulation, fill `B` with ones and fill each row of `A` with $`1`$ in its first reduction tile, $`-2`$ in its second, and zero elsewhere. The first two steps contribute $`128`$ and $`-256`$ to each element. All outputs should be zero. With nondivisible dimensions, the example's `//` skips the remainder. For example, with $`N=7169`$, the last column has no corresponding output tile. Before relaxing the divisibility constraint, add and verify tail handling for tile counts, input transfers, and output stores.

| Symptom | Where to look first |
|---|---|
| Whole column tiles are wrong, or columns shift around column 224. | Reconstruct $`m_0,n_0`$ from the tile ID, then check the storage orientation of `B` and `transpose_B`. |
| The upper half is correct and the lower half is wrong. | Confirm the L0C-to-UB split axis and trace the UB-to-GM store offset for each subcore ID. |
| The first output tile is correct and the second is wrong. | Check that each tile clears its accumulator on the first reduction step and waits for the previous tile's last buffer use before reusing that buffer. |
| Only the first call is slow. | Use a fresh process and isolated cache directory to separate compilation, linking, loading, and steady-state execution. |

The [memory, pipelining, and synchronization foundations](../foundations/03-memory-pipeline-and-sync.md) connect the tiles, slots, and dependencies here to explicit Ascend C queues.
