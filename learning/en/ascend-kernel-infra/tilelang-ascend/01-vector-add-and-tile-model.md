# TileLang Ascend 01 — Vector addition, tiles, SIMT, and SIMD

[简体中文](../../../zh/ascend-kernel-infra/tilelang-ascend/01-vector-add-and-tile-model.md) | **English**

Adding two vectors of the same length takes one addition per element. A TileLang kernel also specifies **which slice each block handles, where the data goes, and how the block performs the addition**. This lesson follows an upstream Ascend 950 example from Python tensors through device UB and registers.

The source is pinned to `tile-ai/tilelang@e5a02f9aab3f2648b2a5b530b904312333f5fa1f`, using the explicit `tilelang.ascend.language` dialect and `target="ascend"`. Upstream targets this path at **Ascend 950**, with `dav-3510` as the default architecture. The APIs, SIMD register width, and commands below apply to that path. [Backend guide](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md) · [Official vector-add example](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_vecadd.py)

## 1. Inputs and output of one call

On the host, `a` and `b` are contiguous one-dimensional NPU tensors. The device function declares three global buffer parameters, `A`, `B`, and `C`, all FP32 with shape $`[N]`$. The device writes the sum to `C`. The compiled wrapper uses `out_idx=-1` to mark the last argument as the output, so the Python call takes two inputs and returns the result. The example compares that result with PyTorch's vector addition.

```math
C_i=A_i+B_i,\qquad i\in\{0,\ldots,N-1\}.
```

At the source entry point, `vector_add(n, mode)` builds a `PrimFunc` on the host. The values of `n` and `mode` specialize the program. The call to `kernel(a, b)` then passes actual tensors to the compiled callable. [Example entry point](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/example_vecadd.py)

```python
kernel = tilelang.compile(vector_add(n, mode), target="ascend", out_idx=-1)
torch.testing.assert_close(kernel(a, b), a + b)
```

You can call the same compiled kernel repeatedly with inputs of matching shape and dtype. A change to the example's length or to SIMT/SIMD mode calls for building the corresponding function and passing it to the compiler. The parent chapter traces the roles of CANN, BiSheng, and the device binary. [CCE and BiSheng](../03-cce-bisheng-and-kernel-toolchains.md)

## 2. How a block gets its tile

The example fixes the grid at 64 logical blocks and the tile at 8192 elements. `T.Kernel(num_blocks) as bx` provides the current logical block index `bx`. Each block then runs several iterations within the same kernel invocation. Let $`G`$ be the block count, $`Q`$ the number of elements per tile, and $`S`$ the number of iterations per block.

```math
G=64,\qquad Q=8192,\qquad S=\frac{N}{GQ}.
```

Each iteration covers one tile. Between iterations, a block skips $`G-1`$ tiles assigned to the other blocks. The iteration index $`s`$ and block index $`b`$ determine the tile ID and the slice in global memory.

```math
t=sG+b,\qquad \mathrm{begin}=tQ,\qquad \mathrm{end}=\mathrm{begin}+Q,\qquad
b\in\{0,\ldots,G-1\},\quad s\in\{0,\ldots,S-1\}.
```

Consider a small case with $`G=2,Q=4,N=16`$, giving $`S=2`$.

| Execution instance | Step 0 | Step 1 |
|---|---|---|
| Block 0 | Tile 0, elements $`[0,4)`$ | Tile 2, elements $`[8,12)`$ |
| Block 1 | Tile 1, elements $`[4,8)`$ | Tile 3, elements $`[12,16)`$ |

Each step assigns adjacent tiles to adjacent blocks. Each block continues to its next tile. The arrows show **the order of iterations within one block**. Different blocks can progress independently.

```mermaid
flowchart LR
  B0["Block 0"] --> T0["Step 0 · Tile 0<br/>Elements 0 to 3"] --> T2["Step 1 · Tile 2<br/>Elements 8 to 11"]
  B1["Block 1"] --> T1["Step 0 · Tile 1<br/>Elements 4 to 7"] --> T3["Step 1 · Tile 3<br/>Elements 12 to 15"]
```

The official `--no-bench` correctness run uses $`N=2^{20}=1048576`$. That gives 128 tiles and two iterations per block.

| Execution instance | Step 0 | Step 1 |
|---|---|---|
| Block 0 | Tile 0, $`[0,8192)`$ | Tile 64, $`[524288,532480)`$ |
| Block 1 | Tile 1, $`[8192,16384)`$ | Tile 65, $`[532480,540672)`$ |
| Block 63 | Tile 63, $`[516096,524288)`$ | Tile 127, $`[1040384,1048576)`$ |

The mapping covers the entire vector once. For any tile ID, division by $`G`$ gives the step as the quotient and the block as the remainder. The example requires $`N`$ to be a positive multiple of $`GQ=524288`$, so every copy covers a full tile. To handle arbitrary lengths, bound both input and output accesses to global memory and provide masking or padding for invalid lanes.

## 3. How a tile moves from global memory through UB

The diagram follows one iteration of one block. Global memory (GM) holds the full tensors. `T.copy` moves the slice in the source code, and `T.alloc_shared` allocates buffers in the on-chip Unified Buffer (UB) of the vector core, or AIV, in this Ascend dialect. Substitute any valid `begin` to trace an element through the entire path.

```mermaid
flowchart TB
  GA["GM · current A slice<br/>8192 × FP32"] -->|T.copy| A["UB · a<br/>8192 × FP32"]
  GB["GM · current B slice<br/>8192 × FP32"] -->|T.copy| B["UB · b<br/>8192 × FP32"]
  A --> VF["AIV · vector function<br/>SIMT / SIMD elementwise add"]
  B --> VF
  VF --> C["UB · c<br/>8192 × FP32"]
  C -->|T.copy| GC["GM · matching C slice<br/>8192 × FP32"]
```

| Value in the program | Location | Shape or meaning |
|---|---|---|
| `A`, `B`, `C` | GM | Each has shape $`[N]`$ and four bytes per element |
| `begin` | Device program index | Global index of the first element for this step |
| `a`, `b`, `c` | Per-block UB | Each version has shape $`[8192]`$ and takes 32 KiB |
| `i` | Current tile | Corresponds to global index $`\mathrm{begin}+i`$ |

The example marks the loop with `T.Pipelined(..., num_stages=2)` and explicitly requests two versions of each UB buffer with `T.annotate_buffer_versions`. The data for one iteration can go into a separate version while another iteration's results travel from UB to GM. The compiler tracks reads and writes to schedule work that can overlap and insert synchronization before a version is reused. Pipeline startup, drain, and instruction scheduling affect the overlap achieved. [Backend scheduling guide](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#writing-ascend-kernels) · [Movement, compute, and pipelining](../foundations/03-memory-pipeline-and-sync.md)

From the declared buffers, both versions together have the following UB payload. The actual allocation also depends on alignment, compiler-generated temporaries, and architectural reservations.

```math
3\times2\times8192\times4\ \mathrm{B}=196608\ \mathrm{B}=192\ \mathrm{KiB}.
```

The two pipeline stages happen to equal the two iterations from the previous section. The stage count governs buffering and the window for overlapping work. The iteration count depends on the input length. The test at the pinned commit uses $`N=2^{21}`$, running four iterations per block so that it exercises reuse of both buffer versions. [Upstream regression test](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/test_vecadd.py)

## 4. Two ways to compute the same AIV tile

Both modes use the same 64 blocks, slice formula, and copies between GM and UB. The **vector function (VF)**, the region that executes vector work on the AIV, changes between modes.

| | SIMT | Explicit SIMD |
|---|---|---|
| VF declaration | `T.SimtVF(threads=2048)` | `T.SimdVF()` |
| Programming model | Map the elementwise work in `T.Parallel(tile)` onto threads | Use SIMD registers and lane predicates |
| Addition | Each logical index computes one FP32 sum | `T.simd.vld` loads from UB into registers, `vadd` adds across lanes, and `vsts` stores to UB |
| Current tile size | $`8192/2048=4`$ elements per thread on average | $`8192/64=128`$ groups of 64 FP32 elements |

In SIMT, `T.Parallel` describes the iteration space. The TileLang compiler maps the work onto threads. The 2048 threads belong to the VF within one block. Each kernel launch starts 64 such logical blocks.

In explicit SIMD, an Ascend 950 vector register is 256 bytes wide, giving $`256/4=64`$ FP32 lanes. The 32 in `T.simd.pset(32)` is the **element width in bits**. The default pattern is `PAT_ALL`, which activates all 64 lanes for each group in this example. Iteration $`j`$ loads and stores at UB element offset $`64j`$. The outer `T.copy` then writes the full result tile back to GM. [Register width](https://asc.gitcode.com/api/SIMD-API/c_api/defs/type/data_type_definition.html) · [TileLang SIMD API definitions](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/language/simd.py)

## 5. Relate the example to other frontends

| Approach | What you describe | Further reading |
|---|---|---|
| TileLang Ascend | Declare GM slices, UB buffers, copies, and a VF. The default scheduler arranges the pipeline and needed synchronization | [Upstream Ascend dialect guide](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#writing-ascend-kernels) |
| Triton-Ascend | Form a group of addresses from the program ID. Use `tl.load`, elementwise expressions, and `tl.store` to describe a tile for the backend to lower | [Triton vector addition](../triton-ascend/01-program-grid-tile.md) |
| Ascend C | Use `GlobalTensor`, `LocalTensor`, and `DataCopy` to describe memory spaces and copies explicitly. The queue-based version manages `TPipe` and `TQue` | [Ascend C Add project](../ascend-c/02-add-operator-end-to-end.md) |

`tile-ai/tilelang-ascend` also provides an Ascend adapter. Forms such as `T.Kernel(..., is_npu=True)` and `T.alloc_ub` in those docs belong to that dialect and version. Check the repository, branch, and import when reading an example to identify the implementation path. [Adapter repository](https://github.com/tile-ai/tilelang-ascend)

## 6. Run the correctness example and interpret bandwidth

On an Ascend 950 host, follow the pinned guide to install a matching driver, CANN toolkit with `bisheng` and compatible `ld.lld`, PyTorch, and `torch_npu`, then build TileLang with Ascend enabled. Run the upstream example from the **TileLang repository root**. The command and source were checked for this lesson without executing the NPU kernel. [Upstream setup and build](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/tilelang/ascend/README.md#installation) · [Example instructions](https://github.com/tile-ai/tilelang/blob/e5a02f9aab3f2648b2a5b530b904312333f5fa1f/examples/ascend/README.md)

```bash
python examples/ascend/example_vecadd.py --mode all --no-bench
```

The upstream script prints `correctness passed` for each mode that passes `torch.testing.assert_close`. The optional benchmark uses $`N=2^{30}`$. Just the two inputs and one FP32 output have a combined payload of 12 GiB.

The effective bandwidth calculation counts two reads and one write. For a measured device time $`\tau_{\mathrm{ms}}`$ in milliseconds, the script reports decimal GB/s.

```math
\mathrm{bytes}_{\mathrm{logical}}=3N\times4,\qquad
\mathrm{BW}_{\mathrm{effective}}=\frac{3N\times4}{10^6\tau_{\mathrm{ms}}}\ \mathrm{GB/s}.
```

For the correctness example size $`N=2^{20}`$, the payload is 12 MiB. With a hypothetical device time of $`0.1\ \mathrm{ms}`$, the formula gives about $`125.8\ \mathrm{GB/s}`$. The actual time comes from device measurement. Effective bandwidth accounts for the logical tensor sizes. Use profiling to inspect actual HBM traffic and transfers between L2, UB, and registers.

The next lesson applies this block-to-tile mapping to matrix multiplication and traces output tiles, the K reduction, Cube/Vector movement, and JIT launch. [TileLang Ascend 02 · GEMM pipelining and JIT](./02-gemm-pipeline-and-jit.md)
