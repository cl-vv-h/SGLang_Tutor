# 02. CANNBot-DSL: Buffers, Synchronization, and Attention Output Projection

[简体中文](../../../zh/ascend-kernel-infra/cannbot-dsl/02-buffer-sync-and-fused-operators.md) | **English**

The [vector-add lesson](./01-vector-add-from-python-to-ascend-c.md) followed one input tile through GM, UB, and vector registers. Now let one core process several tiles, then have Cube and Vector exchange intermediate results. We use the official buffer example to understand dependencies and then follow a quantized attention output projection.

The operator source is pinned to CANNBot-DSL commit `660c21b996db197e69502af3430996ff13c01614`. We use its Ascend 950PR/950DT path with ND FP8 weights. The official guide and the repository may evolve independently, so use the pinned code for specialization and branch details. [Upstream source](https://gitcode.com/cann/cannbot-dsl/tree/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue) · [Official operator guide](https://cannbot-dsl.gitcode.com/zh/guide/attention-output-projection.html)

## 1. When can the same UB buffer be reused?

Suppose one core copies $`384`$ contiguous FP32 elements. Split the GM input into three tiles of shape $`[128]`$. Each tile passes through UB before it goes to the GM output. A UB slot holds $`128\times4=512`$ bytes. With one slot, copying in tile 1 must wait until the copy-out task for tile 0 finishes reading that UB space.

In the two-slot `RingBuffer` example, `next_write()` and `next_read()` obtain views of the corresponding slots each iteration. The accesses happen in `mem_copy` or compute operations. With one advance of each cursor per iteration, iteration $`t`$ uses slot $`t\bmod 2`$. [Official RingBuffer example](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html)

| Iteration | GM slice, end excluded | UB slot | Required order |
|---|---|---|---|
| 0 | $`[0,128)`$ | 0 | Copy tile 0 in before reading it. |
| 1 | $`[128,256)`$ | 1 | Copy tile 1 in before reading it. |
| 2 | $`[256,384)`$ | 0 | Finish the last read of tile 0 before overwriting slot 0. |

```mermaid
flowchart LR
  W0["Write slot 0<br/>Copy in tile 0"] -->|Read after the write| R0["Read slot 0<br/>Copy out tile 0"]
  R0 -->|Read before overwrite| W2["Write slot 0<br/>Copy in tile 2"]
  W2 --> R2["Read slot 0<br/>Copy out tile 2"]
  W1["Write slot 1<br/>Copy in tile 1"] --> R1["Read slot 1<br/>Copy out tile 1"]
```

The first dependency makes the current tile visible to the consumer. The second protects the previous tile until its consumer finishes. With two consumers of one tile, let both read the view from the same `next_read()` call and wait for both before reusing the slot. A deeper buffer can reduce waits for slot reuse, at a cost of $`512`$ bytes per extra slot here. Actual overlap depends on when the copies and computation are issued. [Buffer reuse and synchronization](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html) · [Pipeline foundations](../foundations/03-memory-pipeline-and-sync.md)

| Where the dependency occurs | How to express it |
|---|---|
| Copy-in, computation, and copy-out use a managed buffer within a kernel | Use `Buffer` or `RingBuffer` tensor views for real accesses. The framework inserts the supported synchronization from those accesses. |
| A vector function accesses overlapping UB regions | Follow the ordering rules of the vector memory APIs involved. |
| Different blocks pass data via GM | Identify which cores publish the data and which cores wait. Managed UB slot ordering covers the dependencies of those buffers. |

[Scope of automatic synchronization](https://cannbot-dsl.gitcode.com/zh/guide/memory-model.html) · [Inter-core synchronization](https://cannbot-dsl.gitcode.com/zh/api/simd/execution/synchronization/system-sync-overview.html)

## 2. What does the real operator compute?

This sample consumes the output $`x`$ **after attention**. It applies inverse RoPE to the last $`64`$ elements in each head, then applies two low-precision projections. There are $`17`$ tokens, $`16`$ heads, and $`512`$ elements in each head. A group holds $`8`$ heads. Each group projects $`4096`$ elements to $`1024`$, and the second projection combines the two groups into $`5120`$ outputs.

Inverse rotation operates on pairs of adjacent elements. For $`(u,v)=(2,3)`$, choosing $`\sin\theta=1,\ \cos\theta=0`$ gives $`(3,-2)`$. This is a quick way to check the sign of the odd element.

```math
(u',v')=(u\cos\theta+v\sin\theta,\ v\cos\theta-u\sin\theta).
```

Each $`32`$ FP8 elements along the reduction axis share an E8M0 scale. A tilde below denotes the **numerical value** recovered using the corresponding scale. The device can apply scales during the low-precision multiply-accumulate. The first projection result is rounded to BF16, then quantized for the second projection.

```math
Y_g=\widetilde A_g\widetilde W_{a,g}^{\mathsf T},
\qquad
U=\mathrm{concat}_{\mathrm{col}}\!\left(
  \mathrm{round}_{\mathrm{BF16}}(Y_0),\
  \mathrm{round}_{\mathrm{BF16}}(Y_1)\right),
\qquad
O=\mathrm{round}_{\mathrm{BF16}}\!\left(\widetilde U\widetilde W_b^{\mathsf T}\right).
```

$`\widetilde A_g`$ comes from quantizing a group's activations after inverse RoPE. $`\widetilde U`$ comes from the second quantization. The weight storage shapes for $`W_{a,g}`$ and $`W_b`$ are $`[1024,4096]`$ and $`[5120,2048]`$. For one token, group 0 supplies the first half of the second projection's input and group 1 supplies the second half. $`\mathrm{concat}_{\mathrm{col}}`$ describes that column layout, which the code constructs by writing into different GM slices.

| Location | Shape | Dtype and layout |
|---|---|---|
| Input `x`, `rope_sin`, `rope_cos` | $`[17,16,512]`$ and two $`[17,64]`$ tables | BF16 activations and FP32 RoPE tables. All heads of a token share its table row. |
| Weights `woa` / `wob` | $`[2,1024,4096]`$ / $`[5120,2048]`$ | ND FP8. Weight scales have shapes $`[2,1024,64,2]`$ and $`[5120,32,2]`$. The last axis stores adjacent scales as pairs. |
| `gm_aq` / `gm_asc` | $`[64,4096]`$ / $`[64,128]`$ | First projection data and scales. Each group reserves $`32`$ rows, starting at rows 0 and 32. |
| `gm_yq` / `gm_ysc` | $`[32,2048]`$ / $`[32,64]`$ | Second projection data and scales. Groups share the row axis and occupy separate column ranges. |
| `gm_out` | $`[17,5120]`$ | Final BF16 output. The public interface returns $`17`$ rows. |

The host allocates the workspaces as `torch.uint8` to carry the FP8 and E8M0 bytes. The device reads the bytes through the corresponding floating-point views. Workspace capacity comes from $`16\lceil17/16\rceil=32`$. Tail processing still uses the actual token count. [Quantization overview](../../ai-infra-basic/Quantization/README.md) · [Pinned workspace specifications](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue.py#L56-L87)

## 3. Where does data move within one launch?

```mermaid
flowchart TB
  X["GM: Attention output and RoPE tables"] --> VA["AIV / UB: Inverse RoPE and MX quantization"]
  VA --> AQ["GM: gm_aq and gm_asc"]
  AQ --> C1["AIC: Group projection, accumulate K in L0C"]
  C1 -->|Fixpipe, split rows| VY["Two AIVs / UB: Round BF16 and quantize"]
  VY --> YQ["GM: gm_yq and gm_ysc"]
  YQ -->|AIC reads after publication| C2["AIC: Across-group projection in L0C"]
  C2 --> OUT["GM: BF16 result"]
```

1. `_rope_run_with_quant_a` reads actual tokens and their sine/cosine rows, rotates the RoPE dimensions, and writes the quantized activations and scales by group to GM.
2. In `_mm1_run_with_quant_y`, Cube reads the relevant group activations and weights from GM into L1, then moves slices into L0A and L0B. One output tile accumulates successive parts of K in L0C, preserving earlier partial sums.
3. With `l0c.partition(dim=0)`, `_quant_y_run_tile` sends half the rows to each AIV's UB. Each AIV rounds its FP32 values to BF16, quantizes them, and writes valid results into `gm_yq` and `gm_ysc`. The first group occupies the first $`1024`$ columns.
4. `_quant_publish_activation` makes the required data available to Cube. `_mm2_run` selects an output row and column tile, accumulates along $`2048`$ elements of K, and writes its valid region to `gm_out`.

[Pinned device code](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_kernel.py)

**A tail tile still has two handoffs.** Suppose a handoff starts at row 0 and the Cube tile has $`32`$ rows, so each AIV receives $`16`$. These illustrative tile sizes make the formula easy to read. Actual tile sizes come from Tiling. With $`17`$ tokens, the two sides write $`16`$ and $`1`$ valid rows. When a tail has at most $`16`$ valid rows under the same split, the second side writes $`0`$ rows yet still participates in the buffer handoff. The code uses the valid row count to bound writes to GM.

```math
r_a=r+a\frac{B_M}{2},
\qquad
v_a=\max\left(0,\min\left(\frac{B_M}{2},T-r_a\right)\right),
\qquad a\in\{0,1\}.
```

Using the actual token count `self.t` and rows per Vector slice `self.quant_y_recv_rows`, the pinned kernel computes that bound as follows. Here `row` is a device-side index measured in token rows.

```python
row += cbd.get_subblock_id() * self.quant_y_recv_rows
valid_rows = max(0, min(self.quant_y_recv_rows, self.t - row))
```

[Pinned Tiling code](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_tiling.py) · [Fixpipe handoff and valid rows](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue_kernel.py#L309-L355)

The fusion saves a round trip from L0C through GM to UB for the **FP32 group projection intermediate**. Writing and reading the valid FP32 elements in $`[17,2048]`$ would move $`2\times17\times2048\times4=278528`$ logical bytes. The implementation still uses GM to pass both sets of quantized activations and scales. Profiler traffic also depends on layout, tiling, and caching. [Official operator guide](https://cannbot-dsl.gitcode.com/zh/guide/attention-output-projection.html)

## 4. How does the kernel connect to PyTorch?

| Time | What happens |
|---|---|
| Import `attn_epilogue.py` | `torch.library.custom_op` registers `cannbotdsl::attn_epilogue` and associates the NPU implementation. |
| Prepare the program | Host reads shapes, dtypes, storage formats, and Cube cores available on the current stream. `_compile` selects Tiling, builds `TensorSpec` objects, and obtains `launch`. |
| Execute | Allocate workspaces and output for the actual token count, then launch with this call's seven input tensors. The cache holds the program and workspace specifications. |
| Trace a graph | `register_fake` describes the same BF16 shape $`[T,5120]`$. Execution calls the registered NPU implementation to produce values. |

For $`T\leq 256`$, the pinned code buckets compile keys in groups of $`16`$ rows. For example, $`17`$ and $`24`$ both enter the capacity-$`32`$ specialization. Groups, layout, dtype, device, and core count also need to match. The program's `cbd.Dim` retains the actual runtime $`T`$, giving outputs of $`[17,5120]`$ and $`[24,5120]`$. For $`T\geq257`$, the code uses a dynamic region with lower bound $`257`$. Its AOT entry point can export programs for chosen specifications in advance. A runtime match still depends on the specifications of the call. [Pinned specs, cache, and registration](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/samples/attention/attn_epilogue/attn_epilogue.py#L30-L192)

The registration belongs to the upstream sample. To identify the implementation used in SGLang, inspect the actual call site and dispatcher entry. See [CCE and BiSheng](../03-cce-bisheng-and-kernel-toolchains.md) and [PyTorch custom operator boundaries](../torch_npu/01-dispatch-aclnn-and-custom-op-boundaries.md) for registration and device loading.

## 5. How to verify on matching hardware

After setting up the [official environment](https://cannbot-dsl.gitcode.com/zh/guide/environment.html), run the two targeted tests from the root of the pinned CANNBot-DSL checkout. The first covers two groups and an ND tail. The second covers one group with NZ weights and exercises graph modes. Their BF16 bit-pattern checks use a reference with the same quantization order.

```bash
python3 -m pytest -q \
  'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng2_nd_tail]' \
  'test/attention/attn_epilogue/test_attn_epilogue.py::test_attn_epilogue[ng1_nz_t16]'
```

If only the tail is wrong, trace the row start, valid row count, and scale destination for both AIVs. If direct calls work and graph mode fails, check the schema, FakeTensor metadata, graph backend, and warmup in that environment. If results are correct but slower than expected, measure compilation and warmed device time separately, then inspect GM workspace traffic and Cube/Vector waits. [Pinned upstream tests](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/test/attention/attn_epilogue/test_attn_epilogue.py#L107-L176) · [Streams and graphs](../torch_npu/02-stream-events-and-graph-capture.md)

The lesson verifies the pinned source and example arithmetic. Run the NPU tests and performance measurements on the target machine.
