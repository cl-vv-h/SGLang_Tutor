# CANNBot-DSL 01 · From Python Vector Add to Ascend C

[简体中文](../../../zh/ascend-kernel-infra/cannbot-dsl/01-vector-add-from-python-to-ascend-c.md) | **English**

Adding two vectors takes one line of math. Implementing that addition on Ascend also requires deciding where the data lives, when to move it, and how to launch the computation. This lesson uses one logical block to process 64 FP32 elements. It traces addresses, shapes, and execution order from the inputs and output to the generated Ascend C source. For the broader toolchain, see [03 · CCE, BiSheng, and Ascend kernel toolchains](../03-cce-bisheng-and-kernel-toolchains.md).

The lesson follows the official SIMD quick start for Ascend 950PR/950DT. The upstream API example is pinned to commit `660c21b996db197e69502af3430996ff13c01614`. The inputs and verification code are specific to this lesson. Running the example requires a supported Linux Ascend environment with compatible driver, firmware, CANN, CANNBot-DSL, PyTorch, and `torch_npu`. The CANNBot-DSL setup guide says that the Toolkit ships the DSL from CANN 9.3.0 onward. A standalone Python package paired with the Toolkit is also an option. [Pinned upstream SIMD example](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/docs/zh/guide/getting-started/add-simd.md) · [Official environment setup](https://cannbot-dsl.gitcode.com/zh/guide/environment.html)

## 1. From the operator equation to tensor specs

Let the two inputs be $`x,y\in\mathbb{R}^{64}`$. The output has the same shape as either input. At position $`i`$, the computation reads only position $`i`$ from both inputs.

```math
z_i=x_i+y_i,\qquad 0\le i\lt 64.
```

| Parameter | Logical shape | dtype | Stride | Location at kernel entry |
| --- | --- | --- | --- | --- |
| `x` | $`[64]`$ | `float32` | $`[1]`$ | Input in GM |
| `y` | $`[64]`$ | `float32` | $`[1]`$ | Input in GM |
| `out` | $`[64]`$ | `float32` | $`[1]`$ | Preallocated output in GM |

GM stands for Global Memory, the device's global memory. All three PyTorch tensors passed to the kernel are on the same NPU. Stride is measured in **elements**. A stride of $`[1]`$ means neighboring elements are next to each other. Each FP32 element takes four bytes, so position $`i`$ has byte offset $`4i`$. The lesson uses contiguous one-dimensional tensors.

## 2. When do the three Python functions run?

| Code | Who executes it | What it does here |
| --- | --- | --- |
| Ordinary Python function `add64` | Python on the CPU | Allocates a device output with `torch.empty_like`, then calls the Host entry point. |
| `@cbd.host` function `launch_add64` | The DSL's Host entry point | Obtains the program matching the argument specs and submits a task using the launch configuration. |
| `@cbd.kernel` function `vec_add64` | The DSL frontend processes the device function and the AI Core executes the generated program | Copies both vectors in, adds them with SIMD, and writes the result back to GM. |

```mermaid
flowchart TD
  P["add64 on the CPU<br/>Allocate out on the NPU"] --> H["Host entry launch_add64<br/>Set launch arguments"]
  H --> S["Submit one logical block to the stream"]
  S --> D["One Vector Core executes vec_add64<br/>Read x and y, write out"]
  D --> C["out.cpu() waits for and copies the result"]
```

In `vec_add64[1](x, y, out)`, `[1]` is the **logical block count**. One Vector Core executes this vector example. The number 64 is the count of FP32 lanes in one vector register. A vector add performs the same operation in each lane. Changing `[1]` to `[2]` submits two logical blocks. Each block needs its own GM offset computed from its block ID, and the final block needs to handle any tail. The kernel receives the output address as an argument. `add64` returns the tensor backed by that output address. [Kernel launch configuration](https://cannbot-dsl.gitcode.com/zh/api/simd/execution/launch.html)

## 3. Follow the data through GM, UB, and registers

UB stands for Unified Buffer, on-chip storage on the Vector Core. `cbd.Buffer` declares one UB allocation for each input and one for the output. The first argument to `cbd.mem_copy(to, from)` is the destination. The framework generates the transfer code based on where the source and destination are stored.

```mermaid
flowchart TD
  GX["GM · x · 64 FP32 elements"] -->|mem_copy| UX["UB · x_ub · 64 FP32 elements"]
  GY["GM · y · 64 FP32 elements"] -->|mem_copy| UY["UB · y_ub · 64 FP32 elements"]
  UX -->|vload| RX["Register x · 64 lanes"]
  UY -->|vload| RY["Register y · 64 lanes"]
  RX --> ADD["vadd · add corresponding lanes"]
  RY --> ADD
  ADD --> RZ["Result register · 64 lanes"]
  RZ -->|vstore| UZ["UB · out_ub · 64 FP32 elements"]
  UZ -->|mem_copy| GZ["GM · out · 64 FP32 elements"]
```

1. **Copy in.** Two `mem_copy` calls move the two GM inputs of shape $`[64]`$ into separate UB regions of shape $`[64]`$. The values and logical indices stay in order.
2. **Load registers.** `vload` reads from the beginning of each UB allocation. `vf(mode="simd")` marks a Vector Function. On Ascend 950PR/950DT, each vector register in this example is 256 bytes, which holds $`256/4=64`$ FP32 lanes.
3. **Compute per lane.** `update_mask(64, elem_bits=32)` enables all 64 FP32 lanes. Its second return value gives the number of elements remaining after this vector width, which is zero here. `vadd` adds corresponding lanes from the two registers and produces a 64-lane result.
4. **Write back.** `vstore(out_ub, 0, result, mask)` writes to the UB output from element offset zero. The last `mem_copy` stores that $`[64]`$ vector in `out` in GM.

Each UB region holds a payload of $`64\times4=256`$ bytes. The three regions hold $`3\times256=768`$ bytes in total. One invocation requests two reads and one write in GM, for 768 bytes of logical traffic. Actual hardware traffic also depends on alignment and caching. Vector computation needs the copy-in to finish, and the copy-out needs the result to be ready in UB. For these `Buffer` allocations, the framework inserts synchronization based on the supported read/write dependencies. Reusing slots for multiple tiles adds further dependencies. [Code generation and synchronization](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) · [02 · Buffer synchronization and fused operators](./02-buffer-sync-and-fused-operators.md)

### A runnable teaching script

Save this script as `add_simd.py`. The CPU prepares inputs for verification, and `vec_add64` computes the addition on the NPU. After copying back, the script compares the entire result to a PyTorch reference value.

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

In a Linux shell with the CANN environment loaded, verify which DSL package Python imports and check that the NPU is available. The first command prints the package version and path, followed by `True` when the NPU is available.

```bash
python -c 'import cannbotdsl as cbd, torch, torch_npu; print(cbd.__version__, cbd.__file__, torch.npu.is_available())'
python add_simd.py
```

The inputs are $`x_i=i`$ and $`y_i=2i+5`$, giving $`z_i=3i+5`$. At index 3, for example, the inputs are 3 and 11, and the output is 14. The final index is 63 and its output is 194. Every integer involved is exactly representable in FP32, so the example compares results with zero tolerance. It should print the following values.

```text
[5.0, 8.0, 11.0, 14.0] 194.0
```

## 4. How the framework gets a program before launch

When `launch_add64(x, y, out)` receives the three arguments, the framework can match an existing program using their shape, dtype, stride, and storage format. Under the default policy it checks for matching precompiled artifacts first, then the compile cache. A miss in both triggers backend compilation. A second input with different values can reuse the program for the same specs. Compile settings and the target device also affect matching. [Compilation and execution overview](https://cannbot-dsl.gitcode.com/zh/guide/compilation-model.html) · [Compilation reuse](https://cannbot-dsl.gitcode.com/zh/guide/compilation-cache.html)

```mermaid
flowchart TD
  A["Host entry receives argument specs"] --> B{"Matching precompiled or cached artifact?"}
  B -->|Yes| E["Submit this device task"]
  B -->|No, use online compilation| C["Python DSL to IR<br/>Analyze layouts, copies, and dependencies"]
  C --> S["Generate Ascend C source"]
  S --> D["BiSheng compiles the device program"]
  D --> E
  E --> R["AI Core reads this input and writes the result"]
```

You can also request a program by spec and keep it for repeated calls in one process. In the snippet, `x`, `y`, and `out` are NPU tensors matching the example above.

```python
spec = cbd.TensorSpec((64,), cbd.dtypes.float32)
program = cbd.compile(launch_add64, spec, spec, spec)
program(x, y, out)
```

The three specs describe the two inputs and the output in argument order. `TensorSpec` describes a data contract and carries no tensor allocation or input values. Keep the `program` returned by `cbd.compile` and invoke it with actual tensors each time. Supporting length 128 also requires additional vector segments or blocks. The fixed `64` determines the UB allocations and lane mask, so changing the input shape alone leaves the kernel's work unchanged. [TensorSpec](https://cannbot-dsl.gitcode.com/zh/api/compilation/host/specs/tensor_spec.html) · [Online compilation and invocation](https://cannbot-dsl.gitcode.com/zh/guide/jit-compilation.html)

## 5. Match the DSL to generated Ascend C

Run these commands in the script's directory. Use a separate directory for the generated source and related diagnostics.

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/add-dump"
python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

If the run reused a device artifact and `kernel.asc` is missing, bypass prebuilt artifacts and compile caches using the settings supported by the pinned version. These settings apply to this one command. Enable source dumping before the new program is generated. [Source dump configuration](https://gitcode.com/cann/cannbot-dsl/blob/660c21b996db197e69502af3430996ff13c01614/docs/zh/guide/appendix/env_vars/CANNBOTDSL_DUMP_ASCENDC.md)

```bash
CANNBOTDSL_BINARY_MODE=off CANNBOTDSL_CACHE_MEM_DISABLE=1 \
    CANNBOTDSL_CACHE_DISK_DISABLE=1 python add_simd.py
find "$CANNBOTDSL_DUMP_DIR/asc" -name kernel.asc
```

Open the generated `kernel.asc` for this run and find `asc_add` and the instructions that feed it in the same Vector Function. This table uses the names in the upstream example. Generated register numbers and wrapper names vary with version and configuration.

| DSL operation | What to find in the official `kernel.asc` example | Where the value goes |
| --- | --- | --- |
| `vload(x_ub)` and `vload(y_ub)` | Two `asc_loadalign` calls | The two UB inputs are read into registers. |
| `vadd(x_reg, y_reg, mask=valid)` | `asc_add` with two source registers and a mask | Corresponding lanes are read and the result goes to a register. |
| `vstore(out_ub, 0, z_reg, valid)` | `asc_storealign` reading the register just written | The result moves from the register to the UB output. |
| GM/UB transfers and their waits | The outer kernel that invokes the Vector Function | Track the GM input arguments into UB, then follow the result back to the global output. |

The `kernel.asc` file contains the Ascend C text generated by the DSL. BiSheng then compiles the device binary that the runtime launches. Diagnostic dumps affect the cache path and add overhead. Turn them off and warm up again when taking performance measurements. This script also prepares inputs on the CPU and reads the output back. Measure device execution separately from those steps when timing the kernel. [Official source dump and code mapping](https://cannbot-dsl.gitcode.com/zh/guide/code-generation.html) · [Compile option reference](https://cannbot-dsl.gitcode.com/zh/guide/compiler-options.html)
