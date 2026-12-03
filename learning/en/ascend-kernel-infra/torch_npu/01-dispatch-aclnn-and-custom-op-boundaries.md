# torch_npu 01: Dispatcher, ACLNN & Custom Op Boundaries

## Three Dispatch Paths

```text
Standard torch operator → PyTorch dispatcher → torch_npu implementation
                                                 → CANN operator API, e.g. ACLNN
Registered extension op → PyTorch dispatcher → extension's host implementation
                                                 → ACLNN or a device kernel launch
```

## When Each Path is Used

| Path | When | Example |
|---|---|---|
| ACLNN | Standard neural network ops with NPU-optimized impl | MatMul, Conv2D, LayerNorm, Softmax |
| ACLOP | Host code using the legacy operator execution API | An op implementation that explicitly calls `aclopExecute` |
| Custom Op | A package exposes an operator through PyTorch registration | `torch.ops.npu.apply_token_bitmask` from `sgl-kernel-npu` |

## Dispatch Decision in torch_npu

The dispatcher uses the operator name and dispatch keys to select a registered implementation. Follow that implementation to see which CANN API it calls or how it launches a device kernel. An implementation can choose a fallback according to its own version and input checks.

## Registration Points

In the pinned `sgl-kernel-npu` example, `TORCH_LIBRARY_FRAGMENT(npu, m)` defines schemas and `TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)` binds NPU implementations. Read the host function bound by `m.impl` to learn whether it calls a CANN operator API or launches a kernel directly. [Pinned registration code](https://github.com/sgl-project/sgl-kernel-npu/blob/b2378ee05769cf7df209ffc5e1b669728f435a7e/csrc/pytorch_extensions.cpp#L22-L235)

## Tracing the Provider of `torch.ops.custom.npu_mla_prolog_v3`

`torch.ops.custom.npu_mla_prolog_v3` names `custom::npu_mla_prolog_v3` in the dispatcher. The extension author chooses the `custom` namespace. An imported Python module can register an operator with `torch.library`, and a loaded native extension can run C++ registration code. Look for the registration of the schema and the binding of the NPU implementation separately. [PyTorch custom operator registration](https://docs.pytorch.org/docs/stable/library.html)

In this repository's pinned snapshot `e649009`, SGLang's `forward_mlaprolog()` prepares projection weights, RoPE inputs, caches and `cache_index`, then calls the operator. `forward()` checks for the ModelSlim W8A8 path before considering the MLA prolog path. `init_npu_backend()` imports `sgl_kernel_npu` and `torch_npu`. The snapshot contains the call site, and its source has no matching schema or implementation registration. Inspect the packages loaded in the deployment to confirm the provider. [Pinned call and branch](https://github.com/cl-vv-h/SGLang_Tutor/blob/e64900929c04a58a0e7fb9ecf038e978f18c88d9/python/sglang/srt/hardware_backend/npu/attention/mla_preprocess.py#L431-L493) · [NPU initialization](https://github.com/cl-vv-h/SGLang_Tutor/blob/e64900929c04a58a0e7fb9ecf038e978f18c88d9/python/sglang/srt/hardware_backend/npu/utils.py#L93-L109)

In the pinned upstream SGLang revision `9258058`, the same function calls the public API `torch_npu.npu_mla_prolog_v3(...)`. The final name is the same in both revisions. Use the complete entry point from the revision you are running when tracing the provider. [Upstream call](https://github.com/sgl-project/sglang/blob/92580581da6fc8542a997a00c1a8b71b03497680/python/sglang/srt/hardware_backend/npu/attention/mla_preprocess.py#L579-L583) · [TorchNPU API documentation](https://gitcode.com/Ascend/op-plugin/blob/7.3.0/docs/context/%EF%BC%88beta%EF%BC%89torch_npu-npu_mla_prolog_v3.md)

In a diagnostic process in the same image, follow the worker's actual initialization order and run this probe before and after each known import or extension load. It reads the registration state of the current process without allocating NPU tensors or invoking the operator. The `torch._C` lookups are private diagnostic interfaces, checked here against PyTorch 2.8. An empty string requests the overload with no suffix. For a named overload, use its actual name. [PyTorch 2.8 lookup implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/utils/python_dispatch.cpp#L507-L533)

```python
import torch

name = "custom::npu_mla_prolog_v3"
try:
    handle = torch._C._dispatch_find_schema_or_throw(name, "")
except RuntimeError as exc:
    print(f"Schema lookup failed: {exc}")
else:
    print(handle.schema())
    print(torch._C._dispatch_dump_table(name))
```

| Observation | What to check next |
|---|---|
| The import or `torch.ops.load_library()` itself reports `lib*.so: cannot open shared object file` or `undefined symbol`. | Check the extension's native dependencies and ABI. `LD_LIBRARY_PATH` affects how the process locates shared libraries. |
| Initialization succeeds, and the schema lookup fails. | Follow the image's entry point and the package's `__init__.py` to find the load action. Look for a declaration in `TORCH_LIBRARY`, `TORCH_LIBRARY_FRAGMENT`, or `torch.library`. |
| The schema exists, and the call reports that the NPU backend is unsupported. | Inspect the NPU/`PrivateUse1` dispatch entry. Distinguish an operator-specific implementation, an applicable composite registration, and a generic fallback. A successful schema lookup confirms the declaration. |
| The call reaches the host implementation, which then reports a missing `aclnn...` symbol, operator package or device program. | Follow the host wrapper into the path it actually invokes. For a CANN custom operator package, check the relevant settings such as `ASCEND_CUSTOM_OPP_PATH`. That variable governs CANN artifact discovery. PyTorch schemas come from registration code run inside the process. |

When a schema or implementation appears after an import, the import may have loaded another extension indirectly. Use the registration locations in the dispatch table and the package's dependency chain to trace the trigger back to its provider. [CANN custom operator package discovery](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/maintenref/envvar/envref_07_0147.html)

See [CCE, BiSheng, and Ascend Kernel Toolchains](../03-cce-bisheng-and-kernel-toolchains.md) for how device code becomes a loadable binary.

Every asynchronous ACLNN or custom launch also needs a correct execution sequence and storage lifetime. Continue with [torch_npu 02: Streams, Events, Asynchronous Lifetimes, and Graph Capture](./02-stream-events-and-graph-capture.md) for `getCurrentNPUStream()`, `aclrtStream`, `record_stream`, cross-Stream Events, and the distinction from NPUGraph.
