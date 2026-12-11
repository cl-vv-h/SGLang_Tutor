# Ascend Kernel Infra Learning Roadmap

## Main Thread

```mermaid
flowchart LR
  A["Software Stack<br/>Relationships"] --> B["CANN Full Stack<br/>& Boundaries"]
  B --> C["Kernel / SPMD<br/>Basics"]
  C --> D["Ascend Hardware<br/>& Memory"]
  D --> E["Data Movement /<br/>Sync / Pipeline"]
  E --> F["Triton-Ascend<br/>01-04"]
  E --> G["Ascend C<br/>01-04"]
  E --> TL["TileLang Ascend<br/>01-02"]
  E --> CBD["CANNBot-DSL<br/>01-02"]
  F --> H["torch_npu / ACLNN<br/>Boundaries"]
  G --> H
  TL --> H
  CBD --> H
  H --> I["sgl-kernel-npu<br/>Real Source"]
  I --> J["Technology Selection<br/>+ Performance Loop"]
```

## Prerequisites

| Topic | Required? | Best Resource |
|---|---|---|
| Python + PyTorch basics | ✅ Required | PyTorch official tutorials |
| LLM inference concepts | ✅ Required | `ai-infra-basic/` in this repo |
| SGLang architecture | ✅ Required | `sglang-source-reading/` in this repo |
| CUDA/Triton experience | Helpful but not required | — |
| Ascend C experience | Not required | This track teaches from scratch |

## Learning Phases

### Phase 1: Orientation (3 files)
- 01-stack-and-relationships.md
- 02-cann-stack-and-boundaries.md
- [03-cce-bisheng-and-kernel-toolchains.md](./03-cce-bisheng-and-kernel-toolchains.md)

### Phase 2: Hardware Foundations (3 files)
- foundations/01-kernel-first-principles.md
- foundations/02-ascend-hardware.md
- foundations/03-memory-pipeline-and-sync.md

### Phase 3: Triton-Ascend (5 files)
- triton-ascend/01 through 05

### Phase 4: Ascend C (4 files)
- ascend-c/01 through 04

### Parallel kernel tracks (4 files)

Both tracks follow Orientation 03 and the three hardware foundations.

- TileLang Ascend · [Vector addition and the tile model](./tilelang-ascend/01-vector-add-and-tile-model.md) → [GEMM, pipelining, and JIT](./tilelang-ascend/02-gemm-pipeline-and-jit.md)
- CANNBot-DSL · [Vector addition and generated Ascend C](./cannbot-dsl/01-vector-add-from-python-to-ascend-c.md) → [Buffers, synchronization, and attention output projection](./cannbot-dsl/02-buffer-sync-and-fused-operators.md)

### Phase 5: Integration Point
- torch_npu/01-dispatch-aclnn-and-custom-op-boundaries.md

### Phase 6: Production Source (7 files)
- sgl-kernel-npu/01 through 08

### Phase 7: Reference (3 files)
- reference/code-reading-and-types.md
- reference/technology-comparison.md
- reference/glossary.md

## Estimated Time

| Phase | Files | Estimated Time |
|---|---|---|
| Orientation | 3 | 3-6 hours |
| Foundations | 3 | 4-8 hours |
| Triton-Ascend | 5 | 8-16 hours |
| Ascend C | 4 | 8-16 hours |
| TileLang Ascend and CANNBot-DSL | 4 | 8-16 hours |
| Integration | 1 | 2-4 hours |
| Production Source | 7 | 14-28 hours |
| Reference | 3 | Ongoing |
| **Total** | **30** | **~45-95 hours** |
