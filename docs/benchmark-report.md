# Hardware Acceleration Benchmark Report

**Date**: 2026-06-06
**Hardware**: Apple M4 (10-core, arm64), 16GB RAM, Metal 4
**Model**: all-mpnet-base-v2 (768-dim)
**Branch**: `feat/hw-accelerated-inference`

---

## 1. Math Functions: Scalar vs SIMD (NEON)

| Function | Scalar (us) | SIMD (us) | Speedup |
|----------|------------|-----------|---------|
| mean_pooling (bs=8, seq=32, dim=768) | 1,289 | 2,455 | **0.53x** (regression) |
| l2_normalize (bs=8, dim=768) | 97 | 93 | 1.04x |

**Verdict**: `mean_pooling` SIMD is a **regression** — 2x slower. LLVM autovectorizes the scalar loop better than our hand-written NEON. The per-element zip/add pattern maps directly to SIMD in the scalar code. Our NEON code does redundant load/store pairs that the compiler avoids. `l2_normalize` SIMD is marginally faster (4%) but not worth the complexity.

**Recommendation**: Remove NEON `mean_pooling_neon`. Keep `l2_normalize_neon` optional. Scalar code is autovectorized by LLVM and faster.

---

## 2. Model Inference: CPU EP vs CoreML EP

| Config | CPU EP (us) | CoreML EP (us) | Ratio |
|--------|------------|---------------|-------|
| Single text (9 tokens) | 14,312 | 25,695 | **0.56x** |
| E2E batch=1 | 15,732 | 22,228 | 0.71x |
| E2E batch=10 | 44,059 | 83,028 | 0.53x |
| E2E batch=50 | 166,554 | 356,533 | 0.47x |

**Verdict**: CoreML EP is **consistently ~2x slower** than CPU EP across all batch sizes.

**Root cause**: The ONNX model has dynamic axes (`batch_size`, `sequence_length`). CoreML MLProgram requires bounded dimensions. ORT logs show 60+ errors:
```
token_type_ids has unbounded dimension which is not supported
_encoder_Expand_output_0 has unbounded dimension which is not supported
...
```

CoreML falls back to CPU for every node, but with additional compilation overhead and data marshaling. The CPU EP runs the model directly on CPU with no overhead.

**Recommendation**: CoreML EP is not usable with the current dynamic-axis model. Two options:
1. Export model with fixed dimensions (`export_model.py --max-batch 32 --max-seq-len 128`) and re-test
2. Keep CoreML EP disabled by default, gate it behind a feature flag for future use

---

## 3. Summary

| Optimization | Status | Speedup | Action |
|-------------|--------|---------|--------|
| CoreML EP (GPU+ANE) | Not functioning | 0.5x (slower) | Gate behind feature flag; fix ONNX export with bounded dims |
| mean_pooling NEON | Regression | 0.53x (slower) | Remove, scalar is autovectorized |
| l2_normalize NEON | Marginal | 1.04x | Keep optional |

**Net result**: No observed speedup from any hardware optimization. The CPU EP with LLVM autovectorization is the current optimal configuration for this model on M4.

**Future work**: Re-export ONNX with maximum dimension bounds and re-test CoreML EP. For FP16 inference (potential 2x speedup), export model with `torch.float16` and test with CoreML `with_low_precision_accumulation_on_gpu(true)`.
