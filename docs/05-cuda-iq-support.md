# 05 CUDA support for the expert formats

Expert tensors in `qwen4-lowmem` are ggml IQ blocks (`MoeWeightFmt`: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
Package average 3.25 bpw ("per-tensor mix of IQ1_M to IQ3_S", from ISTA-DASLab GSQ-RCO IQ3_XXS GGUF).

## ggml-cuda coverage (checked against ggml master source 2026-12-21)
| type | MMVQ (decode, few tokens, mul_mat_id) | MMQ (batched prefill) | note |
|---|---|---|---|
| IQ1_S | yes | yes | |
| IQ1_M | yes | **no** (not in `ggml_cuda_should_use_mmq` list) | batched falls back to dequant + cuBLAS; works, slower |
| IQ2_XXS / IQ2_XS / IQ2_S | yes | yes | |
| IQ3_XXS / IQ3_S | yes | yes | on Turing+ MMVQ with ncols_dst==1 is marked "slow" for these two (they prefer other path) |
Dedicated MoE kernel `mul_mat_vec_q_moe` exists for small batches (Ada always uses MMVQ for MUL_MAT_ID up to MMVQ_MAX_BATCH_SIZE).

## Block-size equality (FLM code vs ggml)
FLM `qwen4_moe_iq_vnni.hpp` bytes per 256 weights: IQ1_S 50, IQ1_M 56, IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, IQ3_S 110
= the ggml `block_iq*` sizes.

## Layout VERIFIED from the real file header (2026-12-21, `scripts/q4nx_inspect.py`, header only)
Each routed-expert matrix is ONE flat U8 blob per layer (name `model.layer.<i>.mlp.{gate,up,down}_exps_proj.<fmt>`).
Byte counts match exactly `256 experts x rows x (cols/256) x block_bytes`, i.e. plain ggml row-major, experts contiguous:
- L0 gate iq2_xxs: 69,206,016 = 256 x 512 x 8 x 66  OK
- L0 down iq3_s : 115,343,360 = 256 x 2048 x 2 x 110 OK
- L1 gate iq1_m : 58,720,256 = 256 x 512 x 8 x 56  OK
=> expert stride = rows x blocks x block_bytes; a slice of the mmap can be uploaded to VRAM as-is and fed to ggml-cuda
(`mul_mat_id`-style) with no repacking. Format is MIXED per layer and per matrix (see 01/measurements/q4nx-qwen4-lowmem-header.md):
we need all six of IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (IQ1_S unused here).

## Activation side
FLM host kernels quantize x to Q8_K for IQ types; CUDA MMQ/MMVQ quantizes to Q8_1. Tiny numeric difference expected;
validate with logit/top-1 agreement, not bit equality.
