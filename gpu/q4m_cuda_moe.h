// q4m_cuda_moe.h: C API of the GPU expert executor (libq4m_cuda_moe.so). The engine dlopens it (see qwen4_moe_gpu.hpp, patch 0003).
// Everything crosses as plain host memory, exactly like vnni::eval_host_moe_* (the "seam", docs/02).
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4m_gpu_layer {
    int type_gate, type_up, type_down;                  // ggml_type of the three expert matrices (IQ1_M..IQ3_S); <0 = unsupported layer
    const uint8_t *gate, *up, *down;                    // 256 experts contiguous, ggml row-major (blobs of model.q4nx, mmapped)
    size_t gate_exp_bytes, up_exp_bytes, down_exp_bytes; // bytes of ONE expert in each matrix
    // shared expert (Q8_0 matrices in the engine's 32x256 tile layout, see repack_q80); null = keep the shared expert on the NPU
    const uint8_t *sh_gate, *sh_up, *sh_down;           // sh_gate/sh_up: N=512 rows x K=2048;  sh_down: N=2048 rows x K=512
} q4m_gpu_layer;

// n_layers descriptors; cache_bytes = VRAM budget for resident experts (decode cache). Returns 1 on success.
int q4m_gpu_init(int n_layers, const q4m_gpu_layer* layers, size_t cache_bytes);

// Prefill / batch: routed[T][D] = sum_k topw * expert_top(x) for all T tokens. Streams the layer's 256 experts to VRAM (double-buffered,
// next layer uploaded while this one computes). Returns 1 when done, 0 = not handled (caller uses the CPU path).
int q4m_gpu_batch(int il, const float* x, int T, const int* top, const float* topw, float* routed);

// Single token: experts already resident in VRAM run on the GPU, the rest are left for the CPU.
// top[8]/topw[8] are REORDERED IN PLACE: the n_cpu experts the CPU must compute come first, the GPU ones last.
// shared != 0: the GPU graph also computes sgate * sharedExpert(x) (layer must have has_shared) and ALWAYS runs (returns 1).
// Returns 1 when a GPU part was launched (call q4m_gpu_token_end with *handle), 0 = everything on the CPU (n_cpu = 8).
// Misses are promoted into the VRAM cache in the background (LRU).
int q4m_gpu_token_begin(int il, const float* x, float sgate, int shared, int* top, float* topw, int* n_cpu, void** handle);
int q4m_gpu_has_shared(int il);
// Waits for the GPU part and ADDS it to out[D].
void q4m_gpu_token_end(void* handle, float* out);

// Dense Q8_0 GEMVs (T=1, engine tile layout) on the GPU: y[N_total] = [W_part0; W_part1; ...] x[K]. Parts are stacked along rows.
// Returns 1 on success (VRAM allocated, weights repacked to ggml Q8_0 and uploaded).
int q4m_gpu_dense_add(int id, int n_parts, const uint8_t* const* tiles, const int* rows, int K);
// hyper-connection mixer: y[Nu] = Wup . silu(scale * (Wdown . x[Kd])), both Q8_0 tiles; callable through q4m_gpu_dense(id, x, y) like a plain dense product
int q4m_gpu_dense2_add(int id, const uint8_t* tdown, int Nd, int Kd, const uint8_t* tup, int Nu, int Ku, float scale);
int q4m_gpu_dense_ready(int id);
void q4m_gpu_dense(int id, const float* x, float* y);   // blocking

// GDN (gated delta net) decode layer entirely on the GPU, state resident in VRAM (E6). Needs the dense products id_in (qkv,z,alpha,beta) and id_out registered.
int q4m_gpu_gdn_add(int il, int id_in, int id_out, const uint16_t* conv_bf16, const float* ssm_a, const float* dt_bias, const uint16_t* norm_bf16);
int q4m_gpu_gdn_ready(int il);
int q4m_gpu_gdn_step(int il, int64_t pos, float* host_state, float* host_ring, const float* x, float* out);   // 1 = done on GPU, 0 = host must run the layer
void q4m_gpu_gdn_flush(int il, float* host_state, float* host_ring, int invalidate);   // GPU state -> host copies (if newer); invalidate: drop the GPU copy

// Frees EVERYTHING (VRAM, pinned memory, streams, threads) so the model can be unloaded and the GPU is really free again;
// q4m_gpu_init may be called again later. The engine calls this from its destructor, before its weight mmap goes away.
void q4m_gpu_shutdown(void);

void q4m_gpu_stats(void);   // prints counters to stderr

#ifdef __cplusplus
}
#endif
