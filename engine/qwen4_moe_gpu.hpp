// qwen4_moe_gpu.hpp (npu-gpu-lab, patch 0003): optional GPU executor for the routed experts, loaded with dlopen.
// Off unless Q4M_GPU_LIB=<path to libq4m_cuda_moe.so> is set; any failure falls back to the CPU path silently (one stderr line).
// Env: Q4M_GPU_CACHE_MB (decode cache VRAM, default 4500), Q4M_GPU_BATCH_MIN, Q4M_GPU_PROMOTE, Q4M_GPU_VERBOSE (see q4m_cuda_moe.cpp).
#pragma once
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include "q4m_cuda_moe.h"
#include "qwen4_moe_host.hpp"

namespace q4m_gpu {
using namespace q4m;
struct api {
    int (*init)(int, const q4m_gpu_layer*, size_t);
    int (*batch)(int, const float*, int, const int*, const float*, float*);
    int (*tbegin)(int, const float*, float, int, int*, float*, int*, void**);
    int (*has_shared)(int);
    int (*dense_add)(int, int, const uint8_t* const*, const int*, int);
    int (*dense2_add)(int, const uint8_t*, int, int, const uint8_t*, int, int, float);
    int (*dense_ready)(int);
    void (*dense)(int, const float*, float*);
    void (*tend)(void*, float*);
    void (*stats)(void);
    void (*shutdown)(void);
    // E6: GDN decode layer fully on the GPU (optional symbols)
    int (*gdn_add)(int, int, int, const uint16_t*, const float*, const float*, const uint16_t*);
    int (*gdn_ready)(int);
    int (*gdn_step)(int, int64_t, float*, float*, const float*, float*);
    void (*gdn_flush)(int, float*, float*, int);
};
inline int& gpu_state() { static int st = 0; return st; }       // 0 untried, 1 on, -1 off
inline bool& dense_done() { static bool d = false; return d; }
inline int ggml_type_of(vnni::MoeWeightFmt f) {
    switch (f) {   // ggml_type ids, see qwen4_moe_iq_vnni.hpp
        case vnni::MoeWeightFmt::IQ1_S: return 19;  case vnni::MoeWeightFmt::IQ1_M: return 29;
        case vnni::MoeWeightFmt::IQ2_XXS: return 16; case vnni::MoeWeightFmt::IQ2_XS: return 17; case vnni::MoeWeightFmt::IQ2_S: return 22;
        case vnni::MoeWeightFmt::IQ3_XXS: return 18; case vnni::MoeWeightFmt::IQ3_S: return 21;
        default: return -1;
    }
}
// E6: Q4M_GPU_GDN=1 runs the decode token of every GDN layer on the GPU (state in VRAM); needs the dense products (Q4M_GPU_DENSE, default on)
inline bool gdn_on() { static const bool v = [] { const char* e = std::getenv("Q4M_GPU_GDN"); return e && std::atoi(e) != 0; }(); return v; }
inline bool* gdn_tried() { static bool t[NL] = {}; return t; }
inline bool dense_on() { const char* e = std::getenv("Q4M_GPU_DENSE"); return !e || std::atoi(e) != 0; }
// returns the api when the GPU executor is on and initialised for these layers (layers = &weights.layer[0]), else nullptr
inline api* enabled(const layer_weights* layers) {
    static api A{}; int& state = gpu_state();
    if (state == 0) {
        state = -1;
        const char* lib = std::getenv("Q4M_GPU_LIB");
        if (lib && *lib) {
            void* h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
            if (!h) std::fprintf(stderr, "q4m_gpu: dlopen failed: %s\n", dlerror());
            else {
                A.init = (int (*)(int, const q4m_gpu_layer*, size_t))dlsym(h, "q4m_gpu_init");
                A.batch = (int (*)(int, const float*, int, const int*, const float*, float*))dlsym(h, "q4m_gpu_batch");
                A.tbegin = (int (*)(int, const float*, float, int, int*, float*, int*, void**))dlsym(h, "q4m_gpu_token_begin");
                A.has_shared = (int (*)(int))dlsym(h, "q4m_gpu_has_shared");
                A.dense_add = (int (*)(int, int, const uint8_t* const*, const int*, int))dlsym(h, "q4m_gpu_dense_add");
                A.dense2_add = (int (*)(int, const uint8_t*, int, int, const uint8_t*, int, int, float))dlsym(h, "q4m_gpu_dense2_add");
                A.dense_ready = (int (*)(int))dlsym(h, "q4m_gpu_dense_ready");
                A.dense = (void (*)(int, const float*, float*))dlsym(h, "q4m_gpu_dense");
                A.tend = (void (*)(void*, float*))dlsym(h, "q4m_gpu_token_end");
                A.stats = (void (*)(void))dlsym(h, "q4m_gpu_stats");
                A.shutdown = (void (*)(void))dlsym(h, "q4m_gpu_shutdown");
                A.gdn_add = (int (*)(int, int, int, const uint16_t*, const float*, const float*, const uint16_t*))dlsym(h, "q4m_gpu_gdn_add");
                A.gdn_ready = (int (*)(int))dlsym(h, "q4m_gpu_gdn_ready");
                A.gdn_step = (int (*)(int, int64_t, float*, float*, const float*, float*))dlsym(h, "q4m_gpu_gdn_step");
                A.gdn_flush = (void (*)(int, float*, float*, int))dlsym(h, "q4m_gpu_gdn_flush");
                if (A.init && A.batch && A.tbegin && A.tend && A.has_shared && A.dense_add && A.dense2_add && A.dense_ready && A.dense) {
                    q4m_gpu_layer d[NL];
                    for (int i = 0; i < NL; i++) {
                        const auto& m = layers[i].host_moe;
                        const bool ok = m.valid() && ggml_type_of(m.gate_fmt) >= 0 && ggml_type_of(m.up_fmt) >= 0 && ggml_type_of(m.down_fmt) >= 0;
                        d[i] = {ok ? ggml_type_of(m.gate_fmt) : -1, ok ? ggml_type_of(m.up_fmt) : -1, ok ? ggml_type_of(m.down_fmt) : -1,
                                m.gate_raw, m.up_raw, m.down_raw, m.gate_exp_bytes, m.up_exp_bytes, m.dn_exp_bytes,
                                ok ? layers[i].sh_gate.data : nullptr, ok ? layers[i].sh_up.data : nullptr, ok ? layers[i].sh_down.data : nullptr};
                    }
                    const size_t mb = std::getenv("Q4M_GPU_CACHE_MB") ? (size_t)std::atoll(std::getenv("Q4M_GPU_CACHE_MB")) : (dense_on() ? 3000 : 4500);
                    if (A.init(NL, d, mb << 20)) state = 1;
                } else std::fprintf(stderr, "q4m_gpu: missing symbols in %s\n", lib);
            }
        }
    }
    return state == 1 ? &A : nullptr;
}
inline int batch_min() { static int v = std::getenv("Q4M_GPU_BATCH_MIN") ? std::atoi(std::getenv("Q4M_GPU_BATCH_MIN")) : 128; return v; }


inline int hc_id(int il, int mixer) { return 2 * NL + 1 + il * 3 + mixer; }   // il == NL, mixer == 2: the head mixer
// register the dense Q8_0 products (in_proj / out_proj of every layer, lm_head) on the GPU once; ids: in_proj il, out_proj 40 + il, lm_head 80
inline void ensure_dense(api* A, const weights* w) {
    bool& done = dense_done();
    if (done || !A) return;
    done = true;
    if (!dense_on()) return;
    int ok = 0, n = 0;
    for (int il = 0; il < NL; il++) {
        const layer_weights& L = w->layer[il];
        if (!L.host_moe.valid()) continue;
        n += 2;
        if (is_attn(il)) {
            const uint8_t* t[3] = {L.q.data, L.k.data, L.v.data}; const int r[3] = {L.q.N, L.k.N, L.v.N};
            ok += A->dense_add(il, 3, t, r, D);
            const uint8_t* to[1] = {L.o.data}; const int ro[1] = {L.o.N};
            ok += A->dense_add(NL + il, 1, to, ro, L.o.K);
        } else {
            const uint8_t* t[4] = {L.qkv.data, L.z.data, L.alpha.data, L.beta.data}; const int r[4] = {L.qkv.N, L.z.N, L.alpha.N, L.beta.N};
            ok += A->dense_add(il, 4, t, r, D);
            const uint8_t* to[1] = {L.ssm_out.data}; const int ro[1] = {L.ssm_out.N};
            ok += A->dense_add(NL + il, 1, to, ro, L.ssm_out.K);
        }
    }
    if (!std::getenv("Q4M_GPU_HC") || std::atoi(std::getenv("Q4M_GPU_HC")) != 0) {   // hyper-connection mixers (default on; Q4M_GPU_HC=0 keeps them on the NPU)
        for (int il = 0; il < NL; il++) {
            const layer_weights& L = w->layer[il];
            if (!L.host_moe.valid()) continue;
            n += 2;
            ok += A->dense2_add(hc_id(il, 0), L.hc_attn.down.data, L.hc_attn.down.N, L.hc_attn.down.K, L.hc_attn.up.data, L.hc_attn.up.N, L.hc_attn.up.K, 1.0f / HC);
            ok += A->dense2_add(hc_id(il, 1), L.hc_ffn.down.data, L.hc_ffn.down.N, L.hc_ffn.down.K, L.hc_ffn.up.data, L.hc_ffn.up.N, L.hc_ffn.up.K, 1.0f / HC);
        }
        n++;
        ok += A->dense2_add(hc_id(NL, 2), w->hc_head.down.data, w->hc_head.down.N, w->hc_head.down.K, w->hc_head.up.data, w->hc_head.up.N, w->hc_head.up.K, 1.0f / HC);
    }
    const uint8_t* tl[1] = {w->lm_head.data}; const int rl[1] = {w->lm_head.N};
    ok += A->dense_add(2 * NL, 1, tl, rl, w->lm_head.K); n++;
    std::fprintf(stderr, "q4m_gpu: dense products on the GPU: %d of %d registered\n", ok, n);
}

// routed[T][D] for the host-MoE layer il: GPU when enabled (T==1: resident experts on GPU + rest on CPU; T>=batch_min: whole layer streamed), else CPU.
inline void moe_routed(int il, const layer_weights* layers, float* routed, const float* x, const int* top, const float* topw, int T) {
    const auto& hm = layers[il].host_moe;
    api* A = enabled(layers);
    if (A && T == 1) {
        int t[TOPK]; float w[TOPK]; for (int k = 0; k < TOPK; k++) { t[k] = top[k]; w[k] = topw[k]; }
        int ncpu = TOPK; void* h = nullptr;
        A->tbegin(il, x, 0.f, 0, t, w, &ncpu, &h);   // shared expert stays on the host path here
        vnni::eval_host_moe_batch(routed, x, t, w, hm, 1, D, FF, NE, ncpu);   // ncpu == 0 zero-fills
        if (h) A->tend(h, routed);
        return;
    }
    if (A && T >= batch_min() && A->batch(il, x, T, top, topw, routed)) return;
    vnni::eval_host_moe_batch(routed, x, top, topw, hm, T, D, FF, NE, TOPK);
}
// register layer il's GDN graph once its dense products exist (they are registered by the first NPU decode token)
inline void ensure_gdn(api* A, const layer_weights* layers, int il) {
    bool& tried = gdn_tried()[il];
    if (tried || !A || !A->gdn_add || !A->dense_ready(il) || !A->dense_ready(NL + il)) return;
    tried = true;
    const layer_weights& L = layers[il];
    if (!L.conv || !L.ssm_a || !L.dt_bias || !L.ssm_norm) return;
    if (!A->gdn_add(il, il, NL + il, L.conv, L.ssm_a, L.dt_bias, L.ssm_norm)) std::fprintf(stderr, "q4m_gpu: gdn layer %d not registered (host path)\n", il);
}
// release all GPU memory (engine destructor, before the weights are unmapped); the next model load re-initialises on first use
inline void shutdown() {
    if (gpu_state() != 1) return;
    api* A = enabled(nullptr);   // state is 1: returns the api without touching the layers
    if (A && A->shutdown) A->shutdown();
    gpu_state() = 0; dense_done() = false; for (int i = 0; i < NL; i++) gdn_tried()[i] = false;
}
}  // namespace q4m_gpu
