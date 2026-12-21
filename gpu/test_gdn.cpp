// Stage A of the GDN-on-GPU work: does ggml's CUDA gated_delta_net op reproduce the host delta rule (delta_head in qwen4_moe_forward.cpp)?
// Host layout: S[j][i*128+e] (i key idx, e value idx); K heads interleaved (v head j uses k head j/2). Here q,k are expanded to 32 heads.
// Reports max abs error for T steps of decode (T=1 each) carrying the state, with the state transposed for the op (state[col*128+i]).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
constexpr int DH = 128, HV = 32, HK = 16;
int main(int argc, char** argv) {
    const int steps = argc > 1 ? atoi(argv[1]) : 8;
    const int mode = argc > 2 ? atoi(argv[2]) : 0;   // 0: qscale applied by us, 1: op applies it
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    ggml_backend_t be = ggml_backend_cuda_init(0);
    ggml_init_params ip = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
    ggml_context* c = ggml_init(ip);
    ggml_tensor *q = ggml_new_tensor_4d(c, GGML_TYPE_F32, DH, HV, 1, 1), *k = ggml_new_tensor_4d(c, GGML_TYPE_F32, DH, HV, 1, 1),
                *v = ggml_new_tensor_4d(c, GGML_TYPE_F32, DH, HV, 1, 1), *g = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, HV, 1, 1),
                *b = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, HV, 1, 1), *st = ggml_new_tensor_4d(c, GGML_TYPE_F32, DH, DH, HV, 1);
    ggml_tensor* out = ggml_gated_delta_net_ext(c, q, k, v, g, b, st, nullptr, nullptr, nullptr, nullptr, false);
    ggml_cgraph* gr = ggml_new_graph(c); ggml_build_forward_expand(gr, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    if (!buf) { printf("alloc failed\n"); return 1; }
    std::vector<float> S((size_t)HV * DH * DH, 0.f), Sg((size_t)HV * DH * DH, 0.f);   // host layout / op layout
    ggml_backend_tensor_set(st, Sg.data(), 0, Sg.size() * 4);
    double worst_o = 0, worst_s = 0;
    for (int t = 0; t < steps; t++) {
        std::vector<float> qh(HK * DH), kh(HK * DH), vv(HV * DH), gg(HV), bb(HV);
        auto l2 = [&](float* x) { float s = 0; for (int d = 0; d < DH; d++) s += x[d] * x[d]; s = 1.f / std::sqrt(s + 1e-6f); for (int d = 0; d < DH; d++) x[d] *= s; };
        for (auto& x : qh) x = nd(rng); for (auto& x : kh) x = nd(rng); for (auto& x : vv) x = nd(rng) * 0.5f;
        for (int h = 0; h < HK; h++) { l2(&qh[h * DH]); l2(&kh[h * DH]); }
        for (int j = 0; j < HV; j++) { gg[j] = -0.05f - 0.3f * std::fabs(nd(rng)); bb[j] = 1.f / (1.f + std::exp(-nd(rng))); }
        std::vector<float> q32(HV * DH), k32(HV * DH);   // interleaved K -> V head expansion
        for (int j = 0; j < HV; j++) for (int d = 0; d < DH; d++) { q32[j * DH + d] = qh[(j / 2) * DH + d] * (mode == 0 ? 1.f / std::sqrt((float)DH) : 1.f); k32[j * DH + d] = kh[(j / 2) * DH + d]; }
        // reference
        std::vector<float> oref(HV * DH);
        for (int j = 0; j < HV; j++) {
            float* Sj = &S[(size_t)j * DH * DH]; const float* kk = &kh[(j / 2) * DH]; const float* qq = &qh[(j / 2) * DH]; const float* vj = &vv[j * DH];
            const float dec = std::exp(gg[j]);
            std::vector<float> mem(DH, 0.f), d(DH);
            for (int i = 0; i < DH; i++) for (int e = 0; e < DH; e++) { Sj[i * DH + e] *= dec; mem[e] += Sj[i * DH + e] * kk[i]; }
            for (int e = 0; e < DH; e++) d[e] = (vj[e] - mem[e]) * bb[j];
            for (int e = 0; e < DH; e++) oref[j * DH + e] = 0;
            for (int i = 0; i < DH; i++) for (int e = 0; e < DH; e++) { Sj[i * DH + e] += kk[i] * d[e]; oref[j * DH + e] += Sj[i * DH + e] * qq[i] / std::sqrt((float)DH); }
        }
        ggml_backend_tensor_set(q, q32.data(), 0, q32.size() * 4); ggml_backend_tensor_set(k, k32.data(), 0, k32.size() * 4);
        ggml_backend_tensor_set(v, vv.data(), 0, vv.size() * 4); ggml_backend_tensor_set(g, gg.data(), 0, gg.size() * 4); ggml_backend_tensor_set(b, bb.data(), 0, bb.size() * 4);
        ggml_backend_graph_compute(be, gr);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * 4);
        double eo = 0, es = 0, mo = 0;
        for (int i = 0; i < HV * DH; i++) { eo = std::max(eo, (double)std::fabs(res[i] - oref[i])); mo = std::max(mo, (double)std::fabs(oref[i])); }
        const float* sn = res.data() + HV * DH;   // new state in op layout [j][col*128+i]
        for (int j = 0; j < HV; j++) for (int i = 0; i < DH; i++) for (int e = 0; e < DH; e++) es = std::max(es, (double)std::fabs(sn[(size_t)j * DH * DH + e * DH + i] - S[(size_t)j * DH * DH + i * DH + e]));
        worst_o = std::max(worst_o, eo); worst_s = std::max(worst_s, es);
        printf("step %d: max|o err| %.3e (max|o| %.3f)  max|state err| %.3e\n", t, eo, mo, es);
        ggml_backend_tensor_set(st, sn, 0, (size_t)HV * DH * DH * 4);   // carry the op's state on (host copy only for the test)
    }
    printf("worst: o %.3e state %.3e  -> %s\n", worst_o, worst_s, (worst_o < 1e-3 && worst_s < 1e-3) ? "PASS" : "FAIL");
    return 0;
}
