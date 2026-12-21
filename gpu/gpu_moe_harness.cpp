// gpu_moe_harness: run the Qwen4 routed-expert FFN on the GPU with ggml-cuda, expert blobs read straight from model.q4nx.
//
//   gpu_moe_harness check <model.q4nx> <dumpdir> [reps]     compare GPU vs CPU reference dumps (Q4M_MOE_DUMP_DIR from patch 0002)
//   gpu_moe_harness bench <model.q4nx> <T> [layers=40] [reps=3]   timing with synthetic activations: upload + compute per layer
//   gpu_moe_harness decode <model.q4nx> [layers=12] [reps=50]     T=1 with weights resident in VRAM: compute ms per layer
//
// Layout facts (verified from the file header, docs/05): per layer and matrix ONE flat U8 blob, ggml row-major, 256 experts contiguous.
//   gate/up: ne = [D=2048, FF=512, NE=256]   down: ne = [FF=512, D=2048, NE=256].  Format varies per layer (iq1_m .. iq3_s).
// FFN per token: h = silu(gate(x)) * up(x) per selected expert; y = sum_k topw[k] * down(h).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nlohmann/json.hpp"

static constexpr int D = 2048, FF = 512, NE = 256, TOPK = 8, NL = 40;
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

// ---------------------------------------------------------------- model.q4nx (safetensors container)
struct blob { std::string dtype; size_t off = 0, bytes = 0; };
struct q4nx {
    int fd = -1; size_t size = 0; const uint8_t* base = nullptr; size_t data0 = 0;
    std::map<std::string, blob> t;
    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open"); exit(1); }
        struct stat st; fstat(fd, &st); size = st.st_size;
        base = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) { perror("mmap"); exit(1); }
        uint64_t n; memcpy(&n, base, 8);
        auto j = nlohmann::json::parse(std::string((const char*)base + 8, n));
        data0 = 8 + n;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            auto o = it.value()["data_offsets"].get<std::vector<size_t>>();
            t[it.key()] = {it.value()["dtype"].get<std::string>(), data0 + o[0], o[1] - o[0]};
        }
    }
    // find "model.layer.<il>.mlp.<which>_exps_proj.<fmt>"; returns fmt via out param
    const blob* find(int il, const char* which, std::string& fmt) const {
        std::string pre = "model.layer." + std::to_string(il) + ".mlp." + which + "_exps_proj.";
        for (auto it = t.lower_bound(pre); it != t.end() && it->first.compare(0, pre.size(), pre) == 0; ++it) {
            std::string f = it->first.substr(pre.size());
            if (f != "weight") { fmt = f; return &it->second; }
        }
        return nullptr;
    }
};

static ggml_type fmt_type(const std::string& f) {
    if (f == "iq1_m") return GGML_TYPE_IQ1_M;   if (f == "iq1_s") return GGML_TYPE_IQ1_S;
    if (f == "iq2_xxs") return GGML_TYPE_IQ2_XXS; if (f == "iq2_xs") return GGML_TYPE_IQ2_XS; if (f == "iq2_s") return GGML_TYPE_IQ2_S;
    if (f == "iq3_xxs") return GGML_TYPE_IQ3_XXS; if (f == "iq3_s") return GGML_TYPE_IQ3_S;
    fprintf(stderr, "unknown fmt %s\n", f.c_str()); exit(2);
}

// ---------------------------------------------------------------- one layer on the GPU
struct layer_gpu {
    int il = -1; std::string f_gate, f_up, f_down;
    ggml_context* cw = nullptr; ggml_backend_buffer_t wbuf = nullptr;
    ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr;
    size_t bytes = 0; double upload_ms = 0, alloc_ms = 0;
};

static bool load_layer(const q4nx& m, ggml_backend_t be, int il, layer_gpu& L) {
    L.il = il;
    const blob *bg = m.find(il, "gate", L.f_gate), *bu = m.find(il, "up", L.f_up), *bd = m.find(il, "down", L.f_down);
    if (!bg || !bu || !bd) { fprintf(stderr, "layer %d: expert blobs not found\n", il); return false; }
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    L.cw = ggml_init(ip);
    L.gate = ggml_new_tensor_3d(L.cw, fmt_type(L.f_gate), D, FF, NE);
    L.up = ggml_new_tensor_3d(L.cw, fmt_type(L.f_up), D, FF, NE);
    L.down = ggml_new_tensor_3d(L.cw, fmt_type(L.f_down), FF, D, NE);
    if (ggml_nbytes(L.gate) != bg->bytes || ggml_nbytes(L.up) != bu->bytes || ggml_nbytes(L.down) != bd->bytes) {
        fprintf(stderr, "layer %d: size mismatch gate %zu/%zu up %zu/%zu down %zu/%zu\n", il, ggml_nbytes(L.gate), bg->bytes,
                ggml_nbytes(L.up), bu->bytes, ggml_nbytes(L.down), bd->bytes);
        return false;
    }
    auto t0 = clk::now();
    L.wbuf = ggml_backend_alloc_ctx_tensors(L.cw, be);
    L.alloc_ms = ms_since(t0);
    t0 = clk::now();
    ggml_backend_tensor_set(L.gate, m.base + bg->off, 0, bg->bytes);
    ggml_backend_tensor_set(L.up, m.base + bu->off, 0, bu->bytes);
    ggml_backend_tensor_set(L.down, m.base + bd->off, 0, bd->bytes);
    ggml_backend_synchronize(be);
    L.upload_ms = ms_since(t0);
    L.bytes = bg->bytes + bu->bytes + bd->bytes;
    return true;
}
static void free_layer(layer_gpu& L) { if (L.wbuf) ggml_backend_buffer_free(L.wbuf); if (L.cw) ggml_free(L.cw); L = layer_gpu(); }

struct graph_t {
    ggml_context* cg = nullptr; ggml_gallocr_t ga = nullptr; ggml_cgraph* g = nullptr;
    ggml_tensor *x = nullptr, *ids = nullptr, *w = nullptr, *out = nullptr; int T = 0;
};
static void build_graph(ggml_backend_t be, const layer_gpu& L, int T, graph_t& G) {
    G.T = T;
    ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
    G.cg = ggml_init(ip);
    G.x = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, D, 1, T);
    G.ids = ggml_new_tensor_2d(G.cg, GGML_TYPE_I32, TOPK, T);
    G.w = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, 1, TOPK, T);
    ggml_set_input(G.x); ggml_set_input(G.ids); ggml_set_input(G.w);
    ggml_tensor* up = ggml_mul_mat_id(G.cg, L.up, G.x, G.ids);        // [FF, TOPK, T]
    ggml_tensor* gate = ggml_mul_mat_id(G.cg, L.gate, G.x, G.ids);    // [FF, TOPK, T]
    ggml_tensor* act = ggml_mul(G.cg, ggml_silu(G.cg, gate), up);
    ggml_tensor* dn = ggml_mul_mat_id(G.cg, L.down, act, G.ids);      // [D, TOPK, T]
    dn = ggml_mul(G.cg, dn, G.w);                                      // weight each expert output
    ggml_tensor* sum = ggml_view_2d(G.cg, dn, D, T, dn->nb[2], 0);
    for (int k = 1; k < TOPK; k++) sum = ggml_add(G.cg, sum, ggml_view_2d(G.cg, dn, D, T, dn->nb[2], (size_t)k * dn->nb[1]));
    G.out = sum; ggml_set_output(G.out);
    G.g = ggml_new_graph(G.cg);
    ggml_build_forward_expand(G.g, G.out);
    G.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(G.ga, G.g)) { fprintf(stderr, "gallocr failed (T=%d)\n", T); exit(3); }
}
static void free_graph(graph_t& G) { if (G.ga) ggml_gallocr_free(G.ga); if (G.cg) ggml_free(G.cg); G = graph_t(); }

// one execution: inputs -> compute -> output. returns ms of (set + compute + get).
static double run_graph(ggml_backend_t be, graph_t& G, const float* x, const int* ids, const float* w, float* out) {
    auto t0 = clk::now();
    ggml_backend_tensor_set(G.x, x, 0, (size_t)G.T * D * 4);
    ggml_backend_tensor_set(G.ids, ids, 0, (size_t)G.T * TOPK * 4);
    ggml_backend_tensor_set(G.w, w, 0, (size_t)G.T * TOPK * 4);
    ggml_backend_graph_compute(be, G.g);
    ggml_backend_tensor_get(G.out, out, 0, (size_t)G.T * D * 4);
    ggml_backend_synchronize(be);
    return ms_since(t0);
}

// ---------------------------------------------------------------- modes
static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary); std::vector<char> v((std::istreambuf_iterator<char>(f)), {}); return v;
}

static int mode_check(const q4nx& m, ggml_backend_t be, const std::string& dir, int reps) {
    int bad = 0, n = 0;
    printf("layer fmt(gate/up/down)         T   relL2     maxabs    upload_ms  compute_ms(T)\n");
    for (int il = 0; il < NL; il++) {
        char p[512]; snprintf(p, sizeof p, "%s/L%02d.bin", dir.c_str(), il);
        auto buf = slurp(p); if (buf.size() < 8) continue;
        const int32_t* h = (const int32_t*)buf.data(); int T = h[0];
        const float* x = (const float*)(buf.data() + 8);
        const int* ids = (const int*)(x + (size_t)T * D);
        const float* w = (const float*)(ids + (size_t)T * TOPK);
        const float* ref = w + (size_t)T * TOPK;
        layer_gpu L; if (!load_layer(m, be, il, L)) { bad++; continue; }
        graph_t G; build_graph(be, L, T, G);
        std::vector<float> out((size_t)T * D);
        double best = 1e30; for (int r = 0; r < std::max(reps, 1); r++) best = std::min(best, run_graph(be, G, x, ids, w, out.data()));
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < out.size(); i++) { double d = out[i] - ref[i]; num += d * d; den += (double)ref[i] * ref[i]; mx = std::max(mx, std::fabs(d)); }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        printf("%3d   %-7s/%-7s/%-7s %5d  %.3e %.3e  %8.1f  %8.2f\n", il, L.f_gate.c_str(), L.f_up.c_str(), L.f_down.c_str(), T, rel, mx, L.upload_ms, best);
        if (!(rel < 5e-2)) bad++;
        n++;
        free_graph(G); free_layer(L);
    }
    printf("checked %d layers, %d out of tolerance (relL2 < 5e-2)\n", n, bad);
    return bad ? 1 : 0;
}

static void synth(int T, std::vector<float>& x, std::vector<int>& ids, std::vector<float>& w) {
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    x.resize((size_t)T * D); ids.resize((size_t)T * TOPK); w.assign((size_t)T * TOPK, 1.f / TOPK);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < T; t++) {
        std::vector<int> p(NE); for (int i = 0; i < NE; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < TOPK; k++) ids[(size_t)t * TOPK + k] = p[k];
    }
}

static int mode_bench(const q4nx& m, ggml_backend_t be, int T, int layers, int reps) {
    std::vector<float> x, w; std::vector<int> ids; synth(T, x, ids, w);
    std::vector<float> out((size_t)T * D);
    double tot_up = 0, tot_cmp = 0, tot_alloc = 0, tot_graph = 0; size_t tot_bytes = 0;
    printf("layer fmt(gate/up/down)         MB     alloc_ms upload_ms  GB/s   graph_ms compute_ms\n");
    for (int il = 0; il < layers; il++) {
        layer_gpu L; if (!load_layer(m, be, il, L)) return 1;
        auto t0 = clk::now(); graph_t G; build_graph(be, L, T, G); double gms = ms_since(t0);
        run_graph(be, G, x.data(), ids.data(), w.data(), out.data());   // warm-up (kernel selection, first-touch)
        double best = 1e30; for (int r = 0; r < reps; r++) best = std::min(best, run_graph(be, G, x.data(), ids.data(), w.data(), out.data()));
        printf("%3d   %-7s/%-7s/%-7s %7.1f %8.1f %9.1f %6.2f %9.1f %10.2f\n", il, L.f_gate.c_str(), L.f_up.c_str(), L.f_down.c_str(),
               L.bytes / 1048576.0, L.alloc_ms, L.upload_ms, L.bytes / 1e6 / std::max(L.upload_ms, 1e-3), gms, best);
        tot_up += L.upload_ms; tot_cmp += best; tot_alloc += L.alloc_ms; tot_graph += gms; tot_bytes += L.bytes;
        free_graph(G); free_layer(L);
    }
    double seq = tot_up + tot_cmp, ovl = std::max(tot_up, tot_cmp);
    printf("\nT=%d layers=%d: experts %.2f GB | upload %.0f ms (%.1f GB/s) | compute %.0f ms | alloc %.0f ms | graph build %.0f ms\n", T, layers,
           tot_bytes / 1e9, tot_up, tot_bytes / 1e6 / std::max(tot_up, 1e-3), tot_cmp, tot_alloc, tot_graph);
    printf("  sequential (upload then compute): %.0f ms => %.0f tok/s of experts-only work\n", seq, T * 1000.0 / seq);
    printf("  ideal overlap (max of the two)  : %.0f ms => %.0f tok/s\n", ovl, T * 1000.0 / ovl);
    return 0;
}

static int mode_decode(const q4nx& m, ggml_backend_t be, int layers, int reps) {
    std::vector<float> x, w; std::vector<int> ids; synth(1, x, ids, w);
    std::vector<float> out(D);
    std::vector<layer_gpu> Ls(layers); std::vector<graph_t> Gs(layers);
    size_t bytes = 0;
    for (int il = 0; il < layers; il++) { if (!load_layer(m, be, il, Ls[il])) return 1; build_graph(be, Ls[il], 1, Gs[il]); bytes += Ls[il].bytes; }
    printf("resident layers 0..%d = %.2f GB in VRAM\n", layers - 1, bytes / 1e9);
    for (int il = 0; il < layers; il++) run_graph(be, Gs[il], x.data(), ids.data(), w.data(), out.data());
    double tot = 0;
    printf("layer fmt                        ms/token(avg of %d)\n", reps);
    for (int il = 0; il < layers; il++) {
        double s = 0; for (int r = 0; r < reps; r++) s += run_graph(be, Gs[il], x.data(), ids.data(), w.data(), out.data());
        s /= reps; tot += s;
        printf("%3d   %-7s/%-7s/%-7s %8.3f\n", il, Ls[il].f_gate.c_str(), Ls[il].f_up.c_str(), Ls[il].f_down.c_str(), s);
    }
    printf("\nsum over %d layers: %.2f ms per token (each includes input upload + output download + sync, i.e. the real per-layer cost)\n", layers, tot);
    printf("avg per layer %.3f ms => 40 layers all-on-GPU would cost %.1f ms/token for the routed experts\n", tot / layers, tot / layers * 40);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: see header of gpu_moe_harness.cpp\n"); return 1; }
    std::string mode = argv[1];
    q4nx m; m.open(argv[2]);
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "no CUDA backend\n"); return 1; }
    size_t fr = 0, tt = 0; ggml_backend_cuda_get_device_memory(0, &fr, &tt);
    printf("CUDA device 0: %.2f GB free of %.2f GB\n", fr / 1e9, tt / 1e9);
    int rc = 1;
    if (mode == "check" && argc >= 4) rc = mode_check(m, be, argv[3], argc > 4 ? atoi(argv[4]) : 3);
    else if (mode == "bench" && argc >= 4) rc = mode_bench(m, be, atoi(argv[3]), argc > 4 ? atoi(argv[4]) : NL, argc > 5 ? atoi(argv[5]) : 3);
    else if (mode == "decode") rc = mode_decode(m, be, argc > 3 ? atoi(argv[3]) : 12, argc > 4 ? atoi(argv[4]) : 50);
    else fprintf(stderr, "bad mode/args\n");
    ggml_backend_free(be);
    return rc;
}
