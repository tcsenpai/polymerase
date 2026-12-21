// q4m_cuda_moe.cpp: GPU executor for the Qwen4 routed experts (libq4m_cuda_moe.so). C API in q4m_cuda_moe.h.
// Two paths:  batch (prefill): stream the layer's 256 experts to VRAM, double-buffered, compute T tokens;
//             token (decode): per-layer LRU cache of resident experts, hits on the GPU, misses left to the CPU, misses promoted in background.
// Env: Q4M_GPU_BATCH_MIN (min T for the batch path, default 128), Q4M_GPU_PROMOTE (promotions per layer per token, default 2),
//      Q4M_GPU_VERBOSE=1 (stats at exit).
#include "q4m_cuda_moe.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

namespace {
constexpr int D = 2048, FF = 512, NE = 256, TOPK = 8;
using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

struct TokGraph {   // T=1 graph over the cache tensors (optionally + shared expert)
    ggml_context* cg = nullptr; ggml_gallocr_t ga = nullptr; ggml_cgraph* graph = nullptr;
    ggml_tensor *x = nullptr, *ids = nullptr, *w = nullptr, *sg = nullptr, *out = nullptr;
};
struct Cache {  // per-layer resident-expert cache (decode)
    ggml_context* ctx = nullptr; ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *g = nullptr, *u = nullptr, *d = nullptr;
    int B = 0;
    std::vector<int> slot_of, expert_of; std::vector<uint64_t> last;
    std::unique_ptr<std::atomic<uint8_t>[]> ready;   // slot holds a fully uploaded expert (set by the promotion thread)
    // shared expert (Q8_0), resident when the layer has one
    ggml_context* cs = nullptr; ggml_backend_buffer_t sbufw = nullptr; ggml_tensor *wsg = nullptr, *wsu = nullptr, *wsd = nullptr;
    bool has_shared = false;
    TokGraph tg[2];       // [0] routed only, [1] routed + shared
    float *res = nullptr, *xin = nullptr, *win = nullptr, *sgin = nullptr; int* idin = nullptr;   // pinned I/O slice (async copies must not touch pageable memory)
};
struct Staged { ggml_context* ctx = nullptr; ggml_tensor *g = nullptr, *u = nullptr, *d = nullptr; int il = -1; };

struct State {
    bool ok = false; int n = 0;
    std::vector<q4m_gpu_layer> L; std::vector<Cache> C;
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_t sbuf[2] = {nullptr, nullptr}; size_t sbytes = 0; Staged st[2];
    std::thread th; int batch_min = 128, promote = 2; bool verbose = false;
    ggml_gallocr_t ga_batch = nullptr;
    uint64_t tick = 0;
    // stats
    uint64_t hits = 0, misses = 0, tokens_gpu = 0, tokens_all = 0, batch_calls = 0, batch_tokens = 0, promos = 0;
    double batch_ms = 0, batch_wait_ms = 0, token_wait_ms = 0, tb_launch_ms = 0, tb_promo_ms = 0, b_prep_ms = 0, b_graph_ms = 0, b_set_ms = 0, b_comp_ms = 0, b_warm_ms = 0;
    // background promotion of experts into the decode cache (own CUDA stream, pinned staging)
    struct Promo { int il, e, v; };
    std::atomic<int> inflight{0}; bool warm = false; uint64_t warmed = 0;
    ggml_backend_buffer_t io_buf = nullptr; uint8_t* io = nullptr; size_t io_slice = 0;
    struct Dense { bool ok = false; int N = 0, K = 0; ggml_context* cw = nullptr; ggml_backend_buffer_t wbuf = nullptr; ggml_tensor* W = nullptr;
                   TokGraph g; std::vector<uint8_t> pinned; ggml_backend_buffer_t pbuf = nullptr; float *xin = nullptr, *yout = nullptr;
                   ggml_context* cw2 = nullptr; ggml_backend_buffer_t wbuf2 = nullptr; ggml_tensor* W2 = nullptr; };
    std::vector<Dense> dense; double dense_ms = 0; uint64_t dense_calls = 0;
    ggml_backend_t be_up = nullptr; ggml_backend_buffer_t pin_buf = nullptr; uint8_t* pin = nullptr; size_t pin_bytes = 0;
    std::thread pth; std::mutex pm; std::condition_variable pcv; std::deque<Promo> pq; bool pstop = false;
    ~State() {
        { std::lock_guard<std::mutex> lk(pm); pstop = true; } pcv.notify_all();
        if (pth.joinable()) pth.join();
        if (th.joinable()) th.join();
    }
} S;

// ---- lifecycle: release the VRAM after an idle period, re-initialise lazily (the engine falls back to NPU/CPU meanwhile)
std::vector<q4m_gpu_layer> g_L; size_t g_cache_bytes = 0;
struct DSpec { int id; std::vector<const uint8_t*> tiles; std::vector<int> rows; int K; float scale = 1.f; int Ku = 0; };
std::vector<DSpec> g_dspecs; bool g_replaying = false;
std::atomic<bool> g_released{false}, g_stop{false}, g_reinit_busy{false};
std::atomic<int64_t> g_last_use{0}, g_next_retry{0};
double g_idle_s = 120; std::thread g_idle_th, g_reinit_th;
int64_t now_s() { return std::chrono::duration_cast<std::chrono::seconds>(clk::now().time_since_epoch()).count(); }
void touch() { g_last_use.store(now_s()); }
bool init_core();
void free_all();

// ---- GDN (gated delta net) decode layer fully on the GPU (E6): in_proj -> conv -> silu -> l2 -> delta rule -> gate -> out_proj in ONE graph.
// The delta state (S, transposed to the op's layout [col*128+i]) and the conv ring live in VRAM; the host copies are refreshed by gdn_flush.
struct Gdn {
    bool ok = false;
    ggml_context* cw = nullptr; ggml_backend_buffer_t wbuf = nullptr;
    ggml_tensor *cvw = nullptr, *sa = nullptr, *dtb = nullptr, *nrm = nullptr, *st = nullptr, *rg = nullptr;
    ggml_context* cg = nullptr; ggml_gallocr_t ga = nullptr; ggml_cgraph* graph = nullptr; ggml_tensor *x = nullptr, *out = nullptr;
    ggml_backend_buffer_t pbuf = nullptr; float *xin = nullptr, *yout = nullptr;
    int64_t pos = -1; bool dirty = false; float* hS = nullptr; float* hR = nullptr;
};
struct GSpec { int il, id_in, id_out; const uint16_t* conv; const float* a; const float* dt; const uint16_t* nrm; };
std::vector<Gdn> g_gdn; std::vector<GSpec> g_gspecs; std::mutex g_gdn_m;
void gdn_release();

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// ---- graph: routed-expert FFN for T tokens over given weight tensors (gate/up [D,FF,*], down [FF,D,*])
struct Graph {
    ggml_context* cg = nullptr; ggml_cgraph* g = nullptr;
    ggml_tensor *x = nullptr, *ids = nullptr, *w = nullptr, *out = nullptr; int T = 0;
};
void build_graph(Graph& G, ggml_tensor* gate, ggml_tensor* up, ggml_tensor* down, int T) {
    G.T = T;
    ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
    G.cg = ggml_init(ip);
    G.x = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, D, 1, T);
    G.ids = ggml_new_tensor_2d(G.cg, GGML_TYPE_I32, TOPK, T);
    G.w = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, 1, TOPK, T);
    ggml_set_input(G.x); ggml_set_input(G.ids); ggml_set_input(G.w);
    ggml_tensor* u = ggml_mul_mat_id(G.cg, up, G.x, G.ids);
    ggml_tensor* g = ggml_mul_mat_id(G.cg, gate, G.x, G.ids);
    ggml_tensor* act = ggml_mul(G.cg, ggml_silu(G.cg, g), u);
    ggml_tensor* dn = ggml_mul_mat_id(G.cg, down, act, G.ids);
    dn = ggml_mul(G.cg, dn, G.w);
    ggml_tensor* sum = ggml_view_2d(G.cg, dn, D, T, dn->nb[2], 0);
    for (int k = 1; k < TOPK; k++) sum = ggml_add(G.cg, sum, ggml_view_2d(G.cg, dn, D, T, dn->nb[2], (size_t)k * dn->nb[1]));
    G.out = sum; ggml_set_output(G.out);
    G.g = ggml_new_graph(G.cg);
    ggml_build_forward_expand(G.g, G.out);
}
void free_graph(Graph& G) { if (G.cg) ggml_free(G.cg); G = Graph(); }


// engine Q8_0 tiles (32 rows x 256 cols per 8704-byte block: bf16 d[8][32], int8 q[256][32]) -> ggml block_q8_0 rows (fp16 d + 32 int8 per 32 columns)
void repack_q80(const uint8_t* tiles, int N, int K, uint8_t* out, int rb_begin = 0, int rb_end = -1) {
    const int cbn = K / 256, rbn = N / 32;
    if (rb_end < 0) rb_end = rbn;
    for (int rb = rb_begin; rb < rb_end; rb++)
        for (int cb = 0; cb < cbn; cb++) {
            const uint8_t* blk = tiles + ((size_t)rb * cbn + cb) * 8704;
            const uint16_t* d = (const uint16_t*)blk; const int8_t* qs = (const int8_t*)(blk + 512);
            for (int g = 0; g < 8; g++)
                for (int r = 0; r < 32; r++) {
                    const int n = rb * 32 + r, kg = cb * 8 + g;
                    uint8_t* o = out + ((size_t)(n - rb_begin * 32) * (K / 32) + kg) * 34;
                    uint32_t bits = (uint32_t)d[g * 32 + r] << 16; float f; memcpy(&f, &bits, 4);
                    const ggml_fp16_t h = ggml_fp32_to_fp16(f); memcpy(o, &h, 2);
                    for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)qs[(g * 32 + j) * 32 + r];
                }
        }
}

bool build_token_graph(ggml_backend_t be, Cache& C, bool with_shared, TokGraph& G) {
    ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
    G.cg = ggml_init(ip);
    G.x = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, D, 1, 1);
    G.ids = ggml_new_tensor_2d(G.cg, GGML_TYPE_I32, TOPK, 1);
    G.w = ggml_new_tensor_3d(G.cg, GGML_TYPE_F32, 1, TOPK, 1);
    ggml_set_input(G.x); ggml_set_input(G.ids); ggml_set_input(G.w);
    ggml_tensor* u = ggml_mul_mat_id(G.cg, C.u, G.x, G.ids);
    ggml_tensor* g = ggml_mul_mat_id(G.cg, C.g, G.x, G.ids);
    ggml_tensor* act = ggml_mul(G.cg, ggml_silu(G.cg, g), u);
    ggml_tensor* dn = ggml_mul_mat_id(G.cg, C.d, act, G.ids);
    dn = ggml_mul(G.cg, dn, G.w);
    ggml_tensor* sum = ggml_view_2d(G.cg, dn, D, 1, dn->nb[2], 0);
    for (int k = 1; k < TOPK; k++) sum = ggml_add(G.cg, sum, ggml_view_2d(G.cg, dn, D, 1, dn->nb[2], (size_t)k * dn->nb[1]));
    if (with_shared) {
        G.sg = ggml_new_tensor_2d(G.cg, GGML_TYPE_F32, 1, 1); ggml_set_input(G.sg);
        ggml_tensor* x2 = ggml_reshape_2d(G.cg, G.x, D, 1);
        ggml_tensor* sgate = ggml_mul_mat(G.cg, C.wsg, x2);             // [FF,1]
        ggml_tensor* sup = ggml_mul_mat(G.cg, C.wsu, x2);
        ggml_tensor* sact = ggml_mul(G.cg, ggml_silu(G.cg, sgate), sup);
        ggml_tensor* sd = ggml_mul_mat(G.cg, C.wsd, sact);              // [D,1]
        sum = ggml_add(G.cg, sum, ggml_mul(G.cg, sd, G.sg));
    }
    G.out = sum; ggml_set_output(G.out);
    G.graph = ggml_new_graph(G.cg);
    ggml_build_forward_expand(G.graph, G.out);
    G.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    return ggml_gallocr_alloc_graph(G.ga, G.graph);
}

// ---- staging (batch path)
size_t layer_bytes_aligned(const q4m_gpu_layer& l) {
    return align_up(l.gate_exp_bytes * NE, 256) + align_up(l.up_exp_bytes * NE, 256) + align_up(l.down_exp_bytes * NE, 256);
}

// multi-threaded memcpy (page cache / pageable -> pinned): a single thread tops out near 9 GB/s, the PCIe link does ~22
void par_memcpy(void* dst, const void* src, size_t n, int nthreads = 4) {
    if (n < (1u << 20) || nthreads <= 1) { memcpy(dst, src, n); return; }
    std::vector<std::thread> th; const size_t per = (n / nthreads + 63) & ~size_t(63);
    for (int t = 1; t < nthreads; t++) {
        const size_t a = per * t; if (a >= n) break;
        th.emplace_back([=] { memcpy((uint8_t*)dst + a, (const uint8_t*)src + a, std::min(per, n - a)); });
    }
    memcpy(dst, src, std::min(per, n));
    for (auto& x : th) x.join();
}
ggml_backend_buffer_t g_chunk_buf[2] = {nullptr, nullptr}; uint8_t* g_chunk[2] = {nullptr, nullptr}; constexpr size_t CHUNK = 16u << 20;
ggml_backend_buffer_t g_in_buf = nullptr, g_out_buf = nullptr; size_t g_in_cap = 0, g_out_cap = 0; uint8_t *g_in = nullptr, *g_out = nullptr;
int g_upload_threads = 4;

// pageable/page-cache memory -> VRAM tensor through two pinned chunks: the next chunk is copied by CPU threads while the previous one is in flight on the upload stream
void upload_pinned(ggml_tensor* t, const uint8_t* src, size_t bytes) {
    int k = 0;
    for (size_t off = 0; off < bytes; off += CHUNK, k++) {
        const size_t len = std::min(CHUNK, bytes - off);
        uint8_t* buf = g_chunk[k & 1];
        if (k >= 2) ggml_backend_synchronize(S.be_up);               // the chunk used two steps ago has landed
        par_memcpy(buf, src + off, len, g_upload_threads);
        ggml_backend_tensor_set_async(S.be_up, t, buf, off, len);
    }
    ggml_backend_synchronize(S.be_up);
}

void stage_prepare(int il, int p) {
    Staged& s = S.st[p];
    if (s.ctx) { ggml_free(s.ctx); s.ctx = nullptr; }
    const q4m_gpu_layer& l = S.L[il];
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    s.ctx = ggml_init(ip);
    s.g = ggml_new_tensor_3d(s.ctx, (ggml_type)l.type_gate, D, FF, NE);
    s.u = ggml_new_tensor_3d(s.ctx, (ggml_type)l.type_up, D, FF, NE);
    s.d = ggml_new_tensor_3d(s.ctx, (ggml_type)l.type_down, FF, D, NE);
    uint8_t* base = (uint8_t*)ggml_backend_buffer_get_base(S.sbuf[p]);
    size_t off = 0;
    ggml_backend_tensor_alloc(S.sbuf[p], s.g, base + off); off += align_up(ggml_nbytes(s.g), 256);
    ggml_backend_tensor_alloc(S.sbuf[p], s.u, base + off); off += align_up(ggml_nbytes(s.u), 256);
    ggml_backend_tensor_alloc(S.sbuf[p], s.d, base + off);
    s.il = il;
}
void stage_upload(int p, int il) {   // runs in a helper thread
    const q4m_gpu_layer& l = S.L[il]; Staged& s = S.st[p];
    if (g_chunk[0] && g_chunk[1]) {
        upload_pinned(s.g, l.gate, ggml_nbytes(s.g)); upload_pinned(s.u, l.up, ggml_nbytes(s.u)); upload_pinned(s.d, l.down, ggml_nbytes(s.d));
    } else {
        ggml_backend_tensor_set(s.g, l.gate, 0, ggml_nbytes(s.g));
        ggml_backend_tensor_set(s.u, l.up, 0, ggml_nbytes(s.u));
        ggml_backend_tensor_set(s.d, l.down, 0, ggml_nbytes(s.d));
    }
}

void promo_loop() {
    for (;;) {
        State::Promo pr;
        {
            std::unique_lock<std::mutex> lk(S.pm);
            S.pcv.wait(lk, [] { return S.pstop || !S.pq.empty(); });
            if (S.pstop && S.pq.empty()) return;
            pr = S.pq.front(); S.pq.pop_front(); S.inflight++;
        }
        Cache& C = S.C[pr.il]; const q4m_gpu_layer& l = S.L[pr.il];
        const uint8_t* sg = l.gate + (size_t)pr.e * l.gate_exp_bytes; const uint8_t* su = l.up + (size_t)pr.e * l.up_exp_bytes;
        const uint8_t* sd = l.down + (size_t)pr.e * l.down_exp_bytes;
        uint8_t* p0 = S.pin; uint8_t* p1 = p0 + l.gate_exp_bytes; uint8_t* p2 = p1 + l.up_exp_bytes;
        memcpy(p0, sg, l.gate_exp_bytes); memcpy(p1, su, l.up_exp_bytes); memcpy(p2, sd, l.down_exp_bytes);
        ggml_backend_tensor_set_async(S.be_up, C.g, p0, (size_t)pr.v * l.gate_exp_bytes, l.gate_exp_bytes);
        ggml_backend_tensor_set_async(S.be_up, C.u, p1, (size_t)pr.v * l.up_exp_bytes, l.up_exp_bytes);
        ggml_backend_tensor_set_async(S.be_up, C.d, p2, (size_t)pr.v * l.down_exp_bytes, l.down_exp_bytes);
        ggml_backend_synchronize(S.be_up);
        C.ready[pr.v].store(1, std::memory_order_release);
        S.inflight--;
    }
}

// After a prefill chunk of layer il: copy the experts the chunk used most from the staging buffer into the decode cache (device to device),
// so decode starts with the experts of THIS prompt resident instead of an empty cache.
void warm_cache(int il, int p, const int* top, int T) {
    Cache& C = S.C[il]; const q4m_gpu_layer& l = S.L[il];
    if (C.B == 0) return;
    { for (int spin = 0; spin < 2000 && (S.inflight.load() > 0 || !S.pq.empty()); spin++) std::this_thread::sleep_for(std::chrono::microseconds(50)); }
    { std::lock_guard<std::mutex> lk(S.pm); if (!S.pq.empty() || S.inflight.load() > 0) return; }
    std::vector<int> cnt(NE, 0);
    for (int i = 0; i < T * TOPK; i++) cnt[top[i]]++;
    std::vector<int> ord(NE); for (int i = 0; i < NE; i++) ord[i] = i;
    const int nsel = std::min(C.B, NE);
    std::partial_sort(ord.begin(), ord.begin() + nsel, ord.end(), [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b; });
    std::fill(C.slot_of.begin(), C.slot_of.end(), -1);
    const Staged& st = S.st[p];
    for (int v = 0; v < C.B; v++) {
        if (v < nsel && cnt[ord[v]] > 0) {
            const int e = ord[v];
            cudaMemcpy((uint8_t*)C.g->data + (size_t)v * l.gate_exp_bytes, (uint8_t*)st.g->data + (size_t)e * l.gate_exp_bytes, l.gate_exp_bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy((uint8_t*)C.u->data + (size_t)v * l.up_exp_bytes, (uint8_t*)st.u->data + (size_t)e * l.up_exp_bytes, l.up_exp_bytes, cudaMemcpyDeviceToDevice);
            cudaMemcpy((uint8_t*)C.d->data + (size_t)v * l.down_exp_bytes, (uint8_t*)st.d->data + (size_t)e * l.down_exp_bytes, l.down_exp_bytes, cudaMemcpyDeviceToDevice);
            C.expert_of[v] = e; C.slot_of[e] = v; C.last[v] = 0;
        } else C.expert_of[v] = -1;
        C.ready[v].store(1, std::memory_order_release);
    }
    S.warmed++;
}
bool init_body() {
    const int n = (int)g_L.size(); const size_t cache_bytes = g_cache_bytes;
    if (getenv("Q4M_GPU_SPIN") && atoi(getenv("Q4M_GPU_SPIN"))) cudaSetDeviceFlags(cudaDeviceScheduleSpin);   // busy-wait on sync instead of sleeping (lower wake-up latency)
    S.be = ggml_backend_cuda_init(0);
    if (!S.be) { fprintf(stderr, "q4m_gpu: no CUDA backend\n"); return false; }
    S.n = n; S.L = g_L; S.C.resize(n);
    if (const char* e = getenv("Q4M_GPU_BATCH_MIN")) S.batch_min = atoi(e);
    if (const char* e = getenv("Q4M_GPU_PROMOTE")) S.promote = atoi(e);
    S.verbose = getenv("Q4M_GPU_VERBOSE") != nullptr;
    if (const char* e = getenv("Q4M_GPU_WARM")) S.warm = atoi(e) != 0;
    { static bool reg = false; if (S.verbose && !reg) { reg = true; atexit(q4m_gpu_stats); } }
    int n_ok = 0; size_t maxb = 0;
    for (auto& l : S.L) if (l.type_gate >= 0) { n_ok++; maxb = std::max(maxb, layer_bytes_aligned(l)); }
    if (!n_ok) { fprintf(stderr, "q4m_gpu: no supported layer\n"); return false; }
    S.sbytes = maxb + 4096;
    for (int p = 0; p < 2; p++) {
        S.sbuf[p] = ggml_backend_alloc_buffer(S.be, S.sbytes);
        if (!S.sbuf[p]) { fprintf(stderr, "q4m_gpu: cannot allocate %.0f MB staging\n", S.sbytes / 1048576.0); return false; }
    }
    S.ga_batch = ggml_gallocr_new(ggml_backend_get_default_buffer_type(S.be));
    // promotion machinery
    S.be_up = ggml_backend_cuda_init(0);
    size_t maxe = 0; for (auto& l : S.L) if (l.type_gate >= 0) maxe = std::max(maxe, l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes);
    S.pin_bytes = maxe + 4096;
    S.pin_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), S.pin_bytes);
    if (!S.be_up || !S.pin_buf) { fprintf(stderr, "q4m_gpu: no promotion stream/pinned staging\n"); return false; }
    S.pin = (uint8_t*)ggml_backend_buffer_get_base(S.pin_buf);
    for (int i = 0; i < 2; i++) {
        g_chunk_buf[i] = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), CHUNK);
        g_chunk[i] = g_chunk_buf[i] ? (uint8_t*)ggml_backend_buffer_get_base(g_chunk_buf[i]) : nullptr;
    }
    if (const char* e = getenv("Q4M_GPU_UPLOAD_THREADS")) g_upload_threads = std::max(1, atoi(e));
    // measured in the real stack (scripts/sweep_upload.sh): extra CPU threads for pinned staging slow the host-side prefill more than the PCIe gain, so pageable is the default
    if (!getenv("Q4M_GPU_PINNED_UPLOAD")) g_chunk[0] = nullptr;
    S.pth = std::thread(promo_loop);
    S.io_slice = align_up((size_t)D * 4 * 2 + TOPK * 4 * 2 + 16, 64);
    S.io_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), S.io_slice * n);
    if (!S.io_buf) { fprintf(stderr, "q4m_gpu: no pinned I/O buffer\n"); return false; }
    S.io = (uint8_t*)ggml_backend_buffer_get_base(S.io_buf);
    // decode cache
    const size_t per_layer = cache_bytes / n_ok; size_t total = 0; int slots = 0;
    for (int il = 0; il < n; il++) {
        const q4m_gpu_layer& l = S.L[il]; Cache& C = S.C[il];
        if (l.type_gate < 0) continue;
        const size_t eb = l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes;
        C.B = (int)std::min<size_t>(NE, per_layer / eb);
        if (C.B < TOPK) { C.B = 0; continue; }
        ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
        C.ctx = ggml_init(ip);
        C.g = ggml_new_tensor_3d(C.ctx, (ggml_type)l.type_gate, D, FF, C.B);
        C.u = ggml_new_tensor_3d(C.ctx, (ggml_type)l.type_up, D, FF, C.B);
        C.d = ggml_new_tensor_3d(C.ctx, (ggml_type)l.type_down, FF, D, C.B);
        C.buf = ggml_backend_alloc_ctx_tensors(C.ctx, S.be);
        if (!C.buf) { fprintf(stderr, "q4m_gpu: cache alloc failed at layer %d\n", il); C.B = 0; continue; }
        C.slot_of.assign(NE, -1); C.expert_of.assign(C.B, -1); C.last.assign(C.B, 0);
        { uint8_t* b = S.io + S.io_slice * il; C.res = (float*)b; C.xin = (float*)(b + D * 4); C.win = (float*)(b + D * 8); C.idin = (int*)(b + D * 8 + TOPK * 4); C.sgin = (float*)(b + D * 8 + TOPK * 8); }
        C.ready.reset(new std::atomic<uint8_t>[C.B]); for (int i = 0; i < C.B; i++) C.ready[i].store(1);
        ggml_backend_buffer_clear(C.buf, 0);   // zero data dequantizes to 0: padded slots (weight 0) can never produce NaN
        if (l.sh_gate && l.sh_up && l.sh_down && !getenv("Q4M_GPU_NO_SHARED")) {
            ggml_init_params ip2 = {ggml_tensor_overhead() * 8, nullptr, true};
            C.cs = ggml_init(ip2);
            C.wsg = ggml_new_tensor_2d(C.cs, GGML_TYPE_Q8_0, D, FF);    // gate/up: K=2048 cols, N=512 rows
            C.wsu = ggml_new_tensor_2d(C.cs, GGML_TYPE_Q8_0, D, FF);
            C.wsd = ggml_new_tensor_2d(C.cs, GGML_TYPE_Q8_0, FF, D);    // down: K=512, N=2048
            C.sbufw = ggml_backend_alloc_ctx_tensors(C.cs, S.be);
            if (C.sbufw) {
                std::vector<uint8_t> tmp(ggml_nbytes(C.wsg));
                repack_q80(l.sh_gate, FF, D, tmp.data()); ggml_backend_tensor_set(C.wsg, tmp.data(), 0, tmp.size());
                repack_q80(l.sh_up, FF, D, tmp.data());   ggml_backend_tensor_set(C.wsu, tmp.data(), 0, tmp.size());
                tmp.resize(ggml_nbytes(C.wsd));
                repack_q80(l.sh_down, D, FF, tmp.data()); ggml_backend_tensor_set(C.wsd, tmp.data(), 0, tmp.size());
                C.has_shared = true;
            }
        }
        if (!build_token_graph(S.be, C, false, C.tg[0])) { fprintf(stderr, "q4m_gpu: token graph alloc failed\n"); C.B = 0; continue; }
        if (C.has_shared && !build_token_graph(S.be, C, true, C.tg[1])) { fprintf(stderr, "q4m_gpu: shared token graph failed\n"); C.has_shared = false; }
        total += (size_t)C.B * eb; slots += C.B;
    }
    size_t fr = 0, tt = 0; ggml_backend_cuda_get_device_memory(0, &fr, &tt);
    fprintf(stderr, "q4m_gpu: init ok: %d layers, decode cache %.2f GB (%d expert slots), staging 2 x %.0f MB, VRAM free now %.2f GB\n", n_ok,
            total / 1e9, slots, S.sbytes / 1048576.0, fr / 1e9);
    S.ok = true;
    return true;
}


void free_all() {
    if (!S.ok && !S.be) return;
    gdn_release();   // writes any GPU-resident GDN state back to the host before the VRAM goes
    { std::lock_guard<std::mutex> lk(S.pm); S.pstop = true; } S.pcv.notify_all();
    if (S.pth.joinable()) S.pth.join();
    if (S.th.joinable()) S.th.join();
    if (S.be) ggml_backend_synchronize(S.be);
    for (auto& C : S.C) {
        for (auto& G : C.tg) { if (G.ga) ggml_gallocr_free(G.ga); if (G.cg) ggml_free(G.cg); }
        if (C.buf) ggml_backend_buffer_free(C.buf);
        if (C.ctx) ggml_free(C.ctx);
        if (C.sbufw) ggml_backend_buffer_free(C.sbufw);
        if (C.cs) ggml_free(C.cs);
    }
    for (auto& Dn : S.dense) {
        if (Dn.g.ga) ggml_gallocr_free(Dn.g.ga);
        if (Dn.g.cg) ggml_free(Dn.g.cg);
        if (Dn.wbuf) ggml_backend_buffer_free(Dn.wbuf);
        if (Dn.cw) ggml_free(Dn.cw);
        if (Dn.wbuf2) ggml_backend_buffer_free(Dn.wbuf2);
        if (Dn.cw2) ggml_free(Dn.cw2);
        if (Dn.pbuf) ggml_backend_buffer_free(Dn.pbuf);
    }
    for (int i = 0; i < 2; i++) {
        if (S.st[i].ctx) ggml_free(S.st[i].ctx);
        if (S.sbuf[i]) ggml_backend_buffer_free(S.sbuf[i]);
        if (g_chunk_buf[i]) ggml_backend_buffer_free(g_chunk_buf[i]);
        g_chunk_buf[i] = nullptr; g_chunk[i] = nullptr;
    }
    if (g_in_buf) ggml_backend_buffer_free(g_in_buf);
    if (g_out_buf) ggml_backend_buffer_free(g_out_buf);
    g_in_buf = g_out_buf = nullptr; g_in = g_out = nullptr; g_in_cap = g_out_cap = 0;
    if (S.io_buf) ggml_backend_buffer_free(S.io_buf);
    if (S.pin_buf) ggml_backend_buffer_free(S.pin_buf);
    if (S.ga_batch) ggml_gallocr_free(S.ga_batch);
    if (S.be_up) ggml_backend_free(S.be_up);
    if (S.be) ggml_backend_free(S.be);
    S.~State(); new (&S) State();
}
bool init_core() { const bool ok = init_body(); if (!ok) free_all(); return ok; }
}  // namespace


namespace {
constexpr int G_DH = 128, G_HV = 32, G_CH = 8192, G_GVD = 4096;
float bf16f(uint16_t v) { uint32_t b = (uint32_t)v << 16; float f; memcpy(&f, &b, 4); return f; }
void gdn_download(Gdn& d) {   // GPU state -> host layout (call with g_gdn_m held)
    if (!d.dirty || !d.hS || !d.hR || d.pos < 0) return;
    ggml_backend_synchronize(S.be);
    std::vector<float> t((size_t)G_HV * G_DH * G_DH), r((size_t)3 * G_CH);
    ggml_backend_tensor_get(d.st, t.data(), 0, t.size() * 4);
    ggml_backend_tensor_get(d.rg, r.data(), 0, r.size() * 4);
    for (int j = 0; j < G_HV; j++) {
        const float* a = t.data() + (size_t)j * G_DH * G_DH; float* h = d.hS + (size_t)j * G_DH * G_DH;
        for (int e = 0; e < G_DH; e++) for (int i = 0; i < G_DH; i++) h[i * G_DH + e] = a[e * G_DH + i];
    }
    for (int tt = 0; tt < 3; tt++) {
        const int64_t p = d.pos - 3 + tt; if (p < 0) continue;
        float* dst = d.hR + (size_t)(p % 3) * G_CH;
        for (int ch = 0; ch < G_CH; ch++) dst[ch] = r[(size_t)ch * 3 + tt];
    }
    d.dirty = false;
}
void gdn_upload(Gdn& d, int64_t pos, const float* hS, const float* hR) {   // host state (valid at position pos) -> GPU
    std::vector<float> t((size_t)G_HV * G_DH * G_DH), r((size_t)3 * G_CH, 0.f);
    for (int j = 0; j < G_HV; j++) {
        const float* h = hS + (size_t)j * G_DH * G_DH; float* a = t.data() + (size_t)j * G_DH * G_DH;
        for (int e = 0; e < G_DH; e++) for (int i = 0; i < G_DH; i++) a[e * G_DH + i] = h[i * G_DH + e];
    }
    for (int tt = 0; tt < 3; tt++) {
        const int64_t p = pos - 3 + tt; if (p < 0) continue;
        const float* src = hR + (size_t)(p % 3) * G_CH;
        for (int ch = 0; ch < G_CH; ch++) r[(size_t)ch * 3 + tt] = src[ch];
    }
    ggml_backend_tensor_set(d.st, t.data(), 0, t.size() * 4);
    ggml_backend_tensor_set(d.rg, r.data(), 0, r.size() * 4);
}
void gdn_release() {
    std::lock_guard<std::mutex> lk(g_gdn_m);
    for (auto& d : g_gdn) {
        if (!d.ok) continue;
        gdn_download(d);
        if (d.ga) ggml_gallocr_free(d.ga); if (d.cg) ggml_free(d.cg);
        if (d.pbuf) ggml_backend_buffer_free(d.pbuf);
        if (d.wbuf) ggml_backend_buffer_free(d.wbuf); if (d.cw) ggml_free(d.cw);
        d = Gdn();
    }
}
}  // namespace

extern "C" {

static void kick_reinit();

int q4m_gpu_init(int n, const q4m_gpu_layer* layers, size_t cache_bytes) {
    if (S.ok) return 1;
    g_L.assign(layers, layers + n); g_cache_bytes = cache_bytes;
    if (const char* e = getenv("Q4M_GPU_IDLE_S")) g_idle_s = atof(e);
    touch(); g_released = false;
    const bool ok = init_core();
    if (ok && g_idle_s > 0 && !g_idle_th.joinable()) {
        g_stop = false;
        g_idle_th = std::thread([] {
            while (!g_stop) {
                for (int i = 0; i < 20 && !g_stop; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (g_stop) break;
                if (!g_released && S.ok && now_s() - g_last_use.load() > (int64_t)g_idle_s) {
                    g_released = true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // let a call that raced the flag finish
                    free_all();
                    fprintf(stderr, "q4m_gpu: idle for %.0f s, GPU memory released (NPU/CPU path keeps serving; GPU re-initialises on the next request)\n", g_idle_s);
                }
            }
        });
    }
    return ok ? 1 : 0;
}

void q4m_gpu_shutdown(void) {
    g_stop = true;
    if (g_idle_th.joinable()) g_idle_th.join();
    g_stop = false;
    if (g_reinit_th.joinable()) g_reinit_th.join();
    if (S.verbose && S.ok) q4m_gpu_stats();
    free_all();
    g_L.clear(); g_dspecs.clear(); g_gspecs.clear(); g_released = false;
    fprintf(stderr, "q4m_gpu: shutdown, GPU memory released\n");
}

int q4m_gpu_batch(int il, const float* x, int T, const int* top, const float* topw, float* routed) {
    touch(); if (g_released.load()) { kick_reinit(); return 0; }
    if (!S.ok || il < 0 || il >= S.n || S.L[il].type_gate < 0 || T < S.batch_min) return 0;
    auto t0 = clk::now();
    const int p = il & 1, q = (il + 1) & 1;
    auto tw = clk::now();
    if (S.th.joinable()) S.th.join();                                   // the prefetch issued by the previous layer
    S.batch_wait_ms += ms_since(tw);
    auto tq = clk::now();
    if (S.st[p].il != il) { stage_prepare(il, p); stage_upload(p, il); } // not prefetched (first layer of a pass)
    const int nl = (il + 1) % S.n;
    if (S.L[nl].type_gate >= 0) { stage_prepare(nl, q); S.th = std::thread([nl, q] { stage_upload(q, nl); }); }
    else S.st[q].il = -1;
    S.b_prep_ms += ms_since(tq); tq = clk::now();
    Graph G; build_graph(G, S.st[p].g, S.st[p].u, S.st[p].d, T);
    if (!ggml_gallocr_alloc_graph(S.ga_batch, G.g)) { fprintf(stderr, "q4m_gpu: batch graph alloc failed T=%d\n", T); free_graph(G); return 0; }
    S.b_graph_ms += ms_since(tq); tq = clk::now();
    const size_t in_need = ((size_t)T * D + (size_t)T * TOPK * 2) * 4, out_need = (size_t)T * D * 4;
    if (g_in_cap < in_need) { if (g_in_buf) ggml_backend_buffer_free(g_in_buf); g_in_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), in_need); g_in_cap = g_in_buf ? in_need : 0; g_in = g_in_buf ? (uint8_t*)ggml_backend_buffer_get_base(g_in_buf) : nullptr; }
    if (g_out_cap < out_need) { if (g_out_buf) ggml_backend_buffer_free(g_out_buf); g_out_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), out_need); g_out_cap = g_out_buf ? out_need : 0; g_out = g_out_buf ? (uint8_t*)ggml_backend_buffer_get_base(g_out_buf) : nullptr; }
    const bool pin_io = g_in && g_out;
    if (pin_io) {
        memcpy(g_in, x, (size_t)T * D * 4); memcpy(g_in + (size_t)T * D * 4, top, (size_t)T * TOPK * 4); memcpy(g_in + (size_t)T * D * 4 + (size_t)T * TOPK * 4, topw, (size_t)T * TOPK * 4);
        ggml_backend_tensor_set_async(S.be, G.x, g_in, 0, (size_t)T * D * 4);
        ggml_backend_tensor_set_async(S.be, G.ids, g_in + (size_t)T * D * 4, 0, (size_t)T * TOPK * 4);
        ggml_backend_tensor_set_async(S.be, G.w, g_in + (size_t)T * D * 4 + (size_t)T * TOPK * 4, 0, (size_t)T * TOPK * 4);
    } else {
        ggml_backend_tensor_set(G.x, x, 0, (size_t)T * D * 4);
        ggml_backend_tensor_set(G.ids, top, 0, (size_t)T * TOPK * 4);
        ggml_backend_tensor_set(G.w, topw, 0, (size_t)T * TOPK * 4);
    }
    S.b_set_ms += ms_since(tq); tq = clk::now();
    ggml_backend_graph_compute_async(S.be, G.g);
    if (pin_io) { ggml_backend_tensor_get_async(S.be, G.out, g_out, 0, (size_t)T * D * 4); ggml_backend_synchronize(S.be); memcpy(routed, g_out, (size_t)T * D * 4); }
    else { ggml_backend_tensor_get(G.out, routed, 0, (size_t)T * D * 4); ggml_backend_synchronize(S.be); }
    free_graph(G);
    S.b_comp_ms += ms_since(tq); tq = clk::now();
    if (S.warm) warm_cache(il, p, top, T);
    S.b_warm_ms += ms_since(tq);
    S.batch_calls++; S.batch_tokens += T; S.batch_ms += ms_since(t0);
    return 1;
}

struct TokH { Cache* C; int which; };

int q4m_gpu_has_shared(int il) { return !g_released.load() && S.ok && il >= 0 && il < S.n && S.C[il].B > 0 && S.C[il].has_shared; }

int q4m_gpu_token_begin(int il, const float* x, float sgate, int shared, int* top, float* topw, int* n_cpu, void** handle) {
    *handle = nullptr; *n_cpu = TOPK;
    touch(); if (g_released.load()) { kick_reinit(); return 0; }
    S.tokens_all++;
    if (!S.ok || il < 0 || il >= S.n || S.C[il].B == 0) return 0;
    Cache& C = S.C[il]; const q4m_gpu_layer& l = S.L[il];
    const int which = (shared && C.has_shared) ? 1 : 0;
    TokGraph& G = C.tg[which];
    ++S.tick;
    int gk[TOPK], ck[TOPK], ng = 0, nc = 0;
    for (int k = 0; k < TOPK; k++) {
        const int s = C.slot_of[top[k]];
        if (s >= 0 && C.ready[s].load(std::memory_order_acquire)) { gk[ng++] = k; C.last[s] = S.tick; S.hits++; } else { ck[nc++] = k; S.misses++; }
    }
    int t2[TOPK]; float w2[TOPK]; int ids[TOPK]; float gw[TOPK];
    for (int i = 0; i < nc; i++) { t2[i] = top[ck[i]]; w2[i] = topw[ck[i]]; }
    for (int i = 0; i < ng; i++) { t2[nc + i] = top[gk[i]]; w2[nc + i] = topw[gk[i]]; ids[i] = C.slot_of[top[gk[i]]]; gw[i] = topw[gk[i]]; }
    for (int i = ng; i < TOPK; i++) { ids[i] = ng ? ids[0] : 0; gw[i] = 0.f; }   // padding computes a resident slot with weight 0
    for (int k = 0; k < TOPK; k++) { top[k] = t2[k]; topw[k] = w2[k]; }
    *n_cpu = nc;
    const bool launch = ng > 0 || which == 1;
    auto tl0 = clk::now();
    if (launch) {
        memcpy(C.xin, x, D * 4); memcpy(C.idin, ids, TOPK * 4); memcpy(C.win, gw, TOPK * 4); *C.sgin = sgate;
        ggml_backend_tensor_set_async(S.be, G.x, C.xin, 0, D * 4);
        ggml_backend_tensor_set_async(S.be, G.ids, C.idin, 0, TOPK * 4);
        ggml_backend_tensor_set_async(S.be, G.w, C.win, 0, TOPK * 4);
        if (which == 1) ggml_backend_tensor_set_async(S.be, G.sg, C.sgin, 0, 4);
        ggml_backend_graph_compute_async(S.be, G.graph);
        ggml_backend_tensor_get_async(S.be, G.out, C.res, 0, D * 4);
        S.tokens_gpu++;
    }
    S.tb_launch_ms += ms_since(tl0);
    auto tp0 = clk::now();
    // promote misses (routing-rank order) in the background; victims: LRU among ready slots not used by this token
    int np = 0;
    for (int i = 0; i < nc && np < S.promote; i++) {
        const int e = t2[i];
        if (C.slot_of[e] >= 0) continue;                      // already being uploaded
        int v = -1; uint64_t best = ~0ull;
        for (int s = 0; s < C.B; s++) if (C.last[s] != S.tick && C.last[s] < best && C.ready[s].load(std::memory_order_acquire)) { best = C.last[s]; v = s; }
        if (v < 0) break;
        if (C.expert_of[v] >= 0) C.slot_of[C.expert_of[v]] = -1;
        C.ready[v].store(0, std::memory_order_release);
        C.expert_of[v] = e; C.slot_of[e] = v; C.last[v] = S.tick;
        { std::lock_guard<std::mutex> lk(S.pm); S.pq.push_back({il, e, v}); }
        S.pcv.notify_one();
        np++; S.promos++;
    }
    S.tb_promo_ms += ms_since(tp0);
    if (!launch) return 0;
    static thread_local TokH h; h.C = &C; h.which = which; *handle = &h;
    return 1;
}

void q4m_gpu_token_end(void* handle, float* out) {
    if (!handle) return;
    auto t0 = clk::now();
    ggml_backend_synchronize(S.be);
    S.token_wait_ms += ms_since(t0);
    Cache& C = *((TokH*)handle)->C;
    for (int d = 0; d < D; d++) out[d] += C.res[d];
}


int q4m_gpu_dense_add(int id, int n_parts, const uint8_t* const* tiles, const int* rows, int K) {
    if (!S.ok || id < 0 || id > 4096) return 0;
    if ((int)S.dense.size() <= id) S.dense.resize(id + 1);
    State::Dense& Dn = S.dense[id];
    if (Dn.ok) return 1;
    if (!g_replaying) { DSpec d; d.id = id; d.tiles.assign(tiles, tiles + n_parts); d.rows.assign(rows, rows + n_parts); d.K = K; g_dspecs.push_back(d); }
    int N = 0; for (int i = 0; i < n_parts; i++) N += rows[i];
    ggml_init_params ip = {ggml_tensor_overhead() * 4, nullptr, true};
    Dn.cw = ggml_init(ip);
    Dn.W = ggml_new_tensor_2d(Dn.cw, GGML_TYPE_Q8_0, K, N);
    Dn.wbuf = ggml_backend_alloc_ctx_tensors(Dn.cw, S.be);
    if (!Dn.wbuf) { ggml_free(Dn.cw); Dn = State::Dense(); return 0; }
    const size_t row_bytes = (size_t)(K / 32) * 34;
    size_t row0 = 0;
    std::vector<uint8_t> tmp;
    for (int i = 0; i < n_parts; i++) {
        const int rbn = rows[i] / 32;
        for (int rb = 0; rb < rbn; rb += 64) {
            const int rb1 = std::min(rbn, rb + 64);
            tmp.resize((size_t)(rb1 - rb) * 32 * row_bytes);
            repack_q80(tiles[i], rows[i], K, tmp.data(), rb, rb1);
            ggml_backend_tensor_set(Dn.W, tmp.data(), (row0 + (size_t)rb * 32) * row_bytes, tmp.size());
        }
        row0 += rows[i];
    }
    Dn.N = N; Dn.K = K;
    ggml_init_params ip2 = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    Dn.g.cg = ggml_init(ip2);
    Dn.g.x = ggml_new_tensor_2d(Dn.g.cg, GGML_TYPE_F32, K, 1); ggml_set_input(Dn.g.x);
    Dn.g.out = ggml_mul_mat(Dn.g.cg, Dn.W, Dn.g.x); ggml_set_output(Dn.g.out);
    Dn.g.graph = ggml_new_graph(Dn.g.cg); ggml_build_forward_expand(Dn.g.graph, Dn.g.out);
    Dn.g.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(S.be));
    if (!ggml_gallocr_alloc_graph(Dn.g.ga, Dn.g.graph)) { fprintf(stderr, "q4m_gpu: dense graph alloc failed (id %d)\n", id); return 0; }
    Dn.pbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), (size_t)(K + N) * 4 + 256);
    if (!Dn.pbuf) return 0;
    Dn.xin = (float*)ggml_backend_buffer_get_base(Dn.pbuf); Dn.yout = Dn.xin + K + 16;
    Dn.ok = true;
    return 1;
}

int q4m_gpu_dense2_add(int id, const uint8_t* tdown, int Nd, int Kd, const uint8_t* tup, int Nu, int Ku, float scale) {
    if (!S.ok || id < 0 || id > 4096) return 0;
    if ((int)S.dense.size() <= id) S.dense.resize(id + 1);
    State::Dense& Dn = S.dense[id];
    if (Dn.ok) return 1;
    if (!g_replaying) { DSpec d; d.id = -id - 1; d.tiles = {tdown, tup}; d.rows = {Nd, Nu}; d.K = Kd; d.scale = scale; d.Ku = Ku; g_dspecs.push_back(d); }
    auto load_one = [&](ggml_context*& cw, ggml_backend_buffer_t& wbuf, ggml_tensor*& W, const uint8_t* tiles, int N, int K) -> bool {
        ggml_init_params ip = {ggml_tensor_overhead() * 4, nullptr, true};
        cw = ggml_init(ip);
        W = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, K, N);
        wbuf = ggml_backend_alloc_ctx_tensors(cw, S.be);
        if (!wbuf) return false;
        const size_t row_bytes = (size_t)(K / 32) * 34; std::vector<uint8_t> tmp;
        for (int rb = 0; rb < N / 32; rb += 64) {
            const int rb1 = std::min(N / 32, rb + 64);
            tmp.resize((size_t)(rb1 - rb) * 32 * row_bytes);
            repack_q80(tiles, N, K, tmp.data(), rb, rb1);
            ggml_backend_tensor_set(W, tmp.data(), (size_t)rb * 32 * row_bytes, tmp.size());
        }
        return true;
    };
    if (!load_one(Dn.cw, Dn.wbuf, Dn.W, tdown, Nd, Kd) || !load_one(Dn.cw2, Dn.wbuf2, Dn.W2, tup, Nu, Ku)) { return 0; }
    Dn.N = Nu; Dn.K = Kd;
    ggml_init_params ip2 = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    Dn.g.cg = ggml_init(ip2);
    Dn.g.x = ggml_new_tensor_2d(Dn.g.cg, GGML_TYPE_F32, Kd, 1); ggml_set_input(Dn.g.x);
    ggml_tensor* lo = ggml_silu(Dn.g.cg, ggml_scale(Dn.g.cg, ggml_mul_mat(Dn.g.cg, Dn.W, Dn.g.x), scale));
    Dn.g.out = ggml_mul_mat(Dn.g.cg, Dn.W2, lo); ggml_set_output(Dn.g.out);
    Dn.g.graph = ggml_new_graph(Dn.g.cg); ggml_build_forward_expand(Dn.g.graph, Dn.g.out);
    Dn.g.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(S.be));
    if (!ggml_gallocr_alloc_graph(Dn.g.ga, Dn.g.graph)) return 0;
    Dn.pbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), (size_t)(Kd + Nu) * 4 + 256);
    if (!Dn.pbuf) return 0;
    Dn.xin = (float*)ggml_backend_buffer_get_base(Dn.pbuf); Dn.yout = Dn.xin + Kd + 16;
    Dn.ok = true;
    return 1;
}

int q4m_gpu_dense_ready(int id) { return !g_released.load() && S.ok && id >= 0 && id < (int)S.dense.size() && S.dense[id].ok; }
void q4m_gpu_dense(int id, const float* x, float* y) {
    if (g_released.load() || !S.ok || id < 0 || id >= (int)S.dense.size() || !S.dense[id].ok) return;
    touch();
    auto t0 = clk::now();
    State::Dense& Dn = S.dense[id];
    memcpy(Dn.xin, x, (size_t)Dn.K * 4);
    ggml_backend_tensor_set_async(S.be, Dn.g.x, Dn.xin, 0, (size_t)Dn.K * 4);
    ggml_backend_graph_compute_async(S.be, Dn.g.graph);
    ggml_backend_tensor_get_async(S.be, Dn.g.out, Dn.yout, 0, (size_t)Dn.N * 4);
    ggml_backend_synchronize(S.be);
    memcpy(y, Dn.yout, (size_t)Dn.N * 4);
    S.dense_ms += ms_since(t0); S.dense_calls++;
}


int q4m_gpu_gdn_add(int il, int id_in, int id_out, const uint16_t* conv_bf16, const float* ssm_a, const float* dt_bias, const uint16_t* norm_bf16) {
    if (!S.ok || il < 0 || il > 255) return 0;
    if (id_in < 0 || id_out < 0 || id_in >= (int)S.dense.size() || id_out >= (int)S.dense.size() || !S.dense[id_in].ok || !S.dense[id_out].ok) return 0;
    std::lock_guard<std::mutex> lk(g_gdn_m);
    if ((int)g_gdn.size() <= il) g_gdn.resize(il + 1);
    Gdn& d = g_gdn[il];
    if (d.ok) return 1;
    if (!g_replaying) g_gspecs.push_back({il, id_in, id_out, conv_bf16, ssm_a, dt_bias, norm_bf16});
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    d.cw = ggml_init(ip);
    d.cvw = ggml_new_tensor_2d(d.cw, GGML_TYPE_F32, 4, G_CH);
    d.sa = ggml_new_tensor_1d(d.cw, GGML_TYPE_F32, G_HV); d.dtb = ggml_new_tensor_1d(d.cw, GGML_TYPE_F32, G_HV);
    d.nrm = ggml_new_tensor_1d(d.cw, GGML_TYPE_F32, G_DH);
    d.st = ggml_new_tensor_3d(d.cw, GGML_TYPE_F32, G_DH, G_DH, G_HV);
    d.rg = ggml_new_tensor_2d(d.cw, GGML_TYPE_F32, 3, G_CH);
    d.wbuf = ggml_backend_alloc_ctx_tensors(d.cw, S.be);
    if (!d.wbuf) { ggml_free(d.cw); d = Gdn(); return 0; }
    { std::vector<float> w((size_t)4 * G_CH); for (size_t i = 0; i < w.size(); i++) w[i] = bf16f(conv_bf16[i]);   // host tap-major [4][CH] == ne0=4 fastest? no: tensor [tap fastest][ch]
      std::vector<float> w2((size_t)4 * G_CH); for (int tp = 0; tp < 4; tp++) for (int ch = 0; ch < G_CH; ch++) w2[(size_t)ch * 4 + tp] = w[(size_t)tp * G_CH + ch];
      ggml_backend_tensor_set(d.cvw, w2.data(), 0, w2.size() * 4); }
    ggml_backend_tensor_set(d.sa, ssm_a, 0, G_HV * 4); ggml_backend_tensor_set(d.dtb, dt_bias, 0, G_HV * 4);
    { float n[G_DH]; for (int i = 0; i < G_DH; i++) n[i] = bf16f(norm_bf16[i]); ggml_backend_tensor_set(d.nrm, n, 0, sizeof(n)); }
    { std::vector<float> z((size_t)G_HV * G_DH * G_DH, 0.f); ggml_backend_tensor_set(d.st, z.data(), 0, z.size() * 4);
      std::vector<float> z2((size_t)3 * G_CH, 0.f); ggml_backend_tensor_set(d.rg, z2.data(), 0, z2.size() * 4); }
    const float f = 4;
    ggml_init_params ip2 = {ggml_tensor_overhead() * 96 + ggml_graph_overhead(), nullptr, true};
    ggml_context* c = d.cg = ggml_init(ip2);
    d.x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, 1); ggml_set_input(d.x);
    ggml_tensor* y = ggml_mul_mat(c, S.dense[id_in].W, d.x);                                   // [qkv 8192 | z 4096 | alpha 32 | beta 32]
    ggml_tensor* qkv = ggml_view_2d(c, y, 1, G_CH, 4, 0);
    ggml_tensor* sx = ggml_concat(c, d.rg, qkv, 0);                                           // [4, CH] oldest .. newest
    ggml_tensor* cv = ggml_silu(c, ggml_ssm_conv(c, sx, d.cvw));                              // [CH, 1]
    ggml_tensor* qk = ggml_view_2d(c, cv, G_DH, 32, G_DH * 4, 0);                              // 16 q heads then 16 k heads
    qk = ggml_scale(c, ggml_rms_norm(c, qk, 1e-6f / G_DH), 1.0f / sqrtf((float)G_DH));       // x / sqrt(sum x^2 + eps)
    auto expand = [&](size_t off) {                                                           // 16 heads -> 32, interleaved (v head j uses head j/2)
        ggml_tensor* h = ggml_cont(c, ggml_view_2d(c, qk, G_DH, 16, G_DH * 4, off));
        h = ggml_repeat_4d(c, ggml_reshape_3d(c, h, G_DH, 1, 16), G_DH, 2, 16, 1);
        return ggml_reshape_4d(c, ggml_cont(c, h), G_DH, G_HV, 1, 1);
    };
    ggml_tensor* q32 = expand(0); ggml_tensor* k32 = expand((size_t)16 * G_DH * 4);
    ggml_tensor* v = ggml_reshape_4d(c, ggml_view_2d(c, cv, G_DH, 32, G_DH * 4, (size_t)2 * 2048 * 4), G_DH, G_HV, 1, 1);
    ggml_tensor* al = ggml_view_1d(c, y, G_HV, (size_t)(G_CH + G_GVD) * 4);
    ggml_tensor* be = ggml_view_1d(c, y, G_HV, (size_t)(G_CH + G_GVD + G_HV) * 4);
    ggml_tensor* g = ggml_reshape_4d(c, ggml_mul(c, ggml_softplus(c, ggml_add(c, al, d.dtb)), d.sa), 1, G_HV, 1, 1);
    ggml_tensor* b = ggml_reshape_4d(c, ggml_sigmoid(c, be), 1, G_HV, 1, 1);
    ggml_tensor* dn = ggml_gated_delta_net_ext(c, q32, k32, v, g, b, d.st, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor* attn = ggml_view_2d(c, dn, G_DH, G_HV, G_DH * 4, 0);
    ggml_tensor* nst = ggml_view_1d(c, dn, (int64_t)G_DH * G_DH * G_HV, (size_t)G_DH * G_HV * 4);
    ggml_tensor* cpy_st = ggml_cpy(c, nst, ggml_view_1d(c, d.st, (int64_t)G_DH * G_DH * G_HV, 0));
    ggml_tensor* z = ggml_view_2d(c, y, G_DH, G_HV, G_DH * 4, (size_t)G_CH * 4);
    ggml_tensor* o = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, ggml_cont(c, attn), 1e-6f), d.nrm), ggml_sigmoid(c, ggml_cont(c, z)));
    d.out = ggml_mul_mat(c, S.dense[id_out].W, ggml_reshape_2d(c, ggml_cont(c, o), G_GVD, 1)); ggml_set_output(d.out);
    ggml_tensor* cpy_rg = ggml_cpy(c, ggml_view_2d(c, sx, 3, G_CH, sx->nb[1], 4), d.rg);
    (void)f;
    d.graph = ggml_new_graph(c);
    ggml_build_forward_expand(d.graph, d.out); ggml_build_forward_expand(d.graph, cpy_st); ggml_build_forward_expand(d.graph, cpy_rg);
    d.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(S.be));
    if (!ggml_gallocr_alloc_graph(d.ga, d.graph)) { fprintf(stderr, "q4m_gpu: gdn graph alloc failed (layer %d)\n", il); return 0; }
    d.pbuf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), (size_t)2 * D * 4 + 256);
    if (!d.pbuf) return 0;
    d.xin = (float*)ggml_backend_buffer_get_base(d.pbuf); d.yout = d.xin + D + 16;
    d.pos = -1; d.dirty = false; d.ok = true;
    return 1;
}

// One decode token of GDN layer il on the GPU: out[D] = out_proj(gate(delta(conv(in_proj(x))))). pos = position of this token; hS/hR = the host copies
// of the layer's delta state / conv ring (valid at pos; used to (re)load the GPU state when it is not in sync). Returns 1 when done, 0 = run it on the host.
int q4m_gpu_gdn_step(int il, int64_t pos, float* hS, float* hR, const float* x, float* out) {
    if (g_released.load() || !S.ok || il < 0 || il >= (int)g_gdn.size() || !g_gdn[il].ok) return 0;
    touch();
    std::lock_guard<std::mutex> lk(g_gdn_m);
    Gdn& d = g_gdn[il]; if (!d.ok) return 0;
    d.hS = hS; d.hR = hR;
    if (d.pos != pos) { gdn_upload(d, pos, hS, hR); d.dirty = false; }
    memcpy(d.xin, x, (size_t)D * 4);
    ggml_backend_tensor_set_async(S.be, d.x, d.xin, 0, (size_t)D * 4);
    ggml_backend_graph_compute_async(S.be, d.graph);
    ggml_backend_tensor_get_async(S.be, d.out, d.yout, 0, (size_t)D * 4);
    ggml_backend_synchronize(S.be);
    memcpy(out, d.yout, (size_t)D * 4);
    d.pos = pos + 1; d.dirty = true;
    return 1;
}
// Write the GPU-resident state of layer il back to the host copies (no-op when clean). invalidate != 0: the host is about to change it, drop the GPU copy.
void q4m_gpu_gdn_flush(int il, float* hS, float* hR, int invalidate) {
    std::lock_guard<std::mutex> lk(g_gdn_m);
    if (il < 0 || il >= (int)g_gdn.size() || !g_gdn[il].ok) return;
    Gdn& d = g_gdn[il];
    if (hS) d.hS = hS; if (hR) d.hR = hR;
    gdn_download(d);
    if (invalidate) { d.pos = -1; d.dirty = false; }
}
int q4m_gpu_gdn_ready(int il) { return !g_released.load() && S.ok && il >= 0 && il < (int)g_gdn.size() && g_gdn[il].ok; }

void q4m_gpu_stats(void) {
    if (!S.ok) return;
    const double tot = (double)(S.hits + S.misses);
    fprintf(stderr, "q4m_gpu stats: decode lookups %llu hits %llu (%.1f%%), promotions %llu, tokens with GPU part %llu/%llu, wait for GPU %.1f ms total\n",
            (unsigned long long)tot, (unsigned long long)S.hits, tot ? 100.0 * S.hits / tot : 0.0, (unsigned long long)S.promos,
            (unsigned long long)S.tokens_gpu, (unsigned long long)S.tokens_all, S.token_wait_ms);
    fprintf(stderr, "q4m_gpu stats: dense calls %llu, %.1f ms total (%.3f ms/call)\n", (unsigned long long)S.dense_calls, S.dense_ms, S.dense_calls ? S.dense_ms / S.dense_calls : 0.0);
    fprintf(stderr, "q4m_gpu stats: token_begin: launch %.1f ms, promotions %.1f ms (host-blocking), total over all calls\n", S.tb_launch_ms, S.tb_promo_ms);
    fprintf(stderr, "q4m_gpu stats: cache warmed from prefill %llu times\n", (unsigned long long)S.warmed);
    fprintf(stderr, "q4m_gpu stats: batch phases ms: prepare+prefetch-start %.0f, graph build+alloc %.0f, input upload %.0f, compute+output %.0f, cache warm %.0f\n", S.b_prep_ms, S.b_graph_ms, S.b_set_ms, S.b_comp_ms, S.b_warm_ms);
    fprintf(stderr, "q4m_gpu stats: batch calls %llu, tokens %llu, total %.0f ms (%.0f ms waiting for the upload thread)\n",
            (unsigned long long)S.batch_calls, (unsigned long long)S.batch_tokens, S.batch_ms, S.batch_wait_ms);
}

}  // extern "C"

static void kick_reinit() {
    if (now_s() < g_next_retry.load()) return;
    if (g_reinit_busy.exchange(true)) return;
    if (g_reinit_th.joinable()) g_reinit_th.join();
    g_reinit_th = std::thread([] {
        const bool ok = init_core();
        if (ok) {
            g_replaying = true;
            for (const auto& d : g_dspecs) {
                if (d.id < 0) q4m_gpu_dense2_add(-d.id - 1, d.tiles[0], d.rows[0], d.K, d.tiles[1], d.rows[1], d.Ku, d.scale);
                else q4m_gpu_dense_add(d.id, (int)d.tiles.size(), d.tiles.data(), d.rows.data(), d.K);
            }
            for (const auto& g : g_gspecs) q4m_gpu_gdn_add(g.il, g.id_in, g.id_out, g.conv, g.a, g.dt, g.nrm);
            g_replaying = false;
            touch(); g_released = false;
            fprintf(stderr, "q4m_gpu: GPU path re-initialised after idle\n");
        } else g_next_retry.store(now_s() + 30);
        g_reinit_busy = false;
    });
}
