// PPO for the player of actor.hpp on the CPU. Most inputs and half the hidden units are zero, so going through the
// non-zero ones by hand is about twenty times faster than a GPU that a game is using at the same time.
#pragma once
#include "actor.hpp"
#include <array>
#include <cstddef>
#include <functional>
#include <memory>

namespace wb {

typedef ShopWeights<S_DIM> ShopW;
typedef Mlp<D_DIM> DrawW;

// What a pass through a network leaves behind for the way back; lists of the units that are not zero
struct ShopPass {
    alignas(32) float a[256], b[256], e[SLOTS][128], top[128], m[SHELF][128], z[SHELF + 2];
    int na, nb, nt, ne[SHELF], ia[257], ib[257], it[129], ie[SHELF][129];
};
struct Row { int n, at[std::max(S_DIM, D_DIM) + 1]; };      // the inputs that are not zero

inline void offer_in(const ShopW& w, const float* o, float* e) {      // o: key, 8 numbers
    axpy(e, w.o1[(int)o[0]], 1, w.e);
    for (int j = 0; j < 8; j++) if (o[1 + j] != 0) axpy(e, w.o1[N_KEYS + j], o[1 + j], w.e);
}
// One row of the shop (SHOP_ROW floats). heads: also score the slots
inline void forward(const ShopW& w, const float* row, const Row& in, ShopPass& c, bool heads) {
    memcpy(c.a, w.b1, sizeof(float) * w.h);
    add_rows(c.a, w.s1[0], 256, row, in.at, in.n, w.h); relu(c.a, w.h);
    c.na = nonzero(c.a, w.h, c.ia);
    memcpy(c.b, w.b2, sizeof(float) * w.h);
    add_rows(c.b, w.s2[0], 256, c.a, c.ia, c.na, w.h); relu(c.b, w.h);
    c.nb = nonzero(c.b, w.h, c.ib);
    for (int k = 0; k < SLOTS; k++) {
        memcpy(c.e[k], w.bo, sizeof(float) * w.e);
        if (k < SHELF && row[S_DIM + 9 * k] >= 0) offer_in(w, row + S_DIM + 9 * k, c.e[k]);
        relu(c.e[k], w.e);
    }
    memcpy(c.top, c.e[0], sizeof(float) * w.e);
    for (int k = 1; k < SLOTS; k++) for (int j = 0; j < w.e; j += 8) _mm256_store_ps(c.top + j, _mm256_max_ps(_mm256_load_ps(c.top + j), _mm256_load_ps(c.e[k] + j)));
    c.nt = nonzero(c.top, w.e, c.it);
    if (heads) {
        alignas(32) float base[128];
        memcpy(base, w.bm, sizeof(float) * w.e);
        add_rows(base, w.ms[0], 128, c.b, c.ib, c.nb, w.e);
        add_rows(base, w.mt[0], 128, c.top, c.it, c.nt, w.e);
        for (int k = 0; k < SHELF; k++) {
            if (row[S_DIM + 9 * k] < 0) { c.z[k] = 0; continue; }      // nothing there to buy
            c.ne[k] = nonzero(c.e[k], w.e, c.ie[k]);
            memcpy(c.m[k], base, sizeof(float) * w.e);
            add_rows(c.m[k], w.mo[0], 128, c.e[k], c.ie[k], c.ne[k], w.e); relu(c.m[k], w.e);
            c.z[k] = w.sb + dot(w.sw, c.m[k], w.e);
        }
    }
    for (int k = 0; k < 2; k++) c.z[SHELF + k] = w.ob[k] + dot(w.ow[k], c.b, w.h) + dot(w.ow[k] + w.h, c.top, w.e);
}

inline __m256 live(const float* x) { return _mm256_cmp_ps(_mm256_loadu_ps(x), _mm256_setzero_ps(), _CMP_GT_OQ); }
inline void only_live(float* d, const float* x, int n) { for (int k = 0; k < n; k += 8) _mm256_storeu_ps(d + k, _mm256_and_ps(live(x + k), _mm256_loadu_ps(d + k))); }
// row k of g += x[k] * d for the k in at[0..m)
inline void add_outer(float* g, int stride, const float* x, const float* d, const int* at, int m, int n) { for (int i = 0; i < m; i++) axpy(g + (size_t)at[i] * stride, d, x[at[i]], n); }

// Adds to g the gradient for d[k] = dLoss / dz[k]
inline void backward(const ShopW& w, const float* row, const Row& in, const ShopPass& c, const float* d, ShopW& g) {
    alignas(32) float db[256] = {}, da[256] = {}, de[SLOTS][128] = {}, dtop[128] = {}, base[128] = {}, dm[128];
    bool any = false;
    for (int k = 0; k < SHELF; k++) if (d[k] != 0) {
        any = true;
        g.sb += d[k]; axpy(g.sw, c.m[k], d[k], w.e);
        const __m256 q = _mm256_set1_ps(d[k]);
        for (int j = 0; j < w.e; j += 8) _mm256_store_ps(dm + j, _mm256_and_ps(live(c.m[k] + j), _mm256_mul_ps(q, _mm256_loadu_ps(w.sw + j))));
        axpy(base, dm, 1, w.e);
        add_outer(g.mo[0], 128, c.e[k], dm, c.ie[k], c.ne[k], w.e);
        dot_rows(de[k], w.mo[0], 128, dm, c.ie[k], c.ne[k], w.e);
    }
    if (any) {
        axpy(g.bm, base, 1, w.e);
        add_outer(g.ms[0], 128, c.b, base, c.ib, c.nb, w.e); dot_rows(db, w.ms[0], 128, base, c.ib, c.nb, w.e);
        add_outer(g.mt[0], 128, c.top, base, c.it, c.nt, w.e); dot_rows(dtop, w.mt[0], 128, base, c.it, c.nt, w.e);
    }
    for (int k = 0; k < 2; k++) if (float q = d[SHELF + k]) {
        g.ob[k] += q; axpy(g.ow[k], c.b, q, w.h); axpy(g.ow[k] + w.h, c.top, q, w.e);
        axpy(db, w.ow[k], q, w.h); axpy(dtop, w.ow[k] + w.h, q, w.e);
    }
    for (int j = 0; j < w.e; j += 8) {      // the maximum came from the first slot that has it
        __m256 left = _mm256_and_ps(live(c.top + j), _mm256_load_ps(dtop + j)); const __m256 top = _mm256_load_ps(c.top + j);
        for (int k = 0; k < SLOTS; k++) {
            const __m256 here = _mm256_cmp_ps(_mm256_load_ps(c.e[k] + j), top, _CMP_EQ_OQ);
            _mm256_store_ps(de[k] + j, _mm256_add_ps(_mm256_load_ps(de[k] + j), _mm256_and_ps(here, left))); left = _mm256_andnot_ps(here, left);
        }
    }
    for (int k = 0; k < SLOTS; k++) {
        const float* o = row + S_DIM + 9 * k;
        only_live(de[k], c.e[k], w.e);
        axpy(g.bo, de[k], 1, w.e);
        if (k < SHELF && o[0] >= 0) { axpy(g.o1[(int)o[0]], de[k], 1, w.e); for (int j = 0; j < 8; j++) if (o[1 + j] != 0) axpy(g.o1[N_KEYS + j], de[k], o[1 + j], w.e); }
    }
    only_live(db, c.b, w.h);
    axpy(g.b2, db, 1, w.h);
    add_outer(g.s2[0], 256, c.a, db, c.ia, c.na, w.h); dot_rows(da, w.s2[0], 256, db, c.ia, c.na, w.h);
    axpy(g.b1, da, 1, w.h);
    add_outer(g.s1[0], 256, row, da, in.at, in.n, w.h);
}

struct DrawPass { alignas(32) float u[256], v[64]; int n, at[257]; };
inline float forward(const DrawW& w, const float* x, const Row& in, DrawPass& c) {
    memcpy(c.u, w.c1, sizeof(float) * w.a);
    add_rows(c.u, w.w1[0], 256, x, in.at, in.n, w.a); relu(c.u, w.a);
    c.n = nonzero(c.u, w.a, c.at);
    memcpy(c.v, w.c2, sizeof(float) * w.b);
    add_rows(c.v, w.w2[0], 64, c.u, c.at, c.n, w.b); relu(c.v, w.b);
    return w.c3 + dot(w.w3, c.v, w.b);
}
inline void backward(const DrawW& w, const float* x, const Row& in, const DrawPass& c, float d, DrawW& g) {
    alignas(32) float dv[64] = {}, du[256] = {};
    g.c3 += d; axpy(g.w3, c.v, d, w.b);
    axpy(dv, w.w3, d, w.b); only_live(dv, c.v, w.b);
    axpy(g.c2, dv, 1, w.b);
    add_outer(g.w2[0], 64, c.u, dv, c.at, c.n, w.b); dot_rows(du, w.w2[0], 64, dv, c.at, c.n, w.b);
    axpy(g.c1, du, 1, w.a);
    add_outer(g.w1[0], 256, x, du, in.at, in.n, w.a);
}

struct Brains { ShopW shop, shop_v; DrawW draw, draw_v; };      // the player and its critics; the critic of the shop is its output 5

struct NoTiny {      // numbers below 1e-38 count as zero here: the processor is a hundred times slower with them
    unsigned old = _mm_getcsr(); NoTiny() { _mm_setcsr(old | 0x8040); } ~NoTiny() { _mm_setcsr(old); }
};

struct Learner {
    Brains w, m1, m2; long long t = 0;
    std::vector<std::unique_ptr<Brains>> grad;

    template <class F> static void parts(F f) {      // the float arrays inside Brains, without the sizes
        f(offsetof(Brains, shop) + offsetof(ShopW, s1), sizeof(ShopW) - offsetof(ShopW, s1));
        f(offsetof(Brains, shop_v) + offsetof(ShopW, s1), sizeof(ShopW) - offsetof(ShopW, s1));
        f(offsetof(Brains, draw) + offsetof(DrawW, w1), sizeof(DrawW) - offsetof(DrawW, w1));
        f(offsetof(Brains, draw_v) + offsetof(DrawW, w1), sizeof(DrawW) - offsetof(DrawW, w1));
    }
    static float* at(Brains& b, size_t off) { return (float*)((char*)&b + off); }
};

struct Batch { const float *shop, *draw; const int32_t* step; const float *logp, *adv, *ret; };      // see rollout() in api.cpp
struct Hyper { float lr, clip, ent, ent_draw, max_norm; int32_t batch, epochs, threads, teach; uint64_t seed; };

// Loss of one step, gradient into g; s: kl, entropy, value loss, policy loss, steps seen by a critic
inline void one(const Brains& w, const Batch& b, const Hyper& h, int i, bool critic, Brains& g, double* s) {
    const int32_t* t = b.step + 4 * (size_t)i;
    if (t[0] == 0) {
        const float* x = b.shop + (size_t)t[3] * SHOP_ROW; ShopPass c; Row in; in.n = nonzero(x, S_DIM, in.at);
        forward(w.shop, x, in, c, true);
        double p[SHELF + 2] = {}, l[SHELF + 2] = {}, top = -1e30, sum = 0, H = 0;      // chances and their logarithms
        for (int k = 0; k < SHELF + 2; k++) if (t[2] >> k & 1) top = std::max(top, (double)c.z[k]);
        for (int k = 0; k < SHELF + 2; k++) if (t[2] >> k & 1) sum += p[k] = std::exp(c.z[k] - top);
        const double all = top + std::log(sum);
        for (int k = 0; k < SHELF + 2; k++) if (t[2] >> k & 1) { p[k] /= sum; l[k] = c.z[k] - all; H -= p[k] * l[k]; }
        double lp = l[t[1]], r = std::exp(lp - b.logp[i]), a = b.adv[i], k0;      // k0 = -dLoss / dlogp
        if (h.teach) { k0 = 1; s[3] -= lp; }
        else { bool cut = a > 0 ? r > 1 + h.clip : r < 1 - h.clip; k0 = cut ? 0 : r * a; s[3] -= std::min(r * a, std::max(1.0 - h.clip, std::min(1.0 + h.clip, r)) * a); s[0] += r - 1 - (lp - b.logp[i]); }
        float d[SHELF + 2];
        for (int k = 0; k < SHELF + 2; k++) d[k] = !(t[2] >> k & 1) ? 0 : (float)(k0 * (p[k] - (k == t[1])) + h.ent * p[k] * (l[k] + H));
        s[1] += H;
        for (float& q : d) if (std::fabs(q) < 1e-4f) q = 0;      // most choices are clear: nothing to learn, half the time saved
        for (float q : d) if (q != 0) { backward(w.shop, x, in, c, d, g.shop); break; }
        if (!critic) return;
        s[4]++;
        forward(w.shop_v, x, in, c, false);
        double v = 1 / (1 + std::exp(-(double)c.z[SHELF])), y = b.ret[i];
        s[2] -= y * std::log(std::max(v, 1e-9)) + (1 - y) * std::log(std::max(1 - v, 1e-9));
        float dv[SHELF + 2] = {}; dv[SHELF] = (float)(v - y);
        backward(w.shop_v, x, in, c, dv, g.shop_v);
    } else {
        const float* x = b.draw + (size_t)t[3] * D_DIM; DrawPass c; Row in; in.n = nonzero(x, D_DIM, in.at);
        double q = 1 / (1 + std::exp(-(double)forward(w.draw, x, in, c)));
        q = std::min(std::max(q, 1e-7), 1 - 1e-7);
        double lp = std::log(t[1] ? q : 1 - q), r = std::exp(lp - b.logp[i]), a = b.adv[i], k0;
        if (h.teach) { k0 = 1; s[3] -= lp; }
        else { bool cut = a > 0 ? r > 1 + h.clip : r < 1 - h.clip; k0 = cut ? 0 : r * a; s[3] -= std::min(r * a, std::max(1.0 - h.clip, std::min(1.0 + h.clip, r)) * a); s[0] += r - 1 - (lp - b.logp[i]); }
        backward(w.draw, x, in, c, (float)(k0 * (q - t[1]) + h.ent_draw * q * (1 - q) * std::log(q / (1 - q))), g.draw);
        if (!critic) return;
        s[4]++;
        double v = 1 / (1 + std::exp(-(double)forward(w.draw_v, x, in, c))), y = b.ret[i];
        s[2] -= y * std::log(std::max(v, 1e-9)) + (1 - y) * std::log(std::max(1 - v, 1e-9));
        backward(w.draw_v, x, in, c, (float)(v - y), g.draw_v);
    }
}

typedef void (*Each)(int, int, const std::function<void(int, int)>&);      // parallel(n, threads, f(k, thread))

// With several epochs the critics see every step in every other one. stats: mean kl, entropy (shop), value loss, policy loss, gradient norm
inline void learn(Learner& L, const Batch& b, int n, const Hyper& h, Each each, double* stats) {
    NoTiny z;
    while ((int)L.grad.size() < h.threads) L.grad.emplace_back(new Brains());
    std::vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
    Rng r; r.seed_fast(h.seed);
    std::vector<std::array<double, 5>> s(h.threads); for (auto& q : s) q.fill(0);
    double norm_sum = 0; long long done = 0; int steps = 0;
    for (int ep = 0; ep < h.epochs; ep++) {
        for (int i = n - 1; i > 0; i--) std::swap(order[i], order[r.next64() % (uint64_t)(i + 1)]);
        const int nb = std::max(1, n / h.batch);
        for (int q = 0; q < nb; q++) {
            const int lo = (int)((long long)n * q / nb), hi = (int)((long long)n * (q + 1) / nb), m = hi - lo;
            each(h.threads, h.threads, [&](int k, int) { Learner::parts([&](size_t off, size_t len) { memset((char*)L.grad[k].get() + off, 0, len); }); });
            each((m + 127) / 128, h.threads, [&](int k, int th) { NoTiny z; for (int i = lo + 128 * k; i < std::min(hi, lo + 128 * k + 128); i++) one(L.w, b, h, order[i], h.epochs < 2 || (order[i] + ep) % 2 == 0, *L.grad[th], s[th].data()); });
            double sq = 0;
            Learner::parts([&](size_t off, size_t len) {
                float* g = Learner::at(*L.grad[0], off); const int c = (int)(len / sizeof(float));
                for (int k = 1; k < h.threads; k++) { const float* x = Learner::at(*L.grad[k], off); for (int i = 0; i < c; i++) g[i] += x[i]; }
                double v = 0; for (int i = 0; i < c; i++) { g[i] /= m; v += (double)g[i] * g[i]; }
                sq += v;
            });
            const double norm = std::sqrt(sq), cut = norm > h.max_norm ? h.max_norm / norm : 1;
            norm_sum += norm; steps++; L.t++; done += m;
            const float lr = (float)(h.lr * std::sqrt(1 - std::pow(0.999, (double)L.t)) / (1 - std::pow(0.9, (double)L.t))), f = (float)cut;
            Learner::parts([&](size_t off, size_t len) {
                const float* g = Learner::at(*L.grad[0], off); float *w = Learner::at(L.w, off), *a = Learner::at(L.m1, off), *v = Learner::at(L.m2, off);
                for (int i = 0, c = (int)(len / sizeof(float)); i < c; i++) {
                    const float x = g[i] * f;
                    a[i] = 0.9f * a[i] + 0.1f * x; v[i] = 0.999f * v[i] + 0.001f * x * x;
                    w[i] -= lr * a[i] / (std::sqrt(v[i]) + 1e-6f);
                }
            });
        }
    }
    double seen = 0; for (auto& q : s) seen += q[4];
    for (int k = 0; k < 4; k++) { stats[k] = 0; for (auto& q : s) stats[k] += q[k] / (k == 2 ? std::max(1.0, seen) : (double)done); }
    stats[4] = norm_sum / steps;
}

}  // namespace wb
