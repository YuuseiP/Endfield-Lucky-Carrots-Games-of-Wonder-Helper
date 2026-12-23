// The functions wb/native.py calls. Plain C types only.
#include "search.hpp"
#include "learn.hpp"
#include <thread>
#include <atomic>
#include <vector>
#include <memory>
#include <windows.h>

using namespace wb;
#define API extern "C" __declspec(dllexport)

static const bool LOWER = (on_thread = [] { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL); }, true);
static std::vector<std::unique_ptr<Net>> NETS;
static std::vector<std::unique_ptr<ValueNet>> VALUES;

// w: s1, b1, s2, b2, o1, bo, mix, bm, slot, sb, other, ob as float32 rows in torch's (out, in) layout
template <int SD> static void fill(ShopWeights<SD>* n, int h, int e, const float** w) {
    memset(n, 0, sizeof *n);
    n->h = h; n->e = e;
    for (int r = 0; r < h; r++) { for (int c = 0; c < SD; c++) n->s1[c][r] = w[0][r * SD + c]; n->b1[r] = w[1][r]; }
    for (int r = 0; r < h; r++) { for (int c = 0; c < h; c++) n->s2[c][r] = w[2][r * h + c]; n->b2[r] = w[3][r]; }
    for (int r = 0; r < e; r++) { for (int c = 0; c < OFFER_DIM; c++) n->o1[c][r] = w[4][r * OFFER_DIM + c]; n->bo[r] = w[5][r]; }
    int m = h + 2 * e;
    for (int r = 0; r < e; r++) {
        for (int c = 0; c < h; c++) n->ms[c][r] = w[6][r * m + c];
        for (int c = 0; c < e; c++) { n->mo[c][r] = w[6][r * m + h + c]; n->mt[c][r] = w[6][r * m + h + e + c]; }
        n->bm[r] = w[7][r]; n->sw[r] = w[8][r];
    }
    n->sb = w[9][0];
    for (int k = 0; k < 2; k++) { for (int c = 0; c < h + e; c++) n->ow[k][c] = w[10][k * (h + e) + c]; n->ob[k] = w[11][k]; }
}
// w1, b1, w2, b2, w3, b3
template <int DIM> static void fill(Mlp<DIM>* n, int a, int b, const float** w) {
    memset(n, 0, sizeof *n); n->a = a; n->b = b;
    for (int r = 0; r < a; r++) { for (int c = 0; c < DIM; c++) n->w1[c][r] = w[0][r * DIM + c]; n->c1[r] = w[1][r]; }
    for (int r = 0; r < b; r++) { for (int c = 0; c < a; c++) n->w2[c][r] = w[2][r * a + c]; n->c2[r] = w[3][r]; n->w3[r] = w[4][r]; }
    n->c3 = w[5][0];
}
API int add_net(int h, int e, const float** w) {
    NETS.emplace_back(new Net()); fill(NETS.back().get(), h, e, w);
    return (int)NETS.size() - 1;
}
// the learned player: 12 arrays for the shop, 6 for drawing. `at` < 0 adds one, otherwise replaces that one
static std::vector<std::unique_ptr<Actor>> ACTORS;
API int set_actor(int at, int h, int e, int a, int b, const float** w) {
    if (at < 0) { at = (int)ACTORS.size(); ACTORS.emplace_back(new Actor()); }
    fill(&ACTORS[at]->shop, h, e, w); fill(&ACTORS[at]->draw, a, b, w + 12);
    return at;
}
// the same arrays back out; dims: h, e, a, b
API void get_actor(int at, int32_t* dims, float** w) {
    const auto& n = ACTORS[at]->shop; const auto& d = ACTORS[at]->draw; const int h = n.h, e = n.e, m = h + 2 * e;
    dims[0] = h; dims[1] = e; dims[2] = d.a; dims[3] = d.b;
    if (!w) return;
    for (int r = 0; r < h; r++) { for (int c = 0; c < S_DIM; c++) w[0][r * S_DIM + c] = n.s1[c][r]; w[1][r] = n.b1[r]; }
    for (int r = 0; r < h; r++) { for (int c = 0; c < h; c++) w[2][r * h + c] = n.s2[c][r]; w[3][r] = n.b2[r]; }
    for (int r = 0; r < e; r++) {
        for (int c = 0; c < OFFER_DIM; c++) w[4][r * OFFER_DIM + c] = n.o1[c][r];
        for (int c = 0; c < h; c++) w[6][r * m + c] = n.ms[c][r];
        for (int c = 0; c < e; c++) { w[6][r * m + h + c] = n.mo[c][r]; w[6][r * m + h + e + c] = n.mt[c][r]; }
        w[5][r] = n.bo[r]; w[7][r] = n.bm[r]; w[8][r] = n.sw[r];
    }
    w[9][0] = n.sb;
    for (int k = 0; k < 2; k++) { for (int c = 0; c < h + e; c++) w[10][k * (h + e) + c] = n.ow[k][c]; w[11][k] = n.ob[k]; }
    for (int r = 0; r < d.a; r++) { for (int c = 0; c < D_DIM; c++) w[12][r * D_DIM + c] = d.w1[c][r]; w[13][r] = d.c1[r]; }
    for (int r = 0; r < d.b; r++) { for (int c = 0; c < d.a; c++) w[14][r * d.a + c] = d.w2[c][r]; w[15][r] = d.c2[r]; w[16][r] = d.w3[r]; }
    w[17][0] = d.c3;
}
API void actor_dims(int32_t* out) { out[0] = S_DIM; out[1] = D_DIM; out[2] = SHOP_ROW; out[3] = OFFER_DIM; out[4] = N_KEYS; }

// kind 0 basic, 1 strong, 2 net, 3 a person (strong with probability `risk`, else basic), 4 search on top of `net`
// (or of the strong bot when net < 0), 5 the learned player `actor`, 6 somebody who goes for
// one of the SETS with probability `risk`, else a person. A search with actor >= 0 stands on that player. loop: with LoopBot
struct Spec { int32_t kind, net; uint64_t wish; double risk; int32_t n_shop, n_draw, n_pick, cheat; double margin; int32_t value[2], info, threads, ms, actor, lock, chase, loop, when; };
static Pool POOL;

API void set_rules(int pack_time, int temp_gain) { RULES.pack_time = pack_time; RULES.temp_gain = temp_gain; }

struct Wrapped : SearchBot {      // owns the policy it searches on top of
    std::unique_ptr<Policy> inner;
    Wrapped(const Cfg& c, Policy* in, const Pool* pool, u64 seed) : SearchBot(c, in, pool, seed), inner(in) {}
};
static bool person(Rng& r, u64& wish, double p) {      // true: strong
    bool s = r.uniform() < p;
    wish = s ? STRONG_WISH[r.below(N_STRONG)] : BASIC_WISH[r.below(N_BASIC)];
    return s;
}
static std::unique_ptr<Policy> make(const Spec& s, u64 seed) {
    Rng r; r.seed_fast(seed ^ 0x9e0b1eULL);
    typedef std::unique_ptr<Policy> P;
    Rng own; own.seed_fast(seed ^ 0xc4a5eULL); const bool chase = s.chase && own.below(100) < s.chase;
    switch (s.kind) {
        case 0: { auto b = new BasicBot(s.wish, s.risk); b->chase = chase; return P(b); }
        case 1: { auto b = new StrongBot(s.wish, s.risk); b->chase = chase; return P(b); }
        case 2: case 5: {
            Policy* b = s.kind == 2 ? (Policy*)new NetBot(NETS[s.net].get()) : (Policy*)new ActorBot(ACTORS[s.actor].get());
            return P(s.loop ? new LoopBot(b) : b);
        }
        case 6: {
            if (r.uniform() < s.risk) { auto b = new StrongBot(SETS[r.below(N_SETS)]); b->seek = true; b->chase = chase; return P(new LoopBot(b)); }
            Spec o = s; o.kind = 3; o.risk = HUMAN_STRONG; return make(o, seed);
        }
        case 3: { u64 w; bool strong = person(r, w, s.risk);
                  if (strong) { auto b = new StrongBot(w); b->chase = chase; return P(b); }
                  auto b = new BasicBot(w); b->chase = chase; return P(b); }
        default: {
            Cfg c; c.n_shop = s.n_shop; c.n_draw = s.n_draw; c.n_pick = s.n_pick; c.cheat = s.cheat; c.margin = s.margin; c.info = s.info; c.threads = s.threads; c.ms = s.ms; c.lock = s.lock; c.chase = s.chase; c.force = s.wish; c.when = s.when;
            for (int k = 0; k < 2; k++) c.value[k] = s.value[k] >= 0 ? VALUES[s.value[k]].get() : nullptr;
            Policy* in = s.actor >= 0 ? (Policy*)new ActorBot(ACTORS[s.actor].get()) : s.net >= 0 ? (Policy*)new NetBot(NETS[s.net].get()) : (Policy*)new StrongBot();
            return P(new Wrapped(c, s.loop ? new LoopBot(in) : in, &POOL, seed));
        }
    }
}

// One game with Python's random stream. out: places[4], rounds, top[1..15], then hp, gold, cap, extra, deck size per seat
API void play_py(const Spec* specs, uint64_t seed, int32_t* out) {
    Mt mt; mt.seed(seed);
    Game g; g.rng.mt = &mt;
    std::unique_ptr<Policy> pol[4];
    for (int i = 0; i < 4; i++) { pol[i] = make(specs[i], seed * 4 + i); g.pol[i] = pol[i].get(); }
    g.deal(); g.play_on();
    for (int i = 0; i < 4; i++) out[i] = g.place(i);
    out[4] = g.round;
    for (int r = 1; r <= MAX_ROUNDS; r++) out[4 + r] = r <= g.round ? g.top[r] : -2;
    for (int i = 0; i < 4; i++) { const Player& q = g.p[i]; int32_t* o = out + 20 + 5 * i; o[0] = q.hp; o[1] = q.gold; o[2] = q.cap_perm; o[3] = q.extra_perm; o[4] = q.deck.n; }
}

// ------------------------------------------------------------------ many games at once
template <class F> static void parallel(int n, int threads, F f) {
    std::atomic<int> next(0);
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); t++) pool.emplace_back([&, t] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (int k; (k = next++) < n;) f(k, t);
    });
    for (auto& t : pool) t.join();
}

struct Table {   // four players, every one with its own policy object
    std::unique_ptr<Policy> pol[4];
    Game g;
    Table(const Spec* s, uint64_t seed) {
        g.rng.seed_fast(seed);
        for (int i = 0; i < 4; i++) { pol[i] = make(s[i], seed * 4 + i); g.pol[i] = pol[i].get(); }
    }
};

// Game k (seeds seed .. seed + n - 1) as seat 0 sees it: out[k] = place, rounds, points of the best player per round
// (-1: everybody bust, -2: not played), its number of main blessings after the shops of each round (-2: no such visit);
// bless[k] = the blessings it held at the end, as a bit mask
API void play_batch(const Spec* specs, uint64_t seed, int n, int threads, int16_t* out, uint64_t* bless) {
    parallel(n, threads, [&](int k, int) {
        Table t(specs, seed + k); Game& g = t.g; int16_t* o = out + k * (2 + 3 * MAX_ROUNDS);
        for (int r = 1; r <= MAX_ROUNDS; r++) o[1 + r] = o[1 + MAX_ROUNDS + r] = o[1 + 2 * MAX_ROUNDS + r] = -2;
        g.deal();
        while (!g.finished()) {
            bool in = g.p[0].alive;
            g.start_round(); g.deal_first(); g.finish_round(); o[1 + g.round] = (int16_t)g.top[g.round];
            if (in) { const Player& q = g.p[0]; o[1 + 2 * MAX_ROUNDS + g.round] = (int16_t)(q.busted ? -1 : q.points_final + q.extra_perm + q.round_extra); }
            if (g.finished()) break;
            g.shops(); if (g.p[0].alive) o[1 + MAX_ROUNDS + g.round] = g.p[0].n_main;
        }
        o[0] = (int16_t)g.place(0); o[1] = (int16_t)g.round; bless[k] = g.p[0].has_mask;
    });
}

// One row per living seat and round: game, seat, round, score, bust, hp left, cap, main blessings, cards in the deck, all as
// they are after the settlement. Returns the number of rows.
API int play_rows(const Spec* specs, uint64_t seed, int n, int32_t* rows, int cap) {
    int m = 0;
    for (int k = 0; k < n; k++) {
        Table t(specs, seed + k); Game& g = t.g; g.deal();
        while (!g.finished()) {
            bool in[4]; for (int i = 0; i < 4; i++) in[i] = g.p[i].alive;
            g.start_round(); g.deal_first(); g.finish_round();
            for (int i = 0; i < 4; i++) if (in[i] && m < cap) {
                const Player& q = g.p[i]; int32_t* o = rows + 9 * m++;
                o[0] = k; o[1] = i; o[2] = g.round; o[3] = q.points_final + q.extra_perm + q.round_extra; o[4] = q.busted; o[5] = std::max(0, q.hp);
                o[6] = q.shown_cap; o[7] = q.n_main; o[8] = q.deck.n;
            }
            if (!g.finished()) g.shops();
        }
    }
    return m;
}

// Fill the pool the honest search draws its imagined opponents from
API int build_pool(uint64_t seed, int games, int per_round) {
    for (auto& v : POOL.table) v.clear();
    for (auto& v : POOL.before) v.clear();
    for (int k = 0; k < games; k++) {
        Game g; g.rng.seed_fast(seed + k);
        StrongBot sb[4]; BasicBot bb[4]; bool strong[4]; u64 wish[4]; int cap[4] = {21, 21, 21, 21}, extra[4] = {};
        for (int i = 0; i < 4; i++) { strong[i] = person(g.rng, wish[i], HUMAN_STRONG); sb[i].wish = bb[i].wish = wish[i]; g.pol[i] = strong[i] ? (Policy*)&sb[i] : (Policy*)&bb[i]; }
        g.deal();
        while (!g.finished()) {
            auto& b = POOL.before[g.round + 1]; auto& t = POOL.table[g.round + 1];
            for (int i = 0; i < 4; i++) if (g.p[i].alive && (int)b.size() < per_round) b.add(g.p[i], strong[i], wish[i], cap[i], extra[i]);
            g.start_round(); g.deal_first();
            for (int i = 0; i < 4; i++) if (g.p[i].alive) {
                Seen e = Seen::of(g.p[i]); cap[i] = e.cap; extra[i] = e.extra;
                if ((int)t.size() < per_round) t.add(g.p[i], strong[i], wish[i], e.cap, e.extra);
            }
            g.finish_round();
            if (!g.finished()) g.shops();
        }
    }
    int m = 0; for (auto& v : POOL.table) m += (int)v.size();
    return m;
}

// ------------------------------------------------------------------ the value networks
API int value_dim() { return V_DIM; }
// weights as float32 rows in torch's (out, in) layout; `at` < 0 adds a network, otherwise replaces that one
API int set_value(int at, int a, int b, const float** w) {
    if (at < 0) { at = (int)VALUES.size(); VALUES.emplace_back(new ValueNet()); }
    fill((Mlp<V_DIM>*)VALUES[at].get(), a, b, w);
    return at;
}
// The hero of the training games. In a wild visit it shops partly at random, so that the networks also learn what
// positions are worth that the hero would never walk into by itself.
struct Wild : Through {
    bool wild = false; Rng r; double rate = 0.5;
    u64 want = 0;      // a set to be led to: its blessings turn up on the shelf in wild visits, and are bought
    bool lead(const Game& g, int i, Shop& s) {
        const Player& p = g.p[i]; const u64 m = want & ~p.has_mask; const int cost = s.bought ? 6 : 3;
        if (!wild || !m || p.n_main >= 4 || p.gold < cost || r.uniform() < 0.3) return false;
        int k = r.below(__builtin_popcountll(m)); u64 x = m; while (k--) x &= x - 1;
        s.offers[0] = Offer{1, (u8)__builtin_ctzll(x), 6, false}; s.prices[0] = cost;
        return true;
    }
    bool odd() { return wild && r.uniform() < rate; }
    int shop_step(Game& g, int i, Shop& s) override {
        if (lead(g, i, s)) return 0;
        if (!odd()) return in->shop_step(g, i, s);
        bool ok[N_ACT]; NetBot::mask(g.p[i], s, ok);
        int a[N_ACT], m = 0; for (int k = 0; k < N_ACT; k++) if (ok[k]) a[m++] = k;
        if (!m) return BUY_END;
        int k = a[r.below(m)];
        return k < SLOTS ? k : k == SLOTS ? BUY_REFRESH : BUY_END;
    }
    int choose_suit(Game& g, int i, int b) override { return odd() ? r.below(4) : in->choose_suit(g, i, b); }
    int choose_pack(Game& g, int i, const Card* c, Shop& s) override { return odd() ? r.below(4) - 1 : in->choose_pack(g, i, c, s); }
    Change free_change(Game& g, int i, const int* v, int n, const int* e, Shop& s) override { return odd() ? Change{v[r.below(n)], e[r.below(4)]} : in->free_change(g, i, v, n, e, s); }
    Change suit_change(Game& g, int i, const int* v, int n, Shop& s) override { return odd() ? Change{v[r.below(n)], E_S0 + r.below(4)} : in->suit_change(g, i, v, n, s); }
    Change ench_change(Game& g, int i, const int* v, int n, Shop& s) override { return odd() ? Change{v[r.below(n)], E_E1 + r.below(4)} : in->ench_change(g, i, v, n, s); }
};
// States seat 0 went through and whether it came first. phase 0: after a settlement, 1: shops done (and the opening).
// In a share `wild` of the games some visits are wild, in a share `led` they lead to one of the SETS; only states after the last one are kept, so that every label
// is the hero's own play from there on. Returns the number of rows; x holds cap rows of V_DIM floats.
API int collect(const Spec* specs, uint64_t seed, int games, int threads, double wild, double led, float* x, uint8_t* won, uint8_t* phase, int cap) {
    std::atomic<int> m(0);
    parallel(games, threads, [&](int k, int) {
        Table t(specs, seed + k); Game& g = t.g; std::vector<float> f; std::vector<uint8_t> ph;
        Wild w; w.in = g.pol[0]; w.r.seed_fast(seed + k + 0x77771dULL); g.pol[0] = &w;
        const double u = w.r.uniform();
        int last = u < wild ? 1 + w.r.below(7) : u < wild + led ? 1 + w.r.below(5) : 0;
        w.rate = 0.25 + 0.75 * w.r.uniform();
        if (last && u >= wild) { w.want = SETS[w.r.below(N_SETS)]; w.rate *= 0.3 * w.r.uniform(); }
        auto note = [&](int z) { f.resize(f.size() + V_DIM); encode_value(g, 0, f.data() + f.size() - V_DIM); ph.push_back((uint8_t)z); };
        g.deal(); if (!last) note(1);
        while (!g.finished()) {
            g.start_round(); g.deal_first(); g.finish_round();
            if (g.finished()) break;
            if (g.p[0].alive && g.round > last) note(0);
            w.wild = g.round == last || (g.round < last && (w.want || w.r.uniform() < 0.3));
            g.shops();
            w.wild = false;
            if (g.p[0].alive && g.round >= last) note(1);
        }
        int n = (int)ph.size(), at = m.fetch_add(n);
        if (at + n > cap) return;
        memcpy(x + (size_t)at * V_DIM, f.data(), sizeof(float) * f.size());
        memcpy(phase + at, ph.data(), n); memset(won + at, g.place(0) == 1, n);
    });
    return std::min((int)m, cap);
}

// LoopBot over the learning player (loop=1): a step it takes over is not the player's, so it is struck from the trace.
struct TracedLoop : LoopBot {
    ActorBot* me = nullptr;
    int shop_step(Game& g, int i, Shop& s) override {
        Trace* tr = me->trace; const size_t n = tr ? tr->steps.size() : 0;
        const int a = in->shop_step(g, i, s);
        if (!ready(g.p[i]) || (a >= 0 && s.offers[a].bless)) return a;
        const int b = pack(g.p[i], s);
        if (b != a && tr && tr->steps.size() > n) { tr->steps.pop_back(); tr->shop.resize(tr->shop.size() - SHOP_ROW); }
        return b;
    }
};

// Games for scripts/train_actor.py: seat 0 is the learned player (specs[0].actor; with specs[0].loop under TracedLoop), or with teach = 1 the policy of
// specs[0] written down in its terms. Table k of n_tables gets the games k, k + n_tables, ...
// shop: rows of SHOP_ROW (state, then per slot key or -1 and 8 numbers), draw: rows of D_DIM, step: kind, action, mask,
// row; ends: one past the last step of every game; a share `led` of the games starts with the pieces of a set. Returns the number of steps, or -1 when an array is too small.
API int rollout(const Spec* specs, int n_tables, uint64_t seed, int games, int threads, int teach, double led, float* shop, int shop_cap, float* draw, int draw_cap,
                int32_t* step, float* logp, int step_cap, int32_t* ends, uint8_t* won) {
    std::atomic<int> ns(0), nd(0); std::atomic<bool> full(false);
    std::vector<std::vector<int32_t>> got(games); std::vector<std::vector<float>> lp(games);
    parallel(games, threads, [&](int k, int) {
        Table t(specs + 4 * (k % n_tables), seed + k); Trace tr;
        ActorBot me(teach ? nullptr : ACTORS[specs[0].actor].get());
        me.trace = &tr; me.explore = !teach; me.r.seed_fast((seed + k) * 0x9e37ULL + 77);
        if (teach) me.teacher = t.g.pol[0];
        TracedLoop loop; loop.in = &me; loop.me = &me;
        Policy* hero = specs[0].loop && !teach ? (Policy*)&loop : (Policy*)&me;
        Game& g = t.g; g.pol[0] = hero; g.deal();
        Wild w; w.r.seed_fast(seed + k + 0x1ed1edULL); w.in = hero; w.rate = 0;
        if (w.r.uniform() < led) {      // led to a popular set for some rounds; written down from there on
            const int last = 1 + w.r.below(4); w.want = SETS[w.r.below(N_SETS)]; w.wild = true; me.trace = nullptr; g.pol[0] = &w;
            while (g.round < last && !g.finished()) { g.start_round(); g.deal_first(); g.finish_round(); if (!g.finished()) g.shops(); }
            me.trace = &tr; g.pol[0] = hero;
        }
        g.play_on();
        won[k] = t.g.place(0) == 1;
        int a = (int)(tr.shop.size() / SHOP_ROW), b = (int)(tr.draw.size() / D_DIM), i = ns.fetch_add(a), j = nd.fetch_add(b);
        if (i + a > shop_cap || j + b > draw_cap) { full = true; return; }
        memcpy(shop + (size_t)i * SHOP_ROW, tr.shop.data(), tr.shop.size() * sizeof(float));
        memcpy(draw + (size_t)j * D_DIM, tr.draw.data(), tr.draw.size() * sizeof(float));
        for (auto& s : tr.steps) { for (int v : {(int)s.kind, (int)s.act, (int)s.mask, s.kind ? j++ : i++}) got[k].push_back(v); lp[k].push_back(s.logp); }
    });
    if (full) return -1;
    int m = 0;
    for (int k = 0; k < games; k++) {
        int n = (int)lp[k].size(); if (m + n > step_cap) return -1;
        memcpy(step + 4 * (size_t)m, got[k].data(), sizeof(int32_t) * 4 * n); memcpy(logp + m, lp[k].data(), sizeof(float) * n);
        ends[k] = m += n;
    }
    return m;
}

// ------------------------------------------------------------------ learning (learn.hpp)
static std::unique_ptr<Learner> LEARN;
static void learn_each(int n, int threads, const std::function<void(int, int)>& f) { parallel(n, threads, f); }
API void learner_new(const int32_t* d, uint64_t seed) {      // d: h, e, a, b of the player, then of the critics; at most 256, 128, 256, 64
    LEARN.reset(new Learner()); auto& w = LEARN->w; Rng r; r.seed_fast(seed);
    auto rnd = [&](float* x, int n, double s) { for (int k = 0; k < n; k++) x[k] = (float)((2 * r.uniform() - 1) * s); };
    ShopW* sw[2] = {&w.shop, &w.shop_v}; DrawW* dw[2] = {&w.draw, &w.draw_v};
    for (int z = 0; z < 2; z++) {
        ShopW& n = *sw[z]; n.h = d[4 * z]; n.e = d[4 * z + 1]; DrawW& q = *dw[z]; q.a = d[4 * z + 2]; q.b = d[4 * z + 3];
        for (auto& x : n.s1) rnd(x, n.h, 0.1);
        for (int k = 0; k < n.h; k++) { rnd(n.s2[k], n.h, 1.7 / std::sqrt(n.h)); rnd(n.ms[k], n.e, 1.7 / std::sqrt(n.h + 2 * n.e)); }
        for (auto& x : n.o1) rnd(x, n.e, 0.3);
        for (int k = 0; k < n.e; k++) { rnd(n.mo[k], n.e, 1.7 / std::sqrt(n.h + 2 * n.e)); rnd(n.mt[k], n.e, 1.7 / std::sqrt(n.h + 2 * n.e)); }
        rnd(n.sw, n.e, 0.05); for (auto& x : n.ow) rnd(x, n.h + n.e, 0.05);
        for (auto& x : q.w1) rnd(x, q.a, 0.1);
        for (int k = 0; k < q.a; k++) rnd(q.w2[k], q.b, 1.7 / std::sqrt(q.a));
        rnd(q.w3, q.b, 0.05);
    }
}
API int learner_size() { return (int)(3 * sizeof(Brains) + sizeof(long long)); }
API void learner_save(char* out) { memcpy(out, &LEARN->w, sizeof(Brains)); memcpy(out + sizeof(Brains), &LEARN->m1, sizeof(Brains)); memcpy(out + 2 * sizeof(Brains), &LEARN->m2, sizeof(Brains)); memcpy(out + 3 * sizeof(Brains), &LEARN->t, sizeof(long long)); }
API void learner_load(const char* in) { LEARN.reset(new Learner()); memcpy(&LEARN->w, in, sizeof(Brains)); memcpy(&LEARN->m1, in + sizeof(Brains), sizeof(Brains)); memcpy(&LEARN->m2, in + 2 * sizeof(Brains), sizeof(Brains)); memcpy(&LEARN->t, in + 3 * sizeof(Brains), sizeof(long long)); }
API int learner_actor(int at) {      // the player as it is now becomes ACTORS[at] (< 0: a new one)
    if (at < 0) { at = (int)ACTORS.size(); ACTORS.emplace_back(new Actor()); }
    ACTORS[at]->shop = LEARN->w.shop; ACTORS[at]->draw = LEARN->w.draw;
    return at;
}
API void learner_values(const float* shop, int ns, const float* draw, int nd, int threads, float* vs, float* vd) {
    const auto& w = LEARN->w;
    parallel((ns + 255) / 256, threads, [&](int k, int) { ShopPass c; Row in; for (int i = 256 * k; i < std::min(ns, 256 * k + 256); i++) { const float* x = shop + (size_t)i * SHOP_ROW; in.n = nonzero(x, S_DIM, in.at); forward(w.shop_v, x, in, c, false); vs[i] = (float)(1 / (1 + std::exp(-(double)c.z[SHELF]))); } });
    parallel((nd + 255) / 256, threads, [&](int k, int) { DrawPass c; Row in; for (int i = 256 * k; i < std::min(nd, 256 * k + 256); i++) { const float* x = draw + (size_t)i * D_DIM; in.n = nonzero(x, D_DIM, in.at); vd[i] = (float)(1 / (1 + std::exp(-(double)forward(w.draw_v, x, in, c)))); } });
}
API void learner_step(const float* shop, const float* draw, const int32_t* step, const float* logp, const float* adv, const float* ret, int n, const Hyper* h, double* stats) {
    learn(*LEARN, Batch{shop, draw, step, logp, adv, ret}, n, *h, learn_each, stats);
}

// ------------------------------------------------------------------ does the search look at hidden things?
// Sits on seat 0 and asks the search every question twice: on the real game, and on a copy where everything a player
// cannot see has been replaced. n[k], diff[k]: questions and changed answers; k = 0 draw, 1 discard, 2 recruit,
// 3 shop, 4 suit, 5 pack, 6 changes.
struct Probe : Policy {
    SearchBot* in; Rng r; int64_t n[7] = {}, diff[7] = {};
    Game other(const Game& g) {
        Game h = g;
        h.rng.seed_fast(r.next64());
        r.shuffle(h.p[0].pile.v, h.p[0].pile.n);
        static StrongBot sb; static BasicBot bb;
        for (int j = 1; j < 4; j++) {
            Player& q = h.p[j]; if (!q.alive) continue;
            Seen before = Seen::of(q);
            h.pol[j] = r.below(2) ? (Policy*)&sb : (Policy*)&bb;
            bool held[STORE] = {}; for (int k = 0; k < q.hand.n; k++) held[q.hand.v[k]] = true;
            if (in->cfg.info) {      // decks, blessings and drawn cards are public; the order and the exact enchantments are not
                for (int k = 0; k < q.n_store; k++) if (q.c[k].ench != NONE && q.c[k].ench != BACK) q.c[k].ench = SearchBot::some_ench(r);
                for (auto& x : q.suit_pick) x = (int8_t)r.below(4);
                r.shuffle(q.deck.v, q.deck.n);
            } else {
                for (int k = 0; k < q.n_store; k++) if (!held[k]) q.c[k] = mk(1 + r.below(13), r.below(4), r.below(5));
                q.n_bless = q.n_main = q.n_extra = 0; q.has_mask = 0;
                for (int k = r.below(5); k > 0; k--) { int b = r.below(N_MAIN); if (!q.has(b)) q.own(b); }
                while (q.pile.n > 2 && r.below(3)) q.pile.n--;
            }
            r.shuffle(q.pile.v, q.pile.n);
            q.gold = r.below(30); q.used = r.next64(); q.prof_round = -1;
            int a = r.below(9) - 4, b = r.below(5); q.cap_perm += a; q.round_cap -= a; q.extra_perm += b; q.round_extra -= b;
            Seen after = Seen::of(q);
            if (memcmp(&before, &after, sizeof(Seen))) abort();
        }
        return h;
    }
    template <class F> auto twice(int kind, Game& g, F ask) -> decltype(ask(g)) {
        Rng own = in->own; Page pages[4]; for (int k = 0; k < 4; k++) pages[k] = in->page[k];
        int oc[4], oe[4], o = in->open_round; memcpy(oc, in->open_cap, sizeof oc); memcpy(oe, in->open_extra, sizeof oe);
        Game h = other(g);
        auto b = ask(h);
        in->own = own; for (int k = 0; k < 4; k++) in->page[k] = pages[k];
        in->open_round = o; memcpy(in->open_cap, oc, sizeof oc); memcpy(in->open_extra, oe, sizeof oe);
        auto a = ask(g);
        n[kind]++; diff[kind] += memcmp(&a, &b, sizeof a) != 0;
        return a;
    }
    bool decide_draw(Game& g, int i) override { return twice(0, g, [&](Game& h) { return (int)in->decide_draw(h, i); }); }
    bool back_discard(Game& g, int i, int c) override { return twice(1, g, [&](Game& h) { return (int)in->back_discard(h, i, c); }); }
    int recruit(Game& g, int i, const int* l, int m) override { return twice(2, g, [&](Game& h) { return in->recruit(h, i, l, m); }); }
    int shop_step(Game& g, int i, Shop& s) override { return twice(3, g, [&](Game& h) { return in->shop_step(h, i, s); }); }
    int choose_suit(Game& g, int i, int b) override { return twice(4, g, [&](Game& h) { return in->choose_suit(h, i, b); }); }
    void choose_delete(Game& g, int i, int* c, int m) override { in->choose_delete(g, i, c, m); }
    int ench_target(Game& g, int i, const int* c, int m, int e) override { return in->ench_target(g, i, c, m, e); }
    int choose_pack(Game& g, int i, const Card* c, Shop& s) override { return twice(5, g, [&](Game& h) { return in->choose_pack(h, i, c, s); }); }
    Change free_change(Game& g, int i, const int* v, int m, const int* e, Shop& s) override { return twice(6, g, [&](Game& h) { return in->free_change(h, i, v, m, e, s); }); }
    Change suit_change(Game& g, int i, const int* v, int m, Shop& s) override { return twice(6, g, [&](Game& h) { return in->suit_change(h, i, v, m, s); }); }
    Change ench_change(Game& g, int i, const int* v, int m, Shop& s) override { return twice(6, g, [&](Game& h) { return in->ench_change(h, i, v, m, s); }); }
};
API void probe(const Spec* specs, uint64_t seed, int games, int64_t* out) {
    for (int k = 0; k < 14; k++) out[k] = 0;
    for (int k = 0; k < games; k++) {
        Table t(specs, seed + k); Probe pr; pr.in = static_cast<SearchBot*>(t.pol[0].get()); pr.r.seed_fast(seed * 31 + k); t.g.pol[0] = &pr;
        t.g.deal(); t.g.play_on();
        for (int z = 0; z < 7; z++) { out[z] += pr.n[z]; out[7 + z] += pr.diff[z]; }
    }
}

// ------------------------------------------------------------------ one question from the assistant
struct SeatView {
    int32_t alive, hp, points, cap, extra, stood, busted, cards, shown[4], open_cap, open_extra;
    int32_t known, n_bless, bless[8], n_cards, card[96][4];       // public pages: Page::known; rank, suit, ench, 1 = drawn
};
struct View {
    int32_t round, turn, gold, cap_perm, extra_perm, no_gold, n_bless, bless[8], suit_pick[4], used_lo, used_hi;
    int32_t n_cards, card[96][5];                 // my cards: rank, suit, ench (5: one, but not 回溯), 1 = known, 1 = in hand
    int32_t unknown_bust, room;                   // of the unknown cards, how many are worth more than room (-1: no idea)
    SeatView seat[4];                             // 0 = me
    int32_t n_offers, offer[5][4], bought, refresh_cost, spent;   // blessing?, key, price, sold; spent: tenths of a second in this shop
};
// question 0 draw or stand (args none; options stand, draw), 3 shop (options: the five slots, refresh, leave),
// 5 pack (args: 3 x rank, suit, ench; options: the cards, none), 6 change (args: how many cards, their places in
// `card`, 4 effects; options: card * 4 + effect, then none). value[k]: chance to come first, -1 = not looked at.
// Returns the option, or -1 when the view makes no sense.
API int ask(const Spec* spec, const View* v, uint64_t seed, int question, const int32_t* arg, double* value, int n_value) {
    for (int k = 0; k < n_value; k++) value[k] = -1;
    if (spec->cheat || v->n_cards < 1 || v->n_cards > 96) return -1;     // the assistant never peeks
    std::unique_ptr<Policy> pol = make(*spec, seed);
    SearchBot& s = *static_cast<SearchBot*>(pol.get());
    Game g; g.rng.seed_fast(seed); g.round = v->round; g.turn = std::max(1, v->turn); g.pol[0] = pol.get();
    Player& p = g.p[0];
    p.gold = v->gold; p.cap_perm = v->cap_perm; p.extra_perm = v->extra_perm;
    for (int k = 0; k < v->n_bless; k++) if (!p.has(v->bless[k])) p.own(v->bless[k]);
    p.no_gold = v->no_gold;
    for (int k = 0; k < 4; k++) p.suit_pick[k] = (int8_t)v->suit_pick[k];
    p.used = (u64)(uint32_t)v->used_lo | (u64)(uint32_t)v->used_hi << 32;
    for (int k = 0; k < v->n_cards; k++) {
        const int32_t* c = v->card[k];
        int id = p.add(mk(c[0], c[1], c[2] == VAGUE ? COLORFUL : c[2])); p.deck.push(id);
        if (!c[3]) s.unknown.push_back(id); else if (c[2] == VAGUE) s.vague.push_back(id);
        if (c[4]) { p.hand.push(id); p.last = id; } else p.pile.push(id);
    }
    s.unknown_bust = v->unknown_bust; s.room = v->room;
    s.invent(p, g.rng);
    for (int b : {R71, R72, R74, R76}) if (p.has(b) && p.suit_pick[suit_slot(b)] < 0) p.suit_pick[suit_slot(b)] = (int8_t)suit_of(p);
    for (int j = 0; j < 4; j++) {
        const SeatView& e = v->seat[j]; Player& q = g.p[j];
        q.alive = e.alive; q.hp = e.hp; q.shown_cap = e.shown[0]; q.shown_extra = e.shown[1]; q.shown_score = e.shown[2]; q.shown_best = e.shown[3];
        if (!e.alive) { q.elim_round = std::max(0, v->round - 1); continue; }
        if (j && e.known) {
            Page& o = s.page[j]; o.known = e.known;
            for (int k = 0; k < e.n_bless; k++) if (!o.p.has(e.bless[k])) o.p.own(e.bless[k]);
            o.p.no_gold = o.p.has(R99);
            for (int k = 0; k < e.n_cards; k++) o.card(mk(e.card[k][0], e.card[k][1], e.card[k][2]), e.card[k][3] != 0);
            q.show(o.p);
        }
        if (question > 1) continue;
        if (j) { for (int k = 0; k < e.cards; k++) q.hand.push(q.add(mk(1 + k % 13, 0))); s.open_cap[j] = e.open_cap; s.open_extra[j] = e.open_extra; }
        q.round_cap = e.cap - BASE_CAP - q.cap_perm; q.round_extra = e.extra - q.extra_perm;
        for (int t = 0; t < 2; t++) q.pts_adj += e.points - q.hand_points();
        q.stood = e.stood; q.busted = e.busted;
    }
    if (question > 1) for (int j = 1; j < 4; j++) { s.open_cap[j] = v->seat[j].open_cap; s.open_extra[j] = v->seat[j].open_extra; }
    s.open_round = v->round;
    if (!p.alive) return -1;
    Shop shop; shop.n = v->n_offers; shop.refresh_cost = v->refresh_cost; shop.bought = v->bought; shop.iter = 1; shop.spent = v->spent;
    for (int k = 0; k < shop.n; k++) shop.offers[k] = Offer{(u8)v->offer[k][0], (u8)v->offer[k][1], (int8_t)v->offer[k][2], v->offer[k][3] != 0};
    for (int k = 0; k < shop.n; k++) shop.prices[k] = g.price(shop.offers[k], shop.bought);
    g.shop = &shop;
    auto put = [&](int option, int from) { if (option < n_value && from < (int)s.value.size()) value[option] = s.value[from]; };
    if (question == 0) {
        if (!g.can_draw(p)) return 0;
        bool d = s.decide_draw(g, 0);
        if (s.value.empty()) { if (n_value > 1) value[1] = 1; return d; }      // no card can bust me: not simulated
        put(0, 0); put(1, 1);
        return d;
    }
    if (question == 1) {                      // for checking: how the round ends in imagined worlds if I stand now
        World w;
        for (int k = 0; 4 * k + 3 < n_value; k++) {
            s.sample(w, g, 0, seed + 77 * k, true); w.g.p[0].stood = true; w.g.finish_round();
            for (int j = 0; j < 4; j++) value[4 * k + j] = !w.g.p[j].alive && !g.p[j].alive ? -2 : w.g.p[j].busted ? -1 : w.g.p[j].score;
        }
        return 0;
    }
    if (question == 3) {
        bool ok[N_ACT]; NetBot::mask(p, shop, ok);
        if (!spec->n_shop) {                  // not simulated: the player's own answer, the most frequent one over what is not known
            bool sure = s.unknown.empty() && s.vague.empty();
            for (int j = 1; j < 4; j++) if (g.p[j].alive && (s.page[j].known & 3) != 3) sure = false;
            int votes[N_ACT] = {}, best = -1; const Pool::Part* v = &POOL.before[std::min(g.round + 1, (int)MAX_ROUNDS)];
            while (v->size() < 40 && v > &POOL.before[0]) v--;
            for (int t = 0; t < (sure ? 1 : 101); t++) {
                Game h = g; h.shop = &shop; h.rng.seed_fast(seed + 0x9e3779b97f4a7c15ULL * (t + 1));
                s.invent(h.p[0], h.rng);
                for (int id : s.vague) h.p[0].c[id].ench = SearchBot::some_ench(h.rng);
                for (int j = 1; j < 4 && v->size(); j++) if (h.p[j].alive) {
                    Player& q = h.p[j]; const int known = s.page[j].known;
                    if ((known & 3) == 3) continue;
                    const Player& o = SearchBot::pick(*v, h.rng, s.open_cap[j], s.open_extra[j]).p;
                    if (!(known & Page::BLESS)) { q.shown_mask = o.shown_mask; q.shown_deck[3] = o.shown_deck[3]; }
                    if (!(known & Page::DECK)) for (int k = 0; k < 3; k++) q.shown_deck[k] = o.shown_deck[k];
                }
                int a = s.base->shop_step(h, 0, shop);
                votes[a == BUY_REFRESH ? SLOTS : a == BUY_END ? SLOTS + 1 : a]++;
            }
            for (int k = 0; k < N_ACT; k++) if (votes[k] && (best < 0 || votes[k] > votes[best])) best = k;
            return best < SLOTS ? best : best == SLOTS ? 5 : 6;
        }
        int a = s.shop_step(g, 0, shop), m = 0;
        for (int k = 0; k < N_ACT; k++) if (ok[k]) put(k < 5 ? k : k - 1, m++);     // slot 6 of the network does not exist
        return a == BUY_REFRESH ? 5 : a == BUY_END ? 6 : a;
    }
    if (question == 5) {
        Card c[3]; for (int k = 0; k < 3; k++) c[k] = mk(arg[3 * k], arg[3 * k + 1], arg[3 * k + 2]);
        int a = s.choose_pack(g, 0, c, shop);
        for (int k = 0; k < 4; k++) put(k, k);
        return a < 0 ? 3 : a;
    }
    if (question == 6) {
        int n = arg[0], view[7]; if (n < 1 || n > 7) return -1;
        for (int k = 0; k < n; k++) view[k] = p.deck.v[arg[1 + k]];
        int eff[4]; for (int k = 0; k < 4; k++) eff[k] = arg[1 + n + k];
        Change ch = s.free_change(g, 0, view, n, eff, shop);
        for (int z = 0; z < (int)s.asked.size(); z++) {
            int opt = n * 4;
            for (int k = 0; k < n; k++) for (int e = 0; e < 4; e++) if (s.asked[z].card == view[k] && s.asked[z].eff == eff[e]) opt = k * 4 + e;
            put(opt, z);
        }
        for (int k = 0; k < n; k++) for (int e = 0; e < 4; e++) if (ch.card == view[k] && ch.eff == eff[e]) return k * 4 + e;
        return n * 4;
    }
    return -1;
}
API int view_size() { return (int)sizeof(View); }

// Hands out whole sets of blessings. Two rounds are played with specs[0] in seat 0; then its blessings are replaced by
// one of the sets (8 numbers each, -1: nothing, all -2: four main blessings at random), with the suit it has most of, and
// specs[4] plays the rest of the game (scripted: with the shopping of LoopBot). The same game is the same up to that moment for every set.
// out[set][game]: came first (-1: did not live to see it), what the value networks say then and after the next shops, cap.
API void deal_test(const Spec* specs, const int32_t* value, uint64_t seed, int games, int threads, const int32_t* sets, int n_sets, int scripted, float* out) {
    parallel(games * n_sets, threads, [&](int z, int) {
        const int k = z / n_sets, m = z % n_sets; const int32_t* set = sets + 8 * m; float* o = out + 4 * ((size_t)m * games + k);
        Table t(specs, seed + k); Game& g = t.g; Player& p = g.p[0];
        auto later = make(specs[4], (seed + k) * 4); LoopBot loop; loop.in = later.get();
        g.deal(); g.start_round(); g.deal_first(); g.finish_round(); g.shops(); g.start_round(); g.deal_first(); g.finish_round();
        o[0] = -1; if (!p.alive || g.finished()) return;
        p.n_bless = p.n_main = p.n_extra = 0; p.has_mask = 0; p.no_gold = false; memset(p.suit_pick, -1, sizeof p.suit_pick);
        int count[4] = {}; for (int i = 0; i < p.deck.n; i++) for (int s = 0; s < 4; s++) count[s] += p.c[p.deck.v[i]].has_suit(s);
        const int suit = (int)(std::max_element(count, count + 4) - count);
        g.pol[0] = scripted ? (Policy*)&loop : later.get();
        Rng r; r.seed_fast((seed + k) ^ 0xdea1ULL);
        if (set[0] == -2) while (p.n_main < 4) { int b = r.below(N_MAIN); if (!p.has(b)) g.acquire(0, b, suit); }
        else for (int i = 0; i < 8 && set[i] >= 0; i++) g.acquire(0, set[i], suit);
        o[1] = (float)(*VALUES[value[0]])(g, 0);
        g.shops(); o[2] = (float)(*VALUES[value[1]])(g, 0); o[3] = (float)p.cap_perm;
        g.play_on(); o[0] = g.place(0) == 1;
    });
}
