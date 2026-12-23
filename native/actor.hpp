// The learned player (scripts/train_actor.py): one network for the shop, one for drawing. Both see the whole public
// position. Card picks still follow the rules of StrongBot.
#pragma once
#include "value.hpp"
#include <vector>

namespace wb {

constexpr int S_DIM = V_DIM + 4, D_DIM = V_DIM + 14 + 3 * 9, SHELF = 5, SHOP_ROW = S_DIM + SHELF * 9;

struct Actor { ShopWeights<S_DIM> shop; Mlp<D_DIM> draw; };

inline void encode_visit(const Game& g, int i, const Shop& s, float* x) {
    encode_value(g, i, x);
    float* o = x + V_DIM;
    o[0] = s.refresh_cost / 3.0f; o[1] = s.bought; o[2] = s.spent / (float)SHOP_TIME; o[3] = g.p[i].gold < 3;
}

// odds: P(first in this round) standing and drawing, P(bust), from DrawModel
inline void encode_draw(Game& g, int i, const double* odds, float* x) {
    encode_value(g, i, x);
    float* o = x + V_DIM; Player& p = g.p[i];
    int pts = p.hand_points(), cap = p.cap(), stand = stand_score(p), s[3], active = 0, best = 0;
    rivals(g, i, s);
    for (int z = 0; z < 3; z++) {
        Player& q = g.p[s[z]]; float* a = o + 14 + 9 * z;
        if (!q.alive) { for (int k = 0; k < 9; k++) a[k] = 0; continue; }
        int now = stand_score(q), t = q.hand_points();
        active += !q.stood; if (!q.busted) best = std::max(best, now);
        const double v[9] = {1, (double)(q.stood && !q.busted), (double)q.busted, t / 40.0, q.cap() / 40.0, now / 40.0, q.busted ? -1.0 : std::max(-1.0, std::min(1.0, (now - stand) / 20.0)),
            q.stood ? 0.0 : (q.cap() - t) / 20.0, q.stood ? 0.0 : (projected(g, q, t, q.cap(), now - t, q.pile.n) - now) / 40.0};
        for (int k = 0; k < 9; k++) a[k] = (float)v[k];
    }
    const double v[14] = {odds[0], odds[1], odds[2], odds[1] - odds[0], pts / 40.0, cap / 40.0, (cap - pts) / 20.0, (p.extra_perm + p.round_extra) / 10.0, stand / 40.0,
        p.pile.n / 15.0, p.hand.n / 15.0, g.turn / 10.0, active / 3.0, std::max(-1.0, std::min(1.0, (stand - best) / 20.0))};
    for (int k = 0; k < 14; k++) o[k] = (float)v[k];
}

struct Step { u8 kind, act, mask; float logp; };      // kind 0 shop (0-4 slots, 5 refresh, 6 leave), 1 draw (0 stand, 1 draw)
struct Trace { std::vector<float> shop, draw; std::vector<Step> steps; };

struct ActorBot : StrongBot {
    const Actor* net; Policy* teacher = nullptr;      // teacher: do as it does and only write it down
    Trace* trace = nullptr; bool explore = false; Rng r;
    explicit ActorBot(const Actor* net) : net(net) {}

    static int slot_of(int k) { return k < SHELF ? k : k == SLOTS ? 5 : 6; }
    int shop_step(Game& g, int i, Shop& s) override {
        const Player& p = g.p[i];
        bool ok[N_ACT]; NetBot::mask(p, s, ok);
        int first = -1, n = 0; for (int k = 0; k < N_ACT; k++) if (ok[k]) { n++; if (first < 0) first = k; }
        if (!n) return BUY_END;
        int a = first; float logp = 0;
        if (n > 1) {
            Need need(p); double avg = need.average(p);
            alignas(32) float x[S_DIM], f[SLOTS][OFFER_DIM], z[N_ACT];
            encode_visit(g, i, s, x);
            for (int k = 0; k < s.n; k++) encode_offer(p, s.offers[k], s.prices[k], need, avg, f[k]);
            if (teacher) { int t = teacher->shop_step(g, i, s); a = t == BUY_REFRESH ? SLOTS : t == BUY_END ? SLOTS + 1 : t; if (!ok[a]) return t; }
            else {
                shop_scores(net->shop, x, f, s.n, z);
                a = -1; for (int k = 0; k < N_ACT; k++) if (ok[k] && (a < 0 || z[k] > z[a])) a = k;
                if (explore) {
                    double e[N_ACT] = {}, sum = 0; for (int k = 0; k < N_ACT; k++) if (ok[k]) sum += e[k] = std::exp((double)(z[k] - z[a]));
                    double u = r.uniform() * sum; int c = a;
                    for (int k = 0; k < N_ACT; k++) if (ok[k]) { c = k; if ((u -= e[k]) < 0) break; }
                    a = c; logp = (float)std::log(e[a] / sum);
                }
            }
            if (trace) {
                Step t{0, (u8)slot_of(a), 0, logp}; for (int k = 0; k < N_ACT; k++) if (ok[k]) t.mask |= 1 << slot_of(k);
                trace->steps.push_back(t); trace->shop.insert(trace->shop.end(), x, x + S_DIM);
                for (int k = 0; k < SHELF; k++) {
                    int key = -1; if (k < s.n && !s.offers[k].sold) key = s.offers[k].bless ? s.offers[k].key : N_BLESS + s.offers[k].key;
                    trace->shop.push_back((float)key); for (int j = 0; j < 8; j++) trace->shop.push_back(key < 0 ? 0.0f : f[k][N_KEYS + j]);
                }
            }
        }
        return a < SLOTS ? a : a == SLOTS ? BUY_REFRESH : BUY_END;
    }
    int choose_pack(Game& g, int i, const Card* c, Shop& s) override { return LoopBot::ready(g.p[i]) ? LoopBot::right_card(g.p[i], c) : StrongBot::choose_pack(g, i, c, s); }
    bool decide_draw(Game& g, int i) override {
        if (!g.p[i].pile.n) return false;
        double v[3];
        DrawModel(g, i, 1).values(v, true);
        if (v[0] >= 1.0 && v[1] == 0) return false;      // first for sure
        if (v[1] == 1 && v[2] == 0) return true;         // no card can bust me
        alignas(32) float x[D_DIM];
        encode_draw(g, i, v, x);
        bool d; float logp = 0;
        if (teacher) d = teacher->decide_draw(g, i);
        else {
            double z = net->draw.logit(x); d = z > 0;
            if (explore) { double q = 1.0 / (1.0 + std::exp(-z)); d = r.uniform() < q; logp = (float)std::log(d ? q : 1 - q); }
        }
        if (trace) { trace->steps.push_back(Step{1, (u8)d, 3, logp}); trace->draw.insert(trace->draw.end(), x, x + D_DIM); }
        return d;
    }
};

}  // namespace wb
