// P(I come first) from what the screen shows: my own deck, blessings, gold and hp, and for everybody the hp, the
// numbers of the last settlement, and the blessings and a summary of the deck as their pages showed them then. Two networks of the same shape: 0 = right after a settlement, 1 = shops done.
#pragma once
#include "bots.hpp"

namespace wb {

constexpr int V_OLD = N_BLESS + 105, V_DIM = V_OLD + 3 * (N_BLESS + 4);      // networks from before the pages were used end at V_OLD

// The others: the living first, by carrots
inline void rivals(const Game& g, int me, int* s) {
    int m = 0;
    for (int j = 0; j < 4; j++) if (j != me) s[m++] = j;
    std::sort(s, s + 3, [&](int a, int b) { const Player &q = g.p[a], &r = g.p[b]; int x = q.alive ? q.hp : 0, y = r.alive ? r.hp : 0; return x != y ? x > y : q.shown_best != r.shown_best ? q.shown_best > r.shown_best : q.shown_score > r.shown_score; });
}

inline void encode_value(const Game& g, int me, float* x) {
    memset(x, 0, sizeof(float) * V_DIM);
    const Player& p = g.p[me];
    for (int k = 0; k < p.n_bless; k++) x[p.bless[k]] = 1;
    float* o = x + N_BLESS;
    Need need(p);
    int faces = 0, in_suit = 0, off = 0; double n = std::max(1, (int)p.deck.n);
    for (int k = 0; k < p.deck.n; k++) {
        const Card& c = p.c[p.deck.v[k]];
        o[c.rank - 1] += 0.25f; o[13 + c.ench] += 0.25f; o[18 + (c.ench == COLORFUL ? 4 : c.suit)] += 0.2f;
        faces += c.face(); in_suit += c.has_suit(need.main); off += !c.has_suit(need.main);
    }
    o += 23;
    const double v[17] = {n / 15, p.gold / 20.0, std::min(p.gold, 12) / 12.0, p.hp / 10.0, p.cap_perm / 20.0, p.extra_perm / 10.0, p.n_main / 4.0, p.n_extra / 2.0,
        (double)p.no_gold, need.fill / 5, need.average(p) / 5, in_suit / n, faces / n, off == 0 ? 1.0 : 0.0, faces == n ? 1.0 : 0.0, round_row(g.round + 1)[5] / 3.0, n >= 12 ? 1.0 : 0.0};
    for (int k = 0; k < 17; k++) o[k] = (float)v[k];
    o += 17;
    o[std::min(g.round, 10)] = 1; o += 11;
    if (p.hp > 0) o[std::min(p.hp, 10) - 1] = 1;
    o += 10;
    const double w[5] = {p.shown_cap / 40.0, p.shown_extra / 10.0, std::max(p.shown_score, 0) / 40.0, (double)(p.shown_score < 0), p.shown_best / 40.0};
    for (int k = 0; k < 5; k++) o[k] = (float)w[k];
    o += 5;
    int s[3], dead = 0; rivals(g, me, s);
    double top = 0;
    for (int z = 0; z < 3; z++) {
        const Player& q = g.p[s[z]]; float* a = o + 11 * z;
        if (!q.alive) { dead++; continue; }
        top = std::max(top, (double)q.shown_best);
        const double u[11] = {1, q.hp / 10.0, (double)(q.hp <= round_row(g.round + 1)[5]), (double)(q.hp > p.hp), (double)(q.hp == p.hp), q.shown_cap / 40.0, q.shown_extra / 10.0,
            std::max(q.shown_score, 0) / 40.0, (double)(q.shown_score < 0), q.shown_best / 40.0, (p.hp - q.hp) / 10.0};
        for (int k = 0; k < 11; k++) a[k] = (float)u[k];
    }
    o += 33;
    o[dead] = 1; o += 4;                     // 0..2 dead opponents (3 = the game is over)
    o[0] = (float)((p.shown_best - top) / 40.0); o[1] = (float)(p.hp <= round_row(g.round + 1)[5]);
    o += 2;
    for (int z = 0; z < 3; z++, o += N_BLESS + 4) {
        const Player& q = g.p[s[z]]; if (!q.alive) continue;
        for (u64 m = q.shown_mask; m; m &= m - 1) o[__builtin_ctzll(m)] = 1;
        for (int k = 0; k < 4; k++) o[N_BLESS + k] = q.shown_deck[k];
    }
}

template <int DIM> struct Mlp {      // relu, relu, logit
    int a = 0, b = 0;
    float w1[DIM][256], c1[256], w2[256][64], c2[64], w3[64], c3 = 0;
    float logit(const float* x) const {
        alignas(32) float u[256], v[64];
        int at[std::max(DIM, 256) + 1];
        memcpy(u, c1, sizeof(float) * a);
        add_rows(u, w1[0], 256, x, at, nonzero(x, DIM, at), a); relu(u, a);
        memcpy(v, c2, sizeof(float) * b);
        add_rows(v, w2[0], 64, u, at, nonzero(u, a, at), b); relu(v, b);
        return c3 + dot(w3, v, b);
    }
};
struct ValueNet : Mlp<V_DIM> {
    double operator()(const Game& g, int me) const {
        alignas(32) float x[V_DIM];
        encode_value(g, me, x);
        return 1.0 / (1.0 + std::exp(-(double)logit(x)));
    }
};

}  // namespace wb
