// The rule bots of wb/bots.py (StrongBot) and wb/policies.py (BasicBot), and the shop network of wb/rl.py (NetBot).
#pragma once
#include "engine.hpp"
#include <immintrin.h>
#include <memory>

namespace wb {

struct PySum {   // Python 3.12's sum() of floats is compensated
    double s = 0, c = 0;
    void add(double x) { double t = s + x; if (std::fabs(s) >= std::fabs(x)) c += (s - t) + x; else c += (x - t) + s; s = t; }
    double get() const { return s + c; }
};

// ------------------------------------------------------------------ draw model
struct Fx { int16_t val, cap, ex; u8 ace, back, bit; bool operator==(const Fx& o) const {
    return val == o.val && cap == o.cap && ex == o.ex && ace == o.ace && back == o.back && bit == o.bit; } };

inline int suits_all(const Player& p) { int m = 15; for (int k = 0; k < p.hand.n; k++) { const Card& c = p.c[p.hand.v[k]]; if (c.ench != COLORFUL) m &= 1 << c.suit; } return m; }

inline Fx card_effect(const Player& p, const Card& c) {
    int rank = c.rank, suit = c.suit;
    u64 m = p.has_mask;
    bool num = c.number();
    if (num && rank >= 5 && p.has(R27)) rank--;
    int val = rank >= 11 ? 10 : rank, cap = 0, ex = 0, h = p.hand.n;
    if (c.ench == ROYAL) cap += 3;
    bool wild = c.ench == COLORFUL;
    static const u64 ANY = bit(R22) | bit(R35) | bit(R36) | bit(R32) | bit(R25) | bit(R74) | bit(R82) | bit(R83) | bit(R84) | bit(R85) |
        bit(R86) | bit(R87) | bit(R45) | bit(R47) | bit(R77) | bit(R73) | bit(R81) | bit(R23) | bit(R26) | bit(R41);
    for (m &= ANY; m; m &= m - 1) switch (__builtin_ctzll(m)) {
        case R22: cap += 2; break;
        case R35: cap -= 5; break;
        case R36: if (num && rank >= 8) cap += 4; break;
        case R32: if (num) val += 10; break;
        case R25: {
            int v = rank >= 11 ? 10 : rank; bool same = false;
            for (int k = 0; k < h; k++) same |= p.c[p.hand.v[k]].value() == v;
            if (same) ex++; else cap++;
            break;
        }
        case R74: if (wild || suit == picked(p, R74, 0)) cap++; break;
        case R82: cap += wild ? 2 : (suit & 1); break;
        case R83: cap += wild ? 2 : !(suit & 1); break;
        case R84: ex += wild || suit == 1; break;
        case R85: ex += wild || suit == 0; break;
        case R86: ex += wild || suit == 3; break;
        case R87: ex += wild || suit == 2; break;
        case R45: if (rank >= 11 && p.last >= 0 && p.c[p.last].face()) ex += 3; break;
        case R47: if (rank >= 11 && p.kings_used < 3) { bool all = true; for (int k = 0; k < h; k++) all &= p.c[p.hand.v[k]].face(); if (all) cap += 3; } break;
        case R77: if (p.last >= 0) { const Card& q = p.c[p.last]; if (wild || q.ench == COLORFUL || q.suit == suit) ex++; } break;
        case R73: { int a = suits_all(p), b = wild ? a : a & 1 << suit; ex += 6 * ((b != 0) - (h && a)); break; }
        case R81: if (h < 4) { bool fresh = true; for (int k = 0; k < h; k++) fresh &= p.c[p.hand.v[k]].suit != suit; if (wild || fresh) ex++; } break;
        case R23: if (h % 5 == 4) ex += 2; break;
        case R26: if (h == HAND_LIMIT - 1) ex += 10; break;
        case R41: if (rank >= 11) { int f = 0; for (int k = 0; k < h; k++) f += p.c[p.hand.v[k]].face(); if (f == 1) ex += 3; } break;
        default: break;
    }
    return Fx{(int16_t)val, (int16_t)cap, (int16_t)ex, (u8)(rank == 1), (u8)(c.ench == BACK), (u8)(rank >= 11 ? 1 << (rank - 11) : 8)};
}

inline int settle_bonus(const Player& p) {
    int n = p.hand.n, ex = 0;
    if (p.has(R23)) ex += 2 * (n / 5);
    if (p.has(R26) && n >= HAND_LIMIT) ex += 10;
    if (p.has(R41)) { int f = 0; for (int k = 0; k < n; k++) f += p.c[p.hand.v[k]].face(); if (f >= 2) ex += 3; }
    if (p.has(R66)) ex += p.pile.n / 3;
    if (p.has(R73) && n && suits_all(p)) ex += 6;
    if (p.has(R81)) ex += Game::parade(p);
    return ex;
}
inline int final_points(const Player& p, int pts, int faces) {
    if (faces == 7 && p.has(R46)) return 66;
    if (pts == 21 && p.has(R54)) return 42;
    return pts;
}
inline int face_mask(const Player& p, int skip = -1) {
    int m = 0;
    for (int k = 0; k < p.hand.n; k++) {
        if (p.hand.v[k] == skip) continue;
        int r = p.c[p.hand.v[k]].rank, b = r >= 11 ? 1 << (r - 11) : 8;
        if (m & b) return 8;
        m |= b;
    }
    return m;
}
inline int stand_score(const Player& p) { return final_points(p, p.hand_points(), face_mask(p)) + p.extra_perm + p.round_extra + settle_bonus(p); }

inline const double* profile(const Game& g, Player& p) {
    if (p.prof_round != g.round) {
        int v = 0, c = 0, e = 0, n = p.pile.n;
        for (int k = 0; k < n; k++) { Fx f = card_effect(p, p.c[p.pile.v[k]]); v += f.val + (f.ace ? 4 : 0); c += f.cap; e += f.ex; }
        if (!n) n = 1;
        p.prof[0] = (double)v / n; p.prof[1] = (double)c / n; p.prof[2] = (double)e / n;
        p.prof_round = g.round;
    }
    return p.prof;
}
inline double projected(const Game& g, Player& p, int pts, int cap, double ex, int pile) {
    const double* f = profile(g, p);
    int room = cap - pts;
    if (room <= 0 || pile <= 0) return pts + ex;
    double k = std::min((double)pile, room / std::max(1.5, f[0] - f[1]));
    return std::min(pts + pile * f[0], cap + k * f[1]) + ex + k * f[2];
}

struct Field {      // P(my final score beats or ties every opponent), given what is on the table
    int fixed = -1, n = 0;
    struct Live { double now, bust, stop, mid, width; } live[3];
    Field(Game& g, int me) {
        for (int j = 0; j < 4; j++) {
            Player& q = g.p[j];
            if (j == me || !q.alive || q.busted) continue;
            int now = stand_score(q);
            if (q.stood) { fixed = std::max(fixed, now); continue; }
            int pts = q.hand_points();
            double hi = projected(g, q, pts, q.cap(), now - pts, q.pile.n), gap = std::max(hi, (double)now) - now;
            static const double L[5][3] = {{4, 0.12, 0.75}, {8, 0.28, 0.40}, {22, 0.25, 0.07}, {35, 0.12, 0.03}, {1e9, 0.04, 0.03}};
            int k = 0; while (!(gap < L[k][0])) k++;
            live[n++] = Live{(double)now, L[k][1], L[k][2], now + gap - 3.0, 1.8 + 0.06 * gap};
        }
    }
    double operator()(double s) const {
        if (s < fixed) return 0.0;
        double v = 1.0;
        for (int i = 0; i < n; i++) {
            const Live& l = live[i];
            if (s < l.now) v *= l.bust;
            else {
                double x = (l.mid - s) / l.width, below = x < 30 ? 1.0 / (1.0 + std::exp(x)) : 0.0;
                v *= l.bust + (1 - l.bust) * (l.stop + (1 - l.stop) * below);
            }
        }
        return v;
    }
};

struct DrawModel {
    Game& g; Player& p; Field win; int depth, n = 0, nk = 0; bool goliath;
    Fx e[64]; int cnt[64];
    enum { T = 1, K = 2, S = 4, F = 8 };   // rescues left: R44, R37, R55, R96
    static constexpr double P_BUST = 0.25;
    DrawModel(Game& g, int i, int depth) : g(g), p(g.p[i]), win(g, i), depth(depth), goliath(g.p[i].has(R32)) {}

    double after(int hard, int aces, int cap, int ex, int faces, int resc, int d) {
        int pts = hard, a = aces;
        while (a > 0 && pts + 10 <= cap) { pts += 10; a--; }
        double v = win(final_points(p, pts, faces) + ex);
        int left = n - (depth - d);
        if (v < 1.0 && left > 0) {
            if (d > 0) v = std::max(v, draw(hard, aces, cap, ex, faces, resc, d));
            else v = std::max(v, (1 - P_BUST) * win(projected(g, p, pts, cap, ex, left) - 2.5));
        }
        return v;
    }
    double outcome(const Fx& f, int hard, int aces, int cap, int ex, int faces, int resc, int d) {
        int h2 = hard + f.val, a2 = aces + f.ace, c2 = cap + f.cap, pts = h2, a = a2;
        while (a > 0 && pts + 10 <= c2) { pts += 10; a--; }
        int f2 = (faces & f.bit || f.bit == 8) ? 8 : faces | f.bit;
        double skip = f.back ? after(hard + (goliath && f.bit == 8 && !f.ace ? 10 : 0), aces, c2, ex + f.ex, faces, resc, d - 1) : 0.0;
        if (pts <= c2) return std::max(skip, after(h2, a2, c2, ex + f.ex, f2, resc, d - 1));
        double bonus = 0.0;
        if (resc) {
            int r = resc;
            if (r & T && pts - c2 >= 9) { r &= ~T; c2 += 10; }
            if (r & K) { r &= ~K; c2 += 2; bonus = 0.12; }
            if (pts > c2) {
                if (r & S && pts <= 24) return std::max(skip, bonus + after(21, a2, c2, ex + f.ex, 8, r & ~S, d - 1));
                if (r & F) return std::max(skip, bonus + after(h2 - c2, a2, c2, ex + f.ex, f2, r & ~F, d - 1));
                return std::max(skip, bonus);
            }
            return std::max(skip, bonus + after(h2, a2, c2, ex + f.ex, f2, r, d - 1));
        }
        return skip;
    }
    double draw(int hard, int aces, int cap, int ex, int faces, int resc, int d) {
        PySum s;
        for (int k = 0; k < nk; k++) s.add((double)cnt[k] / n * outcome(e[k], hard, aces, cap, ex, faces, resc, d));
        return s.get();
    }
    // out: P(first) standing, P(first) drawing, P(bust); quick skips the look-ahead when the choice is clear
    void values(double* out, bool quick) {
        out[0] = win(stand_score(p)); out[1] = out[2] = 0;
        if (quick && out[0] >= 1.0) { out[0] = 1; return; }
        n = p.pile.n;
        for (int k = 0; k < n; k++) {
            Fx f = card_effect(p, p.c[p.pile.v[k]]);
            int j = 0; while (j < nk && !(e[j] == f)) j++;
            if (j == nk) { if (nk == 64) { j = 63; } else { e[nk] = f; cnt[nk++] = 0; } }
            cnt[j]++;
        }
        bool trim = p.has(R95) && p.hand.n >= 3;
        int resc = 0;
        if (p.has(R44) && !(p.used & bit(R44))) resc |= T;
        if (p.has(R37) && !(p.used & bit(R37))) resc |= K;
        if (p.has(R55) && !(p.used & bit(R55))) resc |= S;
        if (p.has(R96) && !(p.used & bit(R96))) resc |= F;
        int ex0 = p.extra_perm + p.round_extra + settle_bonus(p), hard0 = p.hard(), aces0 = p.aces(), cap0 = p.cap();
        if (trim) { hard0 -= p.c[p.hand.v[0]].value(); depth = 1; }
        PySum b; bool any = false;
        for (int k = 0; k < nk; k++) if (!e[k].back && hard0 + e[k].val > cap0 + e[k].cap) { b.add((double)cnt[k] / n); any = true; }
        out[2] = b.get();
        if (quick && !any && !(p.has(R46) || p.has(R54) || p.has(R73))) { out[1] = 1; out[2] = 0; return; }
        int faces0 = face_mask(p);
        if (p.has(R63) && n >= 12) {
            struct V { double v; int k; } vals[64];
            for (int k = 0; k < nk; k++) vals[k] = V{outcome(e[k], hard0, aces0, cap0, ex0, faces0, resc, depth), cnt[k]};
            std::sort(vals, vals + nk, [](const V& a, const V& b) { return a.v != b.v ? a.v > b.v : a.k > b.k; });
            double left = n, tot = (double)n * (n - 1) * (n - 2);
            for (int k = 0; k < nk; k++) {
                double rest = left - vals[k].k;
                out[1] += vals[k].v * (left * (left - 1) * (left - 2) - rest * (rest - 1) * (rest - 2)) / tot;
                left = rest;
            }
        } else out[1] = draw(hard0, aces0, cap0, ex0, faces0, resc, depth);
    }
};

inline bool smart_draw(Game& g, int i, double risk = 0.0, int depth = 1) {
    if (!g.p[i].pile.n) return false;
    double v[3];
    DrawModel(g, i, depth).values(v, true);
    return v[1] > v[0] - risk + 1e-9 && v[1] > 0.01;
}

// ------------------------------------------------------------------ card valuation
constexpr u64 SEVENS = 1ULL << R51 | 1ULL << R52 | 1ULL << R53 | 1ULL << R54 | 1ULL << R55 | 1ULL << R56;
constexpr u64 COURTS = 1ULL << R41 | 1ULL << R42 | 1ULL << R43 | 1ULL << R45 | 1ULL << R46 | 1ULL << R47;
constexpr u64 SUITY = 1ULL << R72 | 1ULL << R73 | 1ULL << R74 | 1ULL << R75 | 1ULL << R76 | 1ULL << R77 | 1ULL << R84 | 1ULL << R85 | 1ULL << R86 | 1ULL << R87;
static const int VOWS[4][2] = {{R84, 1}, {R85, 0}, {R86, 3}, {R87, 2}};

inline int suit_of(const Player& p) {
    for (int b : {R74, R76, R72, R71}) { int s = p.suit_pick[suit_slot(b)]; if (s >= 0) return s; }
    int want[4] = {};
    for (int k = 0; k < p.deck.n; k++) want[p.c[p.deck.v[k]].suit]++;
    for (auto& w : VOWS) if (p.has(w[0])) want[w[1]] += 4;
    int s = 0; for (int k = 1; k < 4; k++) if (want[k] > want[s]) s = k;
    return s;
}

struct Need {
    u64 bl; int n, main; double fill, rank[14], net[14], suit[5];
    bool has(int b) const { return bl >> b & 1; }
    explicit Need(const Player& p) : bl(p.has_mask) {
        n = std::max(1, (int)p.deck.n);
        int total = 0, nums = 0, held = 0;
        for (int k = 0; k < p.deck.n; k++) { const Card& c = p.c[p.deck.v[k]]; total += c.value(); nums += c.number(); if (c.rank >= 11) held |= 1 << c.rank; }
        if (has(R32)) total += 10 * nums;
        fill = (double)total / std::max(10, p.cap());
        main = suit_of(p);
        u64 sevens = bl & SEVENS, courts = bl & COURTS;
        bool small = bl & (bit(R27) | bit(R24) | bit(R22));
        double face = 0, other = 0;
        if (courts) {
            face = 0.8 * __builtin_popcountll(bl & (bit(R41) | bit(R43) | bit(R47))) + 2.0 * has(R45) + 1.5 * has(R42);
            other = -0.8;
            if (has(R46)) { face += n > 6 ? 1.0 : 0; other -= 1.5; }
        }
        double slope = fill > 2.0 ? -0.10 : fill < 1.3 ? 0.12 : 0.0;
        for (int r = 1; r < 14; r++) {
            bool num = r >= 2 && r <= 10;
            int val = std::min(r, 10); double v = r == 1 ? 1.6 : 0.0, nt = val;
            if (num && r >= 8 && has(R36)) { v += 4; nt -= 4; }
            if (has(R32)) v += num ? 2.0 : -1.0;
            if (small) v += val <= 4 ? 1.0 : -0.15 * (val - 4);
            if (has(R25) && val <= 5) v += 0.4;
            if (sevens) {
                if (r == 7) v += 1.0 + 0.8 * __builtin_popcountll(sevens & (bit(R52) | bit(R54) | bit(R55) | bit(R56)));
                else if (has(R53) && num) v += 0.6 - 0.2 * std::abs(r - 7);
            }
            if (courts) v += r >= 11 ? face + (has(R46) && !(held >> r & 1) ? 3.0 : 0) : other;
            rank[r] = v + slope * nt; net[r] = nt;
        }
        for (int k = 0; k < 5; k++) {
            double v = 0.0;
            if (has(R74) && (k == 4 || k == picked(p, R74, main))) v += 1.6 - slope;
            if (has(R76) && (k == 4 || k == picked(p, R76, main))) v += 1.2;
            if (k == 4 || k == main) v += 1.2 * has(R77) + 1.2 * (has(R73) || has(R75));
            if (has(R82)) v += k == 4 ? 2 : (k & 1);
            if (has(R83)) v += k == 4 ? 2 : !(k & 1);
            for (auto& w : VOWS) if (has(w[0]) && (k == 4 || k == w[1])) v += 1.5;
            if (k == 4) v += 0.3 + 0.5 * has(R81);
            suit[k] = v;
        }
    }
    double worth(int r, int s, int e) const {
        double v = rank[r] + suit[e == COLORFUL ? 4 : s];
        if (e == BACK) v += 1.2 + 0.08 * net[r]; else if (e == ROYAL) v += 1.3; else if (e == GOLD) v += 1.4;
        return v;
    }
    double worth(const Card& c) const { return worth(c.rank, c.suit, c.ench); }
    double average(const Player& p) const { PySum s; for (int k = 0; k < p.deck.n; k++) s.add(worth(p.c[p.deck.v[k]])); return s.get() / n; }
};
inline double size_gain(u64 bl) {
    auto h = [bl](int b) { return (double)(bl >> b & 1); };
    return 0.5 * h(R65) + 0.35 * h(R66) + 0.6 * h(R62) + 0.3 * h(R63) - 2.0 * h(R46) - 0.15;
}
inline double effect_value(const Player& p, const Card& c, int eff, const Need& need) {
    double w = need.worth(c);
    if (eff == E_DELETE) {
        if (need.n <= (need.has(R46) ? 3 : 6)) return -9.0;
        if (need.has(R46) && c.face()) { int m = 0; for (int k = 0; k < p.deck.n; k++) m += p.c[p.deck.v[k]].rank == c.rank; if (m == 1) return -9.0; }
        return -0.9 * w - size_gain(need.bl) + 0.2;
    }
    if (eff == E_RANK7) return need.worth(7, c.suit, c.ench) - w;
    if (eff == E_ACE) return need.worth(1, c.suit, c.ench) - w;
    if (eff <= E_S3) return need.worth(c.rank, eff - E_S0, c.ench) - w;
    return need.worth(c.rank, c.suit, eff - E_E1 + 1) - w;
}
inline double add_value(const Player& p, const Card& c, const Need& need) { return need.worth(c) - 0.7 * need.average(p) + size_gain(need.bl); }

inline double blessing_fit(const Player& p, int b) {
    int k = 0, n = p.deck.n;
    auto count = [&](auto f) { int m = 0; for (int i = 0; i < n; i++) m += f(p.c[p.deck.v[i]]); return m; };
    switch (b) {
        case R36: return 0.6 * (count([](const Card& c) { return c.rank >= 8 && c.rank <= 10; }) - 3);
        case R72: case R74: case R76: case R71: case R77:
            for (int s = 0; s < 4; s++) k = std::max(k, count([s](const Card& c) { return c.has_suit(s); }));
            return 0.6 * (k - 4);
        case R84: case R85: case R86: case R87: { int s = b == R84 ? 1 : b == R85 ? 0 : b == R86 ? 3 : 2; return 0.8 * (count([s](const Card& c) { return c.has_suit(s); }) - 2.5); }
        case R41: case R42: case R43: case R45: case R46: case R47: return 0.8 * (count([](const Card& c) { return c.face(); }) - 3);
        case R24: case R27: case R22: case R25: return 0.4 * (count([](const Card& c) { return c.value() <= 4; }) - 3);
        case R51: case R52: case R54: case R55: case R56: return 0.8 * (count([](const Card& c) { return c.rank == 7; }) - 1);
        case R63: case R64: return n >= 12 ? 1.0 : -1.0;
        case R65: case R66: return 0.3 * (n - 11);
        default: return 0.0;
    }
}
inline double blessing_value(const Player& p, int b, u64 wish = 0) {
    double v = VALUE[b] + blessing_fit(p, b);
    for (int k = 0; k < p.n_bless; k++) v += PAIR[b][p.bless[k]];
    if (wish >> b & 1) v += K_WISH;
    return v;
}
inline double item_value(const Player& p, int key, const Need& need, double avg) {
    if (key == SUIT_CHANGE) {
        int off = 0; for (int k = 0; k < p.deck.n; k++) off += !p.c[p.deck.v[k]].has_suit(need.main);
        return ITEM_V[key] * __builtin_popcountll(need.bl & SUITY) * std::min(1.0, 2 * ((double)off / need.n));
    }
    if (key >= SUIT_CHANGE) return ITEM_V[key];
    double best;
    if (key == ENH_PACK) best = std::max(need.worth(4, need.main, BACK), need.worth(9, need.main, ROYAL));
    else {
        static const int REP[8][4] = {{2, 0, 4, 1}, {8, 0, 9, 1}, {11, 0, 13, 1}, {0, 0, 0, 0}, {3, 0, 9, 0}, {3, 1, 9, 1}, {3, 2, 9, 2}, {3, 3, 9, 3}};
        const int* r = REP[key]; best = std::max(need.worth(r[0], r[1], NONE), need.worth(r[2], r[3], NONE));
    }
    return ITEM_V[key] + K_ITEM * (best - 0.7 * avg + size_gain(need.bl));
}

// ------------------------------------------------------------------ StrongPolicy / BuilderPolicy
// Somebody who is done has more than I get by standing: a bust costs no more than that, so people go on.
inline bool behind(const Game& g, int i) {
    if (!g.p[i].pile.n) return false;
    int mine = stand_score(g.p[i]);
    for (int j = 0; j < 4; j++) if (j != i && g.p[j].alive && g.p[j].stood && !g.p[j].busted && stand_score(g.p[j]) > mine) return true;
    return false;
}

struct StrongBot : Policy {
    double risk; u64 wish; bool chase = false;      // chase: never stand on a lost round
    bool seek = false;                              // the wish is a whole set: look for its blessings, take them first
    explicit StrongBot(u64 wish = 0, double risk = 0) : risk(risk), wish(wish) {}
    bool decide_draw(Game& g, int i) override { return (chase && behind(g, i)) || smart_draw(g, i, risk); }
    bool back_discard(Game& g, int i, int card) override {
        Player& p = g.p[i];
        int cap = p.cap(), pts = p.hand_points();
        if (pts > cap) return true;
        if (final_points(p, pts, face_mask(p)) > pts) return false;
        if (p.has(R46)) return face_mask(p, card) < 8 && face_mask(p) >= 8;
        int v = p.c[card].value(), room = cap - (p.hard() - v), supply = 0;
        for (int k = 0; k < p.pile.n; k++) supply += p.c[p.pile.v[k]].value();
        return v >= 8 && supply > 1.8 * room && p.pile.n >= 4 && room > 14;
    }
    int recruit(Game& g, int i, const int* look, int n) override {
        Player& p = g.p[i];
        int cap = p.cap(), hard = p.hard(), aces = p.aces(), ex = p.extra_perm + p.round_extra + settle_bonus(p), mask = face_mask(p), best = 0;
        Field win(g, i);
        double bv = -1.0;
        for (int k = 0; k < n; k++) {
            const Card& c = p.c[look[k]];
            Fx f = card_effect(p, c);
            int pts = hard + f.val, a = aces + f.ace, c2 = cap + f.cap;
            while (a > 0 && pts + 10 <= c2) { pts += 10; a--; }
            double v;
            if (pts > c2) v = f.back ? 0.05 : -0.5;
            else {
                int s = final_points(p, pts, (mask & f.bit || f.bit == 8) ? 8 : mask | f.bit) + ex + f.ex;
                v = std::max(win(s), 0.7 * win(projected(g, p, pts, c2, ex + f.ex, p.pile.n - 1) - 2.5)) + 0.002 * s;
                v += 0.02 * (c.ench == GOLD);
            }
            if (v > bv) { best = k; bv = v; }
        }
        return best;
    }
    int choose_suit(Game& g, int i, int) override { return suit_of(g.p[i]); }
    void choose_delete(Game& g, int i, int* ids, int n) override {
        const Player& p = g.p[i]; Need need(p);
        std::stable_sort(ids, ids + n, [&](int a, int b) { return need.worth(p.c[a]) < need.worth(p.c[b]); });
    }
    int ench_target(Game& g, int i, const int* ids, int n, int ench) override {
        const Player& p = g.p[i]; Need need(p);
        int best = 0; double bv = -1e9;
        for (int k = 0; k < n; k++) {
            double v = effect_value(p, p.c[ids[k]], E_E1 + ench - 1, need) + (ench == BACK ? 0.05 * p.c[ids[k]].value() : 0);
            if (v > bv) { bv = v; best = k; }
        }
        return best;
    }
    int choose_pack(Game& g, int i, const Card* cards, Shop&) override {
        const Player& p = g.p[i]; Need need(p);
        int best = 0;
        for (int k = 1; k < 3; k++) if (need.worth(cards[k]) > need.worth(cards[best])) best = k;
        return add_value(p, cards[best], need) > -0.5 ? best : -1;
    }
    Change best_change(const Player& p, const int* view, int n, const int* eff, int m) {
        Need need(p);
        Change best{-1, 0}; double bv = -1e9;
        for (int k = 0; k < n; k++) for (int j = 0; j < m; j++) {
            double v = effect_value(p, p.c[view[k]], eff[j], need);
            if (v > bv) { bv = v; best = Change{view[k], eff[j]}; }
        }
        return bv > 0 ? best : Change{-1, 0};
    }
    Change free_change(Game& g, int i, const int* view, int n, const int* eff, Shop&) override { return best_change(g.p[i], view, n, eff, 4); }
    Change suit_change(Game& g, int i, const int* view, int n, Shop&) override { static const int e[4] = {E_S0, E_S1, E_S2, E_S3}; return best_change(g.p[i], view, n, e, 4); }
    Change ench_change(Game& g, int i, const int* view, int n, Shop&) override { static const int e[4] = {E_E1, E_E2, E_E3, E_E4}; return best_change(g.p[i], view, n, e, 4); }

    int shop_step(Game& g, int i, Shop& s) override {
        Player& p = g.p[i];
        bool open = p.n_main < 4;
        double lam = open ? K_GOLD_EARLY : K_GOLD_LATE, bv = 0.0, avg = 0;
        int best = -1;
        alignas(Need) char mem[sizeof(Need)]; Need* need = nullptr;
        for (int k = 0; k < s.n; k++) {
            const Offer& o = s.offers[k];
            if (o.sold || s.prices[k] > p.gold) continue;
            double v;
            if (o.bless) {
                if (p.has(o.key) || (o.key >= N_MAIN ? p.n_extra >= 2 : !open)) continue;
                v = blessing_value(p, o.key, wish) - lam * s.prices[k];
                if (seek && wish >> o.key & 1) v += 20;
                if (v < K_LOOK_BLESS - lam * (s.refresh_cost + 1) && p.gold > s.refresh_cost && o.key < N_MAIN) continue;
                v += 10;
            } else {
                if (!need) { need = new (mem) Need(p); avg = need->average(p); }
                v = item_value(p, o.key, *need, avg) - lam * s.prices[k];
            }
            if (v > bv) { best = k; bv = v; }
        }
        if (seek && open && wish & ~p.has_mask && !(best >= 0 && s.offers[best].bless && wish >> s.offers[best].key & 1)) {
            const int price = s.bought ? 6 : 3;      // one more look when a piece could still be paid for afterwards
            if (p.gold - s.refresh_cost >= price && s.refresh_cost < REFRESH_CAP) return BUY_REFRESH;
        }
        if (best >= 0) return best;
        if (p.gold >= s.refresh_cost) {
            int low = 1000; for (int k = 0; k < s.n; k++) if (s.offers[k].bless) low = std::min(low, s.prices[k]);
            if (low == 1000) low = 3;
            bool can = open && p.gold - s.refresh_cost >= low;
            double gain = can ? K_LOOK_BLESS * 0.35 : p.gold > s.refresh_cost ? K_LOOK_ITEM : 0.0;
            if ((s.refresh_cost == 0 && p.gold > 0) || gain > lam * s.refresh_cost + (s.refresh_cost > 2 ? 0.5 : 0)) return BUY_REFRESH;
        }
        return BUY_END;
    }
};

// ------------------------------------------------------------------ HeuristicPolicy / ArchetypePolicy
struct BasicBot : Policy {
    double base_risk; u64 wish; bool chase = false;
    explicit BasicBot(u64 wish = 0, double risk = 0.35) : base_risk(risk), wish(wish) {}

    static int main_suit(const Player& p) {
        for (int b : {R74, R72, R76, R71}) { int s = p.suit_pick[suit_slot(b)]; if (s >= 0) return s; }
        return most_suit(p);
    }
    static int most_suit(const Player& p) {
        int n[4] = {}; for (int k = 0; k < p.deck.n; k++) n[p.c[p.deck.v[k]].suit]++;
        int s = 0; for (int k = 1; k < 4; k++) if (n[k] > n[s]) s = k;
        return s;
    }
    static double worth(const Player& p, const Card& c) {
        double v = 0.0; int val = c.value();
        if (p.has(R36)) v += c.number() && c.rank >= 8 ? 3 : -1;
        if (p.has(R54) || p.has(R55) || p.has(R53)) v += c.rank == 7 ? 3 : 0;
        if (p.has(R46) || p.has(R47) || p.has(R41) || p.has(R43)) v += c.face() ? 2 : -1;
        if (p.has(R24) || p.has(R27)) v += val <= 4 ? 1 : -1;
        if (p.has_mask & (bit(R74) | bit(R72) | bit(R73) | bit(R75) | bit(R76) | bit(R77))) v += c.has_suit(main_suit(p)) ? 1.5 : 0;
        static const double E[5] = {0, 1.5, 1.0, 2.0, 1.5};
        v += E[c.ench];
        if (c.ace()) v += 1.5;
        if (!(p.has_mask & (bit(R36) | bit(R31) | bit(R46) | bit(R47)))) v += (6 - std::abs(val - 6)) * 0.2;
        return v;
    }
    static double gain(const Player& p, const Card& c, int e) {
        double before = worth(p, c); Card t = c;
        if (e == E_RANK7) t.rank = 7; else if (e == E_ACE) t.rank = 1;
        else if (e == E_DELETE) return p.deck.n > 6 ? -before + 0.5 : -99;
        else if (e <= E_S3) t.suit = (u8)(e - E_S0); else t.ench = (u8)(e - E_E1 + 1);
        return worth(p, t) - before;
    }
    static bool outcome(const Player& p, const Card& c, int& pts, int& cap) {
        int rank = c.rank;
        if (p.has(R27) && c.number() && rank >= 5) rank--;
        bool num = rank >= 2 && rank <= 10;
        int val = rank >= 11 ? 10 : rank;
        cap = p.cap();
        if (c.ench == ROYAL) cap += 3;
        if (p.has(R22)) cap += 2;
        if (p.has(R35)) cap -= 5;
        if (p.has(R36) && num && rank >= 8) cap += 4;
        if (p.has(R25)) { bool same = false; for (int k = 0; k < p.hand.n; k++) same |= p.c[p.hand.v[k]].value() == val; if (!same) cap++; }
        if (p.has(R74) && c.has_suit(picked(p, R74, 0))) cap++;
        bool wild = c.ench == COLORFUL;
        if (p.has(R82)) cap += wild ? 2 : (c.suit & 1);
        if (p.has(R83)) cap += wild ? 2 : !(c.suit & 1);
        if (p.has(R47) && p.kings_used < 3 && c.face()) { bool all = true; for (int k = 0; k < p.hand.n; k++) all &= p.c[p.hand.v[k]].face(); if (all) cap += 3; }
        pts = p.hard() + val;
        if (p.has(R32) && num) pts += 10;
        int aces = p.aces() + (rank == 1);
        for (int k = 0; k < aces; k++) if (pts + 10 <= cap) pts += 10;
        return pts > cap;
    }
    bool decide_draw(Game& g, int i) override {
        Player& p = g.p[i];
        int n = p.pile.n, busts = 0;
        if (!n) return false;
        if (chase && behind(g, i)) return true;
        for (int k = 0; k < n; k++) { int a, b; const Card& c = p.c[p.pile.v[k]]; busts += outcome(p, c, a, b) && c.ench != BACK; }
        if (!busts) return true;
        double pb = (double)busts / n;
        if ((p.has(R96) && !(p.used & bit(R96))) || (p.has(R55) && !(p.used & bit(R55)))) pb *= 0.3;
        int my = p.hand_points() + p.extra_perm + p.round_extra, threat = -1; bool active = false;
        for (int j = 0; j < 4; j++) if (j != i && g.p[j].alive) {
            const Player& q = g.p[j];
            if (!q.busted) threat = std::max(threat, q.hand_points() + q.extra_perm + q.round_extra);
            active |= !q.stood;
        }
        double risk = base_risk;
        if (my <= threat) risk = 0.65; else if (!active) return false;
        if (p.has(R26) && p.hand.n >= 10) risk += 0.1;
        return pb < risk;
    }
    bool back_discard(Game& g, int i, int) override { return g.p[i].hand_points() > g.p[i].cap(); }
    int recruit(Game& g, int i, const int* look, int n) override {
        const Player& p = g.p[i]; int room = p.cap() - p.hand_points(), best = -1, bk = -1;
        for (int k = 0; k < n; k++) { const Card& c = p.c[look[k]]; int key = (c.ench == GOLD || c.ench == ROYAL) * 100 + c.value(); if (c.value() <= room && key > bk) { bk = key; best = k; } }
        if (best >= 0) return best;
        best = 0; for (int k = 1; k < n; k++) if (p.c[look[k]].value() < p.c[look[best]].value()) best = k;
        return best;
    }
    int choose_suit(Game& g, int i, int) override { return most_suit(g.p[i]); }
    void choose_delete(Game& g, int i, int* ids, int n) override { const Player& p = g.p[i]; std::stable_sort(ids, ids + n, [&](int a, int b) { return worth(p, p.c[a]) < worth(p, p.c[b]); }); }
    int ench_target(Game& g, int i, const int* ids, int n, int) override { const Player& p = g.p[i]; int b = 0; for (int k = 1; k < n; k++) if (worth(p, p.c[ids[k]]) > worth(p, p.c[ids[b]])) b = k; return b; }
    int choose_pack(Game& g, int i, const Card* c, Shop&) override { const Player& p = g.p[i]; int b = 0; for (int k = 1; k < 3; k++) if (worth(p, c[k]) > worth(p, c[b])) b = k; return b; }
    Change free_change(Game& g, int i, const int* view, int n, const int* eff, Shop&) override {
        const Player& p = g.p[i]; Change best{-1, 0}; double bv = -1e9;
        for (int k = 0; k < n; k++) for (int j = 0; j < 4; j++) { double v = gain(p, p.c[view[k]], eff[j]); if (v > bv) { bv = v; best = Change{view[k], eff[j]}; } }
        return best;
    }
    Change suit_change(Game& g, int i, const int* view, int n, Shop&) override {
        const Player& p = g.p[i]; int s = main_suit(p), b = -1; double bv = -1e9;
        for (int k = 0; k < n; k++) { const Card& c = p.c[view[k]]; if (c.suit != s && c.ench != COLORFUL && worth(p, c) > bv) { bv = worth(p, c); b = view[k]; } }
        if (b < 0) for (int k = 0; k < n; k++) if (worth(p, p.c[view[k]]) > bv) { bv = worth(p, p.c[view[k]]); b = view[k]; }
        return Change{b, E_S0 + s};
    }
    Change ench_change(Game& g, int i, const int* view, int n, Shop&) override {
        const Player& p = g.p[i]; int b = view[0]; double bv = -1e9;
        for (int k = 0; k < n; k++) { double v = p.c[view[k]].ench == NONE ? worth(p, p.c[view[k]]) : -99; if (v > bv) { bv = v; b = view[k]; } }
        int e = p.has(R82) || p.has(R83) || p.has(R73) || p.has(R81) ? COLORFUL : p.has(R36) || p.has(R31) ? ROYAL : p.has(R98) || p.has(R33) ? GOLD : BACK;
        return Change{b, E_E1 + e - 1};
    }
    static double item_score(const Player& p, int key) {
        if (key < 8) {
            if (key == LARGE_PACK && p.has(R36)) return 4.0;
            if (key == FACE_PACK && (p.has(R46) || p.has(R47) || p.has(R41))) return 4.0;
            if (key == SMALL_PACK && (p.has(R24) || p.has(R27))) return 3.0;
            return key == ENH_PACK ? 2.5 : 1.0;
        }
        if (key == ENCH_CHANGE) return 2.5;
        if (key == SUIT_CHANGE) return p.has_mask & (bit(R74) | bit(R73) | bit(R75) | bit(R76) | bit(R72)) ? 3.0 : 0.8;
        return 2.0;
    }
    int shop_step(Game& g, int i, Shop& s) override {
        const Player& p = g.p[i]; int best = -1; double bv = 0.0; bool unsold = false;
        for (int k = 0; k < s.n; k++) {
            const Offer& o = s.offers[k];
            unsold |= o.bless && !o.sold;
            if (o.sold || s.prices[k] > p.gold) continue;
            double v;
            if (o.bless) {
                if (o.key >= N_MAIN ? p.n_extra >= 2 : p.n_main >= 4) continue;
                v = BASIC_VALUE[o.key];
                for (auto& y : SYNERGY) if ((o.key == y[0] && p.has(y[1])) || (o.key == y[1] && p.has(y[0]))) v += y[2];
                if (wish >> o.key & 1) v += 6;
                if (o.key == R99 && p.gold > 10) v -= 2;
                v = v / std::max(1, s.prices[k]) * 4;
            } else v = item_score(p, o.key) / std::max(1, s.prices[k]) * 2;
            if (v > bv) { best = k; bv = v; }
        }
        if (best >= 0 && bv >= 1.0) return best;
        return p.n_main < 4 && p.gold >= s.refresh_cost + 6 && !unsold ? BUY_REFRESH : BUY_END;
    }
};

// ------------------------------------------------------------------ ShopNet
constexpr int STATE_DIM = N_BLESS + 36, N_KEYS = N_BLESS + 11, OFFER_DIM = N_KEYS + 8, SLOTS = 6, N_ACT = SLOTS + 2;

template <int SD> struct ShopWeights {
    int h = 0, e = 0;
    // row-major weights, stored transposed (input first) so that sparse inputs and small batches vectorise well
    float s1[SD][256], b1[256], s2[256][256], b2[256], o1[OFFER_DIM][128], bo[128], ms[256][128], mo[128][128], mt[128][128], bm[128],
          sw[128], sb, ow[2][384], ob[2];
};
typedef ShopWeights<STATE_DIM> Net;
inline void axpy(float* y, const float* x, float a, int n) {      // n is a multiple of 8
    __m256 f = _mm256_set1_ps(a);
    for (int k = 0; k < n; k += 8) _mm256_storeu_ps(y + k, _mm256_fmadd_ps(f, _mm256_loadu_ps(x + k), _mm256_loadu_ps(y + k)));
}
inline float dot(const float* x, const float* y, int n) {
    __m256 s = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(y + k), s);
    alignas(32) float t[8]; _mm256_store_ps(t, s);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

// Which of x[0..n) are not zero, without a jump the processor would have to guess
inline int nonzero(const float* x, int n, int* at) { int m = 0; for (int k = 0; k < n; k++) { at[m] = k; m += x[k] != 0; } return m; }
inline void relu(float* x, int n) { for (int k = 0; k < n; k += 8) _mm256_storeu_ps(x + k, _mm256_max_ps(_mm256_loadu_ps(x + k), _mm256_setzero_ps())); }
// y += sum of x[k] * row k of w over the k in at[0..m); rows are `stride` apart
inline void add_rows(float* y, const float* w, int stride, const float* x, const int* at, int m, int n) {
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        const float *a = w + (size_t)at[i] * stride, *b = w + (size_t)at[i + 1] * stride, *c = w + (size_t)at[i + 2] * stride, *d = w + (size_t)at[i + 3] * stride;
        const __m256 p = _mm256_set1_ps(x[at[i]]), q = _mm256_set1_ps(x[at[i + 1]]), r = _mm256_set1_ps(x[at[i + 2]]), s = _mm256_set1_ps(x[at[i + 3]]);
        for (int k = 0; k < n; k += 8) {
            __m256 v = _mm256_fmadd_ps(p, _mm256_loadu_ps(a + k), _mm256_loadu_ps(y + k));
            v = _mm256_fmadd_ps(q, _mm256_loadu_ps(b + k), v); v = _mm256_fmadd_ps(r, _mm256_loadu_ps(c + k), v);
            _mm256_storeu_ps(y + k, _mm256_fmadd_ps(s, _mm256_loadu_ps(d + k), v));
        }
    }
    for (; i < m; i++) axpy(y, w + (size_t)at[i] * stride, x[at[i]], n);
}
// out[k] += row k of w times v, for the k in at[0..m)
inline void dot_rows(float* out, const float* w, int stride, const float* v, const int* at, int m, int n) {
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        const float *a = w + (size_t)at[i] * stride, *b = w + (size_t)at[i + 1] * stride, *c = w + (size_t)at[i + 2] * stride, *d = w + (size_t)at[i + 3] * stride;
        __m256 p = _mm256_setzero_ps(), q = p, r = p, s = p;
        for (int k = 0; k < n; k += 8) {
            const __m256 x = _mm256_loadu_ps(v + k);
            p = _mm256_fmadd_ps(x, _mm256_loadu_ps(a + k), p); q = _mm256_fmadd_ps(x, _mm256_loadu_ps(b + k), q);
            r = _mm256_fmadd_ps(x, _mm256_loadu_ps(c + k), r); s = _mm256_fmadd_ps(x, _mm256_loadu_ps(d + k), s);
        }
        p = _mm256_hadd_ps(_mm256_hadd_ps(p, q), _mm256_hadd_ps(r, s));
        alignas(16) float t[4]; _mm_store_ps(t, _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1)));
        for (int z = 0; z < 4; z++) out[at[i + z]] += t[z];
    }
    for (; i < m; i++) out[at[i]] += dot(w + (size_t)at[i] * stride, v, n);
}

inline void encode_state(const Game& g, const Player& p, const Shop& s, const Need& need, double avg, float* o) {
    memset(o, 0, sizeof(float) * STATE_DIM);
    for (int k = 0; k < p.n_bless; k++) o[p.bless[k]] = 1;
    float* r = o + N_BLESS;
    int in_suit = 0, faces = 0;
    for (int k = 0; k < p.deck.n; k++) {
        const Card& c = p.c[p.deck.v[k]];
        r[c.rank == 1 ? 0 : c.rank >= 11 ? 10 : c.rank - 1] += 0.2f; r[11 + c.suit] += 0.2f; r[15 + c.ench] += 0.2f;
        in_suit += c.has_suit(need.main); faces += c.face();
    }
    float* q = r + 20; double n = std::max(1, (int)p.deck.n);
    const double v[16] = {n / 15, p.gold / 20.0, p.hp / 10.0, g.round / 10.0, p.cap_perm / 20.0, p.extra_perm / 10.0, p.n_main / 4.0, p.n_extra / 2.0,
        (double)p.no_gold, s.refresh_cost / 5.0, need.fill / 5, avg / 5, in_suit / n, faces / n, round_row(g.round + 1)[5] / 3.0, (double)(p.n_main < 4)};
    for (int k = 0; k < 16; k++) q[k] = (float)v[k];
}
inline void encode_offer(const Player& p, const Offer& of, int price, const Need& need, double avg, float* o) {
    memset(o, 0, sizeof(float) * OFFER_DIM);
    if (of.sold) return;
    o[of.bless ? of.key : N_BLESS + of.key] = 1;
    float* j = o + N_KEYS;
    j[0] = 1; j[1] = (float)(price / 10.0); j[2] = price <= p.gold; j[3] = of.bless;
    if (of.bless) {
        int pair = 0; for (int k = 0; k < p.n_bless; k++) pair += PAIR[of.key][p.bless[k]];
        j[4] = (float)(blessing_value(p, of.key) / 10); j[5] = (float)(pair / 5.0); j[6] = (float)(blessing_fit(p, of.key) / 3);
    } else j[7] = (float)(item_value(p, of.key, need, avg) / 3);
}

// x: the state, f[k]: slot k (n of them; the missing ones up to SLOTS count as empty). z: slots, refresh, leave
template <int SD> void shop_scores(const ShopWeights<SD>& w, const float* x, const float (*f)[OFFER_DIM], int n, float* z) {
    alignas(32) float a[256], b[256], e[SLOTS][128], top[128], base[128], m[128];
    int at[SD + 1];
    memcpy(a, w.b1, sizeof(float) * w.h);
    add_rows(a, w.s1[0], 256, x, at, nonzero(x, SD, at), w.h); relu(a, w.h);
    memcpy(b, w.b2, sizeof(float) * w.h);
    add_rows(b, w.s2[0], 256, a, at, nonzero(a, w.h, at), w.h); relu(b, w.h);
    for (int k = 0; k < SLOTS; k++) {
        memcpy(e[k], w.bo, sizeof(float) * w.e);
        if (k < n) add_rows(e[k], w.o1[0], 128, f[k], at, nonzero(f[k], OFFER_DIM, at), w.e);
        relu(e[k], w.e);
    }
    for (int j = 0; j < w.e; j++) { top[j] = e[0][j]; for (int k = 1; k < SLOTS; k++) top[j] = std::max(top[j], e[k][j]); }
    memcpy(base, w.bm, sizeof(float) * w.e);
    add_rows(base, w.ms[0], 128, b, at, nonzero(b, w.h, at), w.e);
    add_rows(base, w.mt[0], 128, top, at, nonzero(top, w.e, at), w.e);
    for (int k = 0; k < n; k++) {
        memcpy(m, base, sizeof(float) * w.e);
        add_rows(m, w.mo[0], 128, e[k], at, nonzero(e[k], w.e, at), w.e); relu(m, w.e);
        z[k] = w.sb + dot(w.sw, m, w.e);
    }
    for (int k = 0; k < 2; k++) z[SLOTS + k] = w.ob[k] + dot(w.ow[k], b, w.h) + dot(w.ow[k] + w.h, top, w.e);
}

struct NetBot : StrongBot {
    const Net* net;
    explicit NetBot(const Net* net) : net(net) {}
    static void mask(const Player& p, const Shop& s, bool* m) {
        memset(m, 0, N_ACT);
        for (int k = 0; k < s.n; k++) {
            const Offer& o = s.offers[k];
            if (o.sold || s.prices[k] > p.gold) continue;
            m[k] = o.bless ? (o.key >= N_MAIN ? p.n_extra < 2 : p.n_main < 4) : true;
        }
        m[SLOTS] = p.gold >= s.refresh_cost;
        m[SLOTS + 1] = !(s.refresh_cost == 0 && p.gold >= 1);
    }
    void logits(const Game& g, int i, const Shop& s, float* z) const {
        const Player& p = g.p[i];
        Need need(p); double avg = need.average(p);
        alignas(32) float x[STATE_DIM], f[SLOTS][OFFER_DIM];
        encode_state(g, p, s, need, avg, x);
        for (int k = 0; k < s.n; k++) encode_offer(p, s.offers[k], s.prices[k], need, avg, f[k]);
        shop_scores(*net, x, f, s.n, z);
        bool ok[N_ACT]; mask(p, s, ok);
        for (int k = 0; k < N_ACT; k++) if (!ok[k]) z[k] = -1e9f;
    }
    int shop_step(Game& g, int i, Shop& s) override {
        float z[N_ACT]; logits(g, i, s, z);
        int a = 0; for (int k = 1; k < N_ACT; k++) if (z[k] > z[a]) a = k;
        return a < SLOTS ? a : a == SLOTS ? BUY_REFRESH : BUY_END;
    }
};

struct Through : Policy {      // plays like another policy; the ones below change some of it
    Policy* in = nullptr;
    bool decide_draw(Game& g, int i) override { return in->decide_draw(g, i); }
    bool back_discard(Game& g, int i, int c) override { return in->back_discard(g, i, c); }
    int recruit(Game& g, int i, const int* l, int n) override { return in->recruit(g, i, l, n); }
    int shop_step(Game& g, int i, Shop& s) override { return in->shop_step(g, i, s); }
    int choose_suit(Game& g, int i, int b) override { return in->choose_suit(g, i, b); }
    void choose_delete(Game& g, int i, int* c, int n) override { in->choose_delete(g, i, c, n); }
    int ench_target(Game& g, int i, const int* c, int n, int e) override { return in->ench_target(g, i, c, n, e); }
    int choose_pack(Game& g, int i, const Card* c, Shop& s) override { return in->choose_pack(g, i, c, s); }
    Change free_change(Game& g, int i, const int* v, int n, const int* e, Shop& s) override { return in->free_change(g, i, v, n, e, s); }
    Change suit_change(Game& g, int i, const int* v, int n, Shop& s) override { return in->suit_change(g, i, v, n, s); }
    Change ench_change(Game& g, int i, const int* v, int n, Shop& s) override { return in->ench_change(g, i, v, n, s); }
};

// 扩军 with 汇聚: a card of the right suit costs 1 and brings 2 cap and 2 gold, so buy packs and refresh as long as it goes on.
struct LoopBot : Through {
    std::unique_ptr<Policy> own;
    LoopBot() {}
    explicit LoopBot(Policy* p) : own(p) { in = p; }
    static bool ready(const Player& p) { return p.has(R61) && p.has(R72); }
    int shop_step(Game& g, int i, Shop& s) override {
        int a = in->shop_step(g, i, s);
        return !ready(g.p[i]) || (a >= 0 && s.offers[a].bless) ? a : pack(g.p[i], s);
    }
    static int pack(const Player& p, const Shop& s) {      // a pack of the 汇聚 suit (else a plain one), a refresh, or the end
        const int mine = SPADE_PACK + picked(p, R72, SPADE); int best = -1;
        for (int k = 0; k < s.n; k++) {
            const Offer& o = s.offers[k];
            if (o.bless || o.sold || s.prices[k] > p.gold || o.key > DIAMOND_PACK || (o.key >= SPADE_PACK && o.key != mine)) continue;
            if (best < 0 || o.key == mine) best = k;
        }
        return best >= 0 ? best : p.gold >= s.refresh_cost + 1 ? BUY_REFRESH : BUY_END;
    }
    int choose_pack(Game& g, int i, const Card* c, Shop& s) override { return ready(g.p[i]) ? right_card(g.p[i], c) : in->choose_pack(g, i, c, s); }
    static int right_card(const Player& p, const Card* c) {
        Need need(p); int best = -1;
        for (int k = 0; k < 3; k++) if (c[k].has_suit(picked(p, R72, SPADE)) && (best < 0 || need.worth(c[k]) > need.worth(c[best]))) best = k;
        return best;
    }
};

}  // namespace wb
