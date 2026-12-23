// C++ twin of wb/engine.py. With Rng in Python mode it consumes the same random stream as the Python simulator, so the
// two can be compared game by game (tests/test_native.py). Change rules in both places.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include "tables.h"

namespace wb {

typedef uint8_t u8;
typedef uint64_t u64;

enum { SPADE, HEART, CLUB, DIAMOND };
enum { NONE, COLORFUL, GOLD, BACK, ROYAL };
constexpr int BASE_CAP = 21, HAND_LIMIT = 15, MAX_HP = 10, MAX_TURNS = 19, MAX_ROUNDS = 15;
constexpr int STORE = 240, LIST = 200;
constexpr int BLESS_PRICE = 6, EXTRA_PRICE = 10, EXTRA_SALE = 6, REFRESH_CAP = 3;
// The shop closes after 90 seconds. In tenths of a second: what a blessing, another shelf and a pack or change with its
// choice take. People get about ten packs done; seat 0 is the assistant.
constexpr int SHOP_TIME = 900, BLESS_TIME = 25, REFRESH_TIME = 15, PEOPLE_PACK_TIME = 90;
struct Rules { int pack_time = 70; bool temp_gain = true; };      // temp_gain: the cards of 一即为三 count as gained
inline Rules RULES;

// ------------------------------------------------------------------ random numbers
struct Mt {  // CPython's random.Random
    uint32_t mt[624];
    int idx;
    void init(uint32_t s) {
        mt[0] = s;
        for (int i = 1; i < 624; i++) mt[i] = 1812433253U * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i;
        idx = 624;
    }
    void seed(u64 a) {
        uint32_t key[2] = {(uint32_t)a, (uint32_t)(a >> 32)};
        int len = key[1] ? 2 : 1;
        init(19650218U);
        int i = 1, j = 0;
        for (int k = 624; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525U)) + key[j] + j;
            if (++i >= 624) { mt[0] = mt[623]; i = 1; }
            if (++j >= len) j = 0;
        }
        for (int k = 623; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941U)) - i;
            if (++i >= 624) { mt[0] = mt[623]; i = 1; }
        }
        mt[0] = 0x80000000U;
    }
    uint32_t next() {
        if (idx >= 624) {
            for (int k = 0; k < 624; k++) {
                uint32_t y = (mt[k] & 0x80000000U) | (mt[(k + 1) % 624] & 0x7fffffffU);
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfU : 0);
            }
            idx = 0;
        }
        uint32_t y = mt[idx++];
        y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680U; y ^= (y << 15) & 0xefc60000U; y ^= y >> 18;
        return y;
    }
};

struct Rng {
    Mt* mt = nullptr;      // set: Python's stream; otherwise a small fast generator that is copied with the game
    u64 s0 = 1, s1 = 2;
    void seed_fast(u64 x) {
        auto mix = [&x]() { x += 0x9e3779b97f4a7c15ULL; u64 z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); };
        mt = nullptr; s0 = mix(); s1 = mix();
    }
    u64 next64() {
        u64 a = s0, b = s1, r = a + b;
        b ^= a; s0 = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); s1 = (b << 37) | (b >> 27);
        return r;
    }
    int below(int n) {
        if (!mt) return (int)(((next64() >> 32) * (u64)n) >> 32);
        int k = 32 - __builtin_clz((unsigned)n);
        uint32_t r;
        do r = mt->next() >> (32 - k); while (r >= (uint32_t)n);
        return (int)r;
    }
    double uniform() {
        if (!mt) return (double)(next64() >> 11) * 0x1.0p-53;
        uint32_t a = mt->next() >> 5, b = mt->next() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }
    template <class T> void shuffle(T* v, int n) { for (int i = n - 1; i > 0; i--) std::swap(v[i], v[below(i + 1)]); }
    // random.sample(range(n), k)
    void sample(int n, int k, int* out) {
        int setsize = 21;
        if (k > 5) { int e = (int)std::ceil(std::log(k * 3.0) / std::log(4.0)); setsize += 1 << (2 * e); }
        if (n <= setsize || !mt) {
            int pool[STORE + 8];
            for (int i = 0; i < n; i++) pool[i] = i;
            for (int i = 0; i < k; i++) { int j = below(n - i); out[i] = pool[j]; pool[j] = pool[n - i - 1]; }
        } else {
            for (int i = 0; i < k; i++) {
                int j; bool dup;
                do { j = below(n); dup = false; for (int q = 0; q < i; q++) dup |= out[q] == j; } while (dup);
                out[i] = j;
            }
        }
    }
};

// ------------------------------------------------------------------ cards and players
struct Card {
    u8 rank, suit, ench, temp;
    bool ace() const { return rank == 1; }
    bool number() const { return rank >= 2 && rank <= 10; }
    bool face() const { return rank >= 11; }
    int value() const { return rank >= 11 ? 10 : rank; }
    bool has_suit(int s) const { return ench == COLORFUL || suit == s; }
};
inline Card mk(int r, int s, int e = NONE, int t = 0) { return Card{(u8)r, (u8)s, (u8)e, (u8)t}; }
inline void set_number(Card& c, int v) { c.rank = (u8)std::max(2, std::min(10, v)); }

template <int N> struct List {
    u8 n = 0, v[N];
    void push(int x) { if (n < N) v[n++] = (u8)x; }
    void insert(int at, int x) { if (n >= N) return; memmove(v + at + 1, v + at, n - at); v[at] = (u8)x; n++; }
    void erase(int at) { memmove(v + at, v + at + 1, n - at - 1); n--; }
    int find(int x) const { for (int i = 0; i < n; i++) if (v[i] == x) return i; return -1; }
};

inline u64 bit(int b) { return 1ULL << b; }

struct Player {
    Card c[STORE];          // every card this player holds or drew this round; lists refer to them by index
    u8 n_store = 0;
    List<LIST> deck, pile;
    List<24> hand;
    u8 bless[8], n_bless = 0, n_main = 0, n_extra = 0;
    u64 has_mask = 0;
    int8_t suit_pick[4] = {-1, -1, -1, -1};   // R71, R72, R74, R76
    int hp = MAX_HP, gold = 3, cap_perm = 0, extra_perm = 0;
    bool no_gold = false, alive = true;
    int elim_round = 0;
    bool stood = false, busted = false;
    int round_cap = 0, round_extra = 0, pts_adj = 0, last = -1;
    u64 used = 0;
    int kings_used = 0, score = 0, points_final = 0;
    int shown_cap = BASE_CAP, shown_extra = 0, shown_score = 0, shown_best = 0;   // public: numbers of the last settlement, -1 bust
    u64 shown_mask = 0; float shown_deck[4] = {};   // public pages at the last settlement: blessings; cards, their mean value, enchantments, main blessings
    int prof_round = -1;
    double prof[3];

    bool has(int b) const { return has_mask >> b & 1; }
    int cap() const { return BASE_CAP + cap_perm + round_cap; }
    int add(Card k) { if (n_store >= STORE) return -1; c[n_store] = k; return n_store++; }
    int hard() const { int t = pts_adj; for (int i = 0; i < hand.n; i++) t += c[hand.v[i]].value(); return t; }
    int aces() const { int t = 0; for (int i = 0; i < hand.n; i++) t += c[hand.v[i]].ace(); return t; }
    int hand_points() const {
        int t = hard(), a = aces(), k = cap();
        while (a > 0 && t + 10 <= k) { t += 10; a--; }
        return t;
    }
    void add_gold(int n) { if (n > 0 && no_gold) return; gold = std::max(0, gold + n); }
    void heal(int n) { hp = std::max(hp, std::min(MAX_HP, hp + n)); }
    void set_points(int target) {
        int s = 0;
        for (int i = 0; i < hand.n; i++) s += c[hand.v[i]].value();
        pts_adj = target - s;
    }
    void show(const Player& q) {
        int sum = 0, ench = 0;
        for (int k = 0; k < q.deck.n; k++) { const Card& x = q.c[q.deck.v[k]]; sum += std::min((int)x.rank, 10); ench += x.ench != NONE; }
        shown_mask = q.has_mask;
        shown_deck[0] = q.deck.n / 15.0f; shown_deck[1] = sum / (10.0f * std::max(1, (int)q.deck.n)); shown_deck[2] = ench / 5.0f; shown_deck[3] = q.n_main / 4.0f;
    }
    void own(int b) {
        bless[n_bless++] = (u8)b; has_mask |= bit(b);
        if (b >= N_MAIN) n_extra++; else n_main++;
    }
};
inline int suit_slot(int b) { return b == R71 ? 0 : b == R72 ? 1 : b == R74 ? 2 : b == R76 ? 3 : -1; }
inline int picked(const Player& p, int b, int dflt) { int s = p.suit_pick[suit_slot(b)]; return s < 0 ? dflt : s; }

struct Offer { u8 bless, key; int8_t price; bool sold; };   // key: blessing id, or index into the shelf items

enum Item { SMALL_PACK, LARGE_PACK, FACE_PACK, ENH_PACK, SPADE_PACK, HEART_PACK, CLUB_PACK, DIAMOND_PACK,
            SUIT_CHANGE, ENCH_CHANGE, FREE_CHANGE };
enum Eff { E_RANK7, E_ACE, E_S0, E_S1, E_S2, E_S3, E_E1, E_E2, E_E3, E_E4, E_DELETE };
constexpr int BUY_END = -1, BUY_REFRESH = -2;

struct Shop {               // one player's visit; enough to continue it from any point
    Offer offers[5];
    int n = 0, refresh_cost = 0, spent = 0, iter = 0;      // spent: time
    bool bought = false;
    int prices[5];
};

struct Game;
struct Change { int card; int eff; };   // card: store index or -1 for 放弃

// Every choice a player makes. Implementations: bots.hpp (rules, networks), search.hpp.
struct Policy {
    virtual ~Policy() {}
    virtual bool decide_draw(Game&, int) = 0;
    virtual bool back_discard(Game&, int, int card) = 0;
    virtual int recruit(Game&, int, const int* look, int n) = 0;             // position in look
    virtual int shop_step(Game&, int, Shop&) = 0;
    virtual int choose_suit(Game&, int, int bless) = 0;
    virtual void choose_delete(Game&, int, int* cards, int n) = 0;           // order cards, first ones go
    virtual int ench_target(Game&, int, const int* cards, int n, int ench) = 0;
    virtual int choose_pack(Game&, int, const Card* cards, Shop&) = 0;       // 0..2 or -1
    virtual Change free_change(Game&, int, const int* view, int n, const int* eff, Shop&) = 0;
    virtual Change suit_change(Game&, int, const int* view, int n, Shop&) = 0;
    virtual Change ench_change(Game&, int, const int* view, int n, Shop&) = 0;
};

inline const int (&round_row(int r))[6] { return ROUND_TABLE[std::min(r, 30)]; }   // gold for #1..#4, bust, penalty

struct Game {
    Rng rng;
    Player p[4];
    Policy* pol[4] = {};
    int round = 0, turn = 0, token = 0;
    int top[MAX_ROUNDS + 1];      // best score of each round, -1 when everybody bust
    int8_t seq[4], n_seq = 0, pos = 0;   // the order now being worked through: drawers of a turn or shoppers
    bool stop = false;            // set by a policy that wants the game to end here
    Shop* shop = nullptr;         // the visit in progress, valid only while a policy is being asked

    // ---------------------------------------------------------------- set-up
    void deal() {
        token = rng.below(4);
        Card d[52];
        for (int s = 0, i = 0; s < 4; s++) for (int r = 1; r <= 13; r++) d[i++] = mk(r, s);
        rng.shuffle(d, 52);
        for (int i = 0; i < 4; i++) for (int k = 0; k < 10; k++) p[i].deck.push(p[i].add(d[i * 10 + k]));
    }
    int n_alive() const { return p[0].alive + p[1].alive + p[2].alive + p[3].alive; }
    int order(int8_t* out) const {
        int n = 0;
        for (int k = 0; k < 4; k++) { int i = (token + k) & 3; if (p[i].alive) out[n++] = (int8_t)i; }
        return n;
    }
    int rand_ench() { return 1 + rng.below(4); }

    void gain(Player& q, Card k, bool copy = false) {
        if (k.temp) { int at = rng.below(q.pile.n + 1); int id = q.add(k); if (id >= 0) q.pile.insert(at, id); if (!RULES.temp_gain) return; }
        else { int id = q.add(k); if (id >= 0) q.deck.push(id); }
        if (q.has(R62) && rng.uniform() < 0.5) q.cap_perm++;
        if (q.has(R72) && k.has_suit(picked(q, R72, SPADE))) { q.cap_perm++; q.add_gold(1); }
        if (q.has(R61) && !copy) gain(q, k, true);
    }
    void erase_card(Player& q, int id) { int at = q.deck.find(id); if (at >= 0) q.deck.erase(at); }

    // ---------------------------------------------------------------- blessings
    void acquire(int i, int b, int forced_suit = -1) {
        Player& q = p[i];
        q.own(b);
        int slot = suit_slot(b);
        if (slot >= 0) q.suit_pick[slot] = (int8_t)(forced_suit >= 0 ? forced_suit : pol[i]->choose_suit(*this, i, b));
        acquired(i, b);
    }
    void acquired(int i, int b) {
        Player& q = p[i];
        switch (b) {
            case R22: q.cap_perm -= 5; break;
            case R23: q.extra_perm += 2; break;
            case R31: scavenger(q); break;
            case R32: q.cap_perm += 5; break;
            case R34: q.cap_perm += 3; break;
            case R35: q.cap_perm += 25; break;
            case R42: {
                int ids[LIST], n = 0;
                for (int k = 0; k < q.deck.n; k++) if (!q.c[q.deck.v[k]].face()) ids[n++] = q.deck.v[k];
                pol[i]->choose_delete(*this, i, ids, n);
                for (int k = 0; k < std::min(2, n); k++) erase_card(q, ids[k]);
                break;
            }
            case R43: for (int k = 0; k < 2; k++) { int r = 11 + rng.below(3), s = rng.below(4); gain(q, mk(r, s, rand_ench())); } break;
            case R53: gravity(q); break;
            case R61: gain(q, mk(1, rng.below(4), BACK)); break;
            case R62: q.cap_perm -= 4; break;
            case R64:
                if (q.deck.n >= 12) {
                    int ids[LIST], n = q.deck.n;
                    for (int k = 0; k < n; k++) ids[k] = q.deck.v[k];
                    pol[i]->choose_delete(*this, i, ids, n);
                    for (int k = 0; k < 3; k++) erase_card(q, ids[k]);
                    for (int k = 0; k < 3; k++) { int s = rng.below(4); gain(q, mk(1, s, rand_ench())); }
                }
                break;
            case R71: transform(q); break;
            case R91: q.cap_perm += 4; break;
            case R92: q.extra_perm += 3; break;
            case R94: give_ench(i, GOLD); break;
            case R96: q.cap_perm += 3; break;
            case R99: q.cap_perm += 6; q.extra_perm += 6; q.no_gold = true; break;
            default: break;
        }
    }
    void scavenger(Player& q) { q.cap_perm += 2; int s = rng.below(4); gain(q, mk(10, s, rand_ench())); }
    void gravity(Player& q) {
        for (int k = 0; k < q.deck.n; k++) { Card& c = q.c[q.deck.v[k]]; if (c.number()) { if (c.rank < 7) c.rank++; else if (c.rank > 7) c.rank--; } }
    }
    void transform(Player& q) {
        int s = picked(q, R71, SPADE), ids[LIST], n = 0;
        for (int k = 0; k < q.deck.n; k++) { Card& c = q.c[q.deck.v[k]]; if (c.suit != s && c.ench != COLORFUL) ids[n++] = q.deck.v[k]; }
        if (n) q.c[ids[rng.below(n)]].suit = (u8)s;
        q.cap_perm++;
    }
    void give_ench(int i, int e) {
        Player& q = p[i];
        int ids[LIST], n = 0;
        for (int k = 0; k < q.deck.n; k++) if (q.c[q.deck.v[k]].ench == NONE) ids[n++] = q.deck.v[k];
        if (!n) for (int k = 0; k < q.deck.n; k++) ids[n++] = q.deck.v[k];
        if (n) q.c[ids[pol[i]->ench_target(*this, i, ids, n, e)]].ench = (u8)e;
    }

    // ---------------------------------------------------------------- round
    void start_round() {
        round++; turn = 0;
        for (int i = 0; i < 4; i++) {
            Player& q = p[i];
            if (!q.alive) continue;
            Card keep[LIST];
            for (int k = 0; k < q.deck.n; k++) keep[k] = q.c[q.deck.v[k]];
            memcpy(q.c, keep, sizeof(Card) * q.deck.n);
            for (int k = 0; k < q.deck.n; k++) q.deck.v[k] = (u8)k;
            q.n_store = q.deck.n;
            q.hand.n = 0; q.stood = q.busted = false;
            q.round_cap = q.round_extra = q.pts_adj = 0;
            q.last = -1; q.used = 0; q.kings_used = 0;
            q.pile = q.deck;
            rng.shuffle(q.pile.v, q.pile.n);
        }
        int8_t o[4]; int n = order(o);
        for (int k = 0; k < n; k++) {
            Player& q = p[o[k]];
            if (q.has(R33)) q.add_gold(9);
            if (q.has(R34)) {
                int big = -1;
                for (int j = 0; j < q.deck.n; j++) { const Card& c = q.c[q.deck.v[j]]; if (c.number() && (big < 0 || c.rank > q.c[big].rank)) big = q.deck.v[j]; }
                if (big >= 0) {
                    Card cp = q.c[big];
                    for (int j = 0; j < 4; j++) if (p[j].alive && j != o[k]) {
                        int id = p[j].add(cp);
                        int at = rng.below(p[j].pile.n + 1);
                        if (id >= 0) { p[j].deck.push(id); p[j].pile.insert(at, id); }
                    }
                }
            }
            if (q.has(R42) && q.deck.n) { bool all = true; for (int j = 0; j < q.deck.n; j++) all &= q.c[q.deck.v[j]].face(); if (all) q.round_extra += q.deck.n; }
            if (q.has(R65)) q.round_cap += 2 * (q.deck.n / 5);
            if (q.has(R75) && q.deck.n) {
                int m = 0;
                for (int j = 0; j < q.deck.n; j++) { const Card& c = q.c[q.deck.v[j]]; if (c.ench != COLORFUL) m |= 1 << c.suit; }
                if (!(m & (m - 1))) q.round_extra += 8;
            }
            if (q.has(R76)) {
                int s = picked(q, R76, SPADE), m = 0;
                for (int j = 0; j < q.deck.n; j++) m += q.c[q.deck.v[j]].has_suit(s);
                q.round_cap += m / 2; q.round_extra += m / 2;
            }
        }
    }
    void deal_first() { int8_t o[4]; int n = order(o); for (int k = 0; k < n; k++) if (p[o[k]].pile.n) draw(o[k]); }
    int hand_cap(const Player& q) const { return q.has(R95) ? 99 : HAND_LIMIT; }
    bool can_draw(const Player& q) const { return q.pile.n && q.hand.n < hand_cap(q); }

    // forced: seat whose decision is given (-1: nobody)
    bool play_turn(int forced = -1, bool forced_draw = false) {
        int8_t o[4]; int n = order(o), act[4], m = 0;
        for (int k = 0; k < n; k++) if (!p[o[k]].stood) act[m++] = o[k];
        if (!m) return false;
        turn++;
        bool dec[4];
        for (int k = 0; k < m; k++) {
            int i = act[k];
            dec[k] = i == forced ? forced_draw : can_draw(p[i]) && pol[i]->decide_draw(*this, i);
            if (stop) return false;
        }
        for (int k = 0; k < m; k++) if (!dec[k]) p[act[k]].stood = true;
        n_seq = 0;
        for (int k = 0; k < m; k++) if (dec[k]) seq[n_seq++] = (int8_t)act[k];
        for (pos = 0; pos < n_seq; pos++) { draw(seq[pos]); if (stop) return false; }
        return end_turn();
    }
    bool end_turn() {
        if (turn >= MAX_TURNS) for (int i = 0; i < 4; i++) if (p[i].alive) p[i].stood = true;
        for (int i = 0; i < 4; i++) if (p[i].alive && !p[i].stood) return true;
        return false;
    }

    void draw(int i) {
        Player& q = p[i];
        int id;
        if (q.has(R63) && q.pile.n >= 12) {
            int look[3]; for (int k = 0; k < 3; k++) look[k] = q.pile.v[q.pile.n - 3 + k];
            id = look[pol[i]->recruit(*this, i, look, 3)];
            q.pile.erase(q.pile.find(id));
            rng.shuffle(q.pile.v, q.pile.n);
        } else id = q.pile.v[--q.pile.n];
        drawn(i, id);
    }
    void drawn(int i, int id) {      // the card has left the pile
        Player& q = p[i];
        int prev = q.last;
        Card& c = q.c[id];
        if (c.ench == GOLD) { q.add_gold(5); c.ench = NONE; }
        else if (c.ench == ROYAL) { q.round_cap += 3; c.ench = NONE; }
        if (q.has(R27) && c.number()) { if (c.rank < 5) q.add_gold(1); else set_number(c, c.rank - 1); }
        q.hand.push(id);
        if (q.has(R95) && q.hand.n > 3) q.hand.erase(0);
        if (q.has(R22)) for (int j = 0; j < 4; j++) if (p[j].alive) p[j].round_cap += 2;
        if (q.has(R24)) { int s = rng.below(4); gain(q, mk(3, s, rand_ench(), 1)); }
        if (q.has(R25)) {
            bool same = false;
            for (int k = 0; k + 1 < q.hand.n; k++) same |= q.c[q.hand.v[k]].value() == c.value();
            if (same) q.round_extra++; else q.round_cap++;
        }
        if (q.has(R32) && c.number()) q.pts_adj += 10;
        if (q.has(R33)) q.add_gold(-2);
        if (q.has(R35)) q.round_cap -= 5;
        if (q.has(R36) && c.number() && c.rank >= 8) q.round_cap += 4;
        if (q.has(R45) && c.face() && prev >= 0 && q.c[prev].face()) { q.round_extra += 3; if (c.ench == NONE) c.ench = GOLD; }
        if (q.has(R47) && q.kings_used < 3) {
            bool all = true; for (int k = 0; k < q.hand.n; k++) all &= q.c[q.hand.v[k]].face();
            if (all) { q.kings_used++; q.round_cap += 3; q.add_gold(1); }
        }
        if (q.has(R74) && c.has_suit(picked(q, R74, SPADE))) { q.round_cap++; q.add_gold(1); }
        if (q.has(R77) && prev >= 0) {
            const Card& v = q.c[prev];
            if (c.ench == COLORFUL || v.ench == COLORFUL || c.suit == v.suit) { q.round_extra++; q.add_gold(1); }
        }
        bool wild = c.ench == COLORFUL;
        if (q.has(R82)) q.round_cap += wild ? 2 : (c.suit & 1);
        if (q.has(R83)) q.round_cap += wild ? 2 : !(c.suit & 1);
        if (q.has(R84) && c.has_suit(HEART)) q.round_extra++;
        if (q.has(R85) && c.has_suit(SPADE)) q.round_extra++;
        if (q.has(R86) && c.has_suit(DIAMOND)) q.round_extra++;
        if (q.has(R87) && c.has_suit(CLUB)) q.round_extra++;
        q.last = id;
        bool away = c.ench == BACK && pol[i]->back_discard(*this, i, id);
        if (stop) return;
        after_draw(i, id, away);
    }
    void after_draw(int i, int id, bool away) {
        Player& q = p[i];
        if (away) q.hand.erase(q.hand.find(id)); else check_bust(q);
        if (!q.busted && q.hand.n >= hand_cap(q)) q.stood = true;
    }
    void check_bust(Player& q) {
        if (q.hand_points() <= q.cap()) return;
        int over = q.hand_points() - q.cap();
        if (q.has(R44) && !(q.used & bit(R44)) && over >= 9) { q.used |= bit(R44); q.round_cap += 10; }
        if (q.has(R37) && !(q.used & bit(R37))) { q.used |= bit(R37); q.heal(1); q.cap_perm += 2; q.add_gold(3); }
        if (q.hand_points() <= q.cap()) return;
        int pts = q.hand_points();
        if (q.has(R55) && !(q.used & bit(R55)) && pts <= 24) {
            q.used |= bit(R55);
            q.set_points(21);
            int ids[LIST], n = 0;
            for (int k = 0; k < q.deck.n; k++) if (q.c[q.deck.v[k]].rank != 7) ids[n++] = q.deck.v[k];
            if (n) q.c[ids[rng.below(n)]].rank = 7;
            return;
        }
        if (q.has(R96) && !(q.used & bit(R96))) { q.used |= bit(R96); q.set_points(pts - q.cap()); return; }
        q.busted = q.stood = true;
    }

    void settle() {
        int8_t o[4]; int n = order(o);
        for (int z = 0; z < n; z++) {
            Player& q = p[o[z]];
            int pts = q.hand_points(), faces = 0, sevens[24], n7 = 0, h = q.hand.n;
            for (int k = 0; k < h; k++) { const Card& c = q.c[q.hand.v[k]]; faces += c.face(); if (c.rank == 7) sevens[n7++] = q.hand.v[k]; }
            if (q.has(R21) && h >= 4) for (int k = 0; k < h; k++) { Card& c = q.c[q.hand.v[k]]; if (c.ench == NONE) c.ench = (u8)rand_ench(); }
            if (q.has(R23)) { q.round_extra += 2 * (h / 5); q.add_gold(2 * (h / 5)); }
            if (q.has(R26) && h >= HAND_LIMIT) q.round_extra += 10;
            if (q.has(R41)) {
                if (faces >= 2) { q.round_extra += 3; q.add_gold(3); }
                else if (q.deck.n) { int r = 11 + rng.below(3); q.c[q.deck.v[rng.below(q.deck.n)]].rank = (u8)r; }
            }
            if (q.has(R43)) q.add_gold(2 * faces);
            if (q.has(R46) && h == 3) {
                int m = 0; for (int k = 0; k < 3; k++) { int r = q.c[q.hand.v[k]].rank; if (r >= 11) m |= 1 << (r - 11); }
                if (m == 7) { pts = 66; q.heal(2); }
            }
            if (q.has(R51) && n7 && q.deck.n) q.c[q.deck.v[rng.below(q.deck.n)]].ench = BACK;
            if (q.has(R52) && n7) { q.add_gold(2); if (n7 >= 2) for (int k = 0; k < n7; k++) q.c[sevens[k]].ench = GOLD; }
            if (q.has(R54) && pts == 21) { pts = 42; q.add_gold(3); }
            if (q.has(R56)) {
                if (h && n7 == h) { for (int k = 0; k < 2; k++) { int s = rng.below(4); gain(q, mk(7, s, rand_ench())); } }
                else {                       // and only what is left counts (seen in 3 of 3 rounds: 25, 42 and 30 points became 0)
                    for (int k = 0; k < h; k++) if (q.c[q.hand.v[k]].rank != 7) erase_card(q, q.hand.v[k]);
                    pts = n7 * (q.has(R32) ? 17 : 7);
                }
            }
            if (q.has(R66)) q.round_extra += q.pile.n / 3;
            if (q.has(R73) && h && one_suit(q)) { q.round_extra += 6; q.add_gold(4); }
            if (q.has(R81)) q.round_extra += parade(q);
            static const int VOW[4][2] = {{R84, HEART}, {R85, SPADE}, {R86, DIAMOND}, {R87, CLUB}};
            for (auto& w : VOW) if (q.has(w[0])) {
                int m = 0; for (int k = 0; k < h; k++) m += q.c[q.hand.v[k]].has_suit(w[1]);
                if (m < 3) continue;
                if (w[0] == R84 && q.deck.n) q.c[q.deck.v[rng.below(q.deck.n)]].ench = COLORFUL;
                else if (w[0] == R85) {
                    int ids[LIST], t = 0, pick[2];
                    for (int k = 0; k < q.deck.n; k++) if (q.c[q.deck.v[k]].number()) ids[t++] = q.deck.v[k];
                    int g = std::min(2, t);
                    rng.sample(t, g, pick);
                    for (int k = 0; k < g; k++) { Card& c = q.c[ids[pick[k]]]; set_number(c, c.rank - 1); }
                } else if (w[0] == R86) q.cap_perm++;
                else if (w[0] == R87) gain(q, mk(1, rng.below(4), COLORFUL));
            }
            if (q.has(R93)) q.add_gold(3);
            q.points_final = pts;
            q.score = q.busted ? -1 : pts + q.extra_perm + q.round_extra;
            q.shown_cap = q.cap(); q.shown_extra = q.extra_perm + q.round_extra; q.shown_score = q.score; q.shown_best = std::max(q.shown_best, q.score);
            q.show(q);
        }
        auto& tab = round_row(round);
        int best = -1;
        for (int i = 0; i < 4; i++) if (p[i].alive && !p[i].busted) best = std::max(best, p[i].score);
        top[round] = best;
        for (int i = 0; i < 4; i++) {
            Player& q = p[i];
            if (!q.alive) continue;
            if (q.busted) q.add_gold(tab[4]);
            else {
                int rank = 1;
                for (int j = 0; j < 4; j++) rank += p[j].alive && !p[j].busted && p[j].score > q.score;
                q.add_gold(tab[std::min(rank, 4) - 1]);
            }
            if (best < 0 || q.busted || q.score < best) q.hp -= tab[5];
        }
        for (int i = 0; i < 4; i++) if (p[i].alive && p[i].hp <= 0) { p[i].alive = false; p[i].elim_round = round; }
        token = (token + 1) & 3;
        for (int k = 0; k < 4 && !p[token].alive; k++) token = (token + 1) & 3;
    }
    static bool one_suit(const Player& q) {
        int m = 15; for (int k = 0; k < q.hand.n; k++) { const Card& c = q.c[q.hand.v[k]]; if (c.ench != COLORFUL) m &= 1 << c.suit; }
        return m;
    }
    static int parade(const Player& q) {
        int m = 0, w = 0;
        for (int k = 0; k < q.hand.n; k++) { const Card& c = q.c[q.hand.v[k]]; if (c.ench == COLORFUL) w++; else m |= 1 << c.suit; }
        return std::min(4, __builtin_popcount(m) + w);
    }

    // ---------------------------------------------------------------- shop
    Offer item(int key) { return Offer{0, (u8)key, (int8_t)(key < 8 ? 1 : 2), false}; }
    Offer pack() { static const u8 sold[7] = {0, 1, 2, 4, 5, 6, 7}; return item(sold[rng.below(7)]); }
    Offer last_change() { return item(rng.below(2) ? FREE_CHANGE : SUIT_CHANGE); }
    void make_offers(const Player& q, Shop& s) {
        if (round == 1 || q.n_main < 4) {
            shelf_blessings(q, s.offers);
            s.n = 3;
            if (round != 1) { s.offers[3] = pack(); s.offers[4] = last_change(); s.n = 5; }
            return;
        }
        s.n = 5;
        s.offers[0] = pack(); s.offers[1] = pack(); s.offers[2] = item(SUIT_CHANGE + rng.below(3));
        s.offers[3] = pack(); s.offers[4] = last_change();
        int pool[4], n = 0;
        for (int b = N_MAIN; b < N_BLESS; b++) if (!q.has(b)) pool[n++] = b;
        if (q.n_extra < 2 && rng.uniform() < 0.67) {
            int price = rng.uniform() < 0.5 ? EXTRA_SALE : EXTRA_PRICE;
            int key = pool[rng.below(n)];
            double r = rng.uniform() * 33.0;
            s.offers[r < 18 ? 0 : r < 27 ? 1 : 2] = Offer{1, (u8)key, (int8_t)price, false};
        }
    }
    void shelf_blessings(const Player& q, Offer* out) {
        u8 pool[N_MAIN]; int n = 0;
        for (int b = 0; b < N_MAIN; b++) if (!q.has(b)) pool[n++] = (u8)b;
        int fam[3];   // bit mask of families (first digit of the id), 0 = any
        if (round == 1) { fam[0] = 1 << 2 | 1 << 5 | 1 << 7; fam[1] = 1 << 3 | 1 << 4 | 1 << 6 | 1 << 8; fam[2] = 1 << 9; }
        else {
            int own[8], m = 0;
            for (int k = 0; k < q.n_bless; k++) if (q.bless[k] < N_MAIN && FAMILY[q.bless[k]] != 9) own[m++] = FAMILY[q.bless[k]];
            fam[0] = round == 2 ? 1 << 9 : 0; fam[1] = m ? 1 << own[rng.below(m)] : 0; fam[2] = 0;
        }
        for (int z = 0; z < 3; z++) {
            int fit[N_MAIN], m = 0;
            for (int k = 0; k < n; k++) if (!fam[z] || fam[z] >> FAMILY[pool[k]] & 1) fit[m++] = k;
            if (!m) for (int k = 0; k < n; k++) fit[m++] = k;
            int at = fit[rng.below(m)];
            out[z] = Offer{1, pool[at], BLESS_PRICE, false};
            memmove(pool + at, pool + at + 1, n - at - 1); n--;
        }
    }
    int price(const Offer& o, bool bought) const { return o.bless && o.key < N_MAIN && !bought ? BLESS_PRICE / 2 : o.price; }

    void enter_shop(int i) {
        Player& q = p[i];
        u8 own[8]; int n = q.n_bless; memcpy(own, q.bless, 8);
        for (int k = 0; k < n; k++) switch (own[k]) {
            case R31: scavenger(q); break;
            case R51: {
                int ids[LIST], m = 0;
                for (int j = 0; j < q.deck.n; j++) if (q.c[q.deck.v[j]].rank != 7) ids[m++] = q.deck.v[j];
                if (m) q.c[ids[rng.below(m)]].rank = 7;
                break;
            }
            case R53: gravity(q); break;
            case R71: transform(q); break;
            case R81: give_ench(i, COLORFUL); break;
            case R94: give_ench(i, GOLD); break;
            default: break;
        }
    }
    void run_shop(int i) {
        enter_shop(i);
        Shop s;
        make_offers(p[i], s);
        shop_loop(i, s);
    }
    void shop_loop(int i, Shop& s) {
        shop = &s;
        while (!stop && s.iter < 60) {
            s.iter++;
            for (int k = 0; k < s.n; k++) s.prices[k] = price(s.offers[k], s.bought);
            int a = pol[i]->shop_step(*this, i, s);
            if (stop || !shop_act(i, s, a)) return;
        }
    }
    // one shop action; false ends the visit
    bool shop_act(int i, Shop& s, int a, int forced_suit = -1) {
        Player& q = p[i];
        if (a == BUY_END) return false;
        s.spent += a == BUY_REFRESH ? REFRESH_TIME : s.offers[a].bless ? BLESS_TIME : i ? PEOPLE_PACK_TIME : RULES.pack_time;
        if (s.spent > SHOP_TIME) return false;
        if (a == BUY_REFRESH) {
            if (q.gold < s.refresh_cost) return false;
            q.gold -= s.refresh_cost;
            s.refresh_cost = std::min(REFRESH_CAP, s.refresh_cost + 1);
            make_offers(q, s);
            return true;
        }
        Offer& o = s.offers[a];
        int cost = price(o, s.bought);
        if (o.sold || q.gold < cost) return false;
        if (o.bless) {
            bool extra = o.key >= N_MAIN;
            if ((extra ? q.n_extra >= 2 : q.n_main >= 4) || q.has(o.key)) { o.sold = true; return true; }
            q.gold -= cost; o.sold = true;
            if (!extra) s.bought = true;
            acquire(i, o.key, forced_suit);
        } else {
            q.gold -= cost; o.sold = true;
            apply_item(i, o.key, s);
            if (stop) return false;
        }
        consumer(q);
        return true;
    }
    void consumer(Player& q) { if (q.has(R98) && rng.uniform() < 0.5) q.extra_perm++; }

    void apply_item(int i, int key, Shop& s) {
        Player& q = p[i];
        if (key < 8) {
            Card cards[3];
            for (auto& c : cards) {
                int r = key == SMALL_PACK ? 2 + rng.below(5) : key == LARGE_PACK ? 7 + rng.below(4) : key == FACE_PACK ? 11 + rng.below(3) : 1 + rng.below(13);
                int su = key >= SPADE_PACK ? key - SPADE_PACK : rng.below(4);
                c = mk(r, su, key == ENH_PACK ? rand_ench() : NONE);
            }
            int k = pol[i]->choose_pack(*this, i, cards, s);
            if (!stop && k >= 0) gain(q, cards[k]);
            return;
        }
        if (!q.deck.n) return;
        int view[7], n = std::min(7, (int)q.deck.n);
        rng.sample(q.deck.n, n, view);
        for (int k = 0; k < n; k++) view[k] = q.deck.v[view[k]];
        Change ch;
        if (key == FREE_CHANGE) { int e[4]; rng.sample(11, 4, e); ch = pol[i]->free_change(*this, i, view, n, e, s); }
        else if (key == SUIT_CHANGE) ch = pol[i]->suit_change(*this, i, view, n, s);
        else ch = pol[i]->ench_change(*this, i, view, n, s);
        if (!stop) apply_change(q, ch);
    }
    void apply_change(Player& q, Change ch) {
        if (ch.card < 0) return;
        Card& c = q.c[ch.card];
        if (ch.eff == E_RANK7) c.rank = 7;
        else if (ch.eff == E_ACE) c.rank = 1;
        else if (ch.eff == E_DELETE) { if (q.deck.n > 1) erase_card(q, ch.card); }
        else if (ch.eff <= E_S3) c.suit = (u8)(ch.eff - E_S0);
        else c.ench = (u8)(ch.eff - E_E1 + 1);
    }

    // ---------------------------------------------------------------- loop
    bool finished() const { return n_alive() <= 1 || round >= MAX_ROUNDS; }
    void shops(int from = 0) {      // everybody's visit, starting with place `from` of the order
        if (!from) for (auto& q : p) q.round_cap = q.round_extra = 0;     // the shop shows the lasting cap only
        n_seq = (int8_t)order(seq);
        for (pos = (int8_t)from; pos < n_seq && !stop; pos++) run_shop(seq[pos]);
    }
    void finish_round() { while (play_turn()) {} if (!stop) settle(); }
    void play_on() {                // from the end of a shop phase to the end of the game
        while (!stop && !finished()) {
            start_round(); deal_first();
            if (!stop) finish_round();
            if (stop || finished()) break;
            shops();
        }
    }
    void after_round() { if (!stop && !finished()) { shops(); play_on(); } }   // right after settle()
    int place(int i) const {
        auto key = [this](int j) { const Player& q = p[j]; return q.alive ? 1000 + q.hp : q.elim_round; };
        int r = 1; for (int j = 0; j < 4; j++) r += key(j) > key(i);
        return r;
    }
};

}  // namespace wb
