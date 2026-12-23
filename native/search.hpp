// Search at decision time: play the rest of the game many times for every option, keep the option that comes first
// most often. Modes:
//   honest (cheat 0)  only what the game shows to everybody is used. All piles are reshuffled in every simulation, how the
//                     opponents play is drawn from the pool, and all future randomness is new. The only mode the
//                     assistant may use. info says how much of the public player pages has been read:
//       info 0        nothing: the opponents' decks and blessings come from the pool too, adjusted to the numbers on the table
//       info 1        blessings and decks as the pages show them (an enchantment other than 回溯 is only known to be one)
//       info 2        also which cards have been drawn
//   cheat 1, 2        sees the opponents' real state and policies; 2 also sees the order of every pile this round.
//                     Only for estimating how much there is to win.
#pragma once
#include "actor.hpp"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

namespace wb {

struct Snap { Player p; u8 strong; u64 wish; };

// Players as they look at a given moment of a game among people-like opponents (wb/human.py)
struct Pool {
    struct Part {
        std::vector<Snap> who; std::vector<std::pair<int16_t, int16_t>> shown;   // shown: cap and extra on the table
        size_t size() const { return who.size(); }
        void add(const Player& p, bool strong, u64 wish, int cap, int extra) { who.push_back(Snap{p, strong, wish}); shown.push_back({(int16_t)cap, (int16_t)extra}); }
        void clear() { who.clear(); shown.clear(); }
    };
    Part table[MAX_ROUNDS + 2];   // after the first card of round r, with the numbers of that moment
    Part before[MAX_ROUNDS + 2];  // after the shops, before round r, with the numbers of round r - 1
};

struct Seen {        // what a player at the table can see of another one
    bool alive = false, stood = false, busted = false;
    int hp = 0, points = 0, cap = 0, extra = 0, cards = 0, shown[4] = {};
    static Seen of(const Player& q) {
        Seen s; s.alive = q.alive; s.hp = q.hp;
        s.shown[0] = q.shown_cap; s.shown[1] = q.shown_extra; s.shown[2] = q.shown_score; s.shown[3] = q.shown_best;
        if (q.alive) { s.stood = q.stood; s.busted = q.busted; s.points = q.hand_points(); s.cap = q.cap(); s.extra = q.extra_perm + q.round_extra; s.cards = q.hand.n; }
        return s;
    }
};

constexpr u8 VAGUE = 5;        // an enchantment, but not 回溯: the pages do not make clear which one

// What the public pages say about one opponent. The cards are stored in an order that depends on nothing hidden.
struct Page {
    enum { BLESS = 1, DECK = 2, HAND = 4 };
    int known = 0;
    Player p;
    void card(Card c, bool drawn, bool lasting = true) {
        int id = p.add(c); if (id < 0) return;
        if (lasting) p.deck.push(id);
        if (drawn) { p.hand.push(id); p.last = id; } else p.pile.push(id);
    }
    void read(const Player& q, bool hand) {
        known = BLESS | DECK | (hand ? HAND : 0); p = Player();
        for (int k = 0; k < q.n_bless; k++) p.own(q.bless[k]);
        p.no_gold = q.no_gold;
        struct C { Card c; int key; bool lasting, held; } v[STORE]; int n = 0;
        for (int id = 0; id < q.n_store; id++) {
            bool lasting = q.deck.find(id) >= 0, held = q.hand.find(id) >= 0;
            if (!lasting && !held && q.pile.find(id) < 0) continue;
            if (held && hand) continue;
            Card c = q.c[id]; if (c.ench != NONE && c.ench != BACK) c.ench = VAGUE;
            bool gone = hand && q.pile.find(id) < 0;      // thrown away with 回溯: back next round, not in the pile now
            v[n++] = C{c, gone << 24 | c.rank << 16 | c.suit << 12 | c.ench << 8 | c.temp << 1 | lasting, lasting, gone};
        }
        std::sort(v, v + n, [](const C& a, const C& b) { return a.key < b.key; });
        for (int k = 0; k < n; k++) { if (v[k].held) p.deck.push(p.add(v[k].c)); else card(v[k].c, false, v[k].lasting); }
        if (hand) for (int k = 0; k < q.hand.n; k++) { Card c = q.c[q.hand.v[k]]; if (c.ench != NONE && c.ench != BACK) c.ench = VAGUE; card(c, true, q.deck.find(q.hand.v[k]) >= 0); }
    }
};

inline void (*on_thread)() = nullptr;     // run at the start of every helper thread (api.cpp lowers its priority)

// value[0], value[1]: networks that end a simulation at the settlement / after the shops; without them it runs to the
// end of the game, which needs far more simulations for the same certainty
struct Cfg { int n_shop = 200, n_draw = 200, n_pick = 200, cheat = 0; double margin = 0.0; const ValueNet* value[2] = {};
             int info = 0, threads = 1, ms = 0, lock = 2, chase = 0; u64 force = 0; int when = 0; };      // ms: decide after this many milliseconds at the latest (0: no limit)
                                                                                     // force: for experiments, blessings bought whenever they can be
                                                                                     // when=1: a forced 扩军 or 汇聚 only where the loop pays (fits)

struct Hero : StrongBot {      // me inside a simulation: a fast policy, optionally with a fixed number of draws this round
    Policy* base; int force = -1, force_round = 0;
    bool decide_draw(Game& g, int i) override {
        if (force >= 0 && g.round == force_round) return force-- > 0;
        return base->decide_draw(g, i);
    }
    bool back_discard(Game& g, int i, int c) override { return base->back_discard(g, i, c); }
    int recruit(Game& g, int i, const int* l, int n) override { return base->recruit(g, i, l, n); }
    int shop_step(Game& g, int i, Shop& s) override { return base->shop_step(g, i, s); }
};

struct World {
    Game g;
    StrongBot strong[4]; BasicBot basic[4]; Hero hero;
};

struct SearchBot : StrongBot {
    Cfg cfg; Policy* base; const Pool* pool; Rng own;
    int open_cap[4] = {}, open_extra[4] = {}, open_round = -1;   // opponents' numbers when this round began
    std::vector<double> value;                                    // of the last decision's options (for display)
    std::vector<Change> asked;                                    // the changes behind `value`
    std::vector<int> unknown;                                     // cards of mine nobody has seen yet (assistant only)
    int unknown_bust = -1, room = 0;                              // how many of them are worth more than room, if known
    std::vector<int> vague;                                       // cards of mine with an enchantment I cannot name
    Page page[4];                                                 // the opponents' public pages
    int last_n = 0;

    SearchBot(const Cfg& c, Policy* base, const Pool* pool, u64 seed) : cfg(c), base(base), pool(pool) { own.seed_fast(seed ^ 0x5ea4c4b07ULL); }

    // ---------------------------------------------------------------- imagined worlds
    static const Snap& pick(const Pool::Part& v, Rng& r, int cap, int extra) {
        int best = 0, bd = 1 << 30;
        for (int k = 0; k < 8; k++) {
            int at = r.below((int)v.size()), d = std::abs(v.shown[at].first - cap) + 2 * std::abs(v.shown[at].second - extra);
            if (d < bd) { bd = d; best = at; }
        }
        return v.who[best];
    }
    static void reshuffle(Player& q, Rng& r) {      // forget the real order first
        auto key = [&](int id) { const Card& c = q.c[id]; return c.rank << 16 | c.suit << 12 | c.ench << 8 | c.temp; };
        std::sort(q.pile.v, q.pile.v + q.pile.n, [&](u8 a, u8 b) { int x = key(a), y = key(b); return x != y ? x < y : a < b; });
        r.shuffle(q.pile.v, q.pile.n);
    }
    static u8 some_ench(Rng& r) { static const u8 E[3] = {COLORFUL, GOLD, ROYAL}; return E[r.below(3)]; }
    // an opponent with the known or some imagined deck and blessings, brought to the visible state
    void imagine(World& w, int j, const Snap& s, const Seen& e, bool table) const {
        Player& q = w.g.p[j]; Rng& r = w.g.rng; const Page& pg = page[j];
        q = s.p; q.hp = e.hp; q.alive = true; q.stood = q.busted = false;
        if (pg.known & Page::BLESS) {
            q.n_bless = q.n_main = q.n_extra = 0; q.has_mask = 0; q.used = 0; q.no_gold = pg.p.no_gold;
            for (int k = 0; k < pg.p.n_bless; k++) q.own(pg.p.bless[k]);
            for (auto& x : q.suit_pick) x = -1;
        }
        if (pg.known & Page::DECK) {
            const Player& o = pg.p;
            memcpy(q.c, o.c, sizeof(Card) * o.n_store); q.n_store = o.n_store;
            for (int k = 0; k < q.n_store; k++) if (q.c[k].ench == VAGUE) q.c[k].ench = some_ench(r);
            q.deck = o.deck; q.pile = o.pile; q.hand = o.hand; q.last = o.last;
            q.used = 0; q.kings_used = 0; q.round_cap = q.round_extra = q.pts_adj = 0;
            for (int k = 0; k < q.hand.n && k < 3 && q.c[q.hand.v[k]].face(); k++) q.kings_used++;
        }
        if (pg.known) {
            q.prof_round = -1;
            for (int b : {R71, R72, R74, R76}) if (q.has(b) && q.suit_pick[suit_slot(b)] < 0) q.suit_pick[suit_slot(b)] = (int8_t)suit_of(q);
        }
        q.shown_cap = e.shown[0]; q.shown_extra = e.shown[1]; q.shown_score = e.shown[2]; q.shown_best = e.shown[3];
        if (pg.known) q.show(q);
        w.strong[j].wish = w.basic[j].wish = s.wish;
        w.strong[j].chase = w.basic[j].chase = cfg.chase && r.below(100) < cfg.chase;      // percent of the people
        w.g.pol[j] = s.strong ? (Policy*)&w.strong[j] : (Policy*)&w.basic[j];
        if (!table) return;
        r.shuffle(q.pile.v, q.pile.n);
        int more = std::min((int)q.pile.n, e.cards - q.hand.n);
        int tries = pg.known & Page::DECK ? 12 : 3, ten = q.has(R32) ? 10 : 0;     // Goliath: ten more for every number
        auto worth = [&](int id) { return q.c[id].value() + (q.c[id].number() ? ten : 0); };
        // With a known deck the hand also has to explain how far the limit has risen since the round began: otherwise
        // 王国 cards that still wait in the pile count as used up, and the deck looks harmless.
        const bool rise = pg.known & Page::DECK && open_round == w.g.round && more > 0;
        const auto pile0 = q.pile; const auto hand0 = q.hand; const int last0 = q.last;
        auto best_pile = q.pile; auto best_hand = q.hand; int best_last = q.last; double best = 1e9;
        for (int go = 0; go < (rise ? 6 : 1); go++) {
          q.pile = pile0; q.hand = hand0; q.last = last0; int cap = 0;
          if (go) r.shuffle(q.pile.v, q.pile.n);
          for (int k = 0; k < more; k++) {            // the cards on the table, chosen to come close to the points shown
            int left = more - k, sum = 0; for (int z = 0; z < q.hand.n; z++) sum += worth(q.hand.v[z]);
            int want = (e.points - sum) / left, at = q.pile.n - 1, z = at;
            for (int t = 0; t < (left == 1 ? tries : 3); t++) { z = r.below(q.pile.n); if (std::abs(worth(q.pile.v[z]) - want) < std::abs(worth(q.pile.v[at]) - want)) at = z; }
            int id = q.pile.v[at]; q.pile.erase(at);
            if (rise) cap += card_effect(q, q.c[id]).cap;
            q.hand.push(id); q.last = id;
          }
          if (!rise) break;
          double off = std::abs(q.hand_points() - e.points) + 1.5 * std::abs(cap - (e.cap - open_cap[j]));
          if (off < best) { best = off; best_pile = q.pile; best_hand = q.hand; best_last = q.last; }
          if (off == 0) break;
        }
        if (rise) { q.pile = best_pile; q.hand = best_hand; q.last = best_last; }
        for (int k = hand0.n; k < q.hand.n; k++) { Card& c = q.c[q.hand.v[k]]; if (c.ench == ROYAL || c.ench == GOLD) c.ench = NONE; }     // gone when drawn
        q.round_cap += e.cap - q.cap();
        q.round_extra += e.extra - (q.extra_perm + q.round_extra);
        for (int t = 0; t < 2; t++) q.pts_adj += e.points - q.hand_points();
        q.stood = e.stood; q.busted = e.busted;
    }
    void invent(Player& q, Rng& r) const {      // some cards for the ones not seen yet
        for (int z = 0; z < (int)unknown.size(); z++) {
            Card c = mk(1 + r.below(13), r.below(4));
            for (int t = 0; t < 60 && unknown_bust >= 0 && (c.value() > room) != (z < unknown_bust); t++) c.rank = (u8)(1 + r.below(13));
            q.c[unknown[z]] = c;
        }
    }
    void sample(World& w, const Game& g, int me, u64 seed, bool table) const {
        if (cfg.cheat) {
            w.g = g; w.g.rng.seed_fast(seed);
            if (cfg.cheat < 2 && table) for (int j = 0; j < 4; j++) if (g.p[j].alive) reshuffle(w.g.p[j], w.g.rng);
        } else {
            w.g.rng.seed_fast(seed);
            w.g.p[me] = g.p[me];
            if (!unknown.empty()) invent(w.g.p[me], w.g.rng);
            for (int id : vague) w.g.p[me].c[id].ench = some_ench(w.g.rng);
            w.g.round = g.round; w.g.turn = g.turn; w.g.token = g.token; w.g.stop = false;
            if (table) reshuffle(w.g.p[me], w.g.rng);
            int r = std::min(g.round + !table, (int)MAX_ROUNDS);
            const Pool::Part* v = &(table ? pool->table : pool->before)[r];
            while (v->size() < 40) v--;
            for (int j = 0; j < 4; j++) if (j != me) {
                Seen e = Seen::of(g.p[j]);
                if (!e.alive) { w.g.p[j].alive = false; w.g.p[j].hp = e.hp; w.g.p[j].elim_round = g.p[j].elim_round; continue; }
                bool known = open_round == g.round;
                const Snap& s = pick(*v, w.g.rng, known ? open_cap[j] : e.cap, known ? open_extra[j] : e.extra);
                if (!table && cfg.value[1]) {      // the value network looks at nothing but these
                    Player& q = w.g.p[j]; q.alive = true; q.hp = e.hp;
                    q.shown_cap = e.shown[0]; q.shown_extra = e.shown[1]; q.shown_score = e.shown[2]; q.shown_best = e.shown[3];
                    const Player& o = page[j].known ? g.p[j] : s.p;
                    q.shown_mask = o.shown_mask; memcpy(q.shown_deck, o.shown_deck, sizeof q.shown_deck);
                    continue;
                }
                imagine(w, j, s, e, table);
            }
        }
        w.hero.base = base; w.hero.force = -1; w.g.pol[me] = &w.hero;
    }

    // ---------------------------------------------------------------- choosing
    // run(world, option) plays one option and returns how good it turned out (0..1). All options meet the same
    // imagined worlds; the ones clearly behind the best are dropped, and it stops when one is left or after `budget`
    // simulations. prior: the option that wins ties and gets cfg.margin on top, or -1.
    template <class F> int choose(const Game& g, int me, int m, int budget, int prior, bool table, F run) {
        value.assign(m, 0.0); last_n = 0;
        if (m <= 1) { value.assign(m, -1.0); return 0; }      // nothing to compare
        static constexpr int STEP = 8, MAX_OPT = 16, MAX_STEP = 4096;
        typedef std::chrono::steady_clock Clock;
        const auto end = Clock::now() + std::chrono::milliseconds(cfg.ms);
        std::vector<float> got[MAX_OPT], raw; std::vector<char> ok;
        int live[MAX_OPT], n = m, best = 0; for (int k = 0; k < m; k++) live[k] = k;
        double sum[MAX_OPT] = {};
        u64 key = own.next64();
        const int T = std::max(1, cfg.threads);
        std::vector<std::unique_ptr<World>> w; for (int t = 0; t < T; t++) w.emplace_back(new World());
        for (int first = 0, spent = 0; ; ) {
            // worlds first .. first + step - 1; a world counts when all live options have been played in it
            int step = T > 1 ? std::min(std::max(STEP * T, first / 2), MAX_STEP) : STEP;
            raw.assign((size_t)step * n, 0.0f); ok.assign(step, 0);
            std::atomic<int> next(0), late(0);
            auto work = [&](int t) {
                for (int k, mine = 0; (k = next++) < step; mine++) {
                    if (cfg.ms && (first || mine) && Clock::now() >= end) { late = 1; return; }
                    for (int z = 0; z < n; z++) {
                        sample(*w[t], g, me, key + 0x9e3779b97f4a7c15ULL * (first + k + 1), table);
                        raw[(size_t)k * n + z] = (float)run(*w[t], live[z]);
                    }
                    ok[k] = 1;
                }
            };
            if (T == 1) work(0);
            else {
                std::vector<std::thread> pool;
                for (int t = 0; t < T; t++) pool.emplace_back([&, t] { if (on_thread) on_thread(); work(t); });
                for (auto& t : pool) t.join();
            }
            for (int k = 0; k < step; k++) if (ok[k]) for (int z = 0; z < n; z++) { float v = raw[(size_t)k * n + z]; got[live[z]].push_back(v); sum[live[z]] += v; spent++; }
            first += step; last_n = spent;
            const int done = (int)got[live[0]].size();
            auto score = [&](int c) { return sum[c] / done + (c == prior ? cfg.margin + 1e-9 : 0.0); };
            best = live[0]; for (int z = 1; z < n; z++) if (score(live[z]) > score(best)) best = live[z];
            for (int z = 0; z < n; z++) value[live[z]] = sum[live[z]] / done;
            if (spent >= budget || late) return best;
            int left = 0;
            for (int z = 0; z < n; z++) {
                int c = live[z];
                if (c != best) {
                    double d = 0, q = 0; for (int k = 0; k < done; k++) { double x = got[best][k] - got[c][k]; d += x; q += x * x; }
                    d /= done; double var = std::max(0.0, q / done - d * d) / (done - 1);
                    if (d + (best == prior ? cfg.margin : 0) - (c == prior ? cfg.margin : 0) > 3 * std::sqrt(var) + 2e-4) continue;
                    if (q == 0 && done >= 3 * STEP) continue;      // the same thing every time
                }
                live[left++] = c;
            }
            n = left;
            if (n == 1) return best;
        }
    }
    double settled(Game& g, int me) const {               // right after settle()
        if (cfg.value[0] && !g.finished() && g.p[me].alive) return (*cfg.value[0])(g, me);
        g.after_round(); return g.place(me) == 1;
    }
    double rest_of_turn(Game& g, int me) const {          // after my card has been dealt with
        if (cfg.cheat) { for (g.pos++; g.pos < g.n_seq; g.pos++) g.draw(g.seq[g.pos]); if (!g.end_turn()) { g.settle(); return settled(g, me); } }
        g.finish_round(); return settled(g, me);
    }
    double rest_of_shops(Game& g, int me) const {
        if (cfg.value[1]) return (*cfg.value[1])(g, me);
        if (cfg.cheat) g.shops(g.pos + 1);
        if (cfg.value[0] && !g.finished()) { g.start_round(); g.deal_first(); g.finish_round(); return settled(g, me); }      // one more round, then the network
        g.play_on(); return g.place(me) == 1;
    }
    double rest_of_visit(Game& g, int me, Shop& s) const { g.consumer(g.p[me]); g.shop_loop(me, s); return rest_of_shops(g, me); }

    // ---------------------------------------------------------------- the round
    // Read the pages of the others as they are now. In the shop the last reading of the round before is used.
    void look(const Game& g, int me) { if (cfg.info) for (int j = 0; j < 4; j++) if (j != me && g.p[j].alive) page[j].read(g.p[j], cfg.info > 1); }
    bool decide_draw(Game& g, int i) override {
        Player& p = g.p[i];
        look(g, i);
        if (open_round != g.round) { open_round = g.round; for (int j = 0; j < 4; j++) if (j != i && g.p[j].alive) { Seen e = Seen::of(g.p[j]); open_cap[j] = e.cap; open_extra[j] = e.extra; } }
        if (!cfg.n_draw) return base->decide_draw(g, i);
        if (cfg.cheat == 2) {      // the order is known: draw exactly k more cards, for every k
            int m = std::min((int)p.pile.n, 14) + 1;
            return choose(g, i, m, cfg.n_draw, -1, true, [&](World& w, int c) {
                w.hero.force = c; w.hero.force_round = g.round; w.g.turn--;
                w.g.finish_round(); return settled(w.g, i);
            }) > 0;
        }
        if (cfg.lock) {                // everybody else is done
            int lead = ahead(g, i);
            if (lead == 3 || (lead == 2 && cfg.lock < 2)) { value.assign(2, -1.0); value[0] = SURE; return false; }
            if (lead == 2) {           // level with somebody: one more point would cost them this round's penalty
                double was = cfg.margin; cfg.margin = harmless(p) ? 0 : 0.01;
                bool d = draw_or_stand(g, i, 0); cfg.margin = was; return d;
            }
            if (lead == 1) {           // in front, but a blessing I cannot see might still pass me: draw only if that is clearly better
                double was = cfg.margin; cfg.margin = 0.03;
                bool d = draw_or_stand(g, i, 0); cfg.margin = was; return d;
            }
        }
        if (!(p.has(R46) || p.has(R54) || p.has(R73)) && harmless(p)) return true;
        return draw_or_stand(g, i, -1);
    }
    bool harmless(const Player& p) const {      // nothing in the pile can bust me, or make an ace fall from 11 to 1
        const int pts = p.hand_points(), cap = p.cap();
        if (!unknown.empty()) return false;
        for (int k = 0; k < p.pile.n; k++) { const Card& c = p.c[p.pile.v[k]]; Fx f = card_effect(p, c); if (pts + f.val > cap + f.cap) return false; }
        return true;
    }
    bool draw_or_stand(Game& g, int i, int prior) {
        return choose(g, i, 2, cfg.n_draw, prior, true, [&](World& w, int c) {
            w.g.turn--; bool more = w.g.play_turn(i, c == 1);
            if (more) w.g.finish_round(); else w.g.settle();
            return settled(w.g, i);
        }) == 1;
    }
    static constexpr double SURE = 2.0;      // `value` of standing when the round is won already
    // Nobody else draws any more and standing now wins the round: 3 alone and 2 at least level in every imagined settlement,
    // 1 in most. 0 otherwise.
    int ahead(const Game& g, int me) {
        if (g.p[me].hand_points() > g.p[me].cap()) return 0;
        for (int j = 0; j < 4; j++) if (j != me && g.p[j].alive && !g.p[j].stood && !g.p[j].busted) return 0;
        const int N = 64; int won = 0, alone = 0;
        std::unique_ptr<World> w(new World()); u64 key = own.next64();
        for (int k = 0; k < N; k++) {
            sample(*w, g, me, key + 0x9e3779b97f4a7c15ULL * (k + 1), true);
            w->g.p[me].stood = true; w->g.settle();
            bool first = !w->g.p[me].busted, level = false;
            for (int j = 0; j < 4 && first; j++) if (j != me && g.p[j].alive && !w->g.p[j].busted) {
                if (w->g.p[j].score > w->g.p[me].score) first = false;
                level |= w->g.p[j].score == w->g.p[me].score;
            }
            won += first; alone += first && !level;
        }
        return alone == N ? 3 : won == N ? 2 : 2 * won > N ? 1 : 0;
    }
    bool back_discard(Game& g, int i, int card) override {
        Player& p = g.p[i];
        if (!cfg.n_draw || p.hand_points() > p.cap()) return base->back_discard(g, i, card);
        look(g, i);
        return choose(g, i, 2, cfg.n_draw / 2, -1, true, [&](World& w, int c) { w.g.after_draw(i, card, c == 1); return rest_of_turn(w.g, i); }) == 1;
    }
    int recruit(Game& g, int i, const int* look, int n) override {
        if (!cfg.n_draw) return base->recruit(g, i, look, n);
        this->look(g, i);
        return choose(g, i, n, cfg.n_draw, -1, true, [&](World& w, int c) {
            Player& q = w.g.p[i];
            q.pile.erase(q.pile.find(look[c])); w.g.rng.shuffle(q.pile.v, q.pile.n);
            w.g.drawn(i, look[c]); return rest_of_turn(w.g, i);
        });
    }

    // ---------------------------------------------------------------- the shop
    // The other half of 扩军 + 汇聚 is mine, or two suit blessings and at least half the deck of one suit.
    static bool fits(const Player& p, int key) {
        if ((key == R61 && p.has(R72)) || (key == R72 && p.has(R61))) return true;
        int same = 0, n[4] = {};
        for (int b : {R71, R72, R73, R74, R75, R76, R77}) same += p.has(b);
        for (int k = 0; k < p.deck.n; k++) for (int s = 0; s < 4; s++) n[s] += p.c[p.deck.v[k]].has_suit(s);
        return same >= 2 && 2 * *std::max_element(n, n + 4) >= p.deck.n;
    }
    int shop_step(Game& g, int i, Shop& s) override {
        if (cfg.force) {
            bool ok[N_ACT]; NetBot::mask(g.p[i], s, ok);
            for (int k = 0; k < s.n && k < SLOTS; k++)
                if (ok[k] && s.offers[k].bless && cfg.force >> s.offers[k].key & 1 && !g.p[i].has(s.offers[k].key)
                    && (!cfg.when || fits(g.p[i], s.offers[k].key))) return k;
        }
        int b = base->shop_step(g, i, s);
        if (!cfg.n_shop) return b;
        bool ok[N_ACT]; NetBot::mask(g.p[i], s, ok);
        int act[N_ACT], m = 0, prior = -1;
        for (int k = 0; k < N_ACT; k++) if (ok[k]) { act[m] = k < SLOTS ? k : k == SLOTS ? BUY_REFRESH : BUY_END; if (act[m] == b) prior = m; m++; }
        if (!m) return BUY_END;
        return act[choose(g, i, m, cfg.n_shop, prior, false, [&](World& w, int c) {
            Shop t = s;
            if (w.g.shop_act(i, t, act[c])) w.g.shop_loop(i, t);
            return rest_of_shops(w.g, i);
        })];
    }
    int choose_suit(Game& g, int i, int b) override {
        int d = base->choose_suit(g, i, b);
        if (!cfg.n_pick) return d;
        const Shop& s = *g.shop;
        return choose(g, i, 4, cfg.n_pick, d, false, [&](World& w, int c) {
            Shop t = s; w.g.p[i].suit_pick[suit_slot(b)] = (int8_t)c; w.g.acquired(i, b); return rest_of_visit(w.g, i, t);
        });
    }
    int choose_pack(Game& g, int i, const Card* cards, Shop& s) override {
        int d = base->choose_pack(g, i, cards, s);
        if (!cfg.n_pick) return d;
        int k = choose(g, i, 4, cfg.n_pick, d < 0 ? 3 : d, false, [&](World& w, int c) {
            Shop t = s; if (c < 3) w.g.gain(w.g.p[i], cards[c]); return rest_of_visit(w.g, i, t);
        });
        return k == 3 ? -1 : k;
    }
    // the rule bot's best few changes are worth simulating, the other pairs are not
    Change change(Game& g, int i, const int* view, int n, const int* eff, int ne, Change d, const Shop& s) {
        const Player& p = g.p[i]; Need need(p);
        struct C { Change c; double v; } all[7 * 4 + 1]; int m = 0;
        for (int a = 0; a < n; a++) for (int e = 0; e < ne; e++) {
            bool dup = false;                      // equal cards give equal results
            for (int z = 0; z < m; z++) if (all[z].c.eff == eff[e] && !memcmp(&p.c[all[z].c.card], &p.c[view[a]], sizeof(Card))) dup = true;
            if (!dup) all[m++] = C{Change{view[a], eff[e]}, effect_value(p, p.c[view[a]], eff[e], need)};
        }
        std::stable_sort(all, all + m, [](const C& a, const C& b) { return a.v > b.v; });
        m = std::min(m, 7);
        all[m++] = C{Change{-1, 0}, 0};
        asked.clear(); for (int k = 0; k < m; k++) asked.push_back(all[k].c);
        int prior = -1; for (int k = 0; k < m; k++) if (all[k].c.card == d.card && (d.card < 0 || all[k].c.eff == d.eff)) prior = k;
        return all[choose(g, i, m, cfg.n_pick, prior, false, [&](World& w, int c) {
            Shop t = s; w.g.apply_change(w.g.p[i], all[c].c); return rest_of_visit(w.g, i, t);
        })].c;
    }
    Change free_change(Game& g, int i, const int* view, int n, const int* eff, Shop& s) override {
        Change d = base->free_change(g, i, view, n, eff, s);
        return cfg.n_pick ? change(g, i, view, n, eff, 4, d, s) : d;
    }
    Change suit_change(Game& g, int i, const int* view, int n, Shop& s) override {
        static const int e[4] = {E_S0, E_S1, E_S2, E_S3}; Change d = base->suit_change(g, i, view, n, s);
        return cfg.n_pick ? change(g, i, view, n, e, 4, d, s) : d;
    }
    Change ench_change(Game& g, int i, const int* view, int n, Shop& s) override {
        static const int e[4] = {E_E1, E_E2, E_E3, E_E4}; Change d = base->ench_change(g, i, view, n, s);
        return cfg.n_pick ? change(g, i, view, n, e, 4, d, s) : d;
    }
};

}  // namespace wb
