// C API over sg::Game for batched self-play from Python (ctypes). Build:
//   g++ -O2 -std=c++17 -shared -fPIC src/engine/batch.cpp -o .runtime/build/libsnakego.so
// Observation encoding mirrors src/neural/distill/encoding.py exactly (22 x 16 x 16 uint8,
// acting side's point of view, camp 1 rotated 180 degrees). Actions are frame indices 0..5.
#include "snakego.hpp"
#include "mcts.hpp"
#include "encode.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#define SG_API extern "C" __declspec(dllexport)
#else
#define SG_API extern "C" __attribute__((visibility("default")))
#endif

using namespace sg;

namespace {

// Persistent worker threads for parallel_for. Spawning ~15 threads twice per search iteration
// cost about a millisecond each time on Windows. The pool is never destroyed: joining threads
// from a DLL's static destructors can deadlock on the loader lock, and the OS reclaims them.
class Pool {
public:
    explicit Pool(int threads) : T(threads) {
        for (int t = 1; t < T; t++) workers.emplace_back([this] { loop(); });
    }
    int size() const { return T; }
    void run(int n, const std::function<void(int)> &f) {
        {
            std::lock_guard<std::mutex> guard(m);
            job = &f;
            total = n;
            next.store(0);
            active = T - 1;
            ++generation;
        }
        wake.notify_all();
        work();
        std::unique_lock<std::mutex> lock(m);
        finished.wait(lock, [this] { return active == 0; });
        job = nullptr;
    }

private:
    void work() {
        for (int g; (g = next.fetch_add(8)) < total;)
            for (int k = g; k < std::min(total, g + 8); k++) (*job)(k);
    }
    void loop() {
        long seen = 0;
        std::unique_lock<std::mutex> lock(m);
        while (true) {
            wake.wait(lock, [&] { return generation != seen; });
            seen = generation;
            lock.unlock();
            work();
            lock.lock();
            if (--active == 0) finished.notify_one();
        }
    }
    int T;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable wake, finished;
    const std::function<void(int)> *job = nullptr;
    std::atomic<int> next{0};
    int total = 0, active = 0;
    long generation = 0;
};

// Run f(g) for g in [0, n) on the pool (OpenMP is not available in every toolchain).
template <class F>
void parallel_for(int n, F f) {
    static Pool *pool = new Pool((int)std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    if (n < 64 || pool->size() == 1) { for (int g = 0; g < n; g++) f(g); return; }
    static std::mutex serial;  // one job at a time (callers are single-threaded Python)
    std::lock_guard<std::mutex> guard(serial);
    pool->run(n, std::function<void(int)>(f));
}

struct Batch {
    std::vector<Game> games;
    std::vector<Tree> trees;
    std::mt19937 rng{12345};
};

}  // namespace

SG_API int sg_channels() { return C; }  // observation planes this library was built with
SG_API void *sg_new(int n) { auto *b = new Batch; b->games.resize(n); return b; }
SG_API void sg_free(void *h) { delete (Batch *)h; }

// items: nitems x 5 int16 (x, y, time, type, param) in official generation order (= item id)
static std::vector<Item> item_list(int nitems, const int16_t *items) {
    std::vector<Item> list(nitems);
    for (int i = 0; i < nitems; i++) {
        list[i].x = (int8_t)items[5 * i];
        list[i].y = (int8_t)items[5 * i + 1];
        list[i].time = items[5 * i + 2];
        list[i].type = (int8_t)items[5 * i + 3];
        list[i].param = items[5 * i + 4];
    }
    return list;
}

SG_API void sg_reset(void *h, int g, int nitems, const int16_t *items) {
    ((Batch *)h)->games[g].reset(item_list(nitems, items));
}

// Replay a game from its items and the frame action of every decision, in order. Writes the
// observation (C*256) and legal mask (6) seen before each action, and camp/turn/snake id per
// decision (info[3*k]), so self-play only has to keep actions in memory. walls (256, x-major)
// receives the final wall owner per cell (-1 none). Returns the number of decisions replayed;
// fewer than `count` means the game ended early or an action was not a pending decision.
SG_API int sg_replay(int nitems, const int16_t *items, int count, const int32_t *actions,
                     uint8_t *x, uint8_t *legal, int32_t *info, int8_t *walls) {
    Game game;
    game.reset(item_list(nitems, items));
    uint8_t safe[6];
    int k = 0;
    for (; k < count && !game.over && game.cursor >= 0; k++) {
        const Snake &s = game.acting();
        info[3 * k] = s.camp;
        info[3 * k + 1] = game.turn;
        info[3 * k + 2] = s.id;
        encode(game, x + (size_t)k * C * 256);
        masks(game, legal + 6 * k, safe);
        game.step(to_code(actions[k], s.camp));
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) walls[i * N + j] = game.wall[i][j];
    return k;
}

// For every game: info[4*g] = active (1 if a decision is pending), camp, turn, acting snake id.
// x / legal / safe are filled only for active games.
SG_API void sg_observe(void *h, uint8_t *x, uint8_t *legal, uint8_t *safe, int32_t *info) {
    auto &gs = ((Batch *)h)->games;
    parallel_for((int)gs.size(), [&](int g) {
        Game &game = gs[g];
        bool active = !game.over && game.cursor >= 0;
        info[4 * g] = active;
        info[4 * g + 1] = active ? game.acting().camp : -1;
        info[4 * g + 2] = game.turn;
        info[4 * g + 3] = active ? game.acting().id : -1;
        if (!active) return;
        encode(game, x + (size_t)g * C * 256);
        masks(game, legal + g * 6, safe + g * 6);
    });
}

// actions[g] = frame index 0..5, or -1 to leave the game untouched
SG_API void sg_step(void *h, const int32_t *actions) {
    auto &gs = ((Batch *)h)->games;
    for (size_t g = 0; g < gs.size(); g++) {
        Game &game = gs[g];
        if (actions[g] < 0 || game.over || game.cursor < 0) continue;
        game.step(to_code(actions[g], game.acting().camp));
    }
}

SG_API void sg_step_code(void *h, int g, int code) { ((Batch *)h)->games[g].step(code); }

// One call per decision step for search-free self-play: apply actions (frame index, -1 = none;
// actions may be null) and observe every game, all games in parallel. allowed[g] is the sampling
// mask (safe moves, or legal ones when no move is safe); info as in sg_observe. Returns the
// number of games with a pending decision.
SG_API int sg_step_observe(void *h, const int32_t *actions, uint8_t *x, uint8_t *allowed, int32_t *info) {
    auto &gs = ((Batch *)h)->games;
    std::atomic<int> pending{0};
    parallel_for((int)gs.size(), [&](int g) {
        Game &game = gs[g];
        if (actions && actions[g] >= 0 && !game.over && game.cursor >= 0)
            game.step(to_code(actions[g], game.acting().camp));
        const bool active = !game.over && game.cursor >= 0;
        info[4 * g] = active;
        info[4 * g + 1] = active ? game.acting().camp : -1;
        info[4 * g + 2] = game.turn;
        info[4 * g + 3] = active ? game.acting().id : -1;
        if (!active) return;
        encode(game, x + (size_t)g * C * 256);
        uint8_t legal[6], safe[6];
        masks(game, legal, safe);
        bool any = false;
        for (int a = 0; a < 6; a++) any |= safe[a] != 0;
        for (int a = 0; a < 6; a++) allowed[6 * g + a] = any ? safe[a] : legal[a];
        pending.fetch_add(1);
    });
    return pending.load();
}

// out[3*g] = score0, score1, forfeit camp (-1 none); returns number of finished games
SG_API int sg_result(void *h, int32_t *out) {
    auto &gs = ((Batch *)h)->games;
    int done = 0;
    for (size_t g = 0; g < gs.size(); g++) {
        out[3 * g] = gs[g].score[0];
        out[3 * g + 1] = gs[g].score[1];
        out[3 * g + 2] = gs[g].forfeit;
        done += gs[g].over;
    }
    return done;
}

// State dump for differential tests: [turn, player, first_player, over, nsnakes,
//  per snake: id, camp, bank, has_fire, len, x0, y0, ...], then 256 wall cells, then 256 item cells.
SG_API int sg_dump(void *h, int g, int32_t *buf) {
    const Game &game = ((Batch *)h)->games[g];
    int k = 0;
    buf[k++] = game.turn;
    buf[k++] = game.player;
    buf[k++] = game.first_player;
    buf[k++] = game.over;
    buf[k++] = (int)game.snakes.size();
    for (const Snake &s : game.snakes) {
        buf[k++] = s.id; buf[k++] = s.camp; buf[k++] = s.bank; buf[k++] = s.fire >= 0; buf[k++] = (int)s.body.size();
        for (auto p : s.body) { buf[k++] = p.x; buf[k++] = p.y; }
    }
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++) buf[k++] = game.wall[x][y];
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++) buf[k++] = game.imap[x][y];
    return k;
}

// ---------------- batched search ----------------
// Start a search of `sims` simulations for every game with a pending decision.
SG_API void sg_mcts_begin(void *h, int sims, float c_puct, float noise_alpha, float noise_frac, int seed) {
    Batch *b = (Batch *)h;
    b->trees.resize(b->games.size());
    if (seed) b->rng.seed(seed);
    for (size_t g = 0; g < b->games.size(); g++) {
        Tree &t = b->trees[g];
        Game &game = b->games[g];
        if (game.over || game.cursor < 0) { t.clear(); continue; }
        t.reset(game, sims);
        t.c_puct = c_puct;
        t.noise_alpha = noise_alpha;
        t.noise_frac = noise_frac;
        t.rng.seed((unsigned)(b->rng() + g));
    }
}

// Select one leaf per game. need[g] = 1 if x[g] holds a leaf observation to evaluate. Returns count.
SG_API int sg_mcts_select(void *h, uint8_t *x, uint8_t *need) {
    Batch *b = (Batch *)h;
    const int n = (int)b->trees.size();
    parallel_for(n, [&](int g) {
        Tree &t = b->trees[g];
        need[g] = 0;
        if (t.sims_left <= 0 || t.empty()) return;
        int leaf = t.select(masks);
        if (leaf < 0) return;
        encode(t.nodes[leaf].state, x + (size_t)g * C * 256);
        need[g] = 1;
    });
    int count = 0;
    for (int g = 0; g < n; g++) count += need[g];
    return count;
}

SG_API void sg_mcts_expand(void *h, const uint8_t *need, const float *logits, const float *values) {
    Batch *b = (Batch *)h;
    parallel_for((int)b->trees.size(), [&](int g) { if (need[g]) b->trees[g].expand(logits + 6 * g, values[g]); });
}

// Root search value per game (mean backed-up value, camp 0's view), 0 for games without a search.
SG_API void sg_mcts_value(void *h, float *out) {
    Batch *b = (Batch *)h;
    for (size_t g = 0; g < b->trees.size(); g++) {
        const Tree &t = b->trees[g];
        out[g] = t.empty() || t.nodes[0].N <= 0 ? 0.0f : t.nodes[0].W / t.nodes[0].N;
    }
}

// Root visit counts per game (frame indices), 0 for games without a search.
SG_API void sg_mcts_visits(void *h, float *out) {
    Batch *b = (Batch *)h;
    for (size_t g = 0; g < b->trees.size(); g++)
        for (int a = 0; a < 6; a++) out[6 * g + a] = b->trees[g].empty() ? 0.0f : b->trees[g].nodes[0].Na[a];
}
