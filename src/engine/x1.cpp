// X1 library: the J joint-turn API (one call executes all of a side's snakes) plus the X1
// observation and game copying for branch rollouts. Default builds of the other libraries
// are unchanged.
//   x86_64-w64-mingw32-g++ -O2 -std=c++17 -shared -static src/engine/x1.cpp -o snakego-x1.dll
#include "joint.cpp"
#include "x1.hpp"

// planes [n][X1B] bit-packed, heads [n][4] frame cells in action order, rem [n] remaining-round
// index, info [n][4] = active, acting camp, turn, own snakes.
SG_API void sg_x1_observe(void *h, uint8_t *planes, int32_t *heads, int32_t *rem, int32_t *info) {
    auto &games = ((Batch *)h)->games;
    parallel_for((int)games.size(), [&](int i) {
        const Game &g = games[i];
        bool active = !g.over && g.cursor >= 0;
        info[4 * i] = active;
        info[4 * i + 1] = active ? g.acting().camp : -1;
        info[4 * i + 2] = g.turn;
        info[4 * i + 3] = active ? g.count(g.acting().camp) : 0;
        x1_encode(g, planes + (size_t)i * X1B, heads + 4 * i, rem + i);
    });
}

// Copy game src of batch a into slot dst of batch b (branch rollouts start from the copy).
SG_API void sg_copy_game(void *a, int src, void *b, int dst) {
    ((Batch *)b)->games.at(dst) = ((Batch *)a)->games.at(src);
}

// Many copies in one call, in parallel: games src[i] of batch a into slots dst[i] of batch b.
// Destination slots must be distinct (XS search: each searched game into its K candidate slots).
SG_API void sg_copy_games(void *a, const int32_t *src, void *b, const int32_t *dst, int count) {
    auto &from = ((Batch *)a)->games;
    auto &to = ((Batch *)b)->games;
    parallel_for(count, [&](int i) { to.at(dst[i]) = from.at(src[i]); });
}

// Mark a game finished (stops further steps; scores stay readable through sg_joint_score).
SG_API void sg_stop_game(void *h, int i) { ((Batch *)h)->games.at(i).over = true; }

SG_API int sg_x1_planes() { return X1P; }

// Observe only the listed games, written compactly (row r = game idx[r]); for sparse branch batches.
SG_API void sg_x1_observe_idx(void *h, const int32_t *idx, int count, uint8_t *planes, int32_t *heads,
                              int32_t *rem, int32_t *info) {
    auto &games = ((Batch *)h)->games;
    parallel_for(count, [&](int r) {
        const Game &g = games[idx[r]];
        bool active = !g.over && g.cursor >= 0;
        info[4 * r] = active;
        info[4 * r + 1] = active ? g.acting().camp : -1;
        info[4 * r + 2] = g.turn;
        info[4 * r + 3] = active ? g.count(g.acting().camp) : 0;
        x1_encode(g, planes + (size_t)r * X1B, heads + 4 * r, rem + r);
    });
}

// Live score (camp 0, camp 1) of the listed games.
SG_API void sg_score_idx(void *h, const int32_t *idx, int count, int32_t *out) {
    auto &games = ((Batch *)h)->games;
    parallel_for(count, [&](int r) { int s[2]; live_score(games[idx[r]], s); out[2 * r] = s[0]; out[2 * r + 1] = s[1]; });
}

SG_API void sg_railgun_stats_idx(void *h, const int32_t *idx, int count, int64_t *out) {
    const auto &games = ((Batch *)h)->games;
    parallel_for(count, [&](int r) {
        const Game &g = games[idx[r]];
        out[3 * r] = g.railgun_walls_removed;
        out[3 * r + 1] = g.railgun_completed_walls;
        out[3 * r + 2] = g.turn - 1;
    });
}

SG_API void sg_owner_idx(void *h, const int32_t *idx, int count, int8_t *out) {
    auto &games = ((Batch *)h)->games;
    parallel_for(count, [&](int r) {
        const Game &g = games[idx[r]];
        int8_t *o = out + (size_t)r * N * N;
        for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y) o[x * N + y] = (int8_t)(g.wall[x][y] + 1);
        for (const Snake &s : g.snakes) for (Pos p : s.body) o[p.x * N + p.y] = (int8_t)(s.camp + 1);
    });
}

// Status of every game without encoding: active, acting camp, turn.
SG_API void sg_status(void *h, int32_t *info) {
    auto &games = ((Batch *)h)->games;
    for (size_t i = 0; i < games.size(); ++i) {
        const Game &g = games[i]; bool active = !g.over && g.cursor >= 0;
        info[3 * i] = active; info[3 * i + 1] = active ? g.acting().camp : -1; info[3 * i + 2] = g.turn;
    }
}

// sg_joint_step restricted to games with mask[i] != 0 (paused main lines and idle branch slots
// are left untouched; their outputs are cleared).
SG_API void sg_x1_step(void *h, const uint8_t *mask, const float *logits, const float *uniforms,
                       uint8_t *allowed, int32_t *records, float *logps) {
    auto &games = ((Batch *)h)->games;
    parallel_for((int)games.size(), [&](int i) {
        Game &g = games[i];
        std::fill(allowed + i*24, allowed + (i+1)*24, 0);
        std::fill(records + i*12, records + (i+1)*12, -1);
        std::fill(logps + i*4, logps + (i+1)*4, 0.f);
        if (!mask[i] || g.over || g.cursor < 0) return;
        int camp = g.acting().camp, turn = g.turn;
        auto slots = joint_slots(g, camp);
        while (!g.over && g.cursor >= 0 && g.turn == turn && g.acting().camp == camp) {
            int sid = g.acting().id, slot = 0;
            while (slot < 4 && slots[slot] != sid) ++slot;
            if (slot >= 4) break;
            uint8_t legal[6], safe[6]; masks(g, legal, safe);
            bool any = false; for (int a = 0; a < 6; ++a) any |= safe[a] != 0;
            float maxlog = -std::numeric_limits<float>::infinity(), best = maxlog;
            int action = -1;
            for (int a = 0; a < 6; ++a) {
                bool ok = any ? safe[a] : legal[a]; allowed[i*24 + slot*6 + a] = ok;
                if (!ok) continue;
                float l = logits[i*24 + slot*6 + a]; maxlog = std::max(maxlog, l);
                float selection = l;
                if (uniforms) {
                    float u = std::max(1e-7f, std::min(0.9999999f, uniforms[i*24 + slot*6 + a]));
                    selection -= std::log(-std::log(u));
                }
                if (action < 0 || selection > best) { action = a; best = selection; }
            }
            if (action < 0) break;
            if (uniforms) {
                double normalizer = 0;
                for (int a = 0; a < 6; ++a) if (allowed[i*24 + slot*6 + a])
                    normalizer += std::exp(double(logits[i*24 + slot*6 + a] - maxlog));
                logps[i*4 + slot] = logits[i*24 + slot*6 + action] - maxlog - std::log(normalizer);
            }
            int code = to_code(action, camp);
            records[i*12 + slot*3] = sid; records[i*12 + slot*3 + 1] = action;
            records[i*12 + slot*3 + 2] = code;
            g.step(code);
        }
    });
}

// Choose the highest allowed score on each snake's actual execution mask.
SG_API void sg_x1_step_argmax(void *h, const uint8_t *mask, const float *logits,
                              uint8_t *allowed, int32_t *records, float *logps) {
    sg_x1_step(h, mask, logits, nullptr, allowed, records, logps);
}
