// Observation encoding and action masks shared by self-play (batch.cpp) and the deployed bot.
// Mirrors src/neural/distill/encoding.py exactly: 22 x 16 x 16 uint8, acting side's point of
// view, camp 1 rotated 180 degrees. Actions are frame indices 0..5.
#pragma once
#include "snakego.hpp"

#include <algorithm>

namespace sg {

// SG_CHANNELS=24 (X series only; default 22 keeps C/G unchanged) adds two board-wide planes:
// 22 = acting side's score lead (score//2 difference) as 128 + 2*lead, 23 = last-32-rounds ramp.
#ifndef SG_CHANNELS
#define SG_CHANNELS 22
#endif
constexpr int C = SG_CHANNELS;
static_assert(C == 22 || C == 24, "SG_CHANNELS must be 22 or 24");
static const int FLIP[7] = {0, 3, 4, 1, 2, 5, 6};
inline int to_code(int frame_index, int camp) { int c = frame_index + 1; return camp == 1 ? FLIP[c] : c; }
inline int to_frame(int code, int camp) { return (camp == 1 ? FLIP[code] : code) - 1; }
inline uint8_t clip(int v) { return (uint8_t)(v > 255 ? 255 : v); }

inline void encode(const Game &g, uint8_t *out) {
    memset(out, 0, C * 256);
    const Snake &act = g.acting();
    const int camp = act.camp;
    const bool flip = camp == 1;
    auto at = [&](int ch, int x, int y) -> uint8_t & {
        int gx = flip ? N - 1 - x : x, gy = flip ? N - 1 - y : y;
        return out[(ch * N + gx) * N + gy];
    };
    int own_len = 0, enemy_len = 0, own_count = 0, enemy_count = 0;
    for (const Snake &s : g.snakes) {
        int L = (int)s.body.size();
        bool mine = s.camp == camp;
        if (mine) { own_len += L; own_count++; } else { enemy_len += L; enemy_count++; }
        for (int i = 0; i < L; i++) {
            at(mine ? 0 : 4, s.body[i].x, s.body[i].y) = 255;
            at(13, s.body[i].x, s.body[i].y) = clip((L - i) * 8);
        }
        at(mine ? 1 : 5, s.body[0].x, s.body[0].y) = 255;
        if (s.id == act.id) {
            for (int i = 0; i < L; i++) at(2, s.body[i].x, s.body[i].y) = (uint8_t)std::max(32, 255 - i * 8);
            at(3, s.body[0].x, s.body[0].y) = 255;
        }
    }
    for (int x = 0; x < N; x++)
        for (int y = 0; y < N; y++)
            if (g.wall[x][y] != -1) at(g.wall[x][y] == camp ? 6 : 7, x, y) = 255;
    for (const Item &it : g.items) {
        if (!it.alive) continue;
        if (it.time <= g.turn) {
            if (it.type == 0) at(8, it.x, it.y) = clip(it.param * 50);
            else at(9, it.x, it.y) = 255;
        } else {
            int wait = it.time - g.turn;
            int ch = wait <= 4 ? 10 : wait <= 16 ? 11 : wait <= 48 ? 12 : -1;
            if (ch < 0) continue;
            uint8_t v = it.type != 0 ? 255 : clip(it.param * 50);
            uint8_t &cell = at(ch, it.x, it.y);
            if (v > cell) cell = v;
        }
    }
    auto fill = [&](int ch, int v) { memset(out + ch * 256, clip(v), 256); };
    fill(14, act.bank * 16);
    fill(15, g.turn * 255 / MAX_ROUND);
    fill(16, act.fire >= 0 ? 255 : 0);
    fill(17, own_count * 63);
    fill(18, enemy_count * 63);
    fill(19, own_len * 2);
    fill(20, enemy_len * 2);
    fill(21, (int)act.body.size() * 4);
    if (C >= 24) {
        int lead = g.score[camp] / 2 - g.score[1 - camp] / 2;
        fill(22, std::max(0, std::min(255, 128 + 2 * lead)));
        int left = MAX_ROUND - g.turn;
        fill(23, left >= 32 ? 0 : std::min(255, (32 - left) * 8));
    }
}

// legal: no forfeit. safe: legal and not an immediate ordinary death (solidify counts as safe).
inline void masks(const Game &g, uint8_t *legal, uint8_t *safe) {
    const Snake &s = g.acting();
    int L = (int)s.body.size();
    bool grows = s.bank > 0 || (g.turn <= AUTO_GROW && s.camp == s.id);
    for (int d = 0; d < 4; d++) {
        int x = s.body[0].x + DX[d], y = s.body[0].y + DY[d];
        int f = to_frame(d + 1, s.camp);
        bool back = L >= 2 && s.body[1].x == x && s.body[1].y == y && (L > 2 || grows);
        legal[f] = !back;
        bool ok = !back && x >= 0 && x < N && y >= 0 && y < N && g.wall[x][y] == -1;
        if (ok && g.smap[x][y] != -1) {
            if (g.smap[x][y] != s.id) ok = false;  // another snake's body
            // own body: tail cell is free when not growing, any other cell solidifies
        }
        safe[f] = ok;
    }
    legal[4] = safe[4] = L > 1 && s.fire >= 0;
    legal[5] = safe[5] = L > 1 && g.count(s.camp) < 4;
}

}  // namespace sg
