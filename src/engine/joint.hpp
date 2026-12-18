// J-series turn observations. Rules and safety masks remain those of snakego.hpp/encode.hpp.
#pragma once
#include "encode.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace sg {
constexpr int JC = 41, JS = 16, JG = 8;

inline void live_score(const Game &g, int *score) {
    score[0] = score[1] = 0;
    for (const Snake &s : g.snakes) score[s.camp] += 2 * (int)s.body.size();
    for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y)
        if (g.smap[x][y] == -1 && g.wall[x][y] >= 0) score[g.wall[x][y]] += 2;
    if (g.first_player >= 0) ++score[g.first_player];
}

// Stable within the observation/execution pair: surviving snakes in referee list order.
inline std::array<int, 8> joint_slots(const Game &g, int camp) {
    std::array<int, 8> ids; ids.fill(-1);
    int own = 0, enemy = 4;
    for (const Snake &s : g.snakes) ids[s.camp == camp ? own++ : enemy++] = s.id;
    return ids;
}

inline void joint_encode(const Game &g, uint8_t *cells, uint8_t *snakes,
                         float *global, int32_t *ids) {
    std::fill(cells, cells + 256 * JC, 0);
    std::fill(snakes, snakes + 8 * JS, 0);
    std::fill(global, global + JG, 0);
    std::fill(ids, ids + 8, -1);
    if (g.over || g.cursor < 0) return;
    const int camp = g.acting().camp;
    auto slots = joint_slots(g, camp);
    auto frame = [&](int x, int y) { return camp ? (15 - x) * 16 + 15 - y : x * 16 + y; };
    auto at = [&](int x, int y, int c) -> uint8_t & { return cells[frame(x, y) * JC + c]; };
    for (int k = 0; k < 8; ++k) {
        ids[k] = slots[k];
        int index = g.find(slots[k]);
        if (index < 0) continue;
        const Snake &s = g.snakes[index];
        const int L = (int)s.body.size(), head = frame(s.body[0].x, s.body[0].y);
        uint8_t *t = snakes + k * JS;
        t[0] = k < 4 ? 255 : 0; t[1] = 255; t[2] = (k % 4) * 85;
        t[3] = clip(L); t[4] = clip(s.bank); t[5] = s.fire >= 0 ? 255 : 0;
        t[6] = (head / 16) * 17; t[7] = (head % 16) * 17;
        for (auto p : s.body) { at(p.x, p.y, s.camp == camp ? 3 : 4) = 255; at(p.x, p.y, 5 + k) = 255; }
        at(s.body[0].x, s.body[0].y, 13) = 255;
        at(s.body.back().x, s.body.back().y, 14) = 255;
        bool grows = s.bank > 0 || (g.turn <= AUTO_GROW && s.id == s.camp);
        if (!grows) at(s.body.back().x, s.body.back().y, 15) = 255;
        if (k >= 4) continue;
        for (int a = 0; a < 4; ++a) {
            int d = to_code(a, camp) - 1;
            int x = s.body[0].x + DX[d], y = s.body[0].y + DY[d];
            bool back = L >= 2 && s.body[1].x == x && s.body[1].y == y && (L > 2 || grows);
            bool dead = back || x < 0 || x >= N || y < 0 || y >= N;
            int solid = 0;
            if (!dead) {
                dead = g.wall[x][y] >= 0 || (g.smap[x][y] >= 0 && g.smap[x][y] != s.id);
                bool tail = x == s.body.back().x && y == s.body.back().y && !grows;
                if (!dead && g.smap[x][y] == s.id && !tail) {
                    // Only self-intersections need a full rule preview. Ordinary directions
                    // use the same exact local collision facts without copying the item list.
                    Game preview = g; preview.player = camp; preview.move(index, d);
                    for (int xx=0;xx<N;++xx) for (int yy=0;yy<N;++yy)
                        solid += preview.wall[xx][yy] == camp && g.wall[xx][yy] != camp;
                    dead = preview.forfeit >= 0 || (preview.find(s.id) < 0 && solid == 0);
                }
            }
            t[8 + a] = clip(solid); t[12 + a] = dead ? 255 : 0;
            cells[head * JC + 33 + a] = clip(solid);
            cells[head * JC + 37 + a] = dead ? 255 : 0;
        }
    }
    for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y) {
        at(x, y, g.wall[x][y] < 0 ? 2 : g.wall[x][y] == camp ? 0 : 1) = 255;
    }
    for (const Item &it : g.items) {
        if (!it.alive) continue;
        int wait = it.time - g.turn;
        if (wait <= 0) {
            if (it.type == 0) at(it.x, it.y, 16) = clip(it.param * 50);
            else at(it.x, it.y, 17) = 255;
        } else if (wait <= 48) {
            int bucket = wait <= 4 ? 0 : wait <= 16 ? 1 : 2;
            int ch = (it.type == 0 ? 18 : 21) + bucket;
            at(it.x, it.y, ch) = std::max(at(it.x, it.y, ch), it.type == 0 ? clip(it.param * 50) : (uint8_t)255);
            uint8_t v = (uint8_t)std::max(1, 255 - wait * 5);
            at(it.x, it.y, 24) = std::max(at(it.x, it.y, 24), v);
        }
    }
    bool seen[256] = {};
    int queue[256];
    for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y) {
        int cell = x * 16 + y;
        if (seen[cell] || g.wall[x][y] >= 0 || g.smap[x][y] >= 0) continue;
        int start = 0, end = 1; queue[0] = cell; seen[cell] = true;
        bool boundary[4] = {};
        while (start < end) {
            int c = queue[start++], cx = c / 16, cy = c % 16;
            for (int d = 0; d < 4; ++d) {
                int nx = cx + DX[d], ny = cy + DY[d];
                if (nx < 0 || nx >= N || ny < 0 || ny >= N) { boundary[3] = true; continue; }
                if (g.smap[nx][ny] >= 0) { boundary[2] = true; continue; }
                if (g.wall[nx][ny] >= 0) { boundary[g.wall[nx][ny] == camp ? 0 : 1] = true; continue; }
                int next = nx * 16 + ny;
                if (!seen[next]) { seen[next] = true; queue[end++] = next; }
            }
        }
        for (int i = 0; i < end; ++i) {
            int cx = queue[i] / 16, cy = queue[i] % 16;
            at(cx, cy, 25) = clip(end);
            for (int b = 0; b < 4; ++b) at(cx, cy, 26 + b) = boundary[b] ? 255 : 0;
        }
    }
    int dist[2][256];
    for (int side = 0; side < 2; ++side) {
        std::fill(dist[side], dist[side] + 256, 32);
        int start = 0, end = 0;
        for (const Snake &s : g.snakes) if (s.camp == (side == 0 ? camp : 1 - camp)) {
            int c = s.body[0].x * 16 + s.body[0].y;
            dist[side][c] = 0; queue[end++] = c;
        }
        while (start < end) {
            int c = queue[start++];
            for (int d = 0; d < 4; ++d) {
                int x = c / 16 + DX[d], y = c % 16 + DY[d];
                if (x < 0 || x >= N || y < 0 || y >= N || g.wall[x][y] >= 0 || g.smap[x][y] >= 0) continue;
                int n = x * 16 + y, value = dist[side][c] + 1;
                if (value < dist[side][n]) { dist[side][n] = value; queue[end++] = n; }
            }
        }
    }
    int score[2], walls[2] = {}; live_score(g, score);
    for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y) {
        int c = x * 16 + y;
        at(x, y, 30) = clip(dist[0][c] * 255 / 32);
        at(x, y, 31) = clip(dist[1][c] * 255 / 32);
        at(x, y, 32) = dist[0][c] < dist[1][c] ? 255 : dist[0][c] == dist[1][c] ? 128 : 0;
        if (g.wall[x][y] >= 0) ++walls[g.wall[x][y]];
    }
    global[0] = g.turn / 512.f; global[1] = (score[camp] - score[1 - camp]) / 40.f;
    global[2] = g.count(camp) / 4.f; global[3] = g.count(1 - camp) / 4.f;
    global[4] = walls[camp] / 256.f; global[5] = walls[1 - camp] / 256.f;
    global[6] = g.first_player == camp; global[7] = g.first_player == 1 - camp;
}
}  // namespace sg
