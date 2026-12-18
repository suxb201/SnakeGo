// X1 observation (encoding v4 + action-order planes): 198 binary
// planes over the 16x16 board in the acting side's frame (camp 1 rotated 180 degrees), bit-packed
// as [198][32] bytes (cell c of plane p = bit c%8 of byte p*32 + c/8), plus the remaining-round
// index 0..511 and the head cell of each own snake in action order (-1 = no snake).
#pragma once
#include "joint.hpp"

namespace sg {
constexpr int X1P = 198, X1B = X1P * 32;

// Plane layout (see the design notes for the full table).
namespace x1 {
constexpr int BOARD = 0, WALL = 1;                  // 1 own wall, 2 enemy wall
constexpr int SIDE = 3, SIDE_N = 20;                // own 3..22, enemy 23..42
// within a side: +0..3 direction to the previous segment, +4 head, +5..12 length bits,
// +13..18 pending-growth bits, +19 holds a railgun
constexpr int ITEM = 43;                            // 43..47 length 1..5, 48 railgun, 49..64 rounds left 1..16
constexpr int FUTURE = 65, FUTURE_N = 31, FUTURE_K = 4;  // per slot: +0..4 length, +5 railgun, +6..14 wait bits, +15..30 wait 1..16
constexpr int FIRST = 189;                          // acting side moves first in each round
constexpr int ORDER = 190;                          // 190..193 own action order 1..4, 194..197 enemy
}  // namespace x1

inline void x1_encode(const Game &g, uint8_t *out, int32_t *heads, int32_t *rem) {
    std::fill(out, out + X1B, 0);
    for (int k = 0; k < 4; ++k) heads[k] = -1;
    *rem = 0;
    if (g.over || g.cursor < 0) return;
    const int camp = g.acting().camp;
    auto frame = [&](int x, int y) { return camp ? (15 - x) * 16 + 15 - y : x * 16 + y; };
    auto set = [&](int plane, int cell) { out[plane * 32 + (cell >> 3)] |= (uint8_t)(1u << (cell & 7)); };
    auto bits = [&](int plane, int count, int value, int cell) {
        for (int b = 0; b < count; ++b) if (value >> b & 1) set(plane + b, cell);
    };
    for (int c = 0; c < 256; ++c) set(x1::BOARD, c);
    for (int x = 0; x < N; ++x) for (int y = 0; y < N; ++y)
        if (g.wall[x][y] >= 0) set(x1::WALL + (g.wall[x][y] == camp ? 0 : 1), frame(x, y));
    auto slots = joint_slots(g, camp);
    for (int k = 0; k < 8; ++k) {
        int index = g.find(slots[k]);
        if (index < 0) continue;
        const Snake &s = g.snakes[index];
        const int base = x1::SIDE + (k < 4 ? 0 : x1::SIDE_N), L = (int)s.body.size();
        const int head = frame(s.body[0].x, s.body[0].y);
        for (int i = 1; i < L; ++i) {
            int dx = s.body[i - 1].x - s.body[i].x, dy = s.body[i - 1].y - s.body[i].y;
            if (camp) { dx = -dx; dy = -dy; }
            int d = dx == 1 ? 0 : dy == 1 ? 1 : dx == -1 ? 2 : 3;  // frame +x, +y, -x, -y
            set(base + d, frame(s.body[i].x, s.body[i].y));
        }
        set(base + 4, head);
        bits(base + 5, 8, std::min(L, 255), head);
        bits(base + 13, 6, std::min(s.bank, 63), head);
        if (s.fire >= 0) set(base + 19, head);
        set(x1::ORDER + k, head);  // k < 4: own order k + 1; k >= 4: enemy order k - 3
        if (k < 4) heads[k] = head;
    }
    int used[256] = {};
    for (const Item &it : g.items) {
        if (!it.alive) continue;
        const int cell = frame(it.x, it.y), wait = it.time - g.turn;
        if (wait <= 0) {
            if (it.type == 0) set(x1::ITEM + std::max(1, std::min(5, (int)it.param)) - 1, cell);
            else set(x1::ITEM + 5, cell);
            int left = it.time + EXPIRE - g.turn;  // rounds on the ground including this one
            set(x1::ITEM + 6 + std::max(1, std::min(16, left)) - 1, cell);
        } else if (used[cell] < x1::FUTURE_K) {  // g.items is in appearance order
            const int base = x1::FUTURE + x1::FUTURE_N * used[cell]++;
            if (it.type == 0) set(base + std::max(1, std::min(5, (int)it.param)) - 1, cell);
            else set(base + 5, cell);
            bits(base + 6, 9, std::min(wait, 511), cell);
            if (wait <= 16) set(base + 15 + wait - 1, cell);
        }
    }
    if (camp == 0) for (int c = 0; c < 256; ++c) set(x1::FIRST, c);
    *rem = std::max(0, std::min(511, MAX_ROUND - g.turn));  // 0 = last round
}
}  // namespace sg
