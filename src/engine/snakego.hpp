// SnakeGo rules engine: an exact, multi-instance C++ port of the official Python backend
// (AAArena games/snakego/backend/logic/gamecode_logic). One Game object is one half.
// Items are passed in (generate them with the official spawn.py and the game seed).
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace sg {

constexpr int N = 16;
constexpr int MAX_ROUND = 512;
constexpr int EXPIRE = 16;
constexpr int AUTO_GROW = 8;
constexpr int DX[4] = {1, 0, -1, 0};
constexpr int DY[4] = {0, 1, 0, -1};

struct Pos { int8_t x, y; };
inline bool operator==(Pos a, Pos b) { return a.x == b.x && a.y == b.y; }

struct Item {
    int8_t x, y, type;  // type 0 = length, 2 = railgun
    int16_t time, param;
    int16_t gotten = -1;
    bool alive = true;   // still in map.item_list
};

struct Snake {
    int id = 0, camp = 0;
    std::vector<Pos> body;  // head first
    int bank = 0;
    int fire = -1;          // item id of a held railgun, -1 if none (official item_list holds at most one)
    Snake() {}
    Snake(int id_, int camp_, std::vector<Pos> body_) : id(id_), camp(camp_), body(body_) {}
};

enum Result { OK = 0, FORFEIT = 1 };

struct Game {
    int8_t wall[N][N];
    int16_t smap[N][N];
    int16_t imap[N][N];
    std::vector<Item> items;
    std::vector<Snake> snakes;  // ctx.snake_list order
    int next_id = 2;
    int turn = 1, player = 0;
    int first_time = -1, first_player = -1;
    // per-round snapshot of acting snakes (ids in order) and their dead flags
    std::vector<int> cur_ids, cur_camp;
    std::vector<char> cur_dead;
    int cursor = -1;            // index into cur_ids of the snake to act, -1 if none
    bool over = false;
    int forfeit = -1;           // camp that forfeited (illegal action), -1 if none
    int score[2] = {0, 0};
    int64_t railgun_walls_removed = 0;
    int64_t railgun_completed_walls = 0;

    void reset(const std::vector<Item> &item_list) {
        memset(wall, -1, sizeof(wall));
        for (int x = 0; x < N; x++)
            for (int y = 0; y < N; y++) smap[x][y] = imap[x][y] = -1;
        items = item_list;
        for (auto &it : items) { it.gotten = -1; it.alive = true; }
        snakes.clear();
        snakes.push_back(Snake(0, 0, std::vector<Pos>(1, Pos{0, N - 1})));
        snakes.push_back(Snake(1, 1, std::vector<Pos>(1, Pos{N - 1, 0})));
        smap[0][N - 1] = 0;
        smap[N - 1][0] = 1;
        next_id = 2;
        turn = 1;
        player = 0;
        first_time = first_player = -1;
        over = false;
        forfeit = -1;
        score[0] = score[1] = 0;
        railgun_walls_removed = railgun_completed_walls = 0;
        round_preprocess();
        round_init();
        advance();
    }

    int find(int id) const {
        for (size_t i = 0; i < snakes.size(); i++)
            if (snakes[i].id == id) return (int)i;
        return -1;
    }
    int count(int camp) const {
        int c = 0;
        for (auto &s : snakes) c += s.camp == camp;
        return c;
    }
    void unmap(const Snake &s) { for (auto p : s.body) smap[p.x][p.y] = -1; }
    void map_on(const Snake &s) { for (auto p : s.body) smap[p.x][p.y] = (int16_t)s.id; }
    // Controller.delete_snake: remove from ctx (if present) and mark dead in the round snapshot
    void kill(int id) {
        int i = find(id);
        if (i >= 0) { unmap(snakes[i]); snakes.erase(snakes.begin() + i); }
        for (size_t k = 0; k < cur_ids.size(); k++)
            if (cur_ids[k] == id) cur_dead[k] = 1;
    }
    void note_first(int camp) {
        if (first_time == -1 || (first_time == turn && first_player == 0)) { first_time = turn; first_player = camp; }
    }
    void add_item(Snake &s, int id) {  // Snake.add_item
        Item &it = items[id];
        if (it.type == 0) s.bank += it.param;
        else s.fire = id;
    }

    void round_preprocess() {
        for (int id = 0; id < (int)items.size(); id++) {
            Item &it = items[id];
            if (!it.alive) continue;
            if (it.time <= turn - EXPIRE && it.gotten == -1) {  // expired on the ground
                it.alive = false;
                imap[it.x][it.y] = -1;
            }
            if (it.time == turn && it.alive) {
                int sid = smap[it.x][it.y];
                if (sid >= 0) {
                    it.gotten = (int16_t)turn;
                    Snake &s = snakes[find(sid)];
                    note_first(s.camp);
                    add_item(s, id);
                    it.alive = false;
                } else {
                    imap[it.x][it.y] = (int16_t)id;
                }
            }
        }
        for (auto &s : snakes)
            if (s.fire >= 0 && turn - items[s.fire].gotten > items[s.fire].param) s.fire = -1;
    }

    void round_init() {
        cur_ids.clear();
        cur_camp.clear();
        cur_dead.clear();
        for (auto &s : snakes) { cur_ids.push_back(s.id); cur_camp.push_back(s.camp); cur_dead.push_back(0); }
        cursor = -1;
        find_next();
    }
    void find_next() {
        for (int k = cursor + 1; k < (int)cur_ids.size(); k++)
            if (!cur_dead[k] && cur_camp[k] == player) { cursor = k; return; }
        cursor = -1;
    }

    void settle() {
        score[0] = score[1] = 0;
        for (int x = 0; x < N; x++)
            for (int y = 0; y < N; y++) {
                if (smap[x][y] != -1) score[snakes[find(smap[x][y])].camp] += 2;
                else if (wall[x][y] == 0) score[0] += 2;
                else if (wall[x][y] == 1) score[1] += 2;
            }
        if (first_player != -1) score[first_player] += 1;
        if ((count(0) == 0 && count(1) == 0) || turn > MAX_ROUND) over = true;
    }

    // Move to the next decision point: skip players without snakes, settle rounds, start new ones.
    void advance() {
        while (!over && cursor == -1) {
            // current player has finished (or had nobody to move)
            player = 1 - player;
            if (player == 0) {
                railgun_completed_walls = railgun_walls_removed;
                turn++;
                settle();
                if (over) return;
                round_preprocess();
            }
            round_init();
        }
    }

    int acting_index() const { return cursor >= 0 ? find(cur_ids[cursor]) : -1; }
    const Snake &acting() const { return snakes[acting_index()]; }

    // Graph.calc: cells enclosed by the loop `bound` (consecutive cells adjacent, bound[0] adjacent to bound[-1])
    void enclosed(const std::vector<Pos> &bound, std::vector<Pos> &out) {
        int8_t table[N][N];
        memset(table, 0, sizeof(table));
        for (auto p : bound) table[p.x][p.y] = -1;
        bool inner[3] = {true, true, true};
        static thread_local std::vector<Pos> stack;
        auto flood = [&](int sx, int sy, int c) {
            stack.clear();
            stack.push_back(Pos{(int8_t)sx, (int8_t)sy});
            while (!stack.empty()) {
                Pos p = stack.back();
                stack.pop_back();
                if (p.x < 0 || p.x >= N || p.y < 0 || p.y >= N) { inner[c] = false; continue; }
                if (table[p.x][p.y] != 0) continue;
                table[p.x][p.y] = (int8_t)c;
                for (int d = 0; d < 4; d++) stack.push_back(Pos{(int8_t)(p.x + DX[d]), (int8_t)(p.y + DY[d])});
            }
        };
        int n = (int)bound.size();
        for (int i = 0; i < n; i++) {
            Pos u = bound[i], v = bound[(i - 1 + n) % n];
            int ddx = u.x - v.x, ddy = u.y - v.y, dir = ddy == 0 ? ddx + 1 : ddy + 2;
            int d1 = ((dir + 3) % 4 + 4) % 4, d2 = ((dir + 1) % 4 + 4) % 4;
            flood(u.x + DX[d1], u.y + DY[d1], 1);
            flood(u.x + DX[d2], u.y + DY[d2], 2);
        }
        out.clear();
        for (int k = 1; k <= 2; k++)
            if (inner[k])
                for (int x = 0; x < N; x++)
                    for (int y = 0; y < N; y++)
                        if (table[x][y] == k) out.push_back(Pos{(int8_t)x, (int8_t)y});
    }

    void move(int idx, int dir) {
        Snake s = snakes[idx];
        int sid = s.id;
        bool grow_auto = turn <= AUTO_GROW && s.camp == s.id;
        unmap(snakes[idx]);
        snakes.erase(snakes.begin() + idx);  // ctx.delete_snake
        const std::vector<Pos> &old = s.body;
        int x = old[0].x + DX[dir], y = old[0].y + DY[dir];
        if (x < 0 || x >= N || y < 0 || y >= N || wall[x][y] != -1) { kill(sid); return; }
        int L = (int)old.size();
        if ((L > 2 || (L == 2 && (grow_auto || s.bank))) && old[1].x == x && old[1].y == y) {
            forfeit = s.camp; over = true; return;  // DON'T TURN BACK!
        }
        std::vector<Pos> nb;
        nb.reserve(L + 1);
        nb.push_back(Pos{(int8_t)x, (int8_t)y});
        for (int i = 0; i < L - 1; i++) nb.push_back(old[i]);
        if (L == 1) nb.resize(1);
        if (grow_auto) nb.push_back(old[L - 1]);
        else if (s.bank) { s.bank--; nb.push_back(old[L - 1]); }
        s.body = nb;
        if (imap[x][y] != -1) {  // get_item
            int id = imap[x][y];
            note_first(s.camp);
            items[id].gotten = (int16_t)turn;
            if (items[id].type == 0) s.bank += items[id].param;
            else add_item(s, id);
            items[id].alive = false;
            imap[x][y] = -1;
        }
        for (int i = 1; i < (int)nb.size(); i++) {
            if (nb[i].x == x && nb[i].y == y) {  // solidify
                std::vector<Pos> solid(nb.begin(), nb.begin() + i), extra;
                enclosed(solid, extra);
                for (int k = i; k < (int)nb.size(); k++) {
                    for (size_t e = 0; e < extra.size(); e++)
                        if (extra[e] == nb[k]) { solid.push_back(nb[k]); extra.erase(extra.begin() + e); break; }
                }
                for (auto p : extra)
                    if (smap[p.x][p.y] != -1) kill(smap[p.x][p.y]);
                for (auto p : solid) wall[p.x][p.y] = (int8_t)player;
                for (auto p : extra) wall[p.x][p.y] = (int8_t)player;
                kill(sid);
                return;
            }
        }
        if (smap[x][y] != -1) { kill(sid); return; }
        snakes.insert(snakes.begin() + idx, s);
        map_on(snakes[idx]);
    }

    void fire(int idx) {
        Snake &s = snakes[idx];
        if (s.fire < 0) { forfeit = s.camp; over = true; return; }  // No item!!!
        s.fire = -1;
        if (s.body.size() <= 1) { forfeit = s.camp; over = true; return; }
        int ddx = s.body[0].x - s.body[1].x, ddy = s.body[0].y - s.body[1].y;
        int x = s.body[0].x, y = s.body[0].y;
        while (x + ddx >= 0 && x + ddx < N && y + ddy >= 0 && y + ddy < N) {
            x += ddx;
            y += ddy;
            if (wall[x][y] != -1) railgun_walls_removed++;
            wall[x][y] = -1;
        }
    }

    void split(int idx) {
        Snake &s = snakes[idx];
        if (count(s.camp) >= 4 || s.body.size() <= 1) { forfeit = s.camp; over = true; return; }
        int L = (int)s.body.size(), h = (L + 1) / 2;
        Snake t(next_id++, s.camp, std::vector<Pos>());
        for (int i = L - 1; i >= h; i--) t.body.push_back(s.body[i]);
        t.bank = s.bank;
        s.bank = 0;
        s.body.resize(h);
        snakes.insert(snakes.begin() + idx + 1, t);
        map_on(snakes[idx + 1]);
    }

    // Apply protocol action code 1..6 for the acting snake, then advance to the next decision.
    void step(int code) {
        if (over || cursor < 0) return;
        int idx = acting_index();
        if (code >= 1 && code <= 4) move(idx, code - 1);
        else if (code == 5) fire(idx);
        else if (code == 6) split(idx);
        else { forfeit = snakes[idx].camp; over = true; }
        if (over) {
            if (forfeit >= 0) {
                // PlayerError: scores of the last settled round, forfeiting side -100
                score[forfeit] = -100;
            }
            return;
        }
        find_next();
        advance();
    }

    // Final result: +1 camp 0 wins, -1 camp 1 wins (score0 >= score1 means camp 0)
    int winner() const { return score[0] >= score[1] ? 0 : 1; }
};

}  // namespace sg
