// Batched PUCT search over sg::Game for GPU self-play (AlphaZero style).
// One tree per game; each iteration selects one leaf per game, Python evaluates all leaves in a
// single network batch, then results are backed up. Values are stored from camp 0's view.
#pragma once
#include "snakego.hpp"

#include <cmath>
#include <random>

namespace sg {

struct MNode {
    Game state;            // state at this decision (cursor >= 0) or terminal
    int parent = -1, action = -1;
    int child[6] = {-1, -1, -1, -1, -1, -1};
    float prior[6] = {0};
    bool allowed[6] = {false};
    float N = 0, W = 0;    // visit count and summed value (camp 0's view)
    float Na[6] = {0}, Wa[6] = {0};
    bool expanded = false;
};

struct Tree {
    std::vector<MNode> nodes;
    int used = 0;          // live nodes (see alloc)
    int pending = -1;      // leaf waiting for a network evaluation
    int sims_left = 0;
    float c_puct = 1.5f;
    float noise_alpha = 0.0f, noise_frac = 0.0f;  // Dirichlet noise at the root (exploration)
    std::mt19937 rng{1};

    // Final area difference (board cells, first-pick bonus excluded), same target as the data builders.
    static float terminal_value(const Game &g) {
        if (g.forfeit >= 0) return g.forfeit == 0 ? -1.0f : 1.0f;
#ifdef SG_WIN_UTILITY  // X series: W * win/loss (camp 0 wins ties) + (1 - W) * tanh(lead / 40)
        float lead = std::tanh((g.score[0] / 2 - g.score[1] / 2) / 40.0f);
        float win = g.score[0] >= g.score[1] ? 1.0f : -1.0f;
        return (float)SG_WIN_UTILITY * win + (1.0f - (float)SG_WIN_UTILITY) * lead;
#else
        return std::tanh((g.score[0] / 2 - g.score[1] / 2) / 40.0f);
#endif
    }
    // Node storage is reused across searches: only the first `used` nodes are live, and a reused
    // node's Game keeps the vector capacity from earlier searches, so steady-state search does not
    // allocate (heap contention dominated multi-threaded self-play on Windows).
    bool empty() const { return used == 0; }
    void clear() { used = 0; pending = -1; sims_left = 0; }
    int alloc() {
        if (used == (int)nodes.size()) nodes.emplace_back();
        MNode &m = nodes[used];
        m.parent = m.action = -1;
        for (int a = 0; a < 6; a++) { m.child[a] = -1; m.prior[a] = 0; m.allowed[a] = false; m.Na[a] = 0; m.Wa[a] = 0; }
        m.N = m.W = 0;
        m.expanded = false;
        return used++;
    }
    void reset(const Game &root, int sims) {
        used = 0;
        nodes[alloc()].state = root;
        pending = -1;
        sims_left = sims;
    }
    void backup(int n, float v) {
        while (n >= 0) {
            MNode &m = nodes[n];
            m.N += 1;
            m.W += v;
            int p = m.parent;
            if (p >= 0) { nodes[p].Na[m.action] += 1; nodes[p].Wa[m.action] += v; }
            n = p;
        }
    }
    // Descend to a leaf needing evaluation; returns its index, or -1 if this tree is done.
    int select(void (*mask_fn)(const Game &, uint8_t *, uint8_t *)) {
        int terminal_hits = 0;
        while (sims_left > 0) {
            // Near the end of a game every path can be terminal; without a network call the loop
            // would never yield. Report "nothing to evaluate" so time-limited callers can stop.
            if (terminal_hits > 512) return -1;
            int n = 0;
            while (nodes[n].expanded) {
                MNode &m = nodes[n];
                int camp = m.state.acting().camp;
                float sign = camp == 0 ? 1.0f : -1.0f;
                float best = -1e30f;
                int ba = -1;
                float sq = std::sqrt(m.N + 1.0f);
                for (int a = 0; a < 6; a++) {
                    if (!m.allowed[a]) continue;
                    float q = m.Na[a] > 0 ? sign * m.Wa[a] / m.Na[a] : 0.0f;
                    float u = q + c_puct * m.prior[a] * sq / (1.0f + m.Na[a]);
                    if (u > best) { best = u; ba = a; }
                }
                if (ba < 0) break;
                if (m.child[ba] < 0) {
                    const int c = alloc();  // may reallocate `nodes`: `m` is not used below
                    MNode &cn = nodes[c];
                    cn.state = nodes[n].state;
                    static const int FLIP[7] = {0, 3, 4, 1, 2, 5, 6};
                    int code = ba + 1;
                    if (camp == 1) code = FLIP[code];
                    cn.state.step(code);
                    cn.parent = n;
                    cn.action = ba;
                    nodes[n].child[ba] = c;
                    n = c;
                    break;
                }
                n = m.child[ba];
            }
            MNode &leaf = nodes[n];
            if (leaf.state.over || leaf.state.cursor < 0) {
                backup(n, terminal_value(leaf.state));
                sims_left--;
                terminal_hits++;
                continue;
            }
            if (leaf.expanded) {  // no allowed action (cannot happen: moves are always legal-ish)
                backup(n, leaf.W / std::max(1.0f, leaf.N));
                sims_left--;
                continue;
            }
            uint8_t legal[6], safe[6];
            mask_fn(leaf.state, legal, safe);
            bool any = false;
            for (int a = 0; a < 6; a++) any |= safe[a];
            for (int a = 0; a < 6; a++) leaf.allowed[a] = any ? safe[a] : legal[a];
            pending = n;
            return n;
        }
        return -1;
    }
    // logits / value from the network for the pending leaf (value from the acting camp's view)
    void expand(const float *logits, float value) {
        MNode &m = nodes[pending];
        float mx = -1e30f;
        for (int a = 0; a < 6; a++) if (m.allowed[a]) mx = std::max(mx, logits[a]);
        float s = 0;
        for (int a = 0; a < 6; a++) { m.prior[a] = m.allowed[a] ? std::exp(logits[a] - mx) : 0.0f; s += m.prior[a]; }
        for (int a = 0; a < 6; a++) m.prior[a] = s > 0 ? m.prior[a] / s : 0.0f;
        if (pending == 0 && noise_frac > 0) {
            std::gamma_distribution<float> gam(noise_alpha, 1.0f);
            float g[6], gs = 0;
            for (int a = 0; a < 6; a++) { g[a] = m.allowed[a] ? gam(rng) : 0.0f; gs += g[a]; }
            if (gs > 0)
                for (int a = 0; a < 6; a++) m.prior[a] = (1 - noise_frac) * m.prior[a] + noise_frac * g[a] / gs;
        }
        m.expanded = true;
        int camp = m.state.acting().camp;
        backup(pending, camp == 0 ? value : -value);
        pending = -1;
        sims_left--;
    }
};

}  // namespace sg
