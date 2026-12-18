// Deploy library: libx1 (x1.cpp, unchanged) plus the C++ forward pass of x1_net.hpp,
// so the bot can search without torch. Build on the target toolchain (GCC 12.3):
//   g++ -O2 -std=c++17 -shared -fPIC -pthread src/engine/x1d.cpp -o libx1d.so
#include "x1.cpp"
#include "x1_net.hpp"

// Weights from x1_cpp_export.py; threads = forward threads (the caller plus threads - 1 workers).
// Returns nullptr if the file is unreadable or the CPU lacks AVX-512 (callers fall back to torch).
SG_API void *sg_xnet_new(const char *path, int threads) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("fma"))
        return nullptr;
    auto *r = new x1n::Runner;
    if (!r->net.load(path)) {
        delete r;
        return nullptr;
    }
    r->pool = new x1n::Pool(threads);
    return r;
}

// Switch to the int8 convolutions with the clip values of x1_cpp_calib.py. Returns 0 (and stays float32) if the
// file is unreadable or the CPU lacks AVX512-VNNI.
SG_API int sg_xnet_quant(void *h, const char *path) {
    auto *r = (x1n::Runner *)h;
    if (!__builtin_cpu_supports("avx512vnni") || !r->net.load_quant(path)) {
        r->net.q.clear();
        return 0;
    }
    r->cap = 0;                       // reallocate with the int8 buffers
    return 1;
}

// planes [n][P*32] bit-packed, rem [n], heads [n][4] -> logits [n][24], value [n] (mean of the "cls" head, U units)
SG_API void sg_xnet_forward(void *h, int n, const uint8_t *planes, const int32_t *rem, const int32_t *heads,
                            float *logits, float *value) {
    if (n > 0) ((x1n::Runner *)h)->forward(n, planes, rem, heads, logits, value);
}

// Observe games idx of a batch and evaluate the active ones: logits [count][24] (0 for inactive rows),
// value [count], info [count][4] as sg_x1_observe_idx, score [count][2] live score (camp 0, camp 1).
SG_API void sg_xnet_eval_idx(void *h, void *batch, const int32_t *idx, int count, float *logits, float *value,
                             int32_t *info, int32_t *score) {
    auto *r = (x1n::Runner *)h;
    auto &games = ((Batch *)batch)->games;
    std::vector<uint8_t> planes((size_t)count * X1B);
    std::vector<int32_t> heads(4 * count), rem(count), live;
    for (int k = 0; k < count; ++k) {
        const Game &g = games[idx[k]];
        bool active = !g.over && g.cursor >= 0;
        info[4 * k] = active;
        info[4 * k + 1] = active ? g.acting().camp : -1;
        info[4 * k + 2] = g.turn;
        info[4 * k + 3] = active ? g.count(g.acting().camp) : 0;
        live_score(g, score + 2 * k);
        if (!active) continue;
        int j = (int)live.size();
        x1_encode(g, planes.data() + (size_t)j * X1B, heads.data() + 4 * j, rem.data() + j);
        live.push_back(k);
    }
    std::fill(logits, logits + 24 * (size_t)count, 0.f);
    std::fill(value, value + count, 0.f);
    const int m = (int)live.size();
    if (!m) return;
    std::vector<float> lg((size_t)m * 24), v(m);
    r->forward(m, planes.data(), rem.data(), heads.data(), lg.data(), v.data());
    for (int j = 0; j < m; ++j) {
        std::copy(lg.begin() + 24 * j, lg.begin() + 24 * (j + 1), logits + 24 * (size_t)live[j]);
        value[live[j]] = v[j];
    }
}
