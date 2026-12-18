// C++ forward pass of the X1/XA CNN for the deploy bot.
// Weights come from src/neural/x/x1_cpp_export.py ("X1N1"); the result matches X1Net.forward(with_value=True)
// in float32 (policy logits [n][4][6] and the "cls" value mean). AVX-512 direct 3x3 convolutions on a zero-padded
// [W/16][18][18][16] layout, one register tile = one board row (16 cells) x 16 output channels; the work of a layer
// is split into (position, 16-channel block) items over a small persistent thread pool with spin barriers between
// layers (threads sleep on a condition variable between calls). No JIT: safe in sandboxes that deny W+X memory.
// Optional int8 mode (Net::load_quant, clip values from x1_cpp_calib.py): the 3x3 convolutions run on AVX512-VNNI
// with per-tensor u8 activations (zero point 128 for the signed residual stream, 0 after ReLU) and per-output-
// channel s8 weights; int32 accumulation is exact and is dequantised to float32, the residual stream, the stem,
// the pooling biases and the heads stay float32. A block whose clip values are <= 0 stays float32.
#pragma once
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("O3")
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,fma")
#endif
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace x1n {

constexpr int HP = 18;              // padded board side
constexpr int PIX = HP * HP;        // padded cells per channel block
typedef int32_t i32a __attribute__((may_alias));

struct QConv {                      // one int8 3x3 convolution
    std::vector<int8_t> w;          // [W/16 ob][W/4 ic4][9][16 oc][4 ic]
    std::vector<float> scale, corr; // y = acc * scale[oc] - corr[oc] (corr folds the zero point and the bias)
    std::vector<float> inv;         // [W] 1 / input scale per input channel; empty: the block stays float32
    int zp = 0;                     // input zero point
};

struct Net {
    int W = 0, B = 0, P = 0, pool_every = 0, pool_after = 0, K = 0;
    std::vector<float> stem_w, stem_b, rtab, alpha, convw, convb, pool_w, pool_b;
    std::vector<int> pool_at;       // block -> pooling bias index or -1
    std::vector<float> h0w, h0b, h2w, h2b, v0w, v0b, v2w, v2b, bins;
    std::vector<float> pool_wT, h0wT, v0wT;   // transposed (input-major) copies for the vectorised heads
    std::vector<QConv> q;           // int8 mode when not empty

    // Clip values of every 3x3 convolution's input from x1_cpp_calib.py: "X1Q1" one per convolution (per-tensor
    // activation scale) or "X1Q2" one per convolution and input channel (per-channel scales, folded into the weights
    // before their per-output-channel quantisation). Quantise the weights for VNNI.
    bool load_quant(const char *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return false;
        char magic[4];
        int32_t count = 0, width = 1;
        bool ok = fread(magic, 1, 4, f) == 4 && fread(&count, 4, 1, f) == 1 && count == 2 * B;
        const bool per_ch = ok && memcmp(magic, "X1Q2", 4) == 0;
        ok = ok && (per_ch || memcmp(magic, "X1Q1", 4) == 0);
        if (ok && per_ch) ok = fread(&width, 4, 1, f) == 1 && width == W;
        std::vector<float> clip(ok ? (size_t)count * width : 0);
        ok = ok && fread(clip.data(), 4, clip.size(), f) == clip.size();
        fclose(f);
        if (!ok || W % 64) return false;
        auto cl = [&](int L, int i) { return clip[(size_t)L * width + (per_ch ? i : 0)]; };
        auto live = [&](int L) { return *std::max_element(clip.begin() + (size_t)L * width, clip.begin() + (size_t)(L + 1) * width) > 0.f; };
        const int IC4 = W / 4;
        q.assign(2 * B, QConv());
        for (int L = 0; L < 2 * B; ++L) {
            QConv &c = q[L];
            if (!live(L & ~1) || !live(L | 1)) continue;   // clips <= 0 keep the whole block in float32
            const bool signed_in = L % 2 == 0;
            std::vector<float> s_in(W);
            c.inv.assign(W, 0.f);
            for (int i = 0; i < W; ++i) {
                s_in[i] = std::max(cl(L, i), 1e-6f) / (signed_in ? 127.f : 255.f);
                c.inv[i] = 1.f / s_in[i];
            }
            c.zp = signed_in ? 128 : 0;
            c.w.assign((size_t)W * IC4 * 9 * 4, 0);
            c.scale.assign(W, 0.f);
            c.corr.assign(W, 0.f);
            const float *src = convw.data() + (size_t)L * (W / 16) * W * 9 * 16;
            // weights on the quantised input: w(o, i, t) * s_in[i]
            auto wf = [&](int o, int i, int t) { return src[(((size_t)(o / 16) * W + i) * 9 + t) * 16 + o % 16] * s_in[i]; };
            for (int o = 0; o < W; ++o) {
                float amax = 0.f;
                for (int i = 0; i < W; ++i) for (int t = 0; t < 9; ++t) amax = std::max(amax, std::fabs(wf(o, i, t)));
                const float s_w = amax > 0.f ? amax / 127.f : 1.f;
                long wsum = 0;
                for (int i = 0; i < W; ++i) for (int t = 0; t < 9; ++t) {
                    int v = (int)std::lrint(wf(o, i, t) / s_w);
                    v = std::max(-127, std::min(127, v));
                    wsum += v;
                    c.w[(((size_t)(o / 16) * IC4 + i / 4) * 9 + t) * 64 + (o % 16) * 4 + i % 4] = (int8_t)v;
                }
                c.scale[o] = s_w;
                c.corr[o] = (float)((double)c.zp * wsum * c.scale[o]) - convb[(size_t)L * W + o];
            }
        }
        return true;
    }

    bool load(const char *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return false;
        char magic[4];
        int32_t hdr[6];
        bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "X1N1", 4) == 0 && fread(hdr, 4, 6, f) == 6;
        std::vector<float> body;
        if (ok) {
            fseek(f, 0, SEEK_END);
            long end = ftell(f);
            fseek(f, 28, SEEK_SET);
            body.resize((size_t)(end - 28) / 4);
            ok = fread(body.data(), 4, body.size(), f) == body.size();
        }
        fclose(f);
        if (!ok) return false;
        W = hdr[0]; B = hdr[1]; P = hdr[2]; pool_every = hdr[3]; pool_after = hdr[4]; K = hdr[5];
        if (W % 16 || W > 256 || K <= 0) return false;
        const float *p = body.data(), *end = p + body.size();
        auto take = [&](size_t n) { std::vector<float> v(p, p + std::min<size_t>(n, end - p)); p += n; return v; };
        std::vector<float> sw = take((size_t)W * P);
        stem_w.assign((size_t)P * W, 0.f);                 // transpose to [P][W]: one plane adds a W-vector
        for (int o = 0; o < W; ++o) for (int c = 0; c < P; ++c) stem_w[(size_t)c * W + o] = sw[(size_t)o * P + c];
        stem_b = take(W);
        rtab = take((size_t)512 * W);
        const int OB = W / 16;
        convw.assign((size_t)2 * B * OB * W * 9 * 16, 0.f);
        convb.assign((size_t)2 * B * W, 0.f);
        alpha.assign(B, 0.f);
        for (int b = 0; b < B; ++b) {
            alpha[b] = take(1)[0];
            for (int k = 0; k < 2; ++k) {
                std::vector<float> w = take((size_t)W * W * 9), bias = take(W);
                float *dst = convw.data() + (size_t)(2 * b + k) * OB * W * 9 * 16;
                for (int o = 0; o < W; ++o) for (int i = 0; i < W; ++i) for (int t = 0; t < 9; ++t)
                    dst[(((size_t)(o / 16) * W + i) * 9 + t) * 16 + o % 16] = w[((size_t)o * W + i) * 9 + t];
                std::copy(bias.begin(), bias.end(), convb.begin() + (size_t)(2 * b + k) * W);
            }
        }
        pool_at.assign(B, -1);
        int pools = 0;
        for (int b = 0; b < B; ++b)
            if ((pool_every > 0 && (b + 1) % pool_every == 0) || (pool_every == 0 && b + 1 == pool_after)) pool_at[b] = pools++;
        for (int i = 0; i < pools; ++i) {
            std::vector<float> w = take((size_t)W * 2 * W), bias = take(W);
            pool_w.insert(pool_w.end(), w.begin(), w.end());
            pool_b.insert(pool_b.end(), bias.begin(), bias.end());
        }
        h0w = take((size_t)W * 2 * W); h0b = take(W); h2w = take((size_t)6 * W); h2b = take(6);
        v0w = take((size_t)8 * W); v0b = take(8); v2w = take((size_t)K * 8); v2b = take(K); bins = take(K);
        pool_wT.assign(pool_w.size(), 0.f);
        for (int i = 0; i < pools; ++i)
            for (int o = 0; o < W; ++o) for (int k = 0; k < 2 * W; ++k)
                pool_wT[(size_t)i * W * 2 * W + (size_t)k * W + o] = pool_w[(size_t)i * W * 2 * W + (size_t)o * 2 * W + k];
        h0wT.assign(h0w.size(), 0.f);
        for (int o = 0; o < W; ++o) for (int k = 0; k < 2 * W; ++k) h0wT[(size_t)k * W + o] = h0w[(size_t)o * 2 * W + k];
        v0wT.assign(v0w.size(), 0.f);
        for (int j = 0; j < 8; ++j) for (int c = 0; c < W; ++c) v0wT[(size_t)c * 8 + j] = v0w[(size_t)j * W + c];
        return p == end;
    }
};

// One 3x3 convolution of a 16-channel output block ob for one position: in/out [W/16][18][18][16].
// mode 0: out = relu(conv + b); mode 1: out += alpha * (conv + b). Borders are never written (stay zero).
static inline void conv_block(const Net &n, int layer, int ob, const float *in, float *out, int mode, float alpha) {
    const int W = n.W, CB = W / 16;
    const float *wb = n.convw.data() + ((size_t)layer * CB + ob) * W * 9 * 16;
    const __m512 bias = _mm512_loadu_ps(n.convb.data() + (size_t)layer * W + ob * 16);
    const __m512 av = _mm512_set1_ps(alpha), zero = _mm512_setzero_ps();
    for (int y = 0; y < 16; ++y) {
        __m512 a0 = bias, a1 = bias, a2 = bias, a3 = bias, a4 = bias, a5 = bias, a6 = bias, a7 = bias;
        __m512 a8 = bias, a9 = bias, a10 = bias, a11 = bias, a12 = bias, a13 = bias, a14 = bias, a15 = bias;
        for (int cb = 0; cb < CB; ++cb) {
            for (int ky = 0; ky < 3; ++ky) {
                const float *row = in + ((size_t)cb * HP + y + ky) * HP * 16;
                for (int kx = 0; kx < 3; ++kx) {
                    const float *wk = wb + ((size_t)(cb * 16) * 9 + ky * 3 + kx) * 16;
                    const float *s = row + kx * 16;
                    for (int c = 0; c < 16; ++c, wk += 9 * 16, ++s) {
                        const __m512 w = _mm512_loadu_ps(wk);
                        a0 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[0]), a0);
                        a1 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[16]), a1);
                        a2 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[32]), a2);
                        a3 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[48]), a3);
                        a4 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[64]), a4);
                        a5 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[80]), a5);
                        a6 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[96]), a6);
                        a7 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[112]), a7);
                        a8 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[128]), a8);
                        a9 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[144]), a9);
                        a10 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[160]), a10);
                        a11 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[176]), a11);
                        a12 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[192]), a12);
                        a13 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[208]), a13);
                        a14 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[224]), a14);
                        a15 = _mm512_fmadd_ps(w, _mm512_set1_ps(s[240]), a15);
                    }
                }
            }
        }
        float *o = out + (((size_t)ob * HP + y + 1) * HP + 1) * 16;
        __m512 acc[16] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15};
        if (mode == 0) {
            for (int x = 0; x < 16; ++x) _mm512_storeu_ps(o + x * 16, _mm512_max_ps(acc[x], zero));
        } else {
            for (int x = 0; x < 16; ++x) _mm512_storeu_ps(o + x * 16, _mm512_fmadd_ps(av, acc[x], _mm512_loadu_ps(o + x * 16)));
        }
    }
}

// Quantise 16 float channels to u8 with their inverse scales inv[0..15] (round to nearest, zero point zp,
// saturating) and store 16 bytes.
static inline void quant16(const float *src, const float *inv, int zp, uint8_t *dst) {
    __m512i v = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src), _mm512_loadu_ps(inv))), _mm512_set1_epi32(zp));
    v = _mm512_min_epi32(_mm512_max_epi32(v, _mm512_setzero_si512()), _mm512_set1_epi32(255));
    _mm_storeu_si128((__m128i *)dst, _mm512_cvtepi32_epi8(v));
}

// int8 3x3 convolution of output block ob for one position: in u8 [W/64][18][18][64] (borders = zero point).
// mode 0: t = relu(y) quantised with the next layer's inverse scales inv_next (this block's 16 channels) into tq u8
// [W/64][18][18][64]; mode 1: x += alpha * y, and when inv_next is not null the new x is quantised (zero point 128)
// into xq for the next block.
static inline void qconv_block(const Net &n, int layer, int ob, const uint8_t *in, int mode, float alpha, float *x,
                               uint8_t *outq, const float *inv_next) {
    const int IC4 = n.W / 4;
    const QConv &q = n.q[layer];
    const int8_t *wb = q.w.data() + (size_t)ob * IC4 * 9 * 64;
    const __m512 sc = _mm512_loadu_ps(q.scale.data() + ob * 16), co = _mm512_loadu_ps(q.corr.data() + ob * 16);
    const __m512 av = _mm512_set1_ps(alpha), zero = _mm512_setzero_ps();
    for (int y = 0; y < 16; ++y) {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        __m512i a8 = a0, a9 = a0, a10 = a0, a11 = a0, a12 = a0, a13 = a0, a14 = a0, a15 = a0;
        for (int c4 = 0; c4 < IC4; ++c4) {
            const uint8_t *base = in + (((size_t)(c4 >> 4) * HP + y) * HP) * 64 + (c4 & 15) * 4;
            const int8_t *wk = wb + (size_t)c4 * 9 * 64;
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    const __m512i w = _mm512_loadu_si512(wk + (ky * 3 + kx) * 64);
                    const uint8_t *s = base + ((size_t)ky * HP + kx) * 64;
#define QD(k) a##k = _mm512_dpbusd_epi32(a##k, _mm512_set1_epi32(*(const i32a *)(s + (k) * 64)), w);
                    QD(0) QD(1) QD(2) QD(3) QD(4) QD(5) QD(6) QD(7) QD(8) QD(9) QD(10) QD(11) QD(12) QD(13) QD(14) QD(15)
#undef QD
                }
            }
        }
        __m512i acc[16] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15};
        for (int xx = 0; xx < 16; ++xx) {
            __m512 v = _mm512_fmsub_ps(_mm512_cvtepi32_ps(acc[xx]), sc, co);
            const size_t cell = ((size_t)(y + 1) * HP + xx + 1);
            if (mode == 0) {
                float tmp[16];
                _mm512_storeu_ps(tmp, _mm512_max_ps(v, zero));
                quant16(tmp, inv_next, 0, outq + ((size_t)(ob >> 2) * PIX + cell) * 64 + (ob & 3) * 16);
            } else {
                float *d = x + ((size_t)ob * PIX + cell) * 16;
                _mm512_storeu_ps(d, _mm512_fmadd_ps(av, v, _mm512_loadu_ps(d)));
                if (inv_next) quant16(d, inv_next, 128, outq + ((size_t)(ob >> 2) * PIX + cell) * 64 + (ob & 3) * 16);
            }
        }
    }
}

// Persistent pool: the caller is thread 0; workers sleep between calls and spin on barriers inside one.
class Pool {
public:
    explicit Pool(int threads) : T(std::max(1, threads)), senses(std::max(1, threads), 0) {
        for (int t = 1; t < T; ++t) workers.emplace_back([this, t] { loop(t); });
    }
    int size() const { return T; }
    void run(const std::function<void(int)> &f) {
        job = &f;
        done.store(0);
        {
            std::lock_guard<std::mutex> g(m);
            ++generation;
        }
        cv.notify_all();
        f(0);
        for (int k = 0; done.load(std::memory_order_acquire) != T - 1; ++k) relax(k);
        job = nullptr;
    }
    // Spin briefly, then yield: on an oversubscribed machine a spinning thread would otherwise burn the time slice
    // the thread it waits for needs.
    static inline void relax(int k) {
        if (k < 4096) _mm_pause();
        else std::this_thread::yield();
    }
    // Sense-reversing barrier. Each thread's sense persists across calls (every call runs the same number of
    // barriers on every thread), so a call never sees the flag left over from the previous one.
    void barrier(int tid) {
        int &sense = senses[tid];
        sense ^= 1;
        if (count.fetch_add(1, std::memory_order_acq_rel) == T - 1) {
            count.store(0, std::memory_order_relaxed);
            flag.store(sense, std::memory_order_release);
        } else {
            for (int k = 0; flag.load(std::memory_order_acquire) != sense; ++k) relax(k);
        }
    }

private:
    void loop(int t) {
        long seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return generation != seen; });
                seen = generation;
            }
            (*job)(t);
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    int T;
    std::vector<int> senses;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv;
    long generation = 0;
    const std::function<void(int)> *job = nullptr;
    std::atomic<int> done{0}, count{0}, flag{0};
};

struct Runner {
    Net net;
    Pool *pool = nullptr;
    std::vector<float> buf;          // per position: x, t (each [W/16][18][18][16])
    std::vector<uint8_t> qbuf;       // int8 mode, per position: xq (borders 128), tq (borders 0), each [W/64][18][18][64]
    int cap = 0;

    float *x(int i) { return buf.data() + (size_t)i * 2 * (net.W / 16) * PIX * 16; }
    float *t(int i) { return x(i) + (size_t)(net.W / 16) * PIX * 16; }
    size_t qsize() const { return (size_t)(net.W / 64) * PIX * 64; }
    uint8_t *xq(int i) { return qbuf.data() + (size_t)i * 2 * qsize(); }
    uint8_t *tq(int i) { return xq(i) + qsize(); }

    void reserve(int n) {
        if (n <= cap) return;
        cap = n;
        buf.assign((size_t)n * 2 * (net.W / 16) * PIX * 16, 0.f);   // zero borders stay zero
        if (!net.q.empty()) {
            qbuf.assign((size_t)n * 2 * qsize(), 0);
            for (int i = 0; i < n; ++i) std::fill(xq(i), xq(i) + qsize(), (uint8_t)128);   // zero of the signed stream
        }
    }

    void quant_all(int i, const float *inv) {   // x(i) -> xq(i) with zero point 128 (inv: per-channel inverse scales)
        const int CB = net.W / 16;
        for (int cb = 0; cb < CB; ++cb) for (int h = 0; h < 16; ++h) for (int w = 0; w < 16; ++w) {
            const size_t cell = (size_t)(h + 1) * HP + w + 1;
            quant16(x(i) + ((size_t)cb * PIX + cell) * 16, inv + cb * 16, 128, xq(i) + ((size_t)(cb >> 2) * PIX + cell) * 64 + (cb & 3) * 16);
        }
    }

    void stem(int i, const uint8_t *planes, int rem) {
        const int W = net.W, CB = W / 16;
        float *xb = x(i);
        const float *rb = net.rtab.data() + (size_t)std::min(std::max(rem, 0), 511) * W;
        for (int cb = 0; cb < CB; ++cb) {
            __m512 v = _mm512_add_ps(_mm512_loadu_ps(net.stem_b.data() + cb * 16), _mm512_loadu_ps(rb + cb * 16));
            for (int h = 0; h < 16; ++h) for (int w = 0; w < 16; ++w)
                _mm512_storeu_ps(xb + (((size_t)cb * HP + h + 1) * HP + w + 1) * 16, v);
        }
        for (int pl = 0; pl < net.P; ++pl) {
            const uint64_t *bits = (const uint64_t *)(planes + (size_t)pl * 32);
            const float *sw = net.stem_w.data() + (size_t)pl * W;
            for (int q = 0; q < 4; ++q) {
                uint64_t m;
                memcpy(&m, bits + q, 8);
                while (m) {
                    int cell = q * 64 + __builtin_ctzll(m);
                    m &= m - 1;
                    float *dst = xb + (((size_t)(cell >> 4) + 1) * HP + (cell & 15) + 1) * 16;
                    for (int cb = 0; cb < CB; ++cb)
                        _mm512_storeu_ps(dst + (size_t)cb * PIX * 16, _mm512_add_ps(_mm512_loadu_ps(dst + (size_t)cb * PIX * 16), _mm512_loadu_ps(sw + cb * 16)));
                }
            }
        }
        const __m512 zero = _mm512_setzero_ps();
        for (int cb = 0; cb < CB; ++cb) for (int h = 0; h < 16; ++h) for (int w = 0; w < 16; ++w) {
            float *d = xb + (((size_t)cb * HP + h + 1) * HP + w + 1) * 16;
            _mm512_storeu_ps(d, _mm512_max_ps(_mm512_loadu_ps(d), zero));
        }
    }

    // mean and max of every channel over the 256 cells: g [2W]
    void pool_stats(int i, float *g) {
        const int CB = net.W / 16;
        const float *xb = x(i);
        for (int cb = 0; cb < CB; ++cb) {
            __m512 s = _mm512_setzero_ps(), mx = _mm512_set1_ps(-INFINITY);
            for (int h = 0; h < 16; ++h) for (int w = 0; w < 16; ++w) {
                __m512 v = _mm512_loadu_ps(xb + (((size_t)cb * HP + h + 1) * HP + w + 1) * 16);
                s = _mm512_add_ps(s, v);
                mx = _mm512_max_ps(mx, v);
            }
            _mm512_storeu_ps(g + cb * 16, _mm512_mul_ps(s, _mm512_set1_ps(1.f / 256)));
            _mm512_storeu_ps(g + net.W + cb * 16, mx);
        }
    }

    void pool_bias(int i, int which) {
        const int W = net.W, CB = W / 16;
        std::vector<float> g(2 * W), add(W);
        pool_stats(i, g.data());
        const float *pwT = net.pool_wT.data() + (size_t)which * W * 2 * W, *pb = net.pool_b.data() + (size_t)which * W;
        std::copy(pb, pb + W, add.begin());
        for (int k = 0; k < 2 * W; ++k) {           // add += g[k] * column k (input-major weights)
            const __m512 gk = _mm512_set1_ps(g[k]);
            for (int cb = 0; cb < CB; ++cb)
                _mm512_storeu_ps(add.data() + cb * 16, _mm512_fmadd_ps(gk, _mm512_loadu_ps(pwT + (size_t)k * W + cb * 16), _mm512_loadu_ps(add.data() + cb * 16)));
        }
        float *xb = x(i);
        for (int cb = 0; cb < CB; ++cb) {
            __m512 v = _mm512_loadu_ps(add.data() + cb * 16);
            for (int h = 0; h < 16; ++h) for (int w = 0; w < 16; ++w) {
                float *d = xb + (((size_t)cb * HP + h + 1) * HP + w + 1) * 16;
                _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), v));
            }
        }
    }

    void heads(int i, const int32_t *hd, float *logits, float *value) {
        const int W = net.W, K = net.K;
        std::vector<float> g(2 * W), feat(2 * W), hid(W), z(K);
        pool_stats(i, g.data());
        const float *xb = x(i);
        for (int s = 0; s < 4; ++s) {
            int cell = std::max(0, (int)hd[s]);
            for (int c = 0; c < W; ++c)
                feat[c] = xb[(((size_t)(c / 16) * HP + (cell >> 4) + 1) * HP + (cell & 15) + 1) * 16 + c % 16];
            std::copy(g.begin(), g.begin() + W, feat.begin() + W);
            std::copy(net.h0b.begin(), net.h0b.end(), hid.begin());
            for (int k = 0; k < 2 * W; ++k) {       // hid += feat[k] * column k
                const __m512 fk = _mm512_set1_ps(feat[k]);
                for (int cb = 0; cb < W / 16; ++cb)
                    _mm512_storeu_ps(hid.data() + cb * 16, _mm512_fmadd_ps(fk, _mm512_loadu_ps(net.h0wT.data() + (size_t)k * W + cb * 16), _mm512_loadu_ps(hid.data() + cb * 16)));
            }
            for (int o = 0; o < W; ++o) hid[o] = std::max(hid[o], 0.f);
            for (int a = 0; a < 6; ++a) {
                float v = net.h2b[a];
                for (int k = 0; k < W; ++k) v += net.h2w[(size_t)a * W + k] * hid[k];
                logits[s * 6 + a] = v;
            }
        }
        float h8[8];
        const __m256 vb = _mm256_loadu_ps(net.v0b.data()), z8 = _mm256_setzero_ps();
        __m256 hs = z8;
        for (int cell = 0; cell < 256; ++cell) {      // per cell relu(V0 x + b) over the 8 hidden units, summed
            const float *px = xb + (((size_t)(cell >> 4) + 1) * HP + (cell & 15) + 1) * 16;
            __m256 a = vb;
            for (int c = 0; c < W; ++c)
                a = _mm256_fmadd_ps(_mm256_set1_ps(px[(size_t)(c / 16) * PIX * 16 + c % 16]), _mm256_loadu_ps(net.v0wT.data() + (size_t)c * 8), a);
            hs = _mm256_add_ps(hs, _mm256_max_ps(a, z8));
        }
        _mm256_storeu_ps(h8, hs);
        float mx = -INFINITY;
        for (int k = 0; k < K; ++k) {
            float a = 256.f * net.v2b[k];
            for (int j = 0; j < 8; ++j) a += net.v2w[(size_t)k * 8 + j] * h8[j];
            z[k] = a;
            mx = std::max(mx, a);
        }
        double tot = 0, mean = 0;
        for (int k = 0; k < K; ++k) {
            double e = std::exp((double)z[k] - mx);
            tot += e;
            mean += e * net.bins[k];
        }
        *value = (float)(mean / tot);
    }

    // planes [n][P*32] bit-packed, rem [n], heads [n][4] -> logits [n][24], value [n]
    void forward(int n, const uint8_t *planes, const int32_t *rem, const int32_t *hd, float *logits, float *value) {
        reserve(n);
        const int CB = net.W / 16, T = pool->size(), items = n * CB;
        const size_t pbytes = (size_t)net.P * 32;
        if (!net.q.empty()) {
            auto qb = [&](int b) { return b < net.B && !net.q[2 * b].inv.empty(); };   // block b runs in int8
            pool->run([&](int tid) {
                for (int i = tid; i < n; i += T) {
                    stem(i, planes + i * pbytes, rem[i]);
                    if (qb(0)) quant_all(i, net.q[0].inv.data());
                }
                pool->barrier(tid);
                for (int b = 0; b < net.B; ++b) {
                    const bool pooled = net.pool_at[b] >= 0, next_q = qb(b + 1);
                    if (qb(b)) {
                        const float *inv_x = pooled || !next_q ? nullptr : net.q[2 * b + 2].inv.data();
                        for (int it = tid; it < items; it += T)
                            qconv_block(net, 2 * b, it % CB, xq(it / CB), 0, 0.f, nullptr, tq(it / CB), net.q[2 * b + 1].inv.data() + (it % CB) * 16);
                        pool->barrier(tid);
                        for (int it = tid; it < items; it += T)
                            qconv_block(net, 2 * b + 1, it % CB, tq(it / CB), 1, net.alpha[b], x(it / CB), xq(it / CB),
                                        inv_x ? inv_x + (it % CB) * 16 : nullptr);
                    } else {
                        for (int it = tid; it < items; it += T) conv_block(net, 2 * b, it % CB, x(it / CB), t(it / CB), 0, 0.f);
                        pool->barrier(tid);
                        for (int it = tid; it < items; it += T) conv_block(net, 2 * b + 1, it % CB, t(it / CB), x(it / CB), 1, net.alpha[b]);
                    }
                    pool->barrier(tid);
                    const bool requant = next_q && (pooled || !qb(b));
                    if (pooled || requant) {
                        for (int i = tid; i < n; i += T) {
                            if (pooled) pool_bias(i, net.pool_at[b]);
                            if (requant) quant_all(i, net.q[2 * b + 2].inv.data());
                        }
                        pool->barrier(tid);
                    }
                }
                for (int i = tid; i < n; i += T) heads(i, hd + 4 * i, logits + 24 * i, value + i);
            });
            return;
        }
        pool->run([&](int tid) {
            for (int i = tid; i < n; i += T) stem(i, planes + i * pbytes, rem[i]);
            pool->barrier(tid);
            for (int b = 0; b < net.B; ++b) {
                for (int it = tid; it < items; it += T) conv_block(net, 2 * b, it % CB, x(it / CB), t(it / CB), 0, 0.f);
                pool->barrier(tid);
                for (int it = tid; it < items; it += T) conv_block(net, 2 * b + 1, it % CB, t(it / CB), x(it / CB), 1, net.alpha[b]);
                pool->barrier(tid);
                if (net.pool_at[b] >= 0) {
                    for (int i = tid; i < n; i += T) pool_bias(i, net.pool_at[b]);
                    pool->barrier(tid);
                }
            }
            for (int i = tid; i < n; i += T) heads(i, hd + 4 * i, logits + 24 * i, value + i);
        });
    }
};

}  // namespace x1n

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
