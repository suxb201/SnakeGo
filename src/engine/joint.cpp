// Separate library for the J line; includes the compatible G API without modifying its files.
// g++ -O2 -std=c++17 -shared -fPIC -pthread src/engine/joint.cpp -o libsnakego-j.so
#include "batch.cpp"
#include "joint.hpp"
#include <limits>

SG_API void sg_joint_observe(void *h, uint8_t *cells, uint8_t *snakes,
                            float *global, int32_t *info, int32_t *ids) {
    auto &games = ((Batch *)h)->games;
    parallel_for((int)games.size(), [&](int i) {
        const Game &g = games[i]; bool active = !g.over && g.cursor >= 0;
        info[4*i] = active; info[4*i+1] = active ? g.acting().camp : -1;
        info[4*i+2] = g.turn; info[4*i+3] = active ? g.acting().id : -1;
        joint_encode(g, cells + (size_t)i*256*JC, snakes + i*8*JS, global + i*JG, ids + i*8);
    });
}

// Execute exactly the remaining snakes of this side's current turn; newborn snakes wait.
// records[i, slot] = (snake id, frame action, protocol code); absent slots are -1.
// masks/logps are the actual conditional distributions used at execution time.
SG_API void sg_joint_step(void *h, const float *logits, const float *uniforms,
                         uint8_t *allowed, int32_t *records, float *logps) {
    auto &games = ((Batch *)h)->games;
    parallel_for((int)games.size(), [&](int i) {
        Game &g = games[i];
        std::fill(allowed + i*24, allowed + (i+1)*24, 0);
        std::fill(records + i*12, records + (i+1)*12, -1);
        std::fill(logps + i*4, logps + (i+1)*4, 0.f);
        if (g.over || g.cursor < 0) return;
        int camp = g.acting().camp, turn = g.turn;
        auto slots = joint_slots(g, camp);
        while (!g.over && g.cursor >= 0 && g.turn == turn && g.acting().camp == camp) {
            int sid = g.acting().id, slot = 0;
            while (slot < 4 && slots[slot] != sid) ++slot;
            if (slot >= 4) break;  // cannot be a newborn: round_init freezes the acting list
            uint8_t legal[6], safe[6]; masks(g, legal, safe);
            bool any = false; for (int a = 0; a < 6; ++a) any |= safe[a] != 0;
            float maxlog = -std::numeric_limits<float>::infinity(), best = maxlog;
            int action = -1;
            for (int a = 0; a < 6; ++a) {
                bool ok = any ? safe[a] : legal[a]; allowed[i*24 + slot*6 + a] = ok;
                if (!ok) continue;
                float l = logits[i*24 + slot*6 + a]; maxlog = std::max(maxlog, l);
                float u = std::max(1e-7f, std::min(0.9999999f, uniforms[i*24 + slot*6 + a]));
                float perturbed = l - std::log(-std::log(u));
                if (action < 0 || perturbed > best) { action = a; best = perturbed; }
            }
            if (action < 0) break;
            double normalizer = 0;
            for (int a = 0; a < 6; ++a) if (allowed[i*24 + slot*6 + a])
                normalizer += std::exp(double(logits[i*24 + slot*6 + a] - maxlog));
            logps[i*4 + slot] = logits[i*24 + slot*6 + action] - maxlog - std::log(normalizer);
            int code = to_code(action, camp);
            records[i*12 + slot*3] = sid; records[i*12 + slot*3 + 1] = action;
            records[i*12 + slot*3 + 2] = code;
            g.step(code);
        }
    });
}

SG_API void sg_joint_score(void *h, int32_t *out, int8_t *owner) {
    auto &games = ((Batch *)h)->games;
    parallel_for((int)games.size(), [&](int i) {
        const Game &g = games[i]; int score[2]; live_score(g, score);
        out[i*3] = score[0]; out[i*3+1] = score[1]; out[i*3+2] = g.over;
        for (int x=0; x<N; ++x) for (int y=0; y<N; ++y) {
            int id = g.smap[x][y];
            owner[i*256+x*16+y] = id >= 0 ? g.snakes[g.find(id)].camp : g.wall[x][y];
        }
    });
}

SG_API void *sg_joint_clone(void *h, int index, int copies) {
    auto *out = new Batch; out->games.assign(copies, ((Batch *)h)->games.at(index)); return out;
}

// Reconstruct J turn samples from a frozen sequential teacher trajectory. info = camp, turn,
// first decision offset, decisions in the turn. Output capacity must be >= 1024 rows.
SG_API int sg_joint_replay(int nitems, const int16_t *items, int count, const int32_t *actions,
                          const float *teacher_logits, const float *teacher_values,
                          uint8_t *cells, uint8_t *snakes, float *global, int32_t *info,
                          uint8_t *allowed, int32_t *taken, float *policy, float *gvalue,
                          int32_t *result, int8_t *owner) {
    Game g; g.reset(item_list(nitems, items)); int k = 0, row = 0;
    while (!g.over && g.cursor >= 0 && k < count && row < 1024) {
        int camp = g.acting().camp, turn = g.turn;
        auto slots = joint_slots(g, camp); int32_t ids[8];
        joint_encode(g,cells+(size_t)row*256*JC,snakes+row*8*JS,global+row*JG,ids);
        info[row*4] = camp; info[row*4+1] = turn; info[row*4+2] = k;
        gvalue[row] = teacher_values[k];
        std::fill(allowed+row*24,allowed+(row+1)*24,0);
        std::fill(taken+row*4,taken+(row+1)*4,-1);
        std::fill(policy+row*24,policy+(row+1)*24,0);
        while (!g.over && g.cursor >= 0 && g.turn == turn && g.acting().camp == camp && k < count) {
            int slot = 0; while (slot<4 && slots[slot]!=g.acting().id) ++slot;
            if (slot==4) return -1;
            uint8_t legal[6],safe[6]; masks(g,legal,safe); bool any=false;
            for(int a=0;a<6;++a) any|=safe[a]!=0;
            float maxlog = -std::numeric_limits<float>::infinity();
            for(int a=0;a<6;++a) {
                allowed[row*24+slot*6+a] = any ? safe[a] : legal[a];
                if(allowed[row*24+slot*6+a]) maxlog=std::max(maxlog,teacher_logits[k*6+a]);
            }
            double sum=0;
            for(int a=0;a<6;++a) if(allowed[row*24+slot*6+a])
                sum += policy[row*24+slot*6+a] = std::exp(teacher_logits[k*6+a]-maxlog);
            for(int a=0;a<6;++a) policy[row*24+slot*6+a] /= sum;
            int action = actions[k];
            if(action<0 || action>=6 || !allowed[row*24+slot*6+action]) return -2;
            taken[row*4+slot] = action; g.step(to_code(action,camp)); ++k;
        }
        info[row*4+3] = k - info[row*4+2]; ++row;
    }
    if(!g.over || k!=count) return -3;
    result[0]=g.score[0]; result[1]=g.score[1]; result[2]=g.forfeit;
    for(int x=0;x<16;++x) for(int y=0;y<16;++y) {
        int id=g.smap[x][y]; owner[x*16+y]=id>=0?g.snakes[g.find(id)].camp:g.wall[x][y];
    }
    return row;
}
