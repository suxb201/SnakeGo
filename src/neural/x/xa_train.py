#!/usr/bin/env python3
"""XA: self-play actor-critic for the X network (agreed with the user 2026-11-11; no search, no GRPO).

Utility of a lead D (side to move minus opponent, from the engine), --utility:
    diff (default, user 2026-11-12): U(D) = D / 40                  every point counts, big gains in full
    win:                             U(D) = tanh(D / 20) + 0.2 tanh(D / 100)   win first, flat for big leads
Reward of a side-turn: the mover's U after it minus U before it. The value head (value_kind
"cell1": per-cell scores summed, one number) predicts how much the mover's U will still change
until the end of the game. Every recorded side-turn t gets
    G_t = r_t + s_t ((1 - lambda) v_{t+1} + lambda G_{t+1})     (last side-turn of a game: U(final) - U(D_t))
    A_t = G_t - v_t                                           (v_t = the value recorded while playing)
with s_t = +1 if the same side moves next, else -1 (U is odd, so a change of view is a sign).
A sample is finalized once --horizon later side-turns exist (the recursion then starts from the
value of the newest recorded position; its weight lambda^horizon is negligible) or when its game
ends, so it is used a few seconds after it was played instead of after the whole game.

Loss (one forward and one backward per minibatch; each minibatch is trained --epochs times):
    L = -mean min(rho A, clip(rho, 1 - eps, 1 + eps) A)  +  mean Huber_delta(v - G)  -  c_ent H
H = mean per-snake policy entropy of the acting snakes (exploration bonus, --entropy, 0 = off).
rho = joint probability ratio of the played moves (summed log-probabilities of the acting snakes
under the masks they had when they moved); A normalized within the minibatch.
--temperature T < 1 plays softmax(logits / T) and rho uses that played policy, while H stays on the
untempered policy, so the bonus keeps the raw logits where it did and play is T-sharper.
--entropy-target holds the played entropy (the self-play noise level) by moving c_ent after each update.

Multi-node: torchrun starts one process per GPU with NCCL. --minibatch is global (each rank takes
minibatch / WORLD_SIZE rows); --games, --buffer and --micro are local. After each self-play step,
all ranks train the minimum available full-batch count, with global advantage statistics and an
averaged gradient before clipping. Local micro sizes may differ. Only rank 0 writes outputs and
its clock controls logging, saving, pool refresh and stopping. Use a fresh --out; --init resumes
weights/optimizer, not in-flight games/buffers. Checkpoints must be available at each local --init;
--pool-frac needs a shared/mirrored checkpoint directory to see this run's new opponents.

Opponent pool (--pool-frac): that share of games has one random side played by an older checkpoint
(uniform over the newest --pool-last XA checkpoints of this run and of the run it was resumed from,
reloaded every --pool-refresh minutes). Only the current network's side gives samples; the values on
the old side's turns still come from the current network, so the return recursion stays one function.

Mid-game starts (--midgame-frac): positions of rounds 128-449 of running games are copied into a bank
(--midgame-bank games); that share of new games continues from a random bank position instead of the
opening, so late-game situations (big enclosures, trapped snakes) are practised more often. Rewards
are lead changes, so the lead at the start position is not credited to anyone.

One-ply search target (--search-frac f, --cands K, --tau, --search-coef c, --search-batch): a share f of the side-turns
(current network's turns only) also searches. Before the game moves on, the position is copied K times;
in each copy the policy samples one joint action and plays it; candidate j is scored in the mover's U
    Q_j = (D_after - D_before) / 40 + (value of the position after, from the mover's side)
and the distinct candidates get the improved weights w_j ~ count_j exp(Q_j / tau). The game itself
continues with its own ordinary policy sample, so the PPO samples and returns stay on-policy; the search
only adds the loss  c * mean over searched positions of  -sum_j (w_j - n_j / K) log pi(a_j)  (joint
log-probability under each candidate's own execution masks; n_j / K = the candidate's sampling share, a
baseline with zero expected gradient, so the loss is exactly 0 when all Q are equal and only the
improvement remains). Searched positions need no return; each update trains the newest --search-batch
of them once, older ones are dropped.

Start: a checkpoint whose value head learned another target is first fitted for --warmup updates
with everything else frozen (value loss only), then the full loss runs.

Monitoring "final_ev": when a game ends, the value recorded at each of its side-turns is turned
into an estimate of the final utility, U(D_t) + v_t, and compared with the real final U (by phase).

  python3 src/neural/x/xa_train.py --init weights/ul16.pt \\
      --lib .runtime/libsnakego-x1.so --out .runtime/xa-run --graph --hours 1
"""
import argparse
import hashlib
import os
import random
import re
import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "engine"))
import x1_net  # noqa: E402
from sg import official_items  # noqa: E402
from x1_engine import PLANE_BYTES, X1Batch, owner_view  # noqa: E402
from window_returns import window_returns

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUCKETS = tuple(range(512, 16384 + 1, 512))
if os.name == "nt":
    import torch._inductor.config as _ic
    _ic.use_static_cuda_launcher = False
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.environ.get("TEMP", "."), "tc_x1"))


class GraphForward:
    """Rollout forward as one CUDA graph per bucket size; parameters are read in place, so the
    graphs stay valid across optimizer steps."""

    def __init__(self, net):
        self.net, self.graphs, self.pool = net, {}, None

    def __call__(self, planes, rem, heads):
        n = planes.shape[0]
        if n not in self.graphs:
            static = (planes.clone(), rem.clone(), heads.clone())
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    with torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False):
                        self.net(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool), torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False):
                out = self.net(*static)
            if self.pool is None:
                self.pool = graph.pool()
            self.graphs[n] = (graph, static, out)
        graph, static, out = self.graphs[n]
        for dst, src in zip(static, (planes, rem, heads)):
            dst.copy_(src)
        graph.replay()
        return out


def bucket(n):
    return next((b for b in BUCKETS if b >= n), n)

STAGES = ("observe", "forward", "step", "search", "store", "finish", "update")
PHASE_EDGES = (128, 384)        # accuracy by phase, as on the C dashboard: rounds 1-127 / 128-383 / 384-512
MAXT = 1100                     # side-turns recorded per game (a game has at most 1024)


UTILITY = "diff"


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def primary():
    return not dist.is_initialized() or dist.get_rank() == 0


def rank0_call(action):
    """Only rank 0 touches output files; propagate I/O errors before the next collective."""
    result, error = None, [None]
    if primary():
        try:
            result = action()
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    if world_size() > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(error[0])
    return result


def all_rank_call(action):
    """Fail setup on every rank if a local checkpoint/engine/warmup failed."""
    if world_size() == 1:
        return action()
    result, error = None, None
    try:
        result = action()
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * world_size()
    dist.all_gather_object(errors, error)
    if any(e is not None for e in errors):
        raise RuntimeError(f"分布式初始化失败：{errors}")
    return result


def sync_start(net, state, a=None):
    """Broadcast weights/buffers and CPU checkpoint metadata/optimizer from rank 0."""
    if world_size() == 1:
        return state
    tensors = list(net.named_parameters()) + list(net.named_buffers())
    # Different local paths and micro sizes are fine; different optimizer/loss settings are not.
    settings = None if a is None else {k: v for k, v in vars(a).items() if k not in {
        "lib", "referee", "out", "init", "pool_fixed", "micro", "games", "buffer", "graph", "channels_last"}}
    signature = (vars(net.cfg), [(k, tuple(q.shape), str(q.dtype)) for k, q in tensors], settings)
    signatures = [None] * world_size()
    dist.all_gather_object(signatures, signature)
    if any(s != signatures[0] for s in signatures):
        raise ValueError("各 rank 的网络或训练配置不同（仅允许本地路径、资源和 micro 不同）")
    with torch.no_grad():
        for _, q in tensors:
            data = q.detach().contiguous()
            dist.broadcast(data, src=0)
            q.copy_(data)
    payload = [{k: v for k, v in state.items() if k != "state_dict"} if primary() else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def sync_actions(a, started, last_log, last_save, last_pool):
    """One root clock controls stop/log/save/pool refresh; other ranks never read their clocks."""
    flags = torch.empty(5, dtype=torch.float64, device=DEV)
    if primary():
        now = time.time()
        log = now - last_log >= a.log_every
        stop = now - started >= a.hours * 3600 if a.deadline_epoch is None else now >= a.deadline_epoch - 3
        flags[:] = flags.new_tensor([now, stop, log,
                                     log and now - last_save >= a.save_every * 60,
                                     a.pool_frac > 0 and now - last_pool >= a.pool_refresh * 60])
    if world_size() > 1:
        dist.broadcast(flags, src=0)
    return flags.tolist()


def available_batches(buf, local_batch):
    if world_size() == 1:
        return len(buf.ready) // local_batch
    # Stale ready entries cannot count towards a full global batch.
    buf.ready = [(r, ser) for r, ser in buf.ready if buf.serial[r] == ser]
    n = torch.tensor(len(buf.ready) // local_batch, dtype=torch.int64, device=DEV)
    dist.all_reduce(n, op=dist.ReduceOp.MIN)
    return int(n)


def advantage_stats(A):
    if world_size() == 1:
        return A.mean(), A.std() + 1e-8
    # Two-pass FP64 variance avoids cancellation; match torch.std's sample (N-1) convention.
    values = A.double()
    stats = torch.stack([values.new_tensor(values.numel()), values.sum()])
    dist.all_reduce(stats)
    n, mu = stats[0], stats[1] / stats[0]
    ss = ((values - mu) ** 2).sum()
    dist.all_reduce(ss)
    sd = (ss / (n - 1).clamp_min(1)).sqrt()
    return mu.to(A.dtype), sd.to(A.dtype) + 1e-8


def average_gradients(net):
    """Reduce after all local micros (their sizes/counts may differ), before clipping/Adam."""
    if world_size() == 1:
        return
    params = [q for q in net.parameters() if q.requires_grad]
    present = torch.tensor([q.grad is not None for q in params], dtype=torch.int32, device=DEV)
    dist.all_reduce(present)
    grads = []
    for q, used in zip(params, present.tolist()):
        if used:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            grads.append(q.grad)
    # Small buckets avoid one network-latency round trip per parameter and bound temporary memory.
    def reduce_bucket(bucket):
        flat = torch.cat([g.reshape(-1) for g in bucket])
        dist.all_reduce(flat)
        flat.div_(world_size())
        at = 0
        for g in bucket:
            g.copy_(flat[at:at + g.numel()].view_as(g))
            at += g.numel()

    bucket_grads, size = [], 0
    for g in grads:
        if bucket_grads and (size + g.numel() * g.element_size() > 16 * 2 ** 20 or g.dtype != bucket_grads[0].dtype):
            reduce_bucket(bucket_grads)
            bucket_grads, size = [], 0
        bucket_grads.append(g)
        size += g.numel() * g.element_size()
    if bucket_grads:
        reduce_bucket(bucket_grads)


def verify_parameter_sync(net):
    if world_size() == 1:
        return None
    checksum = hashlib.sha256()
    for tensor in net.state_dict().values():
        checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    values = [None] * world_size()
    dist.all_gather_object(values, checksum.hexdigest())
    if any(value != values[0] for value in values):
        raise RuntimeError('distributed model parameters diverged')
    return values[0]


def log_metrics(play, buf, clock, acc):
    """Global loss/game totals; stage times and GPU peaks are the rank maximum."""
    x, mon = acc.clone(), torch.tensor(play.mon, dtype=torch.float64, device=DEV)
    counts = torch.tensor([len(play.finished), sum(f[0] for f in play.finished), sum(f[1] for f in play.finished),
                           len(play.pool_res), sum(play.pool_res), len(buf.ready), buf.overwritten, *play.railgun_totals],
                          dtype=torch.float64, device=DEV)
    stages = torch.tensor(list(clock.t.values()), dtype=torch.float64, device=DEV)
    peak = torch.tensor(torch.cuda.max_memory_allocated() if DEV == "cuda" else 0, dtype=torch.int64, device=DEV)
    if world_size() > 1:
        for q in (x, mon, counts):
            dist.reduce(q, dst=0)
        for q in (stages, peak):
            dist.reduce(q, dst=0, op=dist.ReduceOp.MAX)
    return x.cpu().tolist(), mon.cpu().numpy(), counts.cpu().tolist(), dict(zip(STAGES, stages.cpu().tolist())), int(peak)


def utility(d):
    d = np.asarray(d, np.float64)
    if UTILITY == "diff":
        return d / 40.0
    return np.tanh(d / 20.0) + 0.2 * np.tanh(d / 100.0)


def bank_potential(planes, turn, a):
    """Pending-growth shaping (2026-11-14): w(turn) * a.bank_shaping points per unit of length bank, own
    minus enemy, each side's total capped at a.bank_cap, from the mover's view. Planes 16..21 / 36..41
    hold the bank bits of own / enemy snakes at their head cells. w = 1 up to round a.bank_w_full,
    linearly 0 at round a.bank_w_zero; the real game end has potential 0 (final0 is the plain lead)."""
    pl = planes.reshape(len(planes), 198, 32)
    total = lambda base: sum(np.unpackbits(pl[:, base + b], axis=1).sum(1).astype(np.int64) << b for b in range(6))
    w = np.clip((a.bank_w_zero - turn) / float(a.bank_w_zero - a.bank_w_full), 0.0, 1.0)
    return a.bank_shaping * w * (np.minimum(total(16), a.bank_cap) - np.minimum(total(36), a.bank_cap))


def ray_potential(planes, a):
    """Railgun shaping (2026-11-14): a.ray_shaping points per own snake holding a railgun minus per enemy one
    (planes 22 / 42: the railgun bit at own / enemy head cells). Picking one up is credited at once; firing,
    dying with it or the game ending with it unfired takes the credit back (real game end: potential 0)."""
    pl = planes.reshape(len(planes), 198, 32)
    count = lambda plane: np.unpackbits(pl[:, plane], axis=1).sum(1).astype(np.int64)
    return a.ray_shaping * (count(22) - count(42))


def lambda_returns(m, D, v, lam, final0=None):
    """G for side-turns of one game segment (vectorized form of the recursion in the docstring).
    final0 = camp 0's final lead if the game ended after the last of them, else None (start from v)."""
    u = utility(D)
    s = np.where(m[1:] == m[:-1], 1.0, -1.0)
    c = np.empty(len(m))
    a = np.zeros(len(m))
    c[:-1] = s * u[1:] - u[:-1] + s * (1 - lam) * v[1:]
    a[:-1] = s * lam
    c[-1] = v[-1] if final0 is None else utility(np.where(m[-1] == 0, 1.0, -1.0) * final0) - u[-1]
    P = np.concatenate([[1.0], np.cumprod(a[:-1])])          # P_k = prod_{j<k} a_j
    return np.cumsum((P * c)[::-1])[::-1] / P


class Clock:
    def __init__(self):
        self.t = dict.fromkeys(STAGES, 0.0)
        self.last = time.perf_counter()

    def lap(self, stage):
        now = time.perf_counter()
        self.t[stage] += now - self.last
        self.last = now


class Buffer:
    """Ring buffer on the GPU; a row is ready once G and A are known."""

    def __init__(self, cap, owner=False):
        self.cap, self.head = cap, 0
        self.owner = torch.empty((cap, 16, 16), dtype=torch.uint8, device=DEV) if owner else None
        self.planes = torch.empty((cap, PLANE_BYTES), dtype=torch.uint8, device=DEV)
        self.heads = torch.empty((cap, 4), dtype=torch.int16, device=DEV)
        self.rem = torch.empty(cap, dtype=torch.int16, device=DEV)
        self.masks = torch.zeros((cap, 4, 6), dtype=torch.bool, device=DEV)    # masks of the played moves
        self.acts = torch.full((cap, 4), -1, dtype=torch.int8, device=DEV)
        self.logp = torch.zeros(cap, dtype=torch.float32, device=DEV)          # joint log-probability when played
        self.G = torch.zeros(cap, dtype=torch.float32, device=DEV)
        self.A = torch.zeros(cap, dtype=torch.float32, device=DEV)
        self.serial = np.full(cap, -1, np.int64)                              # unique sample id of each row, -1 = free
        self.next_id = 0
        self.ready = []
        self.overwritten = 0

    def add(self, planes, heads, rem, masks, acts, logp, games):
        """Store len(games) samples; returns their rows and unique sample ids (a row overwritten before its
        target arrives then rejects the old target, also when the new sample comes from the same game)."""
        k = len(games)
        rows = (self.head + np.arange(k)) % self.cap
        self.head = (self.head + k) % self.cap
        self.overwritten += int((self.serial[rows] >= 0).sum())
        ids = self.next_id + np.arange(k, dtype=np.int64)
        self.next_id += k
        self.serial[rows] = ids
        r = torch.from_numpy(rows).to(DEV)
        self.planes[r], self.heads[r], self.rem[r] = planes, heads, rem
        self.masks[r], self.acts[r], self.logp[r] = masks, acts, logp
        return rows, ids

    def finish(self, rows, serials, G, A, owner=None):
        keep = self.serial[rows] == serials
        rows = rows[keep]
        if not len(rows):
            return
        r = torch.from_numpy(rows).to(DEV)
        self.G[r] = torch.from_numpy(G[keep].astype(np.float32)).to(DEV)
        self.A[r] = torch.from_numpy(A[keep].astype(np.float32)).to(DEV)
        if self.owner is not None:
            self.owner[r] = torch.from_numpy(owner[keep].reshape(-1, 16, 16).astype(np.uint8)).to(DEV)
        self.ready.extend(zip(rows.tolist(), serials[keep].tolist()))

    def take(self, n):
        items = self.ready[:n]
        del self.ready[:n]
        rows = np.array([r for r, ser in items if self.serial[r] == ser], np.int64)
        self.serial[rows] = -1
        return torch.from_numpy(rows).to(DEV)


class SelfPlay:
    def __init__(self, a, seed):
        self.a = a
        G = a.games
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.main = X1Batch(G, a.lib)
        self.railgun_totals = np.zeros(2, np.int64)
        if a.railgun_metrics:
            self.railgun_previous = np.zeros((G, 3), np.int64)
            self.railgun_skip_partial = np.zeros(G, bool)
            self.railgun_indices = np.arange(G, dtype=np.int32)
        self.bank = X1Batch(a.midgame_bank, a.lib) if a.midgame_frac > 0 else None
        self.roots = int(round(G * getattr(a, "search_frac", 0.0)))  # searched side-turns per step (at most)
        self.cand = X1Batch(self.roots * a.cands, a.lib) if self.roots else None
        self.sq = []                                         # searched positions waiting for the next update
        self.sstat = np.zeros(5)                             # roots, distinct candidates, changed choice, Q spread, single
        self.bank_n = 0
        self.pool_camp = np.full(G, -1, np.int64)            # camp played by the pool network, -1 = self-play
        self.pool_net, self.pool_name, self.pool_res = None, "", []
        self.seeds = {}                                      # seed buffer: map seed -> [|final lead|, replays]
        self.game_seed = np.zeros(G, np.int64)
        self.game_replay = np.zeros(G, bool)
        self.seed_res = [[], []]                             # |final lead| of fresh / replayed games since the last log
        self.seed_evicted = 0
        self.games, self.serial = 0, np.zeros(G, np.int64)
        self.tm = np.zeros((G, MAXT), np.int8)               # trajectories: mover, its lead, value, round
        self.tD = np.zeros((G, MAXT))
        self.tv = np.zeros((G, MAXT))
        self.tturn = np.zeros((G, MAXT), np.int16)
        self.tlen = np.zeros(G, np.int64)
        self.prow = [[] for _ in range(G)]                   # pending samples: buffer row, sample id and side-turn index
        self.pid = [[] for _ in range(G)]
        self.pat = [[] for _ in range(G)]
        for g in range(G):
            self.new_game(g)
        self.finished = []
        self.steps = 0
        self.mon = np.zeros((4, 4))                          # final-utility estimate: phases 0-2 and all; n, se, s1, s2
        rows_max = bucket(G)
        pin = DEV == "cuda"
        self.host = (torch.zeros((rows_max, PLANE_BYTES), dtype=torch.uint8, pin_memory=pin),
                     torch.full((rows_max, 4), -1, dtype=torch.int32, pin_memory=pin),
                     torch.zeros(rows_max, dtype=torch.int32, pin_memory=pin))
        self.info = np.zeros((rows_max, 4), np.int32)

    def new_game(self, g):
        self.games += 1
        self.serial[g] = self.games
        self.tlen[g] = 0
        self.prow[g], self.pid[g], self.pat[g] = [], [], []
        self.pool_camp[g] = self.rng.integers(2) if self.pool_net is not None and self.rng.random() < self.a.pool_frac else -1
        if self.bank_n >= 32 and self.rng.random() < self.a.midgame_frac:
            self.main.copy_from(self.bank, int(self.rng.integers(self.bank_n)), g)
            if self.a.railgun_metrics:
                self.railgun_previous[g] = self.main.railgun_stats_idx([g])[0]
                self.railgun_skip_partial[g] = self.main.status()[g, 1] == 1
            return
        replay = len(self.seeds) >= 100 and self.rng.random() < self.a.seed_replay
        if replay:
            keys = list(self.seeds)
            seed = keys[int(self.rng.integers(len(keys)))]
        else:
            seed = int.from_bytes(hashlib.sha256(f"xa:{self.seed}:{self.games}".encode()).digest()[:6], "big")
        self.game_seed[g], self.game_replay[g] = seed, replay
        self.main.reset(g, official_items(seed, self.a.referee))
        if self.a.railgun_metrics:
            self.railgun_previous[g] = 0
            self.railgun_skip_partial[g] = False

    def keep_seed(self, g, lead):
        """Seed buffer: keep the seeds of the largest |final lead|; a replay overwrites its seed's score."""
        if self.a.seed_buffer <= 0:
            return
        seed, lead = int(self.game_seed[g]), abs(lead)
        self.seed_res[int(self.game_replay[g])].append(lead)
        if seed in self.seeds:
            e = self.seeds[seed]
            e[0], e[1] = lead, e[1] + 1
            if e[1] >= self.a.seed_max_replays:
                del self.seeds[seed]
                self.seed_evicted += 1
        elif len(self.seeds) < self.a.seed_buffer:
            self.seeds[seed] = [lead, 0]
        else:
            low = min(self.seeds, key=lambda k: self.seeds[k][0])
            if lead > self.seeds[low][0]:
                del self.seeds[low]
                self.seeds[seed] = [lead, 0]

    def load_pool(self):
        """Newest --pool-last XA checkpoints of this run and of the run it started from; load one at random."""
        if self.a.pool_fixed:
            if self.pool_net is None:
                net, _ = x1_net.load(self.a.pool_fixed, DEV)
                net.eval()
                self.pool_net, self.pool_name = x1_net.Both(net), "fixed/" + self.a.pool_fixed.stem
            return
        ck = []
        for d in {self.a.out, self.a.init.parent}:
            ck += [q for q in d.glob("XA-*.pt") if re.fullmatch(r"XA-\d+", q.stem)]
        ck = sorted(ck, key=lambda q: q.stat().st_mtime)[-self.a.pool_last:]
        if not ck:
            return
        path = random.Random(int(self.rng.integers(1 << 30))).choice(ck)
        try:
            net, _ = x1_net.load(path, DEV)
        except Exception as error:                            # being written: try at the next refresh
            if primary():
                print("pool load failed:", path, error, flush=True)
            return
        net.eval()
        self.pool_net, self.pool_name = x1_net.Both(net), path.parent.name + "/" + path.stem

    def settle(self, g, out, final0=None, owner=None):
        """Targets of the pending samples of game g that are old enough (all of them when the game ended),
        appended to out = [rows, serials, G, A] (written to the buffer in one go by the caller)."""
        T = int(self.tlen[g])
        if not self.pat[g] or T == 0:
            return
        if self.a.owner_coef > 0 and final0 is None:
            return
        if self.a.window > 0 and not self.a.window_early and final0 is None:
            return
        if not self.a.window and final0 is None and self.pat[g][0] > T - 1 - self.a.horizon:
            return
        at = np.array(self.pat[g])
        if self.a.window and final0 is None:
            target = 2 * self.tturn[g, at] + self.tm[g, at] + 2 * self.a.window
            last = 2 * self.tturn[g, T - 1] + self.tm[g, T - 1]
            due = target <= last
        else:
            due = np.ones(len(at), bool) if final0 is not None else at <= T - 1 - self.a.horizon
        if not due.any():
            return
        a0 = int(at[due].min())
        sl = slice(a0, T)
        if self.a.window > 0:
            G = window_returns(self.tm[g, sl], self.tturn[g, sl], self.tD[g, sl], self.a.window, final0)
        else:
            G = lambda_returns(self.tm[g, sl], self.tD[g, sl], self.tv[g, sl], self.a.lam, final0)
        idx = at[due] - a0
        rows = np.array(self.prow[g], np.int64)[due]
        out[0].append(rows)
        out[1].append(np.array(self.pid[g], np.int64)[due])
        out[2].append(G[idx])
        out[3].append(G[idx] - self.tv[g, at[due]])
        if self.a.owner_coef > 0:
            out[4].append(owner_view(np.broadcast_to(owner, (len(rows), 256)), self.tm[g, at[due]]))
        n = int(due.sum())                                    # due samples are the oldest ones
        self.prow[g], self.pid[g], self.pat[g] = self.prow[g][n:], self.pid[g][n:], self.pat[g][n:]

    @staticmethod
    def flush(buf, out):
        if out[0]:
            buf.finish(*(np.concatenate(x) for x in out))

    def end_games(self, buf):
        st = self.main.status()
        over = np.flatnonzero(~st[:, 0].astype(bool))
        if len(over):
            sc = self.main.score_idx(over)
            out = [[] for _ in range(5 if self.a.owner_coef > 0 else 4)]
            owners = self.main.owner_idx(over) if self.a.owner_coef > 0 else None
            for i, (g, s) in enumerate(zip(over, sc)):
                final0 = float(s[0] - s[1])
                self.settle(g, out, final0, owners[i] if owners is not None else None)
                T = int(self.tlen[g])
                if T:                                          # monitoring: U(D) + v against the real final U
                    m, D, v, turn = self.tm[g, :T], self.tD[g, :T], self.tv[g, :T], self.tturn[g, :T]
                    if self.a.window > 0:
                        uf = window_returns(m, turn, D, self.a.window, final0)
                        e2 = (v - uf) ** 2
                    else:
                        uf = utility(np.where(m == 0, 1.0, -1.0) * final0)
                        e2 = (utility(D) + v - uf) ** 2
                    ph = (turn >= PHASE_EDGES[0]).astype(int) + (turn >= PHASE_EDGES[1]).astype(int)
                    for k in range(3):
                        sel = ph == k
                        self.mon[k] += [sel.sum(), e2[sel].sum(), uf[sel].sum(), (uf[sel] ** 2).sum()]
                    self.mon[3] += [T, e2.sum(), uf.sum(), (uf ** 2).sum()]
                self.finished.append((int(s[0]), int(s[1])))
                self.keep_seed(g, final0)
                if self.pool_camp[g] >= 0:
                    me = 1 - self.pool_camp[g]
                    self.pool_res.append(int(s[me] - s[1 - me]))
                self.new_game(int(g))
            self.flush(buf, out)

    def observe(self, idx):
        """Encode games idx straight into the pinned staging buffers; returns the active ones and their count."""
        hp, hh, hr = self.host
        _, _, _, info = self.main.x1_observe_idx(idx, out=(hp.numpy(), hh.numpy(), hr.numpy(), self.info))
        ok = info[:, 0].astype(bool)
        if not ok.all():                                     # rare: compact the rows of games that can act
            keep = np.flatnonzero(ok)
            for x in (hp.numpy(), hh.numpy(), hr.numpy()):
                x[:len(keep)] = x[keep]
            idx = idx[keep]
        return idx

    def forward(self, fwd, planes=None, heads=None, rem=None, n=None):
        """Policy logits and values of n positions (already in the staging buffers unless given);
        also returns the padded inputs on the GPU."""
        hp, hh, hr = self.host
        if planes is not None:
            n = len(rem)
            hp.numpy()[:n], hh.numpy()[:n], hr.numpy()[:n] = planes, heads, rem
        size = bucket(n)
        p, h, r = hp[:size].to(DEV, non_blocking=True), hh[:size].to(DEV, non_blocking=True), hr[:size].to(DEV, non_blocking=True)
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out = fwd(p, r, h)
        out = out[:n].float().cpu().numpy()
        return out[:, :24].reshape(n, 4, 6), out[:, 24], (p, h, r)

    def warm(self, fwd):
        """Spread the games over the whole game once (random number of side-turns by the policy)."""
        target = self.rng.integers(0, 1024, self.a.games)
        done = np.zeros(self.a.games, np.int64)
        mask = np.zeros(self.a.games, np.uint8)
        while (done < target).any():
            act = np.flatnonzero(done < target)
            p, h, r, info = self.main.x1_observe_idx(act)
            ok = info[:, 0].astype(bool)
            act, p, h, r = act[ok], p[ok], h[ok], r[ok]
            if not len(act):
                break
            logits, _, _ = self.forward(fwd, p, h, r)
            lg = np.zeros((self.a.games, 4, 6), np.float32)
            lg[act] = logits / self.a.temperature
            mask[:] = 0
            mask[act] = 1
            self.main.step_masked(mask, lg, self.rng.random((self.a.games, 4, 6), dtype=np.float32))
            done[act] += 1
            for g in np.flatnonzero(~self.main.status()[:, 0].astype(bool)):
                self.new_game(int(g))
        if self.a.railgun_metrics:
            self.railgun_previous[:] = self.main.railgun_stats_idx(self.railgun_indices)
            self.railgun_skip_partial[:] = self.main.status()[:, 1] == 1

    def search(self, fwd, si, slots, act, camp, sc, logits, pd, hd, rd):
        """One-ply search from the copied roots act[si]; queues (root inputs, masks, moves, weights)."""
        a, K, S = self.a, self.a.cands, len(si)
        n = self.cand.n
        cl = np.zeros((n, 4, 6), np.float32)
        cl[slots] = np.repeat(logits[si], K, axis=0)
        cmask = np.zeros(n, np.uint8)
        cmask[slots] = 1
        callowed, crec, _ = self.cand.step_masked(cmask, cl, self.rng.random((n, 4, 6), dtype=np.float32))
        callowed = callowed[slots].reshape(S, K, 4, 6).astype(bool)
        acts = crec[slots, :, 1].reshape(S, K, 4).copy()
        sign = np.repeat(np.where(camp[si] == 0, 1.0, -1.0), K)
        before = np.repeat(sc[si, 0] - sc[si, 1], K) * sign
        sc2 = self.cand.score_idx(slots)
        q = (sign * (sc2[:, 0] - sc2[:, 1]) - before) / 40.0
        live = np.flatnonzero(self.cand.status()[slots, 0].astype(bool))
        if len(live):
            cp, chh, cr, cinfo = self.cand.x1_observe_idx(slots[live])
            ok = cinfo[:, 0].astype(bool)
            live, cp, chh, cr, cinfo = live[ok], cp[ok], chh[ok], cr[ok], cinfo[ok]
            if len(live):
                _, cv, _ = self.forward(fwd, cp, chh, cr)
                same = np.where(cinfo[:, 1] == 0, 1.0, -1.0) == sign[live]
                q[live] += np.where(same, cv, -cv)
        q = q.reshape(S, K)
        key = ((acts.astype(np.int64) + 1) * (7 ** np.arange(4))).sum(-1)
        same = key[:, :, None] == key[:, None, :]
        cnt = same.sum(-1).astype(np.float64)
        first = ~np.tril(same, -1).any(-1)
        qm = np.where(first, q, -np.inf)
        w = np.where(first, cnt * np.exp((q - qm.max(1, keepdims=True)) / a.tau), 0.0)
        w /= w.sum(1, keepdims=True)
        d = w - np.where(first, cnt / K, 0.0)                # minus the sampling share: exactly 0 when all Q are equal
        self.sstat += [S, first.sum(), (np.argmax(w, 1) != np.argmax(np.where(first, cnt, -1), 1)).sum(),
                       40.0 * (qm.max(1) - np.where(first, q, np.inf).min(1)).sum(), 0.5 * np.abs(d).sum()]
        ti = torch.from_numpy(si).to(DEV)
        self.sq.append((pd.index_select(0, ti), hd.index_select(0, ti), rd.index_select(0, ti),
                        torch.from_numpy(callowed).to(DEV), torch.from_numpy(acts.astype(np.int64)).to(DEV),
                        torch.from_numpy(d.astype(np.float32)).to(DEV)))
        while sum(len(x[0]) for x in self.sq) > 2 * a.search_batch:   # no update for a while: drop the oldest
            self.sq.pop(0)

    def take_search(self, size):
        """The newest `size` queued searched positions as one batch (fixed size: cuDNN autotunes every new
        shape), or None while fewer are queued; older ones are dropped."""
        if sum(len(x[0]) for x in self.sq) < size:
            return None
        cols = [torch.cat(c)[-size:] for c in zip(*self.sq)]
        self.sq = []
        return cols

    def step(self, fwd, buf, clock):
        a, rng, G = self.a, self.rng, self.a.games
        self.end_games(buf)
        if a.owner_coef == 0 and self.steps % a.settle_every == 0:
            out = [[], [], [], []]
            for g in range(G):
                self.settle(g, out)
            self.flush(buf, out)
        clock.lap("finish")
        st = self.main.status()
        act = self.observe(np.flatnonzero(st[:, 0].astype(bool)))
        camp = st[act, 1]
        sc = self.main.score_idx(act)
        clock.lap("observe")
        logits, v, (pd, hd, rd) = self.forward(fwd, n=len(act))
        opp = self.pool_camp[act] == camp                    # turns played by the pool network
        if opp.any() and self.pool_net is not None:
            ti = torch.from_numpy(np.flatnonzero(opp)).to(DEV)
            with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                po = self.pool_net(pd.index_select(0, ti), rd.index_select(0, ti), hd.index_select(0, ti))
            logits[opp] = po[:, :24].float().cpu().numpy().reshape(-1, 4, 6)
        clock.lap("forward")
        pos = self.tlen[act]
        self.tm[act, pos] = camp
        lead = np.where(camp == 0, 1.0, -1.0) * (sc[:, 0] - sc[:, 1])
        if a.bank_shaping > 0:                               # potential-based: shaped lead, plain final lead
            lead = lead + bank_potential(self.host[0].numpy()[:len(act)], st[act, 2], a)
        if a.ray_shaping > 0:
            lead = lead + ray_potential(self.host[0].numpy()[:len(act)], a)
        self.tD[act, pos] = lead
        self.tv[act, pos] = v
        self.tturn[act, pos] = st[act, 2]
        self.tlen[act] += 1
        lg = np.zeros((G, 4, 6), np.float32)
        lg[act] = logits / a.temperature
        mask = np.zeros(G, np.uint8)
        mask[act] = 1
        si = None
        if self.cand is not None:                            # copy the roots before the game moves on
            own = np.flatnonzero(~opp)
            if len(own):
                si = rng.choice(own, min(self.roots, len(own)), replace=False)
                slots = np.arange(len(si) * a.cands)
                self.cand.copy_many(self.main, np.repeat(act[si], a.cands), slots)
        allowed, records, logps = self.main.step_masked(mask, lg, rng.random((G, 4, 6), dtype=np.float32))
        if a.railgun_metrics:
            stats = self.main.railgun_stats_idx(self.railgun_indices)
            delta = stats[:, 1:] - self.railgun_previous[:, 1:]
            complete = delta[:, 1] > 0
            keep = complete & ~self.railgun_skip_partial
            self.railgun_totals += delta[keep].sum(axis=0, dtype=np.int64)
            self.railgun_skip_partial[complete] = False
            self.railgun_previous[:] = stats
        clock.lap("step")
        if si is not None:
            self.search(fwd, si, slots, act, camp, sc, logits, pd, hd, rd)
        clock.lap("search")
        self.steps += 1
        if self.bank is not None and self.steps % 16 == 0:   # refresh a few bank positions from rounds 128-449
            cand = act[(st[act, 2] >= 128) & (st[act, 2] < 450)]
            if len(cand):
                src = rng.choice(cand, min(8, len(cand)), replace=False)
                dst = rng.choice(a.midgame_bank, len(src), replace=False) if self.bank_n >= a.midgame_bank else \
                    np.arange(self.bank_n, min(a.midgame_bank, self.bank_n + len(src)))
                src = src[:len(dst)]
                self.bank.copy_many(self.main, src, dst)
                self.bank_n = max(self.bank_n, int(dst.max()) + 1)
        take = np.flatnonzero((rng.random(len(act)) < a.sample_frac) & ~opp)
        if len(take):
            games = act[take]
            moves = records[games, :, 1]
            ti = torch.from_numpy(take).to(DEV)
            rows, ids = buf.add(pd.index_select(0, ti), hd.index_select(0, ti).to(torch.int16), rd.index_select(0, ti).to(torch.int16),
                           torch.from_numpy(allowed[games].astype(bool)).to(DEV),
                           torch.from_numpy(moves.astype(np.int8)).to(DEV),
                           torch.from_numpy((logps[games] * (moves >= 0)).sum(1).astype(np.float32)).to(DEV),
                           self.serial[games])
            if a.owner_coef > 0 and buf.overwritten:
                raise RuntimeError("terminal ownership samples overwritten; increase --buffer")
            for g, row, i, t in zip(games.tolist(), rows.tolist(), ids.tolist(), (pos[take]).tolist()):
                self.prow[g].append(row)
                self.pid[g].append(i)
                self.pat[g].append(t)
        clock.lap("store")


def hl_gauss(G, bins):
    """HL-Gauss target: a normal around G (sigma = 0.75 bin widths) integrated over each bin."""
    w = float(bins[1] - bins[0])
    edges = torch.cat([bins - w / 2, bins[-1:] + w / 2])
    cdf = torch.special.ndtr((edges[None, :] - G.clamp(float(edges[0]), float(edges[-1]))[:, None]) / (0.75 * w))
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True).clamp_min(1e-8)


def train_step(net, opt, buf, rows, a, warm, acc, srch=None, sacc=None):
    """One global update: local micro accumulation, global gradient mean, then clipping/Adam."""
    mu, sd = advantage_stats(buf.A[rows])
    opt.zero_grad(set_to_none=True)
    micro = a.micro if a.micro > 0 else len(rows)
    before = acc[[0, 11]].clone()
    controlled = world_size() > 1 and a.entropy_target > 0 and not warm
    played_entropy = torch.zeros(2, device=DEV) if controlled else None
    finite = torch.ones((), dtype=torch.int32, device=DEV)
    for s in range(0, len(rows), micro):
        ok = chunk_loss(net, buf, rows[s:s + micro], len(rows), mu, sd, a, warm, acc, played_entropy)
        finite.mul_(ok.to(torch.int32))
    if srch is not None and not warm:
        total = len(srch[0])
        for s in range(0, total, micro):
            p, h, r, m, act, w = (x[s:s + micro] for x in srch)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                logits = net(p, r.long(), h.long()).float()
            lp = F.log_softmax(logits[:, None].masked_fill(~m, -1e9), -1)
            moved = act >= 0
            joint = (lp.gather(-1, act.clamp_min(0)[..., None]).squeeze(-1) * moved).sum(-1)    # [n, K]
            loss = -(w * joint).sum(1).mean()
            finite.mul_(torch.isfinite(loss).to(torch.int32))
            (a.search_coef * loss * (len(p) / total)).backward()
            with torch.no_grad():   # loss, and the probability the target moves (half the L1 of w - share)
                sacc += torch.stack([torch.tensor(float(len(p)), device=DEV), loss.detach() * len(p), 0.5 * w.abs().sum(1).sum()])
    if world_size() > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite:
        raise RuntimeError("nonfinite loss")
    average_gradients(net)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=a.owner_coef > 0)
    opt.step()
    if a.entropy_target > 0 and not warm:   # integral control of the bonus weight on the played entropy
        if controlled:
            dist.all_reduce(played_entropy)
            n, h = played_entropy.tolist()  # actual acting-snake count and entropy sum, not mean-of-rank means
        else:
            n, h = (acc[[0, 11]] - before).tolist()  # preserve the original single-GPU controller
        a.entropy = min(0.05, max(-0.1, a.entropy + a.entropy_rate * (a.entropy_target - h / max(n, 1.0))))


def chunk_loss(net, buf, rows, total, mu, sd, a, warm, acc, played_entropy=None):
    cls = net.cfg.value_kind == "cls"
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        output = net(buf.planes[rows], buf.rem[rows], buf.heads[rows], with_value="dist" if cls else True, with_owner=a.owner_coef > 0)
    logits, v = output[:2]
    logits, v = logits.float(), v.float()
    owner_loss = F.cross_entropy(output[2].float(), buf.owner[rows].long()) if a.owner_coef > 0 else v.new_zeros(())
    if cls:
        z, v = v, (v.softmax(-1) * net.value_bins).sum(-1)
    al, act = buf.masks[rows], buf.acts[rows].long()
    G, A = buf.G[rows], buf.A[rows]
    lp = F.log_softmax(logits.masked_fill(~al, -1e9) / a.temperature, -1)   # the played (tempered) policy
    moved = act >= 0
    logp = (lp.gather(-1, act.clamp_min(0)[..., None]).squeeze(-1) * moved).sum(-1)
    ratio = torch.exp(logp - buf.logp[rows])
    An = (A - mu) / sd
    if a.clip_abs > 0:   # by amount: |pi - pi_old| <= clip_abs, i.e. ratio within 1 -/+ clip_abs / pi_old
        room = a.clip_abs / buf.logp[rows].exp()
        lo, up = 1 - room.clamp(max=a.clip), 1 + room.clamp(max=a.clip_abs_cap - 1)   # fall at most --clip, rise at most cap x
    else:
        hi = a.clip_high if a.clip_high > 0 else a.clip             # asymmetric "clip-higher" (DAPO): rarer moves can grow
        lo, up = torch.full_like(ratio, 1 - a.clip), torch.full_like(ratio, 1 + hi)
    pol = -torch.min(ratio * An, torch.maximum(torch.minimum(ratio, up), lo) * An).mean()
    if cls:
        val = a.value_coef * -(hl_gauss(G, net.value_bins) * z.log_softmax(-1)).sum(-1).mean()
    else:
        val = F.huber_loss(v, G, delta=a.huber_delta) if UTILITY == "diff" else F.mse_loss(v, G)   # diff: unbounded targets
    lq = (lp if a.temperature == 1 else F.log_softmax(logits.masked_fill(~al, -1e9), -1)).masked_fill(~al, 0)
    acting = al.any(-1)
    ent = (-(lq.exp() * lq).sum(-1) * acting).sum() / acting.sum().clamp_min(1)
    loss = val if warm else pol + val + a.owner_coef * owner_loss - a.entropy * ent
    finite = torch.isfinite(loss)
    if world_size() == 1 and not finite:
        raise RuntimeError("nonfinite loss")
    (loss * (len(rows) / total)).backward()
    with torch.no_grad():
        ent = ent.detach()
        lt = lp.masked_fill(~al, 0)
        h_played = (-(lt.exp() * lt).sum(-1) * acting).sum()
        ent_played = h_played / acting.sum().clamp_min(1)
        if played_entropy is not None:
            played_entropy += torch.stack([acting.sum(), h_played])
        n = float(len(rows))
        acc += torch.stack([torch.tensor(n, device=DEV), pol.detach() * n, val.detach() * n, ent * n,
                            (buf.logp[rows] - logp).mean() * n, ((ratio < lo) | (ratio > up)).float().mean() * n,
                            ((v - G) ** 2).sum(), G.sum(), (G ** 2).sum(), A.abs().sum(), owner_loss.detach() * n,
                            ent_played * n])
    return finite


def ev(n, se, s1, s2):
    var = s2 / n - (s1 / n) ** 2 if n else 0.0
    return round(1 - (se / n) / var, 4) if n and var > 0 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lib", required=True)
    p.add_argument("--referee", default=None, help="optional referee directory; built-in item generator is used when omitted")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, default=None, help="checkpoint to resume from; omit to initialize a fresh X1Net")
    p.add_argument("--width", type=int, default=128, help="channel width when --init is omitted")
    p.add_argument("--blocks", type=int, default=12, help="residual blocks when --init is omitted")
    p.add_argument("--pool-every", type=int, default=3, help="global pooling interval when --init is omitted")
    p.add_argument("--name", default="XA")
    p.add_argument("--games", type=int, default=1024, help="self-play games per rank")
    p.add_argument("--sample-frac", type=float, default=0.5, help="share of side-turns stored as training samples (random)")
    p.add_argument("--lam", type=float, default=0.98, help="per side-turn (0.98 ~ 25 rounds)")
    p.add_argument("--horizon", type=int, default=128, help="side-turns after a sample before it is finalized")
    p.add_argument("--window", type=int, default=0, help="future complete rounds of score-change return without bootstrapping; 0 = original terminal target")
    p.add_argument('--window-early', action='store_true', help='settle finite-window targets as soon as their future boundary is observed')
    p.add_argument("--settle-every", type=int, default=64, help="steps between finalization passes")
    p.add_argument("--clip", type=float, default=0.2, help="lower clip of the ratio (and upper unless --clip-high)")
    p.add_argument("--clip-high", type=float, default=0.3, help="upper clip of the ratio (DAPO clip-higher; 0 = same as --clip)")
    p.add_argument("--clip-abs", type=float, default=0.0, help="clip by amount instead of ratio: the joint probability of the "
                   "played moves may rise or fall by at most this much per sample (0 = ratio clip)")
    p.add_argument("--clip-abs-cap", type=float, default=4.0, help="with --clip-abs: largest ratio a rare move may reach")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--minibatch", type=int, default=16384, help="global samples per update; must be divisible by WORLD_SIZE")
    p.add_argument("--epochs", type=int, default=1, help="passes over each minibatch (PPO reuse; the ratio clip bounds the drift)")
    p.add_argument("--huber-delta", type=float, default=1.0, help="value loss: quadratic up to this error in U (1 U = 40 points), "
                   "linear beyond; larger keeps rare big swings (a large enclosure) in the value target")
    p.add_argument("--value-kind", choices=("cell1", "cls"), default="cell1",
                   help="cls: value head over bins with an HL-Gauss cross-entropy (a new head starts with --warmup)")
    p.add_argument("--value-coef", type=float, default=1.0, help="weight of the value loss (cls: cross-entropy)")
    p.add_argument("--owner-coef", type=float, default=0.0, help="terminal cell ownership loss weight (requires cls value; waits for complete games)")
    p.add_argument("--seed-buffer", type=int, default=0, help="keep the map seeds of the N self-play games with the largest "
                   "|final lead| (0 = off); --seed-replay of new games replay one of them")
    p.add_argument("--seed-replay", type=float, default=0.5)
    p.add_argument("--seed-max-replays", type=int, default=20, help="a seed leaves the buffer after this many replays")
    p.add_argument("--pool-frac", type=float, default=0.0, help="share of games with one side played by an older checkpoint")
    p.add_argument("--pool-last", type=int, default=30, help="pool = newest N XA checkpoints (this run and the one resumed from)")
    p.add_argument("--pool-refresh", type=float, default=5.0, help="minutes between loading another pool checkpoint")
    p.add_argument("--pool-fixed", type=Path, help="with --pool-frac: always this frozen opponent instead of recent checkpoints")
    p.add_argument("--midgame-frac", type=float, default=0.0, help="share of new games started from a stored mid/late-game position")
    p.add_argument("--midgame-bank", type=int, default=256, help="stored positions for --midgame-frac")
    p.add_argument("--entropy", type=float, default=0.005, help="weight of the per-snake policy entropy bonus (0 = off)")
    p.add_argument("--temperature", type=float, default=1.0, help="self-play samples softmax(logits / T); PPO trains that "
                   "played policy, the entropy bonus stays on the untempered one (argmax and saved weights unchanged)")
    p.add_argument("--entropy-target", type=float, default=0.0, help="hold the played per-snake entropy here by moving the "
                   "--entropy weight after every update (may turn negative; 0 = fixed weight)")
    p.add_argument("--entropy-rate", type=float, default=0.005, help="weight change per update per unit of entropy error")
    p.add_argument("--utility", choices=("diff", "win"), default="diff")
    p.add_argument("--warmup", type=int, default=300, help="first updates: value head only, everything else frozen")
    p.add_argument("--buffer", type=int, default=400000, help="buffer capacity per rank")
    p.add_argument("--log-every", type=float, default=30.0)
    p.add_argument("--railgun-metrics", action="store_true", help="monitor walls removed per complete round (requires the new engine API)")
    p.add_argument("--save-every", type=float, default=5.0, help="minutes")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--deadline-epoch", type=int, default=None, help="UTC epoch cutoff; reserve the last 3 seconds to synchronize and persist the final checkpoint")
    p.add_argument("--bank-shaping", type=float, default=0.0, help="points per unit of pending growth (potential shaping; 0 = off)")
    p.add_argument("--bank-cap", type=int, default=3, help="largest counted pending growth per side")
    p.add_argument("--bank-w-full", type=int, default=64, help="full shaping weight up to this round")
    p.add_argument("--bank-w-zero", type=int, default=128, help="shaping weight reaches 0 at this round")
    p.add_argument("--ray-shaping", type=float, default=0.0, help="points per held railgun, own minus enemy (potential shaping; 0 = off)")
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--search-frac", type=float, default=0.0, help="share of side-turns that also search one ply (0 = off)")
    p.add_argument("--cands", type=int, default=8, help="policy samples per searched side-turn")
    p.add_argument("--tau", type=float, default=0.1, help="search temperature in U (1 U = 40 points)")
    p.add_argument("--search-coef", type=float, default=1.0, help="weight of the search policy loss")
    p.add_argument("--search-batch", type=int, default=2048, help="searched positions trained per update (newest; fixed size)")
    p.add_argument("--micro", type=int, default=0, help="local microbatch size; may differ per rank (0 = whole local batch)")
    p.add_argument("--channels-last", action="store_true", help="NHWC convolutions (faster for wide nets)")
    a = p.parse_args()
    if a.owner_coef < 0 or (a.owner_coef > 0 and a.value_kind != "cls"):
        p.error("--owner-coef must be nonnegative and requires --value-kind cls")
    if a.temperature <= 0:
        p.error("--temperature must be positive")
    if (a.bank_shaping or a.ray_shaping) and a.window:
        p.error('--bank-shaping / --ray-shaping shape the lead of the terminal target; not with --window')
    if a.window and (a.owner_coef > 0 or a.utility != 'diff'):
        p.error('finite window requires diff utility and no terminal ownership head loss')
    if a.window_early and not a.window:
        p.error('--window-early requires a positive window')
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if a.minibatch < 2 or a.minibatch % size:
        p.error("--minibatch 必须至少为 2 且能被 WORLD_SIZE 整除")
    if a.buffer < a.minibatch // size or a.epochs < 1 or a.micro < 0 or a.window < 0:
        p.error("buffer 必须容纳本地 batch；epochs >= 1，micro/window >= 0")
    if size > 1 and (DEV != "cuda" or not dist.is_nccl_available()):
        p.error("多 rank 训练需要 CUDA/NCCL；CPU gloo 仅用于单测")
    if DEV == "cuda" and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if size > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()),
                                timeout=timedelta(minutes=30))
    try:
        run(a)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(a):
    global UTILITY
    UTILITY = a.utility
    local_batch = a.minibatch // world_size()
    search_enabled = getattr(a, "search_frac", 0.0) > 0

    def prepare_output():
        a.out.mkdir(parents=True, exist_ok=True)
        if world_size() > 1 and ((a.out / "meta.json").exists() or (a.out / "train.jsonl").exists()
                                 or any(a.out.glob("*.pt")) or any(a.out.glob("*.tmp"))):
            raise FileExistsError("分布式训练必须使用新输出目录，不能覆盖或接续现有运行目录")

    rank0_call(prepare_output)
    torch.manual_seed(a.seed)
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85)
    torch.backends.cudnn.benchmark = True
    if a.init is not None:
        net, state = all_rank_call(lambda: x1_net.load(a.init, DEV, value=a.value_kind, owner=a.owner_coef > 0))
    else:
        cfg = x1_net.X1Config(width=a.width, blocks=a.blocks, pool_every=a.pool_every,
                              value=True, value_kind=a.value_kind, owner=a.owner_coef > 0)
        net = x1_net.X1Net(cfg).to(DEV)
        state = {"config": x1_net.asdict(cfg), "meta": {}}
    state = sync_start(net, state, a)
    if a.channels_last and DEV == "cuda":
        net.channels_last()
    resumed = (state.get("meta", {}).get("stage") == "xa" and state["config"].get("value_kind") == a.value_kind
               and bool(state["config"].get("owner")) == net.cfg.owner
               and int(state.get('meta', {}).get('args', {}).get('window', 0)) == a.window)
    head = [q for k, q in net.named_parameters() if k.startswith("value_cell")]
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    opt_head = torch.optim.Adam(head, lr=a.lr * 3)
    if resumed and state.get("optimizer"):
        opt.load_state_dict(state["optimizer"])
        for g in opt.param_groups:  # the saved state carries the old lr; --lr must win on resume
            g["lr"] = a.lr
    warm_left = 0 if resumed else a.warmup
    if resumed and a.entropy_target > 0 and "entropy_coef" in state.get("meta", {}):
        a.entropy = state["meta"]["entropy_coef"]
    meta = None

    def write_meta():
        nonlocal meta
        meta = {"stage": "xa", "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                "params": sum(q.numel() for q in net.parameters()),
                "init": str(a.init) if a.init else None,
                "init_sha256": hashlib.sha256(a.init.read_bytes()).hexdigest() if a.init else None,
                "utility": "D/40" if a.utility == "diff" else "tanh(D/20) + 0.2 tanh(D/100)"}
        if world_size() > 1:
            meta["distributed"] = {"world_size": world_size(), "backend": str(dist.get_backend()),
                                   "local_minibatch": local_batch, "seed_rule": "seed + rank",
                                   "rollout_details_rank": 0}
        with open(a.out / "meta.json", "x" if world_size() > 1 else "w", encoding="utf-8") as file:
            file.write(json.dumps(meta, indent=2) + "\n")
        if a.window:
            print(f'价值目标：未来 {a.window} 个完整回合的分差变化，无窗口末端自举。', flush=True)

    rank0_call(write_meta)
    rank_seed = a.seed + (dist.get_rank() if dist.is_initialized() else 0)
    if world_size() > 1:
        torch.manual_seed(rank_seed)
    both = x1_net.Both(net)
    fwd = GraphForward(both) if a.graph and DEV == "cuda" else both
    play = all_rank_call(lambda: SelfPlay(a, rank_seed))
    if a.pool_frac > 0:
        play.load_pool()
    last_pool = time.time() if primary() else 0.0
    buf = Buffer(a.buffer, owner=a.owner_coef > 0)
    log = rank0_call(lambda: open(a.out / "train.jsonl", "a", encoding="utf-8"))
    saved = 0
    if primary():
        saved = sum(1 for q in a.out.glob(a.name + "-*.pt"))
        if a.name in ('Y', 'Z'):
            saved = max((int(q.stem.rsplit('-', 1)[1]) for q in a.out.glob(a.name + '-*.pt')
                         if re.fullmatch(re.escape(a.name) + r'-\d+', q.stem)), default=0)
        if a.name == 'Z':
            saved = max(saved, int(state.get('meta', {}).get('checkpoint_number', 0)))
    all_rank_call(lambda: play.warm(fwd))
    if world_size() > 1:
        dist.barrier()
    started = last_log = last_save = time.time() if primary() else 0.0
    initial_minutes = state.get('meta', {}).get('minutes', 0) if resumed and a.name in ('Y', 'Z') else 0
    it, updates, games_total, samples, updates_at_log = 0, 0, 0, 0, 0
    if resumed and a.name in ('Y', 'Z'):
        it = state["meta"].get("iteration", 0)
        updates = updates_at_log = state["meta"].get("updates", 0)
    clock = Clock()
    acc = torch.zeros(12, device=DEV)
    sacc = torch.zeros(3, device=DEV)
    frozen = [q for q in net.parameters() if all(q is not h for h in head)]
    for q in frozen:
        q.requires_grad_(warm_left == 0)
    control = sync_actions(a, started, last_log, last_save, last_pool)
    while not control[1]:
        play.step(fwd, buf, clock)
        for _ in range(available_batches(buf, local_batch)):
            rows = buf.take(local_batch)
            if world_size() == 1 and not len(rows):
                continue
            warm = warm_left > 0
            srch = play.take_search(a.search_batch) if search_enabled and not warm else None
            for e in range(1 if warm else a.epochs):
                train_step(net, opt_head if warm else opt, buf, rows, a, warm, acc, srch if e == 0 else None, sacc)
                updates += 1
            samples += len(rows) * world_size()
            if warm:
                warm_left -= 1
                if warm_left == 0:
                    for q in frozen:
                        q.requires_grad_(True)
        clock.lap("update")
        control = sync_actions(a, started, last_log, last_save, last_pool)
        now = control[0]
        if control[4]:
            last_pool = now
            play.load_pool()
        if not control[2]:
            continue
        it += 1
        span = now - last_log
        last_log = now
        x, mon, counts, stage_s, peak = log_metrics(play, buf, clock, acc)
        n = x[0]
        games_total += int(counts[0])
        synchronized_checksum = verify_parameter_sync(net) if control[3] else None
        if control[3]:
            last_save = now
            saved += 1
        def write_entry():
            entry = {"iter": it, "minutes": round(initial_minutes + (now - started) / 60, 2), "iter_s": round(span, 1),
                     "updated_at": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now)),
                     "window_N": a.window, "window_early": a.window_early, "world_size": world_size(), "rays": net.cfg.rays,
                     "architecture": {'name': net.cfg.architecture if net.cfg.arch == 'cnn' else net.cfg.arch,
                                      'width': net.cfg.width, 'blocks': net.cfg.blocks},
                     "value_target": f'future {a.window} rounds score change' if a.window else 'terminal score change',
                     "mode": "warmup" if warm_left > 0 else "actor-critic",
                     "samples": samples, "samples_per_s": round(samples / span), "steps_per_s": round(play.steps / span, 1),
                     "round_s": round(1024 / max(1e-9, play.steps / span), 1),
                     "updates": updates, "updates_per_s": round((updates - updates_at_log) / span, 2),
                     "games_finished": int(counts[0]), "games_total": games_total,
                     "mean_scores": [round(counts[1] / counts[0], 1), round(counts[2] / counts[0], 1)] if counts[0] else None,
                     "stage_s": {k: round(v, 2) for k, v in stage_s.items()},
                     "policy_loss": round(x[1] / n, 4) if n else None, "value_mse": round(x[2] / n, 5) if n else None,
                     "ent": round(x[3] / n, 4) if n else None, "ent_played": round(x[11] / n, 4) if n else None,
                     "entropy_coef": round(a.entropy, 5), "approx_kl": round(x[4] / n, 5) if n else None,
                     "clip": round(x[5] / n, 4) if n else None,
                     "value_ev": ev(n, x[6], x[7], x[8]),
                     "pool": play.pool_name or None, "pool_games": int(counts[3]),
                     "pool_lead": round(counts[4] / counts[3], 1) if counts[3] else None, "midgame_bank": play.bank_n,
                     "seed_buffer": {"n": len(play.seeds), "mean": round(float(np.mean([e[0] for e in play.seeds.values()])), 1),
                                     "min": min(e[0] for e in play.seeds.values()), "max": max(e[0] for e in play.seeds.values()),
                                     "replays": round(float(np.mean([e[1] for e in play.seeds.values()])), 2), "evicted": play.seed_evicted,
                                     "fresh_lead": round(float(np.mean(play.seed_res[0])), 1) if play.seed_res[0] else None,
                                     "replay_lead": round(float(np.mean(play.seed_res[1])), 1) if play.seed_res[1] else None,
                                     "replay_games": len(play.seed_res[1])} if play.seeds else None,
                     "final_ev": ev(*mon[3]) if not a.window else None,
                     "final_ev_phase": [ev(*mon[k]) for k in range(3)] if not a.window else None,
                     "window_ev": ev(*mon[3]) if a.window else None,
                     "window_ev_phase": [ev(*mon[k]) for k in range(3)] if a.window else None,
                     "adv_abs": round(x[9] / n, 4) if n else None,
                     "owner_ce": round(x[10] / n, 5) if n and a.owner_coef > 0 else None,
                     "buffer_ready": int(counts[5]), "buffer_overwritten": int(counts[6]),
                     "cuda_peak_mib": round(peak / 2 ** 20)}
            if search_enabled:
                entry["search"] = {
                    "roots": int(play.sstat[0]), "distinct": round(play.sstat[1] / max(1, play.sstat[0]), 2),
                    "changed": round(play.sstat[2] / max(1, play.sstat[0]), 3),
                    "q_spread_points": round(play.sstat[3] / max(1, play.sstat[0]), 2),
                    "moved": round(play.sstat[4] / max(1, play.sstat[0]), 4),
                    "trained": int(sacc[0].item()), "loss": round(sacc[1].item() / max(1.0, sacc[0].item()), 5)}
            if a.railgun_metrics:
                entry["railgun_walls_removed"] = int(counts[7])
                entry["railgun_full_rounds"] = int(counts[8])
                entry["railgun_walls_per_round"] = counts[7] / counts[8] if counts[8] else None
            if world_size() > 1:
                entry["rollout_details_rank"] = 0  # pool name, midgame bank and seed-bank details are local
            if control[3]:
                path = a.out / f"{a.name}-{saved}.pt"
                torch.save(x1_net.checkpoint(net, meta={**meta, "iteration": it, "minutes": entry["minutes"], "updates": updates,
                                                        "entropy_coef": a.entropy,
                                                        "synchronized_parameters_sha256": synchronized_checksum,
                                                        "checkpoint_number": saved},
                                             optimizer=opt.state_dict()), path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                entry["saved"] = path.stem
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)

        rank0_call(write_entry)
        play.seed_res = [[], []]
        play.finished, play.pool_res, samples, play.steps, updates_at_log = [], [], 0, 0, updates
        play.mon[:] = 0
        play.railgun_totals[:] = 0
        if search_enabled:
            play.sstat[:] = 0
        sacc.zero_()
        clock = Clock()
        acc.zero_()
    synchronized_checksum = verify_parameter_sync(net)
    def save_final():
        path = a.out / f'{a.name}-{saved + 1}.pt'
        torch.save(x1_net.checkpoint(net, meta={**meta, 'iteration': it, 'updates': updates,
                                              'minutes': initial_minutes + (time.time() - started) / 60,
                                              'entropy_coef': a.entropy,
                                              'synchronized_parameters_sha256': synchronized_checksum,
                                              'checkpoint_number': saved + 1, 'terminal': True},
                                     optimizer=opt.state_dict()), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    rank0_call(save_final)
    rank0_call(log.close if log is not None else lambda: None)


if __name__ == "__main__":
    main()
