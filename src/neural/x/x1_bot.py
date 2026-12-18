#!/usr/bin/env python3
"""X1 net as a bot on the official binary protocol (stdin/stdout), pure policy, no search.

Protocol (same as src/engine/bot.cpp): the judge sends length, width (1 byte each), max_round
(2 bytes), our player index (1 byte), then 0x10, the item count (2 bytes) and per item x, y, type
(1 byte each), time, param (2 bytes each). After that every operation of either player is echoed
to both bots as one byte (codes 1-6); when one of our snakes is to act we send a 5-byte message
(4-byte big-endian length 1, then the code) and receive its echo like every other operation.

The game is tracked with the project's engine (identical to the referee, step by step). At the
start of each of our side-turns the net runs once (C++ x1_encode -> X1Net);
each of our snakes then takes the most likely move among the moves legal at the moment it acts
(safe moves when any exist), i.e. the same execution rule as training, greedy instead of sampled.

--search K (XS checkpoints with a value head): at the start of each of our side-turns the same
one-ply search as training (src/neural/x/xs_train.py) runs in K copies of the game: the policy
samples K joint actions, the value head scores the positions they lead to, and the side-turn plays
the distinct candidate with the highest count x exp(Q / tau) (deterministic, no sampling at test).
Q is the win probability of our side for value_kind "cell" checkpoints (tau default 0.05), else
tanh of the expected final difference / 40 (tau default 0.15).

  x1_bot.py --ckpt X1-3.pt --lib snakego-x1.dll
  x1_bot.py --ckpt XS-12.pt --lib snakego-x1b.dll --search 8

Deploy options for --mcts-time (all off by default, the default bot is unchanged):
--mcts-reuse keeps the search tree from one side-turn to the next (x1_mcts.MCTS.sync); --mcts-ponder also
searches while the opponent is to move, one batch between non-blocking stdin polls, and then counts our
side-turn's budget from the arrival of the opponent's last operation (conservatively: the start of the batch
during which it arrived). --mcts-first-deadline D ends camp 0's first search D seconds after this process
started (the referee starts the 3 s first-turn clock right after starting both bots).
"""
import argparse
import os
import select
import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x1_engine import X1Batch  # noqa: E402
# torch and x1_net are imported in main() unless --cpp-net is given (the C++ forward needs neither)

FLIP = (0, 3, 4, 1, 2, 5, 6)   # camp 1 sees the board rotated 180 degrees
T_IMPORT = perf_counter()


def process_age():
    """Seconds since this process started (Linux /proc start time; elsewhere since this module was loaded)."""
    try:
        with open("/proc/self/stat") as f:
            start = int(f.read().rsplit(")", 1)[1].split()[19])
        return time.clock_gettime(time.CLOCK_BOOTTIME) - start / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, AttributeError, IndexError):
        return perf_counter() - T_IMPORT


class Reader:
    """stdin through os.read on the raw descriptor, so select() sees exactly what is still unread (--mcts-ponder)."""

    def __init__(self, fd):
        self.fd, self.buf, self.pos = fd, b"", 0

    def ready(self):
        return self.pos < len(self.buf) or bool(select.select([self.fd], [], [], 0)[0])

    def byte(self):
        if self.pos >= len(self.buf):
            self.buf, self.pos = os.read(self.fd, 65536), 0
            if not self.buf:
                raise EOFError
        self.pos += 1
        return self.buf[self.pos - 1]

    def drain(self):
        while os.read(self.fd, 65536):
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--search", type=int, default=0, help="candidates of the one-ply search (0 = pure policy)")
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--search-time", type=float, default=0, help="sample and evaluate candidates until this wall-clock budget (seconds)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--per-snake", action="store_true")
    p.add_argument("--mcts-time", type=float, default=0, help="PUCT tree search over side-turns for this many seconds (x1_mcts.py)")
    p.add_argument("--mcts-branch", type=int, default=8)
    p.add_argument("--mcts-batch", type=int, default=8)
    p.add_argument("--mcts-root-branch", type=int, default=0, help="joint actions sampled at the root (0 = --mcts-branch)")
    p.add_argument("--mcts-root-temp", type=float, default=1.0)
    p.add_argument("--mcts-q-scale", type=float, default=40.0, help="MCTS Q = tanh((diff + 40 * value) / this)")
    p.add_argument("--mcts-reuse", action="store_true", help="keep the search tree between side-turns")
    p.add_argument("--mcts-ponder", action="store_true", help="also search during the opponent's side-turns (implies --mcts-reuse)")
    p.add_argument("--mcts-ponder-branch", type=int, default=0, help="opponent replies sampled at a pondering root (0 = as expanded)")
    p.add_argument("--mcts-ponder-wide", action="store_true", help="while pondering, expand our next side-turn's candidate roots like a fresh root")
    p.add_argument("--mcts-slots", type=int, default=2048, help="game slots in the search pool")
    p.add_argument("--mcts-lazy-pool", action="store_true", help="do not reset every pool slot at start-up")
    p.add_argument("--mcts-first-deadline", type=float, default=0, help="camp 0's first search ends this many seconds after process start (0 = off)")
    p.add_argument("--cpp-net", help="weights from x1_cpp_export.py: C++ forward pass in --lib (a libx1d.so build), no torch; MCTS or pure policy only")
    p.add_argument("--cpp-quant", help="with --cpp-net: clip values from x1_cpp_calib.py, int8 (VNNI) convolutions")
    p.add_argument("--cpuct", type=float, default=1.5)
    p.add_argument("--log", action="store_true", help="per side-turn search stats on stderr")
    a = p.parse_args()
    if a.search_time < 0 or a.search < 0 or a.threads < 1 or (a.search_time and a.search):
        p.error("use either --search or --search-time with nonnegative budgets and positive threads")
    if a.cpp_net and (a.search or a.search_time):
        p.error("--cpp-net supports --mcts-time or the pure policy only")
    rng = np.random.default_rng(a.seed)
    cnet = None
    if a.cpp_net:
        from x1_cppnet import CppNet
        try:
            cnet = CppNet(a.lib, a.cpp_net, a.threads, quant=a.cpp_quant)
            if a.cpp_quant and not cnet.quant:
                print("int8 convolutions unavailable, using float32", file=sys.stderr, flush=True)
        except RuntimeError as e:          # no AVX-512 or unreadable weights: fall back to torch with --ckpt
            print(f"{e}; falling back to torch", file=sys.stderr, flush=True)
    if cnet is not None:
        net = None
    else:
        import torch
        import x1_net
        if a.cpp_net:
            torch.backends.mkldnn.enabled = False     # the entry point skipped this for the C++ path
        torch.set_num_threads(a.threads)
        net, _ = x1_net.load(a.ckpt, "cpu")
        net.eval()
    ponder = bool(a.mcts_time and a.mcts_ponder)
    reuse = bool(a.mcts_time and (a.mcts_reuse or a.mcts_ponder))
    reader = Reader(sys.stdin.fileno()) if ponder else None
    stdin, stdout = (None if ponder else sys.stdin.buffer), sys.stdout.buffer

    def byte():
        if reader is not None:
            return reader.byte()
        b = stdin.read(1)
        if not b:
            raise EOFError
        return b[0]

    def short():
        hi, lo = byte(), byte()
        v = (hi << 8) | lo
        return v - 65536 if v >= 32768 else v

    byte(); byte(); short()
    me = byte()
    if byte() != 0x10:
        raise SystemExit("bad item header")
    items = []
    for _ in range(short()):
        x, y, kind = byte(), byte(), byte()
        time, param = short(), short()
        items.append((x, y, time, kind, param))
    game = X1Batch(1, a.lib)
    item_arr = np.array(items, dtype=np.int16).reshape(-1, 5)
    game.reset(0, item_arr)
    cand = None
    cell = net is not None and net.cfg.value and net.cfg.value_kind == "cell"
    tau = a.tau if a.tau is not None else (0.05 if cell else 0.15)
    if a.search or a.search_time:
        if not net.cfg.value:
            raise SystemExit("search needs a checkpoint with a value head")
        cand = X1Batch(a.search or 16, a.lib)
        for j in range(a.search or 16):
            cand.reset(j, item_arr)
    mcts = None
    if a.mcts_time:
        if (net is not None and not net.cfg.value) or a.search or a.search_time:
            raise SystemExit("--mcts-time needs a value head and excludes --search/--search-time")
        from x1_mcts import MCTS
        mcts = MCTS(net, a.lib, item_arr, rng, slots=a.mcts_slots, branch=a.mcts_branch, batch=a.mcts_batch, cpuct=a.cpuct,
                    root_branch=a.mcts_root_branch, root_temp=a.mcts_root_temp, q_scale=a.mcts_q_scale,
                    reuse=reuse, ponder_branch=a.mcts_ponder_branch, lazy_pool=a.mcts_lazy_pool, cnet=cnet,
                    ponder_wide=a.mcts_ponder_wide)
    turn_key, logits, plan = None, None, None
    ponder_key, can_ponder, t_turn = None, False, None
    t_arr = perf_counter() - process_age()           # --log only: when our side-turn's clock started (first: process start)

    def forward():
        planes, heads, rem, _ = game.x1_observe()
        if cnet is not None:
            return cnet.forward(planes, rem, heads)[0][0]
        with torch.no_grad():
            return net(torch.from_numpy(planes.copy()), torch.from_numpy(rem.copy()), torch.from_numpy(heads.copy()))[0].numpy()

    def search(logits):
        K = a.search or 16
        deadline = perf_counter() + a.search_time
        uniq, elapsed = {}, 0.0
        while True:
            started = perf_counter()
            cand.copy_many(game, np.zeros(K, np.int32), np.arange(K))
            sign = 1.0 if me == 0 else -1.0
            _, records, _ = cand.step_masked(np.ones(K, np.uint8), np.repeat(logits[None], K, 0),
                                             rng.random((K, 4, 6), dtype=np.float32))
            acts = records[:, :, 1].copy()
            sc = cand.score_idx(np.arange(K))
            diff = sign * (sc[:, 0] - sc[:, 1])
            rest = np.zeros(K)
            live = np.flatnonzero(cand.status()[:, 0].astype(bool))
            if len(live):
                cp, chh, cr, cinfo = cand.x1_observe_idx(live)
                with torch.no_grad():
                    _, v = net(torch.from_numpy(cp), torch.from_numpy(cr), torch.from_numpy(chh), with_value=True)
                v = v.double().numpy()
                if cell:
                    mu_c, sig_c = v[:, 0], v[:, 1]
                else:
                    rest[live] = 40.0 * v * np.where(cinfo[:, 1] == 0, 1.0, -1.0) * sign
            q = np.tanh((diff + rest) / 40.0)
            if cell:
                q = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
                if len(live):
                    mover = np.where(cinfo[:, 1] == 0, 1.0, -1.0)
                    d_mover = mover * (sc[live, 0] - sc[live, 1]) / 40.0
                    p_mover = torch.special.ndtr(torch.from_numpy((d_mover + mu_c) / sig_c)).numpy()
                    q[live] = np.where(mover == sign, p_mover, 1.0 - p_mover)
            for j in range(K):
                key = tuple(acts[j])
                if key in uniq:
                    uniq[key][0] += 1
                else:
                    uniq[key] = [1, float(q[j])]
            elapsed = max(elapsed, perf_counter() - started)
            if not a.search_time or perf_counter() + 1.5 * elapsed >= deadline:
                break
        return np.array(max(uniq, key=lambda key: np.log(uniq[key][0]) + uniq[key][1] / tau))
    try:
        while True:
            _, legal, safe, info = game.observe()
            if not info[0, 0]:
                break                      # game over (or no snake to act): wait for the judge to close
            camp, turn, acting = int(info[0, 1]), int(info[0, 2]), int(info[0, 3])
            if camp != me:
                if ponder:
                    if ponder_key != (turn, camp):         # the opponent's side-turn begins: search from its position
                        ponder_key = (turn, camp)
                        can_ponder = mcts.start_ponder(game) is not None
                    t_turn = None
                    while can_ponder and not reader.ready():
                        t_poll = perf_counter()
                        can_ponder = mcts.ponder()
                        t_turn = t_poll                    # an operation seen at the next poll came after t_poll
                    if t_turn is not None and not reader.ready():
                        t_turn = None                      # stopped before it came: the blocking read times it
                    code = byte()
                    t_turn = perf_counter() if t_turn is None else t_turn
                    t_arr = t_turn
                    game.step_code(0, code)
                    continue
                game.step_code(0, byte())  # opponent's operation
                if a.log:
                    t_arr = perf_counter()
                continue
            if a.per_snake or turn_key != (turn, camp):
                game.joint_observe()                         # fills game.ids (action order)
                if not reuse:
                    logits = forward()
                slots = list(game.ids[0])
                turn_key = (turn, camp)
                plan = search(logits) if cand is not None else None
                if mcts is not None:
                    budget = a.mcts_time
                    if a.mcts_first_deadline and me == 0 and turn == 1:
                        budget = min(budget, a.mcts_first_deadline - process_age())
                    # without pondering keep the two-argument call (entry points may wrap MCTS.run(game, budget))
                    plan = (mcts.run(game, budget, t_turn) if ponder else mcts.run(game, budget)) if budget > 0 else None
                    t_turn = None                          # a side-turn with no opponent operation before it starts now
                    if reuse:
                        logits = mcts.root.logits if plan is not None else forward()
                    if a.log:
                        print("turn", turn, mcts.stats, file=sys.stderr, flush=True)
            slot = slots.index(acting) if acting in slots[:4] else 0
            allowed = safe[0].astype(bool) if safe[0].any() else legal[0].astype(bool)
            action = int(np.where(allowed, logits[slot], -np.inf).argmax())
            if plan is not None and acting in slots[:4] and plan[slot] >= 0 and allowed[plan[slot]]:
                action = int(plan[slot])
            code = action + 1 if camp == 0 else FLIP[action + 1]
            stdout.write(bytes((0, 0, 0, 1, code)))
            stdout.flush()
            if a.log:                      # wall time of the side-turn so far (the last op of a turn is what the judge times)
                print("wall", turn, f"{perf_counter() - t_arr:.4f}", file=sys.stderr, flush=True)
            game.step_code(0, byte())      # our own operation comes back as an echo
    except EOFError:
        return
    if reader is not None:
        reader.drain()
        return
    while stdin.read(1):                   # keep reading until the judge closes the pipe
        pass


if __name__ == "__main__":
    main()
