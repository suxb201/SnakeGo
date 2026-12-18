"""ctypes wrapper around the C++ batch engine (src/engine/batch.cpp).

    from sg import Batch, official_items
    b = Batch(1024, lib_path)
    b.reset(i, official_items(seed, referee_dir))
    x, legal, safe, info = b.observe()
    b.step(actions)            # frame indices 0..5, -1 = skip
    scores = b.result()        # [n, 3]: score0, score1, forfeit camp
"""

import ctypes
import random
import sys
import time
from pathlib import Path

import numpy as np

CHANNELS = 22


_SPAWN_BANDS = (
    (1, 20, 0.25, (6, 6, 9, 9), (5, 0, 1)),
    (21, 40, 0.25, (5, 5, 10, 10), (5, 0, 1)),
    (41, 60, 0.25, (4, 4, 11, 11), (5, 0, 1)),
    (61, 64, 0.25, (3, 3, 12, 12), (5, 0, 1)),
    (65, 80, 0.25, (3, 3, 12, 12), (5, 0, 2)),
    (81, 100, 0.25, (2, 2, 13, 13), (5, 0, 2)),
    (101, 120, 0.25, (1, 1, 14, 14), (5, 0, 2)),
    (121, 384, 0.25, (0, 0, 15, 15), (5, 0, 2)),
    (385, 512, 0.25, (0, 0, 15, 15), (4, 0, 3)),
)
_ITEM_EXPIRE_TIME = 16


def official_items(seed, referee=None, max_round=512):
    """Item list exactly matching standard SnakeGo item generation for `seed`."""
    if referee:
        referee = str(referee)
        if referee not in sys.path:
            sys.path.insert(0, referee)
        from logic.spawn import GameConfig, Item, generate_items
        config = GameConfig()
        config.max_round = max_round
        config.random_seed = seed
        Item.item_num = 0
        state = random.getstate()
        items = generate_items(config)
        random.setstate(state)
        return np.array([[it.x, it.y, it.time, it.type, it.param] for it in items], dtype=np.int16).reshape(-1, 5)

    state = random.getstate()
    try:
        random.seed(seed)
        out = []
        item_map = [[-1024] * 16 for _ in range(16)]
        current_round = 1
        for start_r, end_r, mean, area, weight in _SPAWN_BANDS:
            while start_r <= current_round <= min(end_r, max_round):
                if random.uniform(0, 1) <= mean:
                    x1, y1, x2, y2 = area
                    x, y = random.randint(x1, x2), random.randint(y1, y2)
                    while item_map[x][y] + _ITEM_EXPIRE_TIME >= current_round:
                        x, y = random.randint(x1, x2), random.randint(y1, y2)
                    item_map[x][y] = current_round
                    t = random.randint(0, sum(weight) - 1)
                    if t < weight[0] + weight[1]:
                        out.append((x, y, current_round, 0, random.randint(1, 5)))
                    else:
                        out.append((x, y, current_round, 2, max_round))
                current_round += 1
        return np.array(out, dtype=np.int16).reshape(-1, 5)
    finally:
        random.setstate(state)


class Batch:
    def __init__(self, n, lib):
        self.n = n
        self.lib = ctypes.CDLL(str(lib))
        L = self.lib
        L.sg_new.restype = ctypes.c_void_p
        L.sg_new.argtypes = [ctypes.c_int]
        L.sg_free.argtypes = [ctypes.c_void_p]
        L.sg_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        L.sg_observe.argtypes = [ctypes.c_void_p] * 5
        L.sg_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.sg_step_code.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.sg_result.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.sg_result.restype = ctypes.c_int
        L.sg_dump.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.sg_dump.restype = ctypes.c_int
        L.sg_mcts_begin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int]
        L.sg_mcts_select.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        L.sg_mcts_select.restype = ctypes.c_int
        L.sg_mcts_expand.argtypes = [ctypes.c_void_p] * 4
        L.sg_mcts_visits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        # Newer entry points; an older library without them still works for plain search.
        self.has_value = hasattr(L, "sg_mcts_value")
        if self.has_value:
            L.sg_mcts_value.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(L, "sg_replay"):
            L.sg_replay.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p] + [ctypes.c_void_p] * 4
            L.sg_replay.restype = ctypes.c_int
        self.h = L.sg_new(n)
        self.leaf_x = np.zeros((n, CHANNELS, 16, 16), dtype=np.uint8)
        self.need = np.zeros(n, dtype=np.uint8)
        self.visits = np.zeros((n, 6), dtype=np.float32)
        self.root_value = np.zeros(n, dtype=np.float32)
        self.x = np.zeros((n, CHANNELS, 16, 16), dtype=np.uint8)
        self.legal = np.zeros((n, 6), dtype=np.uint8)
        self.safe = np.zeros((n, 6), dtype=np.uint8)
        self.info = np.zeros((n, 4), dtype=np.int32)
        self.res = np.zeros((n, 3), dtype=np.int32)
        self.dumpbuf = np.zeros(4096, dtype=np.int32)

    def __del__(self):
        try:
            self.lib.sg_free(self.h)
        except Exception:
            pass

    @staticmethod
    def _p(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    def reset(self, g, items):
        items = np.ascontiguousarray(items, dtype=np.int16)
        self.lib.sg_reset(self.h, g, len(items), self._p(items))

    def observe(self):
        self.lib.sg_observe(self.h, self._p(self.x), self._p(self.legal), self._p(self.safe), self._p(self.info))
        return self.x, self.legal, self.safe, self.info

    def step(self, actions):
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.sg_step(self.h, self._p(actions))

    def step_code(self, g, code):
        self.lib.sg_step_code(self.h, g, code)

    def result(self):
        done = self.lib.sg_result(self.h, self._p(self.res))
        return self.res, done

    def search(self, evaluate, sims, c_puct=1.5, noise_alpha=0.3, noise_frac=0.25, seed=0, full_batch=False, metrics=None):
        """Batched PUCT search for every pending game. evaluate(x_uint8[k]) -> (logits[k,6], value[k]).

        By default evaluate receives only the rows with a pending leaf, in game order. With
        full_batch=True it may instead receive the whole [n] buffer (rows without a pending leaf
        hold stale data and are ignored); this skips an ~11 MB gather per iteration at n=2048.
        """
        start = time.perf_counter() if metrics is not None else 0
        self.lib.sg_mcts_begin(self.h, sims, c_puct, noise_alpha, noise_frac, seed)
        if metrics is not None:
            metrics["begin_seconds"] = metrics.get("begin_seconds", 0) + time.perf_counter() - start
        logits = np.zeros((self.n, 6), dtype=np.float32)
        values = np.zeros(self.n, dtype=np.float32)
        while True:
            start = time.perf_counter() if metrics is not None else 0
            count = self.lib.sg_mcts_select(self.h, self._p(self.leaf_x), self._p(self.need))
            if metrics is not None:
                metrics["select_and_encode_seconds"] = metrics.get("select_and_encode_seconds", 0) + time.perf_counter() - start
            if count <= 0:
                break
            start = time.perf_counter() if metrics is not None else 0
            if full_batch and count * 4 >= self.n * 3:
                # Most games need a leaf: evaluate the whole buffer (stale rows are ignored by
                # expand) instead of gathering, which copied ~11 MB per iteration at n=2048.
                lg, v = evaluate(self.leaf_x)
                logits[:] = lg
                values[:] = v
                evaluated = self.n
            else:
                idx = np.nonzero(self.need)[0]
                lg, v = evaluate(self.leaf_x[idx])
                logits[idx] = lg
                values[idx] = v
                evaluated = len(idx)
            if metrics is not None:
                metrics["evaluate_wall_seconds"] = metrics.get("evaluate_wall_seconds", 0) + time.perf_counter() - start
                metrics["network_positions"] = metrics.get("network_positions", 0) + evaluated
                metrics["needed_positions"] = metrics.get("needed_positions", 0) + count
                metrics["network_batches"] = metrics.get("network_batches", 0) + 1
            start = time.perf_counter() if metrics is not None else 0
            self.lib.sg_mcts_expand(self.h, self._p(self.need), self._p(logits), self._p(values))
            if metrics is not None:
                metrics["expand_seconds"] = metrics.get("expand_seconds", 0) + time.perf_counter() - start
        self.lib.sg_mcts_visits(self.h, self._p(self.visits))
        if self.has_value:
            self.lib.sg_mcts_value(self.h, self._p(self.root_value))  # camp 0's view
        return self.visits

    def replay(self, items, actions):
        """Re-simulate a game from its items and frame actions (one per decision, in order).

        Returns x [k,22,16,16] and legal [k,6] as seen before each action, info [k,3] =
        (camp, turn, snake id), and the final wall owner per cell [16,16] (-1 none, x-major
        like the observation planes). k < len(actions) means the game ended early.
        """
        items = np.ascontiguousarray(items, dtype=np.int16)
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        k = len(actions)
        x = np.empty((k, CHANNELS, 16, 16), dtype=np.uint8)
        legal = np.empty((k, 6), dtype=np.uint8)
        info = np.empty((k, 3), dtype=np.int32)
        walls = np.empty((16, 16), dtype=np.int8)
        n = self.lib.sg_replay(len(items), self._p(items), k, self._p(actions), self._p(x), self._p(legal),
                               self._p(info), self._p(walls))
        return x[:n], legal[:n], info[:n], walls

    def dump(self, g):
        k = self.lib.sg_dump(self.h, g, self._p(self.dumpbuf))
        return self.dumpbuf[:k].tolist()


class SplitBatch:
    """Games split over several Batch objects so that searches can overlap CPU and GPU work.

    Same interface as Batch for reset/observe/step/result/replay (global game indices). Use
    search_overlapped(launch, ...): while the network evaluates the leaves of one part, the CPU
    backs up and selects in the others. launch(x_uint8[k]) must start an asynchronous evaluation
    and return a callable that waits and returns (logits[k, 6], values[k]).
    """

    def __init__(self, n, lib, parts=2):
        sizes = [n // parts + (1 if i < n % parts else 0) for i in range(parts)]
        self.parts = [Batch(s, lib) for s in sizes]
        self.offsets = np.cumsum([0] + sizes)
        self.n = n
        self.x = np.zeros((n, CHANNELS, 16, 16), dtype=np.uint8)
        self.legal = np.zeros((n, 6), dtype=np.uint8)
        self.safe = np.zeros((n, 6), dtype=np.uint8)
        self.info = np.zeros((n, 4), dtype=np.int32)
        self.res = np.zeros((n, 3), dtype=np.int32)
        self.visits = np.zeros((n, 6), dtype=np.float32)
        self.root_value = np.zeros(n, dtype=np.float32)
        self.calls = 0

    def _loc(self, g):
        k = int(np.searchsorted(self.offsets, g, side="right")) - 1
        return self.parts[k], g - int(self.offsets[k])

    def _span(self, k):
        return slice(int(self.offsets[k]), int(self.offsets[k + 1]))

    def reset(self, g, items):
        part, i = self._loc(g)
        part.reset(i, items)

    def observe(self):
        for k, part in enumerate(self.parts):
            x, legal, safe, info = part.observe()
            s = self._span(k)
            self.x[s], self.legal[s], self.safe[s], self.info[s] = x, legal, safe, info
        return self.x, self.legal, self.safe, self.info

    def step(self, actions):
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        for k, part in enumerate(self.parts):
            part.step(actions[self._span(k)])

    def result(self):
        done = 0
        for k, part in enumerate(self.parts):
            res, d = part.result()
            self.res[self._span(k)] = res
            done += d
        return self.res, done

    def replay(self, items, actions):
        return self.parts[0].replay(items, actions)

    def search_overlapped(self, launch, sims, c_puct=1.5, noise_alpha=0.3, noise_frac=0.25, seed=0):
        logits = [np.zeros((p.n, 6), dtype=np.float32) for p in self.parts]
        values = [np.zeros(p.n, dtype=np.float32) for p in self.parts]
        waits = [None] * len(self.parts)
        self.calls += 1
        base = seed if seed else 1000003 * self.calls  # distinct root-noise streams per part and call
        for k, part in enumerate(self.parts):
            part.lib.sg_mcts_begin(part.h, sims, c_puct, noise_alpha, noise_frac, (base + 7919 * k) & 0x7FFFFFFF)
        for k, part in enumerate(self.parts):
            if part.lib.sg_mcts_select(part.h, part._p(part.leaf_x), part._p(part.need)) > 0:
                waits[k] = launch(part.leaf_x)
        while any(w is not None for w in waits):
            for k, part in enumerate(self.parts):
                if waits[k] is None:
                    continue
                lg, v = waits[k]()
                logits[k][:] = lg
                values[k][:] = v
                part.lib.sg_mcts_expand(part.h, part._p(part.need), part._p(logits[k]), part._p(values[k]))
                if part.lib.sg_mcts_select(part.h, part._p(part.leaf_x), part._p(part.need)) > 0:
                    waits[k] = launch(part.leaf_x)
                else:
                    waits[k] = None
        for k, part in enumerate(self.parts):
            part.lib.sg_mcts_visits(part.h, part._p(part.visits))
            if part.has_value:
                part.lib.sg_mcts_value(part.h, part._p(part.root_value))
            s = self._span(k)
            self.visits[s] = part.visits
            self.root_value[s] = part.root_value
        return self.visits
