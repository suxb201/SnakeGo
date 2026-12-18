"""X1 engine wrapper: joint side-turn execution (J's C++ API) plus the X1 observation and game copying."""
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint"))
from engine import JointBatch  # noqa: E402

PLANES, PLANE_BYTES = 198, 198 * 32


def owner_view(owner, camps):
    """Camp 1 rotates cells and swaps owner classes: 0 empty, 1 own, 2 enemy."""
    owner = np.asarray(owner, np.int8)
    flip = np.asarray(camps) == 1
    out = owner.copy()
    rot = owner[flip, ::-1]
    out[flip] = np.where(rot == 0, 0, 3 - rot)
    return out


class X1Batch(JointBatch):
    def __init__(self, n, lib):
        super().__init__(n, lib)
        L = self.lib
        L.sg_x1_observe.argtypes = [ctypes.c_void_p] * 5
        L.sg_copy_game.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        L.sg_stop_game.argtypes = [ctypes.c_void_p, ctypes.c_int]
        # training-only entry points; older libraries without them still serve the bot
        for name, types in (("sg_x1_observe_idx", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4),
                            ("sg_score_idx", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
                            ("sg_railgun_stats_idx", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
                            ("sg_owner_idx", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
                            ("sg_status", [ctypes.c_void_p, ctypes.c_void_p]),
                            ("sg_x1_step", [ctypes.c_void_p] * 7),
                            ("sg_x1_step_argmax", [ctypes.c_void_p] * 6),
                            ("sg_copy_games", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int])):
            if hasattr(L, name):
                getattr(L, name).argtypes = types
        self.status_buf = np.zeros((n, 3), np.int32)
        if L.sg_x1_planes() != PLANES:
            raise SystemExit("engine library is not an X1 build")
        self.planes = np.zeros((n, PLANE_BYTES), np.uint8)
        self.heads = np.full((n, 4), -1, np.int32)
        self.rem = np.zeros(n, np.int32)
        self.xinfo = np.zeros((n, 4), np.int32)

    def x1_observe(self):
        """planes [n, 198*32] bit-packed, heads [n, 4], rem [n], info [n, 4] = active, camp, turn, own snakes."""
        self.lib.sg_x1_observe(self.h, *map(self._p, (self.planes, self.heads, self.rem, self.xinfo)))
        return self.planes, self.heads, self.rem, self.xinfo

    def x1_observe_idx(self, idx, out=None):
        """Observe only games idx (compact rows). out = (planes, heads, rem, info) arrays with at least
        len(idx) rows to write into (e.g. pinned staging buffers: no fresh allocation, no extra copy)."""
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        k = len(idx)
        if out is not None:
            out = tuple(x[:k] for x in out)
        else:
            out = (np.empty((k, PLANE_BYTES), np.uint8), np.empty((k, 4), np.int32), np.empty(k, np.int32), np.empty((k, 4), np.int32))
        if k:
            self.lib.sg_x1_observe_idx(self.h, self._p(idx), k, *map(self._p, out))
        return out

    def score_idx(self, idx):
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        out = np.empty((len(idx), 2), np.int32)
        if len(idx):
            self.lib.sg_score_idx(self.h, self._p(idx), len(idx), self._p(out))
        return out

    def railgun_stats_idx(self, idx):
        """[len(idx), 3] int64: total walls removed, completed-round walls, completed rounds."""
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        out = np.empty((len(idx), 3), np.int64)
        if len(idx):
            self.lib.sg_railgun_stats_idx(self.h, self._p(idx), len(idx), self._p(out))
        return out

    def owner_idx(self, idx):
        """[len(idx), 256] int8 owner of every cell in camp 0's frame (cell x * 16 + y): 0 none, 1 camp 0, 2 camp 1."""
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        out = np.zeros((len(idx), 256), np.int8)
        if len(idx):
            self.lib.sg_owner_idx(self.h, self._p(idx), len(idx), self._p(out))
        return out

    def status(self):
        """[n, 3] = active, acting camp, turn (no encoding)."""
        self.lib.sg_status(self.h, self._p(self.status_buf))
        return self.status_buf

    def step_masked(self, mask, logits, uniforms):
        """joint_step for games with mask != 0 only."""
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        uniforms = np.ascontiguousarray(uniforms, dtype=np.float32)
        self.lib.sg_x1_step(self.h, *map(self._p, (mask, logits, uniforms, self.allowed, self.records, self.logps)))
        return self.allowed, self.records, self.logps

    def step_argmax(self, mask, logits):
        """Execute the highest-scoring allowed action using each snake's current mask."""
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        if mask.shape != (self.n,) or logits.shape != (self.n, 4, 6):
            raise ValueError("expected mask (games,) and logits (games, 4, 6)")
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite action scores")
        self.lib.sg_x1_step_argmax(self.h, *map(self._p, (mask, logits, self.allowed, self.records, self.logps)))
        return self.allowed, self.records

    def copy_from(self, other, src, dst):
        self.lib.sg_copy_game(other.h, src, self.h, dst)

    def copy_many(self, other, src, dst):
        """copy_from for many pairs in one parallel call (libraries without sg_copy_games: one call each)."""
        src = np.ascontiguousarray(src, dtype=np.int32)
        dst = np.ascontiguousarray(dst, dtype=np.int32)
        if hasattr(self.lib, "sg_copy_games"):
            self.lib.sg_copy_games(other.h, self._p(src), self.h, self._p(dst), len(src))
        else:
            for s, d in zip(src.tolist(), dst.tolist()):
                self.lib.sg_copy_game(other.h, s, self.h, d)

    def stop(self, g):
        self.lib.sg_stop_game(self.h, g)
