"""Turn-level ctypes API. uint8 cell/snake features; exact execution-time masks in C++."""
import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/engine"))
from sg import Batch, official_items  # noqa: E402

CELL_FEATURES, SNAKE_FEATURES, GLOBAL_FEATURES = 41, 16, 8


class JointBatch(Batch):
    def __init__(self, n, lib):
        super().__init__(n, lib)
        self.lib_path = str(lib)
        self.lib.sg_joint_observe.argtypes = [ctypes.c_void_p] * 6
        self.lib.sg_joint_step.argtypes = [ctypes.c_void_p] * 6
        self.lib.sg_joint_score.argtypes = [ctypes.c_void_p] * 3
        self.lib.sg_joint_clone.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.sg_joint_clone.restype = ctypes.c_void_p
        self.cells = np.zeros((n, 256, CELL_FEATURES), np.uint8)
        self.snakes = np.zeros((n, 8, SNAKE_FEATURES), np.uint8)
        self.global_ = np.zeros((n, GLOBAL_FEATURES), np.float32)
        self.ids = np.full((n, 8), -1, np.int32)
        self.allowed = np.zeros((n, 4, 6), np.uint8)
        self.records = np.full((n, 4, 3), -1, np.int32)
        self.logps = np.zeros((n, 4), np.float32)
        self.live_scores = np.zeros((n, 3), np.int32)
        self.owners = np.full((n, 256), -1, np.int8)

    def joint_observe(self):
        self.lib.sg_joint_observe(self.h, *map(self._p, (self.cells, self.snakes, self.global_, self.info, self.ids)))
        return self.cells, self.snakes, self.global_, self.info

    def joint_step(self, logits, uniforms):
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        uniforms = np.ascontiguousarray(uniforms, dtype=np.float32)
        if logits.shape != (self.n, 4, 6) or uniforms.shape != logits.shape:
            raise ValueError("logits and uniforms must have shape (games, 4, 6)")
        if not np.isfinite(logits).all() or not np.isfinite(uniforms).all():
            raise ValueError("nonfinite sampling inputs")
        self.lib.sg_joint_step(self.h, *map(self._p, (logits, uniforms, self.allowed, self.records, self.logps)))
        return self.allowed, self.records, self.logps

    def score(self):
        self.lib.sg_joint_score(self.h, self._p(self.live_scores), self._p(self.owners))
        return self.live_scores, self.owners

    def clone(self, index, copies):
        other = JointBatch(copies, self.lib_path)
        self.lib.sg_free(other.h)
        other.h = self.lib.sg_joint_clone(self.h, index, copies)
        return other

    def teacher_replay(self, items, actions, logits, values):
        """Exact reconstruction into at most 2*512 turn samples (no private referee code copied)."""
        arrays = [np.ascontiguousarray(a, dtype=d) for a, d in
                  ((items, np.int16), (actions, np.int32), (logits, np.float32), (values, np.float32))]
        cells = np.empty((1024, 256, CELL_FEATURES), np.uint8)
        snakes = np.empty((1024, 8, SNAKE_FEATURES), np.uint8)
        global_ = np.empty((1024, GLOBAL_FEATURES), np.float32)
        info = np.empty((1024, 4), np.int32)
        allowed = np.empty((1024, 4, 6), np.uint8)
        taken = np.empty((1024, 4), np.int32)
        policy = np.empty((1024, 4, 6), np.float32)
        gvalue = np.empty(1024, np.float32)
        result, owner = np.empty(3, np.int32), np.empty(256, np.int8)
        out = (cells, snakes, global_, info, allowed, taken, policy, gvalue, result, owner)
        self.lib.sg_joint_replay.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 13
        self.lib.sg_joint_replay.restype = ctypes.c_int
        n = self.lib.sg_joint_replay(len(arrays[0]), self._p(arrays[0]), len(arrays[1]),
                                     *map(self._p, arrays[1:] + list(out)))
        if n < 0:
            raise ValueError("teacher replay rejected: {}".format(n))
        return dict(zip(("cells", "snakes", "global", "info", "allowed", "action", "policy", "gvalue"),
                        (x[:n].copy() for x in out[:8]))), result, owner
