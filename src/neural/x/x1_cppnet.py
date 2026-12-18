"""C++ forward pass of an X1/XA checkpoint (libx1d.so: src/engine/x1d.cpp + x1_net.hpp) for the bot and
x1_mcts.py, without torch. Weights: x1_cpp_export.py.

  net = CppNet("libx1d.so", "XA-175.x1n", threads=4)
  logits, value = net.forward(planes, rem, heads)          # [n, 4, 6], [n] (U units, side to move)
  logits, value, info, score = net.eval_idx(batch, idx)    # observe + evaluate games idx of an X1Batch
"""
import ctypes

import numpy as np


def log_softmax(x):
    """float32 log-softmax over the last axis (torch.log_softmax for the C++ path, which has no torch)."""
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


class CppNet:
    def __init__(self, lib, weights, threads=4, quant=None):
        L = self.lib = ctypes.CDLL(str(lib))
        L.sg_xnet_new.restype = ctypes.c_void_p
        L.sg_xnet_new.argtypes = [ctypes.c_char_p, ctypes.c_int]
        L.sg_xnet_quant.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.sg_xnet_forward.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 5
        L.sg_xnet_eval_idx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4
        self.h = L.sg_xnet_new(str(weights).encode(), threads)
        if not self.h:
            raise RuntimeError("C++ net unavailable: unreadable weights or no AVX-512 on this CPU")
        self.quant = bool(quant) and bool(L.sg_xnet_quant(self.h, str(quant).encode()))   # int8 convolutions (x1_cpp_calib.py)

    @staticmethod
    def _p(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    def forward(self, planes, rem, heads):
        planes, rem, heads = (np.ascontiguousarray(a, d) for a, d in ((planes, np.uint8), (rem, np.int32), (heads, np.int32)))
        n = len(planes)
        logits, value = np.empty((n, 4, 6), np.float32), np.empty(n, np.float32)
        self.lib.sg_xnet_forward(self.h, n, *map(self._p, (planes, rem, heads, logits, value)))
        return logits, value

    def eval_idx(self, batch, idx):
        idx = np.ascontiguousarray(idx, np.int32)
        k = len(idx)
        logits, value = np.empty((k, 4, 6), np.float32), np.empty(k, np.float32)
        info, score = np.empty((k, 4), np.int32), np.empty((k, 2), np.int32)
        self.lib.sg_xnet_eval_idx(self.h, ctypes.c_void_p(batch.h), self._p(idx), k, *map(self._p, (logits, value, info, score)))
        return logits, value, info, score
