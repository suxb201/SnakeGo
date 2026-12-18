#!/usr/bin/env python3
"""Activation ranges for the int8 C++ forward pass (src/engine/x1_net.hpp).

  x1_cpp_calib.py --ckpt XA-175.pt --lib libx1.so --referee <dir with logic/> --out XA-175.x1q [--pct 99.99]

Self-play positions of the checkpoint itself (policy samples, several item seeds); for every 3x3 convolution
the clip value of its input: the pct-th percentile of |x| for the first convolution of a block (the residual
stream, signed) and of t = relu(c1(x)) for the second. Format: b"X1Q1", int32 count (= 2 * blocks), float32
clip values in block order (c1, c2, c1, c2, ...). --per-channel writes b"X1Q2", int32 count, int32 width, then
count x width float32: the maximum |input| of every input channel (per-channel activation scales, which the C++
loader folds into the weights before quantising them per output channel).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x1_net  # noqa: E402


def positions(net, lib, referee, count, seed):
    from x1_engine import X1Batch   # puts src/engine on sys.path
    from sg import official_items
    games = 16
    b = X1Batch(games, lib)
    for g in range(games):
        b.reset(g, np.array(official_items(seed + g, referee), dtype=np.int16).reshape(-1, 5))
    rng = np.random.default_rng(seed)
    planes, rems, heads = [], [], []
    while sum(len(p) for p in planes) < count:
        p, h, r, info = b.x1_observe()
        live = np.flatnonzero(info[:, 0])
        if not len(live):
            break
        planes.append(p[live].copy())
        heads.append(h[live].copy())
        rems.append(r[live].copy())
        with torch.no_grad():
            lg = net(torch.from_numpy(p.copy()), torch.from_numpy(r.copy()), torch.from_numpy(h.copy())).numpy()
        b.step_masked(np.ones(games, np.uint8), lg, rng.random((games, 4, 6), dtype=np.float32))
    return np.concatenate(planes)[:count], np.concatenate(rems)[:count], np.concatenate(heads)[:count]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--referee", default=None, help="optional referee directory; built-in item generator is used when omitted")
    p.add_argument("--out", required=True)
    p.add_argument("--positions", type=int, default=4096)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--pct", type=float, default=99.99, help="clip percentile of |input| (>= 100: the maximum)")
    p.add_argument("--float-blocks", default="", help="comma list of blocks kept in float32 (their clips are written as 0)")
    p.add_argument("--per-channel", action="store_true", help='write "X1Q2": the maximum of every input channel of every convolution')
    a = p.parse_args()
    torch.backends.mkldnn.enabled = False
    net, _ = x1_net.load(a.ckpt, "cpu")
    net.eval()
    planes, rems, heads = positions(net, a.lib, a.referee, a.positions, a.seed)
    acts, peak, chpeak = {}, {}, {}
    pick = np.random.default_rng(a.seed + 1)

    def hook(name):
        def fn(_, inp):
            t = inp[0].detach().abs()
            chpeak[name] = np.maximum(chpeak.get(name, 0.0), t.amax((0, 2, 3)).numpy())
            v = t.flatten().numpy()
            peak[name] = max(peak.get(name, 0.0), float(v.max()))
            acts.setdefault(name, []).append(v[pick.integers(0, len(v), 200000)])   # sample: the full tensors do not fit
        return fn
    for i, blk in enumerate(net.blocks):
        blk.c1.register_forward_pre_hook(hook(2 * i))
        blk.c2.register_forward_pre_hook(hook(2 * i + 1))
    with torch.no_grad():
        for s in range(0, len(planes), 256):
            net(torch.from_numpy(planes[s:s + 256]), torch.from_numpy(rems[s:s + 256]), torch.from_numpy(heads[s:s + 256]), with_value=True)
    clips = []
    for k in range(2 * len(net.blocks)):
        v = np.concatenate(acts[k])
        clips.append(peak[k] if a.pct >= 100 else float(np.percentile(v, a.pct)))
        print(f"conv {k:2d}: max {peak[k]:8.3f}  clip {clips[-1]:8.3f}  mean {v.mean():7.3f}", flush=True)
    floats = [int(x) for x in a.float_blocks.split(",") if x]
    if a.per_channel:   # "X1Q2": the maximum of every input channel (folded into the weights by the C++ loader)
        width = net.cfg.width
        per = np.stack([chpeak[k] for k in range(2 * len(net.blocks))]).astype("<f4")
        for b in floats:
            per[2 * b] = per[2 * b + 1] = 0.0
        with open(a.out, "wb") as f:
            f.write(b"X1Q2" + struct.pack("<ii", len(per), width) + per.tobytes())
        print(f"{a.out}: {len(per)} x {width} per-channel clips from {len(planes)} positions")
        return
    for b in floats:
        clips[2 * b] = clips[2 * b + 1] = 0.0
    with open(a.out, "wb") as f:
        f.write(b"X1Q1" + struct.pack("<i", len(clips)) + np.asarray(clips, "<f4").tobytes())
    print(f"{a.out}: {len(clips)} clip values from {len(planes)} positions")


if __name__ == "__main__":
    main()
