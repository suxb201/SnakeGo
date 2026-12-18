#!/usr/bin/env python3
"""Export an X1/XA CNN checkpoint for the C++ forward pass (src/engine/x1_net.hpp).

  x1_cpp_export.py XA-175.pt XA-175.x1n

Format (little-endian): b"X1N1", int32 width, blocks, planes, pool_every, pool_after, value_bins; then float32:
stem.weight [W][P], stem.bias [W]; the round table [512][W] = round_proj(round(r)); per block: alpha, c1.weight
[W][W][3][3], c1.bias [W], c2.weight, c2.bias; per pooling bias (blocks i with (i+1) % pool_every == 0, or
i + 1 == pool_after when pool_every is 0): weight [W][2W], bias [W]; head.0 [W][2W] + [W]; head.2 [6][W] + [6];
value_cell.0 [8][W] + [8]; value_cell.2 [K][8] + [K]; the K value bins. Only the CNN trunk with value_kind "cls"
and without ray planes is supported (XA checkpoints).
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x1_net  # noqa: E402


def main():
    net, _ = x1_net.load(sys.argv[1], "cpu")
    cfg = net.cfg
    if cfg.arch != "cnn" or cfg.architecture != "cnn" or cfg.rays or not cfg.value or cfg.value_kind != "cls":
        raise SystemExit("only CNN checkpoints with a 'cls' value head and no ray planes are supported")
    sd = {k: v.detach().float().numpy() for k, v in net.state_dict().items()}
    W, B = cfg.width, cfg.blocks
    parts = [sd["stem.weight"].reshape(W, x1_net.PLANES), sd["stem.bias"]]
    with torch.no_grad():
        parts.append(net.round_proj(net.round(torch.arange(512))).numpy())
    for i in range(B):
        parts += [sd[f"blocks.{i}.alpha"].reshape(1), sd[f"blocks.{i}.c1.weight"], sd[f"blocks.{i}.c1.bias"],
                  sd[f"blocks.{i}.c2.weight"], sd[f"blocks.{i}.c2.bias"]]
    for i in range(B):
        if cfg.pool_every > 0 and (i + 1) % cfg.pool_every == 0:
            parts += [sd[f"pools.{i}.weight"], sd[f"pools.{i}.bias"]]
        elif cfg.pool_every == 0 and i + 1 == cfg.pool_after:
            parts += [sd["pool.weight"], sd["pool.bias"]]
    parts += [sd["head.0.weight"], sd["head.0.bias"], sd["head.2.weight"], sd["head.2.bias"],
              sd["value_cell.0.weight"].reshape(8, W), sd["value_cell.0.bias"],
              sd["value_cell.2.weight"].reshape(cfg.value_bins, 8), sd["value_cell.2.bias"],
              net.value_bins.numpy()]
    body = np.concatenate([np.ascontiguousarray(p, np.float32).ravel() for p in parts])
    with open(sys.argv[2], "wb") as f:
        f.write(b"X1N1" + struct.pack("<6i", W, B, x1_net.PLANES, cfg.pool_every, cfg.pool_after, cfg.value_bins))
        f.write(body.astype("<f4").tobytes())
    print(f"{sys.argv[2]}: width {W} blocks {B} floats {body.size}")


if __name__ == "__main__":
    main()
