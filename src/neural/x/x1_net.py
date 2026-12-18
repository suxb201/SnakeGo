"""X1 network: 198 binary planes + remaining-round embedding ->
1x1 conv -> ReZero residual 3x3 blocks with one global-pooling bias -> per-snake head features
(+ board mean) -> shared MLP -> 4 x 6 action scores.

Optional value head (X1Config.value, XS self-search training): board mean + max pooling after the
last block -> MLP -> one number = remaining score difference to the end of the game, from the
side to move, in units of 40 points (the current difference is known exactly from the board and
is added outside the network). Off by default: X1/X2 checkpoints and their users are unchanged.

value_kind "cell" (XS v2): every cell scores itself (1x1 conv 32->8 -> ReLU -> 1x1 conv 8->1) and the
256 cell scores are summed into the mean mu of the remaining difference (the score itself is a sum
over cells); a small branch on the board mean + max gives its spread sigma (softplus, >= 0.05).
Both in units of 40 points. The win probability of the side to move is then
Phi((current difference / 40 + mu) / sigma). About 800 parameters.

value_kind "cell1" (XA): the same per-cell sum, one output only (no sigma): the expected remaining
change of the utility U of the side to move (xa_train.py). About 270 parameters.

value_kind "cls" (XA, user 2026-11-13): the same per-cell layout, but every cell gives value_bins scores
(1x1 conv 32->8 -> ReLU -> 1x1 conv 8->K); their sum over the board gives the logits of a distribution over K bins spread evenly
on [-value_range, +value_range] (U units, 1 U = 40 points), trained by cross-entropy against an HL-Gauss
target (Farebrother et al. 2024, "Stop Regressing"). with_value=True returns its mean; "dist" the bin logits.

architecture="transformer" / "hybrid" 使用 x_arch.py 的空间注意力主干，输入和输出头不变。
默认 architecture="cnn"，已有 arch="tf" 检查点仍走原实现。"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

PLANES = 198


@dataclass
class X1Config:
    width: int = 32
    blocks: int = 4
    round_dim: int = 4
    pool_after: int = 2   # global-pooling bias after this many blocks (pool_every = 0)
    pool_every: int = 0   # > 0: a global-pooling bias after every pool_every-th block instead (KataGo style)
    value: bool = False   # value head (remaining score difference / 40, side to move)
    value_kind: str = "pool"   # "pool": mean + max pooling MLP -> mu; "cell": per-cell sum -> mu, plus sigma; "cell1": per-cell sum only; "cls": bins
    value_bins: int = 101      # "cls": number of bins
    rays: bool = False         # 2026-11-14: append RAY_N railgun planes computed from the wall planes (CNN only)
    value_range: float = 6.0   # "cls": bins cover [-range, +range] in U (6 U = 240 points)
    owner: bool = False       # Y auxiliary head: end-of-game owner per cell (none / own / enemy)
    arch: str = "cnn"         # "tf": transformer trunk (256 cell tokens + 1 global token), width = d_model, blocks = layers
    heads: int = 4            # 所有注意力主干的头数；已有 "tf" 配置字段保留
    ffn: int = 2              # 注意力 MLP 的隐藏宽度 = ffn * width
    architecture: str = "cnn" # "cnn" / "transformer" / "hybrid"；旧检查点不必包含此字段
    attention_every: int = 4  # "hybrid"：每隔几个 CNN 残差块插入一层全局注意力


def unpack(planes, dtype=torch.float32):
    """uint8 [N, 198*32] bit-packed -> [N, 198, 16, 16] of 0/1; cell c = bit c % 8 of byte c // 8."""
    n = planes.shape[0]
    bits = (planes.view(n, PLANES, 32, 1) >> torch.arange(8, device=planes.device, dtype=torch.uint8)) & 1
    return bits.view(n, PLANES, 16, 16).to(dtype)


RAY_N = 32                  # 2 owners x 4 directions x 4 count thresholds
RAY_STEPS = (1, 3, 6, 10)


def ray_features(x, steps):
    """Walls a railgun fired from each cell would clear, per frame direction (+x, +y, -x, -y: the cells
    strictly beyond the cell up to the border), own (plane 1) and enemy (plane 2) walls, as thermometer
    bits count >= 1 / 3 / 6 / 10: [N, 198, 16, 16] planes -> [N, 32, 16, 16] in x's dtype."""
    w = x[:, 1:3].float()                                       # [N, 2, 16 (x), 16 (y)]
    c = torch.stack([w.flip(2).cumsum(2).flip(2) - w, w.flip(3).cumsum(3).flip(3) - w,
                     w.cumsum(2) - w, w.cumsum(3) - w], 2)       # [N, 2, 4, 16, 16]
    return (c.unsqueeze(3) >= steps.view(1, 1, 1, -1, 1, 1)).flatten(1, 3).to(x.dtype)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(w, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=1)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x + self.alpha * self.c2(F.relu(self.c1(x)))


class TFBlock(nn.Module):
    """Pre-norm transformer layer; the two output projections start at zero, so the layer starts as identity."""

    def __init__(self, w, heads, ffn):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.out = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, ffn * w), nn.GELU(), nn.Linear(ffn * w, w))
        for layer in (self.out, self.mlp[2]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, w))
        return x + self.mlp(self.ln2(x))


class X1Net(nn.Module):
    def __init__(self, cfg=X1Config()):
        super().__init__()
        w = cfg.width
        self.cfg = cfg
        if cfg.rays and (getattr(cfg, "arch", "cnn") != "cnn" or getattr(cfg, "architecture", "cnn") != "cnn"):
            raise ValueError("rays is only implemented for the CNN trunk")
        self.register_buffer("ray_steps", torch.tensor(RAY_STEPS, dtype=torch.float32), persistent=False)
        if cfg.architecture not in ("cnn", "transformer", "hybrid"):
            raise ValueError("未知 architecture: " + str(cfg.architecture))
        if cfg.arch == "tf" and cfg.architecture != "cnn":
            raise ValueError("已有 arch='tf' 不可同时指定新的 architecture")
        self.round = nn.Embedding(512, cfg.round_dim)
        self.round_proj = nn.Linear(cfg.round_dim, w)
        if cfg.architecture != "cnn":
            if __package__:
                from .x_arch import make_trunk
            else:
                from x_arch import make_trunk
            self.trunk = make_trunk(cfg, PLANES, Block)
        elif cfg.arch == "tf":
            # one token per cell (its 198 input bits) plus a global token carrying the remaining rounds;
            # learned absolute positions (the board is always in the acting side's frame)
            self.stem = nn.Linear(PLANES, w)
            self.pos = nn.Parameter(torch.randn(256, w) * 0.02)
            self.glob = nn.Parameter(torch.zeros(w))
            self.layers = nn.ModuleList(TFBlock(w, cfg.heads, cfg.ffn) for _ in range(cfg.blocks))
            self.norm = nn.LayerNorm(w)
        else:
            self.stem = nn.Conv2d(PLANES + (RAY_N if cfg.rays else 0), w, 1)
            self.blocks = nn.ModuleList(Block(w) for _ in range(cfg.blocks))
        if cfg.arch == "tf" or cfg.architecture != "cnn":
            pass
        elif cfg.pool_every > 0:
            self.pools = nn.ModuleDict({str(i): nn.Linear(2 * w, w) for i in range(cfg.blocks) if (i + 1) % cfg.pool_every == 0})
        else:
            self.pool = nn.Linear(2 * w, w)
        self.head = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, 6))
        if cfg.value and cfg.value_kind in ("cell", "cell1"):
            self.value_cell = nn.Sequential(nn.Conv2d(w, 8, 1), nn.ReLU(), nn.Conv2d(8, 1, 1))
            nn.init.zeros_(self.value_cell[2].weight)
            nn.init.zeros_(self.value_cell[2].bias)          # mu = 0 at the start
        if cfg.value and cfg.value_kind == "cls":
            self.value_cell = nn.Sequential(nn.Conv2d(w, 8, 1), nn.ReLU(), nn.Conv2d(8, cfg.value_bins, 1))
            nn.init.zeros_(self.value_cell[2].weight)
            nn.init.zeros_(self.value_cell[2].bias)          # uniform over the bins at the start (mean 0)
            self.register_buffer("value_bins", torch.linspace(-cfg.value_range, cfg.value_range, cfg.value_bins), persistent=False)
        if cfg.value and cfg.value_kind == "cell":
            self.value_sigma = nn.Sequential(nn.Linear(2 * w, 8), nn.ReLU(), nn.Linear(8, 1))
            nn.init.zeros_(self.value_sigma[2].weight)
            nn.init.constant_(self.value_sigma[2].bias, 1.2)   # sigma ~ 1.5 (60 points) at the start
        if cfg.value and cfg.value_kind == "pool":
            self.value = nn.Sequential(nn.Linear(2 * w, w), nn.ReLU(), nn.Linear(w, 1))
        if cfg.owner:
            self.owner = nn.Sequential(nn.Conv2d(w, 16, 1), nn.ReLU(), nn.Conv2d(16, 3, 1))
            nn.init.zeros_(self.owner[2].weight)
            nn.init.zeros_(self.owner[2].bias)
        self.memory_format = torch.contiguous_format

    def inputs(self, planes, dtype):
        x = unpack(planes, dtype)
        return torch.cat([x, ray_features(x, self.ray_steps)], 1) if self.cfg.rays else x

    def channels_last(self):
        """NHWC convolutions (faster tensor-core kernels on GPU; same function). No-op for the transformer."""
        if self.cfg.arch == "tf" or self.cfg.architecture == "transformer":
            return self
        self.memory_format = torch.channels_last
        if self.cfg.architecture == "hybrid":
            self.trunk.memory_format = torch.channels_last
        return self.to(memory_format=torch.channels_last)

    def forward(self, planes, rem, heads, with_value=False, with_owner=False):
        """planes uint8 [N, 198*32], rem int [N], heads int [N, 4] (-1 = none) -> logits [N, 4, 6]
        (with_value: also the value [N], remaining score difference / 40 for the side to move)."""
        dtype = torch.get_autocast_dtype(planes.device.type) if torch.is_autocast_enabled(planes.device.type) else torch.float32
        if self.cfg.architecture != "cnn":
            round_bias = self.round_proj(self.round(rem.long()))
            x = self.trunk(unpack(planes, dtype), round_bias)
        elif self.cfg.arch == "tf":
            x = self.trunk_tf(unpack(planes, dtype), rem)
        else:
            x = self.trunk_cnn(planes, rem, dtype)
        return self.heads_out(x, heads, with_value, with_owner)

    def trunk_tf(self, cells, rem):
        n = cells.shape[0]
        x = self.stem(cells.flatten(2).transpose(1, 2)) + self.pos                       # [N, 256, w]
        g = (self.glob + self.round_proj(self.round(rem.long())))[:, None, :].to(x.dtype)  # [N, 1, w]
        x = torch.cat([g, x], 1)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)[:, 1:]
        return x.transpose(1, 2).reshape(n, -1, 16, 16)                                 # same layout as the CNN trunk

    def trunk_cnn(self, planes, rem, dtype):
        x = self.stem(self.inputs(planes, dtype).contiguous(memory_format=self.memory_format)) + self.round_proj(self.round(rem.long()))[:, :, None, None]
        x = F.relu(x)
        for i, b in enumerate(self.blocks):
            x = b(x)
            pool = (self.pools[str(i)] if str(i) in self.pools else None) if self.cfg.pool_every > 0 else \
                (self.pool if i + 1 == self.cfg.pool_after else None)
            if pool is not None:
                g = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
                x = x + pool(g)[:, :, None, None]
        return x

    def heads_out(self, x, heads, with_value, with_owner):
        n, w = x.shape[:2]
        flat = x.flatten(2)                                         # [N, w, 256]
        idx = heads.long().clamp_min(0)
        feat = flat.gather(2, idx[:, None, :].expand(n, w, 4)).transpose(1, 2)   # [N, 4, w]
        feat = torch.cat([feat, x.mean((2, 3))[:, None, :].expand(n, 4, w)], 2)
        with torch.autocast(feat.device.type, enabled=False):   # action scores in FP32 (PPO/GRPO ratios)
            logits = self.head(feat.float())
            if not with_value:
                return logits
            g = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1).float()
            if self.cfg.value_kind == "cls":
                z = self.value_cell(x.float()).sum((2, 3))             # [N, K] bin logits (sum over cells, as "cell1")
                value = z if with_value == "dist" else (z.softmax(-1) * self.value_bins).sum(-1)
                if with_owner:
                    return logits, value, self.owner(x.float())
                return logits, value
            if self.cfg.value_kind == "cell1":
                return logits, self.value_cell(x.float()).sum((1, 2, 3))
            if self.cfg.value_kind == "cell":
                mu = self.value_cell(x.float()).sum((1, 2, 3))
                sigma = F.softplus(self.value_sigma(g).squeeze(-1)) + 0.05
                return logits, torch.stack([mu, sigma], 1)      # [N, 2]
            return logits, self.value(g).squeeze(-1)


class Both(nn.Module):
    """Logits and value as one tensor [N, 25] (24 action scores, then the value): one output for CUDA graphs."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, planes, rem, heads):
        logits, value = self.net(planes, rem, heads, with_value=True)
        return torch.cat([logits.flatten(1), value.reshape(len(value), -1)], 1)   # [N, 25] pool, [N, 26] cell (mu, sigma)


def masked_logp(logits, allowed):
    return F.log_softmax(logits.masked_fill(~allowed, -1e9), -1)


def joint_logp(logits, allowed, action):
    """Sum over acting snakes of log pi(a_k) under the execution-time masks; action -1 = no move."""
    lp = masked_logp(logits.float(), allowed)
    act = action >= 0
    taken = lp.gather(-1, action.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    probs = lp.exp()
    ent = -(probs * lp.masked_fill(~allowed, 0)).sum(-1)
    return (taken * act).sum(-1), (ent * act).sum(-1) / act.sum(-1).clamp_min(1)


def checkpoint(net, **extra):
    return {"config": asdict(net.cfg), "state_dict": net.state_dict(), "schema": "x1", **extra}


def load(path, device="cpu", value=None, owner=False):
    """value=True / "pool" / "cell" adds a fresh value head of that kind to a checkpoint that has none or
    has the other kind (other weights loaded as they are)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = X1Config(**state["config"])
    kind = "pool" if value is True else value
    fresh = bool(value) and (not cfg.value or cfg.value_kind != kind)
    if fresh:
        state["state_dict"] = {k: v for k, v in state["state_dict"].items() if not k.startswith("value")}
        cfg.value, cfg.value_kind = True, kind
    elif value is not None and not value:
        cfg.value = False
    fresh_owner = owner and not cfg.owner
    cfg.owner = cfg.owner or owner
    net = X1Net(cfg)
    missing, unexpected = net.load_state_dict(state["state_dict"], strict=not fresh and not fresh_owner and value is not False)
    if (fresh or fresh_owner) and (unexpected or any(not (fresh and k.startswith("value") or fresh_owner and k.startswith("owner")) for k in missing)):
        raise ValueError("checkpoint does not match the network: missing {} unexpected {}".format(missing, unexpected))
    return net.to(device), state
