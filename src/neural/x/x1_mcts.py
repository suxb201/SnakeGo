"""PUCT tree search over side-turns for X1/XA checkpoints with a value head (2026-11-16, claude-code).

A node is the position before one camp's side-turn. Evaluating a node runs the net once (policy logits
for up to 4 snakes and the value head) and expands it by sampling `branch` joint side-turn actions with
the engine's Gumbel-max sampler under the same safe/legal masks the bot uses (one of them near-greedy,
logits x 50, so the policy's own move is always a candidate). Identical joint actions are merged; the
prior is the normalised joint probability exp(sum of per-snake log-probs). Leaves are evaluated in
batches with a virtual loss. Values are kept from camp 0's view as q = tanh((score diff + 40 * v) / 40)
(v: value head in U = 40 points, from the mover's view), the same scale as x1_bot's one-ply search.
The root plays the most visited child (ties: higher q). root_branch / root_temp (2026-11-17): the root samples
root_branch joint actions, the non-greedy ones at temperature root_temp (the prior stays the untempered policy).
Against XA-175 argmax over 256 games at 96 leaf evaluations: 8 root samples +11.3 ± 2.2, 32 at 1.5 +17.2 ± 2.3.

Used by x1_bot.py --mcts-time T. By default the tree is rebuilt every side-turn (no reuse).

Reuse and pondering (off by default, the default search above is unchanged):
reuse=True keeps the tree between calls. sync(game) looks for the current position among the root, its
children and grandchildren (identical X1 observation, live score and status); the matching node becomes the
root with its subtree and statistics, and every pool slot outside that subtree is freed. A root reached this
way is widened like a fresh root (root_branch samples at root_temp; keys it already has are kept). ponder()
runs one batch from the current root while the opponent is to move (x1_bot.py --mcts-ponder calls it between
stdin polls); an opponent side-turn root is widened to ponder_branch replies at temperature 1 (0 = as expanded).
ponder_wide: while pondering, our side-turn nodes right under the root (the candidate roots of our next search)
are widened and expanded like a fresh root, so a reused root has the same candidate breadth as a fresh one.
lazy_pool skips resetting every pool slot at start-up: a slot is always overwritten by a copy before use.
cnet (x1_cppnet.CppNet) evaluates leaves with the C++ forward pass in one call per batch (observe, live score
and network), without torch; torch is imported only for the default torch net.
"""
import math
from time import perf_counter

import numpy as np

from x1_engine import X1Batch


class Node:
    __slots__ = ("slot", "parent", "acts", "prior", "children", "N", "W", "vloss", "evaluated", "terminal", "mover", "q0", "logits")

    def __init__(self, slot, parent, acts, prior):
        self.slot, self.parent, self.acts, self.prior = slot, parent, acts, prior
        self.children = []
        self.N = 0
        self.W = 0.0          # sum of q (camp 0 view)
        self.vloss = 0
        self.evaluated = False
        self.terminal = False
        self.mover = -1
        self.q0 = 0.0
        self.logits = None    # policy logits [4, 6] once evaluated (widening a reused root)


class MCTS:
    def __init__(self, net, lib, item_arr, rng, slots=2048, branch=8, batch=8, cpuct=1.5, greedy_scale=50.0,
                 root_branch=0, root_temp=1.0, q_scale=40.0, reuse=False, ponder_branch=0, lazy_pool=False, cnet=None,
                 ponder_wide=False):
        self.net, self.rng, self.cnet = net, rng, cnet
        self.branch, self.batch, self.cpuct, self.greedy_scale = branch, batch, cpuct, greedy_scale
        self.root_branch, self.root_temp = root_branch or branch, root_temp
        self.q_scale = q_scale
        self.reuse, self.ponder_branch = reuse, ponder_branch
        self.ponder_wide, self.wide = ponder_wide, None   # wide: nodes whose children expand like a root
        self.pool = X1Batch(slots, lib)
        if not lazy_pool:
            for j in range(slots):
                self.pool.reset(j, item_arr)
        self.n = slots
        self.root = None
        self.free = []        # free pool slots, popped from the end (slot 1, 2, ... for a fresh default tree)
        self.ponder_evals = 0
        self.stats = {"evals": 0, "nodes": 0, "depth": 0}

    # -- helpers ----------------------------------------------------------------------------
    def _value(self, idx):
        """Observe pool slots idx; return logits [k,4,6], q0 [k], mover [k], active [k]."""
        if self.cnet is not None:
            logits, v, info, sc = self.cnet.eval_idx(self.pool, idx)
            d0 = (sc[:, 0] - sc[:, 1]).astype(np.float64)
            active = info[:, 0].astype(bool)
            mover = info[:, 1].copy()
            q0 = np.tanh(d0 / self.q_scale)
            live = np.flatnonzero(active)
            if len(live):
                s = np.where(mover[live] == 0, 1.0, -1.0)
                q0[live] = np.tanh((d0[live] + 40.0 * v[live].astype(np.float64) * s) / self.q_scale)
                self.stats["evals"] += len(live)
            return logits, q0, mover, active
        import torch
        planes, heads, rem, info = self.pool.x1_observe_idx(idx)
        sc = self.pool.score_idx(idx)
        d0 = (sc[:, 0] - sc[:, 1]).astype(np.float64)
        active = info[:, 0].astype(bool)
        mover = info[:, 1].copy()
        k = len(idx)
        logits = np.zeros((k, 4, 6), np.float32)
        q0 = np.tanh(d0 / self.q_scale)
        live = np.flatnonzero(active)
        if len(live):
            with torch.no_grad():
                lg, v = self.net(torch.from_numpy(planes[live].copy()), torch.from_numpy(rem[live].copy()),
                                 torch.from_numpy(heads[live].copy()), with_value=True)
            logits[live] = lg.numpy()
            s = np.where(mover[live] == 0, 1.0, -1.0)
            q0[live] = np.tanh((d0[live] + 40.0 * v.double().numpy() * s) / self.q_scale)
            self.stats["evals"] += len(live)
        return logits, q0, mover, active

    def _expand(self, nodes, logits, counts=None, temps=None):
        """Sample children for each node in nodes (all evaluated, non-terminal): counts[i] joint actions (default
        root_branch at the root, else branch), the first near-greedy, the others at temperature temps[i] (default
        root_temp at the root, else 1). Keys a node already has are skipped (widening a reused root); the priors
        are renormalised over all of the node's children."""
        rootlike = [nd.parent is None or (self.wide is not None and nd.parent is self.wide) for nd in nodes]
        nbs = counts or [self.root_branch if r else self.branch for r in rootlike]
        need = sum(nbs)
        if need > len(self.free):
            return False
        src, dst, lg = [], [], np.zeros((self.n, 4, 6), np.float32)
        mask = np.zeros(self.n, np.uint8)
        first = []
        for i, node in enumerate(nodes):
            first.append(len(dst))
            temp = temps[i] if temps else (self.root_temp if rootlike[i] else 1.0)
            for b in range(nbs[i]):
                d = self.free.pop()
                src.append(node.slot)
                dst.append(d)
                mask[d] = 1
                lg[d] = logits[i] * (self.greedy_scale if b == 0 else 1.0 / temp)
        self.pool.copy_many(self.pool, np.array(src), np.array(dst))
        u = self.rng.random((self.n, 4, 6), dtype=np.float32)
        _, records, _ = self.pool.step_masked(mask, lg, u)
        acts = records[:, :, 1].copy()
        # joint log-prob under the unscaled policy (the greedy sample's logps are from scaled logits)
        if self.cnet is not None:
            from x1_cppnet import log_softmax
            lsm = log_softmax
        else:
            import torch
            lsm = lambda x: torch.log_softmax(torch.from_numpy(x), -1).numpy()  # noqa: E731
        for i, node in enumerate(nodes):
            seen = {c.acts for c in node.children}
            lp_all = lsm(logits[i])
            for b in range(nbs[i]):
                d = dst[first[i] + b]
                key = tuple(int(x) for x in acts[d])
                if key in seen:
                    if self.reuse:
                        self.free.append(d)
                    continue
                seen.add(key)
                node.children.append(Node(d, node, key, 0.0))
                self.stats["nodes"] += 1
            ps = [math.exp(sum(lp_all[s, a] for s, a in enumerate(c.acts) if a >= 0)) for c in node.children]
            tot = sum(ps) or 1.0
            for c, p in zip(node.children, ps):
                c.prior = p / tot
        return True

    def _select(self):
        node, depth = self.root, 0
        while node.evaluated and not node.terminal and node.children:
            sign = 1.0 if node.mover == 0 else -1.0
            sq = math.sqrt(node.N + node.vloss + 1)
            best, best_s = None, -1e9
            parent_q = sign * (node.W / node.N if node.N else node.q0)
            for c in node.children:
                n = c.N + c.vloss
                q = (sign * c.W - c.vloss) / n if n else parent_q - 0.1   # virtual loss counts as -1 for the mover
                s = q + self.cpuct * c.prior * sq / (1 + n)
                if s > best_s:
                    best, best_s = c, s
            node = best
            depth += 1
            node.vloss += 1
        self.stats["depth"] = max(self.stats["depth"], depth)
        return node

    def _backup(self, leaf, q0):
        node = leaf
        while node is not None:
            node.N += 1
            node.W += q0
            node.vloss = max(0, node.vloss - 1)
            node = node.parent

    def _step(self):
        """One batch from the root: "stop" (nothing left to search), "empty" (no new leaf this time) or "done"."""
        root = self.root
        leaves = []
        for _ in range(self.batch):
            leaf = self._select()
            if leaf is root:
                break
            if leaf.evaluated:          # terminal (or exhausted) node: back up its value directly
                self._backup(leaf, leaf.q0)
                continue
            if leaf in leaves:          # selected twice in one batch: undo the extra virtual loss
                node = leaf
                while node is not None and node is not root:
                    node.vloss = max(0, node.vloss - 1)
                    node = node.parent
                continue
            leaves.append(leaf)
        if not leaves:
            return "stop" if len(root.children) <= 1 else "empty"
        idx = np.array([lf.slot for lf in leaves])
        lg, q, mv, act = self._value(idx)
        grow = []
        for i, lf in enumerate(leaves):
            lf.evaluated, lf.mover, lf.q0, lf.logits = True, int(mv[i]), float(q[i]), lg[i]
            lf.terminal = not act[i]
            if not lf.terminal:
                grow.append(i)
        if grow and not self._expand([leaves[i] for i in grow], lg[grow]):
            for i in grow:            # pool full: treat as leaves from now on
                leaves[i].terminal = True
        for lf in leaves:
            self._backup(lf, lf.q0)
        return "done"

    # -- reuse / pondering --------------------------------------------------------------------
    def _fingerprint(self, batch, idx):
        planes, heads, rem, info = batch.x1_observe_idx(idx)
        return np.concatenate([planes.view(np.uint8).reshape(len(idx), -1), heads.view(np.uint8).reshape(len(idx), -1),
                               rem.view(np.uint8).reshape(len(idx), -1), info.view(np.uint8).reshape(len(idx), -1),
                               batch.score_idx(idx).view(np.uint8).reshape(len(idx), -1)], 1)

    def sync(self, game, widen=0, temp=1.0):
        """Make the node holding game's position (X1Batch game 0) the root, reusing the tree when the position is
        the root, a child or a grandchild; otherwise start a fresh tree there. The root is evaluated and widened by
        `widen` samples at temperature `temp` (an unexpanded root with widen 0 gets `branch` samples). Returns the
        root, or None if there is nothing to search."""
        found = None
        if self.root is not None:
            cands = [self.root] + self.root.children + [g for c in self.root.children for g in c.children]
            want = self._fingerprint(game, np.zeros(1, np.int32))[0]
            have = self._fingerprint(self.pool, np.array([c.slot for c in cands], np.int32))
            hit = np.flatnonzero((have == want).all(1))
            if len(hit):
                found = cands[int(hit[0])]
        if found is not None:
            found.parent = None
            live, stack = set(), [found]
            while stack:
                node = stack.pop()
                live.add(node.slot)
                stack.extend(node.children)
            self.free = [s for s in range(self.n - 1, -1, -1) if s not in live]
            self.root = found
        else:
            self.free = list(range(self.n - 1, -1, -1))
            self.root = Node(self.free.pop(), None, None, 1.0)
            self.pool.copy_from(game, 0, self.root.slot)
        root = self.root
        self.stats["reused"] = root.N if found is not None else -1
        if not root.evaluated:
            logits, q0, mover, active = self._value(np.array([root.slot]))
            root.evaluated, root.mover, root.q0, root.logits = True, int(mover[0]), float(q0[0]), logits[0]
            root.terminal = not active[0]
        if root.terminal:
            return None
        count = widen or (0 if root.children else self.branch)
        if count:
            self._expand([root], root.logits[None], [count], [temp])
        return root if root.children else None

    def start_ponder(self, game):
        """sync() to the position before the opponent's side-turn. With ponder_wide, our side-turn nodes under it
        (the candidate roots of our next search) are widened, and later expanded, like a fresh root (root_branch
        samples at root_temp): a reused root then has the same candidate breadth as a fresh one."""
        root = self.sync(game, self.ponder_branch)
        if root is not None and self.ponder_wide:
            grown = [c for c in root.children if c.evaluated and not c.terminal and c.children]
            if grown:
                self._expand(grown, np.stack([c.logits for c in grown]), [self.root_branch] * len(grown), [self.root_temp] * len(grown))
        return root

    def ponder(self):
        """One search batch from the current root while the opponent is to move. False: nothing more to do now."""
        if self.root is None or not self.root.children or self.branch * self.batch > len(self.free):
            return False
        before = self.stats["evals"]
        self.wide = self.root if self.ponder_wide else None
        status = self._step()
        self.wide = None
        self.ponder_evals += self.stats["evals"] - before
        return status == "done"

    # -- entry point --------------------------------------------------------------------------
    def run(self, game, budget, start=None):
        """Search from game (an X1Batch, game 0) until start + budget (start: perf_counter() when the side-turn
        began, default now). Returns acts per slot (np.int array of 4)."""
        start = perf_counter() if start is None else start
        deadline = start + budget
        self.stats = {"evals": 0, "nodes": 0, "depth": 0}
        if self.reuse:
            self.stats["ponder"], self.ponder_evals = self.ponder_evals, 0
            root = self.sync(game, self.root_branch, self.root_temp)
            if root is None:
                return None
        else:
            self.free = list(range(self.n - 1, 0, -1))
            self.pool.copy_from(game, 0, 0)
            self.root = Node(0, None, None, 1.0)
            logits, q0, mover, active = self._value(np.array([0]))
            root = self.root
            root.evaluated, root.mover, root.q0, root.logits = True, int(mover[0]), float(q0[0]), logits[0]
            if not active[0] or not self._expand([root], logits[:1]):
                return None
        lap = 0.0
        while True:
            t0 = perf_counter()
            if t0 + 1.3 * lap >= deadline:
                break
            status = self._step()
            if status == "stop":
                break
            if status == "empty":
                continue
            lap = perf_counter() - t0
            if self.branch * self.batch > len(self.free):
                break
        sign = 1.0 if root.mover == 0 else -1.0
        best = max(root.children, key=lambda c: (c.N, sign * (c.W / c.N) if c.N else -9))
        self.stats["root_children"] = len(root.children)
        self.stats["best_N"] = best.N
        self.stats["root_N"] = root.N
        self.stats["seconds"] = perf_counter() - start
        return np.array(best.acts)
