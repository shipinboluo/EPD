"""Virtual microscope: the field hierarchy of one slide (SlideTree) and the agent state on it (Episode).

Levels: L0 overview -> L1 low-power regions -> L2 scan-power (5x) blocks = aligned 2x2 leaves -> L3 medium-power (10x)
leaf -> L4 high-power (40x) sub-tile of a 4x4 grid. Node = ("n", i0, j0, i1, j1) (rectangle on the leaf grid; 1x1 =
leaf) or ("z", leaf, tile). Every NEW field read costs 1 of the reading budget B; moves to read fields are free;
the turn cap is 4B.
Actions (31): A-P move into a sub-field, W/X/Y/Z pan up/right/down/left at the same power (L2/L3), 1-8 jump to
the k-th unconfirmed suspicious field, U lower power, R overview, S stop and write the report.
"""
from __future__ import annotations

import math

import numpy as np

from .data import Slide

CHILD_KEYS = "ABCDEFGHIJKLMNOP"
PAN_KEYS = ["W", "X", "Y", "Z"]
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]          # (di, dj); i = column (x), j = row (y)
N_JUMPS = 8
ACTS = list(CHILD_KEYS) + PAN_KEYS + [str(k + 1) for k in range(N_JUMPS)] + ["U", "R", "S"]
N_ACTIONS = len(ACTS)
PAN0, JUMP0, UP, TOP, STOP = 16, 20, 28, 29, 30
STAGES = ["N", "I", "M", "L"]                       # none, isolated tumor cells, micro-, macrometastasis
LEVEL_NAMES = ["overview", "low power", "scan power (5x)", "medium power (10x)", "high power (40x)"]


def sig(x):
    return 1.0 / (1.0 + math.exp(-float(np.clip(x, -30, 30))))


def field_label(T, nd):
    """Verification label of a field: 1 / 0 / -1 unknown (a 40x tile takes the label of its leaf)."""
    return int(T.ly[nd[1]]) if nd[0] == "z" else T.label(nd)


class SlideTree:
    """Static field hierarchy of one slide with leaf labels (privileged) and label-free probe priors."""

    def __init__(self, s: Slide, stage: dict | None = None):
        self.s, self.sid, self.y = s, s.sid, int(s.label)
        self.boxes, self.mpp1 = s.boxes.astype(np.int64), s.mpp1.astype(np.float64)
        self.Wd, self.Ht = int(s.W), int(s.H)
        v, cnt = np.unique(self.boxes[:, 2] - self.boxes[:, 0], return_counts=True)
        self.side = int(v[np.argmax(cnt)])
        self.mpp0 = float(np.median(self.mpp1)) * 1024 / self.side
        self.zbox, self.zmpp = s.zbox, float(s.zmpp)
        self.ij = s.ij.astype(int)
        self.cell = {(int(i), int(j)): c for c, (i, j) in enumerate(self.ij)}
        n = s.n
        self.ok = s.zok.reshape(n, -1)
        pos = s.pos_cells()
        neg = (s.lam <= 0) & ~pos if s.lam is not None else np.zeros(n, bool)
        self.ly = np.where(pos, 1, np.where(neg, 0, -1))                  # leaf label: 1 / 0 / -1 unknown
        self.zl = s.zlam.reshape(n, -1) if s.zlam is not None else None
        self.hz = np.where(self.ok, s.zprior.reshape(n, -1), -np.inf)     # leaf-view prior of the 40x tiles
        self.hv = np.asarray(s.q2, np.float64)                            # low-power probe (label-free)
        zz = np.where(self.ok, s.z.reshape(n, -1), -np.inf)
        self.orc = np.array([int(np.argmax(np.where(self.ok[c], self.zl[c], -1))) if (pos[c] and self.zl is not None)
                             else int(np.argmax(zz[c])) for c in range(n)])     # evidence tile of each leaf
        self.root = ("n", int(self.ij[:, 0].min()), int(self.ij[:, 1].min()),
                     int(self.ij[:, 0].max()) + 1, int(self.ij[:, 1].max()) + 1)
        self._ch: dict = {}
        self.img: dict = {}
        st = stage or {}
        self.g = 0 if self.y == 0 else int(st.get("g", -1))              # stage 0-3 (-1 unknown)
        self.dmax = float(st.get("dmax", 0.0))
        self.diam = st.get("diam", [])
        self.lam = np.asarray(s.lam, np.float64) if s.lam is not None else np.zeros(s.n)
        self.bmap: dict = {}
        for c, (i, j) in enumerate(self.ij):
            self.bmap.setdefault((int(i) // 2, int(j) // 2), []).append(c)
        self.bmap = {k: np.array(v) for k, v in self.bmap.items()}
        tis = np.asarray(s.tissue, np.float64)
        self.blocks = sorted((self.tight(v) for v in self.bmap.values()), key=lambda nd: -tis[self.leaves(nd)].sum())
        self.btis = {b: float(tis[self.leaves(b)].sum()) for b in self.blocks}
        self.tis = tis
        self.bof = [self.block_of(c) for c in range(s.n)]
        self.pos = np.flatnonzero(self.ly == 1)
        self._lv: dict = {}
        self._chain: dict = {}
        self._size: dict = {}

    # -- geometry
    def leaves(self, nd):
        if nd[0] == "z":
            return np.array([nd[1]])
        _, i0, j0, i1, j1 = nd
        i, j = self.ij[:, 0], self.ij[:, 1]
        return np.flatnonzero((i >= i0) & (i < i1) & (j >= j0) & (j < j1))

    def leaf_of(self, nd):
        """Leaf index if nd is a 1x1 leaf node, else None."""
        if nd[0] == "n" and nd[3] - nd[1] == 1 and nd[4] - nd[2] == 1:
            return self.cell.get((nd[1], nd[2]))
        return None

    def leaf_node(self, c):
        i, j = int(self.ij[c, 0]), int(self.ij[c, 1])
        return ("n", i, j, i + 1, j + 1)

    def tight(self, lv):
        q = self.ij[lv]
        return ("n", int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 0].max()) + 1, int(q[:, 1].max()) + 1)

    def children(self, nd):
        """(list of 16 child nodes or None, rows, cols); regions split on an even grid aligned to the scan blocks."""
        if nd in self._ch:
            return self._ch[nd]
        if nd[0] == "z":
            r = ([None] * 16, 0, 0)
        elif (c := self.leaf_of(nd)) is not None:
            r = ([("z", c, t) if self.ok[c, t] else None for t in range(16)], 4, 4)
        else:
            _, i0, j0, i1, j1 = nd
            if i0 // 2 == (i1 - 1) // 2 and j0 // 2 == (j1 - 1) // 2:     # inside one scan block -> leaves
                k, bi, bj = 1, i0, j0
            else:
                k = 2 * math.ceil((max(i1 - i0, j1 - j0) + 1) / 8)
                bi, bj = i0 - i0 % 2, j0 - j0 % 2
            C, R = math.ceil((i1 - bi) / k), math.ceil((j1 - bj) / k)
            out = [None] * 16
            for rr in range(R):
                for cc in range(C):
                    ch = ("n", max(bi + cc * k, i0), max(bj + rr * k, j0), min(bi + (cc + 1) * k, i1),
                          min(bj + (rr + 1) * k, j1))
                    lv = self.leaves(ch)
                    if len(lv):
                        out[rr * C + cc] = self.tight(lv)
            r = (out, R, C)
        self._ch[nd] = r
        return r
    def box(self, nd):
        """Level-0 pixel box [x0, y0, x1, y1) of a field."""
        if nd[0] == "z":
            return np.asarray(self.zbox[nd[1], nd[2]], np.int64)
        if (c := self.leaf_of(nd)) is not None:
            return self.boxes[c]
        _, i0, j0, i1, j1 = nd
        s = self.side
        return np.array([i0 * s, j0 * s, min(i1 * s, self.Wd), min(j1 * s, self.Ht)], np.int64)

    def mpp(self, nd):
        """Resolution (um/pixel) of the field image shown to the agent."""
        if nd[0] == "z":
            return self.zmpp
        if (c := self.leaf_of(nd)) is not None:
            return float(self.mpp1[c])
        b = self.box(nd)
        return self.mpp0 * self.side / 1024 * max(1.0, max(b[2] - b[0], b[3] - b[1]) / self.side)

    def label(self, nd):
        """Field label: 1 if it holds a positive leaf, 0 if all its leaves are lesion-free, -1 unknown."""
        ly = self.ly[self.leaves(nd)]
        return 1 if (ly == 1).any() else (0 if (ly == 0).all() else -1)

    def image(self, pixels, nd):
        """RGB image of a field (overview 768 px, all other fields 1024 px on the long side)."""
        if nd not in self.img:
            self.img[nd] = pixels.crop(self.sid, self.box(nd), 768 if nd == self.root else 1024)
        return self.img[nd]

    def drop_images(self):
        self.img = {}

    def lvl(self, nd):
        """Power level 0-4 of a field (see LEVEL_NAMES)."""
        if nd not in self._lv:
            if nd[0] == "z":
                v = 4
            elif nd == self.root:
                v = 0
            elif self.leaf_of(nd) is not None:
                v = 3
            else:
                _, i0, j0, i1, j1 = nd
                v = 2 if (i0 // 2 == (i1 - 1) // 2 and j0 // 2 == (j1 - 1) // 2) else 1
            self._lv[nd] = v
        return self._lv[nd]

    def block_of(self, c):
        i, j = self.ij[c]
        return self.tight(self.bmap[(int(i) // 2, int(j) // 2)])

    def neighbor(self, nd, d):
        """Same-power neighbour of a scan block / leaf in direction d (index into DIRS), or None."""
        L, (di, dj) = self.lvl(nd), DIRS[d]
        if L == 3:
            c = self.leaf_of(nd)
            c2 = self.cell.get((int(self.ij[c, 0]) + di, int(self.ij[c, 1]) + dj))
            return None if c2 is None else self.leaf_node(c2)
        if L == 2:
            v = self.bmap.get((nd[1] // 2 + di, nd[2] // 2 + dj))
            return None if v is None else self.tight(v)
        return None

    def chain(self, nd):
        """Position stack root -> ... -> nd."""
        if nd not in self._chain:
            c0 = nd[1] if nd[0] == "z" else int(self.leaves(nd)[0])
            out, cur = [self.root], self.root
            while cur != nd and len(out) < 12:
                nxt = None
                for ch in self.children(cur)[0]:
                    if ch is not None and (ch == nd or (ch[0] == "n" and c0 in self.leaves(ch))):
                        nxt = ch
                        break
                if nxt is None:
                    break
                out.append(nxt)
                cur = nxt
            self._chain[nd] = out
        return list(self._chain[nd])

    def lamn(self, nd):
        """Lesion fraction of a field (privileged)."""
        if nd[0] == "z":
            return float(self.zl[nd[1], nd[2]]) if self.zl is not None else 0.0
        return float(self.lam[self.leaves(nd)].mean())


class Episode:
    """Agent state on one slide: position stack, fields read, findings (node, finding score s, path)."""
    tau = 0.0            # suspicion threshold on the finding score (jump list, CONFIRM mode)
    mt = None            # reporting threshold for lesion measurement (None = tau; --mtau)
    otext = False        # --option-text: per-option label-free facts in the N prompt
    vbox = False         # --valid-boxes: lettered boxes mark valid moves only
    rprior = False       # --probe-prior: R prompt lists the leaf-view probe prior of the fields read
    survey = 0           # --survey k: opening survey = read the k leaves with the highest low-power probe
    min_stop = 4         # --min-stop: S is legal only after this many reads (capped at the budget)

    def __init__(self, T: SlideTree, B: int):
        self.T, self.B = T, B
        self.stack = [T.root]
        self.read = {T.root}
        self.cnt = {T.root: 1}
        self.fnd: list = []
        self.used = self.turns = 0
        self.pend = T.root           # field read by the last move, waiting for its F turn (overview first)
        self.size = T._size
        self.stop = False
        self.rD, self.rG = 0.0, np.full(4, -math.log(4))
        self.hist: list = []
        self.closed: dict = {}       # field -> #reads when it was exited; re-entry needs a new read since

    def clone(self):
        e = object.__new__(Episode)
        e.__dict__.update(self.__dict__)
        e.stack, e.read, e.cnt, e.fnd = list(self.stack), set(self.read), dict(self.cnt), list(self.fnd)
        e.hist, e.closed = list(self.hist), dict(self.closed)
        return e

    @property
    def cur(self):
        return self.stack[-1]

    def sz(self, nd):
        """Number of fields in the subtree of nd."""
        if nd not in self.size:
            ch = self.T.children(nd)[0]
            self.size[nd] = 1 + sum(self.sz(c) for c in ch if c is not None)
        return self.size[nd]

    def left(self, nd):
        """nd still has unread fields and may be (re-)entered."""
        return self.closed.get(nd, -1) != self.used and self.cnt.get(nd, 0) < self.sz(nd)

    def confirmed(self, nd):
        T, L = self.T, self.T.lvl(nd)
        if L == 3:
            c = T.leaf_of(nd)
            return any(("z", c, t) in self.read for t in range(16)) or not T.ok[c].any()
        if L == 2:
            return any(T.leaf_node(c) in self.read for c in T.leaves(nd))
        return True

    def jumps(self):
        """Unconfirmed suspicious scan blocks / leaves, most suspicious first (targets of actions 1-8)."""
        out = []
        for nd, s, _ in sorted(self.fnd, key=lambda x: -x[1]):
            if s <= self.tau or len(out) >= N_JUMPS:
                break
            if self.T.lvl(nd) in (2, 3) and nd != self.cur and nd not in out and not self.confirmed(nd) \
                    and self.left(nd):
                out.append(nd)
        return out

    def valid(self):
        T, ok = self.T, np.zeros(N_ACTIONS, bool)
        for k, c in enumerate(T.children(self.cur)[0]):
            ok[k] = c is not None and self.left(c)
        for d in range(4):
            nb = T.neighbor(self.cur, d)
            ok[PAN0 + d] = nb is not None and self.left(nb)
        ok[JUMP0:JUMP0 + len(self.jumps())] = True
        ok[UP] = len(self.stack) > 1
        ok[TOP] = len(self.stack) > 2
        ok[STOP] = self.used >= min(self.min_stop, self.B)
        return ok

    @property
    def done(self):
        return self.stop or self.used >= self.B or self.turns >= 4 * self.B or not self.valid().any()

    def dest(self, a):
        """Field the action moves to (None for S)."""
        T = self.T
        if a < 16:
            return T.children(self.cur)[0][a]
        if a < JUMP0:
            return T.neighbor(self.cur, a - PAN0)
        if a < UP:
            return self.jumps()[a - JUMP0]
        if a == UP:
            return self.stack[-2]
        return T.root if a == TOP else None

    def _enter(self, c):
        if c not in self.read:
            self.read.add(c)
            self.used += 1
            for nd in self.stack:
                self.cnt[nd] = self.cnt.get(nd, 0) + 1
            self.pend = c

    def apply(self, a):
        self.turns += 1
        self.hist.append(int(a))
        if a == STOP:
            self.stop = True
            return
        c = self.dest(a)
        old = self.stack
        if a == UP:
            self.stack = old[:-1]
        elif a == TOP:
            self.stack = old[:1]
        elif a < 16:
            self.stack = old + [c]
        else:
            self.stack = self.T.chain(c)
        self.closed.update({nd: self.used for nd in set(old) - set(self.stack)})
        if a not in (UP, TOP):
            self._enter(c)

    def survey_reads(self):
        T = self.T
        return [T.leaf_node(int(c)) for c in np.argsort(-T.hv, kind="stable") if T.ok[c].any()][:self.survey]

    def visit(self, nd):
        """Survey read: move to field nd (not a policy action, no hist entry) and read it."""
        old = self.stack
        self.stack = self.T.chain(nd)
        self.closed.update({n: self.used for n in set(old) - set(self.stack)})
        self.turns += 1
        self._enter(nd)

    def measure(self, thr=None):
        """(largest focus diameter in mm, #fields): 4-connected positive 10x leaves / leaves with a positive 40x tile;
        extent = bounding diagonal of the positive tiles (or the whole leaf when it has no positive tile)."""
        T = self.T
        pl, tb = set(), {}
        thr = self.tau if thr is None else thr
        for nd, s, _ in self.fnd:
            if s <= thr:
                continue
            if nd[0] == "z":
                tb.setdefault(nd[1], []).append(T.box(nd))
            elif (c := T.leaf_of(nd)) is not None:
                pl.add(c)
        units = pl | set(tb)
        best, nb, seen = 0.0, 0, set()
        for c0 in units:
            if c0 in seen:
                continue
            comp, st = [], [c0]
            seen.add(c0)
            while st:
                c = st.pop()
                comp.append(c)
                for di, dj in DIRS:
                    c2 = T.cell.get((int(T.ij[c, 0]) + di, int(T.ij[c, 1]) + dj))
                    if c2 in units and c2 not in seen:
                        seen.add(c2)
                        st.append(c2)
            bx = np.array([b for c in comp for b in (tb[c] if c in tb else [T.boxes[c]])])
            d = math.hypot(bx[:, 2].max() - bx[:, 0].min(), bx[:, 3].max() - bx[:, 1].min()) * T.mpp0 / 1000
            if d > best:
                best, nb = d, len(comp)
        return best, nb

    def mode(self):
        """Phase line of the N prompt (label-free)."""
        hp = max([s for n, s, _ in self.fnd if n[0] == "z"], default=-9.0)
        if self.B - self.used <= 2:
            return "REPORT: the budget is almost used; S writes the report."
        if hp > self.tau:
            d, k = self.measure()
            return (f"DELINEATE: tumor confirmed at high power (p={sig(hp):.2f}); largest focus {d:.2f} mm over {k} "
                    "field(s). Pan W/X/Y/Z to check whether it extends, or S to report.")
        cur = [s for n, s, _ in self.fnd if n == self.cur]
        if self.jumps() or (cur and cur[0] > self.tau and not self.confirmed(self.cur)):
            return "CONFIRM: suspicious field(s) not yet confirmed at higher power."
        return "SURVEY: no tumor confirmed yet; scan the tissue at scan power."

    def path(self):
        out = []
        for p, c in zip(self.stack[:-1], self.stack[1:]):
            out.append(CHILD_KEYS[self.T.children(p)[0].index(c)])
        return ">".join(out) or "overview"

    def finding(self, s):
        """Record the F-turn score of the pending field; a 40x read returns to the 10x leaf (no extra turn)."""
        nd = self.pend
        self.fnd.append((nd, float(s), self.path()))
        self.pend = None
        if nd[0] == "z":
            self.stack.pop()

    def score(self, all_levels=False):
        """Slide score = max finding score over 10x / 40x fields (all fields if none)."""
        v = [s for nd, s, _ in self.fnd if all_levels or nd[0] == "z" or self.T.leaf_of(nd) is not None]
        if not v:
            v = [s for _, s, _ in self.fnd] if not all_levels else []
        return max(v) if v else -8.0
