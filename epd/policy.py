"""Student policy over the three turn types, the label-free scripted pathologist (S1 DAgger expert), the student
perception model d_S, the CAP hint, and the lockstep episode engine."""
from __future__ import annotations

import math

import numpy as np
import torch

from .data import TAU_AREA
from .model import logp_label, token_ids, yes_no_ids
from .prompts import DIAG_Q, STAGE_Q, f_prompt, n_prompt, r_prompt
from .world import ACTS, JUMP0, N_ACTIONS, PAN0, STAGES, STOP, UP, Episode


def chunks(x, n):
    for i in range(0, len(x), n):
        yield x[i:i + n]


class Policy:
    """One student, three heads read off the next-token distribution: N = action letter (masked to valid moves),
    F = finding score s = log p(Yes) - log p(No), R = report (DIAG_Q score / STAGE_Q stage distribution)."""

    def __init__(self, student):
        self.student = student
        self.ids = [token_ids(student, [c, " " + c]) for c in ACTS]
        self.gids = [token_ids(student, [c, " " + c]) for c in STAGES]
        self.yes, self.no = yes_no_ids(student)["yn"]

    def n(self, toks, ok):
        """[B, N_ACTIONS] masked log pi_N."""
        lg = torch.log_softmax(self.student.last_logits(toks), -1)
        zl = torch.stack([torch.logsumexp(lg[:, i], -1) for i in self.ids], -1)
        zl = zl.masked_fill(~torch.as_tensor(np.asarray(ok), device=zl.device), -1e9)
        return torch.log_softmax(zl, -1)

    def f(self, toks, full=False):
        """Finding score s [B]; full=True also returns the full-vocabulary log-softmax [B, V]."""
        lg = torch.log_softmax(self.student.last_logits(toks), -1)
        s = torch.logsumexp(lg[:, self.yes], -1) - torch.logsumexp(lg[:, self.no], -1)
        return (s, lg) if full else s

    def g(self, toks, full=False):
        """[B, 4] log-distribution over the stages N/I/M/L."""
        lg = torch.log_softmax(self.student.last_logits(toks), -1)
        gl = torch.log_softmax(torch.stack([torch.logsumexp(lg[:, i], -1) for i in self.gids], -1), -1)
        return (gl, lg) if full else gl


# ----------------------------------------------------------------------------------------------- scripted pathologist
def script_action(ep):
    """Label-free pi_script (S1 expert). CONFIRM a suspicious field at the next power (leaf by low-power probe, tile by
    leaf-view prior), jump to unconfirmed suspicious fields once half the budget is used, DELINEATE a confirmed focus
    by panning; SURVEY decides only from the current view: enter the valid child holding the most unread tissue, at
    scan power pan to an unread tissue neighbour, otherwise go back up."""
    T, ok, cur, tau = ep.T, ep.valid(), ep.cur, ep.tau
    L = T.lvl(cur)
    sc = {n: s for n, s, _ in ep.fnd}
    if L == 3 and sc.get(cur, -9) > tau and not ep.confirmed(cur):
        v = np.where(ok[:16], T.hz[T.leaf_of(cur)], -np.inf)
        if np.isfinite(v).any():
            return int(np.argmax(v))
    if L == 2 and sc.get(cur, -9) > tau and not ep.confirmed(cur):
        ch = T.children(cur)[0]
        cand = [k for k in range(16) if ok[k] and T.leaf_of(ch[k]) is not None]
        if cand:
            return max(cand, key=lambda k: T.hv[T.leaf_of(ch[k])])
    js = ep.jumps()
    if js and ep.B - ep.used <= ep.B / 2 and ok[JUMP0]:
        return JUMP0
    if L == 3 and any(n[0] == "z" and n[1] == T.leaf_of(cur) and s > tau for n, s, _ in ep.fnd):
        for d in range(4):
            if ok[PAN0 + d] and T.neighbor(cur, d) not in ep.read:
                return PAN0 + d
    if L == 3 and ok[UP]:
        return UP
    if L == 2:
        nb = [(T.btis.get(T.neighbor(cur, d), 0.0), PAN0 + d) for d in range(4) if ok[PAN0 + d]]
        nb = [x for x in nb if x[0] > 0 and T.neighbor(cur, x[1] - PAN0) not in ep.read]
        if nb:
            return max(nb)[1]
        return UP if ok[UP] else (STOP if ok[STOP] else int(np.flatnonzero(ok)[0]))
    ch, best = T.children(cur)[0], (0.0, None)
    for k in range(16):
        if ok[k] and ch[k][0] == "n":
            m = sum(T.tis[c] for c in T.leaves(ch[k]) if T.bof[c] not in ep.read and T.leaf_node(c) not in ep.read)
            if m > best[0]:
                best = (m, k)
    if best[1] is not None:
        return best[1]
    if js and ok[JUMP0]:
        return JUMP0
    if ok[UP]:
        return UP
    return STOP if ok[STOP] else int(np.flatnonzero(ok)[0])


def lesion_goal(ep):
    """Privileged lesion target: the unread 40x tile with the most lesion (None if no tile reaches TAU_AREA)."""
    T = ep.T
    if T.y != 1 or T.zl is None or not len(T.pos):
        return None
    zl = np.where(T.ok[T.pos], T.zl[T.pos], -1.0)
    for k, c in enumerate(T.pos):
        for t in range(16):
            if ("z", c, t) in ep.read:
                zl[k, t] = -1.0
    if zl.max() < TAU_AREA:
        return None
    k, t = np.unravel_index(int(np.argmax(zl)), zl.shape)
    return "z", int(T.pos[k]), int(t)


class Perception:
    """Student perception model d_S(level, lesion fraction) = P(finding s > tau): per-level logistic on
    log10(lam + 1e-3), refit on the F turns of positive fields from the last 4 training steps."""

    def __init__(self):
        self.w = {L: np.array([3.0, 2.0]) for L in (1, 2, 3, 4)}     # prior: d = sig(3 + 2 log10 lam)
        self.buf: list = []

    def add(self, episodes):
        rows = [(e.T.lvl(nd), e.T.lamn(nd), float(s > Episode.tau)) for e in episodes if e.T.y == 1
                for nd, s, _ in e.fnd if e.T.lvl(nd) >= 1]
        self.buf = (self.buf + [rows])[-4:]
        R = [r for b in self.buf for r in b]
        for L in (1, 2, 3, 4):
            x = np.array([[1.0, math.log10(lm + 1e-3)] for lv, lm, _ in R if lv == L])
            y = np.array([v for lv, _, v in R if lv == L])
            if len(y) < 20 or y.min() == y.max():
                continue
            w = self.w[L].copy()
            w0 = np.array([3.0, 2.0])
            for _ in range(20):                                         # damped ridge IRLS toward the prior
                p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
                H = (x * (p * (1 - p))[:, None]).T @ x + 1.0 * np.eye(2)
                st = np.linalg.solve(H, x.T @ (p - y) + 1.0 * (w - w0))
                w -= st * min(1.0, 1.0 / (np.abs(st).max() + 1e-12))
            self.w[L] = np.array([np.clip(w[0], -10, 10), np.clip(w[1], 0.0, 10.0)])   # monotone in lesion fraction

    def __call__(self, L, lam):
        lam = np.asarray(lam, np.float64)
        return np.where(lam > 0, 1 / (1 + np.exp(-(self.w[L][0] + self.w[L][1] * np.log10(lam + 1e-3)))), 0.0)


# ----------------------------------------------------------------------------------------------- CAP hint
def cap_values(ep, perception, h):
    """CAP score U(a) = P(the student sees tumor within the next h reads after a): destination field plus its
    most-lesion descendant chain, each read detected w.p. d_S(level, lesion fraction)."""
    T, ok = ep.T, ep.valid()
    V = np.zeros(N_ACTIONS)
    hp = any(n[0] == "z" and s > ep.tau for n, s, _ in ep.fnd)
    for a in np.flatnonzero(ok):
        if a == STOP:
            V[a] = 0.5 * hp
            continue
        f, miss, n = ep.dest(int(a)), 1.0, 0
        while f is not None and n < h:
            if f not in ep.read:
                miss *= 1 - float(perception(T.lvl(f), T.lamn(f)))
                n += 1
            ch = [c for c in T.children(f)[0] if c is not None and ep.left(c)]
            f = max(ch, key=T.lamn) if ch else None
            if f is not None and T.lamn(f) <= 0:
                break
        V[a] = 1 - miss
    return V, ok


def p_cap(ep, perception, args):
    """Softmax of U(a) / cap_temp over the valid actions."""
    V, ok = cap_values(ep, perception, args.horizon)
    lg = np.where(ok, V / args.cap_temp, -np.inf)
    p = np.exp(lg - lg.max())
    return p / p.sum(), V


def hint_of(ep, args, perception):
    """Privileged N-turn teacher hint (green boxes, text): cap = CAP moves (EPD), lesion = largest unread tumor
    (OPD-V / RKL-OPD / Med-OPD), label = slide label only (OPSD / ViGOS)."""
    T = ep.T
    if T.y == 0:
        return [], "\nReference annotation: this slide is NEGATIVE (no metastasis); check the most suspicious tissue."
    if args.hint == "label":
        return [], "\nReference annotation: this slide CONTAINS metastatic carcinoma."
    if args.hint == "lesion":
        g = lesion_goal(ep)
        if g is None:
            return [], "\nReference annotation: this slide CONTAINS metastasis; all annotated tumor has been examined."
        return [T.box(T.leaf_node(g[1])), T.box(g)], ("\nReference annotation: this slide CONTAINS metastatic "
                                                      "carcinoma; the green boxes mark the largest unexamined tumor.")
    p, _ = p_cap(ep, perception, args)
    top = [int(k) for k in np.argsort(-p)[:2] if p[k] > 0]
    bx = [T.box(ep.dest(k)) for k in top if ep.dest(k) is not None]
    return bx, ("\nReference annotation: this slide CONTAINS metastatic carcinoma; best next moves for you: "
                + ", ".join(ACTS[k] for k in top) + " (green).")


# ----------------------------------------------------------------------------------------------- engine
@torch.no_grad()
def fill_findings(policy, pixels, episodes, bs=8):
    """F turn on the pending field of every episode."""
    idx = [i for i, e in enumerate(episodes) if e.pend is not None]
    for ch in chunks(idx, bs):
        tt = [policy.student.tokenize(f_prompt(episodes[i], pixels, episodes[i].pend)) for i in ch]
        s = policy.f(tt).cpu().numpy()
        for i, v in zip(ch, s):
            episodes[i].finding(v)


@torch.no_grad()
def write_report(policy, pixels, episodes, bs=8):
    """R turn: detection score rD (DIAG_Q) and stage log-distribution rG (STAGE_Q)."""
    for ch in chunks(episodes, bs):
        d = policy.f([policy.student.tokenize(r_prompt(e, pixels, DIAG_Q)) for e in ch]).cpu().numpy()
        g = policy.g([policy.student.tokenize(r_prompt(e, pixels, STAGE_Q)) for e in ch]).double().cpu().numpy()
        for e, dv, gv in zip(ch, d, g):
            e.rD, e.rG = float(dv), gv


@torch.no_grad()
def run(policy, pixels, episodes, how, rng, rec=None, bs=8, cap=None, beta=1.0):
    """Advance episodes in lockstep until done, then write the report. how: sample | greedy.
    beta < 1 (S1 DAgger): the scripted pathologist acts with prob 1 - beta. cap: stop after `cap` new reads
    (verification branch). rec receives (episode index, state clone, pi [N_ACTIONS], executed action)."""
    policy.student.model.eval()
    fill_findings(policy, pixels, episodes, bs)
    sv = [e for e in episodes if Episode.survey and not getattr(e, "sv", False)]
    if sv:                                              # opening survey: top-k low-power-probe leaves, back to root
        todo = [e.survey_reads() for e in sv]
        for e in sv:
            e.sv = True
        for j in range(Episode.survey):
            ch = [(e, t[j]) for e, t in zip(sv, todo) if j < len(t) and e.used < e.B - 1]
            for e, nd in ch:
                e.visit(nd)
            fill_findings(policy, pixels, [e for e, _ in ch], bs)
        for e in sv:
            old = e.stack
            e.stack = old[:1]
            e.closed.update({n: e.used for n in set(old) - set(e.stack)})
    u0, t0 = [e.used for e in episodes], [e.turns for e in episodes]
    while True:
        act = [i for i, e in enumerate(episodes) if not e.done and
               (cap is None or (e.used - u0[i] < cap and e.turns - t0[i] < 4 * cap))]
        if not act:
            break
        for ch in chunks(act, bs):
            oks = np.stack([episodes[i].valid() for i in ch])
            tt = [policy.student.tokenize(n_prompt(episodes[i], pixels)) for i in ch]
            pr = policy.n(tt, oks).exp().double().cpu().numpy()
            for i, p, ok in zip(ch, pr, oks):
                p = np.where(ok, p, 0.0)
                p /= p.sum()
                ax = int(rng.choice(N_ACTIONS, p=p)) if how == "sample" else int(np.argmax(p))
                if beta < 1 and rng.random() > beta:
                    ax = script_action(episodes[i])
                if rec is not None:
                    rec.append((i, episodes[i].clone(), p, ax))
                episodes[i].apply(ax)
        fill_findings(policy, pixels, [episodes[i] for i in act], bs)
    write_report(policy, pixels, episodes, bs)
    return episodes


def report_return(e):
    """r = log p(D = y) + 0.5 log p(G = stage) of the written report."""
    r = logp_label(e.rD, e.T.y)
    return r + (0.5 * float(e.rG[e.T.g]) if e.T.g >= 0 else 0.0)
