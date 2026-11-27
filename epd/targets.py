"""Targets of the policy losses (paper Sec. 4): the KL-budget projection and verified target q*, the S1 behaviour-
cloning target, and the S2 N-turn pipeline: privileged EMA teacher m_t, verification of the most divergent turns by
short student branches, and KL-budget allocation over a trajectory."""
from __future__ import annotations

import numpy as np
import torch

from .policy import chunks, hint_of, p_cap, report_return, run, script_action
from .prompts import n_prompt
from .world import N_ACTIONS


# ----------------------------------------------------------------------------------------------- verified target
def kl_projection(p, A, eps):
    """q ∝ p exp(A / beta) with KL(q || p) = eps (bisection on log10 beta)."""
    def q_of(beta):
        z = np.log(np.maximum(p, 1e-12)) + A / beta
        z -= z.max()
        q = np.exp(z)
        return q / q.sum()

    def kl(q):
        return float(np.sum(q * (np.log(np.maximum(q, 1e-12)) - np.log(np.maximum(p, 1e-12)))))

    lo, hi = -8.0, 8.0
    if kl(q_of(10 ** lo)) <= eps:
        return q_of(10 ** lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if kl(q_of(10 ** mid)) > eps:
            lo = mid
        else:
            hi = mid
    return q_of(10 ** hi)


def verified_target(m, C, r, args, eps):
    """Target q* = argmax_q E_q[A] s.t. KL(q || m) <= eps, with advantages A = r - E_b r on the verified set C
    (b = m|C mixed with uniform, weight args.baseline_mix) and A = 0 off C. Returns (q*, A on C); q* = m when
    eps = 0 or the signal is below args.delta."""
    C = np.asarray(C)
    b = (1 - args.baseline_mix) * m[C] / max(m[C].sum(), 1e-12) + args.baseline_mix / len(C)
    A = np.zeros(len(m))
    A[C] = r - (b * r).sum()
    if eps <= 0 or np.abs(A[C]).max() < args.delta:
        return m, A[C]
    v = np.flatnonzero(m > 0)
    q = np.zeros(len(m))
    q[v] = kl_projection(m[v], A[v], eps)
    return q, A[C]


def smooth_target(ok, k, ls):
    """S1 target: label-smoothed one-hot on the script action k over the valid moves."""
    q = ls * ok / ok.sum()
    q[k] += 1 - ls
    return q


# ----------------------------------------------------------------------------------------------- S2 N-turn targets
def jsd_np(p, q):
    m = 0.5 * (p + q)
    f = lambda x: float((x[x > 0] * np.log(x[x > 0] / m[x > 0])).sum())  # noqa: E731
    return 0.5 * f(p) + 0.5 * f(q)


def gini(x):
    x = np.sort(np.abs(np.asarray(x, np.float64)))
    if len(x) == 0 or x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def pick_states(args, rec, rng):
    """Per trajectory: up to n_distill recorded N turns (always the last one) -> {episode: [rec idx]}."""
    by: dict = {}
    for j, (i, *_rest) in enumerate(rec):
        by.setdefault(i, []).append(j)
    out = {}
    for i, js in by.items():
        last, rest = js[-1], js[:-1]
        k = max(0, min(len(rest), args.n_distill - 1))
        out[i] = sorted([rest[x] for x in rng.choice(len(rest), k, replace=False)] + [last]) if rest else [last]
    return out


@torch.no_grad()
def teacher_n(args, policy, pixels, ema, items, perception):
    """EMA teacher N-turn distributions m_t under the privileged hint (CAP moves, lesion boxes or label text)."""
    policy.student.model.eval()
    out = []
    with ema:
        for ch in chunks(items, args.bs):
            oks = np.stack([s0.valid() for s0 in ch])
            tt = [policy.student.tokenize(n_prompt(s0, pixels, hint=hint_of(s0, args, perception))) for s0 in ch]
            pr = policy.n(tt, oks).exp().double().cpu().numpy()
            for p, ok in zip(pr, oks):
                p = np.where(ok, p, 0.0)
                out.append(p / p.sum())
    return out


def branch_return(args, e, s0, perception):
    """Return r_c of the student's own h-read continuation e from s0. report: log p(D = y) + 0.5 log p(G = stage);
    cov: sum over the new reads of d_S(level, lesion fraction)."""
    if args.branch_return == "report":
        return report_return(e)
    T, new = e.T, e.fnd[len(s0.fnd):]
    return sum(float(perception(T.lvl(nd), T.lamn(nd))) for nd, _, _ in new if T.lvl(nd) >= 1)


def verify_n(args, policy, pixels, rec, sel, mT, perception, rng):
    """Verify the n_verify most divergent N turns (+ the last) of every trajectory: candidate set C_t = teacher top-2,
    executed and student-argmax action, CAP / script move; each branch = greedy student continuation for h reads +
    report; A = r - baseline on C_t. Then allocate the trajectory budget and build q*_t.
    Returns {rec idx: target} and diagnostics."""
    q = {j: mT[j] for j in mT}
    stats = {"g": [], "eps_t": [], "kl_qm": [], "t_best": [], "nC": [], "skip": 0, "gini": []}
    if args.eps_n <= 0:
        return q, stats
    ver = {}
    for i, js in sel.items():
        jsd = {j: jsd_np(mT[j], rec[j][2]) for j in js[:-1]}
        ver[i] = sorted(sorted(jsd, key=lambda j: -jsd[j])[:max(0, args.n_verify - 1)] + [js[-1]])
    jobs, br = [], []
    for i, vs in ver.items():
        for j in vs:
            _, s0, p, ax = rec[j]
            ok = s0.valid()
            m = mT[j]
            top = [int(k) for k in np.argsort(-m)[:2] if ok[k]]
            pc = int(np.argmax(p_cap(s0, perception, args)[0])) if s0.T.y == 1 else script_action(s0)
            C = [c for c in dict.fromkeys(top + [ax, int(np.argmax(p)), pc]) if ok[c]][:5]
            jobs.append((i, j, C))
            for c in C:
                e = s0.clone()
                e.apply(c)
                br.append(e)
    run(policy, pixels, br, "greedy", rng, bs=args.bs, cap=args.horizon)
    k, per = 0, {}
    for i, j, C in jobs:
        s0 = rec[j][1]
        r = np.array([branch_return(args, br[k + n], s0, perception) for n in range(len(C))])
        k += len(C)
        m = mT[j]
        _, A = verified_target(m, C, r, args, 0.0)
        Af = np.zeros(N_ACTIONS)
        Af[C] = A
        okm = rec[j][1].valid()
        g = float(Af[okm].max() - Af[okm].min())
        per.setdefault(i, []).append((j, C, r, g))
        stats["t_best"].append(float(C[int(np.argmax(r))] == int(np.argmax(m))))
        stats["nC"].append(len(C))
    allocate(args, per, mT, q, stats)
    return q, stats


def allocate(args, per, mT, q, stats):
    """Trajectory KL budget E = n eps_N over the verified turns by the advantage span g_t (g2: eps_t ∝ g_t^2,
    capped at eps_max; uniform: eps_t = eps_N), turns with g_t < delta keep the teacher; q*_t = verified target."""
    for i, rows in per.items():
        gs = np.array([x[3] for x in rows])
        E = len(rows) * args.eps_n
        gg = np.where(gs >= args.delta, gs, 0.0)
        stats["gini"].append(gini(gs))
        for (j, C, r, g), g2 in zip(rows, gg):
            if args.radius_alloc == "g2":
                et = min(args.eps_max, E * g2 ** 2 / max((gg ** 2).sum(), 1e-12)) if g2 > 0 else 0.0
            else:
                et = args.eps_n if g2 > 0 else 0.0
            qq, _ = verified_target(mT[j], C, r, args, et)
            q[j] = qq
            v = qq > 0
            stats["g"].append(g)
            stats["eps_t"].append(et)
            stats["kl_qm"].append(float((qq[v] * np.log(qq[v] / np.maximum(mT[j][v], 1e-300))).sum()))
            stats["skip"] += int(et <= 0)
