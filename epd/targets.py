"""N-turn targets of S2: privileged EMA teacher m_t, verification of the most divergent turns by short student
branches, KL-budget allocation over a trajectory, and the verified target q*_t (paper Sec. 4)."""
from __future__ import annotations

import numpy as np
import torch

from .model import verified_target
from .policy import chunks, hint_of, p_cap, report_return, run, script_action
from .prompts import n_prompt
from .world import NA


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


def pick_states(a, rec, rng):
    """Per trajectory: up to n_distill recorded N turns (always the last one) -> {episode: [rec idx]}."""
    by: dict = {}
    for j, (i, *_rest) in enumerate(rec):
        by.setdefault(i, []).append(j)
    out = {}
    for i, js in by.items():
        last, rest = js[-1], js[:-1]
        k = max(0, min(len(rest), a.n_distill - 1))
        out[i] = sorted([rest[x] for x in rng.choice(len(rest), k, replace=False)] + [last]) if rest else [last]
    return out


@torch.no_grad()
def teacher_n(a, P, pix, ema, items, ds):
    """EMA teacher N-turn distributions m_t under the privileged hint (CAP moves, lesion boxes or label text)."""
    P.st.model.eval()
    out = []
    with ema:
        for ch in chunks(items, a.bs):
            oks = np.stack([s0.valid() for s0 in ch])
            tt = [P.st.tokenize(n_prompt(s0, pix, hint=hint_of(s0, a, ds))) for s0 in ch]
            pr = P.n(tt, oks).exp().double().cpu().numpy()
            for p, ok in zip(pr, oks):
                p = np.where(ok, p, 0.0)
                out.append(p / p.sum())
    return out


def branch_return(a, e, s0, ds):
    """Return r_c of the student's own h-read continuation e from s0. report: log p(D = y) + 0.5 log p(G = stage);
    cov: sum over the new reads of d_S(level, lesion fraction)."""
    if a.branch_return == "report":
        return report_return(e)
    T, new = e.T, e.fnd[len(s0.fnd):]
    return sum(float(ds(T.lvl(nd), T.lamn(nd))) for nd, _, _ in new if T.lvl(nd) >= 1)


def verify_n(a, P, pix, rec, sel, mT, ds, rng):
    """Verify the n_verify most divergent N turns (+ the last) of every trajectory: candidate set C_t = teacher top-2,
    executed and student-argmax action, CAP / script move; each branch = greedy student continuation for h reads +
    report; A = r - baseline on C_t. Then allocate the trajectory budget and build q*_t.
    Returns {rec idx: target} and diagnostics."""
    q = {j: mT[j] for j in mT}
    st = {"g": [], "eps_t": [], "kl_qm": [], "t_best": [], "nC": [], "skip": 0, "gini": []}
    if a.eps_n <= 0:
        return q, st
    ver = {}
    for i, js in sel.items():
        jsd = {j: jsd_np(mT[j], rec[j][2]) for j in js[:-1]}
        ver[i] = sorted(sorted(jsd, key=lambda j: -jsd[j])[:max(0, a.n_verify - 1)] + [js[-1]])
    jobs, br = [], []
    for i, vs in ver.items():
        for j in vs:
            _, s0, p, ax = rec[j]
            ok = s0.valid()
            m = mT[j]
            top = [int(k) for k in np.argsort(-m)[:2] if ok[k]]
            pc = int(np.argmax(p_cap(s0, ds, a)[0])) if s0.T.y == 1 else script_action(s0)
            C = [c for c in dict.fromkeys(top + [ax, int(np.argmax(p)), pc]) if ok[c]][:5]
            jobs.append((i, j, C))
            for c in C:
                e = s0.clone()
                e.apply(c)
                br.append(e)
    run(P, pix, br, "greedy", rng, bs=a.bs, cap=a.horizon)
    k, per = 0, {}
    for i, j, C in jobs:
        s0 = rec[j][1]
        r = np.array([branch_return(a, br[k + n], s0, ds) for n in range(len(C))])
        k += len(C)
        m = mT[j]
        _, A = verified_target(m, C, r, a, 0.0)
        Af = np.zeros(NA)
        Af[C] = A
        okm = rec[j][1].valid()
        g = float(Af[okm].max() - Af[okm].min())
        per.setdefault(i, []).append((j, C, r, g))
        st["t_best"].append(float(C[int(np.argmax(r))] == int(np.argmax(m))))
        st["nC"].append(len(C))
    allocate(a, per, mT, q, st)
    return q, st


def allocate(a, per, mT, q, st):
    """Trajectory KL budget E = n eps_N over the verified turns by the advantage span g_t (g2: eps_t ∝ g_t^2,
    capped at eps_max; uniform: eps_t = eps_N), turns with g_t < delta keep the teacher; q*_t = verified target."""
    for i, rows in per.items():
        gs = np.array([x[3] for x in rows])
        E = len(rows) * a.eps_n
        gg = np.where(gs >= a.delta, gs, 0.0)
        st["gini"].append(gini(gs))
        for (j, C, r, g), g2 in zip(rows, gg):
            if a.radius_alloc == "g2":
                et = min(a.eps_max, E * g2 ** 2 / max((gg ** 2).sum(), 1e-12)) if g2 > 0 else 0.0
            else:
                et = a.eps_n if g2 > 0 else 0.0
            qq, _ = verified_target(mT[j], C, r, a, et)
            q[j] = qq
            v = qq > 0
            st["g"].append(g)
            st["eps_t"].append(et)
            st["kl_qm"].append(float((qq[v] * np.log(qq[v] / np.maximum(mT[j][v], 1e-300))).sum()))
            st["skip"] += int(et <= 0)
