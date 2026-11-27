"""Per-turn distillation losses of S2 (and the OPD-family baselines). Teacher = EMA copy of the student with a
privileged view; EPD replaces the teacher distribution by its verified target inside a KL budget (eps_F, eps_R)."""
from __future__ import annotations

import numpy as np
import torch

from .model import (Prompt, Segment, div_jsd, div_rkl, div_fkl, full_vocab_logprobs, group_logprobs, logp_label,
                    normalize, verified_target, yes_no_ids)
from .prompts import DQ, GQ, f_prompt, n_prompt, pair_prompt, r_prompt


def field_label(T, nd):
    """Verification label of a field: 1 / 0 / -1 unknown (a 40x tile takes the label of its leaf)."""
    return int(T.ly[nd[1]]) if nd[0] == "z" else T.label(nd)


def f_items(a, eps, rng):
    """F turns to distill: labelled scan / 10x / 40x findings, uncertain ones (|s| <= 2) first, up to n_f per step."""
    it = [(e, nd, s) for e in eps for nd, s, _ in e.fnd if e.T.lvl(nd) >= 2 and field_label(e.T, nd) >= 0]
    unc = [x for x in it if abs(x[2]) <= 2]
    rest = [x for x in it if abs(x[2]) > 2]
    pick = [unc[i] for i in rng.permutation(len(unc))] + [rest[i] for i in rng.permutation(len(rest))]
    return pick[:a.nf]


def teacher_field_view(a, P, pix, e, nd, y):
    """Teacher F view: the field + one executable child. evidence: the privileged evidence child; reachable: the
    child among {evidence, label-free prior, already read} whose combined view the student itself reads best for y."""
    T = e.T
    L = T.lvl(nd)
    if L in (3, 4):
        c = nd[1] if L == 4 else T.leaf_of(nd)
        seen = [n[2] for n, _, _ in e.fnd if n[0] == "z" and n[1] == c]
        cand = [t for t in dict.fromkeys([int(T.orc[c]), int(np.argmax(T.hz[c])), *seen]) if T.ok[c, t]]
        views = [f_prompt(e, pix, ("z", c, t)) for t in cand]
    else:
        lv = list(T.leaves(nd))
        evc = max(lv, key=lambda c: T.lam[c]) if y == 1 else max(lv, key=lambda c: T.s.r1[c])
        seen = [T.leaf_of(n) for n, _, _ in e.fnd if T.lvl(n) == 3 and T.leaf_of(n) in lv]
        cand = list(dict.fromkeys([evc, max(lv, key=lambda c: T.hv[c]), *seen]))
        img = T.image(pix, nd)
        views = [pair_prompt(img, T.mpp(nd), T.image(pix, T.leaf_node(c)), float(T.mpp1[c]), "medium-power field")
                 for c in cand]
    if not views:
        return f_prompt(e, pix, nd)
    if a.field_view == "evidence" or len(views) == 1:
        return views[0]
    s = P.f([P.st.tokenize(v) for v in views]).cpu().numpy()
    return views[int(np.argmax([logp_label(v, y) for v in s]))]


def yes_no_target(a, lpT, D, y, eps):
    """Teacher Yes/No distribution -> verified target with the label return 1[answer = y] (KL budget eps)."""
    m = normalize(group_logprobs(lpT, D["yn"]).cpu().numpy(), np.ones(2, bool))
    qq, _ = verified_target(m, [0, 1], np.array([float(y == 1), float(y == 0)]), a, eps)
    return full_vocab_logprobs(qq, D["ync"], lpT)


def ace(a, lpS, ids, k):
    """--ace w: answer cross-entropy on the student's distribution over the option groups."""
    return -a.ace * torch.log_softmax(group_logprobs(lpS, ids), -1)[..., k].sum()


def map_images(p, fn, last=False):
    """Copy of prompt p with fn applied to its image segments (only the last image if last)."""
    ix = [k for k, s in enumerate(p.segments) if s.kind == "image"]
    ix = set(ix[-1:] if last else ix)
    return Prompt([Segment(s.kind, fn(s.content) if k in ix else s.content, s.tag) for k, s in enumerate(p.segments)])


def blackout(rng, fr):
    """OPD-V negative view: one random black rectangle (side fr of each image side)."""
    def f(im):
        im = np.array(im, copy=True)
        H, W = im.shape[:2]
        h, w = max(1, int(H * fr)), max(1, int(W * fr))
        y0, x0 = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        im[y0:y0 + h, x0:x0 + w] = 0
        return im
    return f


def pixelate(im, r=0.1):
    """Med-OPD degraded view: bilinear down to 10% resolution, nearest back up (same visual-token count)."""
    from PIL import Image
    H, W = im.shape[:2]
    s = Image.fromarray(np.asarray(im)).resize((max(1, int(W * r)), max(1, int(H * r))), Image.BILINEAR)
    return np.asarray(s.resize((W, H), Image.NEAREST))


def divergence(a, lpT, lpS):
    """RKL-OPD / Med-OPD: reverse KL; ViGOS: forward KL; otherwise JSD (weight 0.5)."""
    if a.baseline in ("rkl", "medopd"):
        return div_rkl(lpT, lpS)
    return div_fkl(lpT, lpS) if a.baseline == "vigos" else div_jsd(lpT, lpS)


def sibling_weights(items, g):
    """Sibling-episode (same slide) softmax of the z-scored per-episode mean signal g, mean 1 within each slide."""
    n = len(items)
    eid = [id(e) for e, _, _ in items]
    em = {k: float(np.mean([g[i] for i in range(n) if eid[i] == k])) for k in dict.fromkeys(eid)}
    sib = {}
    for e, _, _ in items:
        sib.setdefault(id(e.T), {})[id(e)] = em[id(e)]
    rw = {}
    for grp in sib.values():
        v = np.array(list(grp.values()))
        z = (v - v.mean()) / (v.std() + 1e-6) if len(v) > 1 else np.zeros(1)
        sm = np.exp(z - z.max())
        for k, x in zip(grp, sm / sm.sum() * len(v)):
            rw[k] = float(x)
    return np.array([rw[k] for k in eid])


def item_weights(a, items, g):
    """Per-item F-loss weights (mean 1 = plain average). OPD-V: visual gain delta+ / n_eff (delta > 0 only);
    Med-OPD: token weight 0.5 + 0.5 x normalised gain, x sibling-episode trajectory weight."""
    n = len(items)
    if a.baseline == "opdv":
        return g * n / max(1, int((g > 0).sum()))
    if a.baseline == "medopd":
        return (0.5 + 0.5 * (g * n / g.sum() if g.sum() > 0 else np.ones(n))) * sibling_weights(items, g)
    return np.ones(n)


# ----------------------------------------------------------------------------------------------- F / R / N losses
def f_loss(a, P, pix, ema, items):
    """F-turn distillation. Teacher view by --baseline: none / rkl / grpo -> teacher_field_view (--field-view);
    opsd / medopd -> own field + label hint; vigos -> own field, frozen initial teacher. opdv / medopd add a degraded
    view (black rectangle / pixelation) whose log-prob gap on the student's answer weights the item."""
    st, out = P.st, []
    D = yes_no_ids(st)
    tem = a.ema0 if a.baseline == "vigos" else ema
    lpTs, g = [], []
    st.model.eval()
    with torch.no_grad(), tem:
        for e, nd, s in items:
            y = field_label(e.T, nd)
            if a.baseline in ("opsd", "medopd"):
                tv = f_prompt(e, pix, nd, hint=y == 1)
            elif a.baseline == "vigos":
                tv = f_prompt(e, pix, nd)
            else:
                tv = teacher_field_view(a, P, pix, e, nd, y)
            _, lpT = P.f([st.tokenize(tv)], full=True)
            if a.eps_f > 0:
                lpT = yes_no_target(a, lpT[0], D, y, a.eps_f)[None]
            gi = 1.0
            if a.baseline in ("opdv", "medopd"):
                k = 0 if s > 0 else 1
                aux = map_images(tv, blackout(a.orng, a.omask), last=True) if a.baseline == "opdv" \
                    else map_images(tv, pixelate)
                lpA = P.f([st.tokenize(aux)], full=True)[1]
                gi = max(float(group_logprobs(lpT[0], D["yn"])[k] - group_logprobs(lpA[0], D["yn"])[k]), 0.0)
            lpTs.append(lpT)
            g.append(gi)
    w = item_weights(a, items, np.array(g))
    st.model.train()
    for (e, nd, _), lpT, wi in zip(items, lpTs, w):
        y = field_label(e.T, nd)
        sS, lpS = P.f([st.tokenize(f_prompt(e, pix, nd))], full=True)
        d = divergence(a, lpT, lpS).sum()
        if a.ace > 0:
            d = d + ace(a, lpS[0], D["yn"], 0 if y == 1 else 1)
        (a.wf * float(wi) * d / len(items)).backward()
        out.append((float(d.detach()), float((float(sS[0].detach()) > 0) == (y == 1))))
    return out


def r_loss(a, P, pix, ema, eps):
    """R-turn distillation: the EMA teacher reads the report with the reference annotation (diagnosis, stage,
    largest lesion); eps_R > 0 replaces its D / G answer by the verified target with r = 1[y] / -|g - g*| / 3."""
    st, out = P.st, []
    D = yes_no_ids(st)
    for e in eps:
        T, tot = e.T, 0.0
        for q, kind in ((DQ, "d"), (GQ, "g")):
            if kind == "g" and T.g < 0:
                continue
            st.model.eval()
            with torch.no_grad(), (a.ema0 if a.baseline == "vigos" else ema):
                tt = [st.tokenize(r_prompt(e, pix, q, hint=True))]
                lpT = P.f(tt, full=True)[1][0] if kind == "d" else P.g(tt, full=True)[1][0]
            if a.eps_r > 0:
                if kind == "d":
                    lpT = yes_no_target(a, lpT, D, T.y, a.eps_r)
                else:
                    m = normalize(group_logprobs(lpT, P.gids).cpu().numpy(), np.ones(4, bool))
                    qq, _ = verified_target(m, [0, 1, 2, 3], -np.abs(np.arange(4) - T.g) / 3.0, a, a.eps_r)
                    lpT = full_vocab_logprobs(qq, [g[0] for g in P.gids], lpT)
            st.model.train()
            ts = [st.tokenize(r_prompt(e, pix, q))]
            lpS = P.f(ts, full=True)[1][0] if kind == "d" else P.g(ts, full=True)[1][0]
            d = divergence(a, lpT[None], lpS[None]).sum()
            if a.ace > 0:
                d = d + (ace(a, lpS, D["yn"], 0 if T.y == 1 else 1) if kind == "d" else ace(a, lpS, P.gids, T.g))
            (a.wr * d / len(eps)).backward()
            tot += float(d.detach())
        out.append(tot)
    return out


def n_loss(a, P, pix, items, ce):
    """N-turn loss on (state, target q [NA], valid mask): CE (S1 behaviour cloning) or divergence to q (S2)."""
    P.st.model.train()
    out = []
    k = max(1, min(a.upd, len(items)))                    # --upd k: k optimizer updates per step (last one in train)
    order = np.random.permutation(len(items)) if k > 1 else np.arange(len(items))
    for ci, idx in enumerate(np.array_split(order, k)):
        for i in idx:
            s0, q, ok = items[i]
            lz = P.n([P.st.tokenize(n_prompt(s0, pix))], ok[None])[0]
            qt = torch.as_tensor(q, device=lz.device, dtype=torch.float32)
            if ce:
                loss = -(qt * lz.clamp_min(-1e4)).sum()
            else:
                loss = divergence(a, qt.clamp_min(1e-30).log(), lz)
            (a.wn * loss / len(idx)).backward()
            out.append(float(loss.detach()))
        if ci < k - 1:
            a.upd_fn()
            P.st.model.train()
    return out
