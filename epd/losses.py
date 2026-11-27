"""Policy losses. S2 per-turn distillation (N / F / R; teacher = EMA copy of the student with a privileged view; EPD
replaces the teacher distribution by its verified target inside a KL budget eps_N / eps_F / eps_R), the OPD-family
baselines, S1 behaviour cloning (N-turn cross-entropy), and the outcome-RL baselines GRPO / GiGPO."""
from __future__ import annotations

import numpy as np
import torch

from .model import (Prompt, Segment, div_jsd, div_rkl, div_fkl, full_vocab_logprobs, group_logprobs, logp_label,
                    normalize, yes_no_ids)
from .prompts import DIAG_Q, STAGE_Q, f_prompt, n_prompt, pair_prompt, r_prompt
from .targets import verified_target
from .world import field_label


def f_items(args, episodes, rng):
    """F turns to distill: labelled scan / 10x / 40x findings, uncertain ones (|s| <= 2) first, up to n_f per step."""
    it = [(e, nd, s) for e in episodes for nd, s, _ in e.fnd if e.T.lvl(nd) >= 2 and field_label(e.T, nd) >= 0]
    unc = [x for x in it if abs(x[2]) <= 2]
    rest = [x for x in it if abs(x[2]) > 2]
    pick = [unc[i] for i in rng.permutation(len(unc))] + [rest[i] for i in rng.permutation(len(rest))]
    return pick[:args.nf]


def teacher_field_view(args, policy, pixels, e, nd, y):
    """Teacher F view: the field + one executable child. evidence: the privileged evidence child; reachable: the
    child among {evidence, label-free prior, already read} whose combined view the student itself reads best for y."""
    T = e.T
    L = T.lvl(nd)
    if L in (3, 4):
        c = nd[1] if L == 4 else T.leaf_of(nd)
        seen = [n[2] for n, _, _ in e.fnd if n[0] == "z" and n[1] == c]
        cand = [t for t in dict.fromkeys([int(T.orc[c]), int(np.argmax(T.hz[c])), *seen]) if T.ok[c, t]]
        views = [f_prompt(e, pixels, ("z", c, t)) for t in cand]
    else:
        lv = list(T.leaves(nd))
        evc = max(lv, key=lambda c: T.lam[c]) if y == 1 else max(lv, key=lambda c: T.s.r1[c])
        seen = [T.leaf_of(n) for n, _, _ in e.fnd if T.lvl(n) == 3 and T.leaf_of(n) in lv]
        cand = list(dict.fromkeys([evc, max(lv, key=lambda c: T.hv[c]), *seen]))
        img = T.image(pixels, nd)
        views = [pair_prompt(img, T.mpp(nd), T.image(pixels, T.leaf_node(c)), float(T.mpp1[c]), "medium-power field")
                 for c in cand]
    if not views:
        return f_prompt(e, pixels, nd)
    if args.field_view == "evidence" or len(views) == 1:
        return views[0]
    s = policy.f([policy.student.tokenize(v) for v in views]).cpu().numpy()
    return views[int(np.argmax([logp_label(v, y) for v in s]))]


def yes_no_target(args, lpT, D, y, eps):
    """Teacher Yes/No distribution -> verified target with the label return 1[answer = y] (KL budget eps)."""
    m = normalize(group_logprobs(lpT, D["yn"]).cpu().numpy(), np.ones(2, bool))
    qq, _ = verified_target(m, [0, 1], np.array([float(y == 1), float(y == 0)]), args, eps)
    return full_vocab_logprobs(qq, D["ync"], lpT)


def ace(args, lpS, ids, k):
    """--ace w: answer cross-entropy on the student's distribution over the option groups."""
    return -args.ace * torch.log_softmax(group_logprobs(lpS, ids), -1)[..., k].sum()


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


def divergence(args, lpT, lpS):
    """RKL-OPD / Med-OPD: reverse KL; ViGOS: forward KL; otherwise JSD (weight 0.5)."""
    if args.baseline in ("rkl", "medopd"):
        return div_rkl(lpT, lpS)
    return div_fkl(lpT, lpS) if args.baseline == "vigos" else div_jsd(lpT, lpS)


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


def item_weights(args, items, g):
    """Per-item F-loss weights (mean 1 = plain average). OPD-V: visual gain delta+ / n_eff (delta > 0 only);
    Med-OPD: token weight 0.5 + 0.5 x normalised gain, x sibling-episode trajectory weight."""
    n = len(items)
    if args.baseline == "opdv":
        return g * n / max(1, int((g > 0).sum()))
    if args.baseline == "medopd":
        return (0.5 + 0.5 * (g * n / g.sum() if g.sum() > 0 else np.ones(n))) * sibling_weights(items, g)
    return np.ones(n)


# ----------------------------------------------------------------------------------------------- F / R / N losses
def f_loss(args, policy, pixels, ema, items):
    """F-turn distillation. Teacher view by --baseline: none / rkl / grpo -> teacher_field_view (--field-view);
    opsd / medopd -> own field + label hint; vigos -> own field, frozen initial teacher. opdv / medopd add a degraded
    view (black rectangle / pixelation) whose log-prob gap on the student's answer weights the item."""
    student, out = policy.student, []
    D = yes_no_ids(student)
    tem = args.ema0 if args.baseline == "vigos" else ema
    lpTs, g = [], []
    student.model.eval()
    with torch.no_grad(), tem:
        for e, nd, s in items:
            y = field_label(e.T, nd)
            if args.baseline in ("opsd", "medopd"):
                tv = f_prompt(e, pixels, nd, hint=y == 1)
            elif args.baseline == "vigos":
                tv = f_prompt(e, pixels, nd)
            else:
                tv = teacher_field_view(args, policy, pixels, e, nd, y)
            _, lpT = policy.f([student.tokenize(tv)], full=True)
            if args.eps_f > 0:
                lpT = yes_no_target(args, lpT[0], D, y, args.eps_f)[None]
            gi = 1.0
            if args.baseline in ("opdv", "medopd"):
                k = 0 if s > 0 else 1
                aux = map_images(tv, blackout(args.orng, args.omask), last=True) if args.baseline == "opdv" \
                    else map_images(tv, pixelate)
                lpA = policy.f([student.tokenize(aux)], full=True)[1]
                gi = max(float(group_logprobs(lpT[0], D["yn"])[k] - group_logprobs(lpA[0], D["yn"])[k]), 0.0)
            lpTs.append(lpT)
            g.append(gi)
    w = item_weights(args, items, np.array(g))
    student.model.train()
    for (e, nd, _), lpT, wi in zip(items, lpTs, w):
        y = field_label(e.T, nd)
        sS, lpS = policy.f([student.tokenize(f_prompt(e, pixels, nd))], full=True)
        d = divergence(args, lpT, lpS).sum()
        if args.ace > 0:
            d = d + ace(args, lpS[0], D["yn"], 0 if y == 1 else 1)
        (args.wf * float(wi) * d / len(items)).backward()
        out.append((float(d.detach()), float((float(sS[0].detach()) > 0) == (y == 1))))
    return out


def r_loss(args, policy, pixels, ema, episodes):
    """R-turn distillation: the EMA teacher reads the report with the reference annotation (diagnosis, stage,
    largest lesion); eps_R > 0 replaces its D / G answer by the verified target with r = 1[y] / -|g - g*| / 3."""
    student, out = policy.student, []
    D = yes_no_ids(student)
    for e in episodes:
        T, tot = e.T, 0.0
        for q, kind in ((DIAG_Q, "d"), (STAGE_Q, "g")):
            if kind == "g" and T.g < 0:
                continue
            student.model.eval()
            with torch.no_grad(), (args.ema0 if args.baseline == "vigos" else ema):
                tt = [student.tokenize(r_prompt(e, pixels, q, hint=True))]
                lpT = policy.f(tt, full=True)[1][0] if kind == "d" else policy.g(tt, full=True)[1][0]
            if args.eps_r > 0:
                if kind == "d":
                    lpT = yes_no_target(args, lpT, D, T.y, args.eps_r)
                else:
                    m = normalize(group_logprobs(lpT, policy.gids).cpu().numpy(), np.ones(4, bool))
                    qq, _ = verified_target(m, [0, 1, 2, 3], -np.abs(np.arange(4) - T.g) / 3.0, args, args.eps_r)
                    lpT = full_vocab_logprobs(qq, [g[0] for g in policy.gids], lpT)
            student.model.train()
            ts = [student.tokenize(r_prompt(e, pixels, q))]
            lpS = policy.f(ts, full=True)[1][0] if kind == "d" else policy.g(ts, full=True)[1][0]
            d = divergence(args, lpT[None], lpS[None]).sum()
            if args.ace > 0:
                d = d + (ace(args, lpS, D["yn"], 0 if T.y == 1 else 1) if kind == "d"
                         else ace(args, lpS, policy.gids, T.g))
            (args.wr * d / len(episodes)).backward()
            tot += float(d.detach())
        out.append(tot)
    return out


def n_loss(args, policy, pixels, items, ce):
    """N-turn loss on (state, target q [N_ACTIONS], valid mask): CE (S1 behaviour cloning) or divergence to q (S2)."""
    policy.student.model.train()
    out = []
    k = max(1, min(args.upd, len(items)))                    # --upd k: k optimizer updates per step (last one in train)
    order = np.random.permutation(len(items)) if k > 1 else np.arange(len(items))
    for ci, idx in enumerate(np.array_split(order, k)):
        for i in idx:
            s0, q, ok = items[i]
            lz = policy.n([policy.student.tokenize(n_prompt(s0, pixels))], ok[None])[0]
            qt = torch.as_tensor(q, device=lz.device, dtype=torch.float32)
            if ce:
                loss = -(qt * lz.clamp_min(-1e4)).sum()
            else:
                loss = divergence(args, qt.clamp_min(1e-30).log(), lz)
            (args.wn * loss / len(idx)).backward()
            out.append(float(loss.detach()))
        if ci < k - 1:
            args.upd_fn()
            policy.student.model.train()
    return out


# ----------------------------------------------------------------------------------------------- GRPO / GiGPO
def reward(args, e):
    """Outcome reward of an episode: correct diagnosis + 0.5 x stage closeness (+ lesion-field term) - read cost."""
    T = e.T
    r = float((e.rD > 0) == (T.y == 1))
    if T.g >= 0:
        r += 0.5 * (1 - abs(int(np.argmax(e.rG)) - T.g) / 3)
    if args.grew > 0 and T.y == 1:    # abnormality reward: distinct tumour fields read (cap 4)
        r += args.grew * min(1.0, len({nd for nd, _, _ in e.fnd if field_label(T, nd) == 1}) / 4)
    return r - args.gview * e.used


def state_key(s):
    return (id(s.T), tuple(s.stack), frozenset(s.read), frozenset(s.cnt.items()), frozenset(s.closed.items()), s.used)


def step_advantage(rec, R, gam=0.95):
    """GiGPO step-level advantage A_S: anchor groups = identical agent states met in different rollouts of a slide;
    within a group the discounted return gam^(n_i - 1 - t) R_i is normalized (singleton groups: A_S = 0)."""
    by: dict = {}
    for j, (i, *_r) in enumerate(rec):
        by.setdefault(i, []).append(j)
    ret = np.zeros(len(rec))
    for i, js in by.items():
        n = len(js)
        for t, j in enumerate(js):
            ret[j] = gam ** (n - 1 - t) * R[i]
    grp: dict = {}
    for j, (_i, s, *_r) in enumerate(rec):
        grp.setdefault(state_key(s), []).append(j)
    a_s = np.zeros(len(rec))
    multi = 0
    for js in grp.values():
        if len(js) < 2:
            continue
        multi += len(js)
        g = ret[js]
        if g.std() > 1e-8:
            a_s[js] = (g - g.mean()) / (g.std() + 1e-6)
    return a_s, {"anchor_frac": multi / max(len(rec), 1), "n_groups": sum(len(v) > 1 for v in grp.values())}


def pg_loss(args, policy, pixels, rec, sel, adv, R):
    """GRPO: -A * log pi(a_t) over the sampled N turns, A = A_E(episode) [+ w A_S(state) with --gigpo w]."""
    a_s, stats = step_advantage(rec, R) if args.gigpo > 0 else (np.zeros(len(rec)), {})
    policy.student.model.train()
    out, used = [], []
    for i, js in sel.items():
        for j in js:
            A = float(adv[i]) + args.gigpo * float(a_s[j])
            if abs(A) < 1e-8:
                continue
            _, s0, _, ax = rec[j]
            lz = policy.n([policy.student.tokenize(n_prompt(s0, pixels))], s0.valid()[None])[0]
            loss = -A * lz[ax] / (len(js) * len(sel))
            (args.wn * loss).backward()
            out.append(float(lz[ax].detach()))
            used.append(abs(float(a_s[j])) > 0)
    if args.gigpo > 0:
        stats["sel_step_frac"] = float(np.mean(used)) if used else 0.0
    return out, stats
