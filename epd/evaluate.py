"""Evaluation: greedy episodes, per-slide rows (traj_<name>.jsonl), slide / stage / localization metrics, and the
label-free fusion readout fit on recent training episodes."""
from __future__ import annotations

import json
import time

import numpy as np

from .policy import chunks, run, script_action
from .world import JUMP0, PAN0, TOP, UP, Episode, field_label


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def qwk(t, p, k=4):
    """Quadratic-weighted Cohen kappa over k ordered classes."""
    t, p = np.asarray(t, int), np.asarray(p, int)
    if len(t) < 2:
        return float("nan")
    C = np.zeros((k, k))
    for x, y in zip(t, p):
        C[x, y] += 1
    w = (np.arange(k)[:, None] - np.arange(k)[None]) ** 2 / (k - 1) ** 2
    E = np.outer(C.sum(1), C.sum(0)) / C.sum()
    return float(1 - (w * C).sum() / max((w * E).sum(), 1e-12))


def stage_of(d, pos):
    """Stage from a measured focus diameter d (mm): N / ITC < 0.2 / micro < 2 / macro."""
    return 0 if not pos else (1 if d < 0.2 else (2 if d < 2.0 else 3))


def fuse_x(e):
    """Label-free fusion features of one episode: report D, mean of the top-3 findings, max leaf-view prior over the
    leaves the agent read (probe on already-read views, no extra reads), max low-power probe."""
    T, cs = e.T, set()
    for nd, _, _ in e.fnd:
        if nd[0] == "z":
            cs.add(nd[1])
        elif T.lvl(nd) == 3 and T.leaf_of(nd) is not None:
            cs.add(T.leaf_of(nd))
    hz = [float(T.hz[c][T.ok[c]].max()) for c in cs if T.ok[c].any()]
    top = sorted(s for _, s, _ in e.fnd)[-3:]
    return [float(e.rD), float(np.mean(top)) if top else -8.0, max(hz, default=-8.0),
            float(np.max(T.hv)) if len(T.hv) else -8.0]


def fuse_fit(fus):
    """Logistic readout on standardized fusion features, fit on recent training episodes only (None if 1 class)."""
    if len(fus) < 16 or len({y for _, y in fus}) < 2:
        return None
    from sklearn.linear_model import LogisticRegression
    X, y = np.array([x for x, _ in fus], np.float64), np.array([y for _, y in fus])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=1.0, max_iter=1000).fit((X - mu) / sd, y)
    return lambda x: float(m.decision_function(((np.asarray(x, np.float64) - mu) / sd)[None])[0]), m.coef_[0]


def episode_row(e):
    """One traj_<name>.jsonl row: report, findings, reads, moves; positives add evidence hit and lesion recall."""
    T = e.T
    tau = e.tau if Episode.mt is None else Episode.mt
    hits = [(nd, s) for nd, s, _ in e.fnd if T.lvl(nd) >= 3]
    leaf = lambda nd: nd[1] if nd[0] == "z" else T.leaf_of(nd)  # noqa: E731
    dm, _ = e.measure(tau)
    r = {"sid": T.sid, "y": T.y, "g": T.g, "rD": e.rD, "rG": [float(x) for x in e.rG], "maxf": e.score(),
         "used": e.used, "turns": e.turns, "dmeas": dm, "dmeas0": e.measure()[0], "dmax": T.dmax,
         "nleaf": int(len(T.ly)), "lv": [sum(T.lvl(nd) == L for nd, _, _ in e.fnd) for L in range(5)],
         "npan": sum(PAN0 <= x < JUMP0 for x in e.hist), "njump": sum(JUMP0 <= x < UP for x in e.hist),
         "nup": sum(x == UP for x in e.hist), "ntop": sum(x == TOP for x in e.hist), "stop": int(e.stop),
         "fnd": [[list(n), s] for n, s, _ in e.fnd], "hist": e.hist, "fx": fuse_x(e)}
    if T.y == 1:
        top = max(hits, key=lambda x: x[1]) if hits else None
        r["ev_hit"] = float(top is not None and field_label(T, top[0]) == 1)
        ov = T.s.ovl
        if ov is not None and ov.size:
            cs = {leaf(nd) for nd, s in hits if s > tau}
            fl = [bool(len(cs) and (ov[list(cs), j] > 0).any()) for j in range(ov.shape[1])]
            cv = {leaf(nd) for nd, s in hits}
            fv = [bool(len(cv) and (ov[list(cv), j] > 0).any()) for j in range(ov.shape[1])]
            dia = T.diam
            r["les"] = [[float(dia[j]) if j < len(dia) else -1.0, int(f), int(v)]
                        for j, (f, v) in enumerate(zip(fl, fv))]
    return r


def summarize(rows):
    """Slide AUROC of the report score rD (and of the max finding), stage kappa, lesion recall by size, reads."""
    y = np.array([r["y"] for r in rows])
    rD, mf = np.array([r["rD"] for r in rows]), np.array([r["maxf"] for r in rows])
    out = {"n_slides": len(rows), "slide_auroc": auroc(y, rD), "maxf_slide_auroc": auroc(y, mf),
           "accD": float(np.mean((rD > 0) == (y == 1)))}
    gm = [r for r in rows if r["g"] >= 0]
    out["kappa"] = qwk([r["g"] for r in gm], [int(np.argmax(r["rG"])) for r in gm])
    out["kappa_meas"] = qwk([r["g"] for r in gm], [stage_of(r["dmeas"], r["rD"] > 0) for r in gm])
    pos = [r for r in rows if r["y"] == 1]
    out["ev_hit"] = float(np.mean([r["ev_hit"] for r in pos])) if pos else float("nan")
    les = [x for r in pos for x in r.get("les", [])]
    for nm, lo, hi in (("itc", 0, 0.2), ("micro", 0.2, 2.0), ("macro", 2.0, 1e9), ("all", -2, 1e9)):
        v = [x[1] for x in les if lo <= x[0] < hi]
        out[f"lesion_recall_{nm}"] = float(np.mean(v)) if v else float("nan")
        v = [x[2] for x in les if lo <= x[0] < hi]
        out[f"lesion_visit_{nm}"] = float(np.mean(v)) if v else float("nan")
    pg = [r for r in pos if r["g"] >= 1]
    out["diam_mae"] = float(np.mean([abs(r["dmeas"] - r["dmax"]) for r in pg])) if pg else float("nan")
    out["diam_mae0"] = float(np.mean([abs(r["dmeas0"] - r["dmax"]) for r in pg])) if pg else float("nan")
    out["stage_acc_meas"] = float(np.mean([stage_of(r["dmeas"], True) == r["g"] for r in pg])) if pg else float("nan")
    out["pix_ratio"] = float(np.mean([r["used"] / max(r["nleaf"], 1) for r in rows]))
    for k in ("used", "turns", "npan", "njump", "nup", "ntop", "stop"):
        out[k] = float(np.mean([r[k] for r in rows]))
    for L in range(1, 5):
        out[f"reads_L{L}"] = float(np.mean([r["lv"][L] for r in rows]))
    return out


def evaluate(args, policy, pixels, trees, B, d, name, rng, fus):
    """Greedy episodes with reading budget B on `trees` -> d/traj_<name>.jsonl, d/eval_<name>.npz, metrics."""
    t0 = time.time()
    rows, agree = [], []
    for ch in chunks(trees, 16):
        rec: list = []
        episodes = run(policy, pixels, [Episode(T, B) for T in ch], "greedy", rng, rec=rec, bs=args.bs)
        agree += [int(ax == script_action(s0)) for _, s0, _, ax in rec]
        rows += [episode_row(e) for e in episodes]
        for T in ch:
            T.drop_images()
    with open(d / f"traj_{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    keys = ("sid", "y", "g", "rD", "rG", "maxf", "dmeas", "used", "fx")
    np.savez(d / f"eval_{name}.npz", **{k: col(k) for k in keys})
    out = {"how": "greedy", "B": B, **summarize(rows), "sec": round(time.time() - t0)}
    if args.eval_set == "c17" and not name.startswith("dev"):
        from . import c17
        out.update(c17.metrics(rows, args.c17_meta, args.c17_root, out_dir=d, name=name))
    fz = fuse_fit(fus)
    if fz is not None:
        y = np.array([r["y"] for r in rows])
        out["fuse_auroc"] = auroc(y, np.array([fz[0](r["fx"]) for r in rows]))
        out["fuse_w"] = [round(float(w), 3) for w in fz[1]]
    if agree:
        out["script_agree"] = float(np.mean(agree))
    return out
