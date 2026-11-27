"""Training and evaluation entry point (paper Sec. 4-5).

S1 (--phase s1): behaviour cloning of the label-free scripted pathologist with DAgger mixing, plus F / R distillation.
S2 (--phase s2): on-policy distillation from the privileged EMA teacher. --eps-n / --eps-f / --eps-r > 0 replace the
teacher's N / F / R distributions by verified targets inside a KL budget (EPD); all zero = plain privileged OPD.
--baseline selects the OPD-family transfers (OPSD, OPD-V, ViGOS, RKL-OPD, Med-OPD); --nav grpo the outcome-RL
baselines (GRPO, --gigpo w for GiGPO). --steps 0 evaluates an adapter (or a zero-shot vLLM model with --vllm).
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import c16_split, c16_stages, c17_meta, c17_slides
from .evaluate import evaluate, fuse_x
from .losses import f_items, f_loss, field_label, n_loss, r_loss
from .model import EMATeacher, build_student, load_adapter
from .pixels import Pixels
from .policy import Perception, Policy, run, script_action
from .prompts import n_prompt
from .targets import pick_states, teacher_n, verify_n
from .world import Episode, SlideTree

CAL: collections.deque = collections.deque(maxlen=3)    # F scores on negative training slides (last 3 steps)
FUS: collections.deque = collections.deque(maxlen=480)  # (fusion features, y) of recent training episodes


# ----------------------------------------------------------------------------------------------- S1 / RL targets
def smooth_target(ok, k, ls):
    """Label-smoothed one-hot on action k over the valid moves."""
    q = ls * ok / ok.sum()
    q[k] += 1 - ls
    return q


def reward(a, e):
    """Outcome reward of an episode: correct diagnosis + 0.5 x stage closeness (+ lesion-field term) - read cost."""
    T = e.T
    r = float((e.rD > 0) == (T.y == 1))
    if T.g >= 0:
        r += 0.5 * (1 - abs(int(np.argmax(e.rG)) - T.g) / 3)
    if a.grew > 0 and T.y == 1:    # abnormality reward: distinct tumour fields read (cap 4)
        r += a.grew * min(1.0, len({nd for nd, _, _ in e.fnd if field_label(T, nd) == 1}) / 4)
    return r - a.gview * e.used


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


def pg_loss(a, P, pix, rec, sel, adv, R):
    """GRPO: -A * log pi(a_t) over the sampled N turns, A = A_E(episode) [+ w A_S(state) with --gigpo w]."""
    a_s, st = step_advantage(rec, R) if a.gigpo > 0 else (np.zeros(len(rec)), {})
    P.st.model.train()
    out, used = [], []
    for i, js in sel.items():
        for j in js:
            A = float(adv[i]) + a.gigpo * float(a_s[j])
            if abs(A) < 1e-8:
                continue
            _, s0, _, ax = rec[j]
            lz = P.n([P.st.tokenize(n_prompt(s0, pix))], s0.valid()[None])[0]
            loss = -A * lz[ax] / (len(js) * len(sel))
            (a.wn * loss).backward()
            out.append(float(lz[ax].detach()))
            used.append(abs(float(a_s[j])) > 0)
    if a.gigpo > 0:
        st["sel_step_frac"] = float(np.mean(used)) if used else 0.0
    return out, st


# ----------------------------------------------------------------------------------------------- one training step
def train_step(a, P, pix, ema, tp, tn, rng, ds, step):
    """Roll out K episodes on each of `slides` sampled slides (half positive), then accumulate N / F / R losses."""
    t0 = time.time()
    nb = a.slides // 2
    sl = [tp[i] for i in rng.choice(len(tp), nb, replace=False)] + \
         [tn[i] for i in rng.choice(len(tn), a.slides - nb, replace=False)]
    eps = [Episode(T, a.budget) for T in sl for _ in range(a.K)]
    rec: list = []
    beta = 1.0
    if a.phase == "s1":                                  # DAgger: the script acts w.p. 1 - beta (rounds split steps)
        bs_ = [float(x) for x in a.betas.split(",")]
        beta = bs_[min(len(bs_) - 1, (step - 1) * len(bs_) // max(a.steps, 1))]
    run(P, pix, eps, "sample", rng, rec=rec, bs=a.bs, beta=beta)
    CAL.append(np.array([s for e in eps if e.T.y == 0 for _, s, _ in e.fnd] or [np.nan]))
    FUS.extend((fuse_x(e), int(e.T.y)) for e in eps)
    ds.add(eps)
    st = {"beta": beta, "used": float(np.mean([e.used for e in eps])), "turns": float(np.mean([e.turns for e in eps])),
          "accD": float(np.mean([(e.rD > 0) == (e.T.y == 1) for e in eps])),
          "accG": float(np.mean([int(np.argmax(e.rG)) == e.T.g for e in eps if e.T.g >= 0])),
          "nN": len(rec), "t_roll": round(time.time() - t0)}
    sel = pick_states(a, rec, rng)
    js = [j for v in sel.values() for j in v]
    t1 = time.time()
    if a.phase == "s1":
        items = []
        for j in js:
            s0 = rec[j][1]
            ok = s0.valid()
            items.append((s0, smooth_target(ok, script_action(s0), a.ls), ok))
        st["agree"] = float(np.mean([int(np.argmax(rec[j][2])) == int(np.argmax(q)) for j, (_, q, _) in zip(js, items)]))
        st["n_loss"] = float(np.mean(n_loss(a, P, pix, items, ce=True)))
    elif a.nav == "opd":
        mT = dict(zip(js, teacher_n(a, P, pix, a.ema0 if a.baseline == "vigos" else ema, [rec[j][1] for j in js], ds)))
        st["t_teach"] = round(time.time() - t1)
        q, vs = verify_n(a, P, pix, rec, sel, mT, ds, rng)
        st["t_ver"] = round(time.time() - t1) - st["t_teach"]
        for k, v in vs.items():
            st[k] = float(np.mean(v)) if isinstance(v, list) and v else (float(v) if not isinstance(v, list) else 0.0)
        st["agree_T"] = float(np.mean([int(np.argmax(rec[j][2])) == int(np.argmax(mT[j])) for j in js]))
        st["n_loss"] = float(np.mean(n_loss(a, P, pix, [(rec[j][1], q[j], rec[j][1].valid()) for j in js], ce=False)))
    else:                                                # grpo / gigpo: advantage normalized over the K rollouts
        R = np.array([reward(a, e) for e in eps])
        adv = np.zeros(len(eps))
        for s in range(len(sl)):
            g = R[s * a.K:(s + 1) * a.K]
            adv[s * a.K:(s + 1) * a.K] = (g - g.mean()) / (g.std() + 1e-6)
        st["R"] = float(R.mean())
        lo, gs = pg_loss(a, P, pix, rec, sel, adv, R)
        st["n_loss"] = float(np.mean(lo or [0.0]))
        st.update(gs)
    t2 = time.time()
    st["t_n"] = round(t2 - t1)
    if a.wf > 0:
        fi = [x for e in eps for x in f_items(a, [e], rng)]
        fo = f_loss(a, P, pix, ema, fi) if fi else []
        st["f_loss"] = float(np.mean([x[0] for x in fo])) if fo else 0.0
        st["f_acc"] = float(np.mean([x[1] for x in fo])) if fo else 0.0
        st["nF"] = len(fi)
    t3 = time.time()
    st["t_f"] = round(t3 - t2)
    if a.wr > 0:
        st["r_loss"] = float(np.mean(r_loss(a, P, pix, ema, eps)))
    st["t_r"] = round(time.time() - t3)
    for T in sl:
        T.drop_images()
    return st


# ----------------------------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B = argparse.BooleanOptionalAction
    g = ap.add_argument_group("paths")
    g.add_argument("--out", required=True, help="run directory (args.json, log.jsonl, adapter/, traj_*.jsonl)")
    g.add_argument("--cache", required=True, help="episode cache (see epd/data.py)")
    g.add_argument("--slides-json", default="data/slides.json", help="slide id -> (dataset, WSI file name)")
    g.add_argument("--c16-images", default="", help="CAMELYON16 WSI directory")
    g.add_argument("--c17-images", default="", help="CAMELYON17 WSI directory")
    g.add_argument("--c17-root", default="", help="CAMELYON17 data dir with stages.csv and evaluation/evaluate.py")
    g.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    g.add_argument("--reader-adapter", default="", help="warm-start field reader S0 (merged into the base)")
    g.add_argument("--adapter", default="", help="initial policy LoRA (the S1 adapter for S2 arms; eval: trained run)")
    g = ap.add_argument_group("method")
    g.add_argument("--phase", choices=["s1", "s2"], default="s2")
    g.add_argument("--nav", choices=["opd", "grpo"], default="opd", help="N-turn learning signal in S2")
    g.add_argument("--hint", choices=["cap", "lesion", "label"], default="cap",
                   help="privileged N-turn teacher view: CAP moves (EPD) / largest unread lesion / slide label")
    g.add_argument("--baseline", choices=["none", "opsd", "opdv", "vigos", "rkl", "medopd"], default="none",
                   help="OPD-family transfer: F-turn teacher view, item weights and divergence")
    g.add_argument("--eps-n", type=float, default=0.3, help="mean KL budget per verified N turn (0 = teacher m_t)")
    g.add_argument("--eps-max", type=float, default=1.0, help="cap of the per-turn budget eps_t")
    g.add_argument("--radius-alloc", choices=["g2", "uniform"], default="g2", help="eps_t ~ g_t^2 or uniform")
    g.add_argument("--delta", type=float, default=0.02, help="advantage span below which a turn keeps the teacher")
    g.add_argument("--baseline-mix", type=float, default=0.2, help="weight of the teacher mean in the baseline")
    g.add_argument("--eps-f", type=float, default=0.3, help="KL budget of the F-turn verified target")
    g.add_argument("--eps-r", type=float, default=0.3, help="KL budget of the R-turn verified target")
    g.add_argument("--field-view", choices=["reachable", "evidence"], default="reachable", help="F-turn teacher view")
    g.add_argument("--branch-return", choices=["report", "cov"], default="report")
    g.add_argument("--n-distill", type=int, default=8, help="N turns distilled per trajectory (incl. the last)")
    g.add_argument("--n-verify", type=int, default=4, help="N turns verified per trajectory (incl. the last)")
    g.add_argument("--horizon", type=int, default=4, help="reads per verification branch and CAP horizon h")
    g.add_argument("--cap-temp", type=float, default=0.1, help="CAP softmax temperature")
    g.add_argument("--ema-rate", type=float, default=0.05, help="EMA teacher rate omega")
    g.add_argument("--ace", type=float, default=0.3, help="answer cross-entropy weight on F / R turns")
    g.add_argument("--nf", type=int, default=4, help="F-turn loss items per trajectory")
    g.add_argument("--wn", type=float, default=1.0)
    g.add_argument("--wf", type=float, default=1.0)
    g.add_argument("--wr", type=float, default=1.0)
    g.add_argument("--ls", type=float, default=0.1, help="S1 label smoothing")
    g.add_argument("--betas", default="0.5,0.75", help="S1 DAgger beta per round (rounds split the steps)")
    g.add_argument("--omask", type=float, default=0.5, help="OPD-V black-rectangle side fraction")
    g.add_argument("--gview", type=float, default=0.002, help="GRPO per-read cost")
    g.add_argument("--grew", type=float, default=0.0, help="GRPO lesion-field reward weight")
    g.add_argument("--gigpo", type=float, default=0.0, help="GiGPO step-advantage weight w (with --nav grpo)")
    g = ap.add_argument_group("environment")
    g.add_argument("--budget", type=int, default=64, help="reading budget B")
    g.add_argument("--survey", type=int, default=16, help="opening survey: read the k leaves with the top probe prior")
    g.add_argument("--min-stop", type=int, default=4, help="S is legal only after this many reads")
    g.add_argument("--probe-prior", action=B, default=True, help="R prompt lists the probe prior of the read fields")
    g.add_argument("--option-text", action=B, default=True, help="N prompt lists label-free facts per option")
    g.add_argument("--valid-boxes", action=B, default=True, help="lettered boxes mark valid moves only")
    g.add_argument("--mtau", default="auto", help="reporting threshold: auto = --mq quantile of negative training "
                   "F scores, '' = 0, or a number")
    g.add_argument("--mq", type=float, default=0.995)
    g = ap.add_argument_group("optimization")
    g.add_argument("--slides", type=int, default=8, help="slides per step (half positive)")
    g.add_argument("--K", type=int, default=2, help="rollouts per slide")
    g.add_argument("--steps", type=int, default=45)
    g.add_argument("--upd", type=int, default=2, help="optimizer updates per step on the N-turn loss")
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--lora-r", type=int, default=64)
    g.add_argument("--bs", type=int, default=16)
    g.add_argument("--seed", type=int, default=7)
    g = ap.add_argument_group("evaluation")
    g.add_argument("--eval-every", type=int, default=15)
    g.add_argument("--dev-n", type=int, default=24, help="development slides evaluated during training (C16 dev split)")
    g.add_argument("--eval-set", choices=["c16", "c17"], default="c16")
    g.add_argument("--eval-split", choices=["dev", "test"], default="test", help="C16 final evaluation slides")
    g.add_argument("--eval-B", default="", help="final evaluation budgets, e.g. 32,64,96 (default --budget)")
    g.add_argument("--eval-shard", default="", help="C17: 'i/N' patient-level shard (merge with python -m epd.c17)")
    g.add_argument("--max-slides", type=int, default=0, help="smoke test: cap dev / eval slides")
    g.add_argument("--vllm", default="", help="zero-shot model dir served by vLLM (evaluation only)")
    g.add_argument("--tp", type=int, default=1, help="--vllm tensor parallel size")
    g.add_argument("--vllm-len", type=int, default=16384, help="--vllm max_model_len")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    Episode.survey, Episode.rprior, Episode.min_stop = a.survey, a.probe_prior, a.min_stop
    Episode.vbox, Episode.otext = a.valid_boxes, a.option_text
    Episode.mt = float(a.mtau) if a.mtau not in ("", "auto") else None
    if a.vllm:
        a.steps = 0
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "args.json").write_text(json.dumps(vars(a), indent=1))
    logf = open(d / "log.jsonl", "a")

    def log(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps(rec), flush=True)

    torch.set_num_threads(8)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    stages = c16_stages(a.cache)
    tree = lambda s: SlideTree(s, stages.get(s.sid))  # noqa: E731
    tr, dv, te = c16_split(a.cache)
    fit = [tree(s) for s in tr if s.label is not None and s.zok.any()]
    evt = [tree(s) for s in dv if s.label is not None and s.zok.any()]
    tp, tn = [t for t in fit if t.y == 1], [t for t in fit if t.y == 0]
    vr = np.random.default_rng(0)
    vp, vn = [t for t in evt if t.y == 1], [t for t in evt if t.y == 0]
    dev = [vp[i] for i in vr.choice(len(vp), min(len(vp), a.dev_n // 2), replace=False)] + \
          [vn[i] for i in vr.choice(len(vn), min(len(vn), a.dev_n - a.dev_n // 2), replace=False)]
    if a.eval_split == "test":                      # train on C16 train, select on C16 dev, report on C16 test
        evt = [tree(s) for s in te]
        vp = [t for t in evt if t.y == 1]
    if a.eval_set == "c17":                         # external test: no dev evaluation
        a.c17_meta = c17_meta(a.cache)
        evt, dev = [SlideTree(s, a.c17_meta[s.sid]) for s in c17_slides(a.cache, a.eval_shard)], []
        vp = [t for t in evt if t.y == 1]
    if a.max_slides:
        evt, dev = evt[:a.max_slides], dev[:a.max_slides]
    log({"event": "data", "fit_pos": len(tp), "fit_neg": len(tn), "eval": len(evt), "eval_pos": len(vp),
         "dev": len(dev), "stage": {str(k): sum(t.g == k for t in evt) for k in (-1, 0, 1, 2, 3)}})
    pix = Pixels(a.slides_json, {"c16": a.c16_images, "c17": a.c17_images})
    if a.vllm:
        from .zeroshot import VLLMPolicy
        P, params, st = VLLMPolicy(a.vllm, a.tp, a.vllm_len), [], None
    else:
        st = build_student(a.base_model, a.reader_adapter or None, a.lora_r)
        if a.adapter:
            load_adapter(st, a.adapter)
        P = Policy(st)
        params = [p for p in st.model.parameters() if p.requires_grad]
    ema = EMATeacher(params, a.ema_rate)
    a.ema0 = EMATeacher(params, 0.0) if a.baseline == "vigos" else None   # ViGOS: frozen copy of the initial policy
    a.orng = np.random.default_rng(a.seed + 1000)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0) if params else None
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5)) if params else None
    erng = np.random.default_rng(1)
    ds = Perception()
    Bs = [int(x) for x in (a.eval_B or str(a.budget)).split(",")]

    def upd_fn():
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        ema.update()
    a.upd_fn = upd_fn

    def checkpoint_eval(step, final):
        if a.mtau == "auto" and CAL:
            Episode.mt = float(np.nanquantile(np.concatenate(CAL), a.mq))
        if a.mtau:
            log({"event": "cal", "step": step, "mtau": Episode.mt, "ncal": int(sum(len(c) for c in CAL))})
        if dev:
            log({"event": "dev", "step": step, **evaluate(a, P, pix, dev, a.budget, d, f"dev_s{step}", erng, FUS)})
        if final:
            for B in Bs:
                nm = f"s{step}" if B == a.budget else f"greedy_B{B}_s{step}"
                log({"event": "eval", "step": step, **evaluate(a, P, pix, evt, B, d, nm, erng, FUS)})

    if a.steps == 0:
        checkpoint_eval(0, True)
    for step in range(1, a.steps + 1):
        t0 = time.time()
        rec = train_step(a, P, pix, ema, tp, tn, rng, ds, step)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        ema.update()
        log({"event": "step", "step": step, "grad_norm": gn, "sec": round(time.time() - t0, 1), **rec,
             "ds": {str(L): [round(float(x), 3) for x in ds.w[L]] for L in ds.w}})
        if step % a.eval_every == 0 or step == a.steps:
            st.model.save_pretrained(str(d / "adapter"))
            checkpoint_eval(step, step == a.steps)
    log({"event": "done"})


if __name__ == "__main__":
    main()
