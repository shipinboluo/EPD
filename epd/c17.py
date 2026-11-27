"""CAMELYON17 external test (no training on C17; probes fit on C16 only).

Node stages negative / itc / micro / macro -> g 0..3; y = g > 0; bin = micro/macro 1, negative 0, ITC None (excluded
from the primary slide AUROC). Metrics: slide AUROC (bin; per centre; ITC-as-positive), node-stage QWK (report stage /
measured stage), patient pN QWK with the official CAMELYON17 evaluation script on the predicted node stages.
<c17_root> is the CAMELYON17 data directory with stages.csv and evaluation/evaluate.py.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from .data import C17_STAGES as STAGES

PN_NAME = {"pn0": "pN0", "pn0(i+)": "pN0(i+)", "pn1mi": "pN1mi", "pn1": "pN1", "pn2": "pN2"}


def stage_table(c17_root):
    """(node file -> stage, patient zip -> pN stage) from the official stages.csv."""
    import pandas as pd
    st = pd.read_csv(Path(c17_root) / "stages.csv")
    node = st[st.patient.str.endswith(".tif")]
    pat = st[st.patient.str.endswith(".zip")]
    return dict(zip(node.patient, node.stage.str.lower())), dict(zip(pat.patient, pat.stage.str.lower()))


def pn_stage(nodes) -> str:
    """CAMELYON17 pN rule from node stages (0 neg, 1 ITC, 2 micro, 3 macro): pN2 = metastases (micro/macro) in >= 4
    nodes with >= 1 macro; pN1 = 1-3 such nodes with >= 1 macro; pN1mi = micro only; pN0(i+) = ITC only; else pN0."""
    n = [int(x) for x in nodes]
    met = sum(x >= 2 for x in n)
    if 3 in n:
        return "pn2" if met >= 4 else "pn1"
    if met:
        return "pn1mi"
    return "pn0(i+)" if 1 in n else "pn0"


def _auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, np.float64)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def _official(c17_root):
    spec = importlib.util.spec_from_file_location("c17_eval", Path(c17_root) / "evaluation" / "evaluate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def metrics(rows, meta, c17_root, out_dir=None, name="") -> dict:
    """C17 metrics on episode rows; writes the official-format pN submissions <out_dir>/c17_pn_<name>_{G,M}.csv
    (G = report stage, M = stage of the measured focus)."""
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    from .evaluate import stage_of
    by = {r["sid"]: r for r in rows}
    rD = {s: float(r["rD"]) for s, r in by.items()}
    mf = {s: float(r["maxf"]) for s, r in by.items()}
    b = [s for s in by if meta[s]["bin"] is not None]
    yb = [meta[s]["bin"] for s in b]
    out = {"c17_n": len(by), "c17_auroc": _auroc(yb, [rD[s] for s in b]),
           "c17_auroc_maxf": _auroc(yb, [mf[s] for s in b]),
           "c17_auroc_itcpos": _auroc([meta[s]["y"] for s in by], [rD[s] for s in by])}
    for c in range(5):
        cs = [s for s in b if meta[s]["center"] == c]
        out[f"c17_auroc_c{c}"] = _auroc([meta[s]["bin"] for s in cs], [rD[s] for s in cs])
    pred = {"G": {s: int(np.argmax(r["rG"])) for s, r in by.items()},
            "M": {s: int(stage_of(r["dmeas"], r["rD"] > 0)) for s, r in by.items()}}
    g = {s: meta[s]["g"] for s in by}
    for k, p in pred.items():
        out[f"c17_node_qwk_{k}"] = float(cohen_kappa_score([g[s] for s in by], [p[s] for s in by],
                                                           labels=[0, 1, 2, 3], weights="quadratic"))
    _, pat_ref = stage_table(c17_root)
    pats: dict = {}
    for s in by:
        pats.setdefault(meta[s]["patient"], []).append(s)
    full = sorted(p for p, v in pats.items() if len(v) == 5)
    out["c17_patients"] = len(full)
    out["c17_pn_rule_ok"] = float(np.mean([pn_stage([g[s] for s in pats[p]]) == pat_ref[p + ".zip"] for p in full])) \
        if full else float("nan")
    ev = _official(c17_root)
    ref = pd.DataFrame([{"patient": p + ".zip", "stage": pat_ref[p + ".zip"]} for p in full])
    for k, p in pred.items():
        sub = []
        for pt in full:
            nodes = sorted(pats[pt], key=lambda s: meta[s]["node"])
            sub.append({"patient": pt + ".zip", "stage": PN_NAME[pn_stage([p[s] for s in nodes])]})
            sub += [{"patient": meta[s]["file"], "stage": STAGES[p[s]]} for s in nodes]
        sub = pd.DataFrame(sub)
        out[f"c17_pn_qwk_{k}"] = float(ev.calculate_kappa(ref, sub)) if full else float("nan")
        if out_dir is not None and full:
            sub.to_csv(Path(out_dir) / f"c17_pn_{name}_{k}.csv", index=False)
    an = [s for s in by if meta[s]["annot"] and meta[s]["y"] == 1]
    out["c17_annot_pos"] = len(an)
    out["c17_ev_hit_annot"] = float(np.mean([by[s]["ev_hit"] for s in an if "ev_hit" in by[s]])) if an else float("nan")
    dg = [s for s in an if meta[s]["g"] >= 1 and math.isfinite(meta[s]["dmax"])]
    out["c17_diam_mae_annot"] = (float(np.mean([abs(by[s]["dmeas"] - meta[s]["dmax"]) for s in dg])) if dg
                                 else float("nan"))
    return out


def main():
    """Merge patient-level shards:
    python -m epd.c17 --runs RUN0,RUN1 --name s0 --out RUN --cache CACHE --c17-root DIR"""
    import argparse
    import json

    from .data import c17_meta
    from .evaluate import summarize
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of shard run directories")
    ap.add_argument("--name", default="s0", help="traj_<name>.jsonl to combine")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--c17-root", required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for r in args.runs.split(",") for x in open(Path(r) / f"traj_{args.name}.jsonl")]
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"traj_{args.name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res = {"runs": args.runs, "name": args.name, **summarize(rows),
           **metrics(rows, c17_meta(args.cache), args.c17_root, out_dir=d, name=args.name)}
    (d / f"c17_{args.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
