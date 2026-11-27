# EPD: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents

Code for the paper *Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn
Whole-Slide Agents*.

A vision-language agent reads a lymph-node whole-slide image at a virtual microscope. At every turn it chooses
where to look and at which power (N turn), states what a field shows (F turn), and finally writes a report with the
diagnosis and the stage of the largest metastasis (R turn). The agent is trained with on-policy distillation (OPD)
from a privileged teacher. EPD replaces the teacher's target at a turn by a *verified target*: the student executes
short branches from the turn, and the target moves towards the candidates that paid off, inside a KL budget around
the teacher.

This repository contains the agent, EPD, the OPD-family and outcome-RL baselines, and the evaluation on
CAMELYON16 (C16) and CAMELYON17 (C17). The S0 preprocessing that produces the episode cache (field reader, probes)
is not part of this release; the cache it produced is included under `cache/`.

## Contents

```
epd/
  world.py      virtual microscope: field hierarchy (SlideTree), agent state (Episode), 31 actions, reading budget
  prompts.py    N / F / R prompts (student view) and privileged teacher views
  policy.py     student heads, scripted pathologist (S1 expert), perception model d_S, CAP hint, episode engine
  model.py      Qwen3-VL student + LoRA, prompt container, EMA teacher, token helpers, divergences
  targets.py    KL-budget projection and verified target q*; S1 target; S2 N-turn pipeline (teacher m_t, branch
                verification, KL-budget allocation)
  losses.py     N / F / R distillation losses (EPD and the OPD-family transfers), GRPO / GiGPO loss
  train.py      S1 / S2 training step and the command-line entry point (training and evaluation)
  evaluate.py   greedy evaluation, per-slide trajectories, C16 metrics, fusion readout
  c17.py        C17 metrics (slide AUROC, node-stage and patient pN kappa) and shard merging
  zeroshot.py   zero-shot VLM baseline served by vLLM
  data.py       episode cache reader
  pixels.py     whole-slide pixel access (OpenSlide / TiffSlide)
data/slides.json  slide id -> (dataset, WSI file name)
cache/            episode cache (see below)
scripts/reproduce.sh  paper arms for one seed (S1, EPD, baselines, budget sweep, C17)
scripts/smoke.sh      GPU smoke test on 3 slides (one training step + evaluation)
tests/test_env.py     CPU smoke test on 3 cached slides (no WSIs, no model)
```

## Installation

Python 3.12, one 80 GB GPU per run (bfloat16).

```bash
pip install -r requirements.txt && pip install -e .
# optional, for the zero-shot baselines only
pip install vllm==0.19.0
```

`requirements.txt` pins the versions used for the paper (PyTorch 2.10 with CUDA 12.9, Transformers 5.5.4,
PEFT 0.18.1). The student loads with FlashAttention-2 (`pip install flash-attn --no-build-isolation`).

Smoke tests: `python -m pytest tests` (CPU, uses only `cache/`, a few seconds) and, once the data and adapters are
in place, `C16=... READER=... S1=... bash scripts/smoke.sh` (one GPU, a few minutes).

## Data

1. Download the CAMELYON16 and CAMELYON17 whole-slide images (CC0) from the official challenge pages. Put the
   `.tif` files of each dataset into one directory: C16 `normal_*.tif`, `tumor_*.tif`, `test_*.tif`; C17
   `patient_XXX_node_Y.tif`.
2. For C17, also keep the official `stages.csv` and the evaluation script `evaluation/evaluate.py` in one
   directory (`--c17-root`).
3. The episode cache is in `cache/`:

```
cache/c16/<sid>.npz      377 C16 slides (200 train, 48 dev, 129 test)
cache/c17/<sid>.npz      500 C17 nodes (100 patients)
cache/c16_stages.json    sid -> {g: stage 0-3, dmax: largest lesion (mm), diam: lesion diameters (mm)}
cache/c17_meta.json      sid -> {g, y, bin, annot, dmax, diam, patient, node, center, file}
```

Each `npz` holds the leaf-field geometry of one slide and the label-free S0 signals the agent observes (reader
logits of the 10x leaves and their 40x sub-tiles, low-power probe scores, leaf-view priors). Lesion fractions are
stored for training and development slides, where they are used only by the privileged teacher, the verification
labels and the metrics; see `epd/data.py` for the fields. Slide ids are mapped to WSI files by `data/slides.json`.

The student is Qwen3-VL-8B-Instruct with the S0 field reader merged into the base (`--reader-adapter`).
The S0 reader, the S1 adapter and the trained S2 adapters of the paper are released at
https://huggingface.co/shipinboluo/EPD (`s0_field_reader/`, `s1_init/`, `epd/seed*/`, `ablations/`, `baselines/`). Every run
reads pixels from the WSIs, so `--c16-images` (and `--c17-images` for C17) is always required.

## Training

All runs share the data arguments below. A run directory holds `args.json`, `log.jsonl` (one JSON record per
step, dev evaluation and final evaluation), the LoRA `adapter/` and the per-slide trajectories `traj_<name>.jsonl`.

```bash
C16=/path/to/camelyon16/images
READER=/path/to/s0_reader_adapter
DATA="--cache cache --c16-images $C16 --reader-adapter $READER"
```

The defaults of `epd/train.py` are the paper's EPD setting (reading budget B = 64, 8 slides x 2 rollouts per
step, eps_N = eps_F = eps_R = 0.3, seed 7). One run trains 45 S2 steps (`--steps`); the paper's 90 S2 steps are
two runs, the second started from the adapter of the first with otherwise identical flags.

**S1: behaviour cloning of the label-free scripted pathologist.** The S1 adapter initializes every S2 arm.

```bash
python -m epd.train $DATA --out runs/s1 --phase s1 --survey 0 --no-probe-prior --mtau "" \
  --field-view evidence --eps-f 0 --eps-r 0 --ace 0 --K 1 --n-distill 48 --n-verify 6 \
  --steps 24 --upd 6 --lr 3e-5 --betas 0 --eval-every 12 --eval-split dev
```

**S2: EPD** (90 steps = 45 + 45).

```bash
python -m epd.train $DATA --out runs/epd_45 --adapter runs/s1/adapter
python -m epd.train $DATA --out runs/epd --adapter runs/epd_45/adapter
```

**S2 baselines.** Each baseline is the same pair of commands with the flags below. Privileged OPD is EPD with the N and F
budgets set to zero (the teacher targets are distilled as they are). The OPD-family transfers keep their own
teacher view and divergence and use no verified targets.

| Method | Flags |
|---|---|
| Privileged OPD | `--eps-n 0 --eps-f 0` |
| OPD-V | `--hint lesion --baseline opdv --eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence` |
| RKL-OPD | `--hint lesion --baseline rkl --eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence` |
| Med-OPD | `--hint lesion --baseline medopd --eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence` |
| OPSD | `--hint label --baseline opsd --eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence` |
| ViGOS | `--hint label --baseline vigos --eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence` |
| GRPO | `--nav grpo --slides 4 --K 4 --eps-f 0 --ace 0` |
| GRPO + lesion | `--nav grpo --slides 4 --K 4 --eps-f 0 --ace 0 --grew 0.5` |
| GiGPO | `--nav grpo --slides 4 --K 4 --eps-f 0 --ace 0 --gigpo 1` |

**Ablations.** `--radius-alloc uniform` (uniform per-turn budget), `--eps-n 0`, `--eps-f 0`, `--eps-r 0`,
`--hint lesion` / `--hint label` (other privileged N-turn views), `--branch-return cov`, `--n-verify`,
`--horizon`, `--ace`. Longer training (135-225 steps in the supplement) adds further 45-step runs to the chain. `python -m epd.train --help` lists every flag.

The paper reports six seeds (`--seed`). During training the dev slides are evaluated every `--eval-every` steps
(`"event": "dev"` in `log.jsonl`); the last step also evaluates the test set (`"event": "eval"`, `traj_s<step>.jsonl`).

## Evaluation

`--steps 0` evaluates an adapter without training. The reporting threshold for lesion measurement is calibrated
on negative training slides during training and logged as `"event": "cal"` (`mtau`); pass it with `--mtau` to
measure lesions of an evaluation-only run with the same threshold.

```bash
# C16 test (129 slides) at several reading budgets
python -m epd.train $DATA --out runs/epd_eval --steps 0 --adapter runs/epd/adapter --eval-B 32,64,96

# C17 external test (500 nodes), split into 4 patient-level shards (one GPU each), then merged
C17=/path/to/camelyon17          # contains stages.csv and evaluation/evaluate.py
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m epd.train $DATA --c17-images $C17/images --c17-root $C17 \
    --out runs/c17_p$i --steps 0 --adapter runs/epd/adapter --eval-set c17 --eval-shard $i/4 &
done; wait
python -m epd.c17 --runs runs/c17_p0,runs/c17_p1,runs/c17_p2,runs/c17_p3 --name s0 --out runs/c17 \
  --cache cache --c17-root $C17
```

The merge writes `runs/c17/c17_s0.json` and the pN submissions in the official CAMELYON17 format
(`c17_pn_s0_{G,M}.csv`: G = report stage, M = stage of the measured lesion). The primary C17 slide AUROC
(`c17_auroc`) excludes nodes with isolated tumour cells; `c17_auroc_itcpos` counts them as positive.

**Zero-shot VLMs.** `--vllm <model dir>` serves a model with vLLM and runs the same prompts and budget; every turn is
a constrained choice among the valid answers. Append `@fp8` to the path for online FP8 weight quantization.

```bash
python -m epd.train $DATA --out runs/zs_qwen3vl8b --vllm /path/to/Qwen3-VL-8B-Instruct --tp 1
```

**Metrics.** `log.jsonl` reports, among others, `slide_auroc` (report score), `kappa` (report stage, quadratic
weighted), `kappa_meas` (stage of the measured lesion), `ev_hit` (top finding inside a lesion),
`lesion_recall_{itc,micro,macro}`, `diam_mae`, `used` (reads) and `fuse_auroc` (label-free logistic readout fit on
recent training episodes). All metrics can be recomputed from `traj_<name>.jsonl` with `epd.evaluate.summarize`.

## License

Code: MIT (see `LICENSE`). The cache is derived from the CAMELYON16 / CAMELYON17 data (CC0). Qwen3-VL is
subject to its own license.
