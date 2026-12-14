<h1 align="center">Teach What the Student Can Execute</h1>
<p align="center"><strong>Executable Privileged Distillation for Multi-Turn Whole-Slide Agents</strong></p>

<p align="center">
  <a href="https://huggingface.co/shipinboluo/EPD"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E"></a>
  <a href="https://www.modelscope.cn/models/shipinboluo/EPD"><img alt="ModelScope checkpoints" src="https://img.shields.io/badge/ModelScope-Checkpoints-536DFE"></a>
  <a href="assets/demo.mp4"><img alt="Case video, 2 minutes 17 seconds" src="https://img.shields.io/badge/Case%20video-2%3A17-187C65"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-555555"></a>
</p>

<p align="center">
  <a href="#case-demo">Case demo</a> · <a href="#main-results">Results</a> · <a href="#method">Method</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a> · <a href="#evaluation">Evaluation</a> · <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" width="680" alt="A 0.30 mm metastasis missed at low power by privileged OPD and detected at 40× by EPD. Below: training signals for OPD, outcome RL and EPD."></a>
</p>

**Same slide, different decisions.** On this CAMELYON16 case, the privileged OPD agent sees the lesion only at low power and reports no tumor. The EPD agent zooms to 40× and correctly reports a 0.30 mm micrometastasis.
A teacher with lesion annotations can point to a tiny metastasis. But if the student cannot recognize it at the current magnification, copying that move may not improve the diagnosis. We call this mismatch the **execution gap**.

EPD asks a different question: **Which of the teacher’s suggestions can the student follow through on?** During training, the student tries short continuations from the same microscope state. EPD shifts the target toward actions that lead to better outcomes, while a KL budget limits how far the target can move from the teacher. Turns where the choices make a larger difference receive more of that budget.

The Qwen3-VL-8B agent learns three decisions: **navigate** to a location and magnification (N), **interpret** the field (F), and **report** the diagnosis and stage of the largest metastasis (R). At test time, the student reads the slide without the privileged teacher.

## Case demo

Follow the agents across four CAMELYON16 slides: a macrometastasis, two micrometastases and a tumor-free slide. **Case 2** shows the 0.30 mm lesion pictured above.

![Animated microscope trajectories and final diagnoses for four CAMELYON16 cases](assets/cases.gif)

*52-second loop at 2× speed.* [Full video at original speed (MP4, 2:17)](assets/demo.mp4)

## Main results

Paper Table 2, with a reading budget of 64 per slide. Each row reports the mean over seeds 7, 53 and 61.

| Method | CAMELYON16 AUROC | CAMELYON16 ITC recall | CAMELYON17 AUROC |
|---|---:|---:|---:|
| OPD-V | 0.842 | 0.314 | 0.866 |
| RKL-OPD | 0.852 | 0.198 | 0.856 |
| **EPD** | **0.888** | **0.525** | **0.899** |

CAMELYON16 uses 129 test slides. ITC recall measures detection of isolated tumor cells at one false-positive field per slide. CAMELYON17 covers 500 nodes from five centers; its primary AUROC excludes ITC-only nodes.

## Method

[![EPD training overview: student observations, branch verification, KL allocation, distillation and the training loop](assets/method.png)](assets/method.png)

**1. Compare actions from the same state.** At a navigation turn, the agent might zoom in or move to a different region. EPD clones the current state and lets the student continue from each candidate. The resulting advantage estimates measure what this student can do next, not just where the teacher knows a lesion is.

**2. Set a limit on each correction.** The reading budget controls how much of the slide the student can inspect. A separate KL budget controls how much EPD can change the teacher’s targets. Navigation turns receive a share proportional to the squared spread of candidate advantages, capped at 1 per turn.

**3. Distill the verified target.** For teacher distribution $m_t$ and estimated advantage $\hat A_t(a)$, EPD chooses the distribution with the highest expected advantage within the turn’s KL budget:

$$
q_t^\star = \underset{q}{\arg\max}\; \mathbb{E}_{a\sim q}[\hat A_t(a)]
\quad \text{subject to} \quad \mathrm{KL}(q\|m_t) \leq \varepsilon_t .
$$

With zero budget the target is exactly the teacher distribution. A positive budget lets the student learn from alternatives that worked better in its own trials. See [target construction](epd/targets.py) and [distillation losses](epd/losses.py).

## Quick start

- **No GPU or slides?** Run the [CPU test](#installation) on the bundled cache.
- **Have CAMELYON16 slides?** [Evaluate a trained adapter](#evaluate-a-trained-adapter) without training.
- **Training from S1?** Use the [S2 commands](#training) with the downloaded `s1_init` adapter instead of `runs/s1/adapter`.

This release includes the episode cache, not the S0 pipeline that produced it. Model runs still read pixels from the original whole-slide images (WSIs).

<details>
<summary>Code map</summary>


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

</details>

## Installation

Use Python 3.12 and run the commands from the repository root.

```bash
git clone https://github.com/shipinboluo/EPD.git
cd EPD
python -m pip install -r requirements.txt
python -m pip install -e . pytest
python -m pytest tests
```

The CPU test checks scripted microscope episodes and the verified-target projection on three cached slides. It does not load model weights or evaluate diagnostic performance.

**GPU setup.** The paper uses one 80 GB GPU per run (bfloat16), PyTorch 2.10 with CUDA 12.9, Transformers 5.5.4 and PEFT 0.18.1. Install FlashAttention-2 after PyTorch:

```bash
python -m pip install flash-attn --no-build-isolation
# Optional: zero-shot baselines only
# python -m pip install vllm==0.19.0
```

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

## Evaluate a trained adapter

For CAMELYON16 evaluation, you need the S0 reader and one S2 adapter, not S1 or CAMELYON17. Set `WEIGHTS` to the local checkpoint root. The commands below use Bash; keep the same shell for the later examples.

```bash
C16=/path/to/camelyon16/images
WEIGHTS=/path/to/EPD-checkpoints
READER="$WEIGHTS/s0_field_reader"
DATA=(--cache cache --c16-images "$C16" --reader-adapter "$READER")
S2="$WEIGHTS/epd/seed7"
MTAU=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["test_mtau"])' "$S2/args.json")
python -m epd.train "${DATA[@]}" --steps 0 --adapter "$S2" --mtau "$MTAU" \
  --eval-B 64 --out runs/epd_seed7
```

Look for the `eval` record in `runs/epd_seed7/log.jsonl`. The paper reports `slide_auroc` of **0.883** for seed 7 on all 129 slides. The **0.888** in Table 2 is the three-seed mean.

To check training and evaluation together, also download S1 and run:

```bash
C16="$C16" READER="$READER" S1="$WEIGHTS/s1_init" bash scripts/smoke.sh
```

## Training

Use `DATA` from [the evaluation example](#evaluate-a-trained-adapter). Training does not require the downloaded S2 adapter. A run directory holds `args.json`, `log.jsonl` (one JSON record per step, dev evaluation and final evaluation), the LoRA `adapter/` and per-slide trajectories `traj_<name>.jsonl`.

The defaults of `epd/train.py` are the paper's EPD setting (reading budget B = 64, 8 slides x 2 rollouts per
step, eps_N = eps_F = eps_R = 0.3, seed 7). One run trains 45 S2 steps (`--steps`); the paper's 90 S2 steps are
two runs, the second started from the adapter of the first with otherwise identical flags.

**S1: behaviour cloning of the label-free scripted pathologist.** The S1 adapter initializes every S2 arm.

```bash
python -m epd.train "${DATA[@]}" --out runs/s1 --phase s1 --survey 0 --no-probe-prior --mtau "" \
  --field-view evidence --eps-f 0 --eps-r 0 --ace 0 --K 1 --n-distill 48 --n-verify 6 \
  --steps 24 --upd 6 --lr 3e-5 --betas 0 --eval-every 12 --eval-split dev
```

**S2: EPD** (90 steps = 45 + 45).

```bash
python -m epd.train "${DATA[@]}" --out runs/epd_45 --adapter runs/s1/adapter
python -m epd.train "${DATA[@]}" --out runs/epd --adapter runs/epd_45/adapter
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

Table 2 uses `--seed 7`, `--seed 53` and `--seed 61`. The supplement also reports a six-seed analysis. During training the dev slides are evaluated every `--eval-every` steps
(`"event": "dev"` in `log.jsonl`); the last step also evaluates the test set (`"event": "eval"`, `traj_s<step>.jsonl`).

## Evaluation

`--steps 0` evaluates an adapter without training. The reporting threshold for lesion measurement is calibrated
on negative training slides during training and logged as `"event": "cal"` (`mtau`); pass it with `--mtau` to
measure lesions of an evaluation-only run with the same threshold.

```bash
# C16 test (129 slides) at several reading budgets
python -m epd.train "${DATA[@]}" --out runs/epd_eval --steps 0 --adapter runs/epd/adapter --eval-B 32,64,96

# C17 external test (500 nodes), split into 4 patient-level shards (one GPU each), then merged
C17=/path/to/camelyon17          # contains stages.csv and evaluation/evaluate.py
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m epd.train "${DATA[@]}" --c17-images $C17/images --c17-root $C17 \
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
python -m epd.train "${DATA[@]}" --out runs/zs_qwen3vl8b --vllm /path/to/Qwen3-VL-8B-Instruct --tp 1
```

**Metrics.** `log.jsonl` reports, among others, `slide_auroc` (report score), `kappa` (report stage, quadratic
weighted), `kappa_meas` (stage of the measured lesion), `ev_hit` (top finding inside a lesion),
`lesion_recall_{itc,micro,macro}`, `diam_mae`, `used` (reads) and `fuse_auroc` (label-free logistic readout fit on
recent training episodes). All metrics can be recomputed from `traj_<name>.jsonl` with `epd.evaluate.summarize`.

## Citation

To reference the implementation:

```bibtex
@misc{epd_code,
  title = {{EPD}: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents},
  howpublished = {GitHub repository},
  url = {https://github.com/shipinboluo/EPD}
}
```

## License

Code: [MIT](LICENSE). The cache is derived from the CAMELYON16 / CAMELYON17 data (CC0). Qwen3-VL is
subject to its own license.
