#!/bin/bash
# Paper arms for one seed: S1, EPD and the baselines (one GPU per run), then C16 budget sweep and C17 for EPD.
# usage: C16=... C17=... READER=... SEED=7 bash scripts/reproduce.sh
set -euo pipefail
: "${C16:?set C16 to the CAMELYON16 image directory}"
: "${C17:?set C17 to the CAMELYON17 directory (images/, stages.csv, evaluation/)}"
: "${READER:?set READER to the S0 reader adapter}"
SEED=${SEED:-7}
DATA="--cache cache --c16-images $C16 --c17-images $C17/images --c17-root $C17 --reader-adapter $READER"
run() { local out=$1; shift; [ -f "$out/adapter/adapter_config.json" ] || python -m epd.train $DATA --out "$out" "$@"; }

run runs/s1 --phase s1 --survey 0 --no-probe-prior --mtau "" --field-view evidence --eps-f 0 --eps-r 0 --ace 0 \
  --K 1 --n-distill 48 --n-verify 6 --steps 24 --upd 6 --lr 3e-5 --betas 0 --eval-every 12 --eval-split dev

# every S2 arm trains 90 steps as two 45-step runs: <arm>_45 from S1, then <arm> from <arm>_45
S2="--seed $SEED"
OPD0="--eps-n 0 --eps-f 0 --eps-r 0 --ace 0 --field-view evidence"
GR="--nav grpo --slides 4 --K 4 --eps-f 0 --ace 0"
declare -A ARM=(
  [epd]=""
  [opd]="--eps-n 0 --eps-f 0"
  [opdv]="--hint lesion --baseline opdv $OPD0"
  [rkl]="--hint lesion --baseline rkl $OPD0"
  [medopd]="--hint lesion --baseline medopd $OPD0"
  [opsd]="--hint label --baseline opsd $OPD0"
  [vigos]="--hint label --baseline vigos $OPD0"
  [grpo]="$GR"
  [grpo_lesion]="$GR --grew 0.5"
  [gigpo]="$GR --gigpo 1"
)
for k in "${!ARM[@]}"; do
  # shellcheck disable=SC2086
  run "runs/${k}_sd${SEED}_45" $S2 ${ARM[$k]} --adapter runs/s1/adapter
  # shellcheck disable=SC2086
  run "runs/${k}_sd$SEED" $S2 ${ARM[$k]} --adapter "runs/${k}_sd${SEED}_45/adapter"
done

E=runs/epd_sd$SEED
python -m epd.train $DATA --out "${E}_budget" --steps 0 --adapter "$E/adapter" --eval-B 32,64,96
for i in 0 1 2 3; do
  python -m epd.train $DATA --out "${E}_c17_p$i" --steps 0 --adapter "$E/adapter" --eval-set c17 --eval-shard "$i/4"
done
python -m epd.c17 --runs "${E}_c17_p0,${E}_c17_p1,${E}_c17_p2,${E}_c17_p3" --name s0 --out "${E}_c17" \
  --cache cache --c17-root "$C17"
