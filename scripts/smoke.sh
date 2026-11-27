#!/bin/bash
# GPU smoke test on 3 slides (a few minutes on one 80 GB GPU): one EPD training step from the S1 adapter, then greedy
# evaluation of 3 C16 test slides. Checks that the model, WSI access and all three turn types run end to end.
# usage: C16=... READER=... S1=... bash scripts/smoke.sh   (S1 = the s1_init adapter; output in runs/smoke)
set -euo pipefail
: "${C16:?set C16 to the CAMELYON16 image directory}"
: "${READER:?set READER to the S0 reader adapter}"
: "${S1:?set S1 to the S1 adapter}"
python -m epd.train --cache cache --c16-images "$C16" --reader-adapter "$READER" --adapter "$S1" --out runs/smoke \
  --steps 1 --upd 1 --eval-every 1 --slides 2 --K 1 --n-distill 2 --n-verify 1 --nf 1 --bs 4 --dev-n 0 --max-slides 3
python - <<'EOF'
import json
recs = [json.loads(x) for x in open("runs/smoke/log.jsonl")]
step = [r for r in recs if r["event"] == "step"][-1]
ev = [r for r in recs if r["event"] == "eval"][-1]
assert ev["n_slides"] == 3, ev
print(f"smoke OK: step n_loss {step['n_loss']:.3f} f_loss {step.get('f_loss', 0):.3f}; "
      f"eval on {ev['n_slides']} slides, {ev['used']:.0f} reads/slide")
EOF
