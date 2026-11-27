"""Episode cache: per-slide field geometry and the label-free S0 signals the agent observes.

<cache>/c16/<sid>.npz, <cache>/c17/<sid>.npz with
  split, ij [n,2] leaf grid position, boxes [n,4] level-0 leaf boxes, tissue [n], W, H, mpp1 [n] leaf um/px,
  r1 [n] warm-start reader logit of each leaf, q2 [n] low-power (scan) probe score,
  z [n,16] reader logit of the 4x4 high-power sub-tiles (nan = no tissue), zbox [n,16,4], zmpp,
  zprior [n,16] leaf-view prior of the high-power sub-tiles (probe fit on the C16 training split),
  label / lam [n] leaf lesion fraction / ovl [n,L] lesion exposure / zlam [n,16] sub-tile lesion fraction
  (training and development slides only; privileged: teacher hints, verification labels and metrics).
<cache>/c16_stages.json  sid -> {g: stage 0-3, dmax: largest lesion mm, diam: lesion diameters mm}
<cache>/c17_meta.json    sid -> {g, y, bin, annot, dmax, diam, patient, node, center, file}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TAU_AREA = 0.10            # a leaf / sub-tile is positive if it exposes >= 10% of a lesion or is >= 10% covered
C17_STAGES = ["negative", "itc", "micro", "macro"]


@dataclass
class Slide:
    sid: str
    split: str
    label: int | None
    ij: np.ndarray
    boxes: np.ndarray
    tissue: np.ndarray
    W: int
    H: int
    mpp1: np.ndarray
    r1: np.ndarray
    q2: np.ndarray
    z: np.ndarray
    zbox: np.ndarray
    zmpp: float
    zprior: np.ndarray
    lam: np.ndarray | None = None
    ovl: np.ndarray | None = None
    zlam: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.r1)

    @property
    def zok(self) -> np.ndarray:
        return np.isfinite(self.z)

    def pos_cells(self) -> np.ndarray:
        if self.lam is None:
            return np.zeros(self.n, bool)
        m = self.lam >= TAU_AREA
        if self.ovl is not None and self.ovl.size:
            m |= self.ovl.max(1) >= TAU_AREA
        return m


def _read(p: Path) -> Slide:
    d = np.load(p)
    g = d.get
    return Slide(p.stem, str(d["split"]), int(d["label"]) if "label" in d.files else None, d["ij"], d["boxes"],
                 d["tissue"], int(d["W"]), int(d["H"]), d["mpp1"], d["r1"], d["q2"], d["z"].reshape(len(d["r1"]), -1),
                 d["zbox"], float(d["zmpp"]), d["zprior"].reshape(len(d["r1"]), -1),
                 g("lam"), g("ovl"), None if g("zlam") is None else d["zlam"].reshape(len(d["r1"]), -1))


def load(cache: str | Path, dataset: str, splits=None) -> list[Slide]:
    out = []
    for p in sorted((Path(cache) / dataset).glob("*.npz")):
        s = _read(p)
        if splits is None or s.split in splits:
            out.append(s)
    return out


def c16_stages(cache) -> dict:
    return json.loads((Path(cache) / "c16_stages.json").read_text())


def c17_meta(cache) -> dict:
    return json.loads((Path(cache) / "c17_meta.json").read_text())


def c16_split(cache):
    """CAMELYON16: (train 200, development 48, test 129). Test labels come from the stage table (reference.csv)."""
    tv = load(cache, "c16", ("train", "dev"))
    tr = [s for s in tv if s.split == "train"]
    dv = [s for s in tv if s.split == "dev"]
    st = c16_stages(cache)
    te = [s for s in load(cache, "c16", ("test",)) if s.sid in st and s.zok.any()]
    for s in te:
        s.label = int(st[s.sid]["g"] > 0)
    return tr, dv, te


def c17_slides(cache, shard: str = "") -> list[Slide]:
    """CAMELYON17 external test (500 nodes, 100 patients); y = stage > 0. Lesion geometry only where annotated.
    shard 'i/N' keeps patients whole (pN needs all five nodes of a patient)."""
    meta = c17_meta(cache)
    sl = []
    for s in load(cache, "c17"):
        m = meta.get(s.sid)
        if m is None or not s.zok.any():
            continue
        s.label = m["y"]
        if not m["annot"]:
            s.lam = s.ovl = s.zlam = None
        sl.append(s)
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        keep = set(sorted({meta[s.sid]["patient"] for s in sl})[i::n])
        sl = [s for s in sl if meta[s.sid]["patient"] in keep]
    sl.sort(key=lambda s: (meta[s.sid]["patient"], meta[s.sid]["node"]))
    return sl
