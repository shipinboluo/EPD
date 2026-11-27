"""Prompts of the three turn types. N (navigation): overview with the evidence map + current field with lettered
sub-fields; F (finding): one field, or a 10x leaf with one of its 40x sub-tiles; R (report): evidence map + findings.
Everything shown to the student is label-free; `hint` arguments build the privileged teacher views only."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import Prompt
from .world import JUMP0, N_JUMPS, CHILD_KEYS, LEVEL_NAMES, PAN0, PAN_KEYS, STAGES, STOP, TOP, UP, Episode, sig

SYS = ("You are an expert pathologist reading an H&E-stained lymph node whole-slide image for metastatic breast "
       "carcinoma at a virtual microscope: survey at low power, move to suspicious fields, magnify them, and check "
       "suspicious findings at high power before deciding.\n")
DIAG_Q = "\nFinal report. Does this slide contain metastatic breast carcinoma? Answer Yes or No."
STAGE_Q = ("\nFinal report. Stage of the largest metastasis: N = none, I = isolated tumor cells (< 0.2 mm), "
           "M = micrometastasis (0.2-2 mm), L = macrometastasis (> 2 mm). Answer with one letter.")
FIELD_Q = "\nDoes this image contain metastatic breast carcinoma (tumor cells)? Answer Yes or No."
REGION_Q = "\nDoes this region contain metastatic breast carcinoma (tumor cells)? Answer Yes or No."
try:
    FONT = ImageFont.load_default(size=30)
except TypeError:                     # Pillow < 10.1
    FONT = ImageFont.load_default()


# ----------------------------------------------------------------------------------------------- drawing
def draw(img, base, rects):
    """rects: list of (level-0 box, color, line width, label or None) drawn on `img`, which shows level-0 box `base`."""
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    W0, H0 = im.size
    sx, sy = W0 / max(base[2] - base[0], 1), H0 / max(base[3] - base[1], 1)
    for b, col, w, lab in rects:
        x0, y0 = (b[0] - base[0]) * sx, (b[1] - base[1]) * sy
        x1, y1 = (b[2] - base[0]) * sx - 1, (b[3] - base[1]) * sy - 1
        dr.rectangle([x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)], outline=col, width=w)
        if lab:
            tb = dr.textbbox((x0 + 3, y0 + 2), lab, font=FONT)
            dr.rectangle(tb, fill=(255, 255, 255))
            dr.text((x0 + 3, y0 + 2), lab, fill=(0, 0, 0), font=FONT)
    return np.asarray(im)


def score_color(s):
    """Evidence-map frame color: red = suspicious, blue = benign."""
    p = sig(s)
    return (int(255 * p), 0, int(255 * (1 - p)))


def evidence_rects(ep):
    T = ep.T
    return [(T.box(nd), score_color(s), T.lvl(nd) - 1, None) for nd, s, _ in ep.fnd if T.lvl(nd) >= 2]


def child_rects(ep, nd):
    """Lettered sub-field boxes (black = unread, grey = read); --valid-boxes keeps the enterable ones only."""
    T = ep.T
    keep = ep.left if Episode.vbox else (lambda c: ep.cnt.get(c, 0) < ep.sz(c))
    return [(T.box(c), (0, 0, 0) if c not in ep.read else (120, 120, 120), 2, CHILD_KEYS[k])
            for k, c in enumerate(T.children(nd)[0]) if c is not None and keep(c)]


def jump_rects(ep):
    return [(ep.T.box(n), (255, 140, 0), 3, f"#{k + 1}") for k, n in enumerate(ep.jumps())]


# ----------------------------------------------------------------------------------------------- text blocks
def memory(ep):
    T = ep.T
    mem = [f"{q} ({LEVEL_NAMES[T.lvl(n)]}): p={sig(s):.2f}" for n, s, q in ep.fnd[-8:]]
    js = [f"#{k + 1} ({LEVEL_NAMES[T.lvl(n)]}, p={sig(s):.2f})" for k, n in enumerate(ep.jumps())
          for nn, s, _ in ep.fnd if nn == n][:N_JUMPS]
    d, k = ep.measure()
    return ("Recent findings: " + ("; ".join(mem) if mem else "none") +
            "\nSuspicious fields not yet confirmed: " + (", ".join(js) if js else "none") +
            "\nMeasurement: " + (f"largest tumor focus {d:.2f} mm across {k} field(s)" if d > 0 else "no tumor focus"))


def option_text(ep, ok):
    """--option-text: label-free facts per option (unread tissue, read status, low-power / leaf-view prior)."""
    T, out = ep.T, []
    ch = T.children(ep.cur)[0]
    for k in np.flatnonzero(ok[:16]):
        c = ch[k]
        if c[0] == "z":
            out.append(f"{CHILD_KEYS[k]} prior {sig(T.hz[c[1], c[2]]):.2f}")
            continue
        m = sum(T.tis[x] for x in T.leaves(c) if T.bof[x] not in ep.read and T.leaf_node(x) not in ep.read)
        s = f"{CHILD_KEYS[k]} unread tissue {m:.1f}"
        if T.leaf_of(c) is not None:
            s += f", prior {sig(T.hv[T.leaf_of(c)]):.2f}"
        out.append(s + (", read" if c in ep.read else ""))
    for d in np.flatnonzero(ok[PAN0:JUMP0]):
        nb = T.neighbor(ep.cur, d)
        t = T.btis.get(nb, T.tis[T.leaf_of(nb)] if T.leaf_of(nb) is not None else 0.0)
        out.append(f"{PAN_KEYS[d]} tissue {t:.1f}" + (", read" if nb in ep.read else ", unread"))
    return "; ".join(out) if out else "none"


def prior_text(ep):
    """--probe-prior: label-free leaf-view probe prior over the leaves the agent read (no extra reads)."""
    T, cs = ep.T, set()
    for nd, _, _ in ep.fnd:
        if nd[0] == "z":
            cs.add(nd[1])
        elif T.lvl(nd) == 3 and T.leaf_of(nd) is not None:
            cs.add(T.leaf_of(nd))
    hz = sorted((float(T.hz[c][T.ok[c]].max()) for c in cs if T.ok[c].any()), reverse=True)
    if not hz:
        return "\nTumor probe prior of the fields you read: none read."
    return (f"\nTumor probe prior of the fields you read (label-free): highest p={sig(hz[0]):.2f}, top-3 mean "
            f"p={np.mean([sig(x) for x in hz[:3]]):.2f}, {sum(x > 0 for x in hz)} of {len(hz)} fields above 0.50.")


# ----------------------------------------------------------------------------------------------- turns
def n_prompt(ep, pixels, hint=None):
    """N turn. hint = (green level-0 boxes, text): privileged teacher view, never shown to the student."""
    T, nd = ep.T, ep.cur
    root, rb = T.root, T.box(T.root)
    hb = [(b, (0, 255, 0), 6, None) for b in hint[0]] if hint else []
    p = Prompt()
    p.text(SYS + f"Slide overview at {T.mpp(root):.1f} um/pixel with your evidence map (examined fields framed, "
                 "red = suspicious, blue = benign; orange #k = suspicious fields not yet confirmed):", "task")
    base = evidence_rects(ep) + jump_rects(ep)
    if nd == root:
        p.image(draw(T.image(pixels, root), rb, base + child_rects(ep, root) + hb), "img")
        where = "You are at the overview; the lettered boxes are fields you can move to."
    else:
        p.image(draw(T.image(pixels, root), rb, base + [(T.box(nd), (255, 200, 0), 5, None)] + hb), "img")
        p.text(f"\nCurrent field {ep.path()} (yellow on the overview) at {T.mpp(nd):.2f} um/pixel "
               f"({LEVEL_NAMES[T.lvl(nd)]}); lettered boxes are its sub-fields:", "ztxt")
        p.image(draw(T.image(pixels, nd), T.box(nd), child_rects(ep, nd) + hb), "zimg")
        where = ""
    ok = ep.valid()
    opts = ["a letter A-P to move into that sub-field"] if ok[:16].any() else []
    if ok[PAN0:JUMP0].any():
        opts.append("W/X/Y/Z to pan up/right/down/left at the same power")
    if ok[JUMP0:UP].any():
        opts.append(f"1-{int(ok[JUMP0:UP].sum())} to jump to suspicious field #k")
    if ok[UP]:
        opts.append("U to go back to lower power")
    if ok[TOP]:
        opts.append("R to return to the overview")
    if ok[STOP]:
        opts.append("S to stop and write the report")
    p.text(f"\n{where}{hint[1] if hint else ''}\n{memory(ep)}\nStage: {ep.mode()}\n"
           f"Budget: {ep.used} of {ep.B} field reads used.\nWhat next? Answer with one character: "
           + "; ".join(opts) + "." + (f"\nOption details: {option_text(ep, ok)}." if Episode.otext else ""), "q")
    p.text("", "suffix")
    return p


def r_prompt(ep, pixels, q, hint=False):
    """R turn (q = DIAG_Q or STAGE_Q). hint=True adds the reference annotation (privileged teacher view)."""
    T = ep.T
    p = Prompt()
    p.text(SYS + f"You have finished reading the slide. Overview at {T.mpp(T.root):.1f} um/pixel with your evidence "
                 "map (examined fields framed, red = suspicious, blue = benign):", "task")
    p.image(draw(T.image(pixels, T.root), T.box(T.root), evidence_rects(ep)), "img")
    n = [sum(T.lvl(nd) == L for nd, _, _ in ep.fnd) for L in (1, 2, 3, 4)]
    top = sorted(ep.fnd, key=lambda x: -x[1])[:6]
    txt = (f"\nFields read: {n[0]} low power, {n[1]} scan power, {n[2]} medium power, {n[3]} high power."
           "\nMost suspicious findings: "
           + "; ".join(f"{qq} ({LEVEL_NAMES[T.lvl(nd)]}): p={sig(s):.2f}" for nd, s, qq in top)
           + "\n" + memory(ep).split("\n")[-1]) + (prior_text(ep) if Episode.rprior else "")
    if hint:
        txt += (f"\nReference annotation: the slide is {'POSITIVE' if T.y else 'NEGATIVE'}"
                + (f"; stage {STAGES[T.g]}; largest lesion {T.dmax:.2f} mm." if T.y and T.g >= 0 else "."))
    p.text(txt + q, "q")
    p.text("", "suffix")
    return p


# ----------------------------------------------------------------------------------------------- F turn
def field_prompt(img, mpp, question=FIELD_Q) -> Prompt:
    """Single-field F-turn prompt (also the warm-start reader prompt)."""
    p = Prompt()
    p.text(f"You are an expert pathologist. This is an H&E-stained lymph node image at {mpp:.2f} um/pixel:", "task")
    p.image(img, "img")
    p.text(question, "q")
    p.text("", "suffix")
    return p


def hint_question(q, y):
    """Answer-hint question of the label-privileged teachers (OPSD, ViGOS, Med-OPD) and the F-turn hint view."""
    return q + f" (Hint: the correct answer is {'Yes' if y else 'No'}.)"


def region_prompt(img, mpp, child, cmpp, what, ztext=None, question=REGION_Q):
    """Two-image F view: a field plus one magnified sub-field."""
    p = Prompt()
    p.text(f"You are an expert pathologist. This is an H&E-stained lymph node image at {mpp:.2f} um/pixel:", "task")
    p.image(img, "img")
    p.text(ztext or f"\nMagnified {what} at {cmpp:.2f} um/pixel:", "ztxt")
    p.image(child, "zimg")
    p.text(question, "q")
    p.text("", "suffix")
    return p


def pair_prompt(img, mpp, child, cmpp, what):
    """Teacher F view (reachable view): the field plus one of its executable children (block + leaf, leaf + tile)."""
    return region_prompt(img, mpp, child, cmpp, what)


def f_prompt(ep, pixels, nd, hint=None, tile_for_leaf=None):
    """F turn on field nd: one field image, or a 10x leaf + 40x sub-tile. hint = label (answer-hint teacher view);
    tile_for_leaf shows leaf nd together with that tile (evidence view of the lesion-privileged baselines)."""
    T = ep.T
    if nd[0] == "z" or tile_for_leaf is not None:
        c, t = (nd[1], nd[2]) if nd[0] == "z" else (T.leaf_of(nd), tile_for_leaf)
        lf = T.image(pixels, T.leaf_node(c))
        zt = f"\nMagnified sub-tile {CHILD_KEYS[t]} (row {t // 4 + 1}, column {t % 4 + 1}) at {T.zmpp:.2f} um/pixel:"
        q = REGION_Q if hint is None else hint_question(REGION_Q, hint)
        return region_prompt(lf, float(T.mpp1[c]), T.image(pixels, ("z", c, t)), T.zmpp, "", zt, q)
    q = FIELD_Q if hint is None else hint_question(FIELD_Q, hint)
    return field_prompt(T.image(pixels, nd), T.mpp(nd), q)
