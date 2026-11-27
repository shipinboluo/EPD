"""Qwen3-VL student (one shared policy for N/F/R turns), prompt container, EMA teacher and token helpers."""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

LORA_TARGET_LM = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
USER_OPEN = "<|im_start|>user\n"
TURN_CLOSE = "<|im_end|>\n<|im_start|>assistant\n"
FIELD_Q = "\nDoes this image contain metastatic breast carcinoma (tumor cells)? Answer Yes or No."
REGION_Q = "\nDoes this region contain metastatic breast carcinoma (tumor cells)? Answer Yes or No."


# ----------------------------------------------------------------------------------------------- prompts
@dataclass
class Segment:
    kind: str                     # text | image
    content: object               # str or np.ndarray (H, W, 3) uint8
    tag: str = ""


@dataclass
class Prompt:
    """Interleaved text / image segments of one user turn; the empty 'suffix' segment closes the turn."""
    segments: list = field(default_factory=list)

    def text(self, s: str, tag: str = "") -> "Prompt":
        self.segments.append(Segment("text", s, tag))
        return self

    def image(self, img: np.ndarray, tag: str = "") -> "Prompt":
        self.segments.append(Segment("image", img, tag))
        return self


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


# ----------------------------------------------------------------------------------------------- student
class Student:
    """Qwen3-VL + LoRA on the language model (vision tower frozen). Segment-wise tokenization; image placeholders
    are expanded to the processor grid so mm-RoPE positions match the native processor."""

    def __init__(self, model, tokenizer, image_processor, lora: dict | None = None,
                 gradient_checkpointing: bool = False, device: str | None = None):
        for p in model.parameters():
            p.requires_grad_(False)
        if lora:
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(
                r=int(lora["r"]), lora_alpha=int(lora["alpha"]), lora_dropout=float(lora["dropout"]), bias="none",
                target_modules=lora["target_modules"]))
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if device:
            model.to(device)
        self.model, self.tok, self.ip = model, tokenizer, image_processor
        cfg = self.base().config
        self.image_token_id = int(cfg.image_token_id)
        self.vs_id, self.ve_id = int(cfg.vision_start_token_id), int(cfg.vision_end_token_id)
        self.merge = int(cfg.vision_config.spatial_merge_size)
        pad = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = int(pad if pad is not None else 0)
        self._open = self.encode(USER_OPEN)
        self._close = self.encode(TURN_CLOSE)
        self.head = self.base().lm_head

    def base(self):
        m = self.model
        return m.get_base_model() if hasattr(m, "get_base_model") else m

    def core(self):
        return self.base().model

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode(self, s: str) -> list[int]:
        return list(self.tok.encode(s, add_special_tokens=False))

    def tokenize(self, prompt: Prompt) -> dict:
        ids, mm, pix, grids = list(self._open), [0] * len(self._open), [], []
        for seg in prompt.segments:
            if seg.tag == "suffix":
                ids += self._close
                mm += [0] * len(self._close)
            if seg.kind == "text":
                t = self.encode(seg.content)
                ids += t
                mm += [0] * len(t)
            else:
                out = self.ip(images=[seg.content], return_tensors="pt")
                g = out["image_grid_thw"][0]
                n = int(g.prod()) // (self.merge ** 2)
                ids += [self.vs_id] + [self.image_token_id] * n + [self.ve_id]
                mm += [0] + [1] * n + [0]
                pix.append(out["pixel_values"])
                grids.append(g)
        return {"ids": ids, "mm": mm, "pix": pix, "grids": grids, "last": len(ids) - 1}

    def hidden(self, toks: list[dict]) -> list[torch.Tensor]:
        """Last-layer hidden states of a padded batch of tokenized prompts."""
        dev = self.device
        L = max(len(t["ids"]) for t in toks)
        ids = torch.full((len(toks), L), self.pad_id, dtype=torch.long)
        mm = torch.zeros((len(toks), L), dtype=torch.int)
        att = torch.zeros((len(toks), L), dtype=torch.long)
        for b, t in enumerate(toks):
            n = len(t["ids"])
            ids[b, :n] = torch.tensor(t["ids"])
            mm[b, :n] = torch.tensor(t["mm"], dtype=torch.int)
            att[b, :n] = 1
        kw = {}
        pix = [p for t in toks for p in t["pix"]]
        if pix:
            kw["pixel_values"] = torch.cat(pix).to(dev, dtype=next(self.core().visual.parameters()).dtype)
            kw["image_grid_thw"] = torch.stack([g for t in toks for g in t["grids"]]).to(dev)
        with self._lora_bf16():
            out = self.core()(input_ids=ids.to(dev), attention_mask=att.to(dev), mm_token_type_ids=mm.to(dev),
                              use_cache=False, **kw)
        hs = out.last_hidden_state
        return [hs[b, : len(t["ids"])] for b, t in enumerate(toks)]

    def last_logits(self, toks: list[dict]) -> torch.Tensor:
        """Next-token logits at the answer position [B, V] (fp32)."""
        hs = self.hidden(toks)
        return self.head(torch.stack([h[t["last"]] for h, t in zip(hs, toks)])).float()

    def _lora_bf16(self):
        """Run the LoRA adapter matmuls in bf16 under autocast (LoRA master weights stay fp32)."""
        if self.device.type != "cuda" or not hasattr(self.model, "peft_config"):
            return contextlib.nullcontext()
        from peft.helpers import disable_input_dtype_casting
        st = contextlib.ExitStack()
        st.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        st.enter_context(disable_input_dtype_casting(self.model))
        return st


def build_student(base_model: str, reader_adapter: str | None, lora_r: int = 64, device: str = "cuda:0") -> Student:
    """Base Qwen3-VL-8B with the warm-start reader (S0) merged in, plus a fresh LoRA (rank r, alpha 2r)."""
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(base_model)
    m = Qwen3VLForConditionalGeneration.from_pretrained(base_model, dtype=torch.bfloat16,
                                                        attn_implementation="flash_attention_2")
    if reader_adapter:
        m = PeftModel.from_pretrained(m, reader_adapter).merge_and_unload()
    lora = {"r": lora_r, "alpha": 2 * lora_r, "dropout": 0.0, "target_modules": LORA_TARGET_LM}
    return Student(m, proc.tokenizer, proc.image_processor, lora=lora, gradient_checkpointing=True, device=device)


def load_adapter(student: Student, path: str) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(student.model, load_file(str(path) + "/adapter_model.safetensors"))


class EMATeacher:
    """EMA copy of the LoRA parameters, swapped in for teacher forwards: theta_T <- (1 - omega) theta_T + omega theta_S.
    omega = 0 keeps a frozen copy of the initial policy."""

    def __init__(self, params, rate):
        self.p, self.a = params, rate
        self.e = [q.detach().clone() for q in params]

    def update(self):
        with torch.no_grad():
            torch._foreach_lerp_(self.e, [q.detach() for q in self.p], self.a)

    def __enter__(self):
        self.tmp = [q.detach().clone() for q in self.p]
        with torch.no_grad():
            for q, e in zip(self.p, self.e):
                q.copy_(e)

    def __exit__(self, *a):
        with torch.no_grad():
            for q, t in zip(self.p, self.tmp):
                q.copy_(t)
        del self.tmp


# ----------------------------------------------------------------------------------------------- tokens
def token_ids(st, words):
    """First-token ids of each surface form (e.g. 'A' and ' A')."""
    return sorted({st.encode(w)[0] for w in words})


def yes_no_ids(st):
    """Cached decision-token ids: yn = [Yes forms, No forms], ync = canonical [Yes, No]."""
    if not hasattr(st, "_yn"):
        st._yn = dict(yn=[token_ids(st, ["Yes", " Yes"]), token_ids(st, ["No", " No"])],
                      ync=[st.encode("Yes")[0], st.encode("No")[0]])
    return st._yn


def group_logprobs(lp, groups):
    """log-probability of each token group (logsumexp over its surface forms)."""
    return torch.stack([torch.logsumexp(lp[..., g], -1) for g in groups], -1)


def normalize(x, ok):
    x = np.asarray(x, np.float64)
    p = np.where(ok, np.exp(x - x[ok].max()), 0.0)
    return p / p.sum()


def logp_label(s, y):
    """log p(y | finding score s) with p(Yes) = sigmoid(s)."""
    return -np.logaddexp(0.0, -s) if y == 1 else -np.logaddexp(0.0, s)


def full_vocab_logprobs(q, ids, like):
    """Turn a target over a few answer tokens into a full-vocabulary log-distribution shaped like `like`."""
    t = torch.full_like(like, -80.0)
    t[ids] = torch.log(torch.as_tensor(q, dtype=like.dtype, device=like.device).clamp_min(1e-30))
    return F.log_softmax(t, -1)


# ----------------------------------------------------------------------------------------------- divergences
def div_jsd(lpT, lpS, beta=0.5):
    lm = torch.logaddexp(math.log(beta) + lpT, math.log(1 - beta) + lpS)
    return beta * (lpT.exp() * (lpT - lm)).sum(-1) + (1 - beta) * (lpS.exp() * (lpS - lm)).sum(-1)


def div_rkl(lpT, lpS):
    return (lpS.exp() * (lpS - lpT)).sum(-1)


def div_fkl(lpT, lpS):
    return (lpT.exp() * (lpT - lpS)).sum(-1)


# ----------------------------------------------------------------------------------------------- KL-budget projection
def kl_projection(p, A, eps):
    """q ∝ p exp(A / beta) with KL(q || p) = eps (bisection on log10 beta)."""
    def q_of(beta):
        z = np.log(np.maximum(p, 1e-12)) + A / beta
        z -= z.max()
        q = np.exp(z)
        return q / q.sum()

    def kl(q):
        return float(np.sum(q * (np.log(np.maximum(q, 1e-12)) - np.log(np.maximum(p, 1e-12)))))

    lo, hi = -8.0, 8.0
    if kl(q_of(10 ** lo)) <= eps:
        return q_of(10 ** lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if kl(q_of(10 ** mid)) > eps:
            lo = mid
        else:
            hi = mid
    return q_of(10 ** hi)


def verified_target(m, C, r, a, eps):
    """Target q* = argmax_q E_q[A] s.t. KL(q || m) <= eps, with advantages A = r - E_b r on the verified set C
    (b = m|C mixed with uniform, weight a.baseline_mix) and A = 0 off C. Returns (q*, A on C); q* = m when
    eps = 0 or the signal is below a.delta."""
    C = np.asarray(C)
    b = (1 - a.baseline_mix) * m[C] / max(m[C].sum(), 1e-12) + a.baseline_mix / len(C)
    A = np.zeros(len(m))
    A[C] = r - (b * r).sum()
    if eps <= 0 or np.abs(A[C]).max() < a.delta:
        return m, A[C]
    v = np.flatnonzero(m > 0)
    q = np.zeros(len(m))
    q[v] = kl_projection(m[v], A[v], eps)
    return q, A[C]
