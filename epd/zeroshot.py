"""Zero-shot baseline policy served by vLLM (--vllm <model dir>, evaluation only).

Same N / F / R prompts and budget as the student. Every turn is a constrained next-token choice: one greedy vLLM step
with allowed_token_ids = the first tokens of the valid choices and logprobs_mode = processed_logprobs, i.e. the
full-vocabulary log-softmax restricted to the choices and renormalized.
  N: log pi over the valid actions; F: s = lp(Yes) - lp(No); R: Yes/No score + 4-way stage log-probs.
Each model's own chat template is used; thinking templates get enable_thinking=False.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from .world import ACTS, STAGES


def _first_ids(tok, words):
    out = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t and tok.decode(t[:1]).strip():          # skip a bare leading-space piece (shared by every choice)
            out.add(int(t[0]))
    return sorted(out)


class VLLMPolicy:
    """Drop-in for policy.Policy at evaluation time. path may end in '@fp8' for online weight quantization."""

    def __init__(self, path, tp=1, max_len=16384, gpu_util=0.92):
        from vllm import LLM
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        path, _, quant = path.partition("@")
        self.llm = LLM(model=path, tensor_parallel_size=tp, quantization=quant or None, trust_remote_code=True,
                       max_model_len=max_len, limit_mm_per_prompt={"image": 2}, logprobs_mode="processed_logprobs",
                       max_logprobs=128, gpu_memory_utilization=gpu_util, seed=0, enable_prefix_caching=True)
        tok = self.llm.get_tokenizer()
        self.ids = [_first_ids(tok, [c, " " + c]) for c in ACTS]
        self.gids = [_first_ids(tok, [c, " " + c]) for c in STAGES]
        self.yn = [_first_ids(tok, ["Yes", " Yes"]), _first_ids(tok, ["No", " No"])]
        for grp in (self.ids, self.gids, self.yn):
            flat = [i for g in grp for i in g]
            if any(not g for g in grp) or len(flat) != len(set(flat)):
                raise ValueError(f"{path}: choice tokens empty or shared: {grp}")
        self.student = SimpleNamespace(tokenize=lambda p: p, model=SimpleNamespace(eval=lambda: None))

    @staticmethod
    def _messages(p):
        c = []
        for s in p.segments:
            if s.kind == "image":
                c.append({"type": "image_pil", "image_pil": Image.fromarray(np.asarray(s.content))})
            elif s.content:
                c.append({"type": "text", "text": s.content})
        return [{"role": "user", "content": c}]

    def _choose(self, prompts, groups):
        """groups[b] = list of token-id lists (one per choice) -> [B, max choices] log p (missing -inf)."""
        from vllm import SamplingParams
        sps = []
        for g in groups:
            al = sorted({i for ids in g for i in ids})
            sps.append(SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(al), allowed_token_ids=al))
        outs = self.llm.chat([self._messages(p) for p in prompts], sps, use_tqdm=False,
                             chat_template_kwargs={"enable_thinking": False})
        res = np.full((len(prompts), max(len(g) for g in groups)), -np.inf)
        for b, (o, g) in enumerate(zip(outs, groups)):
            lp = {int(k): v.logprob for k, v in o.outputs[0].logprobs[0].items()}
            for j, ids in enumerate(g):
                v = [lp[i] for i in ids if i in lp and np.isfinite(lp[i])]
                if v:
                    res[b, j] = np.logaddexp.reduce(v)
        return res

    def n(self, prompts, ok):
        ok = np.asarray(ok)
        lg = self._choose(prompts, [[self.ids[k] if o else [] for k, o in enumerate(row)] for row in ok])
        lg = np.where(ok, np.maximum(lg, -60.0), -1e9)          # valid choice outside the returned top-k -> floor
        return torch.log_softmax(torch.as_tensor(lg), -1)

    def f(self, prompts, full=False):
        lg = np.maximum(self._choose(prompts, [self.yn] * len(prompts)), -60.0)
        return torch.as_tensor(np.clip(lg[:, 0] - lg[:, 1], -30, 30))

    def g(self, prompts, full=False):
        lg = self._choose(prompts, [self.gids] * len(prompts))
        return torch.log_softmax(torch.as_tensor(np.maximum(lg, -1e9)), -1)
