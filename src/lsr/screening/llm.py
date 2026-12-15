"""LLM title/abstract screener using open-weight instruction models.

Runs on a Kaggle (or any CUDA) GPU with vLLM when available, otherwise Hugging Face
transformers. The model receives the review's eligibility criteria and one record, and must
answer with JSON: {"decision": "include"|"exclude"|"unsure", "confidence": 0-1,
"criterion": "<first criterion that fails, or 'all met'>"}.

How it is used in the engine
----------------------------
* **Cold start** - before any human labels exist, LLM confidence orders the first batch
  (``prior_scores`` in ``active_learning.simulate``).
* **Second screener** - records ranked below the stopping point are sent to the LLM; any
  "include"/"unsure" is pushed back to a human. This targets exactly the records a
  classifier misses (eligibility hinging on follow-up length, comparator, design).
* **Evaluation** - ``evaluate`` reports sensitivity, specificity and work saved on labelled
  benchmark reviews (SYNERGY ships eligibility criteria for each review).

LLM outputs are never final decisions on their own; they are logged with the model id and
prompt hash so every run is reproducible.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

SYSTEM = (
    "You are an experienced systematic reviewer screening titles and abstracts. "
    "Be inclusive when information is missing: exclude only when a criterion is clearly "
    "not met. Answer with a single JSON object and nothing else."
)

TEMPLATE = """Review question:
{question}

Inclusion criteria:
{include}

Exclusion criteria:
{exclude}

Record
Title: {title}
Abstract: {abstract}

Return JSON: {{"decision": "include" | "exclude" | "unsure", "confidence": <0-1>, "criterion": "<first criterion clearly not met, or 'all met'>"}}"""


@dataclass
class LLMDecision:
    decision: str
    confidence: float
    criterion: str
    raw: str

    @property
    def score(self) -> float:
        """Signed score usable for ranking: high = likely include."""
        c = min(max(self.confidence, 0.0), 1.0)
        return {"include": 1 + c, "unsure": 1.0, "exclude": 1 - c}.get(self.decision, 1.0)


def build_prompt(question: str, include: list[str], exclude: list[str], title: str, abstract: str,
                 max_abstract_chars: int = 3500) -> str:
    return TEMPLATE.format(question=question.strip(),
                           include="\n".join(f"- {c}" for c in include),
                           exclude="\n".join(f"- {c}" for c in exclude),
                           title=title or "", abstract=(abstract or "")[:max_abstract_chars])


def parse(text: str) -> LLMDecision:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    d = str(j.get("decision", "unsure")).lower()
    if d not in ("include", "exclude", "unsure"):
        d = "unsure"
    try:
        conf = float(j.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    return LLMDecision(d, conf, str(j.get("criterion", "")), text)


class Screener:
    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 96,
                 backend: str = "auto"):
        self.model_id = model
        self.max_new_tokens = max_new_tokens
        self.backend = backend
        self._llm = None

    def _load(self):  # pragma: no cover - needs a GPU
        if self._llm is not None:
            return
        if self.backend in ("auto", "vllm"):
            try:
                from vllm import LLM, SamplingParams
                self._llm = ("vllm", LLM(self.model_id, dtype="half", max_model_len=4096),
                             SamplingParams(temperature=0, max_tokens=self.max_new_tokens))
                return
            except ImportError:
                if self.backend == "vllm":
                    raise
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.model_id)
        mdl = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype="auto", device_map="auto")
        self._llm = ("hf", mdl, tok)

    def _chat(self, prompt: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    def __call__(self, prompts: list[str]) -> list[LLMDecision]:  # pragma: no cover - GPU
        self._load()
        kind = self._llm[0]
        if kind == "vllm":
            _, llm, sp = self._llm
            outs = llm.chat([self._chat(p) for p in prompts], sp)
            return [parse(o.outputs[0].text) for o in outs]
        _, mdl, tok = self._llm
        res = []
        for p in prompts:
            ids = tok.apply_chat_template(self._chat(p), add_generation_prompt=True,
                                          return_tensors="pt").to(mdl.device)
            out = mdl.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            res.append(parse(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
        return res

    def prompt_hash(self, prompt: str) -> str:
        return hashlib.sha1((self.model_id + SYSTEM + prompt).encode()).hexdigest()[:12]


def evaluate(decisions: list[LLMDecision], y: np.ndarray) -> dict:
    """Treat include + unsure as 'send to human'."""
    y = np.asarray(y).astype(int)
    send = np.array([d.decision != "exclude" for d in decisions])
    tp = int((send & (y == 1)).sum())
    fn = int((~send & (y == 1)).sum())
    tn = int((~send & (y == 0)).sum())
    fp = int((send & (y == 0)).sum())
    return {"sensitivity": tp / max(1, tp + fn), "specificity": tn / max(1, tn + fp),
            "work_saved": float((~send).mean()), "n": int(len(y)), "missed_includes": fn,
            "unsure_rate": float(np.mean([d.decision == "unsure" for d in decisions]))}


def stratified_sample(df: pd.DataFrame, n_incl: int = 50, n_excl: int = 450, seed: int = 0) -> pd.DataFrame:
    """Evaluation sample that keeps every include when a review has fewer than n_incl."""
    inc = df[df.label_included == 1]
    exc = df[df.label_included == 0]
    return pd.concat([inc.sample(min(n_incl, len(inc)), random_state=seed),
                      exc.sample(min(n_excl, len(exc)), random_state=seed)]).sample(frac=1, random_state=seed)
