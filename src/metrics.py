from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.data import EditSample


def _flatten_floats(obj: Any) -> list[float]:
    if isinstance(obj, (int, float, np.floating)):
        return [float(obj)]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_floats(item))
        return out
    if isinstance(obj, dict):
        out = []
        for val in obj.values():
            out.extend(_flatten_floats(val))
        return out
    return []


def _extract_locality_acc(locality_block: Any) -> list[float]:
    if not isinstance(locality_block, dict):
        return []
    out: list[float] = []
    for key, val in locality_block.items():
        if key == "acc" or key.endswith("_acc"):
            out.extend(_flatten_floats(val))
        elif isinstance(val, dict):
            out.extend(_extract_locality_acc(val))
    return out


def summarize_easyedit_metrics(
    raw_metrics: list[dict[str, Any]],
    stage: str = "post",
) -> dict[str, float]:
    efficacy_vals: list[float] = []
    generalization_vals: list[float] = []
    locality_vals: list[float] = []

    for entry in raw_metrics:
        block = entry.get(stage, {})
        efficacy_vals.extend(_flatten_floats(block.get("rewrite_acc", [])))
        generalization_vals.extend(_flatten_floats(block.get("rephrase_acc", [])))
        locality_vals.extend(_extract_locality_acc(block.get("locality", {})))

    return {
        "efficacy": float(np.mean(efficacy_vals)) if efficacy_vals else 0.0,
        "generalization": float(np.mean(generalization_vals)) if generalization_vals else 0.0,
        "locality": float(np.mean(locality_vals)) if locality_vals else 0.0,
    }


@torch.inference_mode()
def compute_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
) -> float:
    model.eval()
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    for text in texts:
        ids = tokenizer.encode(text, return_tensors="pt").to(device)
        if ids.shape[1] < 2:
            continue
        out = model(input_ids=ids, labels=ids)
        n_pred = ids.shape[1] - 1
        total_nll += float(out.loss.item()) * n_pred
        total_tokens += n_pred

    avg_nll = min(total_nll / max(total_tokens, 1), 20.0)
    return math.exp(avg_nll)


@torch.inference_mode()
def collect_error_cases(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    samples: list[EditSample],
    raw_metrics: list[dict[str, Any]],
    max_cases: int = 8,
) -> list[dict[str, Any]]:
    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.eos_token_id
    cases: list[dict[str, Any]] = []

    for idx, (sample, entry) in enumerate(zip(samples, raw_metrics)):
        post = entry.get("post", {})
        eff_scores = _flatten_floats(post.get("rewrite_acc", []))
        loc_scores = _extract_locality_acc(post.get("locality", {}))
        eff_ok = bool(eff_scores and np.mean(eff_scores) >= 0.5)
        loc_ok = bool(loc_scores and np.mean(loc_scores) >= 0.5)

        if eff_ok and loc_ok:
            continue

        inputs = tokenizer(sample.prompt, return_tensors="pt").to(device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=15,
            do_sample=False,
            pad_token_id=pad_id,
        )
        completion = tokenizer.decode(
            gen_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        cases.append(
            {
                "edit_step": idx + 1,
                "case_id": sample.case_id,
                "prompt": sample.prompt,
                "target_old": sample.target_old,
                "target_new": sample.target_new,
                "efficacy_passed": eff_ok,
                "locality_passed": loc_ok,
                "neighbor_prompt": sample.neighborhood_prompt,
                "generated_completion": completion,
            }
        )
        if len(cases) >= max_cases:
            break

    return cases