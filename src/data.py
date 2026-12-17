from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EditSample:
    case_id: int
    subject: str
    prompt: str
    target_old: str
    target_new: str
    rephrase_prompt: str
    neighborhood_prompt: str


def load_counterfact(
    path: str | Path,
    num_samples: int,
    seed: int = 42,
) -> list[EditSample]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    samples: list[EditSample] = []
    for idx in indices:
        item = raw[idx]
        rw = item["requested_rewrite"]
        subject = rw["subject"]
        prompt = rw["prompt"].format(subject)
        paraphrases = item.get("paraphrase_prompts", [])
        neighbors = item.get("neighborhood_prompts", [])

        if not (subject and subject in prompt and paraphrases and neighbors):
            continue

        samples.append(
            EditSample(
                case_id=item["case_id"],
                subject=subject,
                prompt=prompt,
                target_old=rw["target_true"]["str"],
                target_new=rw["target_new"]["str"],
                rephrase_prompt=paraphrases[0],
                neighborhood_prompt=neighbors[0],
            )
        )
        if len(samples) >= num_samples:
            break

    return samples


def to_easyedit_batch(samples: list[EditSample]) -> dict[str, object]:
    return {
        "prompts": [s.prompt for s in samples],
        "ground_truth": [s.target_old for s in samples],
        "target_new": [s.target_new for s in samples],
        "subject": [s.subject for s in samples],
        "rephrase_prompts": [s.rephrase_prompt for s in samples],
        "locality_inputs": {
            "neighborhood": {
                "prompt": [s.neighborhood_prompt for s in samples],
                "ground_truth": [s.target_old for s in samples],
            }
        },
    }


def load_fluency_texts(
    path: str | Path,
    num_texts: int = 40,
    offset: int = 5000,
) -> list[str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    texts: list[str] = []
    for item in raw[offset:]:
        rw = item["requested_rewrite"]
        prompt = rw["prompt"].format(rw["subject"])
        truth = rw["target_true"]["str"]
        texts.append(f"{prompt} {truth}.")
        if len(texts) >= num_texts:
            break
    return texts