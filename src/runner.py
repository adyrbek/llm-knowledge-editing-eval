from __future__ import annotations

import gc
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data import EditSample, to_easyedit_batch
from src.metrics import collect_error_cases, compute_perplexity, summarize_easyedit_metrics


def _load_easyedit_classes(easyedit_root: Path):
    root_str = str(easyedit_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from easyeditor import (
        AlphaEditHyperParams,
        BaseEditor,
        FTHyperParams,
        MEMITHyperParams,
    )

    return BaseEditor, {
        "FT": FTHyperParams,
        "MEMIT": MEMITHyperParams,
        "AlphaEdit": AlphaEditHyperParams,
    }


def _build_hparams(
    method: str,
    hparams_cls: Any,
    easyedit_root: Path,
    model_name: str,
    device: int,
    stats_dir: Path,
    cache_dir: Path | None = None,
):
    src_yaml = easyedit_root / "hparams" / method / "gpt2-xl.yaml"
    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))

    cfg["model_name"] = model_name
    cfg["device"] = device
    if "batch_size" in cfg:
        cfg["batch_size"] = 1
    if "stats_dir" in cfg:
        cfg["stats_dir"] = str(stats_dir.resolve())
    if "P_loc" in cfg:
        # EasyEdit hardcodes saving P to ./null_space_project.pt in CWD
        local_p = Path("null_space_project.pt").resolve()
        if not local_p.exists() and cache_dir is not None:
            cached_p = (cache_dir / "null_space_project.pt").resolve()
            if cached_p.exists():
                shutil.copy2(cached_p, local_p)
        cfg["P_loc"] = str(local_p)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
        yaml.safe_dump(cfg, tmp)
        tmp_path = Path(tmp.name)

    try:
        hparams = hparams_cls.from_hparams(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    if hasattr(hparams, "batch_size"):
        hparams.batch_size = 1
    return hparams


def run_sequential_eval(
    method: str,
    samples: list[EditSample],
    fluency_texts: list[str],
    easyedit_root: Path,
    stats_dir: Path,
    model_name: str,
    device: int,
    cache_dir: Path | None = None,
    collect_errors: bool = False,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    BaseEditor, hparams_map = _load_easyedit_classes(easyedit_root)
    if method not in hparams_map:
        raise ValueError(f"Unsupported method: {method}")

    hparams = _build_hparams(
        method=method,
        hparams_cls=hparams_map[method],
        easyedit_root=easyedit_root,
        model_name=model_name,
        device=device,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
    )

    editor = BaseEditor.from_hparams(hparams)
    batch = to_easyedit_batch(samples)

    raw_metrics, edited_model, _ = editor.edit(
        prompts=batch["prompts"],
        ground_truth=batch["ground_truth"],
        target_new=batch["target_new"],
        subject=batch["subject"],
        rephrase_prompts=batch["rephrase_prompts"],
        locality_inputs=batch["locality_inputs"],
        sequential_edit=True,
    )

    if method == "AlphaEdit" and cache_dir is not None:
        local_p = Path("null_space_project.pt").resolve()
        cached_p = (cache_dir / "null_space_project.pt").resolve()
        if local_p.exists() and not cached_p.exists():
            cached_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_p, cached_p)

    summary = summarize_easyedit_metrics(raw_metrics, stage="post")
    pre_summary = summarize_easyedit_metrics(raw_metrics, stage="pre")
    ppl = compute_perplexity(edited_model, editor.tok, fluency_texts)

    record: dict[str, float | int] = {
        "num_edits": len(samples),
        "efficacy": summary["efficacy"],
        "generalization": summary["generalization"],
        "locality": summary["locality"],
        "perplexity": ppl,
        "pre_efficacy": pre_summary["efficacy"],
    }

    errors: list[dict[str, Any]] = []
    if collect_errors:
        errors = collect_error_cases(edited_model, editor.tok, samples, raw_metrics)

    del editor, edited_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return record, errors