from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_counterfact, load_fluency_texts
from src.plotting import save_degradation_plots, write_summary_markdown
from src.runner import run_sequential_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential knowledge editing benchmark via EasyEdit.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--scales", nargs="+", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Re-run scales already present in metrics.json.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    methods: list[str] = args.methods or cfg["methods"]
    scales: list[int] = sorted(args.scales or [int(x) for x in cfg["edit_scales"]])
    output_dir = args.output_dir or Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    easyedit_root = Path(cfg["paths"]["easyedit_root"])
    stats_dir = Path(cfg["paths"]["stats_dir"])
    cache_dir = Path(cfg["paths"]["cache_dir"]) if "cache_dir" in cfg["paths"] else None

    samples = load_counterfact(
        path=cfg["data"]["counterfact_path"],
        num_samples=max(scales),
        seed=int(cfg["seed"]),
    )
    fluency_texts = load_fluency_texts(
        path=cfg["data"]["counterfact_path"],
        num_texts=int(cfg["data"]["fluency_samples"]),
    )

    metrics_path = output_dir / "metrics.json"
    errors_path = output_dir / "error_cases.json"
    all_metrics: dict[str, list[dict[str, float | int]]] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    all_errors: dict[str, list[dict[str, object]]] = (
        json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.exists() else {}
    )

    for method in methods:
        method_records = {int(r["num_edits"]): r for r in all_metrics.get(method, [])}

        for scale in scales:
            if not args.force and scale in method_records:
                print(f"[skip] {method} @ {scale} already computed")
                continue

            print(f"\n=== Running {method} | sequential_edits={scale} ===")
            t0 = time.time()
            is_max_scale = scale == scales[-1]

            record, errors = run_sequential_eval(
                method=method,
                samples=samples[:scale],
                fluency_texts=fluency_texts,
                easyedit_root=easyedit_root,
                stats_dir=stats_dir,
                model_name=cfg["model_name"],
                device=int(cfg["device"]),
                cache_dir=cache_dir,
                collect_errors=is_max_scale,
            )

            method_records[scale] = record
            all_metrics[method] = [method_records[k] for k in sorted(method_records)]
            if is_max_scale:
                all_errors[method] = errors

            metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
            errors_path.write_text(json.dumps(all_errors, indent=2), encoding="utf-8")

            print(
                f"[{method} @ {scale}] "
                f"eff={record['efficacy']:.3f} | gen={record['generalization']:.3f} | "
                f"loc={record['locality']:.3f} | ppl={record['perplexity']:.2f} "
                f"({(time.time() - t0):.1f}s)"
            )

    save_degradation_plots(all_metrics, output_dir / "sequential_degradation.png")
    write_summary_markdown(all_metrics, output_dir / "summary_table.md")
    print(f"\nAll results saved to {output_dir}")


if __name__ == "__main__":
    main()