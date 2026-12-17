from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plotting import save_degradation_plots, write_summary_markdown


def merge_metrics(
    base: dict[str, list[dict[str, float | int]]],
    extra: dict[str, list[dict[str, float | int]]],
) -> dict[str, list[dict[str, float | int]]]:
    merged: dict[str, dict[int, dict[str, float | int]]] = {}
    for source in (base, extra):
        for method, records in source.items():
            bucket = merged.setdefault(method, {})
            for rec in records:
                bucket[int(rec["num_edits"])] = rec

    return {
        method: [records[k] for k in sorted(records)]
        for method, records in merged.items()
    }


def merge_errors(
    base: dict[str, list[dict[str, Any]]],
    extra: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    merged = dict(base)
    merged.update(extra)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge partial benchmark outputs and regenerate plots.")
    parser.add_argument("--base-dir", type=Path, required=True, help="Directory with FT/MEMIT/partial AlphaEdit.")
    parser.add_argument("--extra-dir", type=Path, required=True, help="Directory with remaining AlphaEdit runs.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_metrics = json.loads((args.base_dir / "metrics.json").read_text(encoding="utf-8"))
    extra_metrics = json.loads((args.extra_dir / "metrics.json").read_text(encoding="utf-8"))
    final_metrics = merge_metrics(base_metrics, extra_metrics)

    (args.output_dir / "metrics.json").write_text(
        json.dumps(final_metrics, indent=2), encoding="utf-8"
    )

    base_err_path = args.base_dir / "error_cases.json"
    extra_err_path = args.extra_dir / "error_cases.json"
    if base_err_path.exists() or extra_err_path.exists():
        base_errors = json.loads(base_err_path.read_text(encoding="utf-8")) if base_err_path.exists() else {}
        extra_errors = json.loads(extra_err_path.read_text(encoding="utf-8")) if extra_err_path.exists() else {}
        final_errors = merge_errors(base_errors, extra_errors)
        (args.output_dir / "error_cases.json").write_text(
            json.dumps(final_errors, indent=2), encoding="utf-8"
        )

    save_degradation_plots(final_metrics, args.output_dir / "sequential_degradation.png")
    write_summary_markdown(final_metrics, args.output_dir / "summary_table.md")
    print(f"Merged results written to {args.output_dir}")


if __name__ == "__main__":
    main()