from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

METHOD_STYLES = {
    "FT": {"color": "#d62728", "marker": "s", "linestyle": "--"},
    "MEMIT": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "AlphaEdit": {"color": "#2ca02c", "marker": "^", "linestyle": "-"},
}


def save_degradation_plots(
    results: dict[str, list[dict[str, float | int]]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=180)
    panels = [
        ("efficacy", "Efficacy (Rewrite Success)", True),
        ("generalization", "Generalization (Paraphrase)", True),
        ("locality", "Locality (Neighborhood Retention)", True),
        ("perplexity", "Fluency (Held-Out Perplexity, lower is better)", False),
    ]
    all_scales = sorted(
        {int(r["num_edits"]) for records in results.values() for r in records}
    )

    for ax, (key, title, is_pct) in zip(axes.flat, panels):
        for method, records in results.items():
            ordered = sorted(records, key=lambda r: int(r["num_edits"]))
            xs = [int(r["num_edits"]) for r in ordered]
            ys = [float(r[key]) * (100.0 if is_pct else 1.0) for r in ordered]
            style = METHOD_STYLES.get(method, {"marker": "o", "linestyle": "-"})
            ax.plot(xs, ys, label=method, linewidth=2.2, markersize=6, **style)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Sequential Edits")
        ax.set_ylabel("Score (%)" if is_pct else "Perplexity (log scale)")
        if all_scales:
            ax.set_xticks(all_scales)
        if is_pct:
            ax.set_ylim(-5, 105)
        else:
            ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True)

    fig.suptitle(
        "Sequential Knowledge Editing on GPT-2 XL (CounterFact)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(
    results: dict[str, list[dict[str, float | int]]],
    output_path: Path,
) -> None:
    lines = [
        "# Sequential Knowledge Editing Results (GPT-2 XL, CounterFact)",
        "",
        "| Method | Edits | Efficacy (%) | Generalization (%) | Locality (%) | Perplexity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, records in results.items():
        for r in sorted(records, key=lambda x: int(x["num_edits"])):
            lines.append(
                f"| {method} | {int(r['num_edits'])} | "
                f"{float(r['efficacy']) * 100:.1f} | "
                f"{float(r['generalization']) * 100:.1f} | "
                f"{float(r['locality']) * 100:.1f} | "
                f"{float(r['perplexity']):.2f} |"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")