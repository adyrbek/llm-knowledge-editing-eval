# Sequential Knowledge Editing Evaluation (GPT-2 XL)

Benchmark comparing **FT-L**, **MEMIT**, and **AlphaEdit** under sequential knowledge editing (`batch_size=1`) on `gpt2-xl` using the CounterFact dataset via [EasyEdit](https://github.com/zjunlp/EasyEdit).

## Experimental Setup

- **Model:** `gpt2-xl` (1.5B)
- **Dataset:** CounterFact (`seed=42`, evaluated sequentially at `10`, `25`, `50`, and `100` edits)
- **Methods:**
  - `FT` — constrained single-layer fine-tuning baseline
  - `MEMIT` — multi-layer locate-and-edit across MLP layers `13–17`
  - `AlphaEdit` — null-space constrained sequential editing across layers `13–17`
- **Metrics:**
  - **Efficacy:** post-edit rewrite accuracy on edited prompts
  - **Generalization:** accuracy on held-out paraphrase prompts
  - **Locality:** prediction preservation on unrelated neighborhood prompts
  - **Perplexity:** fluency tracked on 40 held-out CounterFact ground-truth sentences

## Results

![Sequential Knowledge Editing Degradation](results/sequential_degradation.png)

| Method | Edits | Efficacy (%) | Generalization (%) | Locality (%) | Perplexity |
|---|---:|---:|---:|---:|---:|
| FT | 10 | 90.0 | 0.0 | 80.0 | 383.68 |
| FT | 25 | 92.0 | 16.0 | 40.0 | 3721.50 |
| FT | 50 | 94.0 | 20.0 | 26.0 | 17765.51 |
| FT | 100 | 96.0 | 19.0 | 16.0 | 54735.66 |
| MEMIT | 10 | 90.0 | 50.0 | 100.0 | 114.35 |
| MEMIT | 25 | 68.0 | 44.0 | 100.0 | 113.69 |
| MEMIT | 50 | 70.0 | 36.0 | 98.0 | 113.01 |
| MEMIT | 100 | 80.0 | 49.0 | 92.0 | 112.62 |
| AlphaEdit | 10 | 100.0 | 70.0 | 100.0 | 114.46 |
| AlphaEdit | 25 | 100.0 | 84.0 | 100.0 | 114.30 |
| AlphaEdit | 50 | 98.0 | 72.0 | 96.0 | 114.57 |
| AlphaEdit | 100 | 98.0 | 71.0 | 92.0 | 113.32 |

### Key Findings

- **Catastrophic degradation in FT-L:** Despite maintaining 90–96% rewrite efficacy, sequential fine-tuning fails to generalize (0–20%) and collapses both neighborhood locality (80% → 16%) and language modeling fluency (perplexity 383.7 → 54,735.7).
- **Stability vs. interference in MEMIT:** MEMIT keeps fluency intact (~113 perplexity) and preserves locality (92–100%), but sequential single-edit updates introduce interference that lowers efficacy (68–80%) and generalization (36–50%).
- **Null-space protection in AlphaEdit:** Projecting parameter updates onto the null space of pre-trained key representations maintains 98–100% efficacy and 70–84% generalization across 100 sequential edits without degrading perplexity (~113–115) or locality (92–100%).

## Project Structure

```text
llm-knowledge-editing-eval/
├── configs/
│   └── experiment.yaml         # Model, scales, seed, and asset paths
├── src/
│   ├── data.py                 # CounterFact sampling and EasyEdit batch formatting
│   ├── metrics.py              # Metric aggregation, perplexity, and failure-case logging
│   ├── runner.py               # EasyEdit wrapper with local null-space projection caching
│   └── plotting.py             # Multi-panel degradation plots and Markdown tables
├── scripts/
│   ├── setup_assets.py         # Clones EasyEdit and downloads CounterFact + GPT-2 XL stats
│   ├── run_benchmark.py        # Resumable CLI runner for sequential evaluation
│   └── merge_results.py        # Merges partial runs and regenerates artifacts
└── results/
    ├── metrics.json
    ├── error_cases.json
    ├── summary_table.md
    └── sequential_degradation.png
```

## Reproduction

```bash
pip install -r requirements.txt
python scripts/setup_assets.py --config configs/experiment.yaml
python scripts/run_benchmark.py --config configs/experiment.yaml
```

To run a subset of methods or edit scales (resumable across sessions):

```bash
python scripts/run_benchmark.py --config configs/experiment.yaml --methods AlphaEdit --scales 25 50 100
```