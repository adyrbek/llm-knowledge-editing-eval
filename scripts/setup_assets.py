from __future__ import annotations

import argparse
import subprocess
import urllib.request
from pathlib import Path

import yaml

EASYEDIT_REPO = "https://github.com/zjunlp/EasyEdit.git"
COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"
STATS_BASE_URL = "https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats"


def download_file(url: str, dst: Path, min_bytes: int = 1_000_000) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"[skip] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)
    print(f"[ok] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone EasyEdit and download benchmark assets.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    easyedit_root = Path(cfg["paths"]["easyedit_root"])
    stats_dir = Path(cfg["paths"]["stats_dir"]) / "gpt2-xl" / "wikipedia_stats"

    if not easyedit_root.exists():
        print(f"[clone] {EASYEDIT_REPO} -> {easyedit_root}")
        subprocess.run(["git", "clone", "-q", EASYEDIT_REPO, str(easyedit_root)], check=True)
    else:
        print(f"[skip] EasyEdit already exists at {easyedit_root}")

    download_file(COUNTERFACT_URL, Path(cfg["data"]["counterfact_path"]), min_bytes=10_000_000)

    memit_cfg = yaml.safe_load((easyedit_root / "hparams/MEMIT/gpt2-xl.yaml").read_text(encoding="utf-8"))
    alpha_cfg = yaml.safe_load((easyedit_root / "hparams/AlphaEdit/gpt2-xl.yaml").read_text(encoding="utf-8"))

    layers = sorted(set(memit_cfg["layers"]) | set(alpha_cfg["layers"]))
    module_tmp = memit_cfg["rewrite_module_tmp"]
    dtype = memit_cfg.get("mom2_dtype", "float32")
    n_samples = memit_cfg.get("mom2_n_samples", 100000)

    for layer in layers:
        fname = f"{module_tmp.format(layer)}_{dtype}_mom2_{n_samples}.npz"
        download_file(f"{STATS_BASE_URL}/{fname}", stats_dir / fname)


if __name__ == "__main__":
    main()