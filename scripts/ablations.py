#!/usr/bin/env python3
# scripts/ablations.py — Ablaciones tabular / imagen / fusión con el mismo CV.

import argparse
import json
import os

import pandas as pd

from src.config import Config
from src.eval.evaluate import summarize_oof
from src.train.cv import run_repeated_cv
from src.utils.device import resolve_device

MODES = ["tabular", "image", "fusion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--mode", default="all", choices=MODES + ["all"],
                    help="Una ablación concreta o 'all' para las tres")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    device = resolve_device(cfg.training.device)
    df = pd.read_csv(cfg.paths.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")

    modes = MODES if args.mode == "all" else [args.mode]
    results = {}
    for mode in modes:
        print(f"\n===== Ablación: {mode} =====")
        oof = run_repeated_cv(cfg, df, device, mode=mode, repeats=args.repeats,
                              artifacts_dir=None)
        summary = summarize_oof(oof)
        results[mode] = summary
        print(json.dumps({"mean": summary["mean"], "std": summary["std"]}, indent=2))

    os.makedirs(cfg.paths.reports_dir, exist_ok=True)
    out_path = os.path.join(cfg.paths.reports_dir, "ablations.json")
    existing = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
    existing.update(results)
    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\n[OK] Resultados de ablaciones en {out_path}")


if __name__ == "__main__":
    main()
