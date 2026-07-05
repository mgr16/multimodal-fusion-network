#!/usr/bin/env python3
# scripts/train.py — Entrenamiento con KFold (opcionalmente repetido) y evaluación OOF.

import argparse
import json
import os

import pandas as pd

from src.config import Config
from src.eval.evaluate import find_best_threshold, summarize_oof
from src.train.cv import run_repeated_cv
from src.train.fold_runner import HEATMAP_COL, TARGET_COL
from src.utils.device import resolve_device


def check_columns(df: pd.DataFrame, cols: list, ctx: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {ctx}: {missing}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Repeticiones del KFold con seeds distintas (CV repetido)")
    ap.add_argument("--mode", default="fusion", choices=["fusion", "tabular", "image"])
    ap.add_argument("--tag", default=None,
                    help="Sufijo para los ficheros de reports (p.ej. 'bugfix224')")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    device = resolve_device(cfg.training.device)
    print(f"Device: {device} | repeats: {args.repeats} | mode: {args.mode}")

    df = pd.read_csv(cfg.paths.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")
    check_columns(df, list(cfg.features.numeric) + list(cfg.features.categorical)
                  + [TARGET_COL, HEATMAP_COL], "dataset base")

    oof = run_repeated_cv(cfg, df, device, mode=args.mode, repeats=args.repeats,
                          artifacts_dir=cfg.paths.artifacts_dir)

    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(cfg.paths.reports_dir, exist_ok=True)
    oof_path = os.path.join(cfg.paths.reports_dir, f"oof{suffix}.csv")
    oof.to_csv(oof_path, index=False)
    print(f"[OK] OOF guardado en {oof_path}")

    summary = summarize_oof(oof)
    metrics_path = os.path.join(cfg.paths.reports_dir, f"metrics_oof{suffix}.json")
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Métricas OOF en {metrics_path}")
    print(json.dumps({"mean": summary["mean"], "std": summary["std"]}, indent=2))

    # Umbral global de despliegue: elegido sobre el OOF del repeat 0.
    oof0 = oof[oof["repeat"] == 0]
    thr_global = find_best_threshold(oof0["Target"].values, oof0["oof_proba"].values)
    os.makedirs(cfg.paths.artifacts_dir, exist_ok=True)
    with open(os.path.join(cfg.paths.artifacts_dir, "threshold_global.txt"), "w") as f:
        f.write(str(thr_global))
    print(f"[OK] Umbral global de despliegue: {thr_global:.3f}")


if __name__ == "__main__":
    main()
