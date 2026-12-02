#!/usr/bin/env python3
# scripts/prepare_data.py — Auditoría del dataset: columnas, distribución del
# target, heatmaps ausentes/ilegibles y estadísticas globales (informativas).
# Las stats de normalización usadas en entrenamiento se calculan por fold
# (solo con train) dentro del pipeline; aquí no se guarda nada.

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

from src.config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    csv_path = cfg.paths.csv
    hm_dir = cfg.paths.heatmaps_dir
    print(f"CSV: {csv_path}\nHeatmaps dir: {hm_dir}")

    if not os.path.exists(csv_path):
        print(f"[ERROR] No existe CSV: {csv_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(hm_dir):
        print(f"[ERROR] No existe directorio de heatmaps: {hm_dir}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"\nFilas: {len(df)} | Columnas: {len(df.columns)}")

    needed = list(cfg.features.numeric) + list(cfg.features.categorical) + ["heatmap_filename", "Target"]
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        print(f"[ADVERTENCIA] Faltan columnas: {missing_cols}")

    dupes = df["heatmap_filename"].duplicated().sum()
    if dupes:
        print(f"[ADVERTENCIA] {dupes} heatmap_filename duplicados")

    nan_counts = df[[c for c in needed if c in df.columns]].isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    if len(nan_counts):
        print(f"[ADVERTENCIA] NaNs en columnas usadas:\n{nan_counts}")

    if "Target" in df.columns:
        vc = df["Target"].value_counts(dropna=False)
        print("\nDistribución Target:")
        for k, v in vc.items():
            print(f"  {k}: {v} ({100.0 * v / len(df):.1f}%)")

    # Verificación de heatmaps + stats globales (informativas)
    vals_sum, vals_sq, n_px = 0.0, 0.0, 0
    shapes = {}
    missing_files = []
    for fname in df["heatmap_filename"].astype(str):
        p_npy = os.path.join(hm_dir, fname.replace(".jpg", ".npy"))
        p_jpg = os.path.join(hm_dir, fname)
        arr = None
        if os.path.exists(p_npy):
            arr = np.array(np.load(p_npy, mmap_mode="r"), dtype=np.float32)
        elif os.path.exists(p_jpg):
            img = cv2.imread(p_jpg, cv2.IMREAD_GRAYSCALE)
            arr = img.astype(np.float32) if img is not None else None
        if arr is None:
            missing_files.append(fname)
            continue
        shapes[arr.shape] = shapes.get(arr.shape, 0) + 1
        vals_sum += float(arr.sum())
        vals_sq += float((arr.astype(np.float64) ** 2).sum())
        n_px += arr.size

    print(f"\nHeatmaps verificados: {len(df) - len(missing_files)} / {len(df)}")
    print(f"Shapes encontradas: {shapes}")
    if missing_files:
        print(f"[ADVERTENCIA] Faltan {len(missing_files)} heatmaps (primeros 10): {missing_files[:10]}")

    # Comprobación inversa: ficheros en disco que ningún jugador referencia.
    # Sin esto, un heatmap huérfano (p.ej. un jugador retirado del CSV) pasa
    # inadvertido indefinidamente: el bucle de arriba solo mira CSV -> disco.
    referenced = set()
    for fname in df["heatmap_filename"].astype(str):
        referenced.add(fname)
        referenced.add(fname.replace(".jpg", ".npy"))
    on_disk = {f for f in os.listdir(hm_dir) if f.endswith((".npy", ".jpg"))}
    orphans = sorted(on_disk - referenced)
    print(f"Heatmaps en disco: {len(on_disk)} | referenciados por el CSV: {len(df)}")
    if orphans:
        print(f"[ADVERTENCIA] {len(orphans)} heatmaps sin fila en el CSV "
              f"(primeros 10): {orphans[:10]}")
    if n_px:
        mean = vals_sum / n_px
        std = float(np.sqrt(max(vals_sq / n_px - mean ** 2, 0.0)))
        print(f"Stats globales (informativas): mean={mean:.6f} std={std:.6f}")


if __name__ == "__main__":
    main()
