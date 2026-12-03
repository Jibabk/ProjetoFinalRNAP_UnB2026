"""Grava as amostras por pixel de B2 (TempCNN): ``train.npz`` (2048 por recorte) e ``val.npz`` (1024 por recorte).

Só abre recortes de ``train`` e ``val``. No mini, ``val`` usa o recorte de ``train`` (teste de fumaça, como na F3).
Saída: ``RECORTE <id> split=<s> n=<n> s=<seg>`` e, por split, ``DONE split=<s> n_pixels=<n>``.
"""
from __future__ import annotations

import argparse

import numpy as np

from terrafm_temporal.data.pixels import build_samples
from terrafm_temporal.utils import load_config, repo_path

N_PER_RECORTE = {"train": 2048, "val": 1024}
SEED = 2026


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = repo_path(cfg["paths"]["pixel_samples_mini" if args.aoi == "mini" else "pixel_samples"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, n in N_PER_RECORTE.items():
        source = "train" if args.aoi == "mini" else split  # no mini, val = o recorte de train
        out = build_samples(
            cfg, source, args.aoi, n, SEED,
            on_recorte=lambda rid, k, s, split=split: print(f"RECORTE {rid} split={split} n={k} s={s:.1f}", flush=True))
        np.savez_compressed(out_dir / f"{split}.npz", **out)
        print(f"DONE split={split} n_pixels={len(out['x'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
