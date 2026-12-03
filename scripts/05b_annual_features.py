"""Calcula os atributos anuais (mediana por ano das datas válidas) de cada recorte, de forma retomável (PLANO §4.5).

Lê o cubo um ano por vez. Os anos são os presentes em ``date``. Saída por linha:
``RECORTE <id> written=<n> s=<seg>``, ``SKIP <id>`` e, no fim, ``DONE n_recortes=<n> n_years=<m>``.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import zarr

from terrafm_temporal.data.annual import annual_features, create_annual_store, write_annual_year, years_of_days
from terrafm_temporal.utils import load_config, repo_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    suffix = "_mini" if args.aoi == "mini" else ""
    cube_dir = repo_path(cfg["paths"]["cube" + suffix])
    out_dir = repo_path(cfg["paths"]["annual" + suffix])
    cube_paths = sorted(cube_dir.glob("*.zarr"), key=lambda p: p.name)
    if not cube_paths:
        raise FileNotFoundError(f"no cubes in {cube_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_years = 0
    for path in cube_paths:
        rid = path.stem
        t0 = time.monotonic()
        cube = zarr.open_group(str(path), mode="r")
        days = cube["date"][:]
        done = cube["done"][:] if "done" in cube else np.ones(len(days), bool)
        if not done.all():
            raise RuntimeError(f"cube {rid} incomplete: {int((~done).sum())} dates not done")
        day_year = years_of_days(days)
        years = sorted(int(y) for y in np.unique(day_year))
        n_years = len(years)
        store = create_annual_store(out_dir / f"{rid}.zarr", years, cube["x"].shape[-1])
        written = 0
        for k, y in enumerate(years):
            if store["done"][k]:
                continue
            idx = np.flatnonzero(day_year == y)  # um ano por vez, para não carregar todas as datas
            x = np.stack([cube["x"][int(t)] for t in idx])
            valid = np.stack([cube["valid"][int(t)] for t in idx])
            feat = annual_features(x, valid, days[idx], [y])[0]
            write_annual_year(store, k, feat)
            written += 1
        if written == 0:
            print(f"SKIP {rid}", flush=True)
        else:
            print(f"RECORTE {rid} written={written} s={time.monotonic() - t0:.1f}", flush=True)
    print(f"DONE n_recortes={len(cube_paths)} n_years={n_years}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
