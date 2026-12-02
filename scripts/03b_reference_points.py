"""Sorteia os pontos de referência estratificados e grava o CSV para a interpretação manual (PLANO §3.4).

Candidatos: centros dos pixels de 10 m dos rótulos alinhados (``paths.labels``).
  - ``posses``: pixels dentro de ``posses.gpkg`` (``paths.vector``);
  - ``val``: pixels dos recortes com ``split == "val"`` em ``paths.splits`` (só completam a cota);
  - ``app_aleatorio``: pixels dentro de ``app.gpkg`` e das Posses, qualquer que seja a trajetória (só ``posses``).
Os anos y2017..y2025 e ``fonte`` ficam vazios. O script recusa sobrescrever ``paths.gold``.
Saída: uma linha ``GOLD <estrato>=<n_posses>+<n_val>`` por estrato e ``WARN`` se a cota não foi atingida.
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import zarr
from shapely.geometry import box

from terrafm_temporal.data.reference import sample_points, to_reference_table, trajectory_strata, write_reference_csv
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path


def _inside(geom, shape, transform) -> np.ndarray:
    """Máscara dos pixels cujo centro cai dentro de ``geom``."""
    return rasterio.features.geometry_mask([geom], out_shape=shape, transform=transform, invert=True)


def _recorte_candidates(labels_path, recorte, regiao, mask, app_mask, ref_cfg) -> pd.DataFrame:
    """Candidatos de um recorte: pixels de ``mask`` com estrato diferente de ``nenhum`` e, se há ``app_mask``, os de APP."""
    g = zarr.open_group(str(labels_path), mode="r")
    years = [int(y) for y in g["year"][:]]
    strata = trajectory_strata(g["mb_class"][:], years, tuple(ref_cfg["gain_years"]), int(ref_cfg["silviculture_min_years"]))
    parts = []
    sel = mask & (strata != "nenhum")
    if sel.any():
        parts.append((np.nonzero(sel), strata[sel]))
    if app_mask is not None and (mask & app_mask).any():
        sel_app = mask & app_mask
        parts.append((np.nonzero(sel_app), np.full(int(sel_app.sum()), "app_aleatorio")))
    frames = []
    for (rows, cols), estrato in parts:
        t = recorte.transform
        x, y = t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e
        frames.append(pd.DataFrame({"x": x, "y": y, "estrato": estrato, "regiao": regiao}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["x", "y", "estrato", "regiao"])


def build_candidates(data_cfg: dict, grid: Grid) -> tuple[pd.DataFrame, list[int]]:
    vector = repo_path(data_cfg["paths"]["vector"])
    posses = gpd.read_file(vector / "posses.gpkg").to_crs(grid.crs_wkt).geometry.union_all()
    app = gpd.read_file(vector / "app.gpkg").to_crs(grid.crs_wkt).geometry.union_all()
    app_posses = app.intersection(posses)
    splits = pd.read_csv(repo_path(data_cfg["paths"]["splits"]))
    labels_dir = repo_path(data_cfg["paths"]["labels"])
    ref_cfg = data_cfg["reference"]
    shape = (grid.size_px, grid.size_px)

    frames, years = [], None
    for row in splits.itertuples():
        rec = grid.recorte(row.row, row.col)
        regions = []
        if row.split == "val":
            regions.append(("val", np.ones(shape, bool), None))
        if box(*rec.bounds).intersects(posses):
            m = _inside(posses, shape, rec.transform)
            regions.append(("posses", m, _inside(app_posses, shape, rec.transform) if m.any() else None))
        for regiao, mask, app_mask in regions:
            if not mask.any():
                continue
            frames.append(_recorte_candidates(labels_dir / f"{rec.id}.zarr", rec, regiao, mask, app_mask, ref_cfg))
            if years is None:
                years = [int(y) for y in zarr.open_group(str(labels_dir / f"{rec.id}.zarr"), mode="r")["year"][:]]
    if years is None:
        raise ValueError("no recorte intersects the Posses or has split == 'val'")
    return pd.concat([f for f in frames if len(f)], ignore_index=True), years


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    data_cfg = load_config(args.config)
    grid = Grid.from_config(data_cfg)
    ref = data_cfg["reference"]
    gold = repo_path(data_cfg["paths"]["gold"])
    if gold.exists():
        print(f"ERROR {gold} already exists; refusing to overwrite manual labels", flush=True)
        return 1

    cands, years = build_candidates(data_cfg, grid)
    pts = sample_points(cands, ref["quotas"], float(ref["min_spacing_m"]), int(ref["seed"]))
    for estrato, quota in ref["quotas"].items():
        sub = pts[pts["estrato"] == estrato]
        n_p, n_v = int((sub["regiao"] == "posses").sum()), int((sub["regiao"] == "val").sum())
        print(f"GOLD {estrato}={n_p}+{n_v}", flush=True)
        if n_p + n_v < quota:
            print(f"WARN {estrato} got {n_p + n_v} of quota={quota}: not enough candidates", flush=True)
    write_reference_csv(to_reference_table(pts, grid, years), gold)
    print(f"WROTE {gold} n={len(pts)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
