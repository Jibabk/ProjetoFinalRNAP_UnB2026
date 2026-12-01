"""Exporta o MapBiomas C11 de Extrema (GEE) e grava os rótulos alinhados por recorte (PLANO §3.3).

Saídas: ``<raw>/mapbiomas/extrema_c11_<y0>_<y1>.tif`` e ``<labels>/<recorte_id>.zarr``.
Se o GeoTIFF já existe, a exportação não acessa a rede.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import rasterio

from terrafm_temporal.data.app import load_extrema
from terrafm_temporal.data.mapbiomas import align_to_recorte, export_extrema, write_labels
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, repo_path

_BBOX_MARGIN_DEG = 0.01


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--aoi-config", default="configs/aoi.yaml")
    args = ap.parse_args(argv)

    data_cfg, aoi_cfg = load_config(args.config), load_config(args.aoi_config)
    grid = Grid.from_config(data_cfg)
    y0, y1 = (int(v) for v in aoi_cfg["extrema"]["years"])
    years = list(range(y0, y1 + 1))

    extrema = load_extrema(data_cfg, aoi_cfg)
    w, s, e, n = extrema.to_crs("EPSG:4326").total_bounds
    m = _BBOX_MARGIN_DEG
    bbox = (float(w) - m, float(s) - m, float(e) + m, float(n) + m)
    tif = repo_path(data_cfg["paths"]["raw"]) / "mapbiomas" / f"extrema_c11_{y0}_{y1}.tif"
    export_extrema(data_cfg["mapbiomas"], bbox, years, tif)

    with rasterio.open(tif) as src:
        if src.count != len(years):
            raise ValueError(f"{tif} has {src.count} bands, expected {len(years)} ({y0}-{y1})")

    recortes = grid.recortes_intersecting(extrema.geometry.union_all())
    labels_dir = repo_path(data_cfg["paths"]["labels"])
    labels_dir.mkdir(parents=True, exist_ok=True)
    for r in recortes:
        write_labels(labels_dir / f"{r.id}.zarr", years, align_to_recorte(tif, r, grid),
                     source=data_cfg["mapbiomas"]["asset"])
    print(f"LABELS n_recortes={len(recortes)} years={y0}-{y1}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
