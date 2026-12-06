"""Camadas vetoriais da F1 (PLANO §3.3 e §3.5).

``--step posses``: delimita a sub-bacia das Posses pelo MDE, monta a zona de teste (Posses + buffer)
e divide os recortes de Extrema em treino, validação e teste. Grava ``posses.gpkg``,
``test_zone.gpkg`` e ``extrema.gpkg`` em ``paths.vector`` e a tabela de recortes em ``paths.splits``.
Saída: ``POSSES area_ha=... bbox=...`` e ``SPLIT train=... val=... test=...``.

``--step app_units`` (F5): agrupa as feições de APP do SICAR (mesmo filtro de tema) por ``cod_imovel``, recorta às Posses
(``posses.gpkg``) e grava ``app.units_file``, uma linha por imóvel. Saída: ``APP_UNITS n=... area_ha=... overlap_ha=...`` e ``DONE``.

``--step app``: lê a camada de APP do pacote SICAR (``app.sicar_dir``; shapefile ou GPKG, zips aninhados aceitos),
filtra os temas por ``app.sicar_tema_field``/``app.sicar_tema_contains``, recorta para Extrema, dissolve e grava ``app.gpkg`` em ``paths.vector``. Saída: ``APP area_ha=... source=sicar``.
"""
from __future__ import annotations

import argparse

from rasterio.warp import transform_bounds

import geopandas as gpd
from shapely.ops import unary_union

from terrafm_temporal.data.app import load_extrema, load_posses, load_sicar_app, load_sicar_app_units, test_zone
from terrafm_temporal.data.tiling import Grid, assign_splits
from terrafm_temporal.utils import load_config, repo_path


def step_posses(data_cfg: dict, aoi_cfg: dict) -> None:
    grid = Grid.from_config(data_cfg)
    extrema = load_extrema(data_cfg, aoi_cfg)
    posses = load_posses(data_cfg, aoi_cfg, grid)
    zone = test_zone(posses, float(aoi_cfg["posses"]["test_buffer_m"]))

    vector = repo_path(data_cfg["paths"]["vector"])
    vector.mkdir(parents=True, exist_ok=True)
    posses.to_file(vector / "posses.gpkg", driver="GPKG")
    zone.to_file(vector / "test_zone.gpkg", driver="GPKG")
    extrema.to_file(vector / "extrema.gpkg", driver="GPKG")

    recortes = grid.recortes_intersecting(extrema.geometry.union_all())
    sp = data_cfg["split"]
    df = assign_splits(recortes, zone.geometry.union_all(), sp["val_frac"], sp["block_recortes"], sp["seed"])
    out = repo_path(data_cfg["paths"]["splits"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    lon0, lat0, lon1, lat1 = transform_bounds(grid.crs, "EPSG:4326", *posses.total_bounds, densify_pts=21)
    print(f"POSSES area_ha={posses.area_ha.iloc[0]:.1f} bbox={lon0:.5f},{lat0:.5f},{lon1:.5f},{lat1:.5f}", flush=True)
    n = df["split"].value_counts()
    print(f"SPLIT train={n.get('train', 0)} val={n.get('val', 0)} test={n.get('test', 0)}", flush=True)


def step_app(data_cfg: dict, aoi_cfg: dict) -> None:
    extrema = load_extrema(data_cfg, aoi_cfg)
    app_cfg = data_cfg["app"]
    app = load_sicar_app(
        repo_path(app_cfg["sicar_dir"]),
        extrema,
        tema_field=app_cfg.get("sicar_tema_field"),
        tema_contains=app_cfg.get("sicar_tema_contains"),
    )
    vector = repo_path(data_cfg["paths"]["vector"])
    vector.mkdir(parents=True, exist_ok=True)
    app.to_file(vector / "app.gpkg", driver="GPKG")
    print(f"APP area_ha={app.area_ha.iloc[0]:.1f} source=sicar", flush=True)


def step_app_units(data_cfg: dict) -> None:
    app_cfg = data_cfg["app"]
    posses = gpd.read_file(repo_path(data_cfg["paths"]["vector"]) / "posses.gpkg")
    units = load_sicar_app_units(
        repo_path(app_cfg["sicar_dir"]),
        posses,
        tema_field=app_cfg.get("sicar_tema_field"),
        tema_contains=app_cfg.get("sicar_tema_contains"),
    )
    out = repo_path(app_cfg["units_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    units.to_file(out, driver="GPKG")
    # área em mais de uma unidade: soma das áreas menos a área da união
    overlap_ha = float(units.area.sum() - unary_union(units.geometry.values).area) / 1e4
    print(f"APP_UNITS n={len(units)} area_ha={units.area_ha.sum():.2f} overlap_ha={overlap_ha:.2f}", flush=True)
    print("DONE", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--aoi-config", default="configs/aoi.yaml")
    ap.add_argument("--step", required=True, choices=["posses", "app", "app_units"])
    args = ap.parse_args(argv)
    data_cfg, aoi_cfg = load_config(args.config), load_config(args.aoi_config)
    if args.step == "posses":
        step_posses(data_cfg, aoi_cfg)
    elif args.step == "app":
        step_app(data_cfg, aoi_cfg)
    elif args.step == "app_units":
        step_app_units(data_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
