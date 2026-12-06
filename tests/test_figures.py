"""Teste de fumaça das figuras do artigo (F5, Task 6): recortes 8x8 falsos e dados sintéticos mínimos."""
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
import zarr
from rasterio.crs import CRS
from shapely.geometry import box

from terrafm_temporal.data.mapbiomas import write_labels

S = 8
X0, Y0 = 500000.0, 7500000.0
YEARS = list(range(2017, 2026))
WKT = CRS.from_epsg(32723).to_wkt()


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "09_figures.py"
    spec = importlib.util.spec_from_file_location("figures_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pxbox(c0, r0, c1, r1, col_off=0):
    x = X0 + col_off * S * 10.0
    return box(x + c0 * 10, Y0 - r1 * 10, x + c1 * 10, Y0 - r0 * 10)


def _setup(tmp_path, n_traj=3, seed=7):
    """Dois recortes de test (r000c000/1) e um de train (r000c002, com APP e início, que não pode ser sorteado)."""
    d = tmp_path
    rng = np.random.default_rng(0)
    rids = ["r000c000", "r000c001", "r000c002"]
    pd.DataFrame({"recorte_id": rids, "row": 0, "col": [0, 1, 2], "split": ["test", "test", "train"]}) \
        .to_csv(d / "recortes.csv", index=False)
    for rid in rids:
        cls = rng.choice([0, 3, 15], size=(len(YEARS), S, S)).astype(np.uint8)
        write_labels(d / "labels" / f"{rid}.zarr", YEARS, cls)
        yhat = rng.random((len(YEARS), S, S)) > 0.5
        onset = np.full((S, S), 2020, dtype=np.int16)
        pdir = d / "run" / "pred_test"
        pdir.mkdir(parents=True, exist_ok=True)
        g = zarr.open_group(str(pdir / f"{rid}.zarr"), mode="w")
        g.create_array("yhat", data=yhat)
        g.create_array("onset", data=onset)
        g.create_array("year", data=np.asarray(YEARS, dtype=np.int16))
        a = zarr.open_group(str(d / "annual" / f"{rid}.zarr"), mode="w")
        a.create_array("feat", data=rng.random((len(YEARS), 14, S, S)).astype(np.float16))
        a.create_array("year", data=np.asarray(YEARS, dtype=np.int16))
    (d / "vector").mkdir()
    gpd.GeoDataFrame({"area_ha": [1.0]}, geometry=[_pxbox(0, 0, 16, 8)], crs=WKT).to_file(d / "vector" / "posses.gpkg")
    units = gpd.GeoDataFrame({"cod_imovel": ["A", "B", "C"], "area_ha": 1.0},
                             geometry=[_pxbox(0, 0, 8, 4), _pxbox(0, 4, 8, 8, 1), _pxbox(0, 0, 8, 8, 2)], crs=WKT)
    units.to_file(d / "units.gpkg", driver="GPKG")  # C fica no recorte de train
    data_cfg = {"paths": {"figures": str(d / "figs"), "labels": str(d / "labels"), "annual": str(d / "annual"),
                          "splits": str(d / "recortes.csv"), "vector": str(d / "vector")},
                "app": {"units_file": str(d / "units.gpkg")},
                "bdc": {"grid": {"crs_wkt": WKT, "origin_x": X0, "origin_y": Y0, "res": 10.0}},
                "tiling": {"recorte_px": S}}
    ana = {"ref_year": 2025, "lambdas": [0.5, 0.7, 0.9], "min_px": 10, "figure_years": [2017, 2021, 2025],
           "trajectories": {"n": n_traj, "seed": seed}, "figure_run": str(d / "run")}
    (d / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    (d / "analysis.yaml").write_text(yaml.safe_dump(ana), encoding="utf-8")
    rep = d / "app_report"
    rep.mkdir()
    pd.DataFrame({"cod_imovel": ["A", "B"], "n_px": [32, 32], "f_model": [0.4, 0.9], "f_ref": [0.5, 0.8]}) \
        .to_csv(rep / "units_run.csv", index=False)
    return ["--config", str(d / "data.yaml"), "--analysis", str(d / "analysis.yaml"), "--app-report", str(rep)]


def test_four_figures_are_written(tmp_path, capsys):
    assert _script().main(_setup(tmp_path)) == 0
    out = capsys.readouterr().out
    names = ["fig_maps_2017.png", "fig_maps_2021.png", "fig_maps_2025.png", "fig_onset.png",
             "fig_app_indicator.png", "fig_trajectories.png"]
    for n in names:
        assert (tmp_path / "figs" / n).stat().st_size > 0
        assert f"FIG {n}" in out
    assert out.strip().endswith("DONE")


def test_trajectory_draw_is_deterministic_and_test_app_only(tmp_path):
    args = _setup(tmp_path)
    mod = _script()
    cfg = mod.load_config(args[1])
    ana = mod.load_config(args[3])
    run = mod.repo_path(ana["figure_run"])
    grid = mod.Grid.from_config(cfg)
    rec = pd.read_csv(cfg["paths"]["splits"])
    test = rec[rec["split"] == "test"]
    units = gpd.read_file(cfg["app"]["units_file"]).to_crs(grid.crs)
    px = mod.unit_pixels(units, grid, test)
    a = mod.draw_trajectory_pixels(px, run / "pred_test", 3, 7)
    b = mod.draw_trajectory_pixels(px, run / "pred_test", 3, 7)
    c = mod.draw_trajectory_pixels(px, run / "pred_test", 3, 8)
    assert a == b and len(a) == 3 and len(set(a)) == 3
    assert a != c
    assert {rid for rid, _, _ in a} <= {"r000c000", "r000c001"}  # nunca o recorte de train
    app = {(rid, int(r), int(cc)) for e in px.values() for rid, rr, cs in e for r, cc in zip(rr, cs)}
    assert set(a) <= app


def test_fails_when_app_report_lacks_the_figure_run(tmp_path):
    args = _setup(tmp_path)
    (tmp_path / "app_report" / "units_run.csv").unlink()
    with pytest.raises(SystemExit) as e:
        _script().main(args)
    assert "units_run.csv" in str(e.value)


def test_trajectories_legend_lists_ndvi_p_and_mapbiomas_once(tmp_path):
    args = _setup(tmp_path)
    mod = _script()
    cfg = mod.load_config(args[1])
    run = mod.repo_path(mod.load_config(args[3])["figure_run"])
    picks = [("r000c000", 1, 1), ("r000c000", 2, 2), ("r000c001", 3, 3)]
    fig = mod.build_trajectories_figure(picks, run, mod.repo_path(cfg["paths"]["annual"]),
                                        mod.repo_path(cfg["paths"]["labels"]))
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert texts == ["NDVI (mediana anual)", "P (floresta)", "MapBiomas (floresta)"]
