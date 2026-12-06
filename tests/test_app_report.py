"""Testes do relatório por APP (F5): recortes 8x8 falsos, predições e rótulos em Zarr temporários."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
import zarr
from rasterio.crs import CRS
from shapely.geometry import MultiPolygon, box
import geopandas as gpd

from terrafm_temporal.app_report import app_metrics, outside_pixels, unit_fraction, unit_pixels
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tiling import Grid

S = 8
X0, Y0 = 500000.0, 7500000.0
YEARS = [2024, 2025]


def _grid():
    return Grid(crs_wkt=CRS.from_epsg(32723).to_wkt(), origin_x=X0, origin_y=Y0, res=10.0, size_px=S)


def _recortes(ids=("r000c000", "r000c001")):
    return pd.DataFrame({"recorte_id": list(ids), "row": [0] * len(ids), "col": list(range(len(ids)))})


def _px_box(c0, r0, c1, r1, col_off=0):
    """Retângulo cobrindo os pixels [c0,c1)x[r0,r1) do recorte de coluna ``col_off`` (centros dentro)."""
    x = X0 + col_off * S * 10.0
    return box(x + c0 * 10, Y0 - r1 * 10, x + c1 * 10, Y0 - r0 * 10)


def _units(geoms: dict):
    return gpd.GeoDataFrame({"cod_imovel": list(geoms), "area_ha": 1.0}, geometry=list(geoms.values()),
                            crs=_grid().crs_wkt)


def _write_pred(pred_dir, rid, yhat_2025):
    pred_dir.mkdir(parents=True, exist_ok=True)
    yhat = np.zeros((2, S, S), dtype=bool)
    yhat[1] = yhat_2025
    g = zarr.open_group(str(pred_dir / f"{rid}.zarr"), mode="w")
    g.create_array("yhat", data=yhat)
    g.create_array("year", data=np.asarray(YEARS, dtype=np.int16))


def _write_labels(labels_dir, rid, cls_2025):
    labels_dir.mkdir(parents=True, exist_ok=True)
    cls = np.zeros((2, S, S), dtype=np.uint8)
    cls[1] = cls_2025
    write_labels(labels_dir / f"{rid}.zarr", YEARS, cls)


# ---------------------------------------------------------------- unit_pixels

def test_unit_pixels_center_rule_and_two_recortes():
    # A cobre colunas 2..5 e linhas 1..2 do recorte 0 (8 px); B cruza a borda entre os dois recortes
    geom_b = _px_box(6, 4, 8, 6, 0).union(_px_box(0, 4, 2, 6, 1))
    px = unit_pixels(_units({"A": _px_box(2, 1, 6, 3), "B": geom_b}), _grid(), _recortes())
    n_a = sum(len(r) for _, r, _ in px["A"])
    assert n_a == 8
    assert {rid for rid, _, _ in px["B"]} == {"r000c000", "r000c001"}
    assert sum(len(r) for _, r, _ in px["B"]) == 8


def test_unit_pixels_excludes_pixels_whose_center_is_outside():
    # o retângulo cobre só 40% do pixel da coluna 0: o centro (a 5 m) fica fora
    geom = box(X0 + 6, Y0 - 10, X0 + 30, Y0)
    px = unit_pixels(_units({"A": geom}), _grid(), _recortes())
    rid, rows, cols = px["A"][0]
    assert sorted(cols.tolist()) == [1, 2]


def test_outside_pixels_counts_pixels_beyond_test_recortes():
    geom = _px_box(0, 0, 4, 2, col_off=2)  # 8 px em um recorte que não é de test
    assert outside_pixels(_units({"A": geom}), _grid(), _recortes()) == 8
    assert outside_pixels(_units({"A": _px_box(0, 0, 4, 2)}), _grid(), _recortes()) == 0


# ---------------------------------------------------------------- unit_fraction

def test_fj_uses_common_valid_mask(tmp_path):
    cls = np.zeros((S, S), dtype=np.uint8)
    cls[0, :4] = 3        # floresta em 4 px da linha 0
    cls[0, 4:6] = 0       # nodata em 2 px (-1)
    cls[0, 6:] = 15       # pasto em 2 px
    yhat = np.zeros((S, S), dtype=bool)
    yhat[0, :2] = True    # modelo acerta 2 dos 4 de floresta
    yhat[0, 4:6] = True   # modelo diz floresta onde não há rótulo: não conta
    _write_pred(tmp_path / "pred", "r000c000", yhat)
    _write_labels(tmp_path / "lab", "r000c000", cls)
    px = unit_pixels(_units({"A": _px_box(0, 0, 8, 1)}), _grid(), _recortes(("r000c000",)))
    df = unit_fraction(px, tmp_path / "pred", tmp_path / "lab", 2025)
    assert list(df.columns) == ["cod_imovel", "n_px", "f_model", "f_ref"]
    row = df.iloc[0]
    assert row["n_px"] == 6
    assert row["f_model"] == pytest.approx(2 / 6)
    assert row["f_ref"] == pytest.approx(4 / 6)


def test_fj_without_valid_pixels_is_nan(tmp_path):
    _write_pred(tmp_path / "pred", "r000c000", np.ones((S, S), bool))
    _write_labels(tmp_path / "lab", "r000c000", np.zeros((S, S), np.uint8))  # tudo nodata
    px = unit_pixels(_units({"A": _px_box(0, 0, 2, 2)}), _grid(), _recortes(("r000c000",)))
    row = unit_fraction(px, tmp_path / "pred", tmp_path / "lab", 2025).iloc[0]
    assert row["n_px"] == 0 and np.isnan(row["f_model"]) and np.isnan(row["f_ref"])


# ---------------------------------------------------------------- app_metrics

def test_min_px_excludes_small_units():
    df = pd.DataFrame({"cod_imovel": ["a", "b", "c", "d"], "n_px": [50, 9, 0, 10],
                       "f_model": [0.5, 1.0, np.nan, 0.2], "f_ref": [0.7, 0.0, np.nan, 0.2]})
    m = app_metrics(df, [0.5], min_px=10)
    assert m["n_units"] == 2 and m["n_excluded"] == 2
    assert m["excluded"] == {"no_valid_px": 1, "below_min_px": 1}
    assert m["mae"] == pytest.approx(0.1)  # só a (0,2) e d (0,0)


def test_alert_agreement():
    df = pd.DataFrame({"cod_imovel": list("abcd"), "n_px": [20] * 4,
                       "f_model": [0.6, 0.8, 0.4, 0.95], "f_ref": [0.6, 0.6, 0.8, 0.85]})
    m = app_metrics(df, [0.5, 0.7, 0.9], min_px=10)
    # lambda 0,5: modelo [F,F,T,F], ref [F,F,F,F] -> 3/4; alertas 1 e 0
    assert m["lambdas"]["0.5"] == {"agree": 0.75, "n_alert_model": 1, "n_alert_ref": 0}
    # lambda 0,7: modelo [T,F,T,F], ref [T,T,F,F] -> 2/4; alertas 2 e 2
    assert m["lambdas"]["0.7"] == {"agree": 0.5, "n_alert_model": 2, "n_alert_ref": 2}
    # lambda 0,9: modelo [T,T,T,F], ref [T,T,T,T] -> 3/4
    assert m["lambdas"]["0.9"]["agree"] == 0.75


# ---------------------------------------------------------------- script

def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "08_app_report.py"
    spec = importlib.util.spec_from_file_location("app_report_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(tmp_path, gpus=("GPU-X", "GPU-X"), unit_col_off=0):
    cls = np.zeros((S, S), dtype=np.uint8)
    cls[:4] = 3
    labels = tmp_path / "labels"
    _write_labels(labels, "r000c000", cls)
    _write_labels(labels, "r000c001", cls)
    pd.DataFrame({"recorte_id": ["r000c000", "r000c001", "r000c002"], "row": 0, "col": [0, 1, 2],
                  "split": ["test", "test", "train"]}).to_csv(tmp_path / "recortes.csv", index=False)
    units = _units({"A": _px_box(0, 0, 8, 8, unit_col_off), "B": _px_box(0, 2, 8, 6, unit_col_off)})
    units.to_file(tmp_path / "units.gpkg", driver="GPKG")
    data_cfg = {"paths": {"runs": str(tmp_path / "runs"), "tables": str(tmp_path / "tables"),
                          "labels": str(labels), "splits": str(tmp_path / "recortes.csv")},
                "app": {"units_file": str(tmp_path / "units.gpkg")},
                "bdc": {"grid": {"crs_wkt": _grid().crs_wkt, "origin_x": X0, "origin_y": Y0, "res": 10.0}},
                "tiling": {"recorte_px": S}}
    ana = {"ref_year": 2025, "lambdas": [0.5, 0.7, 0.9], "min_px": 10, "onset_k": [2, 3]}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    (tmp_path / "analysis.yaml").write_text(yaml.safe_dump(ana), encoding="utf-8")
    runs = []
    for name, gpu, ref in (("p", gpus[0], False), ("ref", gpus[1], True)):
        d = tmp_path / "old" / f"20260101-0000_{name}"
        d.mkdir(parents=True)
        cfg = {"model": {"name": name}, "aoi": "extrema", "gpu": gpu, "seed": 1}
        (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        for rid in ("r000c000", "r000c001"):
            yhat = (cls == 3) if ref else np.zeros((S, S), bool)
            _write_pred(d / "pred_test", rid, yhat)
        runs.append(d)
    return runs


def _args(tmp_path, runs):
    a = ["--config", str(tmp_path / "data.yaml"), "--analysis", str(tmp_path / "analysis.yaml"),
         "--table", "f5_app_t"]
    for r in runs:
        a += ["--run", str(r)]
    return a


def test_reference_run_has_zero_error(tmp_path, capsys):
    runs = _setup(tmp_path)
    assert _script().main(_args(tmp_path, runs)) == 0
    out = capsys.readouterr().out
    assert "APP run=20260101-0000_ref mae=0.0000" in out and out.strip().endswith("DONE")
    [rd] = list((tmp_path / "runs").glob("*_app_report"))
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    assert m["runs"]["20260101-0000_ref"]["mae"] == 0.0
    assert m["runs"]["20260101-0000_p"]["mae"] > 0
    assert m["overlap_px"] == 32  # B (linhas 2..5) cai inteira dentro de A
    cfg = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
    assert {"analysis", "runs_read", "git_commit", "git_dirty"} <= set(cfg)
    assert (rd / "units_20260101-0000_p.csv").exists() and (rd / "units_20260101-0000_ref.csv").exists()
    table = (tmp_path / "tables" / "f5_app_t.md").read_text(encoding="utf-8")
    assert table.splitlines()[0] == ("| modelo | rodada | mae_F | n_units | agree_0.5 | agree_0.7 | agree_0.9 "
                                     "| alertas_modelo_0.7 | alertas_ref_0.7 |")
    assert "GPU-X" in table


def test_script_fails_when_app_pixels_outside_test(tmp_path):
    runs = _setup(tmp_path, unit_col_off=2)
    with pytest.raises(SystemExit) as e:
        _script().main(_args(tmp_path, runs))
    assert "outside" in str(e.value)
    assert not (tmp_path / "runs").exists()


def test_script_fails_on_mixed_gpus(tmp_path):
    runs = _setup(tmp_path, gpus=("GPU-X", "GPU-Y"))
    with pytest.raises(SystemExit) as e:
        _script().main(_args(tmp_path, runs))
    assert "gpu" in str(e.value)
