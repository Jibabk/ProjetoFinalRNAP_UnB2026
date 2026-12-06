"""Testes da sensibilidade do início (F5, 07b): pastas falsas com pred_test/ em Zarr temporários."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
import zarr
from pyproj import Transformer
from rasterio.crs import CRS

from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.evaluate import gold_metrics
from terrafm_temporal.postprocess import onset_year

S = 8
X0, Y0 = 500000.0, 7500000.0
YEARS = list(range(2017, 2026))


def _grid():
    return Grid(crs_wkt=CRS.from_epsg(32723).to_wkt(), origin_x=X0, origin_y=Y0, res=10.0, size_px=S)


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "07b_onset_sensitivity.py"
    spec = importlib.util.spec_from_file_location("onset_sens_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_pred(pred_dir, rid, yhat):
    pred_dir.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(str(pred_dir / f"{rid}.zarr"), mode="w")
    g.create_array("yhat", data=yhat)
    g.create_array("onset", data=onset_year(yhat, YEARS, k=2))
    g.create_array("year", data=np.asarray(YEARS, dtype=np.int16))


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _series(*ones):
    s = np.zeros(len(YEARS), dtype=bool)
    for y in ones:
        s[YEARS.index(y)] = True
    return s


def _setup(tmp_path, gpus=("GPU-X",), gold=False):
    pd.DataFrame({"recorte_id": ["r000c000", "r000c001", "r000c002"], "row": 0, "col": [0, 1, 2],
                  "split": ["test", "test", "train"]}).to_csv(tmp_path / "recortes.csv", index=False)
    paths = {"runs": str(tmp_path / "runs"), "tables": str(tmp_path / "tables"),
             "splits": str(tmp_path / "recortes.csv"), "gold": str(tmp_path / "gold.csv")}
    data_cfg = {"paths": paths,
                "bdc": {"grid": {"crs_wkt": _grid().crs_wkt, "origin_x": X0, "origin_y": Y0, "res": 10.0}},
                "tiling": {"recorte_px": S}}
    ana = {"ref_year": 2025, "lambdas": [0.5, 0.7, 0.9], "min_px": 10, "onset_k": [2, 3]}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    (tmp_path / "analysis.yaml").write_text(yaml.safe_dump(ana), encoding="utf-8")
    runs = []
    for i, gpu in enumerate(gpus):
        d = tmp_path / "old" / f"20260101-000{i}_m{i}"
        d.mkdir(parents=True)
        cfg = {"model": {"name": f"m{i}"}, "aoi": "extrema", "gpu": gpu, "seed": 1}
        (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        (d / "metrics.json").write_text("{}", encoding="utf-8")
        for j, rid in enumerate(("r000c000", "r000c001")):
            yhat = np.zeros((len(YEARS), S, S), dtype=bool)
            if j == 0:
                yhat[:, 0, 0] = _series(2019, 2020)          # k=2: início 2019; k=3: nenhum
                yhat[:, 0, 1] = _series(2019, 2020, 2021)    # início 2019 em k=2 e k=3
                yhat[:, 0, 2] = _series(2022, 2023, 2024, 2025)  # início 2022 em k=2 e k=3
            _write_pred(d / "pred_test", rid, yhat)
        _write_pred(d / "pred_test", "r000c002", np.ones((len(YEARS), S, S), bool))  # recorte de train: ignorado
        runs.append(d)
    if gold:
        g = _grid()
        lon, lat = Transformer.from_crs(g.crs_wkt, 4326, always_xy=True).transform(X0 + 5, Y0 - 5)
        ys = {f"y{a}": [1 if a >= 2019 else 0] for a in YEARS}  # início 2019 em k=2 e k=3
        pd.DataFrame({"id": ["P1"], "lon": [lon], "lat": [lat], "estrato": ["ganho"], **ys}).to_csv(
            tmp_path / "gold.csv", index=False)
    return runs


def _args(tmp_path, runs):
    a = ["--config", str(tmp_path / "data.yaml"), "--analysis", str(tmp_path / "analysis.yaml"),
         "--split", "test", "--table", "f5_onset_t"]
    for r in runs:
        a += ["--run", str(r)]
    return a


def test_counts_per_year_for_each_k(tmp_path, capsys):
    runs = _setup(tmp_path)
    assert _script().main(_args(tmp_path, runs)) == 0
    out = capsys.readouterr().out
    assert out.strip().endswith("DONE") and "ONSET run=20260101-0000_m0" in out
    [rd] = list((tmp_path / "runs").glob("*_onset_k"))
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    c = m["runs"]["20260101-0000_m0"]["counts"]
    assert c["2"] == {"2018": 0, "2019": 2, "2020": 0, "2021": 0, "2022": 1, "2023": 0, "2024": 0}
    assert c["3"] == {"2018": 0, "2019": 1, "2020": 0, "2021": 0, "2022": 1, "2023": 0, "2024": 0}
    assert m["ks"] == [2, 3]
    cfg = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
    assert {"analysis", "runs_read", "git_commit", "git_dirty"} <= set(cfg)
    table = (tmp_path / "tables" / "f5_onset_t.md").read_text(encoding="utf-8")
    assert table.splitlines()[0].startswith("| modelo | rodada | k | 2018 | 2019 |")
    assert "GPU-X" in table
    # sem pontos de referência: colunas ref_* em "—"
    assert [c.strip() for c in table.splitlines()[2].split("|")[-4:-1]] == ["—", "—", "GPU-X"]


def test_onset_sensitivity_reads_only(tmp_path):
    runs = _setup(tmp_path)
    before = _hashes(runs[0])
    assert _script().main(_args(tmp_path, runs)) == 0
    assert _hashes(runs[0]) == before


def test_gold_onset_per_k(tmp_path):
    runs = _setup(tmp_path, gold=True)
    assert _script().main(_args(tmp_path, runs)) == 0
    [rd] = list((tmp_path / "runs").glob("*_onset_k"))
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    g = m["runs"]["20260101-0000_m0"]["gold"]
    # o ponto cai no pixel (0, 0) de r000c000: predição 2019 (k=2) ou nenhum início (k=3); referência 2019
    assert g["2"]["onset_exact"]["value"] == 1.0 and g["2"]["onset_pm1"]["value"] == 1.0
    assert g["3"]["onset_exact"]["value"] == 0.0 and g["3"]["onset_pm1"]["value"] == 0.0


def test_gold_not_interpreted_gives_dash(tmp_path):
    runs = _setup(tmp_path)
    pd.DataFrame({"id": ["P1"], "lon": [-46.0], "lat": [-22.0], "estrato": ["ganho"],
                  **{f"y{a}": [np.nan] for a in YEARS}}).to_csv(tmp_path / "gold.csv", index=False)
    assert _script().main(_args(tmp_path, runs)) == 0
    [rd] = list((tmp_path / "runs").glob("*_onset_k"))
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    assert m["runs"]["20260101-0000_m0"]["gold"] == {"2": "not_interpreted", "3": "not_interpreted"}


def test_gold_metrics_k_argument_defaults_to_two():
    yhat = np.zeros((9, S, S), bool)
    yhat[:, 0, 0] = _series(2019, 2020)
    pts = pd.DataFrame({"estrato": ["ganho"], "recorte_id": ["r0"], "row": [0], "col": [0],
                        **{f"y{a}": [1 if a >= 2019 else 0] for a in YEARS}})
    for k, expected in ((None, 1.0), (2, 1.0), (3, 0.0)):
        pred = {"yhat": yhat, "onset": onset_year(yhat, YEARS, k=k or 2)}
        kw = {} if k is None else {"k": k}
        assert gold_metrics(pts, {"r0": pred}, YEARS, **kw)["onset_exact"]["value"] == expected


def test_script_fails_on_mixed_gpus(tmp_path):
    runs = _setup(tmp_path, gpus=("GPU-X", "GPU-Y"))
    with pytest.raises(SystemExit) as e:
        _script().main(_args(tmp_path, runs))
    assert "gpu" in str(e.value)
    assert not (tmp_path / "runs").exists()
