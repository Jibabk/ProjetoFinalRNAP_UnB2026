"""Testes da avaliação por pixel e por pontos de referência (sintéticos, CPU, offline)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import zarr
from pyproj import Transformer
from rasterio.crs import CRS
from torch import nn

import terrafm_temporal.evaluate as ev
from terrafm_temporal.data.annual import N_FEAT, create_annual_store, write_annual_year
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.data.tokens import create_token_store, write_token_date
from terrafm_temporal.evaluate import gold_metrics, pixel_metrics, point_pixels, predict_split, split_metrics
from terrafm_temporal.postprocess import onset_year

S, N, D = 224, 196, 768
YEARS = list(range(2017, 2026))


# ---------------------------------------------------------------- pixel_metrics

def test_pixel_metrics_ignore_nodata():
    t = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([1, 0, 0, 1, 1, 0])
    base = pixel_metrics(p, t)
    t2 = np.concatenate([t, [-1, -1, -1]])
    for extra in ([0, 0, 0], [1, 1, 1], [1, 0, 1]):
        assert pixel_metrics(np.concatenate([p, extra]), t2) == base
    assert base["n"] == 6


def test_pixel_metrics_known_values():
    # TP=2, FP=1, FN=1, TN=4
    t = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    m = pixel_metrics(p, t)
    assert m["f1_forest"] == pytest.approx(2 / 3)
    assert m["bal_acc"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert m["n"] == 8


# ---------------------------------------------------------------- point_pixels

def _grid():
    return Grid(crs_wkt=CRS.from_epsg(32723).to_wkt(), origin_x=500000.0, origin_y=7500000.0, res=10.0, size_px=S)


def test_point_pixels_maps_lonlat():
    g = _grid()
    side = S * g.res
    x_min, y_max = g.origin_x + 4 * side, g.origin_y - 3 * side  # recorte r003c004
    to_ll = Transformer.from_crs(g.crs_wkt, 4326, always_xy=True)

    def ll(x, y):
        return to_ll.transform(x, y)

    in_lon, in_lat = ll(x_min + 20.5 * 10, y_max - 10.5 * 10)  # centro do pixel (row 10, col 20)
    other_lon, other_lat = ll(x_min + 5 * side, y_max - 2 * side)  # recorte que não está no split
    far_lon, far_lat = ll(x_min + 2.5 * side, y_max - 0.5 * side)  # recorte r003c006: também fora
    pts = pd.DataFrame({"id": ["a", "b", "c"], "lon": [in_lon, other_lon, far_lon],
                        "lat": [in_lat, other_lat, far_lat]})
    rec = pd.DataFrame({"recorte_id": ["r003c004"], "row": [3], "col": [4], "x_min": [x_min], "y_max": [y_max]})
    out = point_pixels(pts, g, rec)
    assert out.loc[0, "recorte_id"] == "r003c004"
    assert (out.loc[0, "row"], out.loc[0, "col"]) == (10, 20)
    assert (out["recorte_id"].iloc[1:] == "").all()
    assert list(out["id"]) == ["a", "b", "c"]


# ---------------------------------------------------------------- gold_metrics

def _points(rows):
    """rows: lista de (estrato, série de 9 valores ou None, recorte_id, row, col)."""
    recs = []
    for i, (estrato, ys, rid, r, c) in enumerate(rows):
        d = {"id": f"P{i}", "estrato": estrato, "recorte_id": rid, "row": r, "col": c}
        for k, y in enumerate(YEARS):
            d[f"y{y}"] = np.nan if ys is None else ys[k]
        recs.append(d)
    return pd.DataFrame(recs)


def _pred(yhat_by_pixel, size=8):
    """Predição sintética de um recorte: yhat_by_pixel = {(row, col): série bool de 9 anos}."""
    yhat = np.zeros((9, size, size), bool)
    for (r, c), s in yhat_by_pixel.items():
        yhat[:, r, c] = s
    return {"yhat": yhat, "onset": onset_year(yhat, YEARS, k=2)}


def test_gold_not_interpreted():
    pts = _points([("ganho", None, "r0", 0, 0), ("floresta_estavel", None, "r0", 1, 1)])
    assert gold_metrics(pts, {"r0": _pred({})}, YEARS) == "not_interpreted"


def test_gold_ignores_uncertain_and_outside_points():
    s_ok = [0, 0, 1, 1, 1, 1, 1, 1, 1]
    s_unc = [0, 0, -1, -1, 1, 1, 1, 1, 1]  # 2 anos incertos
    pts = _points([
        ("ganho", s_ok, "r0", 0, 0),
        ("ganho", s_unc, "r0", 1, 1),
        ("floresta_estavel", [1] * 9, "", -1, -1),  # fora de qualquer recorte do split
    ])
    pred = _pred({(0, 0): [0, 0, 1, 1, 1, 1, 1, 1, 1], (1, 1): [0] * 9})
    m = gold_metrics(pts, {"r0": pred}, YEARS)
    assert m["annual"]["n"] == 9 + 7  # 9 do primeiro, 7 do segundo, nada do terceiro
    assert m["gain_f1"]["n"] == 16
    # só o ponto 2 erra: 5 anos 1 previstos como 0 (os 2 anos incertos não contam)
    assert m["annual"]["f1_forest"] == pytest.approx(2 * 7 / (2 * 7 + 0 + 5))
    # só o primeiro ponto tem os 9 anos em {0,1}
    assert m["onset_exact"]["n"] == 1 and m["onset_pm1"]["n"] == 1


def test_gold_onset_tolerance():
    ref = [0, 0, 0, 1, 1, 1, 1, 1, 1]  # início de referência 2020
    pts = _points([("ganho", ref, "r0", 0, 0)])
    pred = _pred({(0, 0): [0, 0, 0, 0, 1, 1, 1, 1, 1]})  # início previsto 2021
    m = gold_metrics(pts, {"r0": pred}, YEARS)
    assert m["onset_exact"]["value"] == 0.0
    assert m["onset_pm1"]["value"] == 1.0
    assert m["onset_exact"]["n"] == 1


def test_gold_onset_pm1_needs_both_positive():
    ref = [0, 0, 0, 1, 1, 1, 1, 1, 1]  # início 2020
    pts = _points([("ganho", ref, "r0", 0, 0), ("nao_floresta_estavel", [0] * 9, "r0", 1, 1)])
    pred = _pred({(0, 0): [0] * 9, (1, 1): [0, 0, 0, 0, 1, 1, 1, 1, 1]})  # 0 vs 2020; 2021 vs 0
    m = gold_metrics(pts, {"r0": pred}, YEARS)
    assert m["onset_exact"]["value"] == 0.0 and m["onset_pm1"]["value"] == 0.0
    assert m["onset_exact"]["n"] == 2


# ---------------------------------------------------------------- predição

class _Stub(nn.Module):
    """Modelo sintético: logits fixos [B,Y,S,S] que ignoram a entrada."""

    def __init__(self, *a, **k):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        y = batch["annual"].shape[1]
        out = -torch.ones(1, y, S, S) + 0 * self.w
        out[:, :, :, 1] = 1.0  # coluna 1: floresta o tempo todo
        out[:, 0, :, 0] = -1.0
        out[:, 1:, :, 0] = 1.0  # coluna 0: nasce no 2º ano
        return out


def _make_run(tmp_path, aoi="extrema", splits=None, n_years=4):
    """Cria dados sintéticos, uma rodada e a configuração de dados; devolve (data_cfg, run_dir)."""
    splits = splits or {"r0": "test"}
    sfx = "_mini" if aoi == "mini" else ""
    tok, ann, lab = tmp_path / ("tokens" + sfx), tmp_path / ("annual" + sfx), tmp_path / "labels"
    for p in (tok, ann, lab):
        p.mkdir(exist_ok=True)
    years = list(range(2026 - n_years, 2026))
    days = np.array([(np.datetime64(f"{y}-06-10") - np.datetime64("1970-01-01")).astype(int) for y in years],
                    np.int32)
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    # rótulo: floresta nas colunas 0 (a partir do 2º ano) e 1; o resto é não floresta
    truth = np.zeros((n_years, S, S), bool)
    truth[:, :, 1] = True
    truth[1:, :, 0] = True
    cls = np.where(truth, 3, 1).astype(np.uint8)
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,{i * 2240.0},0.0,{sp},b{i}")
        st = create_token_store(tok / f"{rid}.zarr", days, N, D)
        for t in range(len(days)):
            write_token_date(st, t, np.zeros((N, D), np.float16), np.ones(N, bool), np.full(N, 100, np.int16))
        write_labels(lab / f"{rid}.zarr", years, cls)
        a = create_annual_store(ann / f"{rid}.zarr", years, S)
        for y in range(n_years):
            write_annual_year(a, y, np.zeros((N_FEAT, S, S), np.float16))
    (tmp_path / "recortes.csv").write_text("\n".join(lines) + "\n")
    data_cfg = {"paths": {"splits": str(tmp_path / "recortes.csv"), "labels": str(lab),
                          "runs": str(tmp_path / "runs"), "tables": str(tmp_path / "tables"),
                          "gold": str(tmp_path / "gold.csv"),
                          "tokens": str(tmp_path / "tokens"), "annual": str(tmp_path / "annual"),
                          "tokens_mini": str(tmp_path / "tokens_mini"), "annual_mini": str(tmp_path / "annual_mini")},
                "bdc": {"grid": {"crs_wkt": CRS.from_epsg(32723).to_wkt(), "origin_x": 0.0, "origin_y": 0.0,
                                 "res": 10.0}},
                "tiling": {"recorte_px": S}}
    run = tmp_path / "runs" / "20260101-0000_stub"
    run.mkdir(parents=True)
    cfg = {"model": {"name": "stub", "head": "mean", "d": 8, "decoder": {"hidden": 4, "n_layers": 1}},
           "train": {"seed": 1, "device": "cpu"}, "aoi": aoi, "seed": 1, "git_commit": "x", "git_dirty": False}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.save(_Stub().state_dict(), run / "model.pth")
    return data_cfg, run, years


@pytest.fixture
def stub_model(monkeypatch):
    monkeypatch.setattr(ev, "build_model", lambda cfg: _Stub())


def test_predict_split_writes_onset(tmp_path, stub_model):
    data_cfg, run, years = _make_run(tmp_path)  # anos 2022..2025
    out = predict_split(run, data_cfg, "test", "extrema")
    assert out == run / "pred_test"
    g = zarr.open_group(str(out / "r0.zarr"), mode="r")
    yhat, onset, age = g["yhat"][:], g["onset"][:], g["age"][:]
    assert yhat.dtype == bool and yhat.shape == (4, S, S)
    assert onset.dtype == np.int16 and age.dtype == np.int16 and onset.shape == (S, S)
    assert list(g["year"][:]) == years
    assert yhat[:, 0, 0].tolist() == [False, True, True, True]
    assert onset[0, 0] == 2023 and age[0, 0] == 2  # idade = 2025 - início
    assert onset[0, 1] == 0 and age[0, 1] == -1  # floresta estável: sem início
    assert onset[0, 5] == 0 and age[0, 5] == -1
    np.testing.assert_array_equal(onset, onset_year(yhat, years, k=2))


class _NanStub(_Stub):
    """Como o _Stub, mas com um logit NaN."""

    def forward(self, batch):
        out = super().forward(batch)
        out[0, 0, 3, 3] = float("nan")
        return out


def test_predict_split_raises_on_non_finite_logits(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "build_model", lambda cfg: _NanStub())
    data_cfg, run, _ = _make_run(tmp_path)
    with pytest.raises(RuntimeError, match="non-finite logits for r0"):
        predict_split(run, data_cfg, "test", "extrema")


def test_predict_split_mini_val_uses_train(tmp_path, stub_model):
    data_cfg, run, _ = _make_run(tmp_path, aoi="mini", splits={"r0": "train"})
    out = predict_split(run, data_cfg, "val", "mini")
    assert out == run / "pred_val" and (out / "r0.zarr").exists()
    assert not (run / "pred_test").exists()


def test_predict_split_rejects_aoi_mismatch(tmp_path, stub_model):
    data_cfg, run, _ = _make_run(tmp_path)
    with pytest.raises(ValueError, match="aoi"):
        predict_split(run, data_cfg, "test", "mini")


def test_predict_split_rejects_unknown_split(tmp_path, stub_model):
    data_cfg, run, _ = _make_run(tmp_path)
    with pytest.raises(ValueError, match="split"):
        predict_split(run, data_cfg, "train", "extrema")


def test_split_metrics_all_and_by_year(tmp_path, stub_model):
    data_cfg, run, years = _make_run(tmp_path)
    predict_split(run, data_cfg, "test", "extrema")
    m = split_metrics(run, data_cfg, "test")
    assert m["all"]["n"] == 4 * S * S
    assert m["all"]["bal_acc"] == pytest.approx(1.0)  # o stub reproduz o rótulo
    assert set(m["by_year"]) == set(years)
    assert all(v["n"] == S * S for v in m["by_year"].values())


def test_split_metrics_detects_errors(tmp_path, stub_model):
    data_cfg, run, years = _make_run(tmp_path)
    predict_split(run, data_cfg, "test", "extrema")
    g = zarr.open_group(str(run / "pred_test" / "r0.zarr"), mode="r+")
    y = g["yhat"][:]
    y[0] = ~y[0]  # inverte todo o primeiro ano
    g["yhat"][:] = y
    m = split_metrics(run, data_cfg, "test")
    assert m["by_year"][years[0]]["bal_acc"] == pytest.approx(0.0)
    assert m["by_year"][years[1]]["bal_acc"] == pytest.approx(1.0)
    assert m["all"]["bal_acc"] < 1.0


# ---------------------------------------------------------------- avaliação de ponta a ponta e script

def test_evaluate_run_gold_not_interpreted(tmp_path, stub_model):
    data_cfg, run, _ = _make_run(tmp_path)
    pd.DataFrame({"id": ["P1"], "lon": [-46.2], "lat": [-22.8], "estrato": ["ganho"],
                  **{f"y{y}": [np.nan] for y in YEARS}, "fonte": [""], "obs": [""]}).to_csv(
        data_cfg["paths"]["gold"], index=False)
    res = ev.evaluate_run(run, data_cfg, "test")
    assert res["gold"] == "not_interpreted"
    saved = json.loads((run / "eval_test.json").read_text(encoding="utf-8"))
    assert saved["gold"] == "not_interpreted" and saved["pixel"]["all"]["n"] == 4 * S * S
    assert saved["split"] == "test"
    assert len(saved["git_commit"]) == 40 and isinstance(saved["git_dirty"], bool)


def test_evaluate_run_gold_interpreted(tmp_path, stub_model):
    data_cfg, run, years = _make_run(tmp_path, splits={"r000c000": "test"})  # id no formato da grade
    # ponto no centro do pixel (row 5, col 0) do recorte r0 (x_min=0, y_max=0 na grade sintética)
    g = Grid.from_config(data_cfg)
    x, y = 0.5 * g.res, -5.5 * g.res
    lon, lat = Transformer.from_crs(g.crs_wkt, 4326, always_xy=True).transform(x, y)
    ys = {f"y{a}": [np.nan] for a in YEARS}
    for a in years:  # série de referência = o que o stub prediz na coluna 0: 0,1,1,1
        ys[f"y{a}"] = [0 if a == years[0] else 1]
    pd.DataFrame({"id": ["P1"], "lon": [lon], "lat": [lat], "estrato": ["ganho"], **ys, "fonte": [""],
                  "obs": [""]}).to_csv(data_cfg["paths"]["gold"], index=False)
    res = ev.evaluate_run(run, data_cfg, "test")
    assert res["gold"]["annual"]["n"] == 4
    assert res["gold"]["annual"]["bal_acc"] == pytest.approx(1.0)
    assert res["gold"]["onset_exact"]["value"] == 1.0


def test_evaluate_run_ignores_stray_predictions(tmp_path, stub_model, monkeypatch):
    data_cfg, run, _ = _make_run(tmp_path)
    pd.DataFrame({"id": ["P1"], "lon": [-46.2], "lat": [-22.8], "estrato": ["ganho"],
                  **{f"y{y}": [np.nan] for y in YEARS}, "fonte": [""], "obs": [""]}).to_csv(
        data_cfg["paths"]["gold"], index=False)
    stray = run / "pred_test" / "r_stale.zarr"  # sobra de outra rodada de predict
    stray.parent.mkdir()
    zarr.open_group(str(stray), mode="w").create_array("year", data=np.arange(2017, 2026, dtype=np.int16))
    seen = {}

    def spy(pts, zs, years):
        seen["ids"] = sorted(zs)
        seen["years"] = years
        return "not_interpreted"

    monkeypatch.setattr(ev, "gold_metrics", spy)
    ev.evaluate_run(run, data_cfg, "test")
    assert seen["ids"] == ["r0"]
    assert seen["years"] == [2022, 2023, 2024, 2025]


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "07_evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_runs(tmp_path, names, aoi="extrema"):
    runs = []
    for n in names:
        d = tmp_path / "runs" / f"20260101-0000_{n}"
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(yaml.safe_dump({"model": {"name": n}, "aoi": aoi}), encoding="utf-8")
        runs.append(d)
    return runs


def test_table_has_one_row_per_run(tmp_path, monkeypatch, capsys):
    mod = _load_script()
    runs = _fake_runs(tmp_path, ["p_mamba", "b3_mean"])
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    fake = {"p_mamba": 0.9, "b3_mean": 0.8}

    def fake_eval(run_dir, data_cfg, split, aoi=None):
        name = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())["model"]["name"]
        return {"pixel": {"all": {"bal_acc": fake[name], "f1_forest": 0.7, "n": 123}, "by_year": {}},
                "gold": "not_interpreted"}

    monkeypatch.setattr(mod, "evaluate_run", fake_eval)
    args = ["--config", str(cfg), "--split", "test", "--table", "p_vs_b3"]
    for r in runs:
        args += ["--run", str(r)]
    assert mod.main(args) == 0
    out = capsys.readouterr().out
    assert out.count("EVAL run=") == 2 and "gold=not_interpreted" in out and out.strip().endswith("DONE")
    lines = (tmp_path / "tables" / "p_vs_b3.md").read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("| modelo | rodada | bal_acc | f1_forest | n |")
    assert lines[-1] == "valores = eval_<split>.json arredondados a 4 casas"
    rows = [ln for ln in lines if ln.startswith("| ") and "---" not in ln][1:]
    assert len(rows) == 2  # uma linha por rodada
    assert "p_mamba" in rows[0] and "0.9000" in rows[0] and "123" in rows[0]
    assert "b3_mean" in rows[1]


def test_table_matches_eval_json(tmp_path, monkeypatch, capsys):
    """Cada célula da tabela e da linha EVAL = round(valor do eval_<split>.json, 4); n exato."""
    import json as _json

    mod = _load_script()
    runs = _fake_runs(tmp_path, ["p_mamba", "b3_mean"])
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    fake = {"p_mamba": (0.123456789, 0.99995001, 4321), "b3_mean": (0.80005, 2 / 3, 77)}

    def fake_eval(run_dir, data_cfg, split, aoi=None):
        name = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())["model"]["name"]
        b, f, n = fake[name]
        res = {"pixel": {"all": {"bal_acc": b, "f1_forest": f, "n": n}, "by_year": {}}, "gold": "not_interpreted"}
        (Path(run_dir) / f"eval_{split}.json").write_text(_json.dumps(res, indent=2), encoding="utf-8")
        return res

    monkeypatch.setattr(mod, "evaluate_run", fake_eval)
    args = ["--config", str(cfg), "--split", "test", "--table", "t"]
    for r in runs:
        args += ["--run", str(r)]
    assert mod.main(args) == 0
    out = capsys.readouterr().out
    text = (tmp_path / "tables" / "t.md").read_text(encoding="utf-8")
    assert "arredondados a 4 casas" in text
    table = {}
    for ln in text.splitlines():
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if ln.startswith("| ") and len(cells) == 12 and cells[0] != "modelo" and "---" not in cells[0]:
            table[cells[1]] = cells
    assert set(table) == {r.name for r in runs}
    for r in runs:
        m = _json.loads((r / "eval_test.json").read_text(encoding="utf-8"))["pixel"]["all"]
        _, _, bal, f1, n = table[r.name][:5]
        assert bal == f"{round(m['bal_acc'], 4):.4f}" and f1 == f"{round(m['f1_forest'], 4):.4f}"
        assert n == str(m["n"])
        assert f"run={r} " in out and f"bal_acc={bal} f1_forest={f1} " in out


def test_script_rejects_aoi_override_mismatch(tmp_path):
    mod = _load_script()
    (run,) = _fake_runs(tmp_path, ["p_mamba"], aoi="mini")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.main(["--config", str(cfg), "--run", str(run), "--split", "val", "--aoi", "extrema", "--table", "t"])


# ---------------------------------------------------------------- F4: despacho por tipo, Ref e tabela

GOLD = {"annual": {"bal_acc": 0.8, "f1_forest": 0.7, "n": 50}, "gain_f1": {"value": 0.6, "n": 10},
        "onset_exact": {"value": 0.5, "n": 5}, "onset_pm1": {"value": 0.9, "n": 5}}


def _add_cube(tmp_path, data_cfg, rid, years):
    """Cubo sintético: 23 composições por ano, DN 0, tudo válido."""
    d = tmp_path / "cube"
    d.mkdir(exist_ok=True)
    data_cfg["paths"]["cube"] = str(d)
    data_cfg["paths"]["cube_mini"] = str(d)
    days = np.concatenate([(np.datetime64(f"{y}-01-01") - np.datetime64("1970-01-01")).astype(int) + 16 * np.arange(23)
                           for y in years]).astype(np.int32)
    g = zarr.open_group(str(d / f"{rid}.zarr"), mode="w")
    g.create_array("x", shape=(len(days), 12, S, S), chunks=(1, 12, S, S), dtype=np.uint16, fill_value=0)
    g.create_array("valid", data=np.ones((len(days), S, S), bool))
    g.create_array("date", data=days)


def _add_run(tmp_path, data_cfg, name, model_cfg, aoi="extrema"):
    run = tmp_path / "runs" / f"20260101-0000_{name}"
    run.mkdir(parents=True)
    cfg = {"model": model_cfg, "train": {"seed": 1, "device": "cpu"}, "aoi": aoi, "seed": 1,
           "git_commit": "x", "git_dirty": False}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return run


def _four_runs(tmp_path, monkeypatch, n_years=2):
    from terrafm_temporal.models.baselines import TempCNN
    data_cfg, tok_run, years = _make_run(tmp_path, n_years=n_years)
    monkeypatch.setattr(ev, "build_model", lambda cfg: _Stub())
    _add_cube(tmp_path, data_cfg, "r0", years)
    a = zarr.open_group(str(tmp_path / "annual" / "r0.zarr"), mode="r+")
    feat = np.zeros(a["feat"].shape, np.float16)
    feat[:, 12, :, 1] = 0.5  # NDVI 0.5 na coluna 1, 0 no resto
    a["feat"][:] = feat
    pix = _add_run(tmp_path, data_cfg, "b2", {"name": "b2", "kind": "pixel", "hidden": 4, "kernel": 3, "fc": 8,
                                              "dropout": 0.0, "batch_pairs": 8, "predict_chunk": 30000})
    torch.save(TempCNN(hidden=4, kernel=3, fc=8, dropout=0.0).state_dict(), pix / "model.pth")
    thr = _add_run(tmp_path, data_cfg, "b1", {"name": "b1", "kind": "threshold"})
    (thr / "params.json").write_text(json.dumps({"index": "ndvi", "channel": 12, "threshold": 0.25}))
    ref = _add_run(tmp_path, data_cfg, "ref_mapbiomas", {"name": "ref_mapbiomas", "kind": "ref"})
    return data_cfg, {"token": tok_run, "pixel": pix, "threshold": thr, "ref": ref}, years


def test_all_kinds_write_same_pred_format(tmp_path, monkeypatch):
    data_cfg, runs, years = _four_runs(tmp_path, monkeypatch)
    seen = {}
    for kind, run in runs.items():
        out = predict_split(run, data_cfg, "test", "extrema")
        g = zarr.open_group(str(out / "r0.zarr"), mode="r")
        seen[kind] = {k: (g[k].dtype, g[k].shape) for k in sorted(g.keys())}
        assert list(g["year"][:]) == years
    assert set(seen["token"]) == {"yhat", "onset", "age", "year"}
    for kind in seen:
        assert seen[kind] == seen["token"], kind
    assert seen["token"]["yhat"] == (np.dtype(bool), (2, S, S))
    # split_metrics lê qualquer uma sem saber o modelo
    for run in runs.values():
        assert split_metrics(run, data_cfg, "test")["all"]["n"] == 2 * S * S


def test_threshold_prediction_matches_rule(tmp_path, monkeypatch):
    data_cfg, runs, years = _four_runs(tmp_path, monkeypatch)
    out = predict_split(runs["threshold"], data_cfg, "test")
    yhat = zarr.open_group(str(out / "r0.zarr"), mode="r")["yhat"][:]
    assert yhat[:, :, 1].all() and not yhat[:, :, 0].any() and not yhat[:, :, 2:].any()
    # limiar exatamente no valor: ">=" inclui
    (runs["threshold"] / "params.json").write_text(json.dumps({"index": "ndvi", "channel": 12, "threshold": 0.5}))
    yhat = zarr.open_group(str(predict_split(runs["threshold"], data_cfg, "test") / "r0.zarr"), mode="r")["yhat"][:]
    assert yhat[:, :, 1].all()
    (runs["threshold"] / "params.json").write_text(json.dumps({"index": "ndvi", "channel": 12, "threshold": 0.5001}))
    yhat = zarr.open_group(str(predict_split(runs["threshold"], data_cfg, "test") / "r0.zarr"), mode="r")["yhat"][:]
    assert not yhat.any()


def test_ref_prediction_is_label(tmp_path, monkeypatch):
    data_cfg, runs, years = _four_runs(tmp_path, monkeypatch)
    lab = zarr.open_group(str(tmp_path / "labels" / "r0.zarr"), mode="r+")
    cls = lab["mb_class"][:]
    cls[0, 7, 7] = 0  # sem dado -> rótulo -1
    lab["mb_class"][:] = cls
    out = predict_split(runs["ref"], data_cfg, "test")
    yhat = zarr.open_group(str(out / "r0.zarr"), mode="r")["yhat"][:]
    forest = ev.TokenDataset(data_cfg, "test", "extrema").forest_of(0).numpy()
    assert forest[0, 7, 7] == -1 and not yhat[0, 7, 7]
    np.testing.assert_array_equal(yhat, forest == 1)
    assert not (runs["ref"] / "model.pth").exists()


def test_pixel_year_mismatch_fails(tmp_path, monkeypatch):
    data_cfg, runs, years = _four_runs(tmp_path, monkeypatch)
    _add_cube(tmp_path, data_cfg, "r0", [y + 1 for y in years])  # cubo com outros anos
    with pytest.raises(RuntimeError, match="differ from label years"):
        predict_split(runs["pixel"], data_cfg, "test")


def test_old_runs_without_kind_are_token(tmp_path, stub_model):
    data_cfg, run, _ = _make_run(tmp_path)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert "kind" not in cfg["model"]  # config.yaml da F3
    out = predict_split(run, data_cfg, "test")
    yhat = zarr.open_group(str(out / "r0.zarr"), mode="r")["yhat"][:]
    assert yhat[:, 0, 0].tolist() == [False, True, True, True]  # caminho token (o _Stub)


def _cells(text):
    rows = ([x.strip() for x in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("| "))
    return {c[1]: c for c in rows if c[0] != "modelo" and "---" not in c[0]}


def test_table_ref_columns(tmp_path, monkeypatch, capsys):
    mod = _load_script()
    runs = _fake_runs(tmp_path, ["p_mamba", "b3_mean"])
    (ref,) = _fake_runs(tmp_path, ["ref_mapbiomas"])
    (ref / "config.yaml").write_text(yaml.safe_dump({"model": {"name": "ref_mapbiomas", "kind": "ref"},
                                                     "aoi": "extrema"}), encoding="utf-8")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    golds = {"p_mamba": GOLD, "b3_mean": "not_interpreted", "ref_mapbiomas": GOLD}

    def fake_eval(run_dir, data_cfg, split, aoi=None):
        name = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())["model"]["name"]
        return {"pixel": {"all": {"bal_acc": 1.0, "f1_forest": 1.0, "n": 99}, "by_year": {}}, "gold": golds[name]}

    monkeypatch.setattr(mod, "evaluate_run", fake_eval)
    args = ["--config", str(cfg), "--split", "test", "--table", "t"]
    for r in [*runs, ref]:
        args += ["--run", str(r)]
    assert mod.main(args) == 0
    capsys.readouterr()
    text = (tmp_path / "tables" / "t.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == ("| modelo | rodada | bal_acc | f1_forest | n | ref_bal_acc | ref_f1 | ref_gain_f1 "
                                    "| ref_onset_exact | ref_onset_pm1 | ref_n | maquina |")
    t = _cells(text)
    # as rodadas falsas não têm "gpu" no config.yaml: maquina = "—"
    assert t[runs[0].name][2:] == ["1.0000", "1.0000", "99", "0.8000", "0.7000", "0.6000", "0.5000", "0.9000", "50",
                                   "—"]
    assert t[runs[1].name][2:] == ["1.0000", "1.0000", "99"] + ["—"] * 6 + ["—"]
    assert t[ref.name][2:] == ["—", "—", "—", "0.8000", "0.7000", "0.6000", "0.5000", "0.9000", "50", "—"]
    assert list(t) == [r.name for r in [*runs, ref]]  # ordem dos argumentos


def test_table_machine_column_from_config(tmp_path, monkeypatch, capsys):
    """A coluna maquina vem de ``gpu`` no config.yaml da rodada; sem o campo (rodadas antigas), "—"."""
    mod = _load_script()
    new, old = _fake_runs(tmp_path, ["p_mamba", "b3_mean"])
    (new / "config.yaml").write_text(yaml.safe_dump({"model": {"name": "p_mamba"}, "aoi": "extrema",
                                                     "gpu": "NVIDIA GeForce RTX 5050"}), encoding="utf-8")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")

    def fake_eval(run_dir, data_cfg, split, aoi=None):
        return {"pixel": {"all": {"bal_acc": 0.5, "f1_forest": 0.5, "n": 1}, "by_year": {}}, "gold": "not_interpreted"}

    monkeypatch.setattr(mod, "evaluate_run", fake_eval)
    assert mod.main(["--config", str(cfg), "--split", "test", "--table", "t", "--run", str(new), "--run", str(old)]) == 0
    capsys.readouterr()
    t = _cells((tmp_path / "tables" / "t.md").read_text(encoding="utf-8"))
    assert t[new.name][-1] == "NVIDIA GeForce RTX 5050"
    assert t[old.name][-1] == "—"


def _eval_json(run, split="test", gold="not_interpreted"):
    res = {"split": split, "pixel": {"all": {"bal_acc": 0.9, "f1_forest": 0.8, "n": 10}, "by_year": {}}, "gold": gold}
    (run / f"eval_{split}.json").write_text(json.dumps(res), encoding="utf-8")
    p = run / f"pred_{split}"
    p.mkdir()
    (p / "r0.zarr").write_text("x")


def _snapshot(run):
    return {str(f.relative_to(run)): (f.stat().st_mtime_ns, f.read_bytes()) for f in sorted(run.rglob("*"))
            if f.is_file()}


def test_from_eval_does_not_touch_run(tmp_path, monkeypatch, capsys):
    mod = _load_script()
    runs = _fake_runs(tmp_path, ["p_mamba", "b3_mean"])
    for r in runs:
        _eval_json(r, gold=GOLD if r.name.endswith("b3_mean") else "not_interpreted")

    def boom(*a, **k):
        raise AssertionError("must not predict")

    monkeypatch.setattr(mod, "evaluate_run", boom)
    monkeypatch.setattr(ev, "predict_split", boom)
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    before = [_snapshot(r) for r in runs]
    args = ["--config", str(cfg), "--split", "test", "--table", "t"]
    for r in runs:
        args += ["--from-eval", str(r)]
    assert mod.main(args) == 0
    assert [_snapshot(r) for r in runs] == before
    t = _cells((tmp_path / "tables" / "t.md").read_text(encoding="utf-8"))
    assert t[runs[0].name][2:5] == ["0.9000", "0.8000", "10"] and t[runs[0].name][5] == "—"
    assert t[runs[1].name][5] == "0.8000"  # gold do eval_<split>.json

    # com --gold: só aparece gold_<split>.json, e ele tem precedência
    def fake_gold(run_dir, data_cfg, split):
        (Path(run_dir) / f"gold_{split}.json").write_text(json.dumps({"split": split, "gold": GOLD}))
        return GOLD

    monkeypatch.setattr(mod, "gold_from_preds", fake_gold)
    assert mod.main([*args, "--gold"]) == 0
    after = [_snapshot(r) for r in runs]
    for b, a in zip(before, after):
        assert set(a) - set(b) == {"gold_test.json"}
        assert {k: v for k, v in a.items() if k != "gold_test.json"} == b
    t = _cells((tmp_path / "tables" / "t.md").read_text(encoding="utf-8"))
    assert t[runs[0].name][5] == "0.8000"


def test_from_eval_missing_file_is_error(tmp_path):
    mod = _load_script()
    (run,) = _fake_runs(tmp_path, ["p_mamba"])
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.main(["--config", str(cfg), "--split", "test", "--table", "t", "--from-eval", str(run)])


def test_gold_from_preds_writes_only_gold_file(tmp_path, stub_model):
    data_cfg, run, years = _make_run(tmp_path, splits={"r000c000": "test"})
    g = Grid.from_config(data_cfg)
    lon, lat = Transformer.from_crs(g.crs_wkt, 4326, always_xy=True).transform(0.5 * g.res, -5.5 * g.res)
    ys = {f"y{a}": [0 if a == years[0] else 1] if a in years else [np.nan] for a in YEARS}
    pd.DataFrame({"id": ["P1"], "lon": [lon], "lat": [lat], "estrato": ["ganho"], **ys, "fonte": [""],
                  "obs": [""]}).to_csv(data_cfg["paths"]["gold"], index=False)
    ev.evaluate_run(run, data_cfg, "test")
    before = _snapshot(run)
    gold = ev.gold_from_preds(run, data_cfg, "test")
    after = _snapshot(run)
    assert gold["annual"]["n"] == 4
    assert set(after) - set(before) == {"gold_test.json"}
    assert {k: v for k, v in after.items() if k != "gold_test.json"} == before
    saved = json.loads((run / "gold_test.json").read_text(encoding="utf-8"))
    assert saved["split"] == "test" and saved["gold"] == gold and len(saved["git_commit"]) == 40


def test_ref_run_counts_nodata_without_opening_test(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "06_train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data_cfg, _, _ = _make_run(tmp_path, splits={"r0": "train", "r1": "val", "r2": "test"})
    for rid, n in (("r0", 3), ("r1", 5), ("r2", 7)):  # n pixels sem dado em 1 ano
        lab = zarr.open_group(str(tmp_path / "labels" / f"{rid}.zarr"), mode="r+")
        cls = lab["mb_class"][:]
        cls[0, 0, :n] = 0
        lab["mb_class"][:] = cls
    opened = []
    orig = mod.TokenDataset.forest_of

    def spy(self, i):
        opened.append(self.ids[i])
        return orig(self, i)

    monkeypatch.setattr(mod.TokenDataset, "forest_of", spy)
    data_cfg["paths"]["runs"] = str(tmp_path / "ref_runs")
    run = mod.ref_run({"name": "ref_mapbiomas", "kind": "ref"}, data_cfg, {"seed": 1}, "extrema")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m == {"kind": "ref", "n_nodata_as_0": {"train": 3, "val": 5}}
    assert "r2" not in opened
    assert yaml.safe_load((run / "config.yaml").read_text())["model"]["kind"] == "ref"


def test_gold_eval_path_prefers_gold_eval():
    from terrafm_temporal.evaluate import gold_eval_path
    from terrafm_temporal.utils import repo_path
    assert gold_eval_path({"paths": {"gold": "a.csv"}}) == repo_path("a.csv")
    assert gold_eval_path({"paths": {"gold": "a.csv", "gold_eval": "b.csv"}}) == repo_path("b.csv")


def test_gold_from_preds_tag_writes_tagged_file(tmp_path, stub_model):
    """--gold-tag (PLANO §3.4, 2026-12-09): grava gold_<tag>_<split>.json e não toca em gold_<split>.json."""
    data_cfg, run, years = _make_run(tmp_path, splits={"r000c000": "test"})
    g = Grid.from_config(data_cfg)
    lon, lat = Transformer.from_crs(g.crs_wkt, 4326, always_xy=True).transform(0.5 * g.res, -5.5 * g.res)
    ys = {f"y{a}": [0 if a == years[0] else 1] if a in years else [np.nan] for a in YEARS}
    pd.DataFrame({"id": ["P1"], "lon": [lon], "lat": [lat], "estrato": ["ganho"], **ys, "fonte": [""],
                  "obs": [""]}).to_csv(data_cfg["paths"]["gold"], index=False)
    ev.evaluate_run(run, data_cfg, "test")
    ev.gold_from_preds(run, data_cfg, "test")
    before = _snapshot(run)
    gold = ev.gold_from_preds(run, data_cfg, "test", tag="ext")
    after = _snapshot(run)
    assert set(after) - set(before) == {"gold_ext_test.json"}
    assert {k: v for k, v in after.items() if k != "gold_ext_test.json"} == before
    assert json.loads((run / "gold_ext_test.json").read_text(encoding="utf-8"))["gold"] == gold
    with pytest.raises(ValueError):
        ev.gold_from_preds(run, data_cfg, "test", tag="../x")


def test_from_eval_gold_tag_uses_tagged_file(tmp_path, monkeypatch):
    mod = _load_script()
    (run,) = _fake_runs(tmp_path, ["p_mamba"])
    _eval_json(run, gold="not_interpreted")
    (run / "gold_test.json").write_text(json.dumps({"split": "test", "gold": GOLD}), encoding="utf-8")
    other = {**GOLD, "annual": {**GOLD["annual"], "bal_acc": 0.5}}
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}), encoding="utf-8")
    args = ["--config", str(cfg), "--split", "test", "--table", "t", "--from-eval", str(run), "--gold-tag", "ext"]
    with pytest.raises(SystemExit):  # sem gold_ext_test.json e sem --gold: erro, não cai no gold_test.json
        mod.main(args)

    def fake_gold(run_dir, data_cfg, split, tag=None):
        assert tag == "ext"
        (Path(run_dir) / f"gold_{tag}_{split}.json").write_text(json.dumps({"split": split, "gold": other}))
        return other

    monkeypatch.setattr(mod, "gold_from_preds", fake_gold)
    before = _snapshot(run)
    assert mod.main([*args, "--gold"]) == 0
    after = _snapshot(run)
    assert set(after) - set(before) == {"gold_ext_test.json"}
    assert {k: v for k, v in after.items() if k != "gold_ext_test.json"} == before
    t = _cells((tmp_path / "tables" / "t.md").read_text(encoding="utf-8"))
    assert t[run.name][5] == "0.5000"
