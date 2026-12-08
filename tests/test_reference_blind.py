"""Cópia cega dos pontos de referência: KML, conferência e junção (PLANO §3.4), só com dados sintéticos."""
import importlib.util
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import yaml

from terrafm_temporal.data.reference_blind import blind_kml, check_blind, merge_blind, read_blind
from terrafm_temporal.utils import repo_path

Y = list(range(2017, 2026))
YC = [f"y{a}" for a in Y]


def _gold():
    g = pd.DataFrame({"id": ["P001", "P002", "P003"], "lon": [-46.1, -46.2, -46.3], "lat": [-22.8, -22.85, -22.9],
                      "estrato": ["ganho", "perda", "floresta_estavel"]})
    for c in YC:
        g[c] = np.nan
    g["fonte"] = None
    g["obs"] = ["", "x", ""]
    return g


def _mapping():
    return pd.DataFrame({"id_cego": ["B001", "B002", "B003"], "id_original": ["P003", "P001", "P002"],
                         "estrato": ["floresta_estavel", "ganho", "perda"], "obs": ["", "", "x"]})


def _blind(filled=True):
    b = pd.DataFrame({"id": ["B001", "B002", "B003"], "lon": [-46.3, -46.1, -46.2], "lat": [-22.9, -22.8, -22.85]})
    rows = {"B001": [1] * 9, "B002": [0, 0, 0, 0, 1, 1, 1, 1, 1], "B003": [1, 1, -1, 0, 0, 0, 0, 0, 0]}
    for k, c in enumerate(YC):
        b[c] = [rows[i][k] for i in b["id"]] if filled else np.nan
    b["fonte"] = ["GEP", "GEP+BDC", "GEP"] if filled else None
    return b


def test_check_complete_blind_has_no_errors():
    r = check_blind(_blind(), _mapping(), _gold(), Y)
    assert r["errors"] == [] and r["n_complete"] == 3 and r["n_total"] == 3


def test_check_counts_partial_rows_without_error():
    b = _blind()
    b.loc[1, "y2020"] = np.nan
    b.loc[2, YC] = np.nan
    b.loc[2, "fonte"] = None
    r = check_blind(b, _mapping(), _gold(), Y)
    assert r["errors"] == [] and r["n_complete"] == 1


@pytest.mark.parametrize("mutate,needle", [
    (lambda b: b.__setitem__("y2019", [1, 2, 0]), "B002"),                 # valor fora de {1,0,-1}
    (lambda b: b.__setitem__("fonte", ["GEP", None, "GEP"]), "fonte"),      # linha completa sem fonte
    (lambda b: b.__setitem__("lon", [-46.3, -46.15, -46.2]), "B002"),       # coordenada alterada
    (lambda b: b.__setitem__("id", ["B001", "B002", "B009"]), "B009"),      # id fora do mapa
])
def test_check_reports_errors(mutate, needle):
    b = _blind()
    mutate(b)
    r = check_blind(b, _mapping(), _gold(), Y)
    assert r["errors"] and any(needle in e for e in r["errors"])


def test_check_reports_missing_blind_ids():
    r = check_blind(_blind().iloc[:2], _mapping(), _gold(), Y)
    assert any("B003" in e for e in r["errors"])


def test_merge_fills_gold_by_original_id():
    out = merge_blind(_blind(), _mapping(), _gold(), Y)
    assert list(out.columns) == list(_gold().columns)
    assert list(out["id"]) == ["P001", "P002", "P003"]
    p1 = out.set_index("id").loc["P001"]
    assert [int(p1[c]) for c in YC] == [0, 0, 0, 0, 1, 1, 1, 1, 1] and p1["fonte"] == "GEP+BDC"
    assert out.set_index("id").loc["P002", "y2019"] == -1
    assert list(out["estrato"]) == list(_gold()["estrato"]) and list(out["obs"]) == ["", "x", ""]


def test_merge_refuses_incomplete_or_invalid():
    b = _blind()
    b.loc[0, "y2017"] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        merge_blind(b, _mapping(), _gold(), Y)
    b = _blind()
    b.loc[0, "y2017"] = 5
    with pytest.raises(ValueError, match="B001"):
        merge_blind(b, _mapping(), _gold(), Y)


def test_merge_refuses_gold_already_filled():
    g = _gold()
    g.loc[0, "y2017"] = 1
    with pytest.raises(ValueError, match="already"):
        merge_blind(_blind(), _mapping(), g, Y)


def test_read_blind_accepts_excel_semicolon_and_decimal_comma(tmp_path):
    p = tmp_path / "cego.csv"
    p.write_text("﻿id;lon;lat;" + ";".join(YC) + ";fonte\n"
                 "B001;-46,3;-22,9;" + ";".join(["1"] * 9) + ";GEP\n", encoding="utf-8")
    b = read_blind(p)
    assert b.loc[0, "lon"] == pytest.approx(-46.3) and float(b.loc[0, "y2017"]) == 1 and b.loc[0, "fonte"] == "GEP"


def test_read_blind_text_value_is_an_error_not_empty(tmp_path):
    p = tmp_path / "cego.csv"
    b = _blind()
    b["y2018"] = b["y2018"].astype(object)
    b.loc[0, "y2018"] = "sim"
    b.to_csv(p, index=False, encoding="utf-8-sig")
    r = check_blind(read_blind(p), _mapping(), _gold(), Y)
    assert any("B001" in e and "y2018" in e for e in r["errors"])


def test_read_blind_accepts_comma_csv_with_bom(tmp_path):
    p = tmp_path / "cego.csv"
    _blind().to_csv(p, index=False, encoding="utf-8-sig")
    b = read_blind(p)
    assert list(b["id"]) == ["B001", "B002", "B003"] and b.loc[1, "lat"] == pytest.approx(-22.8)


def test_kml_has_one_placemark_per_point_without_stratum():
    root = ET.fromstring(blind_kml(_blind()))
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    pms = root.findall(".//k:Placemark", ns)
    assert [p.find("k:name", ns).text for p in pms] == ["B001", "B002", "B003"]
    assert pms[1].find(".//k:coordinates", ns).text.strip() == "-46.100000,-22.800000,0"
    text = blind_kml(_blind())
    assert "ganho" not in text and "floresta" not in text


def _load_script():
    spec = importlib.util.spec_from_file_location("s03c", repo_path("scripts/03c_reference_blind.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(tmp_path):
    paths = {"gold": str(tmp_path / "gold.csv"), "gold_blind": str(tmp_path / "cego.csv"),
             "gold_blind_map": str(tmp_path / "mapa.csv"), "gold_kml": str(tmp_path / "cego.kml")}
    _gold().to_csv(paths["gold"], index=False)
    _mapping().to_csv(paths["gold_blind_map"], index=False, encoding="utf-8-sig")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"paths": paths}), encoding="utf-8")
    return cfg, paths


def test_script_kml_check_merge(tmp_path, capsys):
    s = _load_script()
    cfg, paths = _cfg(tmp_path)
    _blind(filled=False).to_csv(paths["gold_blind"], index=False, encoding="utf-8-sig")
    assert s.main(["--config", str(cfg), "--step", "kml"]) == 0
    assert "WROTE" in capsys.readouterr().out and (tmp_path / "cego.kml").exists()
    assert s.main(["--config", str(cfg), "--step", "check"]) == 0
    assert "CHECK complete=0/3 errors=0" in capsys.readouterr().out
    assert s.main(["--config", str(cfg), "--step", "merge"]) == 1
    assert "ERROR" in capsys.readouterr().out
    _blind().to_csv(paths["gold_blind"], index=False, encoding="utf-8-sig")
    assert s.main(["--config", str(cfg), "--step", "merge"]) == 0
    assert "MERGED n=3" in capsys.readouterr().out
    g = pd.read_csv(paths["gold"])
    assert g.set_index("id").loc["P003", "y2025"] == 1
    assert s.main(["--config", str(cfg), "--step", "merge"]) == 1   # já preenchido: recusa


# ---------------------------------------------------------------------------- amostra (PLANO §3.4, 2026-12-07)

def test_check_with_ids_counts_only_the_sample():
    b = _blind()
    b.loc[2, YC] = np.nan
    b.loc[2, "fonte"] = None
    r = check_blind(b, _mapping(), _gold(), Y, sample={"B001", "B002"})
    assert r["errors"] == [] and r["n_complete"] == 2 and r["n_total"] == 2


def test_merge_with_ids_copies_only_the_sample():
    b = _blind()
    b.loc[2, YC] = np.nan
    b.loc[2, "fonte"] = None
    out = merge_blind(b, _mapping(), _gold(), Y, sample={"B001", "B002"}).set_index("id")
    assert int(out.loc["P003", "y2017"]) == 1 and out.loc["P001", "fonte"] == "GEP+BDC"
    assert out.loc["P002", YC].isna().all() and pd.isna(out.loc["P002", "fonte"])


def test_merge_with_ids_copies_nothing_outside_the_sample():
    out = merge_blind(_blind(), _mapping(), _gold(), Y, sample={"B001"}).set_index("id")
    assert out.loc[["P001", "P002"], YC].isna().all().all() and int(out.loc["P003", "y2025"]) == 1


def test_merge_with_ids_refuses_incomplete_sample_point():
    b = _blind()
    b.loc[1, "y2020"] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        merge_blind(b, _mapping(), _gold(), Y, sample={"B001", "B002"})


def test_script_sample_check_merge(tmp_path, capsys):
    s = _load_script()
    cfg, paths = _cfg(tmp_path)
    b = _blind()
    b.loc[2, YC] = np.nan
    b.loc[2, "fonte"] = None
    _blind(filled=False).to_csv(paths["gold_blind"], index=False, encoding="utf-8-sig")
    paths.update({"gold_sample": str(tmp_path / "amostra.txt"), "gold_sample_blind": str(tmp_path / "cego_ge.csv"),
                  "gold_eval": str(tmp_path / "gold_amostra.csv")})
    (tmp_path / "amostra.txt").write_text("B001\nB002\n", encoding="utf-8")
    b.to_csv(paths["gold_sample_blind"], index=False, encoding="utf-8-sig")
    cfg.write_text(yaml.safe_dump({"paths": paths}), encoding="utf-8")
    assert s.main(["--config", str(cfg), "--step", "check", "--sample"]) == 0
    assert "CHECK complete=2/2 errors=0" in capsys.readouterr().out
    assert s.main(["--config", str(cfg), "--step", "merge", "--sample"]) == 0
    assert "MERGED n=3" in capsys.readouterr().out
    g = pd.read_csv(paths["gold_eval"]).set_index("id")
    assert int(g.loc["P003", "y2025"]) == 1 and g.loc["P002", YC].isna().all()
    assert pd.read_csv(paths["gold"])[YC].isna().all().all()          # o CSV original não muda
    assert s.main(["--config", str(cfg), "--step", "merge", "--sample"]) == 1   # saída já existe: recusa
    assert "exists" in capsys.readouterr().out
