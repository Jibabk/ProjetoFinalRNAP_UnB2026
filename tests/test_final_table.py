"""Testes da tabela final por modelo (F5, 07c): eval_<split>.json falsos em pastas temporárias."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

DASH = "—"
GOLD = {"annual": {"bal_acc": 0.9, "f1_forest": 0.8, "n": 10}, "gain_f1": {"value": 0.7, "n": 4},
        "onset_exact": {"value": 0.5, "n": 4}, "onset_pm1": {"value": 0.75, "n": 4}}


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "07c_final_table.py"
    spec = importlib.util.spec_from_file_location("final_table_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, name, model, bal, f1, gpu="GPU-X", kind="token", gold="not_interpreted", gold_file=None):
    d = tmp_path / "old" / name
    d.mkdir(parents=True)
    cfg = {"model": {"name": model, "kind": kind}, "aoi": "extrema", "gpu": gpu, "seed": 1}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    res = {"split": "test", "pixel": {"all": {"bal_acc": bal, "f1_forest": f1, "n": 99}, "by_year": {}}, "gold": gold}
    (d / "eval_test.json").write_text(json.dumps(res), encoding="utf-8")
    if gold_file is not None:
        (d / "gold_test.json").write_text(json.dumps({"split": "test", "gold": gold_file}), encoding="utf-8")
    return d


def _cfg(tmp_path):
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"paths": {"tables": str(tmp_path / "tables")}}),
                                        encoding="utf-8")
    return ["--config", str(tmp_path / "data.yaml"), "--split", "test", "--table", "f5_final_t"]


def _rows(tmp_path):
    lines = (tmp_path / "tables" / "f5_final_t.md").read_text(encoding="utf-8").splitlines()
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines if ln.startswith("|")]


def test_final_table_mean_std(tmp_path, capsys):
    vals = [(0.90, 0.80), (0.92, 0.84), (0.95, 0.79)]
    p = [_run(tmp_path, f"20260101-000{i}_p", "p_mamba", b, f) for i, (b, f) in enumerate(vals)]
    b2 = _run(tmp_path, "20260101-0009_b2", "b2_tempcnn", 0.7, 0.6)
    args = _cfg(tmp_path) + ["--group", "P=" + ",".join(map(str, p)), "--group", f"B2={b2}"]
    assert _script().main(args) == 0
    assert capsys.readouterr().out.strip().endswith("DONE")
    rows = _rows(tmp_path)
    assert rows[0] == ["modelo", "n_sementes", "bal_acc", "f1_forest", "ref_bal_acc", "ref_f1", "ref_gain_f1",
                       "ref_onset_exact", "ref_onset_pm1"]
    bal, f1 = [v[0] for v in vals], [v[1] for v in vals]
    assert rows[2][:4] == ["P", "3", f"{np.mean(bal):.4f} ± {np.std(bal, ddof=1):.4f}",
                           f"{np.mean(f1):.4f} ± {np.std(f1, ddof=1):.4f}"]
    assert rows[2][4:] == [DASH] * 5
    assert rows[3][:4] == ["B2", "1", "0.7000", "0.6000"]  # uma rodada: só o valor
    assert "GPU-X" in (tmp_path / "tables" / "f5_final_t.md").read_text(encoding="utf-8")


def test_final_table_gold_and_reference_row(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8, gold=GOLD)
    b = _run(tmp_path, "20260101-0001_p", "p_mamba", 0.9, 0.8, gold="not_interpreted",
             gold_file={**GOLD, "onset_exact": {"value": 0.7, "n": 4}})  # gold_<split>.json tem precedência
    ref = _run(tmp_path, "20260101-0002_ref", "ref_mapbiomas", 1.0, 1.0, kind="ref", gold=GOLD)
    args = _cfg(tmp_path) + ["--group", f"P={a},{b}", "--group", f"Ref MapBiomas={ref}"]
    assert _script().main(args) == 0
    rows = _rows(tmp_path)
    assert rows[2][4:] == ["0.9000 ± 0.0000", "0.8000 ± 0.0000", "0.7000 ± 0.0000", "0.6000 ± 0.1414",
                           "0.7500 ± 0.0000"]
    assert rows[3][:4] == ["Ref MapBiomas", "1", DASH, DASH]  # colunas por pixel em "—", como na F4
    assert rows[3][4:] == ["0.9000", "0.8000", "0.7000", "0.5000", "0.7500"]


def test_final_table_fails_on_mixed_gpus(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8, gpu="GPU-X")
    b = _run(tmp_path, "20260101-0001_b3", "b3_mean", 0.9, 0.8, gpu="GPU-Y")
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a}", "--group", f"B3={b}"])
    assert "gpu" in str(e.value)
    assert not (tmp_path / "tables").exists()


def test_final_table_fails_without_eval(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8)
    (a / "eval_test.json").unlink()
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a}"])
    assert "eval_test.json" in str(e.value)


def test_final_table_rejects_malformed_group(tmp_path):
    with pytest.raises(SystemExit):
        _script().main(_cfg(tmp_path) + ["--group", "sem-igual"])


def test_final_table_rejects_mixed_models_in_group(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8)
    b = _run(tmp_path, "20260101-0001_b3", "b3_mean", 0.9, 0.8)
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a},{b}"])
    assert "mixes models" in str(e.value)
    assert "p_mamba" in str(e.value) and "b3_mean" in str(e.value)


def test_final_table_missing_gold_key_is_clear_error(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8)
    res = json.loads((a / "eval_test.json").read_text(encoding="utf-8"))
    del res["gold"]
    (a / "eval_test.json").write_text(json.dumps(res), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a}"])
    assert "eval_test.json" in str(e.value) and "gold" in str(e.value)
    b = _run(tmp_path, "20260101-0001_p", "p_mamba", 0.9, 0.8)
    (b / "gold_test.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={b}"])
    assert "gold_test.json" in str(e.value) and "gold" in str(e.value)


def test_final_table_rejects_repeated_folder(tmp_path):
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8)
    b = _run(tmp_path, "20260101-0001_b3", "b3_mean", 0.9, 0.8)
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a},{a}"])
    assert "more than once" in str(e.value)
    with pytest.raises(SystemExit) as e:
        _script().main(_cfg(tmp_path) + ["--group", f"P={a}", "--group", f"B3={b},{a}"])
    assert "more than once" in str(e.value)
    assert not (tmp_path / "tables").exists()


def test_final_table_gold_tag(tmp_path):
    """--gold-tag ext lê gold_ext_<split>.json e falha se faltar (PLANO §3.4, 2026-12-09)."""
    a = _run(tmp_path, "20260101-0000_p", "p_mamba", 0.9, 0.8, gold=GOLD, gold_file=GOLD)
    args = _cfg(tmp_path) + ["--group", f"P={a}", "--gold-tag", "ext"]
    with pytest.raises(SystemExit):
        _script().main(args)
    ext = {**GOLD, "gain_f1": {"value": 0.25, "n": 8}}
    (a / "gold_ext_test.json").write_text(json.dumps({"split": "test", "gold": ext}), encoding="utf-8")
    assert _script().main(args) == 0
    assert _rows(tmp_path)[2][4:] == ["0.9000", "0.8000", "0.2500", "0.5000", "0.7500"]
    with pytest.raises(SystemExit):
        _script().main(_cfg(tmp_path) + ["--group", f"P={a}", "--gold-tag", "a/b"])
