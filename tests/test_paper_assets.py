"""Testes de scripts/10_paper_assets.py: .md sintéticos em pastas temporárias."""
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("paper_assets_script", ROOT / "scripts" / "10_paper_assets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MD = """| modelo | n_sementes | bal_acc | f1_forest | run_name |
|---|---|---|---|---|
| p_mamba | 3 | 0.8902 ± 0.0082 | 0.8123 ± 0.0074 | 20261204-1612_p_mamba |
| ref_mapbiomas | 1 | — | — | 20261204-1656_ref_mapbiomas |

máquina: GPU-X; split: test; 4 casas
"""
COLS = ["modelo", "n_sementes", "bal_acc", "f1_forest"]


def _write(tmp_path, text=MD, name="t.md"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _tex_rows(tex):
    """Linhas de dados do tabular: lista de listas de células (sem o cabeçalho)."""
    body = tex.split("\\begin{tabular}")[1].split("\\end{tabular}")[0]
    lines = [ln for ln in body.splitlines() if ln.rstrip().endswith("\\\\")]
    return [[c.strip() for c in ln.rstrip()[:-2].split(" & ")] for ln in lines]


def test_read_md_table_keeps_cells(tmp_path):
    mod = _script()
    p = _write(tmp_path)
    rows = mod.read_md_table(p)
    assert len(rows) == 2
    assert rows[0] == {"modelo": "p_mamba", "n_sementes": "3", "bal_acc": "0.8902 ± 0.0082",
                       "f1_forest": "0.8123 ± 0.0074", "run_name": "20261204-1612_p_mamba"}
    assert rows[1]["bal_acc"] == "—"
    # a nota de rodapé fica separada das linhas
    assert mod.read_md_note(p).startswith("máquina: GPU-X")


def test_tex_table_matches_md(tmp_path):
    mod = _script()
    rows = mod.read_md_table(_write(tmp_path))
    tex = mod.md_to_tex(rows, COLS, "Legenda.", "tab:t", note=mod.read_md_note(tmp_path / "t.md"))
    parsed = _tex_rows(tex)
    header, body = parsed[0], parsed[1:]
    assert header == ["modelo", "n\\_sementes", "bal\\_acc", "f1\\_forest"]
    assert len(body) == 2
    for r_md, r_tex in zip(rows, body):
        for col, cell in zip(COLS, r_tex):
            expect = r_md[col].replace(".", ",").replace("±", "$\\pm$").replace("—", "---").replace("_", "\\_")
            assert cell == expect
    assert body[0][2] == "0,8902 $\\pm$ 0,0082"
    assert body[0][1] == "3"  # inteiro intacto


def test_dash_becomes_tex_dash(tmp_path):
    mod = _script()
    rows = mod.read_md_table(_write(tmp_path))
    tex = mod.md_to_tex(rows, COLS, "L.", "tab:t", note="máquina: GPU-X")
    assert "---" in tex and "—" not in tex
    assert _tex_rows(tex)[2][2] == "---"


def test_machine_in_caption(tmp_path):
    mod = _script()
    rows = mod.read_md_table(_write(tmp_path))
    # 1) rodapé com ponto e vírgula
    tex = mod.md_to_tex(rows, COLS, "Legenda.", "tab:t", note="máquina: GPU-X; split: test; 4 casas")
    cap = re.search(r"\\caption\{(.*)\}", tex).group(1)
    assert "GPU-X" in cap and "split" not in cap
    # 2) sem máquina no rodapé: valor único da coluna maquina
    rows2 = [dict(r, maquina="GPU-Y") for r in rows]
    tex2 = mod.md_to_tex(rows2, COLS, "Legenda.", "tab:t", note="valores = eval_<split>.json")
    assert "GPU-Y" in re.search(r"\\caption\{(.*)\}", tex2).group(1)
    # 3) nenhuma das duas: erro
    with pytest.raises(ValueError):
        mod.md_to_tex(rows, COLS, "Legenda.", "tab:t", note="sem nada")
    # 3b) coluna com valores diferentes: erro
    rows3 = [dict(rows[0], maquina="A"), dict(rows[1], maquina="B")]
    with pytest.raises(ValueError):
        mod.md_to_tex(rows3, COLS, "L.", "tab:t", note="")


def test_tex_escapes(tmp_path):
    mod = _script()
    rows = [{"modelo": "a_b", "x": "50% & 20", "y": "0.8902 ± 0.0082", "agree_0.7": "0.5", "n": "5419008"}]
    tex = mod.md_to_tex(rows, ["modelo", "x", "y", "agree_0.7", "n"], "L.", "tab:t", note="máquina: M")
    header, row = _tex_rows(tex)
    assert header[0] == "modelo" and header[3] == "agree\\_0.7"
    assert row[0] == "a\\_b"           # _ -> \_
    assert row[1] == "50\\% \\& 20"    # % e &
    assert row[2] == "0,8902 $\\pm$ 0,0082"  # ± e vírgula decimal nas duas partes
    assert row[3] == "0,5"
    assert row[4] == "5419008"         # inteiro intacto


def test_fit_wraps_tabular(tmp_path):
    mod = _script()
    rows = mod.read_md_table(_write(tmp_path))
    plain = mod.md_to_tex(rows, COLS, "L.", "tab:t", note="máquina: M")
    fitted = mod.md_to_tex(rows, COLS, "L.", "tab:t", note="máquina: M", fit=True)
    assert "\\fittable" not in plain
    assert "\\fittable{%\n\\begin{tabular}" in fitted and "\\end{tabular}\n}\n\\end{table}" in fitted
    # o conteúdo da tabela não muda com o fit
    assert _tex_rows(fitted) == _tex_rows(plain)


def test_wide_uses_table_star(tmp_path):
    mod = _script()
    rows = mod.read_md_table(_write(tmp_path))
    wide = mod.md_to_tex(rows, COLS, "L.", "tab:t", note="máquina: M", fit=True, wide=True)
    assert wide.startswith("\\begin{table*}[t]\n") and wide.rstrip().endswith("\\end{table*}")
    assert "\\begin{table}" not in wide and "\\end{table}" not in wide
    plain = mod.md_to_tex(rows, COLS, "L.", "tab:t", note="máquina: M")
    assert _tex_rows(wide) == _tex_rows(plain)


def test_committed_tables_match_layout_config():
    """As tabelas versionadas em article/tables seguem as opções fit e wide de configs/paper.yaml."""
    cfg = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text(encoding="utf-8"))
    for t in cfg["tables"]:
        tex = (ROOT / cfg["out_tables"] / t["tex"]).read_text(encoding="utf-8")
        assert ("\\fittable{%" in tex) == bool(t.get("fit", False)), t["tex"]
        assert ("\\begin{table*}" in tex) == bool(t.get("wide", False)), t["tex"]


def test_run_name_digits_kept():
    mod = _script()
    rows = [{"modelo": "p", "rodada": "20261204-1612_p_mamba"}]
    tex = mod.md_to_tex(rows, ["modelo", "rodada"], "L.", "tab:t", note="máquina: M")
    assert _tex_rows(tex)[1][1] == "20261204-1612\\_p\\_mamba"


def test_figures_copied_byte_identical(tmp_path):
    mod = _script()
    figs = tmp_path / "figs"
    figs.mkdir()
    payload = bytes(range(256)) * 10 + b"\r\n\x00\x89PNG"
    (figs / "a.png").write_bytes(payload)
    tables = tmp_path / "tables"
    tables.mkdir()
    _write(tables, MD, "f5_x.md")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"paths": {"tables": str(tables), "figures": str(figs)}}),
                                        encoding="utf-8")
    cfg = {"data_config": str(tmp_path / "data.yaml"), "out_tables": str(tmp_path / "ot"),
           "out_figures": str(tmp_path / "of"), "figures": ["a.png"],
           "tables": [{"md": "f5_x.md", "tex": "x.tex", "columns": COLS, "caption": "Legenda."}]}
    (tmp_path / "paper.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert mod.main(["--config", str(tmp_path / "paper.yaml")]) == 0
    assert (tmp_path / "of" / "a.png").read_bytes() == payload
    assert (tmp_path / "ot" / "x.tex").exists()
