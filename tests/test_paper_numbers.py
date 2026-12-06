"""Guarda de proveniência: todo decimal (3+ casas) e todo nome de rodada citado no texto vem de outputs/tables/.

``paper_numbers`` e ``run_names`` são usados pelos testes de texto das tarefas seguintes.
"""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Decimal com dígito colado nos dois lados do separador e 3+ casas; "5\,419\,008" (espaço fino) não casa.
_NUM = re.compile(r"(?<!\d)\d+[.,]\d{3,}")
_RUN = re.compile(r"\d{8}-\d{4}_[A-Za-z0-9_]+")
_ARG = r"\{[^{}]*\}"
_EXCLUDED = [
    re.compile(r"(?<!\\)%[^\n]*"),                                           # comentário LaTeX (não \%)
    re.compile(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", re.S),
    re.compile(r"\\url" + _ARG),
    re.compile(r"\\href" + _ARG),                                            # só o 1o argumento
    re.compile(r"\\(?:ref|eqref|label|input)" + _ARG),
    re.compile(r"\\includegraphics(?:\[[^\]]*\])?" + _ARG),
    re.compile(r"nº[\s~]*\d+(?:[.,]\d+)*"),                                  # "Lei nº~12.651"
]
_CITE = re.compile(r"(\\cite[A-Za-z]*\*?(?:\[[^\]]*\]){0,2})" + _ARG)        # mantém só os argumentos opcionais


def strip_excluded(tex: str) -> str:
    """Remove do texto o que não conta como número de resultado (ver docstring do módulo)."""
    tex = _CITE.sub(r"\1", tex)
    for rx in _EXCLUDED:
        tex = rx.sub(" ", tex)
    return tex


def paper_numbers(tex_text: str) -> set[str]:
    """Decimais com 3+ casas (vírgula ou ponto), normalizados para ponto, fora das exclusões."""
    return {n.replace(",", ".") for n in _NUM.findall(strip_excluded(tex_text))}


def run_names(tex_text: str) -> set[str]:
    """Nomes de rodada AAAAMMDD-HHMM_<nome>; ``\\_`` vira ``_`` antes da busca."""
    return set(_RUN.findall(tex_text.replace("\\_", "_")))


def _source_text() -> str | None:
    cfg = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text(encoding="utf-8"))
    paths = yaml.safe_load((ROOT / cfg["data_config"]).read_text(encoding="utf-8"))["paths"]
    files = [ROOT / paths["tables"] / n for n in cfg["number_sources"]]
    if not all(f.exists() for f in files):
        return None
    return "\n".join(f.read_text(encoding="utf-8") for f in files)


def _files() -> list[Path]:
    files = [p for d in ("article", "docs/relatorio_uso_ia") for p in sorted((ROOT / d).glob("**/*.tex"))]
    readme = ROOT / "README.md"
    return files + ([readme] if readme.exists() else [])


def _missing(files, extract, source_values):
    out = []
    for f in files:
        for v in sorted(extract(f.read_text(encoding="utf-8")) - source_values):
            out.append(f"{f.relative_to(ROOT)}: {v}")
    return out


def _check(extract):
    files = _files()
    if not any(extract(f.read_text(encoding="utf-8")) for f in files):
        return  # sem arquivos ou sem valores: nada a conferir
    src = _source_text()
    if src is None:
        pytest.skip("number_sources tables missing in this checkout (outputs/ is not versioned)")
    bad = _missing(files, extract, extract(src))
    assert not bad, "values without source in outputs/tables:\n" + "\n".join(bad)


def test_paper_numbers_have_source():
    _check(paper_numbers)


def test_run_names_have_source():
    _check(run_names)


# --- casos sintéticos ---

def test_paper_numbers_basic():
    assert paper_numbers("vale 0,8902 e 0.8123 e 12,5 e 0,05") == {"0.8902", "0.8123"}
    assert paper_numbers("0,8902 $\\pm$ 0,0082") == {"0.8902", "0.0082"}


def test_thin_space_integer_not_matched():
    assert paper_numbers("n = 5\\,419\\,008 pixels") == set()


def test_exclude_comment():
    assert paper_numbers("texto % valor 0,9999 no comentario\nfim") == set()
    assert paper_numbers("lucro de 50\\% e 0,9999") == {"0.9999"}  # \% não abre comentário
    assert paper_numbers("% 0,1234\ninventado 0,4321") == {"0.4321"}


def test_exclude_bibliography():
    tex = "corpo\n\\begin{thebibliography}{9}\n\\bibitem{a} X, 2020, v. 12.345\n\\end{thebibliography}\n"
    assert paper_numbers(tex) == set()
    assert paper_numbers(tex + " inventado 0,7777") == {"0.7777"}


def test_exclude_url_href():
    assert paper_numbers("\\url{https://x.org/v1.2345/a}") == set()
    assert paper_numbers("\\href{https://x.org/1.2345}{texto}") == set()
    assert paper_numbers("\\href{https://x.org/1.2345}{vale 0,3333}") == {"0.3333"}  # só o 1o argumento
    assert paper_numbers("\\url{https://x.org/1.2345} e 0,6666") == {"0.6666"}


def test_exclude_cite_variants():
    for cmd in ("cite", "citep", "citet", "citeauthor", "cite*"):
        assert paper_numbers("\\%s{chave2020.1234}" % cmd) == set()
    assert paper_numbers("\\citep[p. 5]{k.1234} e 0,5555") == {"0.5555"}


def test_exclude_label_ref_input_graphics():
    assert paper_numbers("\\label{fig:a.1234}\\ref{fig:a.1234}\\eqref{eq.1234}") == set()
    assert paper_numbers("\\input{tables/final.1234}") == set()
    assert paper_numbers("\\includegraphics[width=.9\\linewidth]{figs/f.1234.png}") == set()
    assert paper_numbers("\\ref{a.1234} mostra 0,2222 e \\label{b.5678}") == {"0.2222"}


def test_exclude_n_ordinal():
    for s in ("Lei nº~12.651", "Lei nº 12.651", "Lei nº12.651"):
        assert paper_numbers(s) == set()
    assert paper_numbers("Lei nº~12.651 e acurácia 0,8888") == {"0.8888"}


def test_run_names_escaped_and_plain():
    assert run_names("rodada 20261204-1612\\_p\\_mamba e 20261204-1629_b3.") == {
        "20261204-1612_p_mamba", "20261204-1629_b3"}


def test_run_names_checked_against_sources():
    src = "| p_mamba | 20261204-1612_p_mamba |\n"
    txt = "rodadas 20261204-1612\\_p\\_mamba e 20261204-9999\\_inventada"
    assert run_names(txt) - run_names(src) == {"20261204-9999_inventada"}


def test_invented_number_fails_check(tmp_path, monkeypatch):
    # arquivo sintético em article/ com número inventado ao lado de construções excluídas
    import test_paper_numbers as me  # noqa: PLC0415
    art = tmp_path / "article"
    art.mkdir()
    (art / "a.tex").write_text("\\citep{k} acurácia 0,9999 \\label{x}\n", encoding="utf-8")
    monkeypatch.setattr(me, "ROOT", tmp_path)
    monkeypatch.setattr(me, "_source_text", lambda: "| m | 0.8902 |")
    with pytest.raises(AssertionError, match=r"a\.tex: 0\.9999"):
        me._check(me.paper_numbers)
    (art / "a.tex").write_text("\\citep{k} acurácia 0,8902 \\label{x}\n", encoding="utf-8")
    me._check(me.paper_numbers)  # número com fonte passa


def test_invented_run_name_fails_check(tmp_path, monkeypatch):
    import test_paper_numbers as me  # noqa: PLC0415
    (tmp_path / "docs" / "relatorio_uso_ia").mkdir(parents=True)
    (tmp_path / "docs" / "relatorio_uso_ia" / "r.tex").write_text("rodada 20261204-9999\\_x", encoding="utf-8")
    monkeypatch.setattr(me, "ROOT", tmp_path)
    monkeypatch.setattr(me, "_source_text", lambda: "20261204-1612_p_mamba")
    with pytest.raises(AssertionError, match="20261204-9999_x"):
        me._check(me.run_names)


def test_missing_files_pass(tmp_path, monkeypatch):
    import test_paper_numbers as me  # noqa: PLC0415
    monkeypatch.setattr(me, "ROOT", tmp_path)
    me._check(me.paper_numbers)
    me._check(me.run_names)
