"""Ativos do artigo (F6): converte tabelas .md de ``paths.tables`` em .tex e copia as figuras PNG.

Lê ``configs/paper.yaml`` (listas ``tables`` e ``figures``, saídas ``out_tables`` e ``out_figures``) e, de
``data_config``, ``paths.tables`` e ``paths.figures``. Os números nunca são recalculados: as células do .md são
só reformatadas (vírgula decimal, escapes de LaTeX). A máquina vai na legenda, vinda da nota de rodapé
("máquina: ...") ou, na falta dela, do valor único da coluna ``maquina``. Os PNG são copiados byte a byte.
Imprime ``TABLE <arquivo>`` e ``FIG <arquivo>`` por item e ``DONE``.
"""
from __future__ import annotations

import argparse
import re
import shutil

from terrafm_temporal.utils import load_config, repo_path

_NUM = re.compile(r"^-?\d+\.\d+$")


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def read_md_table(path) -> list[dict[str, str]]:
    """Linhas da tabela markdown como dicts cabeçalho -> célula (texto, sem conversão)."""
    lines = [ln for ln in repo_path(path).read_text(encoding="utf-8").splitlines() if ln.startswith("|")]
    if len(lines) < 2:
        raise ValueError(f"no markdown table in {path}")
    header = _split_row(lines[0])
    rows = []
    for ln in lines[2:]:
        cells = _split_row(ln)
        if len(cells) != len(header):
            raise ValueError(f"{path}: row with {len(cells)} cells, expected {len(header)}: {ln!r}")
        rows.append(dict(zip(header, cells)))
    return rows


def read_md_note(path) -> str:
    """Nota de rodapé: as linhas não vazias fora da tabela, juntadas com espaço."""
    lines = repo_path(path).read_text(encoding="utf-8").splitlines()
    return " ".join(ln.strip() for ln in lines if ln.strip() and not ln.startswith("|"))


def _escape(text: str) -> str:
    return (text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
            .replace("±", "$\\pm$").replace("—", "---"))


def _cell(value: str) -> str:
    """Célula em LaTeX: decimais ganham vírgula (inclusive em ``média ± desvio``); inteiros ficam como estão."""
    parts = value.split(" ± ")
    if all(_NUM.match(p) for p in parts):
        return " $\\pm$ ".join(p.replace(".", ",") for p in parts)
    return _escape(value)


def _machine(rows: list[dict[str, str]], note: str) -> str:
    m = re.search(r"máquina:\s*([^;]+)", note)
    if m:
        return m.group(1).strip()
    values = {r["maquina"] for r in rows if "maquina" in r}
    if len(values) == 1:
        return values.pop()
    raise ValueError("machine not found: no 'máquina: ...' in the footer and no unique 'maquina' column")


def md_to_tex(rows: list[dict[str, str]], columns: list[str], caption: str, label: str, note: str = "",
              fit: bool = False, wide: bool = False) -> str:
    """Ambiente ``table`` com ``tabular``; a máquina entra no fim da legenda.

    Com ``fit``, o ``tabular`` vai dentro de ``\\fittable{...}`` (macro do preâmbulo do artigo), que só
    reduz a tabela quando ela passa da largura da coluna. Com ``wide``, o ambiente é ``table*`` (as duas
    colunas, no topo de uma página seguinte); ali a largura de referência do ``fit`` é a da página.
    """
    machine = _machine(rows, note)
    align = "".join("l" if c in ("modelo", "rodada") else "r" for c in columns)
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}" + ("[t]" if wide else "[htbp]"), "\\centering", "\\small",
           f"\\caption{{{caption} Máquina: {_escape(machine)}.}}", f"\\label{{{label}}}"]
    if fit:
        out.append("\\fittable{%")
    out += [f"\\begin{{tabular}}{{{align}}}", "\\hline",
            " & ".join(_escape(c) for c in columns) + " \\\\", "\\hline"]
    for r in rows:
        out.append(" & ".join(_cell(r[c]) for c in columns) + " \\\\")
    out += ["\\hline", "\\end{tabular}"]
    if fit:
        out.append("}")
    out.append(f"\\end{{{env}}}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paper.yaml")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = load_config(cfg["data_config"])["paths"]
    tables_dir, figures_dir = repo_path(paths["tables"]), repo_path(paths["figures"])
    out_tables, out_figures = repo_path(cfg["out_tables"]), repo_path(cfg["out_figures"])
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    for t in cfg["tables"]:
        src = tables_dir / t["md"]
        tex = md_to_tex(read_md_table(src), t["columns"], t["caption"], "tab:" + t["tex"].removesuffix(".tex"),
                        note=read_md_note(src), fit=bool(t.get("fit", False)),
                        wide=bool(t.get("wide", False)))
        (out_tables / t["tex"]).write_text(tex, encoding="utf-8", newline="\n")
        print(f"TABLE {t['tex']}")
    for name in cfg["figures"]:
        shutil.copyfile(figures_dir / name, out_figures / name)
        print(f"FIG {name}")
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
