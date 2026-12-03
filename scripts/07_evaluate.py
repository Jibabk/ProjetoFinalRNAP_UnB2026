"""Avalia rodadas de P e B3 em ``val`` ou ``test`` e monta a tabela de comparação (PLANO §4.6).

Por rodada, grava ``<rodada>/eval_<split>.json`` e imprime
``EVAL run=<pasta> split=<s> bal_acc=<v> f1_forest=<v> gold=<status>``. No fim, grava
``paths.tables/<nome>.md`` (uma linha por rodada) e imprime ``DONE``.
O ``aoi`` sai do ``config.yaml`` da rodada; ``--aoi`` só confirma.

Arredondamento: o ``eval_<split>.json`` guarda os floats completos; a tabela e a linha ``EVAL`` mostram
``round(valor, 4)`` formatado com ``.4f`` (``n`` é inteiro exato).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from terrafm_temporal.evaluate import evaluate_run
from terrafm_temporal.utils import load_config, repo_path


def _fmt(value: float) -> str:
    """Regra única de exibição: ``round(valor, 4)`` com 4 casas."""
    return f"{round(value, 4):.4f}"


def _table(rows: list[dict]) -> str:
    head = "| modelo | rodada | bal_acc | f1_forest | n |\n|---|---|---|---|---|\n"
    body = "".join(f"| {r['modelo']} | {r['rodada']} | {_fmt(r['bal_acc'])} | {_fmt(r['f1_forest'])} | {r['n']} |\n"
                   for r in rows)
    return head + body + "\nvalores = eval_<split>.json arredondados a 4 casas\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--run", action="append", required=True, help="pasta da rodada (repetível)")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--aoi", default="extrema", choices=["mini", "extrema"])
    ap.add_argument("--table", required=True, help="nome do arquivo em paths.tables, sem extensão")
    args = ap.parse_args(argv)

    data_cfg = load_config(args.config)
    rows = []
    for run in args.run:
        run_dir = repo_path(run)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if cfg["aoi"] != args.aoi:
            ap.error(f"--aoi {args.aoi} disagrees with {run_dir.name}/config.yaml (aoi={cfg['aoi']})")
        res = evaluate_run(run_dir, data_cfg, args.split, cfg["aoi"])
        m = res["pixel"]["all"]
        status = res["gold"] if isinstance(res["gold"], str) else "ok"
        print(f"EVAL run={run_dir} split={args.split} bal_acc={_fmt(m['bal_acc'])} f1_forest={_fmt(m['f1_forest'])} "
              f"gold={status}", flush=True)
        rows.append({"modelo": cfg["model"]["name"], "rodada": run_dir.name, "bal_acc": m["bal_acc"],
                     "f1_forest": m["f1_forest"], "n": m["n"]})

    out = repo_path(data_cfg["paths"]["tables"]) / f"{args.table}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_table(rows), encoding="utf-8")
    print(f"TABLE {out}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
