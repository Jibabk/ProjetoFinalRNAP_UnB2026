"""Avalia rodadas (P, B3, P-LTAE, B2, B1 e Ref) em ``val`` ou ``test`` e monta a tabela de comparação (PLANO §4.6).

- ``--run <pasta>`` (repetível): prediz, mede e grava ``<rodada>/eval_<split>.json``.
- ``--from-eval <pasta>`` (repetível): não prediz; lê o ``eval_<split>.json`` existente (erro se faltar)
  e só o usa na tabela. Nada é gravado na pasta da rodada.
- ``--gold``: depois, para todas as rodadas, mede nos pontos de referência a partir de ``pred_<split>/``
  e grava ``<rodada>/gold_<split>.json`` (sem tocar em ``eval_*.json`` nem em ``pred_*/``).
- ``--gold-tag <tag>`` (amostra ampliada, PLANO §3.4, 2026-12-09): usa ``gold_<tag>_<split>.json`` no lugar de
  ``gold_<split>.json``, ao gravar (com ``--gold``) e ao ler; erro se ele faltar, sem cair no ``gold`` do eval.

Imprime ``EVAL run=<pasta> split=<s> bal_acc=<v> f1_forest=<v> gold=<status>`` por rodada. No fim, grava
``paths.tables/<nome>.md`` (uma linha por rodada, na ordem dos argumentos) e imprime ``DONE``.
O ``aoi`` sai do ``config.yaml`` da rodada; ``--aoi`` só confirma.

Colunas ``ref_*``: de ``gold_<split>.json`` se existir, senão de ``gold`` em ``eval_<split>.json``;
"—" se ``gold`` for texto. Na linha Ref (``kind: ref``), ``bal_acc``, ``f1_forest`` e ``n`` são "—".
Arredondamento: ``round(valor, 4)`` formatado com ``.4f`` (``n`` é inteiro exato).
Coluna ``maquina``: ``gpu`` do ``config.yaml`` da rodada; "—" nas rodadas gravadas antes desse campo.
"""
from __future__ import annotations

import argparse
import json

import yaml

from terrafm_temporal.evaluate import evaluate_run, gold_file_name, gold_from_preds
from terrafm_temporal.utils import load_config, repo_path

DASH = "—"
HEADER = ["modelo", "rodada", "bal_acc", "f1_forest", "n", "ref_bal_acc", "ref_f1", "ref_gain_f1",
          "ref_onset_exact", "ref_onset_pm1", "ref_n", "maquina"]


def _fmt(value: float) -> str:
    """Regra única de exibição: ``round(valor, 4)`` com 4 casas."""
    return f"{round(value, 4):.4f}"


def _gold_cells(gold) -> list[str]:
    """``ref_*`` de um ``gold``; texto (ex.: ``not_interpreted``) vira "—"."""
    if not isinstance(gold, dict):
        return [DASH] * 6
    return [_fmt(gold["annual"]["bal_acc"]), _fmt(gold["annual"]["f1_forest"]), _fmt(gold["gain_f1"]["value"]),
            _fmt(gold["onset_exact"]["value"]), _fmt(gold["onset_pm1"]["value"]), str(gold["annual"]["n"])]


def _table(rows: list[dict]) -> str:
    out = "| " + " | ".join(HEADER) + " |\n|" + "---|" * len(HEADER) + "\n"
    for r in rows:
        pixel = [DASH] * 3 if r["kind"] == "ref" else [_fmt(r["bal_acc"]), _fmt(r["f1_forest"]), str(r["n"])]
        out += "| " + " | ".join([r["modelo"], r["rodada"], *pixel, *_gold_cells(r["gold"]),
                                  r["maquina"] or DASH]) + " |\n"
    return out + "\nvalores = eval_<split>.json arredondados a 4 casas\n"


class _Collect(argparse.Action):
    """Acumula ``(modo, pasta)`` numa lista só, para a tabela seguir a ordem dos argumentos."""

    def __call__(self, parser, namespace, values, option_string=None):
        entries = list(getattr(namespace, "entries", None) or [])
        entries.append((option_string.lstrip("-"), values))
        namespace.entries = entries


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--run", action=_Collect, help="pasta da rodada: prediz e avalia (repetível)")
    ap.add_argument("--from-eval", action=_Collect, help="pasta da rodada: só lê o eval_<split>.json (repetível)")
    ap.add_argument("--gold", action="store_true", help="mede nos pontos de referência e grava gold_<split>.json")
    ap.add_argument("--gold-tag", default=None, help="grava e lê gold_<tag>_<split>.json (PLANO §3.4, 2026-12-09)")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--aoi", default="extrema", choices=["mini", "extrema"])
    ap.add_argument("--table", required=True, help="nome do arquivo em paths.tables, sem extensão")
    args = ap.parse_args(argv)
    if not getattr(args, "entries", None):
        ap.error("at least one --run or --from-eval is required")
    try:
        gold_name = gold_file_name(args.split, args.gold_tag)
    except ValueError as e:
        ap.error(str(e))

    data_cfg = load_config(args.config)
    rows = []
    for mode, run in args.entries:
        run_dir = repo_path(run)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if cfg["aoi"] != args.aoi:
            ap.error(f"--aoi {args.aoi} disagrees with {run_dir.name}/config.yaml (aoi={cfg['aoi']})")
        if mode == "run":
            res = evaluate_run(run_dir, data_cfg, args.split, cfg["aoi"])
        else:
            path = run_dir / f"eval_{args.split}.json"
            if not path.exists():
                ap.error(f"--from-eval needs {path}")
            res = _read_json(path)
        gold = res["gold"]
        if args.gold:
            if args.gold_tag is None:
                gold_from_preds(run_dir, data_cfg, args.split)
            else:
                gold_from_preds(run_dir, data_cfg, args.split, tag=args.gold_tag)
        gold_file = run_dir / gold_name
        if args.gold_tag is not None and not gold_file.exists():
            ap.error(f"--gold-tag {args.gold_tag} needs {gold_file} (run with --gold)")
        if gold_file.exists():
            gold = _read_json(gold_file)["gold"]
        kind = cfg["model"].get("kind", "token")
        m = res["pixel"]["all"]
        status = gold if isinstance(gold, str) else "ok"
        shown = ("-", "-") if kind == "ref" else (_fmt(m["bal_acc"]), _fmt(m["f1_forest"]))
        print(f"EVAL run={run_dir} split={args.split} bal_acc={shown[0]} f1_forest={shown[1]} gold={status}",
              flush=True)
        rows.append({"modelo": cfg["model"]["name"], "rodada": run_dir.name, "kind": kind, "bal_acc": m["bal_acc"],
                     "f1_forest": m["f1_forest"], "n": m["n"], "gold": gold, "maquina": cfg.get("gpu")})

    out = repo_path(data_cfg["paths"]["tables"]) / f"{args.table}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_table(rows), encoding="utf-8")
    print(f"TABLE {out}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
