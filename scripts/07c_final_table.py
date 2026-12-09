"""Tabela final por modelo (PLANO §4.5): média ± desvio padrão amostral (ddof = 1) das sementes.

``--group <nome>=<pasta>[,<pasta>...]`` (repetível): lê ``eval_<split>.json`` de cada rodada do grupo (erro se
faltar) e, se existir, ``gold_<split>.json``, que tem precedência sobre o ``gold`` do ``eval``. Nada é gravado
nas rodadas. Colunas: ``modelo | n_sementes | bal_acc | f1_forest | ref_bal_acc | ref_f1 | ref_gain_f1 |
ref_onset_exact | ref_onset_pm1``; ``média ± desvio`` com 4 casas, e só o valor com uma rodada. Na linha Ref
(``kind: ref``) ``bal_acc`` e ``f1_forest`` ficam "—", como na F4; ``ref_*`` ficam "—" se alguma rodada do
grupo não tiver pontos de referência interpretados. Falha se as rodadas forem de GPUs diferentes ou se um
grupo misturar modelos. Grava ``paths.tables/<--table>.md`` e imprime ``FINAL group=<nome> n=<n>`` e ``DONE``.
``--gold-tag <tag>`` (amostra ampliada, PLANO §3.4, 2026-12-09): lê ``gold_<tag>_<split>.json`` no lugar de
``gold_<split>.json`` e falha se ele faltar.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

from terrafm_temporal.evaluate import gold_file_name
from terrafm_temporal.utils import load_config, repo_path

DASH = "—"
HEADER = ["modelo", "n_sementes", "bal_acc", "f1_forest", "ref_bal_acc", "ref_f1", "ref_gain_f1",
          "ref_onset_exact", "ref_onset_pm1"]


def _agg(values: list[float]) -> str:
    """``média ± desvio`` (ddof = 1), 4 casas; com uma rodada, só o valor."""
    if len(values) == 1:
        return f"{round(values[0], 4):.4f}"
    return f"{round(float(np.mean(values)), 4):.4f} ± {round(float(np.std(values, ddof=1)), 4):.4f}"


def _gold_getters():
    return [lambda g: g["annual"]["bal_acc"], lambda g: g["annual"]["f1_forest"], lambda g: g["gain_f1"]["value"],
            lambda g: g["onset_exact"]["value"], lambda g: g["onset_pm1"]["value"]]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_group(text: str) -> tuple[str, list]:
    name, sep, dirs = text.partition("=")
    paths = [p for p in dirs.split(",") if p]
    if not sep or not name or not paths:
        raise SystemExit(f"--group must be <name>=<dir>[,<dir>...], got {text!r}")
    return name, [repo_path(p) for p in paths]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--group", action="append", required=True, help="<nome>=<pasta>[,<pasta>...] (repetível)")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--table", required=True, help="nome do arquivo em paths.tables, sem extensão")
    ap.add_argument("--gold-tag", default=None, help="lê gold_<tag>_<split>.json (PLANO §3.4, 2026-12-09)")
    args = ap.parse_args(argv)
    try:
        gold_name = gold_file_name(args.split, args.gold_tag)
    except ValueError as e:
        raise SystemExit(str(e))

    data_cfg = load_config(args.config)
    groups = [_parse_group(g) for g in args.group]
    loaded, gpus, seen = [], set(), {}
    for name, dirs in groups:
        runs = []
        for d in dirs:
            key = d.resolve()
            if key in seen:
                raise SystemExit(f"run folder {d} appears more than once (groups {seen[key]!r} and {name!r})")
            seen[key] = name
            cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
            path = d / f"eval_{args.split}.json"
            if not path.exists():
                raise SystemExit(f"group {name!r} needs {path} (eval_{args.split}.json)")
            res = _read_json(path)
            if "gold" not in res:
                raise SystemExit(f"{path} is missing the key \"gold\"")
            gold = res["gold"]
            gold_path = d / gold_name
            if args.gold_tag is not None and not gold_path.exists():
                raise SystemExit(f"--gold-tag {args.gold_tag} needs {gold_path}")
            if gold_path.exists():
                gold_res = _read_json(gold_path)
                if "gold" not in gold_res:
                    raise SystemExit(f"{gold_path} is missing the key \"gold\"")
                gold = gold_res["gold"]
            runs.append({"cfg": cfg, "m": res["pixel"]["all"], "gold": gold})
            gpus.add(cfg.get("gpu"))
        if len({r["cfg"]["model"]["name"] for r in runs}) > 1:
            raise SystemExit(f"group {name!r} mixes models: {sorted({r['cfg']['model']['name'] for r in runs})}")
        loaded.append((name, runs))
    if len(gpus) > 1:
        raise SystemExit(f"runs come from different gpu values: {sorted(map(str, gpus))}")
    machine = gpus.pop() or DASH

    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    for name, runs in loaded:
        is_ref = runs[0]["cfg"]["model"].get("kind", "token") == "ref"
        pixel = [DASH, DASH] if is_ref else [_agg([r["m"]["bal_acc"] for r in runs]),
                                             _agg([r["m"]["f1_forest"] for r in runs])]
        if all(isinstance(r["gold"], dict) for r in runs):
            ref = [_agg([get(r["gold"]) for r in runs]) for get in _gold_getters()]
        else:
            ref = [DASH] * 5
        lines.append("| " + " | ".join([name, str(len(runs)), *pixel, *ref]) + " |")
        print(f"FINAL group={name} n={len(runs)}", flush=True)
    note = (f"\nmáquina: {machine}; split: {args.split}; média ± desvio padrão amostral (ddof = 1) das sementes, "
            f"4 casas; uma rodada: só o valor\n")
    out = repo_path(data_cfg["paths"]["tables"]) / f"{args.table}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    print(f"TABLE {out}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
