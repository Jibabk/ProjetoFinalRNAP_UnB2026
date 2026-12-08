"""Sensibilidade do início da regeneração a k (PLANO §4.3): recalcula a_* a partir do ``yhat`` gravado.

``--run <pasta>`` (repetível): lê ``pred_<split>/`` da rodada (nada é gravado nela, nem se prediz de novo) e,
para cada k de ``analysis.onset_k``, conta os pixels com início em cada ano de 2018 a 2024 nos recortes do
split. ``pred_*/onset`` continua sendo o de k = 2. Se ``paths.gold`` tiver rótulos 0/1, acrescenta
``onset_exact`` e ``onset_pm1`` nos pontos de referência para cada k (``point_pixels`` e ``gold_metrics``);
senão as colunas ``ref_*`` ficam "—".

Grava ``paths.runs/<ts>_onset_k/`` (``config.yaml`` e ``metrics.json``) e ``paths.tables/<--table>.md``
(uma linha por rodada e k). Falha se as rodadas forem de GPUs diferentes. Imprime
``ONSET run=<rodada> k=<k> n_onset=<n>`` por rodada e k, e ``DONE``.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import yaml
import zarr

from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.evaluate import gold_eval_path, gold_metrics, point_pixels
from terrafm_temporal.postprocess import onset_year
from terrafm_temporal.utils import load_config, make_run_dir, repo_path

DASH = "—"
FIRST, LAST = 2018, 2024


def _f(v) -> str:
    return DASH if v is None else f"{round(v, 4):.4f}"


def _read_run(run_dir, ids, split):
    """``{recorte_id: yhat[Y,S,S]}`` e a lista de anos de ``pred_<split>/``."""
    out, years = {}, None
    for rid in ids:
        path = run_dir / f"pred_{split}" / f"{rid}.zarr"
        if not path.exists():
            raise SystemExit(f"no predictions to read: {path}")
        g = zarr.open_group(str(path), mode="r")
        yrs = [int(y) for y in g["year"][:]]
        if years is not None and yrs != years:
            raise SystemExit(f"year axis differs between recortes ({rid})")
        years = yrs
        out[rid] = np.asarray(g["yhat"][:]).astype(bool)
    return out, years


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--analysis", default="configs/analysis.yaml")
    ap.add_argument("--run", action="append", required=True, help="pasta da rodada (repetível)")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--aoi", default="extrema", choices=["extrema"])
    ap.add_argument("--table", required=True, help="nome do arquivo em paths.tables, sem extensão")
    args = ap.parse_args(argv)

    data_cfg, ana = load_config(args.config), load_config(args.analysis)
    ks = [int(k) for k in ana["onset_k"]]
    run_dirs = [repo_path(r) for r in args.run]
    cfgs = [yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) for d in run_dirs]
    for d, c in zip(run_dirs, cfgs):
        if c["aoi"] != args.aoi:
            raise SystemExit(f"--aoi {args.aoi} disagrees with {d.name}/config.yaml (aoi={c['aoi']})")
        if not (d / f"pred_{args.split}").is_dir():
            raise SystemExit(f"no predictions to read: {d / ('pred_' + args.split)}")
    gpus = {c.get("gpu") for c in cfgs}
    if len(gpus) > 1:
        raise SystemExit(f"runs come from different gpu values: {sorted(map(str, gpus))}")
    machine = gpus.pop() or DASH

    rec = pd.read_csv(repo_path(data_cfg["paths"]["splits"]))
    rec = rec[rec["split"] == args.split]
    ids = list(rec["recorte_id"])
    gold_path = gold_eval_path(data_cfg)
    points = point_pixels(pd.read_csv(gold_path), Grid.from_config(data_cfg), rec) if gold_path.exists() else None

    results = {}
    for d in run_dirs:
        yhats, years = _read_run(d, ids, args.split)
        res = {"counts": {}, "gold": {}}
        for k in ks:
            onsets = {rid: onset_year(y, years, FIRST, LAST, k=k) for rid, y in yhats.items()}
            res["counts"][str(k)] = {str(a): int(sum((o == a).sum() for o in onsets.values()))
                                     for a in range(FIRST, LAST + 1)}
            if points is None:
                res["gold"][str(k)] = "not_interpreted"
            else:
                preds = {rid: {"yhat": yhats[rid], "onset": onsets[rid]} for rid in yhats}
                res["gold"][str(k)] = gold_metrics(points, preds, years, k=k)
            n = sum(res["counts"][str(k)].values())
            print(f"ONSET run={d.name} k={k} n_onset={n}", flush=True)
        results[d.name] = res

    config = {"kind": "onset_k", "split": args.split, "analysis": ana, "aoi": args.aoi, "runs_gpu": machine,
              "runs_read": [{"run": d.name, "model": c["model"]["name"], "git_commit": c.get("git_commit"),
                             "seed": c.get("seed")} for d, c in zip(run_dirs, cfgs)]}
    out_dir = make_run_dir(repo_path(data_cfg["paths"]["runs"]), "onset_k", config, seed=None)
    metrics = {"split": args.split, "ks": ks, "first": FIRST, "last": LAST, "runs": results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    head = ["modelo", "rodada", "k", *map(str, range(FIRST, LAST + 1)), "ref_onset_exact", "ref_onset_pm1", "maquina"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for d, c in zip(run_dirs, cfgs):
        for k in ks:
            g = results[d.name]["gold"][str(k)]
            ref = [_f(g["onset_exact"]["value"]), _f(g["onset_pm1"]["value"])] if isinstance(g, dict) else [DASH] * 2
            counts = [str(results[d.name]["counts"][str(k)][str(a)]) for a in range(FIRST, LAST + 1)]
            lines.append("| " + " | ".join([c["model"]["name"], d.name, str(k), *counts, *ref, machine]) + " |")
    note = (f"\ncontagem de pixels com início em cada ano, nos recortes de {args.split}; k = sequência mínima de "
            f"anos de floresta; máquina: {machine}; relatório: {out_dir.name}\n")
    out = repo_path(data_cfg["paths"]["tables"]) / f"{args.table}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    print(f"TABLE {out}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
