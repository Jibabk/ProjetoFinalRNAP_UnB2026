"""Relatório por APP da F5 (PLANO §4.3 e §4.5): F_j por imóvel do CAR nas Posses em ``analysis.ref_year``.

``--run <pasta>`` (repetível): lê ``pred_test/`` da rodada (nada é gravado nela) e compara com o rótulo do
MapBiomas do mesmo ano, nos mesmos pixels. Grava ``paths.runs/<ts>_app_report/`` com ``config.yaml``,
``units_<rodada>.csv`` e ``metrics.json``, e ``paths.tables/<--table>.md`` (uma linha por rodada, na ordem dos
argumentos). Para se houver pixel de APP fora dos recortes de ``test`` ou se as rodadas forem de GPUs diferentes.
Imprime ``APP run=<rodada> mae=<v> n_units=<n>`` por rodada e ``DONE``.
"""
from __future__ import annotations

import argparse
import json

import geopandas as gpd
import pandas as pd
import yaml

from terrafm_temporal.app_report import app_metrics, outside_pixels, overlap_pixels, unit_fraction, unit_pixels
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.utils import load_config, make_run_dir, repo_path

DASH = "—"


def _f(v) -> str:
    return DASH if v is None else f"{round(v, 4):.4f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--analysis", default="configs/analysis.yaml")
    ap.add_argument("--run", action="append", required=True, help="pasta da rodada (repetível)")
    ap.add_argument("--aoi", default="extrema", choices=["extrema"])
    ap.add_argument("--table", required=True, help="nome do arquivo em paths.tables, sem extensão")
    args = ap.parse_args(argv)

    data_cfg, ana = load_config(args.config), load_config(args.analysis)
    run_dirs = [repo_path(r) for r in args.run]
    cfgs = [yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) for d in run_dirs]
    for d, c in zip(run_dirs, cfgs):
        if c["aoi"] != args.aoi:
            raise SystemExit(f"--aoi {args.aoi} disagrees with {d.name}/config.yaml (aoi={c['aoi']})")
        if not (d / "pred_test").is_dir():
            raise SystemExit(f"no predictions to read: {d / 'pred_test'}")
    gpus = {c.get("gpu") for c in cfgs}
    if len(gpus) > 1:
        raise SystemExit(f"runs come from different gpu values: {sorted(map(str, gpus))}")
    machine = gpus.pop() or DASH

    grid = Grid.from_config(data_cfg)
    units = gpd.read_file(repo_path(data_cfg["app"]["units_file"]))
    if units.crs is None or not units.crs.equals(grid.crs):
        units = units.to_crs(grid.crs)
    rec = pd.read_csv(repo_path(data_cfg["paths"]["splits"]))
    test = rec[rec["split"] == "test"]
    outside = outside_pixels(units, grid, test)
    if outside:
        raise SystemExit(f"{outside} APP unit pixels fall outside the test recortes; refusing to continue")
    pixels = unit_pixels(units, grid, test)
    overlap = overlap_pixels(pixels)
    n_px_total = sum(len(r) for e in pixels.values() for _, r, _ in e)
    print(f"UNITS n={len(units)} px={n_px_total} overlap_px={overlap} outside_px={outside}", flush=True)

    year, lambdas, min_px = int(ana["ref_year"]), [float(x) for x in ana["lambdas"]], int(ana["min_px"])
    labels_dir = repo_path(data_cfg["paths"]["labels"])
    results, frames = {}, {}
    for d in run_dirs:
        df = unit_fraction(pixels, d / "pred_test", labels_dir, year)
        results[d.name] = app_metrics(df, lambdas, min_px)
        frames[d.name] = df
        m = results[d.name]
        print(f"APP run={d.name} mae={_f(m['mae'])} n_units={m['n_units']}", flush=True)

    config = {"kind": "app_report", "ref_year": year, "analysis": ana, "aoi": args.aoi, "runs_gpu": machine,
              "runs_read": [{"run": d.name, "model": c["model"]["name"], "git_commit": c.get("git_commit"),
                             "seed": c.get("seed")} for d, c in zip(run_dirs, cfgs)]}
    out_dir = make_run_dir(repo_path(data_cfg["paths"]["runs"]), "app_report", config, seed=None)
    for name, df in frames.items():
        df.to_csv(out_dir / f"units_{name}.csv", index=False)
    metrics = {"ref_year": year, "min_px": min_px, "lambdas": lambdas, "n_units_total": int(len(units)),
               "n_px_total": n_px_total, "overlap_px": overlap, "outside_px": outside, "runs": results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    keys = [str(x) for x in lambdas]
    head = ["modelo", "rodada", "mae_F", "n_units", *[f"agree_{k}" for k in ("0.5", "0.7", "0.9")],
            "alertas_modelo_0.7", "alertas_ref_0.7"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for d, c in zip(run_dirs, cfgs):
        m = results[d.name]
        lam = m["lambdas"]
        cells = [c["model"]["name"], d.name, _f(m["mae"]), str(m["n_units"]),
                 *[_f(lam[k]["agree"]) if k in keys else DASH for k in ("0.5", "0.7", "0.9")],
                 str(lam["0.7"]["n_alert_model"]) if "0.7" in keys else DASH,
                 str(lam["0.7"]["n_alert_ref"]) if "0.7" in keys else DASH]
        lines.append("| " + " | ".join(cells) + " |")
    note = (f"\nmáquina: {machine}; F_j em {year} por imóvel do CAR; unidades com >= {min_px} pixels válidos; "
            f"valores arredondados a 4 casas; relatório: {out_dir.name}\n")
    out = repo_path(data_cfg["paths"]["tables"]) / f"{args.table}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n" + note, encoding="utf-8")
    print(f"TABLE {out}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
