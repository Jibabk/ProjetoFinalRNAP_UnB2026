"""Apoio à interpretação cega dos pontos de referência (PLANO §3.4).

Passos (``--step``):
  - ``kml``: grava ``paths.gold_kml`` com um marcador por ponto cego, para o Google Earth Pro;
  - ``check``: confere ``paths.gold_blind`` e imprime ``CHECK complete=<n>/<total> errors=<e>`` e uma linha ``ERROR`` por problema;
  - ``merge``: com os pontos todos completos e sem erro, copia anos e ``fonte`` para ``paths.gold`` pelo
    ``paths.gold_blind_map``; recusa se ``paths.gold`` já tiver rótulos. Imprime ``MERGED n=<n>``.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from terrafm_temporal.data.reference_blind import blind_kml, check_blind, merge_blind, read_blind
from terrafm_temporal.utils import load_config, repo_path

YEARS = list(range(2017, 2026))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--step", choices=["kml", "check", "merge"], required=True)
    args = ap.parse_args(argv)
    paths = load_config(args.config)["paths"]
    blind = read_blind(repo_path(paths["gold_blind"]))

    if args.step == "kml":
        out = repo_path(paths["gold_kml"])
        out.write_text(blind_kml(blind), encoding="utf-8")
        print(f"WROTE {out} n={len(blind)}", flush=True)
        return 0

    gold_path = repo_path(paths["gold"])
    gold = pd.read_csv(gold_path, keep_default_na=True)
    gold["obs"] = gold["obs"].fillna("")
    mapping = pd.read_csv(repo_path(paths["gold_blind_map"]), encoding="utf-8-sig")
    r = check_blind(blind, mapping, gold, YEARS)
    for e in r["errors"]:
        print(f"ERROR {e}", flush=True)
    if args.step == "check":
        print(f"CHECK complete={r['n_complete']}/{r['n_total']} errors={len(r['errors'])}", flush=True)
        return 1 if r["errors"] else 0

    try:
        out = merge_blind(blind, mapping, gold, YEARS)
    except ValueError as e:
        print(f"ERROR {e}", flush=True)
        return 1
    tmp = gold_path.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, gold_path)
    print(f"MERGED n={len(out)} into {gold_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
