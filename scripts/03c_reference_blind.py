"""Apoio à interpretação cega dos pontos de referência (PLANO §3.4).

Passos (``--step``):
  - ``kml``: grava ``paths.gold_kml`` com um marcador por ponto cego, para o Google Earth Pro;
  - ``check``: confere ``paths.gold_blind`` e imprime ``CHECK complete=<n>/<total> errors=<e>`` e uma linha ``ERROR`` por problema;
  - ``merge``: com os pontos todos completos e sem erro, copia anos e ``fonte`` para ``paths.gold`` pelo
    ``paths.gold_blind_map``; recusa se ``paths.gold`` já tiver rótulos. Imprime ``MERGED n=<n>``.

Com ``--sample`` (amostra de 50, PLANO §3.4, 2026-12-07): lê ``paths.gold_sample_blind`` e só os ids cegos de
``paths.gold_sample``; ``check`` conta só a amostra; ``merge`` copia só a amostra para ``paths.gold_eval``, a partir
de ``paths.gold`` (que não muda), e recusa se ``paths.gold_eval`` já existir.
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
    ap.add_argument("--sample", action="store_true", help="só os pontos de paths.gold_sample (PLANO §3.4)")
    args = ap.parse_args(argv)
    paths = load_config(args.config)["paths"]
    blind = read_blind(repo_path(paths["gold_sample_blind" if args.sample else "gold_blind"]))
    ids = set(repo_path(paths["gold_sample"]).read_text(encoding="utf-8").split()) if args.sample else None

    if args.step == "kml":
        out = repo_path(paths["gold_kml"])
        out.write_text(blind_kml(blind), encoding="utf-8")
        print(f"WROTE {out} n={len(blind)}", flush=True)
        return 0

    gold_path = repo_path(paths["gold"])
    gold = pd.read_csv(gold_path, keep_default_na=True)
    gold["obs"] = gold["obs"].fillna("")
    mapping = pd.read_csv(repo_path(paths["gold_blind_map"]), encoding="utf-8-sig")
    r = check_blind(blind, mapping, gold, YEARS, ids)
    for e in r["errors"]:
        print(f"ERROR {e}", flush=True)
    if args.step == "check":
        print(f"CHECK complete={r['n_complete']}/{r['n_total']} errors={len(r['errors'])}", flush=True)
        return 1 if r["errors"] else 0

    out_path = repo_path(paths["gold_eval"]) if args.sample else gold_path
    if args.sample and out_path.exists():
        print(f"ERROR {out_path} already exists; refusing to overwrite", flush=True)
        return 1
    try:
        out = merge_blind(blind, mapping, gold, YEARS, ids)
    except ValueError as e:
        print(f"ERROR {e}", flush=True)
        return 1
    tmp = out_path.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"MERGED n={len(out)} into {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
