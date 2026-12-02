"""Extrai os tokens do TerraFM-B congelado para cada recorte do cubo, de forma retomável (PLANO §4.1).

O armazém de cada recorte tem o eixo de datas inteiro do cubo, mesmo com ``--dates``; rodar de novo
pula as datas já gravadas. Saída por linha: ``RECORTE <id> written=<n> s=<seg>``, ``SKIP <id>`` e,
no fim, ``DONE n_recortes=<n> n_dates=<m>`` (``m`` = número de datas pedidas).
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import torch
import zarr

from terrafm_temporal.data.tokens import create_token_store, extract_recorte
from terrafm_temporal.utils import load_config, repo_path

EMBED_DIM = 768
_EPOCH = dt.date(1970, 1, 1)


def load_encoder(model_cfg: dict, device: str) -> torch.nn.Module:
    """TerraFM-B congelado no ``device`` (importado aqui para os testes não carregarem pesos)."""
    from terrafm_temporal.encoders.terrafm_wrapper import TerraFMEncoder

    return TerraFMEncoder.from_config(model_cfg).to(device)


def _resolve_dates(cube_days: np.ndarray, dates: list[str] | None) -> list[int]:
    """Índices do eixo de datas; data fora do eixo levanta ``ValueError``."""
    if not dates:
        return list(range(len(cube_days)))
    pos = {int(d): i for i, d in enumerate(cube_days)}
    out = []
    for s in dates:
        day = (dt.date.fromisoformat(s) - _EPOCH).days
        if day not in pos:
            raise ValueError(f"date {s} is not in the cube date axis")
        out.append(pos[day])
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--model-config", default="configs/model/terrafm.yaml")
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    ap.add_argument("--dates", nargs="+", metavar="AAAA-MM-DD", help="padrão: todas as datas do cubo")
    ap.add_argument("--device", help="padrão: tokens.device")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tcfg = cfg["tokens"]
    device = args.device or tcfg["device"]
    suffix = "_mini" if args.aoi == "mini" else ""
    cube_dir = repo_path(cfg["paths"]["cube" + suffix])
    tok_dir = repo_path(cfg["paths"]["tokens" + suffix])
    cube_paths = sorted(cube_dir.glob("*.zarr"), key=lambda p: p.name)
    if not cube_paths:
        raise FileNotFoundError(f"no cubes in {cube_dir}")

    # valida as datas pedidas em todos os cubos antes de gravar qualquer coisa
    cubes = {p.stem: zarr.open_group(str(p), mode="r") for p in cube_paths}
    t_by_id = {rid: _resolve_dates(c["date"][:], args.dates) for rid, c in cubes.items()}
    n_dates = len(args.dates) if args.dates else next(iter(cubes.values()))["date"].shape[0]

    encoder = load_encoder(load_config(args.model_config), device)
    tok_dir.mkdir(parents=True, exist_ok=True)
    for rid, cube in cubes.items():
        t0 = time.monotonic()
        S = cube["x"].shape[-1]
        n_tokens = (S // tcfg["patch_px"]) ** 2
        store = create_token_store(tok_dir / f"{rid}.zarr", cube["date"][:], n_tokens, EMBED_DIM)
        n = extract_recorte(cube, store, encoder, t_by_id[rid], tcfg["batch_size"], device,
                            tcfg["patch_px"], tcfg["min_valid_frac"])
        if n == 0:
            print(f"SKIP {rid}", flush=True)
        else:
            print(f"RECORTE {rid} written={n} s={time.monotonic() - t0:.1f}", flush=True)
    print(f"DONE n_recortes={len(cubes)} n_dates={n_dates}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
