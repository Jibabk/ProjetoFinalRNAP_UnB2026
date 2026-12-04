"""Baixa o BDC S2-16D-2 para um cubo Zarr por recorte, de forma retomável (PLANO §3.2).

Uma data é lida uma vez sobre a caixa da união dos recortes que ainda não a têm, e a fatia
de cada recorte pendente é gravada no seu cubo. Rodar de novo pula o que já está feito.
Saída por linha: ``DATE``, ``SKIP`` e, no fim, ``DONE``. Um COG do BDC sem georreferência herda a
do irmão do mesmo item (ver ``bdc.read_mosaic``) e deixa uma linha ``WARN nogeo <data> <href>``.
DN negativo entre ``bdc.neg_dn_clip_min`` e -1 vira 1 e deixa ``WARN neg <data> <banda> n=<n> min=<v>``.
As 15 camadas de uma data (12 bandas e 3 auxiliares) são lidas em paralelo, com ``bdc.read_workers``
conexões: o servidor do BDC limita a vazão por conexão. O processamento e a gravação seguem em série.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds

from terrafm_temporal.data.app import load_extrema
from terrafm_temporal.data.bdc import (
    clip_small_negative_dn,
    create_cube,
    doy_from_provenance,
    group_by_date,
    read_mosaic,
    search_items,
    to_dn_uint16,
    valid_mask,
    write_date,
)
from terrafm_temporal.data.tiling import Grid, Recorte
from terrafm_temporal.utils import load_config, repo_path

_AUX_READ = ("SCL", "CLEAROB", "PROVENANCE")  # o TOTALOB não é lido
_PROVENANCE_NODATA = -1


def default_cube_dir(aoi: str, data_cfg: dict) -> Path:
    """Pasta dos cubos: o mini e Extrema nunca dividem uma pasta (as datas do eixo diferem)."""
    key = "cube_mini" if aoi == "mini" else "cube"
    return repo_path(data_cfg["paths"][key])


def select_recortes(aoi: str, data_cfg: dict, aoi_cfg: dict, grid: Grid) -> tuple[list[Recorte], str, str]:
    """Recortes do AOI e o período padrão (``AAAA-MM-DD``, ``AAAA-MM-DD``)."""
    if aoi == "mini":
        m = aoi_cfg["mini"]
        (x,), (y,) = transform("EPSG:4326", grid.crs, [m["center_lon"]], [m["center_lat"]])
        recortes = [grid.recorte_at(x, y)]
        y0 = y1 = int(m["year"])
    else:
        geom = load_extrema(data_cfg, aoi_cfg).geometry.union_all()
        recortes = grid.recortes_intersecting(geom)
        y0, y1 = (int(v) for v in aoi_cfg["extrema"]["years"])
    return recortes, f"{y0}-01-01", f"{y1}-12-31"


def _union_bounds(recortes: list[Recorte]) -> tuple[float, float, float, float]:
    b = np.array([r.bounds for r in recortes])
    return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())


def _sibling_hrefs(tiles: dict, layers: list[str]) -> dict[str, list[str]]:
    """``href -> hrefs das outras camadas do mesmo item``, na ordem de ``layers`` (bandas e depois auxiliares).

    Serve de fallback de georreferência para um COG sem CRS (ver ``bdc.read_mosaic``).
    """
    out = {}
    for item in tiles.values():
        names = [n for n in layers if n in item.assets]
        for n in names:
            out[item.assets[n].href] = [item.assets[m].href for m in names if m != n]
    return out


def download(recortes: list[Recorte], by_date: dict, cube_dir: Path, data_cfg: dict, grid: Grid) -> int:
    """Baixa as datas de ``by_date`` ({data: {tile: Item}}) nos cubos de ``cube_dir``; devolve o nº de datas."""
    bdc = data_cfg["bdc"]
    invalid_scl = bdc["invalid_scl"]
    if 0 not in invalid_scl:
        raise ValueError("invalid_scl must contain 0: it is the fill for pixels no tile covers")
    dates = sorted(by_date)
    cube_dir = Path(cube_dir)
    cube_dir.mkdir(parents=True, exist_ok=True)
    cubes = {r.id: create_cube(cube_dir / f"{r.id}.zarr", dates, grid.size_px) for r in recortes}
    res = grid.res
    gdal_env = bdc["gdal_env"]

    with ThreadPoolExecutor(max_workers=int(bdc["read_workers"])) as pool:
        for t, day in enumerate(dates):
            pending = [r for r in recortes if not cubes[r.id]["done"][t]]
            if not pending:
                print(f"SKIP {day.isoformat()}", flush=True)
                continue
            t0 = time.monotonic()
            tiles = by_date[day]
            xmin, ymin, xmax, ymax = _union_bounds(pending)
            siblings = _sibling_hrefs(tiles, bdc["bands"] + bdc["aux"])

            def warn_nogeo(href: str, day=day) -> None:
                print(f"WARN nogeo {day.isoformat()} {href}", flush=True)

            def read(name: str, fill: int) -> np.ndarray:
                hrefs = [tiles[k].assets[name].href for k in sorted(tiles)]
                with rasterio.Env(**gdal_env):  # o Env do rasterio vale só na thread que o abre
                    return read_mosaic(hrefs, (xmin, ymin, xmax, ymax), grid, fill,
                                       siblings=lambda h: siblings.get(h, ()), on_nogeo=warn_nogeo)

            # as 15 leituras em paralelo; um erro em qualquer uma sobe no .result() abaixo
            fills = {**{b: bdc["nodata"] for b in bdc["bands"]}, "SCL": 0, "CLEAROB": 0,
                     "PROVENANCE": _PROVENANCE_NODATA}
            futures = {name: pool.submit(read, name, fill) for name, fill in fills.items()}
            raw = {name: f.result() for name, f in futures.items()}

            # pixel que nenhum tile cobre: bandas 0 (nodata), CLEAROB 0, SCL 0 e PROVENANCE -1 => valid=False
            # read_mosaic pode devolver dtypes promovidos (int32, int16...); cada banda vira uint16 pelo valor.
            # DN negativo pequeno (>= neg_dn_clip_min) vira 1 antes do cast e de valid_mask; abaixo disso o cast falha.
            bands = []
            for b in bdc["bands"]:
                band, n_neg, min_neg = clip_small_negative_dn(raw[b], bdc["neg_dn_clip_min"])
                if n_neg:
                    print(f"WARN neg {day.isoformat()} {b} n={n_neg} min={min_neg}", flush=True)
                bands.append(to_dn_uint16(band))
            bands = np.stack(bands)
            scl, clearob = raw["SCL"], raw["CLEAROB"]
            doy = doy_from_provenance(raw["PROVENANCE"])
            valid = valid_mask(bands, scl, clearob, invalid_scl)

            for r in pending:
                c0 = round((r.bounds[0] - xmin) / res)
                r0 = round((ymax - r.bounds[3]) / res)
                s = slice(r0, r0 + grid.size_px), slice(c0, c0 + grid.size_px)
                write_date(cubes[r.id], t, bands[(slice(None), *s)], valid[s], doy[s])
            print(f"DATE {day.isoformat()} recortes={len(pending)} s={time.monotonic() - t0:.1f}", flush=True)
    return len(dates)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--aoi-config", default="configs/aoi.yaml")
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    ap.add_argument("--start", help="AAAA-MM-DD; substitui o início do período")
    ap.add_argument("--end", help="AAAA-MM-DD; substitui o fim do período")
    ap.add_argument("--cube-dir", help="padrão: paths.cube_mini (mini) ou paths.cube (extrema)")
    args = ap.parse_args(argv)

    data_cfg, aoi_cfg = load_config(args.config), load_config(args.aoi_config)
    grid = Grid.from_config(data_cfg)
    recortes, start, end = select_recortes(args.aoi, data_cfg, aoi_cfg, grid)
    start, end = args.start or start, args.end or end
    cube_dir = Path(args.cube_dir) if args.cube_dir else default_cube_dir(args.aoi, data_cfg)

    bbox = transform_bounds(grid.crs, "EPSG:4326", *_union_bounds(recortes), densify_pts=21)
    items = search_items(data_cfg["bdc"], bbox, start, end)
    by_date = group_by_date(items)
    print(f"AOI={args.aoi} recortes={len(recortes)} period={start}/{end} items={len(items)} dates={len(by_date)}",
          flush=True)
    n = download(recortes, by_date, cube_dir, data_cfg, grid)
    print(f"DONE n_dates={n} n_recortes={len(recortes)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
