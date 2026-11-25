"""Camadas de APP (PLANO §3.5). Nesta etapa: só o limite municipal de Extrema (IBGE)."""
from __future__ import annotations

import urllib.request

import geopandas as gpd
from geopandas import GeoDataFrame

from terrafm_temporal.data.tiling import Grid, to_grid_crs
from terrafm_temporal.utils import repo_path

_CHUNK = 1024 * 1024  # 1 MiB


def load_extrema(data_cfg: dict, aoi_cfg: dict) -> GeoDataFrame:
    """Limite de Extrema (IBGE) no CRS da grade BDC_SM_V2.

    O GeoJSON do IBGE (EPSG:4326) é guardado em ``<raw>/limites/extrema_ibge.geojson``.
    Se o arquivo já existe, a função não acessa a rede. A verificação TLS fica ligada.
    """
    url = data_cfg["ibge"]["extrema_url"]
    code = str(aoi_cfg["extrema"]["ibge_code"])
    if code not in url:
        raise ValueError(f"ibge_code {code} not found in ibge.extrema_url: {url}")

    cache = repo_path(data_cfg["paths"]["raw"]) / "limites" / "extrema_ibge.geojson"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_name(cache.name + ".part")
        with urllib.request.urlopen(url) as resp, open(part, "wb") as f:
            while chunk := resp.read(_CHUNK):
                f.write(chunk)
        part.replace(cache)

    gdf = gpd.read_file(cache)
    if gdf.crs is None:  # o IBGE devolve EPSG:4326 sem declarar o CRS
        gdf = gdf.set_crs("EPSG:4326")
    return to_grid_crs(gdf, Grid.from_config(data_cfg))
