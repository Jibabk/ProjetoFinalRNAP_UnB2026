"""Camadas de APP (PLANO §3.5): limite de Extrema (IBGE), sub-bacia das Posses (MDE) e zona de teste."""
from __future__ import annotations

import re
import shutil
import tempfile
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
from geopandas import GeoDataFrame
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.warp import reproject, transform, transform_bounds
from rasterio.windows import Window
from shapely import get_parts, make_valid
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union

from terrafm_temporal.data.tiling import Grid, to_grid_crs
from terrafm_temporal.data.watershed import (
    d8_flow_dir,
    flow_accumulation,
    priority_flood_fill,
    snap_pour_point,
    upstream_mask,
)
from terrafm_temporal.utils import repo_path

_CHUNK = 1024 * 1024  # 1 MiB
_APP_NAME = re.compile(r"^APPS?(_|\.|$)", re.IGNORECASE)  # APP.shp, APPS.shp, APP_TOPO.shp; não APPROVED.shp
_APP_LAYER_LONG = "AREA DE PRESERVACAO PERMANENTE"  # nome por extenso da camada, sem acento
_SHP_SIDECARS = {".shp", ".shx", ".dbf", ".prj", ".cpg"}
_SICAR_CRS = "EPSG:4674"  # SIRGAS 2000, o CRS do SICAR; vale se o .prj não existir
_DEM_PAD_DEG = 0.02  # folga na leitura do MDE: a caixa reprojetada ultrapassa a janela nos cantos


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


def _read_dem_30m(data_cfg: dict, grid: Grid, bbox_deg: tuple[float, float, float, float]):
    """Janela do MDE reprojetada para o CRS da grade em ``dem.res`` m (bilinear); devolve (array, transform).

    O COG é lido só na janela (``bbox_deg`` mais ``dem.margin_deg``), dentro de ``rasterio.Env``.
    """
    dem = data_cfg["dem"]
    res = float(dem["res"])
    m = float(dem["margin_deg"])
    west, south, east, north = bbox_deg[0] - m, bbox_deg[1] - m, bbox_deg[2] + m, bbox_deg[3] + m
    with rasterio.Env(**data_cfg["bdc"]["gdal_env"]), rasterio.open(dem["url"]) as src:
        p = _DEM_PAD_DEG
        t = src.transform  # COG do Copernicus: norte para cima, sem rotação
        c0 = max(int(np.floor((west - p - t.c) / t.a)), 0)
        c1 = min(int(np.ceil((east + p - t.c) / t.a)), src.width)
        r0 = max(int(np.floor((north + p - t.f) / t.e)), 0)
        r1 = min(int(np.ceil((south - p - t.f) / t.e)), src.height)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        arr = src.read(1, window=win).astype(np.float32)
        src_transform, src_crs, src_nodata = t @ Affine.translation(c0, r0), src.crs, src.nodata

    x0, y0, x1, y1 = transform_bounds("EPSG:4326", grid.crs, west, south, east, north, densify_pts=21)
    x0, y1 = np.floor(x0 / res) * res, np.ceil(y1 / res) * res
    width, height = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    dst_transform = Affine(res, 0, x0, 0, -res, y1)
    out = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        arr, out, src_transform=src_transform, src_crs=src_crs, src_nodata=src_nodata,
        dst_transform=dst_transform, dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.bilinear,
    )
    if np.isnan(out).all():
        raise ValueError("DEM window has no valid pixels")
    out[np.isnan(out)] = np.nanmax(out)  # cantos sem dado ficam como paredes, longe do exutório
    return out, dst_transform


def _mask_polygon(mask: np.ndarray, transform: Affine):
    """Poligoniza a máscara e devolve a maior componente (polígono ou multipolígono válido).

    A máscara vem do fluxo D8, então a poligonização usa conectividade 8: célula ligada só pela diagonal
    continua na bacia. O anel que se toca num vértice é inválido; ``make_valid`` o separa em partes
    que se encontram no ponto, sem perder área.
    """
    polys = [
        make_valid(shape(g))
        for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=8)
        if v == 1
    ]
    return max(polys, key=lambda g: g.area)


def load_posses(data_cfg: dict, aoi_cfg: dict, grid: Grid) -> GeoDataFrame:
    """Sub-bacia das Posses, delimitada pelo MDE, no CRS da grade (uma linha, coluna ``area_ha``).

    Lê a janela ``ref_bbox`` + ``dem.margin_deg`` do MDE, reprojeta para a grade a ``dem.res`` m,
    roda preenchimento, D8 e acumulação, ajusta o exutório do aluno (``outlet_lon``/``outlet_lat``)
    à célula de maior acumulação em ``snap_radius_m`` e poligoniza o maior polígono a montante.
    """
    p = aoi_cfg["posses"]
    if p["outlet_lon"] is None or p["outlet_lat"] is None:
        raise ValueError("posses outlet not set (P4)")
    res = float(data_cfg["dem"]["res"])

    z, tr = _read_dem_30m(data_cfg, grid, tuple(p["ref_bbox"]))
    dirs = d8_flow_dir(priority_flood_fill(z), res, res)
    acc = flow_accumulation(dirs)

    (x,), (y,) = transform("EPSG:4326", grid.crs, [p["outlet_lon"]], [p["outlet_lat"]])
    col, row = ~tr @ (x, y)
    row, col = int(np.floor(row)), int(np.floor(col))
    if not (0 <= row < z.shape[0] and 0 <= col < z.shape[1]):
        raise ValueError("posses outlet falls outside the DEM window")
    outlet = snap_pour_point(acc, (row, col), int(round(float(p["snap_radius_m"]) / res)))
    mask = upstream_mask(dirs, outlet)

    geom = _mask_polygon(mask, tr)
    return GeoDataFrame({"area_ha": [geom.area / 1e4]}, geometry=[geom], crs=grid.crs)


def test_zone(posses: GeoDataFrame, buffer_m: float) -> GeoDataFrame:
    """Zona de teste: a sub-bacia das Posses mais ``buffer_m`` metros (PLANO §3.3), no mesmo CRS."""
    return GeoDataFrame(geometry=[posses.geometry.union_all().buffer(buffer_m)], crs=posses.crs)


def _fold(text: str) -> str:
    """Texto sem acentos e em maiúsculas, para comparar nomes de camada e de tema."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).upper()


def _is_app_layer(layer: str) -> bool:
    """Camada de APP pelo nome: ``APP``/``APPS``/``APP_*`` ou 'Área de Preservação Permanente'."""
    return bool(_APP_NAME.match(layer)) or _fold(layer) == _APP_LAYER_LONG


def _gpkg_app_layers(gpkg: Path) -> list[tuple[Path, str | None]]:
    """Camadas de APP de um GPKG. Camadas sem geometria (ex.: DICIONARIO) são ignoradas.

    Se o nome do arquivo casa com a regex de APP (ex.: ``APP.gpkg``), vale toda camada com geometria.
    """
    by_file = bool(_APP_NAME.match(gpkg.name))
    return [(gpkg, name) for name, geom in pyogrio.list_layers(gpkg) if geom is not None and (by_file or _is_app_layer(name))]


def _app_sources(src: Path, workdir: Path) -> list[tuple[Path, str | None]]:
    """Acha as fontes de APP em ``src`` (pasta, ``.shp``, ``.gpkg`` ou zip), entrando em zips aninhados.

    Devolve pares ``(arquivo, camada)``; a camada é ``None`` nos shapefiles. Dos zips só se extraem
    os arquivos do shapefile de APP, os GPKG (o nome da camada só se conhece abrindo o arquivo)
    e os zips internos, com o nome base, para uma subpasta nova de ``workdir``.
    Os demais, como AREA_IMOVEL, não são tocados.
    """
    found: list[tuple[Path, str | None]] = []
    if src.is_dir():
        for f in sorted(src.rglob("*")):
            if f.is_file():
                found += _app_sources(f, workdir)
    elif src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            dirs: dict[str, Path] = {}
            for info in z.infolist():
                if info.is_dir():
                    continue
                member = Path(info.filename)
                ext = member.suffix.lower()
                if ext in (".zip", ".gpkg"):
                    inner = workdir / f"zip{len(list(workdir.iterdir()))}"
                    inner.mkdir()
                    target = inner / member.name  # só o nome base: evita caminhos com ".."
                    with z.open(info) as fi, open(target, "wb") as fo:
                        shutil.copyfileobj(fi, fo)
                    found += _app_sources(target, workdir)
                elif ext in _SHP_SIDECARS and _APP_NAME.match(member.name):
                    d = dirs.setdefault(str(member.parent), workdir / f"shp{len(list(workdir.iterdir()))}")
                    d.mkdir(exist_ok=True)
                    with z.open(info) as fi, open(d / member.name, "wb") as fo:
                        shutil.copyfileobj(fi, fo)
                    if ext == ".shp":
                        found.append((d / member.name, None))
    elif src.suffix.lower() == ".shp" and _APP_NAME.match(src.name):
        found.append((src, None))
    elif src.suffix.lower() == ".gpkg":
        found += _gpkg_app_layers(src)
    return found


def _filter_tema(g: GeoDataFrame, field: str, contains: str, origin: str) -> GeoDataFrame:
    """Mantém as feições cujo campo ``field`` contém ``contains`` (sem acento nem maiúsculas)."""
    if field not in g.columns:
        raise ValueError(f"APP layer {origin} has no theme field {field!r} (columns: {list(g.columns)})")
    key = _fold(contains)
    keep = g[field].map(lambda v: isinstance(v, str) and key in _fold(v))
    return g[keep.astype(bool)]


def _polygon_parts(geoms) -> list[Polygon]:
    """Repara as geometrias e devolve só as partes poligonais não vazias.

    O SICAR traz multipolígonos inválidos com partes degeneradas (anel de 4 vértices iguais). O
    ``make_valid`` padrão (linework) as transforma em ponto e levanta 'Overlay input is
    mixed-dimension'. Com ``method='structure'`` o reparo não falha e preserva a área; pontos e
    linhas que sobram (área zero) são descartados, para que a dissolução e o recorte só vejam polígonos.
    """
    fixed = make_valid(np.asarray(list(geoms), dtype=object), method="structure")
    return [p for p in get_parts(fixed) if isinstance(p, Polygon) and not p.is_empty]


def load_sicar_app(
    sicar_dir: Path,
    extrema: GeoDataFrame,
    tema_field: str | None = None,
    tema_contains: str | None = None,
) -> GeoDataFrame:
    r"""APP do pacote SICAR, no CRS de ``extrema``, recortada ao município e dissolvida (uma linha, ``area_ha``).

    Procura, em ``sicar_dir`` e dentro de zips aninhados, shapefiles cujo nome casa com
    ``^APPS?(_|\.|$)`` (sem diferenciar maiúsculas) e camadas de GPKG com esse nome (ou chamadas
    'Área de Preservação Permanente'); camadas sem geometria são ignoradas. Vale o CRS declarado
    no arquivo; sem CRS, o SIRGAS 2000.

    Se ``tema_field`` e ``tema_contains`` são dados, entram só as feições cujo campo ``tema_field``
    contém ``tema_contains``, comparando sem acentos nem maiúsculas. Campo ausente ou nenhuma
    feição aprovada levanta ``ValueError``. Sem os dois, nenhuma feição é descartada.
    """
    sicar_dir = Path(sicar_dir)
    filtering = tema_field is not None and tema_contains is not None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sources = _app_sources(sicar_dir, Path(tmp)) if sicar_dir.exists() else []
        if not sources:
            raise FileNotFoundError(f"no APP layer in SICAR package {sicar_dir}")
        layers = []
        for path, layer in sources:
            g = gpd.read_file(path, layer=layer) if layer is not None else gpd.read_file(path)
            if filtering:
                g = _filter_tema(g, tema_field, tema_contains, f"{path.name}:{layer}" if layer else path.name)
            layers.append(g.set_crs(_SICAR_CRS) if g.crs is None else g)
    if filtering and sum(len(g) for g in layers) == 0:
        raise ValueError(
            f"no feature in APP layer(s) of {sicar_dir} has {tema_field} containing {tema_contains!r}"
        )
    geoms = []
    for g in layers:
        geoms += _polygon_parts(g.to_crs(extrema.crs).geometry.values)

    clip = unary_union(_polygon_parts([extrema.geometry.union_all()]))
    merged = unary_union(geoms).intersection(clip)  # união de polígonos válidos: sempre válida
    polys = _polygon_parts([merged])
    if not polys:
        raise ValueError(f"APP layer has no area inside Extrema ({len(sources)} source layer(s) in {sicar_dir})")
    geom = MultiPolygon(_polygon_parts([unary_union(polys)]))
    return GeoDataFrame({"area_ha": [geom.area / 1e4]}, geometry=[geom], crs=extrema.crs)


def load_sicar_app_units(
    sicar_dir: Path,
    clip: GeoDataFrame,
    tema_field: str | None = None,
    tema_contains: str | None = None,
    id_field: str = "cod_imovel",
) -> GeoDataFrame:
    """Unidades de APP por imóvel do CAR, recortadas a ``clip`` e no CRS de ``clip`` (F5, PLANO §4.3).

    Usa as mesmas fontes e o mesmo filtro de tema de ``load_sicar_app``. As feições são reparadas
    por ``_polygon_parts``, unidas por ``id_field`` e recortadas à união de ``clip``. Devolve uma linha
    por imóvel, com ``cod_imovel``, ``area_ha`` e ``geometry``; unidade vazia após o recorte é descartada.
    Duas unidades podem se sobrepor (imóveis do CAR se sobrepõem); a função não resolve isso.
    """
    sicar_dir = Path(sicar_dir)
    filtering = tema_field is not None and tema_contains is not None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sources = _app_sources(sicar_dir, Path(tmp)) if sicar_dir.exists() else []
        if not sources:
            raise FileNotFoundError(f"no APP layer in SICAR package {sicar_dir}")
        layers = []
        for path, layer in sources:
            g = gpd.read_file(path, layer=layer) if layer is not None else gpd.read_file(path)
            origin = f"{path.name}:{layer}" if layer else path.name
            if id_field not in g.columns:
                raise ValueError(f"APP layer {origin} has no id field {id_field!r} (columns: {list(g.columns)})")
            if filtering:
                g = _filter_tema(g, tema_field, tema_contains, origin)
            g = g.set_crs(_SICAR_CRS) if g.crs is None else g
            layers.append(g[[id_field, "geometry"]].to_crs(clip.crs))
    if filtering and sum(len(g) for g in layers) == 0:
        raise ValueError(
            f"no feature in APP layer(s) of {sicar_dir} has {tema_field} containing {tema_contains!r}"
        )

    region = unary_union(_polygon_parts([clip.geometry.union_all()]))
    by_id: dict[str, list[Polygon]] = {}
    for g in layers:
        for cod, geom in zip(g[id_field], g.geometry.values):
            if cod is None or cod != cod:  # imóvel sem código não vira unidade
                continue
            by_id.setdefault(str(cod), []).extend(_polygon_parts([geom]))
    rows = []
    for cod in sorted(by_id):
        polys = _polygon_parts([unary_union(by_id[cod]).intersection(region)])
        if polys:
            geom = MultiPolygon(_polygon_parts([unary_union(polys)]))
            rows.append((cod, geom.area / 1e4, geom))
    return GeoDataFrame(
        {"cod_imovel": [r[0] for r in rows], "area_ha": [r[1] for r in rows]},
        geometry=[r[2] for r in rows], crs=clip.crs,
    )
