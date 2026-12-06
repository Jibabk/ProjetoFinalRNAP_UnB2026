"""Figuras do artigo (F5, PLANO §5 e Interpretações da F5): mapas, início, indicador de APP e trajetórias.

Modelo das figuras: ``analysis.figure_run`` (P, semente 2026, escolhido sem olhar métrica do test). A pasta só é lida.
``--app-report <pasta>`` é a saída de ``08_app_report.py``; dela vem ``units_<nome da rodada>.csv`` (F_j por imóvel).
Grava, em ``paths.figures`` (PNG, 300 dpi), e imprime ``FIG <arquivo>`` por figura e ``DONE``:

1. ``fig_maps_<ano>.png`` (``analysis.figure_years``): floresta de P e do MapBiomas, lado a lado, no mosaico dos recortes
   de ``test`` com o contorno das Posses;
2. ``fig_onset.png``: ano de início de P (k = 2, o ``onset`` gravado em ``pred_test/``);
3. ``fig_app_indicator.png``: F_j de P por imóvel (coroplético), com os alertas de λ = 0,7 marcados;
4. ``fig_trajectories.png``: ``trajectories.n`` pixels de APP do test com início de P entre 2018 e 2024, sorteados com
   ``trajectories.seed``; cada painel traz o NDVI anual (``data/annual``, canal 12), o ``yhat`` de P e o rótulo do MapBiomas.

Nenhum valor do test alimenta uma escolha: o sorteio depende só da semente e do conjunto de pixels candidatos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # backend sem janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from terrafm_temporal.app_report import unit_pixels
from terrafm_temporal.data.mapbiomas import forest_target
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.models.baselines import INDEX_CHANNEL
from terrafm_temporal.utils import load_config, repo_path

DPI = 300
ALERT_LAMBDA = 0.7
ONSET_FIRST, ONSET_LAST = 2018, 2024
# 0 = não floresta, 1 = floresta, 2 = sem rótulo (MapBiomas nodata)
FOREST_CMAP = ListedColormap(["#e8e3d0", "#2e7d32", "#b0b0b0"])
FOREST_LEGEND = [Patch(color="#2e7d32", label="floresta"), Patch(color="#e8e3d0", label="não floresta"),
                 Patch(color="#b0b0b0", label="sem rótulo")]


def _group(path: Path):
    return zarr.open_group(str(path), mode="r")


def _year_idx(years, year: int) -> int:
    years = [int(y) for y in years]
    if year not in years:
        raise ValueError(f"year {year} not in {years}")
    return years.index(year)


class Mosaic:
    """Mosaico dos recortes de test: posição de cada recorte numa matriz única e a extensão em coordenadas da grade."""

    def __init__(self, grid: Grid, test: pd.DataFrame):
        self.s = grid.size_px
        self.rows, self.cols = test["row"].astype(int).to_numpy(), test["col"].astype(int).to_numpy()
        self.ids = list(test["recorte_id"])
        self.r0, self.c0 = int(self.rows.min()), int(self.cols.min())
        self.shape = ((int(self.rows.max()) - self.r0 + 1) * self.s, (int(self.cols.max()) - self.c0 + 1) * self.s)
        side = self.s * grid.res
        self.extent = (grid.origin_x + self.c0 * side, grid.origin_x + (int(self.cols.max()) + 1) * side,
                       grid.origin_y - (int(self.rows.max()) + 1) * side, grid.origin_y - self.r0 * side)

    def build(self, fn, fill=np.nan) -> np.ndarray:
        """Monta a matriz chamando ``fn(recorte_id) -> [S,S]`` em cada recorte; fora dos recortes fica ``fill``."""
        out = np.full(self.shape, fill, dtype=np.float32)
        for rid, r, c in zip(self.ids, self.rows, self.cols):
            i, j = (int(r) - self.r0) * self.s, (int(c) - self.c0) * self.s
            out[i:i + self.s, j:j + self.s] = fn(rid)
        return out


def _outline(ax, posses):
    posses.boundary.plot(ax=ax, color="black", linewidth=0.8)


def _style(ax, mos: Mosaic, title: str):
    ax.set_xlim(mos.extent[0], mos.extent[1])
    ax.set_ylim(mos.extent[2], mos.extent[3])
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")


def _forest_class(yhat: np.ndarray | None, forest: np.ndarray | None) -> np.ndarray:
    """Classe de cor: 1 floresta, 0 não floresta, 2 sem rótulo (só do MapBiomas)."""
    if yhat is not None:
        return yhat.astype(np.float32)
    return np.where(forest == -1, 2, forest).astype(np.float32)


def fig_maps(year: int, mos: Mosaic, posses, run: Path, labels: Path, out: Path) -> None:
    def p_fn(rid):
        g = _group(run / "pred_test" / f"{rid}.zarr")
        return _forest_class(np.asarray(g["yhat"][_year_idx(g["year"][:], year)]), None)

    def mb_fn(rid):
        g = _group(labels / f"{rid}.zarr")
        return _forest_class(None, forest_target(np.asarray(g["mb_class"][_year_idx(g["year"][:], year)])))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, fn, title in zip(axes, (p_fn, mb_fn), (f"P, {year}", f"MapBiomas, {year}")):
        arr = np.ma.masked_invalid(mos.build(fn))
        ax.imshow(arr, cmap=FOREST_CMAP, vmin=0, vmax=2, interpolation="nearest", extent=mos.extent)
        _outline(ax, posses)
        _style(ax, mos, title)
    fig.legend(handles=FOREST_LEGEND + [Patch(fill=False, edgecolor="black", label="Posses")], loc="lower center",
               ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_onset(mos: Mosaic, posses, run: Path, out: Path) -> None:
    years = list(range(ONSET_FIRST, ONSET_LAST + 1))
    colors = list(plt.get_cmap("viridis")(np.linspace(0, 1, len(years))))
    cmap = ListedColormap(["#e8e3d0"] + colors)  # 0 = sem início
    norm = BoundaryNorm(np.arange(-0.5, len(years) + 1.5), cmap.N)

    def fn(rid):
        o = np.asarray(_group(run / "pred_test" / f"{rid}.zarr")["onset"][:]).astype(np.int32)
        return np.where((o >= ONSET_FIRST) & (o <= ONSET_LAST), o - ONSET_FIRST + 1, 0)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(np.ma.masked_invalid(mos.build(fn)), cmap=cmap, norm=norm, interpolation="nearest", extent=mos.extent)
    _outline(ax, posses)
    _style(ax, mos, "Ano de início da regeneração, P (k = 2)")
    fig.legend(handles=[Patch(color="#e8e3d0", label="sem início")] +
               [Patch(color=c, label=str(y)) for c, y in zip(colors, years)], loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_app_indicator(units: gpd.GeoDataFrame, table: pd.DataFrame, posses, min_px: int, out: Path) -> None:
    df = units.assign(cod_imovel=units["cod_imovel"].astype(str)).merge(table, on="cod_imovel", how="left")
    ok = (df["n_px"].fillna(0) >= max(int(min_px), 1)) & df["f_model"].notna()
    fig, ax = plt.subplots(figsize=(8, 7))
    _outline(ax, posses)
    if (~ok).any():
        df[~ok].plot(ax=ax, color="#dddddd", edgecolor="#888888", linewidth=0.3)
    d = df[ok]
    d.plot(ax=ax, column="f_model", cmap="RdYlGn", vmin=0, vmax=1, edgecolor="#555555", linewidth=0.3,
           legend=True, legend_kwds={"label": "F_j (fração de floresta, P)", "shrink": 0.7})
    alert = d[d["f_model"] < ALERT_LAMBDA]
    if len(alert):
        alert.boundary.plot(ax=ax, color="red", linewidth=1.6)
    ax.set_title(f"Fração de floresta por imóvel (APP), P; alerta: F_j < {ALERT_LAMBDA}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.legend(handles=[Patch(fill=False, edgecolor="red", label=f"alerta (λ = {ALERT_LAMBDA})"),
                       Patch(color="#dddddd", label="sem dados suficientes"),
                       Patch(fill=False, edgecolor="black", label="Posses")], loc="lower center",
              bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def draw_trajectory_pixels(pixels: dict, pred_dir: Path, n: int, seed: int) -> list[tuple[str, int, int]]:
    """Sorteia ``n`` pixels de APP com início de P (``onset``) entre 2018 e 2024.

    ``pixels`` vem de ``unit_pixels`` sobre os recortes de test. Os candidatos são os pixels de APP únicos,
    ordenados por (recorte, linha, coluna); o sorteio usa só ``seed`` (sem olhar métrica nem rótulo).
    """
    cand: set[tuple[str, int, int]] = set()
    onset_cache: dict[str, np.ndarray] = {}
    for entries in pixels.values():
        for rid, rows, cols in entries:
            if rid not in onset_cache:
                onset_cache[rid] = np.asarray(_group(Path(pred_dir) / f"{rid}.zarr")["onset"][:])
            o = onset_cache[rid][rows, cols]
            sel = (o >= ONSET_FIRST) & (o <= ONSET_LAST)
            cand.update((rid, int(r), int(c)) for r, c in zip(rows[sel], cols[sel]))
    cand_sorted = sorted(cand)
    if len(cand_sorted) < n:
        raise SystemExit(f"only {len(cand_sorted)} APP pixels with onset in {ONSET_FIRST}-{ONSET_LAST}, need {n}")
    idx = np.random.default_rng(seed).choice(len(cand_sorted), size=n, replace=False)
    return [cand_sorted[i] for i in idx]


def build_trajectories_figure(picks, run: Path, annual: Path, labels: Path):
    ch = INDEX_CHANNEL["ndvi"]
    ncols = 3
    nrows = -(-len(picks) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    twins = []
    for ax, (rid, r, c) in zip(axes.ravel(), picks):
        p = _group(run / "pred_test" / f"{rid}.zarr")
        years = [int(y) for y in p["year"][:]]
        yhat = np.asarray(p["yhat"][:, r, c]).astype(int)
        onset = int(p["onset"][r, c])
        lab = _group(labels / f"{rid}.zarr")
        mb = forest_target(np.asarray(lab["mb_class"][:, r, c]))
        mb_years = [int(y) for y in lab["year"][:]]
        an = _group(annual / f"{rid}.zarr")
        an_years = [int(y) for y in an["year"][:]]
        ndvi = np.asarray(an["feat"][:, ch, r, c]).astype(np.float32)
        ndvi = np.where(ndvi == 0, np.nan, ndvi)  # 0 = ano sem dado válido
        ax.plot(an_years, ndvi, color="tab:green", marker="o", ms=3, label="NDVI (mediana anual)")
        ax.set_ylabel("NDVI", fontsize=8)
        ax.set_xticks(years)
        ax.set_xticklabels([str(y)[2:] for y in years], fontsize=7)
        ax2 = ax.twinx()
        twins.append(ax2)
        ax2.step(years, yhat, where="mid", color="tab:blue", label="P (floresta)")
        mb_ok = mb != -1
        ax2.plot(np.asarray(mb_years)[mb_ok], mb[mb_ok] * 0.9 + 0.05, "s", color="tab:red", ms=4,
                 label="MapBiomas (floresta)")
        ax2.axvline(onset, color="gray", linestyle="--", linewidth=0.8)
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["não", "sim"], fontsize=7)
        ax.set_title(f"{rid} (linha {r}, coluna {c}); início {onset}", fontsize=8)
    h1, l1 = axes[0][0].get_legend_handles_labels()
    h2, l2 = twins[0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_trajectories(picks, run: Path, annual: Path, labels: Path, out: Path) -> None:
    fig = build_trajectories_figure(picks, run, annual, labels)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--analysis", default="configs/analysis.yaml")
    ap.add_argument("--app-report", required=True, help="pasta de saída do 08_app_report.py")
    args = ap.parse_args(argv)

    data_cfg, ana = load_config(args.config), load_config(args.analysis)
    run = repo_path(ana["figure_run"])
    if not (run / "pred_test").is_dir():
        raise SystemExit(f"no predictions to read: {run / 'pred_test'}")
    csv = repo_path(args.app_report) / f"units_{run.name}.csv"
    if not csv.is_file():
        raise SystemExit(f"app report has no {csv.name} for the figure run {run.name}: {csv}")
    table = pd.read_csv(csv, dtype={"cod_imovel": str})

    paths = data_cfg["paths"]
    labels, annual = repo_path(paths["labels"]), repo_path(paths["annual"])
    out_dir = repo_path(paths["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid.from_config(data_cfg)
    rec = pd.read_csv(repo_path(paths["splits"]))
    test = rec[rec["split"] == "test"]
    mos = Mosaic(grid, test)
    posses = gpd.read_file(repo_path(paths["vector"]) / "posses.gpkg").to_crs(grid.crs)
    units = gpd.read_file(repo_path(data_cfg["app"]["units_file"])).to_crs(grid.crs)

    def done(name: str):
        print(f"FIG {name}", flush=True)

    for year in ana["figure_years"]:
        name = f"fig_maps_{int(year)}.png"
        fig_maps(int(year), mos, posses, run, labels, out_dir / name)
        done(name)
    fig_onset(mos, posses, run, out_dir / "fig_onset.png")
    done("fig_onset.png")
    fig_app_indicator(units, table, posses, int(ana["min_px"]), out_dir / "fig_app_indicator.png")
    done("fig_app_indicator.png")
    tr = ana["trajectories"]
    picks = draw_trajectory_pixels(unit_pixels(units, grid, test), run / "pred_test", int(tr["n"]), int(tr["seed"]))
    fig_trajectories(picks, run, annual, labels, out_dir / "fig_trajectories.png")
    done("fig_trajectories.png")
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
