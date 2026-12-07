"""Fichas RGB anuais (2017–2025) dos pontos cegos de referência, para apoiar a interpretação (PLANO §3.4).

Lê ``paths.gold_blind`` e o armazém ``paths.annual``; grava ``<paths.gold_chips>/<id>.png`` e ``index.html``.
Por ponto, uma linha de cor verdadeira e uma de falsa cor infravermelha, janela de ``--half`` px de cada lado
(10 m/px), com o pixel do ponto marcado. Sem rótulo do MapBiomas nem do modelo.
Saída: ``CHIP <id> recorte=<rid>`` ou ``SKIP <id> <motivo>`` por ponto e ``DONE n=<n>``.
"""
from __future__ import annotations

import argparse
import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import zarr  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from terrafm_temporal.data.reference_blind import read_blind  # noqa: E402
from terrafm_temporal.data.reference_chips import FALSE_COLOR, TRUE_COLOR, chip_window, composites  # noqa: E402
from terrafm_temporal.data.tiling import Grid  # noqa: E402
from terrafm_temporal.evaluate import point_pixels  # noqa: E402
from terrafm_temporal.utils import load_config, repo_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--ids", nargs="+", required=True, help="ids cegos (ex.: B001 B002)")
    ap.add_argument("--half", type=int, default=32)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    paths = cfg["paths"]
    blind = read_blind(repo_path(paths["gold_blind"]))
    blind = blind[blind["id"].isin(args.ids)].reset_index(drop=True)
    rec = pd.read_csv(repo_path(paths["splits"]))
    pts = point_pixels(blind, Grid.from_config(cfg), rec)
    out_dir = repo_path(paths["gold_chips"])
    out_dir.mkdir(parents=True, exist_ok=True)

    done = []
    for _, p in pts.iterrows():
        if not p["recorte_id"]:
            print(f"SKIP {p['id']} outside recortes", flush=True)
            continue
        apath = repo_path(paths["annual"]) / f"{p['recorte_id']}.zarr"
        if not apath.exists():
            print(f"SKIP {p['id']} no annual store {apath.name}", flush=True)
            continue
        g = zarr.open_group(str(apath), mode="r")
        years = [int(y) for y in g["year"][:]]
        feat = g["feat"]
        r0, r1, c0, c1 = chip_window(int(p["row"]), int(p["col"]), args.half, feat.shape[-1])
        win = feat[:, :, r0:r1, c0:c1]
        rows = [("cor verdadeira", composites(win, TRUE_COLOR)), ("falsa cor IR", composites(win, FALSE_COLOR))]
        fig, axes = plt.subplots(2, len(years), figsize=(1.9 * len(years), 4.4))
        for i, (label, imgs) in enumerate(rows):
            for k, y in enumerate(years):
                ax = axes[i, k]
                ax.imshow(imgs[k], interpolation="nearest")
                ax.add_patch(Rectangle((int(p["col"]) - c0 - 1.5, int(p["row"]) - r0 - 1.5), 3, 3,
                                       fill=False, edgecolor="yellow", linewidth=1.2))
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(str(y), fontsize=10)
            axes[i, 0].set_ylabel(label, fontsize=9)
        fig.suptitle(f"{p['id']}  ({p['lat']:.6f}, {p['lon']:.6f})  janela {r1 - r0}x{c1 - c0} px de 10 m", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{p['id']}.png", dpi=110)
        plt.close(fig)
        done.append(p)
        print(f"CHIP {p['id']} recorte={p['recorte_id']}", flush=True)

    items = "".join(
        f"<h2>{html.escape(p['id'])}</h2><p>lat {p['lat']:.6f}, lon {p['lon']:.6f}</p>"
        f"<img src='{html.escape(p['id'])}.png' style='max-width:100%'>" for p in done)
    (out_dir / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Fichas dos pontos cegos</title>"
        "<p>Mediana anual do BDC (S2-16D-2). Quadrado amarelo: pixel do ponto (3x3 px ao redor). "
        "Mesmo realce em todos os anos de cada ponto.</p>" + items, encoding="utf-8")
    print(f"DONE n={len(done)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
