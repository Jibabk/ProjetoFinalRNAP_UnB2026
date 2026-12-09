"""Avaliação da F3: métricas por pixel contra o MapBiomas e contra os pontos de referência (PLANO §4.6).

O ``test`` só é lido aqui: o treino e a escolha de época usam apenas ``val``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import zarr
from pyproj import Transformer
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from terrafm_temporal.data.annual import years_of_days
from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.data.pixels import N_CH, N_STEPS, year_series
from terrafm_temporal.data.tiling import Grid
from terrafm_temporal.models.baselines import TempCNN
from terrafm_temporal.models.model import build_model
from terrafm_temporal.postprocess import onset_year, regeneration_age
from terrafm_temporal.utils import git_info, repo_path

EVAL_SPLITS = ("val", "test")
REF_YEAR = 2025  # idade = 2025 - início (PLANO §4.3)
KINDS = ("token", "pixel", "threshold", "ref")
ONSET_K = 2  # sequência mínima de anos de floresta que define o início


def pixel_metrics(pred, target) -> dict:
    """F1 da classe floresta e acurácia balanceada, sem os pixels de rótulo -1.

    ``pred`` e ``target`` têm a mesma forma (tensores ou arrays); ``pred`` vale 0/1.
    Devolve ``{"f1_forest", "bal_acc", "n"}``; sem pixels rotulados, métricas 0.0 e ``n`` 0.
    """
    p = pred.detach().cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)
    t = target.detach().cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
    keep = t != -1
    p, t = p[keep].astype(np.int8), t[keep].astype(np.int8)
    if t.size == 0:
        return {"f1_forest": 0.0, "bal_acc": 0.0, "n": 0}
    return {
        "f1_forest": float(f1_score(t, p, pos_label=1, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(t, p)),
        "n": int(t.size),
    }


# ---------------------------------------------------------------------------- predição

def _run_config(run_dir: Path) -> dict:
    return yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8"))


def _check_aoi(run_cfg: dict, aoi: str | None) -> str:
    """O ``aoi`` vem da configuração da rodada; um ``aoi`` explícito só pode confirmá-lo."""
    run_aoi = run_cfg["aoi"]
    if aoi is not None and aoi != run_aoi:
        raise ValueError(f"aoi {aoi!r} disagrees with the run's config.yaml (aoi={run_aoi!r})")
    return run_aoi


def _dataset(data_cfg: dict, split: str, aoi: str, annual: bool = False) -> TokenDataset:
    """No mini não há ``val``: como em ``train()``, ``val`` usa os recortes ``train`` do mini."""
    if split not in EVAL_SPLITS:
        raise ValueError(f"split must be one of {EVAL_SPLITS}, got {split!r}")
    return TokenDataset(data_cfg, "train" if (aoi == "mini" and split == "val") else split, aoi=aoi, annual=annual)


def _device(run_cfg: dict) -> torch.device:
    name = run_cfg.get("train", {}).get("device", "cuda")
    return torch.device("cpu" if name == "cuda" and not torch.cuda.is_available() else name)


def _write_pred(out_dir: Path, rid: str, yhat: np.ndarray, years: list[int]) -> None:
    """Formato único de predição de todas as famílias: ``yhat bool[Y,S,S]``, ``onset``, ``age`` e ``year``."""
    yhat = np.asarray(yhat, dtype=bool)
    onset = onset_year(yhat, years, k=ONSET_K)
    age = regeneration_age(onset, REF_YEAR)
    g = zarr.open_group(str(out_dir / f"{rid}.zarr"), mode="w")
    g.create_array("yhat", data=yhat)
    g.create_array("onset", data=onset)
    g.create_array("age", data=age)
    g.create_array("year", data=np.asarray(years, dtype=np.int16))


def _labels_years(ds: TokenDataset, i: int) -> tuple[np.ndarray, list[int]]:
    """Rótulo ``forest int8[Y,S,S]`` e os anos dele, os mesmos de ``forest_of``."""
    rid = ds.ids[i]
    date = zarr.open_group(str(ds.tokens_dir / f"{rid}.zarr"), mode="r")["date"][:]
    forest, years, _ = ds._forest_years(rid, date)
    return forest, [int(y) for y in years]


def _predict_token(run_dir: Path, run_cfg: dict, ds: TokenDataset, out_dir: Path) -> None:
    device = _device(run_cfg)
    model = build_model(run_cfg["model"]).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pth", map_location=device))
    model.eval()
    nw = int(run_cfg.get("train", {}).get("num_workers", 0))
    for batch in DataLoader(ds, batch_size=1, shuffle=False, num_workers=nw):
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        logits = model(batch)[0]  # fp32, como em evaluate_split: cabeça e decodificador rodam em float32
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite logits for {batch['recorte_id'][0]}")
        yhat = (logits > 0).cpu().numpy()
        _write_pred(out_dir, batch["recorte_id"][0], yhat, [int(y) for y in batch["years"][0].cpu()])


def _predict_pixel(run_dir: Path, run_cfg: dict, data_cfg: dict, ds: TokenDataset, aoi: str, out_dir: Path) -> None:
    """B2: série anual de cada pixel sobre o cubo inteiro, em float32 e sem autocast (R9)."""
    mc = run_cfg["model"]
    device = _device(run_cfg)
    model = TempCNN(hidden=int(mc["hidden"]), kernel=int(mc["kernel"]), fc=int(mc["fc"]),
                    dropout=float(mc["dropout"])).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pth", map_location=device))
    model.float().eval()
    chunk = int(mc["predict_chunk"])
    cube_dir = repo_path(data_cfg["paths"]["cube_mini" if aoi == "mini" else "cube"])
    for i, rid in enumerate(ds.ids):
        forest, years = _labels_years(ds, i)
        cube = zarr.open_group(str(cube_dir / f"{rid}.zarr"), mode="r")
        days = cube["date"][:]
        cube_years = sorted(int(y) for y in np.unique(years_of_days(days)))
        if cube_years != years:
            raise RuntimeError(f"{rid}: cube years {cube_years} differ from label years {years}")
        x, valid = cube["x"][:], cube["valid"][:]
        s = x.shape[-1]
        yhat = np.zeros((len(years), s, s), dtype=bool)
        for k, y in enumerate(years):
            ser = year_series(x, valid, days, [y])[0]  # [23,14,S,S]
            pairs = np.ascontiguousarray(ser.transpose(2, 3, 0, 1).reshape(s * s, N_STEPS, N_CH))
            logits = []
            for j in range(0, len(pairs), chunk):
                logits.append(model(torch.from_numpy(pairs[j:j + chunk].astype(np.float32)).to(device)).cpu())
            logits = torch.cat(logits)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite logits for {rid} year {y}")
            yhat[k] = (logits > 0).numpy().reshape(s, s)
        _write_pred(out_dir, rid, yhat, years)


def _predict_threshold(run_dir: Path, ds: TokenDataset, out_dir: Path) -> None:
    """B1: ``feat[:, canal] >= limiar`` em ``data/annual``, comparado em float64 como no ajuste."""
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    channel, threshold = int(params["channel"]), float(params["threshold"])
    for i, rid in enumerate(ds.ids):
        _, years = _labels_years(ds, i)
        a = zarr.open_group(str(ds.annual_dir / f"{rid}.zarr"), mode="r")
        ay = [int(y) for y in a["year"][:]]
        missing = [y for y in years if y not in ay]
        if missing:
            raise RuntimeError(f"{rid}: annual store lacks years {missing}")
        feat = a["feat"][:][[ay.index(y) for y in years]]  # [Y,14,S,S]
        _write_pred(out_dir, rid, feat[:, channel].astype(np.float64) >= threshold, years)


def _predict_ref(ds: TokenDataset, out_dir: Path) -> None:
    """Ref: a predição é o próprio rótulo do MapBiomas (classe 3 = 1); -1 vira 0."""
    for i, rid in enumerate(ds.ids):
        forest, years = _labels_years(ds, i)
        _write_pred(out_dir, rid, forest == 1, years)


@torch.no_grad()
def predict_split(run_dir: Path, data_cfg: dict, split: str, aoi: str | None = None) -> Path:
    """Prediz ``split`` conforme o ``kind`` da rodada e grava ``run_dir/pred_<split>/<id>.zarr``.

    ``kind`` = ``model.kind`` do ``config.yaml`` (padrão ``token``: P, B3 e P-LTAE; ``pixel``: B2;
    ``threshold``: B1; ``ref``: o rótulo do MapBiomas). Cada Zarr tem ``yhat bool[Y,S,S]``,
    ``onset int16[S,S]`` (k=2), ``age int16[S,S]`` e ``year[Y]``.
    O ``aoi`` sai de ``config.yaml``; se for passado, tem de coincidir com ele.
    """
    run_dir = Path(run_dir)
    run_cfg = _run_config(run_dir)
    aoi = _check_aoi(run_cfg, aoi)
    kind = run_cfg["model"].get("kind", "token")
    if kind not in KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {KINDS}")
    ds = _dataset(data_cfg, split, aoi, annual=kind in ("token", "threshold"))
    out_dir = run_dir / f"pred_{split}"
    out_dir.mkdir(exist_ok=True)
    if kind == "token":
        _predict_token(run_dir, run_cfg, ds, out_dir)
    elif kind == "pixel":
        _predict_pixel(run_dir, run_cfg, data_cfg, ds, aoi, out_dir)
    elif kind == "threshold":
        _predict_threshold(run_dir, ds, out_dir)
    else:
        _predict_ref(ds, out_dir)
    return out_dir


def split_metrics(run_dir: Path, data_cfg: dict, split: str) -> dict:
    """``{"all": pixel_metrics, "by_year": {ano: pixel_metrics}}`` das predições gravadas contra o MapBiomas."""
    run_dir = Path(run_dir)
    aoi = _check_aoi(_run_config(run_dir), None)
    ds = _dataset(data_cfg, split, aoi)
    pred_dir = run_dir / f"pred_{split}"
    preds, targets, years = [], [], None
    for i, rid in enumerate(ds.ids):
        g = zarr.open_group(str(pred_dir / f"{rid}.zarr"), mode="r")
        yhat, yrs = g["yhat"][:], [int(y) for y in g["year"][:]]
        forest = ds.forest_of(i).numpy()
        if forest.shape != yhat.shape:
            raise RuntimeError(f"prediction and label shapes differ for {rid}: {yhat.shape} vs {forest.shape}")
        if years is not None and years != yrs:
            raise RuntimeError(f"year axis differs between recortes ({rid})")
        years = yrs
        preds.append(yhat)
        targets.append(forest)
    if not preds:
        return {"all": pixel_metrics(np.zeros(0), np.zeros(0)), "by_year": {}}
    p, t = np.stack(preds), np.stack(targets)  # [R,Y,S,S]
    return {
        "all": pixel_metrics(p, t),
        "by_year": {y: pixel_metrics(p[:, k], t[:, k]) for k, y in enumerate(years)},
    }


# ---------------------------------------------------------------------------- pontos de referência

def point_pixels(points: pd.DataFrame, grid: Grid, recortes: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta ``recorte_id``, ``row`` e ``col`` (pixel dentro do recorte) a cada ponto (``lon``, ``lat``).

    ``recortes`` é a tabela do split avaliado: pontos fora dos seus recortes ficam com ``recorte_id`` vazio
    e ``row``/``col`` iguais a -1.
    """
    to_grid = Transformer.from_crs(4326, grid.crs_wkt, always_xy=True)
    xs, ys = to_grid.transform(points["lon"].to_numpy(float), points["lat"].to_numpy(float))
    known = set(recortes["recorte_id"])
    ids, rows, cols = [], [], []
    for x, y in zip(xs, ys):
        rec = grid.recorte_at(float(x), float(y))
        if rec.id not in known:
            ids.append("")
            rows.append(-1)
            cols.append(-1)
            continue
        ids.append(rec.id)
        rows.append(int(np.floor((rec.bounds[3] - y) / grid.res)))
        cols.append(int(np.floor((x - rec.bounds[0]) / grid.res)))
    return points.assign(recorte_id=ids, row=rows, col=cols)


def _frac(hits: np.ndarray) -> dict:
    return {"value": float(hits.mean()) if hits.size else 0.0, "n": int(hits.size)}


def gold_metrics(points: pd.DataFrame, preds: dict, years: list[int], k: int = ONSET_K) -> dict | str:
    """Métricas nos pontos de referência; ``"not_interpreted"`` se nenhuma coluna ``y<ano>`` tem 0 ou 1.

    ``points`` vem de ``point_pixels`` (``recorte_id``, ``row``, ``col``, ``estrato`` e ``y<ano>``);
    ``preds`` mapeia ``recorte_id`` a um grupo com ``yhat[Y,S,S]`` e ``onset[S,S]``. Pontos sem recorte
    em ``preds`` ficam de fora. Valores -1 (incerto) e vazios não entram.

    - ``annual``: ``pixel_metrics`` sobre todos os pares (ponto, ano) com valor 0 ou 1;
    - ``gain_f1``: F1 da floresta nos mesmos pares, só do estrato ``ganho``;
    - ``onset_exact`` e ``onset_pm1``: só os pontos com todos os anos em {0,1}; a referência é o
      ``onset_year`` da série do ponto. ``pm1`` aceita |diferença| <= 1 quando os dois inícios existem
      e exige igualdade quando um deles é 0 (sem início).

    ``k`` é a sequência mínima do início da referência; o ``onset`` de ``preds`` deve vir do mesmo ``k``
    (a sensibilidade da F5 recalcula-o; o padrão é o ``ONSET_K`` da avaliação).
    """
    ycols = [f"y{a}" for a in years]
    vals = points[ycols].apply(pd.to_numeric, errors="coerce")
    if not vals.isin([0, 1]).any().any():
        return "not_interpreted"
    inside = points["recorte_id"].isin(set(preds)).to_numpy()
    pts, vals = points[inside], vals[inside]
    cache = {rid: (np.asarray(g["yhat"][:]).astype(bool), np.asarray(g["onset"][:])) for rid, g in preds.items()
             if rid in set(pts["recorte_id"])}

    ref = vals.to_numpy(dtype=float)  # [P,Y]
    ref = np.where(np.isin(ref, (0, 1)), ref, -1).astype(np.int8)  # incerto e vazio viram -1
    pred_ser = np.zeros(ref.shape, dtype=np.int8)
    pred_onset = np.zeros(len(pts), dtype=np.int16)
    for i, (rid, r, c) in enumerate(zip(pts["recorte_id"], pts["row"], pts["col"])):
        yhat, onset = cache[rid]
        pred_ser[i] = yhat[:, r, c]
        pred_onset[i] = onset[r, c]

    annual = pixel_metrics(pred_ser, ref)
    gain = (pts["estrato"] == "ganho").to_numpy()
    g = pixel_metrics(pred_ser[gain], ref[gain])
    full = (ref != -1).all(axis=1)  # os 9 anos em {0,1}
    if full.any():
        ref_onset = onset_year(ref[full].T.astype(bool), list(years), k=k)  # [P']
        po = pred_onset[full]
        exact = ref_onset == po
        pm1 = np.where((ref_onset > 0) & (po > 0), np.abs(ref_onset.astype(int) - po.astype(int)) <= 1, exact)
    else:
        exact = pm1 = np.zeros(0, dtype=bool)
    return {
        "annual": annual,
        "gain_f1": {"value": g["f1_forest"], "n": g["n"]},
        "onset_exact": _frac(exact),
        "onset_pm1": _frac(pm1),
    }


# ---------------------------------------------------------------------------- uma rodada inteira

def gold_eval_path(data_cfg: dict) -> Path:
    """CSV dos pontos usados nas métricas: ``paths.gold_eval`` (amostra de 50, PLANO §3.4) se existir na config,
    senão ``paths.gold``."""
    paths = data_cfg["paths"]
    return repo_path(paths.get("gold_eval", paths["gold"]))


def _gold_of_pred_dir(data_cfg: dict, split: str, aoi: str, pred_dir: Path) -> dict | str:
    """Métricas nos pontos de referência a partir de ``pred_dir`` já gravado (sem predizer)."""
    gold_path = gold_eval_path(data_cfg)
    if not gold_path.exists():
        return "not_interpreted"
    # só os recortes do split, os mesmos que predict_split gravou (ignora Zarrs soltos de outras rodadas)
    ids = _dataset(data_cfg, split, aoi).ids
    zs = {rid: zarr.open_group(str(pred_dir / f"{rid}.zarr"), mode="r") for rid in ids}
    if not zs:
        return "no_predictions"
    years = [int(y) for y in next(iter(zs.values()))["year"][:]]
    rec = pd.read_csv(repo_path(data_cfg["paths"]["splits"]))
    rec = rec[rec["recorte_id"].isin(zs)]
    pts = point_pixels(pd.read_csv(gold_path), Grid.from_config(data_cfg), rec)
    return gold_metrics(pts, zs, years)


def gold_file_name(split: str, tag: str | None = None) -> str:
    """``gold_<split>.json``, ou ``gold_<tag>_<split>.json`` com ``tag`` (amostra ampliada, PLANO §3.4, 2026-12-09)."""
    if tag is None:
        return f"gold_{split}.json"
    if not tag.isalnum():
        raise ValueError(f"gold tag must be alphanumeric, got {tag!r}")
    return f"gold_{tag}_{split}.json"


def gold_from_preds(run_dir: Path, data_cfg: dict, split: str, tag: str | None = None) -> dict | str:
    """Mede nos pontos de referência a partir de ``run_dir/pred_<split>/`` e grava ``gold_file_name(split, tag)``.

    Não prediz e nunca escreve em ``eval_*.json`` nem em ``pred_*/`` (proveniência das rodadas da F3). Com ``tag``,
    não toca em ``gold_<split>.json``.
    """
    name = gold_file_name(split, tag)
    run_dir = Path(run_dir)
    aoi = _check_aoi(_run_config(run_dir), None)
    pred_dir = run_dir / f"pred_{split}"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"no predictions to measure: {pred_dir}")
    gold = _gold_of_pred_dir(data_cfg, split, aoi, pred_dir)
    result = {"split": split, **git_info(), "gold": gold}
    (run_dir / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return gold


def evaluate_run(run_dir: Path, data_cfg: dict, split: str, aoi: str | None = None) -> dict:
    """Prediz, mede e grava ``run_dir/eval_<split>.json`` (``split``, ``git_commit``, ``git_dirty``, ``pixel``, ``gold``)."""
    run_dir = Path(run_dir)
    aoi = _check_aoi(_run_config(run_dir), aoi)
    pred_dir = predict_split(run_dir, data_cfg, split, aoi)
    pixel = split_metrics(run_dir, data_cfg, split)
    gold = _gold_of_pred_dir(data_cfg, split, aoi, pred_dir)
    result = {"split": split, **git_info(), "pixel": pixel, "gold": gold}
    (run_dir / f"eval_{split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
