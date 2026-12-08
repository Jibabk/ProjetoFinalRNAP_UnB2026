"""Cópia cega dos pontos de referência: KML para o Google Earth Pro, conferência e junção (PLANO §3.4).

O aluno interpreta ``pontos_referencia_cego.csv`` (ids ``B001``..., sem estrato). O mapa
``mapa_ids_cego.csv`` (``id_cego, id_original, estrato, obs``) liga cada id cego ao ponto original. Valores
aceitos por ano: 1 (floresta), 0 (não floresta) e -1 (incerto); vazio é "ainda não interpretado".
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

VALID = (-1, 0, 1)
COORD_TOL = 1e-6


def _ycols(years: list[int]) -> list[str]:
    return [f"y{a}" for a in years]


def read_blind(path: Path) -> pd.DataFrame:
    """Lê o CSV cego, com ou sem BOM, separado por vírgula ou por ponto e vírgula (Excel pt-BR, com vírgula decimal)."""
    with open(path, "r", encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
        if c in ("lon", "lat"):
            df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="raise")
        elif c != "id":
            df[c] = df[c].replace("", np.nan)  # anos ficam texto: check_blind acusa o que não for 1, 0 ou -1
    if "fonte" not in df.columns:
        df["fonte"] = np.nan
    return df


def blind_kml(blind: pd.DataFrame) -> str:
    """KML com um marcador por ponto cego (nome = id cego); não carrega estrato nem rótulo."""
    pms = "".join(
        f"<Placemark><name>{escape(str(i))}</name><Point><coordinates>{lon:.6f},{lat:.6f},0</coordinates></Point></Placemark>"
        for i, lon, lat in zip(blind["id"], blind["lon"], blind["lat"])
    )
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f"<name>pontos_referencia_cego</name>{pms}</Document></kml>\n")


def check_blind(blind: pd.DataFrame, mapping: pd.DataFrame, gold: pd.DataFrame, years: list[int],
                sample: set[str] | None = None) -> dict:
    """Confere o CSV cego contra o mapa e o CSV original.

    Erros: id ausente ou fora do mapa; coordenada diferente da do ponto original; valor fora de {1,0,-1};
    linha completa (os anos todos preenchidos) sem ``fonte``. Linhas parciais não são erro, só não contam
    como completas. Com ``sample`` (ids cegos da amostra, PLANO §3.4), ``n_complete`` e ``n_total`` contam só esses ids cegos.
    Devolve ``{"errors": [...], "n_complete": int, "n_total": int}``.
    """
    yc = _ycols(years)
    errors: list[str] = []
    ids, mapped = list(blind["id"]), set(mapping["id_cego"])
    errors += [f"{i}: id not in mapping" for i in ids if i not in mapped]
    errors += [f"{i}: missing from blind CSV" for i in mapping["id_cego"] if i not in set(ids)]
    errors += [f"{i}: duplicated id" for i in sorted({i for i in ids if ids.count(i) > 1})]

    orig = gold.set_index("id")[["lon", "lat"]]
    to_orig = dict(zip(mapping["id_cego"], mapping["id_original"]))
    vals = blind[yc].apply(pd.to_numeric, errors="coerce")
    n_complete = 0
    for k, i in enumerate(blind["id"]):
        if i in to_orig:
            o = orig.loc[to_orig[i]]
            if abs(float(blind["lon"].iloc[k]) - o["lon"]) > COORD_TOL or abs(float(blind["lat"].iloc[k]) - o["lat"]) > COORD_TOL:
                errors.append(f"{i}: coordinates differ from {to_orig[i]}")
        row = vals.iloc[k]
        raw = blind[yc].iloc[k]
        bad = [c for c in yc if pd.notna(raw[c]) and str(raw[c]).strip() != "" and row[c] not in VALID]
        if bad:
            errors.append(f"{i}: invalid value in {', '.join(bad)} (use 1, 0 or -1)")
            continue
        if row.notna().all():
            if pd.isna(blind["fonte"].iloc[k]) or str(blind["fonte"].iloc[k]).strip() == "":
                errors.append(f"{i}: complete row without fonte")
            elif sample is None or i in sample:
                n_complete += 1
    n_total = len(mapping) if sample is None else len(sample)
    return {"errors": errors, "n_complete": n_complete, "n_total": n_total}


def merge_blind(blind: pd.DataFrame, mapping: pd.DataFrame, gold: pd.DataFrame, years: list[int],
                sample: set[str] | None = None) -> pd.DataFrame:
    """Copia anos e ``fonte`` do CSV cego para o original, pelo ``id_original``; mantém ``estrato`` e ``obs``.

    Recusa (``ValueError``) se houver erro de conferência, linha incompleta ou se o original já tiver algum ano preenchido.
    Com ``sample`` (ids cegos da amostra, PLANO §3.4), exige completos só esses ids cegos e copia só eles; os demais pontos ficam
    sem anos e com a ``fonte`` original.
    """
    yc = _ycols(years)
    r = check_blind(blind, mapping, gold, years, sample)
    if r["errors"]:
        raise ValueError("blind CSV has errors: " + "; ".join(r["errors"]))
    if r["n_complete"] < r["n_total"]:
        raise ValueError(f"blind CSV incomplete: {r['n_complete']}/{r['n_total']} points")
    if gold[yc].apply(pd.to_numeric, errors="coerce").notna().any().any():
        raise ValueError("gold CSV already has labels; refusing to overwrite")
    if sample is not None:
        missing = sorted(set(sample) - set(mapping["id_cego"]))
        if missing:
            raise ValueError("sample ids not in mapping: " + ", ".join(missing))
        blind = blind[blind["id"].isin(sample)]
    src = blind.assign(id=blind["id"].map(dict(zip(mapping["id_cego"], mapping["id_original"])))).set_index("id")
    out = gold.copy()
    out["fonte"] = out["fonte"].astype(object)
    for c in yc:
        out[c] = out["id"].map(pd.to_numeric(src[c])).astype("Int8")
    out["fonte"] = out["id"].map(src["fonte"]).where(out["id"].isin(src.index), out["fonte"])
    return out
