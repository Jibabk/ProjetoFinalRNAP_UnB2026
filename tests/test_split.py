"""Divisão espacial treino/validação/teste (PLANO §3.3)."""
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from terrafm_temporal.data.app import test_zone as make_test_zone
from terrafm_temporal.data.tiling import Grid, assign_splits
from terrafm_temporal.utils import load_config


def test_split_excludes_test_zone_and_is_reproducible():
    g = Grid.from_config(load_config("configs/data.yaml"))
    recs = [g.recorte(r, c) for r in range(10) for c in range(10)]
    zone = box(*g.recorte(4, 4).bounds).buffer(100)               # toca os 3×3 recortes em volta de (4,4)
    df = assign_splits(recs, zone, 0.2, 2, seed=2026)
    assert set(df.loc[df.split == "test", "recorte_id"]) == {g.recorte(r, c).id for r in (3, 4, 5) for c in (3, 4, 5)}
    nt = df[df.split != "test"]
    assert 0.2 <= (nt.split == "val").mean() < 0.35
    assert (nt.groupby("block").split.nunique() == 1).all()
    assert df.equals(assign_splits(recs, zone, 0.2, 2, seed=2026))
    for _, row in df[df.split != "test"].iterrows():
        assert not box(*g.recorte(row.row, row.col).bounds).intersection(zone).area > 0


def test_test_zone_buffers_posses():
    posses = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000)], crs="EPSG:31983")
    z = make_test_zone(posses, 500.0)
    assert z.crs == posses.crs and len(z) == 1
    assert np.allclose(z.geometry.iloc[0].bounds, (-500.0, -500.0, 1500.0, 1500.0))
