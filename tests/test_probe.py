"""Testes da sondagem linear de sanidade com dados sintéticos (offline)."""
import datetime as dt
import re

import numpy as np
import pytest
import yaml

from terrafm_temporal import probe, utils
from terrafm_temporal.data.mapbiomas import write_labels
from terrafm_temporal.data.tokens import create_token_store, write_token_date
from terrafm_temporal.probe import collect_probe_data, patch_forest_label, run_probe
from terrafm_temporal.utils import make_run_dir

S, P, N, D = 224, 16, 196, 768
_EPOCH = dt.date(1970, 1, 1)


def _day(s):
    return (dt.date.fromisoformat(s) - _EPOCH).days


def _block(frac_forest, frac_nodata, p=16):
    """Patch p×p com linhas: classe 3, depois 0, depois 15, nas frações dadas."""
    a = np.full((p, p), 15, np.uint8)
    n3 = round(frac_forest * p * p)
    n0 = round(frac_nodata * p * p)
    flat = a.reshape(-1)
    flat[:n3] = 3
    flat[n3:n3 + n0] = 0
    return flat.reshape(p, p)


def _one_patch_label(block):
    mb = np.full((S, S), 15, np.uint8)
    mb[:P, :P] = block
    lab, usable = patch_forest_label(mb, P, 0.5, 0.5)
    return bool(lab[0]), bool(usable[0])


def test_patch_forest_label_threshold():
    assert _one_patch_label(_block(0.6, 0.0)) == (True, True)
    assert _one_patch_label(_block(0.5, 0.0)) == (False, True)  # estritamente maior que o limiar


def test_patch_forest_label_excludes_nodata():
    # 30% classe 3, 40% classe 0, 30% classe 15 -> 0,3/0,6 = 0,5 -> False, mas utilizável
    assert _one_patch_label(_block(0.3, 0.4)) == (False, True)


def test_patch_forest_label_unusable_when_mostly_nodata():
    assert _one_patch_label(_block(0.1, 0.6))[1] is False


def _make_cfg(tmp_path, splits, store_dates, label_years, cls_by_year, valid=None, done_idx=None):
    """CSV + armazéns + rótulos. Tokens do recorte i valem i+1 (constante); só ``done_idx`` é gravado."""
    tok, lab = tmp_path / "tokens", tmp_path / "labels"
    tok.mkdir()
    lab.mkdir()
    lines = ["recorte_id,row,col,x_min,y_max,split,block"]
    days = np.array([_day(d) for d in store_dates], np.int32)
    for i, (rid, sp) in enumerate(splits.items()):
        lines.append(f"{rid},{i},0,0.0,0.0,{sp},{i}")
        if sp == "test":
            continue  # nenhum arquivo: abrir seria erro
        store = create_token_store(tok / f"{rid}.zarr", days, N, D)
        for t in (range(len(days)) if done_idx is None else done_idx):
            v = np.ones(N, bool) if valid is None else valid
            write_token_date(store, t, np.full((N, D), i + 1, np.float16), v, np.full(N, 200, np.int16))
        cls = np.stack([cls_by_year[y] for y in label_years])
        write_labels(lab / f"{rid}.zarr", list(label_years), cls)
    csv = tmp_path / "recortes.csv"
    csv.write_text("\n".join(lines) + "\n")
    return {"paths": {"splits": str(csv), "tokens": str(tok), "labels": str(lab)}, "tokens": {"patch_px": P}}


PCFG = {"date": "2024-07-27", "forest_threshold": 0.5, "min_labeled_frac": 0.5}


def test_probe_uses_label_year_of_date(tmp_path):
    cls = {2023: np.full((S, S), 15, np.uint8), 2024: np.full((S, S), 3, np.uint8)}
    cfg = _make_cfg(tmp_path, {"r1": "train"}, ["2024-07-11", "2024-07-27"], [2023, 2024], cls)
    X, y = collect_probe_data(cfg, PCFG, "train")
    assert X.shape == (N, D) and X.dtype == np.float32
    assert y.all()  # 2024 é todo floresta; 2023 daria False


def test_collect_probe_data_never_reads_test(tmp_path):
    cls = {2024: np.full((S, S), 3, np.uint8)}
    cfg = _make_cfg(tmp_path, {"r1": "train", "r2": "val", "r3": "test"}, ["2024-07-27"], [2024], cls)
    with pytest.raises(ValueError):
        collect_probe_data(cfg, PCFG, "test")
    # o recorte test não tem armazém nem rótulo: se fosse aberto, levantaria outro erro
    X, _ = collect_probe_data(cfg, PCFG, "train")
    assert len(X) == N
    X, _ = collect_probe_data(cfg, PCFG, "val")
    assert len(X) == N


def test_collect_probe_data_drops_invalid_tokens(tmp_path):
    cls = {2024: np.full((S, S), 3, np.uint8)}
    cls[2024][:P, :P] = 0  # patch 0 sem rótulo
    valid = np.ones(N, bool)
    valid[1] = False  # patch 1 inválido
    cfg = _make_cfg(tmp_path, {"r1": "train"}, ["2024-07-27"], [2024], cls, valid=valid)
    X, y = collect_probe_data(cfg, PCFG, "train")
    assert len(X) == len(y) == N - 2


def test_collect_probe_data_requires_done_only_at_probe_date(tmp_path):
    cls = {2024: np.full((S, S), 3, np.uint8)}
    args = (["2024-07-11", "2024-07-27", "2024-08-12"], [2024], cls)
    cfg = _make_cfg(tmp_path, {"r1": "train"}, *args, done_idx=[1])
    assert len(collect_probe_data(cfg, PCFG, "train")[0]) == N
    (tmp_path / "b").mkdir()
    cfg2 = _make_cfg(tmp_path / "b", {"r1": "train"}, *args, done_idx=[0])  # data da sondagem não gravada
    with pytest.raises(RuntimeError):
        collect_probe_data(cfg2, PCFG, "train")
    (tmp_path / "c").mkdir()
    cfg3 = _make_cfg(tmp_path / "c", {"r1": "train"}, ["2024-07-11"], [2024], cls)  # data fora do eixo
    with pytest.raises(ValueError):
        collect_probe_data(cfg3, PCFG, "train")


def _clouds(rng, n, shift=0.0):
    X = rng.normal(0, 1, (n, 8)).astype(np.float32) + shift
    y = np.arange(n) % 2 == 0
    X[y, 0] += 4.0
    return X, y


def test_run_probe_fits_scaler_on_train_only(monkeypatch):
    rng = np.random.default_rng(0)
    Xtr, ytr = _clouds(rng, 200)
    Xva, yva = _clouds(rng, 100)
    fitted = []
    from sklearn.preprocessing import StandardScaler
    orig = StandardScaler.fit

    def spy(self, X, *a, **k):
        fitted.append(np.array(X, copy=True))
        return orig(self, X, *a, **k)

    monkeypatch.setattr(StandardScaler, "fit", spy)
    run_probe(Xtr, ytr, Xva, yva, seed=0, max_iter=200)
    assert len(fitted) == 1 and np.array_equal(fitted[0], Xtr)
    fitted.clear()
    run_probe(Xtr, ytr, Xva + 50.0, yva, seed=0, max_iter=200)  # val deslocado não muda o ajuste
    assert len(fitted) == 1 and np.array_equal(fitted[0], Xtr)


def test_run_probe_separable_data():
    rng = np.random.default_rng(1)
    Xtr, ytr = _clouds(rng, 300)
    Xva, yva = _clouds(rng, 150)
    m = run_probe(Xtr, ytr, Xva, yva, seed=0, max_iter=500)
    assert m["bal_acc_val"] > 0.95
    assert m["n_train"] == 300 and m["n_val"] == 150
    assert m["pos_frac_train"] == pytest.approx(0.5)
    assert set(m) == {"bal_acc_train", "bal_acc_val", "n_train", "n_val", "pos_frac_train", "pos_frac_val"}


def test_make_run_dir_writes_seed_and_commit(tmp_path, monkeypatch):
    d = make_run_dir(tmp_path, "unit", {"a": 1}, 7)
    assert re.fullmatch(r"\d{8}-\d{4}_unit", d.name)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["a"] == 1 and cfg["seed"] == 7
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["git_commit"])
    assert isinstance(cfg["git_dirty"], bool)
    # máquina da rodada: build do torch, GPU (None sem CUDA) e sistema operacional
    import platform

    import torch
    assert cfg["torch_version"] == torch.__version__
    assert cfg["gpu"] == (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    assert cfg["os"] == platform.system()

    class _Fixed(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 2, 10, 30)

    monkeypatch.setattr(utils.datetime, "datetime", _Fixed)
    d2 = make_run_dir(tmp_path, "fixed", {}, 1)
    assert d2.name == "20261202-1030_fixed"
    with pytest.raises(FileExistsError):
        make_run_dir(tmp_path, "fixed", {}, 1)
