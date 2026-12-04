"""`06_train.py --seed` sobrescreve a semente do YAML e ela é gravada na rodada."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

from terrafm_temporal.utils import make_run_dir


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "06_train.py"
    spec = importlib.util.spec_from_file_location("train_script_seed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_main(tmp_path, monkeypatch, extra):
    mod = _load_script()
    seen = {}

    def fake_train(model_cfg, data_cfg, train_cfg, aoi, epochs=None, on_epoch=None):
        seen["seed"] = train_cfg["seed"]
        run = make_run_dir(tmp_path, "fake", {"train": dict(train_cfg)}, int(train_cfg["seed"]))
        (run / "metrics.json").write_text(json.dumps({"best_epoch": 1, "val_bal_acc": 0.5}), encoding="utf-8")
        return run

    monkeypatch.setattr(mod, "train", fake_train)
    argv = ["--model-config", "configs/model/p_mamba.yaml", "--aoi", "mini", *extra]
    assert mod.main(argv) == 0
    cfg = yaml.safe_load(next(tmp_path.glob("*_fake")).joinpath("config.yaml").read_text(encoding="utf-8"))
    return seen["seed"], cfg


def test_seed_override_recorded(tmp_path, monkeypatch):
    seen, cfg = _run_main(tmp_path, monkeypatch, ["--seed", "2027"])
    assert seen == 2027
    assert cfg["seed"] == 2027
    assert cfg["train"]["seed"] == 2027


def test_seed_default_from_yaml(tmp_path, monkeypatch):
    seen, cfg = _run_main(tmp_path, monkeypatch, [])
    assert seen == 2026
    assert cfg["seed"] == 2026
