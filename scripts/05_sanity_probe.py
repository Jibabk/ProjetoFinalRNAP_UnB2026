"""Sondagem linear de sanidade (PLANO §4.7): ajusta no ``train`` e avalia no ``val``, sem ler o ``test``.

Grava ``outputs/runs/<AAAAMMDD-HHMM>_<run_name>/`` com ``config.yaml`` e ``metrics.json``. Saída:
``PROBE date=... n_train=... n_val=... bal_acc_val=... passed=... run=...`` e ``DONE``.
"""
from __future__ import annotations

import argparse
import json

from terrafm_temporal.probe import collect_probe_data, run_probe
from terrafm_temporal.utils import load_config, make_run_dir, repo_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--probe-config", default="configs/probe.yaml")
    args = ap.parse_args(argv)

    data_cfg = load_config(args.config)
    pcfg = load_config(args.probe_config)
    run_dir = make_run_dir(repo_path(data_cfg["paths"]["runs"]), pcfg["run_name"],
                           {"data": data_cfg, "probe": pcfg}, pcfg["seed"])
    X_tr, y_tr = collect_probe_data(data_cfg, pcfg, "train")
    X_val, y_val = collect_probe_data(data_cfg, pcfg, "val")
    m = run_probe(X_tr, y_tr, X_val, y_val, pcfg["seed"], pcfg["max_iter"])
    m.update(date=str(pcfg["date"]), label_year=int(str(pcfg["date"])[:4]),
             passed=bool(m["bal_acc_val"] >= pcfg["min_bal_acc"]))
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"PROBE date={m['date']} n_train={m['n_train']} n_val={m['n_val']} "
          f"bal_acc_val={m['bal_acc_val']:.4f} passed={m['passed']} run={run_dir}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
