"""Treina (ou ajusta) um modelo e escolhe a época pela validação (PLANO §4.4), conforme o ``kind`` do modelo.

``kind`` (``model.kind`` do YAML; padrão ``token``): ``token`` (P, B3, P-LTAE) -> ``train``; ``pixel`` (B2) ->
``train_pixel``; ``threshold`` (B1) -> ``train_threshold``; ``ref`` -> só a pasta da rodada, com ``config.yaml``
e ``metrics.json`` (``n_nodata_as_0``: pixels -1 de ``train`` e ``val``, que a predição Ref trata como 0).
O ``test`` nunca é aberto aqui.

Saída: uma linha ``EPOCH <e> train_loss=<v> val_bal_acc=<v> s=<seg>`` por época (quando houver), depois
``TRAIN run=<pasta> ...`` e ``DONE``.
"""
from __future__ import annotations

import argparse
import json

from terrafm_temporal.data.dataset import TokenDataset
from terrafm_temporal.models.baselines import train_threshold
from terrafm_temporal.train import train, train_pixel
from terrafm_temporal.utils import load_config, make_run_dir, repo_path


def ref_run(model_cfg: dict, data_cfg: dict, train_cfg: dict, aoi: str):
    """Rodada Ref: conta pixels -1 (viram 0 na predição) em ``train`` e ``val``; nunca abre ``test``.

    No mini, ``val`` é o próprio ``train`` (como em ``train()``).
    """
    n = {}
    for split in ("train", "val"):
        ds = TokenDataset(data_cfg, "train" if aoi == "mini" and split == "val" else split, aoi=aoi)
        n[split] = sum(int((ds.forest_of(i) == -1).sum()) for i in range(len(ds)))
    config = {"model": model_cfg, "train": dict(train_cfg), "aoi": aoi}
    run = make_run_dir(repo_path(data_cfg["paths"]["runs"]), model_cfg["name"], config, int(train_cfg["seed"]))
    (run / "metrics.json").write_text(json.dumps({"kind": "ref", "n_nodata_as_0": n}, indent=2), encoding="utf-8")
    return run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="sobrescreve train.seed do YAML (vale para todos os kinds)")
    args = ap.parse_args(argv)

    def show(r: dict) -> None:
        print(f"EPOCH {r['epoch']} train_loss={r['train_loss']:.4f} val_bal_acc={r['val_bal_acc']:.4f} "
              f"s={r['s']:.1f}", flush=True)

    model_cfg, data_cfg, train_cfg = (load_config(args.model_config), load_config(args.config),
                                      load_config(args.train_config))
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    kind = model_cfg.get("kind", "token")
    if kind == "token":
        run = train(model_cfg, data_cfg, train_cfg, args.aoi, epochs=args.epochs, on_epoch=show)
    elif kind == "pixel":
        run = train_pixel(model_cfg, data_cfg, train_cfg, args.aoi, epochs=args.epochs, on_epoch=show)
    elif kind == "threshold":
        run = train_threshold(model_cfg, data_cfg, train_cfg, args.aoi)
    elif kind == "ref":
        run = ref_run(model_cfg, data_cfg, train_cfg, args.aoi)
    else:
        ap.error(f"unknown model kind {kind!r}")
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if kind in ("token", "pixel"):
        print(f"TRAIN run={run} best_epoch={m['best_epoch']} val_bal_acc={m['val_bal_acc']:.4f}", flush=True)
    elif kind == "threshold":
        print(f"TRAIN run={run} index={m['index']} threshold={m['threshold']} val_bal_acc={m['val_bal_acc']:.4f}",
              flush=True)
    else:
        print(f"TRAIN run={run} n_nodata_as_0={m['n_nodata_as_0']}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
