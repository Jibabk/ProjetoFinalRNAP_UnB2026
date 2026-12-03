"""Treina P ou B3 e escolhe a época pela validação (PLANO §4.4).

Saída: uma linha ``EPOCH <e> train_loss=<v> val_bal_acc=<v> s=<seg>`` por época, depois
``TRAIN run=<pasta> best_epoch=<e> val_bal_acc=<v>`` e ``DONE``.
"""
from __future__ import annotations

import argparse
import json

from terrafm_temporal.train import train
from terrafm_temporal.utils import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--aoi", required=True, choices=["mini", "extrema"])
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)

    def show(r: dict) -> None:
        print(f"EPOCH {r['epoch']} train_loss={r['train_loss']:.4f} val_bal_acc={r['val_bal_acc']:.4f} "
              f"s={r['s']:.1f}", flush=True)

    run = train(load_config(args.model_config), load_config(args.config), load_config(args.train_config),
                args.aoi, epochs=args.epochs, on_epoch=show)
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    print(f"TRAIN run={run} best_epoch={m['best_epoch']} val_bal_acc={m['val_bal_acc']:.4f}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
