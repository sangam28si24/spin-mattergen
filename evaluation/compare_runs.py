#!/usr/bin/env python
"""Compare fine-tuning runs: hyper-parameters next to best validation loss (and test loss if evaluated).

    python evaluation/compare_runs.py                         # all runs under outputs/spin_finetune
    python evaluation/compare_runs.py --runs-dir outputs/spin_finetune --csv comparison.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="outputs/spin_finetune")
    ap.add_argument("--csv", default=None, help="also write the table to this CSV")
    args = ap.parse_args()

    rows = []
    for run in sorted(p for p in Path(args.runs_dir).iterdir() if p.is_dir()):
        row = {"run": run.name}
        cfg_file = run / "config.yaml"
        if cfg_file.exists():
            ft = OmegaConf.load(cfg_file).get("finetune", {})
            m, t = ft.get("model", {}), ft.get("train", {})
            row.update({"lr_spin": m.get("lr_spin"), "lr_backbone": m.get("lr_backbone"),
                        "lambda_spin": m.get("lambda_spin"), "lambda_comp": m.get("lambda_comp"),
                        "batch": t.get("batch_size"), "max_epochs": t.get("max_epochs")})
        csvs = sorted(run.glob("logs/version_*/metrics.csv"))
        if csvs:
            d = pd.concat([pd.read_csv(c) for c in csvs])
            v = d.dropna(subset=["loss_val"]).reset_index(drop=True)
            if len(v):
                best = v.loc[v["loss_val"].idxmin()]
                row.update({"best_epoch": int(best["epoch"]), "loss_val": round(float(best["loss_val"]), 4),
                            "spin_val": round(float(best.get("spin_types_val", float("nan"))), 4),
                            "comp_val": round(float(best.get("spin_comp_val", float("nan"))), 5),
                            "epochs_run": int(d["epoch"].max()) + 1})
        for split in ("test",):
            ev = run / f"eval_{split}.json"
            if ev.exists():
                row[f"loss_{split}"] = round(json.loads(ev.read_text())["loss"], 4)
        rows.append(row)
    if not rows:
        raise SystemExit(f"no runs found under {args.runs_dir}")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
