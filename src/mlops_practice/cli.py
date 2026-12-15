"""CLI: python -m mlops_practice.cli {train,evaluate,drift}"""
import argparse
import json

from .config import TrainConfig
from .drift import drift_report
from .registry import Registry
from .train import train


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlops-practice")
    subparsers = ap.add_subparsers(dest="cmd", required=True)
    t = subparsers.add_parser("train", help="train, gate and register a model")
    t.add_argument("--config", help="YAML config path")
    t.add_argument("--samples", type=int, default=None)
    subparsers.add_parser("evaluate", help="show latest registered metrics")
    d = subparsers.add_parser("drift", help="PSI drift between two CSVs (reference,current)")
    d.add_argument("csvs", nargs=2)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
        if args.samples:
            cfg = _with_samples(cfg, args.samples)
        vdir, metrics = train(cfg)
        print(json.dumps({"version_dir": str(vdir), "metrics": metrics}, indent=2))
    elif args.cmd == "evaluate":
        _, metrics, vdir = Registry(TrainConfig().artifact_dir).load_latest(TrainConfig().model_name)
        print(json.dumps({"version_dir": str(vdir), "metrics": metrics}, indent=2))
    elif args.cmd == "drift":
        import pandas as pd
        ref, cur = (pd.read_csv(p) for p in args.csvs)
        cols = [c for c in ref.columns if c in cur.columns]
        print(json.dumps(drift_report({c: ref[c].to_numpy() for c in cols},
                                      {c: cur[c].to_numpy() for c in cols}), indent=2))


def _with_samples(cfg, n):
    import dataclasses
    return dataclasses.replace(cfg, n_samples=n)


if __name__ == "__main__":
    main()
