"""Command-line training, evaluation and inference for DPER."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, fields, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from data import Dataset, Scaling, Split, load, partitions, ratios
from evaluation import OperatingPoint, benchmark, calibrate, embed, evaluate, infer
from model import Config, Encoder, Fitted, fit
from routing import Calibration, Prediction
from tree import BallTree


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prediction_frame(result: Prediction) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "score": result.score,
            "lower": result.low,
            "upper": result.high,
            "threshold": result.threshold,
            "decision": result.decision,
            "flag": (result.score >= result.threshold).astype(int),
            "triggered": result.triggered,
            "visits": result.visits,
        }
    )


def save(
    path: Path, fitted: Fitted, point: OperatingPoint, cfg: Config, data: Dataset, split: Split
):
    """Store tensors and plain metadata. Rebuild the tree from its keys on load."""
    firms = np.empty(0, dtype=np.int64)
    if data.task == "v4":
        firms = data.firm_ids[np.unique(data.group[split.fit])]
    torch.save(
        {
            "version": 1,
            "task": data.task,
            "columns": data.fields,
            "config": asdict(cfg),
            "operating_point": asdict(point),
            "state": {k: v.detach().cpu() for k, v in fitted.encoder.state_dict().items()},
            "center": torch.from_numpy(fitted.scale.center),
            "scale": torch.from_numpy(fitted.scale.scale),
            "bank": fitted.bank.cpu(),
            "labels": torch.from_numpy(fitted.labels),
            "row_keys": torch.from_numpy(split.fit),
            "firms": torch.from_numpy(firms),
            "prior": fitted.prior,
            "teacher_tau": fitted.teacher_tau,
            "epoch": fitted.epoch,
        },
        path,
    )


def restore(path: Path, device: str = "cpu"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["version"] != 1:
        raise ValueError("Unsupported checkpoint version.")
    cfg = Config(**blob["config"])
    encoder = Encoder(cfg.dimension)
    encoder.load_state_dict(blob["state"])
    encoder.to(device).eval()
    bank, y = blob["bank"], blob["labels"].numpy()
    tree = BallTree.build(bank.numpy(), y, blob["row_keys"].numpy())
    scale = Scaling(blob["center"].numpy(), blob["scale"].numpy(), cfg.scaling)
    fitted = Fitted(
        encoder,
        scale,
        bank.to(device),
        y,
        tree,
        blob["prior"],
        blob["teacher_tau"],
        [],
        blob["epoch"],
    )
    op = blob["operating_point"]
    point = OperatingPoint(Calibration(**op["calibration"]), op["tau"], op["calibration_fpr"])
    return fitted, cfg, point, blob["columns"], blob["firms"].numpy()


def score_csv(args):
    fitted, cfg, point, columns, firms = restore(args.checkpoint, args.device)
    frame = pd.read_csv(args.data, na_values=["?"])
    if frame.empty or not set(columns).issubset(frame.columns):
        raise ValueError(f"Expected nonempty inputs with columns {columns}.")
    if len(firms):
        if "emis_id" not in frame or frame.emis_id.isna().any():
            raise ValueError("V4 scoring requires a complete emis_id column.")
        ids = pd.to_numeric(frame.emis_id, errors="raise")
        if not np.isfinite(ids).all() or (ids % 1 != 0).any() or ids.isin(firms).any():
            raise ValueError("Use integer IDs from firms outside the fitted index.")
    x = ratios(frame, columns)
    result = infer(fitted, cfg, point, embed(fitted, x))
    out = prediction_frame(result)
    out.insert(0, "row", np.arange(len(frame)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, mode="x")


def describe(data, split):
    return {
        name: {
            "rows": len(rows),
            "positive": int(data.y[rows].sum()),
            "groups": int(np.unique(data.group[rows]).size),
        }
        for name, rows in vars(split).items()
    }


def run_once(data, split, cfg, seed, device, directory, save_model=False, timing=False):
    directory.mkdir(parents=True, exist_ok=False)
    fitted = fit(data, split, cfg, seed, device)
    point = calibrate(fitted, cfg, data, split)
    ids = split.assess
    scores, result, exact = evaluate(fitted, cfg, point, data.x[ids], data.y[ids])
    frame = prediction_frame(result)
    frame.insert(0, "row", ids)
    frame.insert(1, "target", data.y[ids])
    frame["full_score"] = exact
    frame.to_csv(directory / "predictions.csv", index=False)
    pd.DataFrame(fitted.log).to_csv(directory / "training.csv", index=False)
    details = {
        "selected_epoch": fitted.epoch,
        "training_prior": fitted.prior,
        "teacher_threshold": fitted.teacher_tau,
        "operating_point": asdict(point),
        "metrics": scores,
    }
    if timing:
        details["timing"] = benchmark(fitted, cfg, point, data.x[ids])
    if save_model:
        save(directory / "model.pt", fitted, point, cfg, data, split)
    write_json(directory / "metrics.json", details)
    return scores


def summarize(rows):
    """Measure fold dispersion within seeds and seed dispersion across fold means."""
    table = pd.DataFrame(rows)
    measures = table.columns.drop(["fold", "seed"]).tolist()

    def stats(df):
        return {
            k: {
                "mean": float(df[k].mean()),
                "sample_sd": float(df[k].std(ddof=1)) if len(df) > 1 else None,
            }
            for k in measures
        }

    by_seed = table.groupby("seed")[measures].mean()
    return {
        "within_seed": {str(s): stats(part) for s, part in table.groupby("seed")},
        "across_seeds": stats(by_seed),
        "audits": {k: int(table[k].sum()) for k in ("bound_violations", "resolved_flips")},
    }


def experiment(args):
    overrides = {
        field.name: getattr(args, field.name)
        for field in fields(Config)
        if getattr(args, field.name, None) is not None
    }
    cfg = replace(Config.for_task(args.task), **overrides)
    data = load(args.data, args.task, tuple(args.columns) if args.columns else None)
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds + [args.split_seed]) < 0:
        raise ValueError("Use distinct nonnegative training seeds and a nonnegative split seed.")
    args.out.mkdir(parents=True, exist_ok=False)
    with args.data.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "task": args.task,
        "columns": data.fields,
        "config": asdict(cfg),
        "folds": args.folds,
        "firms": args.firms,
        "seeds": args.seeds,
        "split_seed": args.split_seed,
        "device": args.device,
        "threads": args.threads,
        "source": args.data.name,
        "python": platform.python_version(),
        "sha256": checksum,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "packages": {
            name: version(name)
            for name in ("scipy", "pandas", "scikit-learn", "numba", "pyarrow", "threadpoolctl")
        },
    }
    write_json(args.out / "config.json", metadata)
    records = []
    for k, split in enumerate(partitions(data, args.split_seed, args.folds, args.firms), 1):
        fold = args.out / (f"fold-{k}" if args.folds else "holdout")
        fold.mkdir()
        np.savez_compressed(fold / "rows.npz", **vars(split))
        write_json(fold / "sizes.json", describe(data, split))
        if args.splits_only:
            continue
        for seed in args.seeds:
            metrics = run_once(
                data,
                split,
                cfg,
                seed,
                args.device,
                fold / f"seed-{seed}",
                args.save_model,
                args.timing,
            )
            records.append({"fold": k, "seed": seed, **metrics})
            print(
                f"{fold.name}  seed={seed}  AP={metrics['ap']:.6f}  "
                f"flip={metrics['flip']:.6f}  visits={metrics['mean_visits']:.2f}",
                flush=True,
            )
    if records:
        pd.DataFrame(records).to_csv(args.out / "runs.csv", index=False)
        write_json(args.out / "summary.json", summarize(records))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True, help="New output path")
    common.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    common.add_argument("--threads", type=int, default=1, help="CPU compute threads")
    train = sub.add_parser(
        "fit", parents=[common], help="Evaluate on a holdout or development folds"
    )
    train.set_defaults(action=experiment)
    train.add_argument("--task", choices=["pl", "v4"], required=True)
    train.add_argument("--folds", type=int, default=0, help="Zero selects the fixed holdout")
    train.add_argument("--firms", type=int, default=0, help="V4 firm count, including the holdout")
    train.add_argument("--split-seed", type=int, default=42)
    train.add_argument("--seeds", type=int, nargs="+", default=[11])
    train.add_argument("--columns", nargs=7, help="Seven numeric columns in encoder order")
    train.add_argument("--save-model", action="store_true")
    train.add_argument("--splits-only", action="store_true")
    train.add_argument("--timing", action="store_true", help="Measure 1,000 single queries")
    params = train.add_argument_group("training and routing")
    params.add_argument("--scaling", choices=["standard", "robust"])
    params.add_argument(
        "--stopping",
        choices=["cap", "split", "budget"],
        help="Check the stopping rule at the cap, at each split or at training budgets",
    )
    for key in (
        "teacher_epochs",
        "epochs",
        "batch",
        "patience",
        "cap",
        "dimension",
        "light",
        "total",
    ):
        params.add_argument("--" + key.replace("_", "-"), type=int)
    for key in (
        "bandwidth",
        "width",
        "preservation",
        "consistency",
        "lr",
        "decay",
        "margin",
        "fpr",
    ):
        params.add_argument("--" + key, type=float)
    scoring = sub.add_parser("score", parents=[common], help="Score a CSV of new cases")
    scoring.set_defaults(action=score_csv)
    scoring.add_argument("--checkpoint", type=Path, required=True)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.threads < 1:
        p.error("--threads must be positive.")
    if args.out.exists():
        p.error("Choose a new output path.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable. Select --device cpu.")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        args.action(args)


if __name__ == "__main__":
    main()
