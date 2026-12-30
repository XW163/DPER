"""Input schemas, disjoint partitions and fold-local preprocessing for DPER."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold, train_test_split

PL_COLUMNS = tuple(f"Attr{i}" for i in (1, 2, 3, 4, 6, 7, 46))
V4_COLUMNS = (
    "Net_profit/total_assets",
    "Total_liabilities/total_assets",
    "Working_capital/total_assets",
    "Current_assets/short_term_liabilities",
    "Retained_profit/total_assets",
    "EBIT/total_assets",
    "Current_assets-inventories/short_term_liabilities",
)


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    country: np.ndarray
    fields: tuple[str, ...]
    task: str
    firm_ids: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.y)
        if self.x.shape != (n, 7) or len(set(self.fields)) != 7:
            raise ValueError("Seven distinct input columns are required.")
        if any(a.shape != (n,) for a in (self.y, self.group, self.country)):
            raise ValueError("Misaligned rows.")
        if not np.array_equal(np.unique(self.y), [0, 1]):
            raise ValueError("Both binary classes are required.")
        if self.task not in ("pl", "v4"):
            raise ValueError("Unknown task.")


def ratios(frame: pd.DataFrame, fields: tuple[str, ...]) -> np.ndarray:
    if len(fields) != 7 or len(set(fields)) != 7:
        raise ValueError("Specify seven unique financial ratios.")
    if any(
        k.lower()
        in {
            "main_label",
            "class",
            "emis_id",
            "country",
            "year",
            "company",
            "num",
            "link",
            "operational_status",
            "insolvency_flag",
            "loss_flag",
        }
        for k in fields
    ):
        raise ValueError("Targets and metadata cannot be inputs.")
    x = frame.loc[:, list(fields)].to_numpy(dtype=np.float64, copy=True)
    x[~np.isfinite(x)] = np.nan
    return x


def load(path: Path, task: str, columns: tuple[str, ...] | None = None) -> Dataset:
    """Keep the source row order. Company identifiers never enter the encoder."""
    firm_ids = None
    if task == "pl":
        fields = columns or PL_COLUMNS
        if path.suffix.lower() == ".zip":
            import io

            with ZipFile(path) as z:
                block = z.read("5year.arff").decode("ascii")
            records, _ = arff.loadarff(io.StringIO(block))
        else:
            records, _ = arff.loadarff(str(path))
        frame = pd.DataFrame(records)
        target = frame["class"].astype(float).to_numpy()
        groups = np.arange(len(target))
        country = np.zeros(len(target), dtype=int)
    elif task == "v4":
        fields = columns or V4_COLUMNS
        meta = ["country", "emis_id", "main_label"]
        frame = pd.read_parquet(path, columns=list(dict.fromkeys([*fields, *meta])))
        if frame[meta].isna().any().any():
            raise ValueError("Incomplete country, company ID or target.")
        target = frame.main_label.to_numpy()
        groups, ids = pd.factorize(frame.emis_id, sort=True)
        firm_ids = ids.to_numpy(dtype=np.int64)
        country = pd.factorize(frame.country, sort=True)[0]
        if frame.groupby("emis_id").country.nunique().max() != 1:
            raise ValueError("Each firm must belong to a single country.")
    else:
        raise ValueError("Expected pl or v4.")
    if not np.isin(target, [0, 1]).all():
        raise ValueError("Invalid class labels.")
    return Dataset(
        ratios(frame, fields), target.astype(np.int64), groups, country, fields, task, firm_ids
    )


@dataclass(frozen=True)
class Split:
    fit: np.ndarray
    select: np.ndarray
    calibrate: np.ndarray
    assess: np.ndarray

    def validate(self, data: Dataset) -> None:
        seen = set()
        for name, rows in vars(self).items():
            if (
                rows.ndim != 1
                or not np.issubdtype(rows.dtype, np.integer)
                or np.any(rows < 0)
                or np.any(rows >= len(data.y))
            ):
                raise ValueError(f"Invalid row identifiers in {name}.")
            groups = set(data.group[rows].tolist())
            if groups.intersection(seen) or len(np.unique(rows)) != len(rows):
                raise ValueError(f"Non-disjoint partition: {name}")
            if len(np.unique(data.y[rows])) != 2:
                raise ValueError(f"One class in {name}. Use more firms or fewer folds.")
            seen.update(groups)


def partitions(data: Dataset, seed: int = 42, folds: int = 0, firms: int = 0):
    """Reserve a test fold before any development resampling."""
    if folds < 0 or folds == 1 or firms < 0:
        raise ValueError("Use zero or at least two folds and a nonnegative firm count.")
    groups, first = np.unique(data.group, return_index=True)
    strata = data.y[first] if data.task == "pl" else data.country[first]
    targets = np.zeros(groups.max() + 1, dtype=np.int8)
    np.maximum.at(targets, data.group, data.y)
    tags = np.zeros_like(targets, dtype=np.int64)
    tags[groups] = strata
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    parts = [groups[k] for _, k in outer.split(groups, strata)]
    if firms:
        if data.task != "v4" or not 10 <= firms <= len(groups):
            raise ValueError("Firm subsampling requires V4 and a valid count.")
        # Sample complete firms independently of outcomes, after assigning folds.
        rng = np.random.default_rng(seed + 991)
        parts = [
            np.sort(rng.choice(g, firms // 5 + int(i < firms % 5), replace=False))
            for i, g in enumerate(parts)
        ]
    dev = np.concatenate(parts[1:])

    def split_off(pool, portion, salt):
        return train_test_split(
            pool, test_size=portion, random_state=seed + salt, stratify=targets[pool]
        )

    def as_rows(ids):
        return np.flatnonzero(np.isin(data.group, ids))

    def assemble(train, tune, test, salt):
        val, cal = split_off(tune, 0.5, salt)
        result = Split(*(as_rows(g) for g in (train, val, cal, test)))
        result.validate(data)
        return result

    if not folds:
        yield assemble(np.concatenate(parts[2:]), parts[1], parts[0], 7)
        return
    inner = StratifiedKFold(folds, shuffle=True, random_state=seed + 1)
    for k, (i, j) in enumerate(inner.split(dev, tags[dev])):
        train, tune = split_off(dev[i], 0.25, 10 + k)
        yield assemble(train, tune, dev[j], 100 + k)


@dataclass
class Scaling:
    center: np.ndarray
    scale: np.ndarray
    mode: str = "robust"

    @classmethod
    def fit(cls, x: np.ndarray, mode: str = "robust") -> Scaling:
        if not np.isfinite(x).any(axis=0).all():
            raise ValueError("An input has no observations in the fitting partition.")
        x = np.where(np.isfinite(x), x, np.nan)
        if mode == "robust":
            lower, center, upper = np.nanquantile(x, [0.25, 0.5, 0.75], axis=0)
            scale = (upper - lower) / 1.3489795
            scale = np.where(scale > 1e-12, scale, np.nanstd(x, axis=0))
        elif mode == "standard":
            center, scale = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        else:
            raise ValueError("Unknown scaling policy.")
        return cls(center, np.where(scale > 1e-12, scale, 1.0), mode)

    def apply(self, x: np.ndarray) -> np.ndarray:
        missing = ~np.isfinite(x)
        values = np.where(missing, self.center, x)
        values = np.clip((values - self.center) / self.scale, -5, 5)
        return np.column_stack((values, missing)).astype(np.float32)
