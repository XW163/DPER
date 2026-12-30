"""Monotone calibration, operating-point selection and paired screening diagnostics."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from data import Dataset, Split
from model import Config, Fitted, encode, exhaustive, threshold_at_fpr
from routing import Calibration, Prediction, predict


def fit_calibration(raw, labels) -> Calibration:
    """Optimize Bernoulli log loss in the positive-slope parameterization of Eq. 9."""
    x = logit(np.clip(raw, 1e-14, 1 - 1e-14))
    y = np.asarray(labels, dtype=float)
    if not np.array_equal(np.unique(y), [0, 1]) or not np.isfinite(x).all():
        raise ValueError("Calibration requires finite scores and two classes.")

    def objective(theta):
        xi, bias = theta
        slope = np.logaddexp(0, xi)
        logits = slope * x + bias
        err = expit(logits) - y
        value = np.mean(np.logaddexp(0, logits) - y * logits)
        grad = np.array([np.mean(err * x) * expit(xi), err.mean()])
        return value, grad

    result = minimize(
        objective,
        [np.log(np.expm1(1)), 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-12, 15), (-30, 30)],
        options={"gtol": 1e-9, "maxiter": 250},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Calibration failed: {result.message}")
    return Calibration(float(np.logaddexp(0, result.x[0])), float(result.x[1]))


def ranking(y, p, tau):
    positive = y == 1
    flag = p >= tau
    tp = int(np.sum(flag & positive))
    fp = int(np.sum(flag & ~positive))
    total = int(positive.sum())
    top = np.argsort(-p, kind="stable")[: int(np.ceil(0.05 * len(y)))]
    return {
        "ap": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "recall_top5": float(positive[top].sum() / total),
        "recall": tp / total,
        "fpr": fp / (len(y) - total),
        "f1": 2 * tp / (total + tp + fp),
        "brier_x100": 100 * float(np.mean((y - p) ** 2)),
    }


def agreement(result: Prediction, exact):
    p = result.score
    widths = result.high - result.low
    error = np.abs(p - exact)
    violations = np.maximum(result.low - exact, exact - result.high)
    changed = (p >= result.threshold) != (exact >= result.threshold)
    resolved_flip = changed & (result.decision != -1)
    if np.max(violations) > 2e-9 or np.any(widths < 0):
        raise AssertionError("The exhaustive score lies outside its interval.")
    if np.any(resolved_flip & (np.abs(exact - result.threshold) > 2e-9)):
        raise AssertionError("A resolved decision is inconsistent with exhaustive scoring.")
    return {
        "flip": float(changed.mean()),
        "unresolved": float((result.decision == -1).mean()),
        "mean_width": float(widths.mean()),
        "score_mae": float(error.mean()),
        "trigger": float(result.triggered.mean()),
        "mean_visits": float(result.visits.mean()),
        "max_visits": int(result.visits.max()),
        "bound_violations": int((violations > 2e-9).sum()),
        "resolved_flips": int(resolved_flip.sum()),
    }


@dataclass
class OperatingPoint:
    calibration: Calibration
    tau: float
    calibration_fpr: float


def embed(fitted, x):
    values = torch.as_tensor(fitted.scale.apply(x), device=fitted.bank.device)
    return encode(fitted.encoder, values)


def infer(fitted, cfg, point, z):
    return predict(
        fitted.index,
        z.cpu().numpy(),
        fitted.prior,
        cfg.bandwidth,
        cfg.light,
        cfg.total,
        point.tau,
        cfg.width,
        point.calibration,
        stopping=cfg.stopping,
    )


def calibrate(fitted: Fitted, cfg: Config, data: Dataset, split: Split) -> OperatingPoint:
    rows = split.calibrate
    y = data.y[rows]
    z = embed(fitted, data.x[rows])
    raw = exhaustive(z, fitted.bank, fitted.labels, fitted.prior, cfg.bandwidth)
    transform = fit_calibration(raw, y)
    # Nested intervals keep all early, one-sided decisions unchanged at full depth.
    deep = predict(
        fitted.index,
        z.cpu().numpy(),
        fitted.prior,
        cfg.bandwidth,
        cfg.total,
        cfg.total,
        0.5,
        cfg.width,
        transform,
    )
    tau = threshold_at_fpr(y, deep.score, cfg.fpr)
    point = OperatingPoint(transform, tau, 0.0)
    routed = infer(fitted, cfg, point, z)
    rate = float(np.mean(routed.score[y == 0] >= tau))
    if rate > cfg.fpr + 1e-12:
        raise AssertionError("Calibration FPR exceeds the configured cap.")
    point.calibration_fpr = rate
    return point


def evaluate(fitted, cfg, point, x, y):
    z = embed(fitted, x)
    result = infer(fitted, cfg, point, z)
    exact = point.calibration.apply(
        exhaustive(z, fitted.bank, fitted.labels, fitted.prior, cfg.bandwidth)
    )
    metrics = ranking(y, result.score, point.tau)
    metrics.update(agreement(result, exact))
    encoder_macs = sum(
        m.weight.numel() for m in fitted.encoder.modules() if isinstance(m, torch.nn.Linear)
    )
    metrics["gmac"] = (encoder_macs + cfg.dimension * metrics["mean_visits"]) * 1e-9
    metrics["full_gmac"] = (encoder_macs + cfg.dimension * len(fitted.labels)) * 1e-9
    metrics.update({"full_" + k: v for k, v in ranking(y, exact, point.tau).items()})
    if metrics["max_visits"] > cfg.total:
        raise AssertionError("The access cap was exceeded.")
    return metrics, result, exact


@torch.inference_mode()
def benchmark(fitted, cfg, point, x, repeats=1000, warmup=100):
    """Measure single-query wall time, including encoding, transfer and output."""
    device = fitted.bank.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if repeats < 1 or warmup < 0:
        raise ValueError("Invalid timing settings.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = np.empty(repeats)
    deep = np.zeros(repeats, dtype=bool)
    for i in range(-warmup, repeats):
        j = i % len(x)
        sync()
        start = time.perf_counter_ns()
        output = infer(fitted, cfg, point, embed(fitted, x[j : j + 1]))
        _ = float(output.score[0])
        sync()
        if i >= 0:
            times[i] = (time.perf_counter_ns() - start) / 1e6
            deep[i] = output.triggered[0]
    return {
        "repeats": repeats,
        "warmup": warmup,
        "weighted_ms": float(times.mean()),
        "p95_ms": float(np.quantile(times, 0.95)),
        "trigger_fraction": float(deep.mean()),
        "light_ms": float(times[~deep].mean()) if (~deep).any() else None,
        "deep_ms": float(times[deep].mean()) if deep.any() else None,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
