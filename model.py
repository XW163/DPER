"""Neural embeddings, bounded kernel learning and two-stage optimization for DPER."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from data import Dataset, Scaling, Split
from routing import predict
from tree import BallTree


@dataclass(frozen=True)
class Config:
    bandwidth: float
    width: float
    total: int
    preservation: float
    light: int = 32
    cap: int = 2048
    consistency: float = 0.1
    margin: float = 0.02
    dimension: int = 32
    lr: float = 1e-3
    decay: float = 1e-4
    batch: int = 256
    teacher_epochs: int = 30
    epochs: int = 100
    patience: int = 15
    fpr: float = 0.01
    scaling: str = "robust"
    stopping: str = "budget"

    @classmethod
    def for_task(cls, task: str):
        if task == "pl":
            return cls(0.35, 0.08, 512, 0.3)
        if task == "v4":
            return cls(0.25, 0.06, 1024, 0.6)
        raise ValueError("Unknown task.")

    def __post_init__(self):
        if not np.isfinite(
            [
                self.bandwidth,
                self.width,
                self.lr,
                self.decay,
                self.margin,
                self.preservation,
                self.consistency,
                self.fpr,
            ]
        ).all():
            raise ValueError("Configuration values must be finite.")
        if self.stopping not in ("cap", "split", "budget"):
            raise ValueError("Invalid stopping policy.")
        if self.scaling not in ("standard", "robust"):
            raise ValueError("Invalid scaling policy.")
        if not (2 <= self.light <= self.total and self.light % 2 == self.total % 2 == 0):
            raise ValueError("Invalid access budgets.")
        if min(self.teacher_epochs, self.epochs, self.batch, self.dimension, self.patience) < 1:
            raise ValueError("Training sizes must be positive.")
        if not 0 <= self.fpr < 1 or not 0 <= self.width <= 1 or self.cap < 2:
            raise ValueError("Invalid calibration, width or index size.")
        if not 0.15 <= self.bandwidth <= 5.0 or self.lr <= 0:
            raise ValueError("Check bandwidth and learning rate.")
        if min(self.preservation, self.consistency, self.margin, self.decay) < 0:
            raise ValueError("Loss weights, margin and decay must be nonnegative.")

    def budgets(self):
        values = [self.light]
        while values[-1] < self.total:
            values.append(min(2 * values[-1], self.total))
        return tuple(values)


class Encoder(nn.Module):
    """Shared MLP for queries and historical rows."""

    def __init__(self, dimension=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(14, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, dimension)
        )

    def forward(self, x):
        return F.normalize(self.layers(x), dim=-1, eps=1e-8)


def full_logit(q, bank, labels, prior, bandwidth):
    """Log posterior odds under the Gaussian kernel in equation 1."""
    d2 = q.square().sum(1, keepdim=True) + bank.square().sum(1) - 2 * q @ bank.T
    log_kernel = d2.clamp_min(0) * (-0.5 / bandwidth**2)
    log_means = []
    for c in (0, 1):
        block = log_kernel[:, labels == c]
        if not block.size(1):
            raise ValueError("Both classes are required in the bank.")
        log_means.append(torch.logsumexp(block, dim=1) - np.log(block.size(1)))
    return log_means[1] - log_means[0] + np.log(prior / (1.0 - prior))


@torch.inference_mode()
def exhaustive(q, bank, labels, prior, bandwidth, chunk=256):
    """Block both axes to keep memory bounded for large company panels."""
    if not 0 < prior < 1 or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Invalid exhaustive index.")
    values = []
    bank = bank.double()
    y = torch.as_tensor(labels, device=bank.device)
    by_class = [bank[y == c] for c in (0, 1)]
    norm = [part.square().sum(1) for part in by_class]
    for query in q.double().split(chunk):
        means = []
        q2 = query.square().sum(1, keepdim=True)
        for keys, norms in zip(by_class, norm):
            mass = query.new_zeros(len(query))
            for block, b2 in zip(keys.split(8192), norms.split(8192)):
                d = torch.addmm(q2 + b2, query, block.T, alpha=-2)
                mass += d.clamp_min_(0).mul_(-0.5 / bandwidth**2).exp_().sum(1)
            means.append(mass / len(keys))
        pos = means[1] * prior
        values.append(pos / (pos + (1.0 - prior) * means[0]))
    return torch.cat(values).cpu().numpy()


def threshold_at_fpr(labels, scores, limit):
    """Lowest feasible threshold for >= decisions, including tied negative scores."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or not 0 <= limit < 1:
        raise ValueError("Invalid operating-point inputs.")
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected binary outcomes and probabilities.")
    neg = np.sort(scores[labels == 0].astype(np.float64))
    if not len(neg) or not np.any(labels == 1):
        raise ValueError("Threshold selection requires both classes.")
    allowed = int(np.floor(limit * len(neg)))
    return float(np.nextafter(neg[-allowed - 1], np.inf))


class BankSampler:
    """Exclude every firm in the query batch before sampling without replacement."""

    def __init__(self, labels, groups, cap):
        self.groups = groups
        self.cap = cap
        self.pools = [np.flatnonzero(labels == c) for c in (0, 1)]
        self.blocked = np.zeros(groups.max() + 1, dtype=bool)

    def draw(self, batch, rng):
        banned = self.groups[batch]
        self.blocked[banned] = True
        eligible = [p[~self.blocked[self.groups[p]]] for p in self.pools]
        self.blocked[banned] = False
        n0, n1 = map(len, eligible)
        if not min(n0, n1):
            raise ValueError("Query exclusion exhausted one class. Reduce the batch size.")
        k = min(self.cap, n0 + n1)
        k1 = np.clip(round(k * n1 / (n0 + n1)), max(1, k - n0), min(n1, k - 1))
        return np.concatenate(
            [rng.choice(p, size=m, replace=False) for p, m in zip(eligible, (k - k1, k1))]
        )


def differentiable_bounds(q, bank, labels, keys, prior, cfg, budget):
    """Freeze discrete choices, then differentiate through every running intersection."""
    tree = BallTree.build(bank.detach().cpu().numpy(), labels, keys, training=True)
    route = predict(
        tree,
        q.detach().cpu().numpy(),
        prior,
        cfg.bandwidth,
        budget,
        budget,
        0.5,
        cfg.width,
        record=True,
    )

    def tensor(a):
        return torch.as_tensor(a, device=q.device)

    nodes, parent = tensor(route.nodes), tensor(route.parents)
    mu, r = tree.geometry(bank.double())
    distance = torch.linalg.vector_norm(q.double()[:, None] - mu[nodes], dim=-1)
    factor = -0.5 / cfg.bandwidth**2
    weight = tensor(tree.weight)[nodes]
    lower = weight * torch.exp(factor * (distance + r[nodes]).square())
    upper = weight * torch.exp(factor * F.relu(distance - r[nodes]).square())
    klass = tensor(tree.label)[nodes[:, 2::2]]

    def intersect(parts, c, lower_side):
        initial = parts[:, c : c + 1]
        delta = parts[:, 2::2] + parts[:, 3::2] - parts.gather(1, parent)
        raw = initial + (delta * (klass == c)).cumsum(dim=1)
        path = torch.cat((initial, raw), dim=1)
        return path.amax(1) if lower_side else path.amin(1)

    l0, l1 = [intersect(lower, c, True).clamp_min(0) for c in (0, 1)]
    u0, u1 = [intersect(upper, c, False).clamp_min(0) for c in (0, 1)]
    lo = prior * l1 / (prior * l1 + (1 - prior) * u0).clamp_min(1e-32)
    hi = prior * u1 / (prior * u1 + (1 - prior) * l0).clamp_min(1e-32)
    # The pairwise tree sums supply the forward values. Prefix sums supply the gradients.
    return (tensor(route.low) + (lo - lo.detach()), tensor(route.high) + (hi - hi.detach()))


def losses(logits, target, teacher, tau, lo, hi, cfg, weights=None):
    """Weighted supervised, teacher-correct margin and stopped-target Bernoulli KL."""
    t, y = teacher.detach().double(), target.double()
    w = torch.ones_like(y) if weights is None else weights
    positive = t >= tau
    correct = positive == y.bool()
    margin = (0.5 * (t - tau).abs()).clamp_max(cfg.margin)
    gap = torch.where(positive, tau + margin - lo, hi - tau + margin)
    keep = (w * correct * F.relu(gap)).mean()
    p = logits.detach().double().sigmoid().clamp(1e-12, 1 - 1e-12)
    mid = ((lo + hi) / 2).clamp(1e-12, 1 - 1e-12)
    kl = p * (p.log() - mid.log()) + (1 - p) * (torch.log1p(-p) - torch.log1p(-mid))
    sup = F.binary_cross_entropy_with_logits(logits.double(), y, reduction="none")
    return (w * sup).mean(), keep, (w * kl).mean()


@torch.inference_mode()
def encode(model, x):
    return torch.cat([model(block) for block in x.split(8192)])


@dataclass
class Fitted:
    encoder: Encoder
    scale: Scaling
    bank: torch.Tensor
    labels: np.ndarray
    index: BallTree
    prior: float
    teacher_tau: float
    log: list[dict]
    epoch: int


def fit(data: Dataset, split: Split, cfg: Config, seed: int, device: str) -> Fitted:
    """Fit only on training rows and select the student using validation AP."""
    split.validate(data)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = split.fit
    scale = Scaling.fit(data.x[tr], cfg.scaling)

    def features(rows):
        return torch.as_tensor(scale.apply(data.x[rows]), device=device)

    x, val = features(tr), features(split.select)
    y = data.y[tr]
    labels = torch.as_tensor(y, device=device)
    prior = float(y.mean())
    sampler = BankSampler(y, data.group[tr], cfg.cap)
    model = Encoder(cfg.dimension).to(device)
    teacher = None
    tau = None
    budgets = cfg.budgets()
    history = []

    def optimizer_for(net):
        return torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)

    optimizer = optimizer_for(model)

    def train_epoch():
        model.train()
        totals = np.zeros(3)
        ordering = rng.permutation(len(tr))
        for start in range(0, len(tr), cfg.batch):
            batch = ordering[start : start + cfg.batch]
            keep = sampler.draw(batch, rng)
            optimizer.zero_grad(set_to_none=True)
            query_z, bank_z = model(x[batch]), model(x[keep])
            logits = full_logit(query_z, bank_z, labels[keep], prior, cfg.bandwidth)
            if teacher is None:
                loss = F.binary_cross_entropy_with_logits(logits, labels[batch].float())
                totals[0] += loss.detach().item() * len(batch)
            else:
                with torch.no_grad():
                    t = full_logit(
                        teacher[batch], teacher[keep], labels[keep], prior, cfg.bandwidth
                    ).sigmoid()
                budget = int(rng.choice(budgets))
                lo, hi = differentiable_bounds(
                    query_z, bank_z, y[keep], tr[keep], prior, cfg, budget
                )
                terms = losses(logits, labels[batch], t, tau, lo, hi, cfg)
                loss = terms[0] + cfg.preservation * terms[1] + cfg.consistency * terms[2]
                totals[:] += torch.stack(terms).detach().cpu().numpy() * len(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        return (totals / len(tr)).tolist()

    for _ in range(cfg.teacher_epochs):
        train_epoch()
    model.eval()
    teacher = encode(model, x)
    raw = exhaustive(encode(model, val), teacher, y, prior, cfg.bandwidth)
    tau = threshold_at_fpr(data.y[split.select], raw, cfg.fpr)
    optimizer = optimizer_for(model)
    best_ap, best, best_epoch = -np.inf, None, 0
    for epoch in range(1, cfg.epochs + 1):
        sup, keep, kl = train_epoch()
        model.eval()
        bank = encode(model, x)
        tree = BallTree.build(bank.cpu().numpy(), y, tr)
        outputs = predict(
            tree,
            encode(model, val).cpu().numpy(),
            prior,
            cfg.bandwidth,
            cfg.light,
            cfg.total,
            tau,
            cfg.width,
            stopping=cfg.stopping,
        )
        ap = float(average_precision_score(data.y[split.select], outputs.score))
        history.append(
            {
                "epoch": epoch,
                "supervised": sup,
                "preservation": keep,
                "consistency": kl,
                "val_ap": ap,
                "mean_visits": float(outputs.visits.mean()),
            }
        )
        if ap > best_ap:
            best_ap, best, best_epoch = ap, copy.deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best)
    model.eval()
    bank = encode(model, x)
    index = BallTree.build(bank.cpu().numpy(), y, tr)
    return Fitted(model, scale, bank, y, index, prior, tau, history, best_epoch)
