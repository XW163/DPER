"""Deterministic class-conditional ball trees and differentiable node geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class BallTree:
    center: np.ndarray
    radius: np.ndarray
    weight: np.ndarray
    label: np.ndarray
    left: np.ndarray
    size: np.ndarray
    extreme: np.ndarray
    membership: tuple[np.ndarray, np.ndarray] | None

    @classmethod
    def build(cls, embeddings, labels, row_ids=None, *, training=False):
        """Split at the median along the largest variance axis, with fixed tie order."""
        z = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels)
        n = len(y)
        if z.ndim != 2 or len(z) != n or y.ndim != 1 or not np.isfinite(z).all():
            raise ValueError("Invalid embeddings or labels.")
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("The index must contain both classes.")
        keys = np.arange(n) if row_ids is None else np.asarray(row_ids)
        if keys.shape != (n,) or len(np.unique(keys)) != n:
            raise ValueError("Each index row needs a unique key.")
        count = 2 * n - 2
        centers = np.empty((count, z.shape[1]), dtype=np.float64)
        radii = np.zeros(count)
        sizes = np.empty(count, dtype=np.int64)
        far = np.empty_like(sizes)
        left = np.full_like(sizes, -1)
        labels = np.empty(count, dtype=np.int8)
        members, owners = [], []
        cursor = 2
        for c in (0, 1):
            roots = np.flatnonzero(y == c)
            level = {len(roots): [(np.array([c]), roots[None, :])]}
            while level:
                new_level = {}
                for length, packs in level.items():
                    nodes = np.concatenate([p[0] for p in packs])
                    ids = np.concatenate([p[1] for p in packs], axis=0)
                    sizes[nodes], labels[nodes] = length, c
                    if training:
                        owners.append(np.repeat(nodes, length))
                        members.append(ids.ravel())
                    if length == 1:
                        far[nodes] = ids[:, 0]
                        centers[nodes] = z[ids[:, 0]]
                        continue
                    points = z[ids]
                    mu = points.mean(axis=1)
                    centers[nodes] = mu
                    offsets = points - mu[:, None, :]
                    sq = np.einsum("ijk,ijk->ij", offsets, offsets)
                    row = np.arange(len(nodes))
                    extreme = sq.argmax(axis=1)
                    radii[nodes] = np.sqrt(sq[row, extreme])
                    far[nodes] = ids[row, extreme]
                    axis = np.einsum("ijk,ijk->ik", offsets, offsets).argmax(axis=1)
                    coords = points[row, :, axis]
                    perm = np.lexsort((keys[ids], coords), axis=1)
                    ordered = np.take_along_axis(ids, perm, axis=1)
                    del points, offsets, coords, sq
                    first = cursor + 2 * row
                    left[nodes] = first
                    cursor += 2 * len(nodes)
                    mid = length // 2
                    for child, subset in ((first, ordered[:, :mid]), (first + 1, ordered[:, mid:])):
                        new_level.setdefault(subset.shape[1], []).append((child, subset))
                level = new_level
        if cursor != count:
            raise RuntimeError("Corrupt tree topology.")
        membership = (np.concatenate(owners), np.concatenate(members)) if training else None
        return cls(centers, radii, sizes / sizes[labels], labels, left, sizes, far, membership)

    def geometry(self, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiate centroids and the active maximum-radius constraint."""
        if self.membership is None:
            raise RuntimeError("Geometry gradients require a training tree.")

        def indices(a):
            return torch.as_tensor(a, device=bank.device, dtype=torch.long)

        owners, members = map(indices, self.membership)
        totals = bank.new_zeros((len(self.size), bank.size(1)))
        totals.index_add_(0, owners, bank[members])
        means = totals / indices(self.size)[:, None]
        radii = torch.linalg.vector_norm(bank[indices(self.extreme)] - means, dim=1)
        return means, radii
