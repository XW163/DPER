"""Numerical, partitioning and end-to-end tests for DPER."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data import PL_COLUMNS, Dataset, Scaling, Split, partitions, ratios
from evaluation import agreement, calibrate, embed, evaluate, fit_calibration, infer
from model import (
    BankSampler,
    Config,
    differentiable_bounds,
    exhaustive,
    fit,
    full_logit,
    losses,
    threshold_at_fpr,
)
from routing import Calibration, Prediction, predict
from run import main, restore, save
from tree import BallTree


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def panel():
    rng = np.random.default_rng(18)
    groups = np.repeat(np.arange(200), 3)
    country = (groups // 50).astype(int)
    y = ((groups % 5 == 2) & (np.arange(len(groups)) % 3 == 0)).astype(int)
    x = rng.normal(size=(len(y), 7))
    x[:, 0] += 1.5 * y
    x[::19, 2] = np.nan
    return Dataset(x, y, groups, country, PL_COLUMNS, "v4", np.arange(200) + 1000)


class DataTests(unittest.TestCase):
    def test_no_firm_overlap_or_reused_holdout(self):
        d = panel()
        fixed = next(partitions(d))
        folds = list(partitions(d, folds=5))
        assessed = np.concatenate([s.assess for s in folds])
        np.testing.assert_array_equal(
            np.sort(assessed), np.setdiff1d(np.arange(len(d.y)), fixed.assess)
        )
        for split in folds:
            split.validate(d)
            for rows in vars(split).values():
                self.assertFalse(np.isin(d.group[rows], d.group[fixed.assess]).any())
        with self.assertRaises(ValueError):
            Split(fixed.fit, fixed.select, fixed.select, fixed.assess).validate(d)

    def test_scaling_and_masks(self):
        d = panel()
        x = d.x.copy()
        x[0, 1] = np.inf
        x[:, 3] = 9.0
        for mode in ("standard", "robust"):
            scale = Scaling.fit(x[:200], mode)
            z = scale.apply(x)
            self.assertEqual(z.shape, (600, 14))
            self.assertTrue(np.isfinite(z).all())
            self.assertTrue(np.abs(z[:, :7]).max() <= 5)
            np.testing.assert_array_equal(z[:, 7:], ~np.isfinite(x))
            self.assertTrue((z[:, :7][~np.isfinite(x)] == 0).all())
            x[300:, 5] += 1e5
            np.testing.assert_array_equal(Scaling.fit(x[:200], mode).center, scale.center)
        with self.assertRaises(ValueError):
            ratios(pd.DataFrame(), PL_COLUMNS[:-1] + ("main_label",))

    def test_without_replacement_and_exclusion(self):
        d = panel()
        draw = BankSampler(d.y, d.group, 85)
        rng = np.random.default_rng(4)
        for _ in range(10):
            query = rng.choice(len(d.y), 41, replace=False)
            rows = draw.draw(query, rng)
            self.assertEqual(len(np.unique(rows)), 85)
            self.assertFalse(np.isin(d.group[rows], d.group[query]).any())
            self.assertEqual(set(d.y[rows]), {0, 1})


class BoundTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.z = unit(rng.normal(size=(25, 6)))
        self.q = unit(rng.normal(size=(18, 6)))
        self.y = (np.arange(25) % 6 == 0).astype(int)
        self.tree = BallTree.build(self.z, self.y)
        self.pi = self.y.mean()
        self.h = 0.35
        self.g = Calibration(1.7, -0.35)
        k = np.exp(-np.square(self.q[:, None] - self.z).sum(-1) / (2 * self.h**2))
        self.p = k[:, self.y == 1].sum(1) / k.sum(1)

    def route(self, light, total, stopping="cap"):
        return predict(
            self.tree, self.q, self.pi, self.h, light, total, 0.28, 0.15, self.g, stopping=stopping
        )

    def test_direct_kernel_and_blocked_evaluation(self):
        q, b, y = map(torch.as_tensor, (self.q, self.z, self.y))
        p = exhaustive(q, b, self.y, self.pi, self.h, chunk=3)
        np.testing.assert_allclose(self.p, p, atol=2e-14)
        np.testing.assert_allclose(
            full_logit(q, b, y, self.pi, self.h).sigmoid(), self.p, atol=2e-14
        )

    def test_ball_membership_and_geometry(self):
        tree = BallTree.build(self.z, self.y, training=True)
        mu, rad = tree.geometry(torch.tensor(self.z))
        np.testing.assert_allclose(mu, tree.center, atol=1e-14)
        np.testing.assert_allclose(rad, tree.radius, atol=1e-14)
        for parent in np.flatnonzero(tree.left >= 0):
            child = tree.left[parent]
            self.assertAlmostEqual(tree.weight[parent], tree.weight[child : child + 2].sum())
        owners, rows = tree.membership
        dist = np.linalg.norm(self.z[rows] - tree.center[owners], axis=1)
        self.assertTrue((dist <= tree.radius[owners] + 1e-13).all())

    def test_all_budgets_and_full_expansion(self):
        truth = self.g.apply(self.p)
        low, high = 0, 1
        for n in range(2, 2 * len(self.y), 2):
            out = self.route(n, n)
            self.assertTrue((out.low >= low - 1e-13).all())
            self.assertTrue((out.high <= high + 1e-13).all())
            self.assertTrue((out.visits == n).all())
            self.assertTrue((np.abs(out.score - truth) <= (out.high - out.low) / 2 + 1e-13).all())
            self.assertEqual(agreement(out, truth)["resolved_flips"], 0)
            low, high = out.low, out.high
        np.testing.assert_allclose(low, truth, atol=2e-14)
        np.testing.assert_allclose(high, truth, atol=2e-14)
        self.assertEqual(self.route(64, 128).visits.max(), 48)

    def test_frontier_priority_against_direct_search(self):
        tree = self.tree
        point = self.q[0]
        d = np.linalg.norm(tree.center - point, axis=1)
        lower = tree.weight * np.exp(-0.5 * ((d + tree.radius) / self.h) ** 2)
        upper = tree.weight * np.exp(-0.5 * (np.maximum(d - tree.radius, 0) / self.h) ** 2)
        route = predict(tree, self.q[:1], self.pi, self.h, 42, 42, 0.28, 0.15, record=True)
        frontier = {0, 1}
        u = upper[:2].copy()
        for step, parent_slot in enumerate(route.parents[0]):
            eligible = [i for i in frontier if tree.left[i] >= 0]

            def priority(i):
                return u[1 - tree.label[i]] * (upper[i] - lower[i]) / 2

            winner = max(eligible, key=priority)
            parent = route.nodes[0, parent_slot]
            self.assertIn(parent, eligible)
            self.assertAlmostEqual(priority(parent), priority(winner), places=13)
            kids = [tree.left[parent], tree.left[parent] + 1]
            np.testing.assert_array_equal(route.nodes[0, 2 * step + 2 : 2 * step + 4], kids)
            frontier.remove(parent)
            frontier.update(kids)
            c = tree.label[parent]
            u[c] = min(u[c], sum(upper[i] for i in frontier if tree.label[i] == c))

    def test_trigger_reuse_and_stopping(self):
        light = self.route(12, 12)
        forced = self.route(12, 42)
        adaptive = self.route(12, 42, stopping="split")
        trigger = (light.decision < 0) | ((light.high - light.low) > 0.15)
        np.testing.assert_array_equal(forced.triggered, trigger)
        np.testing.assert_array_equal(forced.visits, np.where(trigger, 42, 12))
        np.testing.assert_array_equal(forced.score >= 0.28, adaptive.score >= 0.28)
        self.assertTrue(np.all(adaptive.visits <= forced.visits))
        stop = adaptive.visits < 42
        self.assertTrue(np.all(adaptive.decision[stop] != -1))
        self.assertTrue(np.all((adaptive.high - adaptive.low)[stop] <= 0.15))

    def test_ties_and_singletons(self):
        z = np.repeat(self.q[:1], 8, axis=0)
        y = np.arange(8) == 0
        keys = np.arange(8)[::-1].copy()
        tree = BallTree.build(z, y, keys)
        result = predict(tree, z, 0.125, 0.25, 2, 32, 0.125, 0.01)
        np.testing.assert_allclose(result.score, 0.125, atol=1e-15)
        self.assertTrue((result.decision == 1).all())
        self.assertTrue((result.visits == 2).all())
        with self.assertRaises(ValueError):
            self.route(3, 42)

    def test_decision_boundaries(self):
        p = Prediction(
            np.array([0.1, 0.2, 0.3]),
            np.array([0.2, 0.3, 0.5]),
            np.full(3, 32),
            np.zeros(3, bool),
            0.3,
        )
        np.testing.assert_array_equal(p.decision, [0, -1, 1])


class LearningTests(unittest.TestCase):
    def test_calibration_and_tied_scores(self):
        cal = fit_calibration(np.array([0.01, 0.1, 0.4, 0.7, 0.9]), [0, 1, 0, 0, 1])
        transformed = cal.apply(np.linspace(0, 1, 21))
        self.assertEqual(transformed[0], 0)
        self.assertEqual(transformed[-1], 1)
        self.assertTrue((np.diff(transformed) > 0).all())
        y = np.array([0, 0, 0, 0, 1, 1])
        s = np.array([0.1, 0.5, 0.5, 0.8, 0.5, 0.9])
        tau = threshold_at_fpr(y, s, 0.25)
        self.assertEqual(tau, np.nextafter(0.5, 1.0))
        self.assertEqual((s[y == 0] >= tau).sum(), 1)
        self.assertGreater(threshold_at_fpr(y, np.ones(6), 0), 1.0)

    def test_margin_mask_and_gradient_paths(self):
        cfg = Config.for_task("pl")
        logits = torch.tensor([-1.0, 1.0, 1.0, -1.0], requires_grad=True)
        y = torch.tensor([0, 1, 0, 1])
        teacher = torch.tensor([0.1, 0.9, 0.7, 0.2], requires_grad=True)
        lo = torch.tensor([0.1, 0.4, 0.2, 0.3], requires_grad=True)
        hi = torch.tensor([0.6, 0.8, 0.9, 0.8], requires_grad=True)
        sup, keep, kl = losses(logits, y, teacher, 0.5, lo, hi, cfg)
        self.assertAlmostEqual(keep.item(), 0.06, places=6)
        self.assertAlmostEqual(
            sup.item(), F.binary_cross_entropy_with_logits(logits, y.float()).item(), places=6
        )
        kl.backward(retain_graph=True)
        self.assertIsNone(logits.grad)
        self.assertIsNone(teacher.grad)
        self.assertGreater(lo.grad.abs().sum().item(), 0)
        grads = torch.autograd.grad(keep, (lo, hi))
        for g in grads:
            self.assertTrue((g[2:] == 0).all())
        self.assertTrue(kl.item() >= 0)

    def test_gradients_at_partial_and_full_budgets(self):
        rng = np.random.default_rng(23)
        bank = torch.tensor(unit(rng.normal(size=(10, 4))), requires_grad=True)
        q = torch.tensor(unit(rng.normal(size=(3, 4))), requires_grad=True)
        y = np.arange(10) % 2
        cfg = Config.for_task("pl")

        def endpoints(query, z, budget):
            return differentiable_bounds(query, z, y, np.arange(10), 0.5, cfg, budget)

        lo, hi = endpoints(q, bank, 8)
        a, b = torch.autograd.grad((lo + hi).sum(), (q, bank))
        for g in (a, b):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum(), 0.0)
        # The split order is locally constant for these perturbed coordinates.
        dq = torch.zeros_like(q)
        dq[0, 1] = 1e-6
        diff = (
            sum(endpoints(q + dq, bank, 8)).sum() - sum(endpoints(q - dq, bank, 8)).sum()
        ) / 2e-6
        self.assertAlmostEqual(diff.item(), a[0, 1].item(), places=5)
        left, right = endpoints(q, bank, 18)
        precise = full_logit(q, bank, torch.tensor(y), 0.5, cfg.bandwidth).sigmoid()
        torch.testing.assert_close(precise, left)
        torch.testing.assert_close(precise, right)
        grad = torch.autograd.grad(((left + right) / 2).sum(), (q, bank))
        direct = torch.autograd.grad(precise.sum(), (q, bank))
        for g1, g2 in zip(grad, direct):
            torch.testing.assert_close(g1, g2, rtol=1e-7, atol=1e-9)

    def test_budget_checkpoints(self):
        rng = np.random.default_rng(710)
        z = unit(rng.normal(size=(80, 6)))
        q = unit(rng.normal(size=(48, 6)))
        tree = BallTree.build(z, np.arange(80) % 2)
        cfg = replace(Config.for_task("pl"), light=8, total=110)
        self.assertEqual(cfg.budgets(), (8, 16, 32, 64, 110))
        outputs = [
            predict(tree, q, 0.5, 0.35, cfg.light, cfg.total, 0.5, 0.6, stopping=policy)
            for policy in ("split", "budget", "cap")
        ]
        split, budget, cap = outputs
        self.assertTrue(np.isin(budget.visits, cfg.budgets()).all())
        self.assertTrue((split.visits <= budget.visits).all())
        self.assertTrue((budget.visits <= cap.visits).all())
        for out in outputs:
            np.testing.assert_array_equal(out.score >= 0.5, cap.score >= 0.5)
            self.assertTrue((out.low <= cap.low + 1e-13).all())
            self.assertTrue((out.high >= cap.high - 1e-13).all())

    def test_fit_calibrate_checkpoint_and_csv(self):
        d = panel()
        split = next(partitions(d))
        cfg = replace(
            Config.for_task("v4"),
            batch=24,
            teacher_epochs=1,
            epochs=1,
            light=8,
            total=32,
            cap=64,
            dimension=8,
        )
        fitted = fit(d, split, cfg, 11, "cpu")
        point = calibrate(fitted, cfg, d, split)
        self.assertLessEqual(point.calibration_fpr, cfg.fpr)
        rows = split.assess
        scores, result, _ = evaluate(fitted, cfg, point, d.x[rows], d.y[rows])
        self.assertEqual(scores["bound_violations"], 0)
        self.assertEqual(scores["resolved_flips"], 0)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            save(path, fitted, point, cfg, d, split)
            net, conf, op, columns, firms = restore(path)
            again = infer(net, conf, op, embed(net, d.x[rows]))
            np.testing.assert_array_equal(result.score, again.score)
            np.testing.assert_array_equal(result.visits, again.visits)
            frame = pd.DataFrame(d.x[rows], columns=columns)
            frame["emis_id"] = d.firm_ids[d.group[rows]]
            source, output = Path(root) / "cases.csv", Path(root) / "pred.csv"
            frame.to_csv(source, index=False)
            cmd = ["score", "--checkpoint", str(path), "--data", str(source), "--out", str(output)]
            main(cmd)
            np.testing.assert_allclose(pd.read_csv(output)["score"], result.score, atol=1e-10)
            frame.loc[0, "emis_id"] = firms[0]
            frame.to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, "outside"):
                main(cmd[:-1] + [str(Path(root) / "other.csv")])


if __name__ == "__main__":
    unittest.main()
