"""Monkey Algorithm course project: budget-controlled benchmark experiments.

Python >= 3.10
Dependencies: numpy, scipy
Run: python monkey_project.py

This is an educational bounded-minimization implementation inspired by
Zhao & Tang (2008). The climb operation uses an SPSA-style pseudo-gradient;
it should not be interpreted as an exact reproduction of every detail of
the original paper.

All four methods use population size 20 and a maximum of 2,000
objective-function calls per run. The Monkey Algorithm continues its search
until the budget is exhausted; its step size is scheduled against the fraction
of the evaluation budget consumed. The returned evaluation count is recorded
for every run.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.stats import wilcoxon

Objective = Callable[[np.ndarray], float]

# ------------------------- Benchmark functions -------------------------
def sphere(x: np.ndarray) -> float:
    return float(np.sum(x * x))


def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))


def ackley(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    d = len(x)
    return float(
        -20 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / d))
        - np.exp(np.sum(np.cos(2 * np.pi * x)) / d)
        + 20 + np.e
    )


def rosenbrock(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2))


def griewank(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    i = np.sqrt(np.arange(1, len(x) + 1))
    return float(np.sum(x * x) / 4000 - np.prod(np.cos(x / i)) + 1)


FUNCS: dict[str, Objective] = {
    "Sphere": sphere,
    "Rastrigin": rastrigin,
    "Ackley": ackley,
    "Rosenbrock": rosenbrock,
    "Griewank": griewank,
}


@dataclass
class Budget:
    objective: Objective
    limit: int
    calls: int = 0

    def evaluate(self, x: np.ndarray) -> float | None:
        if self.calls >= self.limit:
            return None
        self.calls += 1
        return float(self.objective(x))

    def fill_with_best(self, best_value: float, best_x: np.ndarray) -> float:
        """Count any unused budget by re-evaluating the best known point."""
        while self.calls < self.limit:
            value = self.evaluate(best_x)
            if value is not None:
                best_value = min(best_value, value)
        return best_value


def monkey(
    obj: Objective,
    dim: int = 10,
    population: int = 20,
    budget_size: int = 2000,
    climb_steps: int = 3,
    a_max: float = 0.001,
    a_min: float = 0.001,
    eyesight: float = 0.5,
    seed: int = 1,
) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    lo, hi = -5.12, 5.12
    budget = Budget(obj, budget_size)
    X = rng.uniform(lo, hi, (population, dim))
    values = []
    for x in X:
        v = budget.evaluate(x)
        if v is None:
            break
        values.append(v)
    if not values:
        return float("inf"), budget.calls
    # All runs use population <= budget, so initialization is complete.
    F = np.asarray(values)
    best_idx = int(np.argmin(F))
    best_value, best_x = float(F[best_idx]), X[best_idx].copy()
    # Continue search until the objective-evaluation budget is exhausted.
    # The step schedule is tied to the fraction of the budget actually used,
    # rather than a fixed number of outer cycles that may never be completed.
    while budget.calls < budget.limit:
        # Climb: SPSA-style pseudo-gradient approximation.
        for i in range(population):
            for _ in range(climb_steps):
                if budget.calls + 3 > budget.limit:
                    break
                progress = budget.calls / budget.limit
                step = a_max - (a_max - a_min) * progress
                delta = rng.choice([-1.0, 1.0], size=dim) * max(step, 1e-12)
                xp = np.clip(X[i] + delta, lo, hi)
                xm = np.clip(X[i] - delta, lo, hi)
                fp = budget.evaluate(xp)
                fm = budget.evaluate(xm)
                if fp is None or fm is None:
                    break
                pseudo_grad = (fp - fm) / (2 * delta)
                y = np.clip(X[i] - step * np.sign(pseudo_grad), lo, hi)
                fy = budget.evaluate(y)
                if fy is None:
                    break
                if fy < F[i]:
                    X[i], F[i] = y, fy
                    if fy < best_value:
                        best_value, best_x = float(fy), y.copy()
            if budget.calls >= budget.limit:
                break

        # Watch-jump: bounded attempts to find an improved position.
        for i in range(population):
            if budget.calls >= budget.limit:
                break
            for _ in range(12):
                y = np.clip(X[i] + rng.uniform(-eyesight, eyesight, dim), lo, hi)
                fy = budget.evaluate(y)
                if fy is None:
                    break
                if fy < F[i]:
                    X[i], F[i] = y, fy
                    if fy < best_value:
                        best_value, best_x = float(fy), y.copy()
                    # Follow a successful jump with a short climb.
                    for _ in range(climb_steps):
                        if budget.calls + 3 > budget.limit:
                            break
                        progress = budget.calls / budget.limit
                        step = a_max - (a_max - a_min) * progress
                        delta = rng.choice([-1.0, 1.0], size=dim) * max(step, 1e-12)
                        fp = budget.evaluate(np.clip(X[i] + delta, lo, hi))
                        fm = budget.evaluate(np.clip(X[i] - delta, lo, hi))
                        if fp is None or fm is None:
                            break
                        grad = (fp - fm) / (2 * delta)
                        z = np.clip(X[i] - step * np.sign(grad), lo, hi)
                        fz = budget.evaluate(z)
                        if fz is None:
                            break
                        if fz < F[i]:
                            X[i], F[i] = z, fz
                            if fz < best_value:
                                best_value, best_x = float(fz), z.copy()
                    break
            if budget.calls >= budget.limit:
                break

        # Somersault toward the population barycentre.
        if budget.calls < budget.limit:
            pivot = np.mean(X, axis=0)
            for i in range(population):
                if budget.calls >= budget.limit:
                    break
                alpha = rng.uniform(-1, 1)
                y = np.clip(X[i] + alpha * (pivot - X[i]), lo, hi)
                fy = budget.evaluate(y)
                if fy is None:
                    break
                if fy < F[i]:
                    X[i], F[i] = y, fy
                    if fy < best_value:
                        best_value, best_x = float(fy), y.copy()

    # The search operators consume the full budget; no artificial re-evaluation
    # of the incumbent is needed to pad the evaluation count.
    return float(best_value), budget.calls


def pso(
    obj: Objective, dim: int = 10, population: int = 20,
    budget_size: int = 2000, seed: int = 1,
) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    lo, hi = -5.12, 5.12
    budget = Budget(obj, budget_size)
    X = rng.uniform(lo, hi, (population, dim))
    V = np.zeros_like(X)
    vals = np.array([budget.evaluate(x) for x in X], dtype=float)
    P, PF = X.copy(), vals.copy()
    j = int(np.argmin(PF))
    g, gv = P[j].copy(), float(PF[j])
    while budget.calls < budget.limit:
        V = 0.729 * V + 1.494 * rng.random((population, dim)) * (P - X) + 1.494 * rng.random((population, dim)) * (g - X)
        X = np.clip(X + V, lo, hi)
        for i in range(population):
            if budget.calls >= budget.limit:
                break
            value = budget.evaluate(X[i])
            if value is not None and value < PF[i]:
                P[i], PF[i] = X[i].copy(), value
                if value < gv:
                    g, gv = X[i].copy(), float(value)
    gv = budget.fill_with_best(gv, g)
    return float(gv), budget.calls


def ga(
    obj: Objective, dim: int = 10, population: int = 20,
    budget_size: int = 2000, seed: int = 1,
) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    lo, hi = -5.12, 5.12
    budget = Budget(obj, budget_size)
    X = rng.uniform(lo, hi, (population, dim))
    vals = np.array([budget.evaluate(x) for x in X], dtype=float)
    best_idx = int(np.argmin(vals))
    best_value, best_x = float(vals[best_idx]), X[best_idx].copy()
    children, child_values = [], []
    while budget.calls < budget.limit:
        # Tournament selection, uniform crossover and Gaussian mutation.
        ids = rng.integers(population, size=4)
        p1 = X[ids[np.argmin(vals[ids])]]
        ids = rng.integers(population, size=4)
        p2 = X[ids[np.argmin(vals[ids])]]
        child = np.where(rng.random(dim) < 0.5, p1, p2).copy()
        mask = rng.random(dim) < (1.0 / dim)
        child[mask] += rng.normal(0, 1, int(mask.sum()))
        child = np.clip(child, lo, hi)
        value = budget.evaluate(child)
        if value is None:
            break
        children.append(child)
        child_values.append(value)
        if value < best_value:
            best_value, best_x = float(value), child.copy()
        if len(children) == population:
            # Elitist generational replacement.
            combined_X = np.vstack([X, np.asarray(children)])
            combined_vals = np.concatenate([vals, np.asarray(child_values)])
            keep = np.argsort(combined_vals)[:population]
            X, vals = combined_X[keep].copy(), combined_vals[keep].copy()
            children, child_values = [], []
    best_value = budget.fill_with_best(best_value, best_x)
    return float(best_value), budget.calls


def build_outputs() -> None:
    dim = 10
    population = 20
    budget_size = 2000
    runs = 30
    base_seed = 20261128
    algorithms = ("MA", "Adaptive-MA", "PSO", "GA")
    rows: list[list[object]] = []

    for fname, fn in FUNCS.items():
        for run in range(runs):
            seed = base_seed + run
            results = {
                "MA": monkey(fn, dim, population, budget_size, a_max=0.001, a_min=0.001, seed=seed),
                "Adaptive-MA": monkey(fn, dim, population, budget_size, a_max=0.01, a_min=0.001, seed=seed),
                "PSO": pso(fn, dim, population, budget_size, seed),
                "GA": ga(fn, dim, population, budget_size, seed),
            }
            for alg in algorithms:
                best_value, calls = results[alg]
                rows.append([fname, run + 1, seed, alg, best_value, calls])

    results_path = Path("monkey_results.csv")
    with results_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "run", "seed", "algorithm", "best_value", "function_evaluations"])
        writer.writerows(rows)

    # Summaries and paired Wilcoxon tests are computed from the raw results.
    summary_rows = []
    stats_rows = []
    for fname in FUNCS:
        for alg in algorithms:
            vals = np.array([r[4] for r in rows if r[0] == fname and r[3] == alg], dtype=float)
            fes = np.array([r[5] for r in rows if r[0] == fname and r[3] == alg], dtype=float)
            summary_rows.append([
                fname, alg, float(np.min(vals)), float(np.median(vals)),
                float(np.mean(vals)), float(np.std(vals, ddof=1)), len(vals), float(np.mean(fes))
            ])
        ma = np.array([r[4] for r in rows if r[0] == fname and r[3] == "MA"], dtype=float)
        adaptive = np.array([r[4] for r in rows if r[0] == fname and r[3] == "Adaptive-MA"], dtype=float)
        try:
            p_value = float(wilcoxon(ma, adaptive, alternative="two-sided").pvalue)
        except ValueError:
            p_value = 1.0
        stats_rows.append([fname, "MA vs Adaptive-MA", p_value])

    with Path("monkey_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "algorithm", "best", "median", "mean", "std", "runs", "mean_FEs"])
        writer.writerows(summary_rows)

    with Path("monkey_stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "comparison", "wilcoxon_p_raw"])
        writer.writerows(stats_rows)

    print("Finished. Generated monkey_results.csv, monkey_summary.csv, and monkey_stats.csv")
    print(f"Configuration: dimension={dim}, population={population}, runs={runs}, budget={budget_size}")
    print("The Monkey Algorithm step schedule is tied to consumed evaluations.")


if __name__ == "__main__":
    build_outputs()
