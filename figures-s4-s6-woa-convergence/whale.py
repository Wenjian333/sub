from __future__ import annotations

from collections.abc import Callable

import numpy as np


class Whale:
    def __init__(
        self,
        objective: Callable[..., float],
        bounds: list[tuple[float, float]],
        population: int,
        generations: int,
        seed: int = 42,
    ) -> None:
        self.objective = objective
        self.bounds = np.asarray(bounds, dtype=float)
        self.population = population
        self.generations = generations
        self.random = np.random.default_rng(seed)
        self.solutions = self.random.uniform(
            self.bounds[:, 0], self.bounds[:, 1], size=(population, len(bounds))
        )
        self.history: list[dict[str, float]] = []

    def constrain(self, values: np.ndarray) -> np.ndarray:
        return np.clip(values, self.bounds[:, 0], self.bounds[:, 1])

    def run(self) -> np.ndarray:
        best = self.solutions[0].copy()
        bestfitness = float("inf")
        for generation in range(self.generations):
            fitness = np.array([self.objective(*solution) for solution in self.solutions])
            index = int(np.argmin(fitness))
            if float(fitness[index]) < bestfitness:
                bestfitness = float(fitness[index])
                best = self.solutions[index].copy()
            self.history.append(
                {
                    "generation": generation + 1,
                    "fitness": bestfitness,
                    "encoder": float(best[0]),
                    "decoder": float(best[1]),
                    "steps": float(best[2]),
                    "batch": float(best[3]),
                }
            )
            a = 2 * (1 - (generation + 1) / max(self.generations, 1))
            updated = [best.copy()]
            for solution in self.solutions[1:]:
                if self.random.random() > 0.5:
                    vector = 2 * a * self.random.random(len(best)) - a
                    if np.linalg.norm(vector) < 1:
                        distance = np.linalg.norm(2 * self.random.random(len(best)) * best - solution)
                        candidate = best - vector * distance
                    else:
                        reference = self.solutions[self.random.integers(self.population)]
                        distance = np.linalg.norm(2 * self.random.random(len(best)) * reference - solution)
                        candidate = reference - vector * distance
                else:
                    distance = np.linalg.norm(best - solution)
                    spiral = self.random.uniform(-1, 1, len(best))
                    candidate = distance * np.exp(spiral) * np.cos(2 * np.pi * spiral) + best
                updated.append(self.constrain(candidate))
            self.solutions = np.stack(updated)
            print("generation", generation + 1, "fitness", bestfitness)
        return best
