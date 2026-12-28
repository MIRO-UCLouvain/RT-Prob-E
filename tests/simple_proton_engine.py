"""A small proton dose engine for the tests: a formula instead of particles, so that a dose takes milliseconds.

Every beam runs along a grid axis. The energies are chosen per ray for the CT without errors, as in a real plan. A setup
error then moves the rays over the tissue, and a density error changes the depth at which they stop.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates

from Probabilistic_Evaluation.dose import ProtonDoseEngine, water_equivalent_depth


class SimpleProtonEngine(ProtonDoseEngine):
    def __init__(self, stopping_power, target, spacing, directions, prescribed=60.0, water_in_front=0.0, margin=3.0, scatter=3.0):
        self.beam_directions = np.asarray(directions, dtype=float)
        self.spacing = np.asarray(spacing, dtype=float)
        self.scatter, self.prescribed, self.calls = scatter, prescribed, 0
        self._depth = np.stack([water_equivalent_depth(stopping_power, spacing, d) + water_in_front * (stopping_power.max() > 0) for d in self.beam_directions])
        self._rays = []
        for b, d in enumerate(self.beam_directions):
            axis = int(np.argmax(np.abs(d)))
            inside = target > 0.5
            hit = inside.any(axis=axis)
            first = np.where(inside, self._depth[b], np.inf).min(axis=axis)
            last = np.where(inside, self._depth[b], -np.inf).max(axis=axis)
            nearest = distance_transform_edt(~hit, return_distances=False, return_indices=True)  # rays next to the target take its edge
            others = [a for a in range(3) if a != axis]
            open_field = distance_transform_edt(~hit, sampling=self.spacing[others]) <= 2 * margin
            self._rays.append((axis, others, first[tuple(nearest)] - margin, last[tuple(nearest)] + margin, open_field.astype(float)))

    def water_depth(self):
        return self._depth

    def dose(self, shift, density):
        self.calls += 1
        return np.stack([self._beam(b, np.asarray(shift, dtype=float), density) for b in range(len(self._rays))]).astype(np.float32)

    def _beam(self, b, shift, density):
        axis, others, first, last, weight = self._rays[b]
        rays = np.meshgrid(*[np.arange(n) - shift[a] / self.spacing[a] for a, n in zip(others, first.shape)], indexing="ij")
        first, last, weight = (np.expand_dims(map_coordinates(v, rays, order=1, mode="nearest"), axis) for v in (first, last, weight))
        depth = self._depth[b] * (1 + density / 100)
        rise = 0.7 + 0.3 / (1 + np.exp(-(depth - first) / 2.0))
        fall = 1 / (1 + np.exp((depth - last) / 1.2))
        dose = self.prescribed / len(self._rays) * weight * rise * fall
        for a in others:
            dose = gaussian_filter1d(dose, self.scatter / self.spacing[a], axis=a, mode="nearest")
        return dose

    def settings(self):
        return {"Scatter": self.scatter, "Prescribed": self.prescribed}
