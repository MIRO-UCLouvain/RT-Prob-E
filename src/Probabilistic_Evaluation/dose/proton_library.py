"""Proton dose of a scenario, from a library of doses that are calculated once."""

import threading
import time
from collections import Counter, OrderedDict

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from Probabilistic_Evaluation.logging_utils import logger

from .base import DoseModel
from .dose_store import DoseStore
from .photon import shift_dose_image
from .proton_engine import ProtonDoseEngine
from .water_depth import distance_to_scaled_depth

DENSITY_STEP = 0.001  # leftover density errors are rounded to 0.1%, so that many treatments share the same distances


class ProtonLibrary(DoseModel):
    """
    Every fraction takes the nearest dose of the library, moved by the errors that are left over.

    The library holds the dose for a grid of setup errors, each combined with a series of density errors. For a scenario:

    1. every fraction gets the setup error of the scenario plus its own random error;
    2. the nearest setup error and the nearest density error of the library are taken;
    3. these are subtracted. The setup error that is left moves the dose of every beam by whole voxels, across that beam only:
       a patient who moves along a beam does not change the depth at which it stops;
    4. the doses of all fractions are averaged per beam;
    5. the density error that is left, which is the same in all fractions, moves the average dose of every beam along that
       beam, to the place with the same water-equivalent depth. It is rounded to 0.1%, which is 0.05 mm at most at a depth
       of 100 mm. The beams are then added.

    The random errors of the fractions of one treatment are drawn around their own mean, because the uncertainty model
    already adds the spread of that mean to the systematic error.

    Attributes
    ----------
    engine : ProtonDoseEngine
        Calculates the doses of the library.
    setup_order : int (default: 2)
        Number of steps from the centre of the library to its edge: 1, 2 and 3 give 7, 33 and 123 setup errors.
    setup_reach : float (default: 3)
        Distance to that edge, in standard deviations of the systematic and random error together.
    number_of_density_errors : int (default: 7)
        Number of density errors in the library, evenly spread from -density_reach to +density_reach. It must be odd, because
        zero is always one of them. With 1, every density error is applied by moving the dose without density error.
    density_reach : float (default: 3)
        Largest density error of the library, in standard deviations.
    use_leftover_setup, use_leftover_density : bool (default: True)
        Whether the errors that are left over are applied. Without both, the nearest dose is used as it is.
    folder : str, Path or None
        Folder to store the doses in and to use them from again. By default they are only kept in memory.
    seed : int (default: 0)
        Seed of the random errors of the fractions, so that the same input gives the same result.
    """

    supports = frozenset({("position", "treatment"), ("position", "fraction"), ("density", "treatment")})
    planned_dose_without_errors = False

    def __init__(self, engine: ProtonDoseEngine, setup_order: int = 2, setup_reach: float = 3.0, number_of_density_errors: int = 7, density_reach: float = 3.0,
                 use_leftover_setup: bool = True, use_leftover_density: bool = True, folder=None, seed: int = 0):
        if setup_order < 1 or setup_reach <= 0 or density_reach <= 0:
            raise ValueError("setup_order must be at least 1 and the reaches above 0.")
        if number_of_density_errors < 1 or number_of_density_errors % 2 != 1:
            raise ValueError(f"number_of_density_errors must be an odd whole number such as 3, 5 or 7, because zero is one of them, not {number_of_density_errors}.")
        self.engine = engine
        self.setup_order, self.setup_reach = int(setup_order), float(setup_reach)
        self.number_of_density_errors, self.density_reach = int(number_of_density_errors), float(density_reach)
        self.use_leftover_setup, self.use_leftover_density = use_leftover_setup, use_leftover_density
        self.store = DoseStore(folder)
        self.seed = seed
        self.setup_nodes = self.density_nodes = None
        self._cached_densities = 2  # density errors of the library whose doses stay in memory; scenarios come ordered by density error

    def settings(self) -> dict:
        """Settings of the library and the engine to store with the results. Lengths are in mm and density errors in percent."""
        return {
            "Name": type(self).__name__,
            "Setup Errors In Library": self.setup_nodes,
            "Density Errors In Library (%)": self.density_nodes,
            "Leftover Setup Error Applied": self.use_leftover_setup,
            "Leftover Density Error Applied": self.use_leftover_density,
            "Seed": self.seed,
            "Engine": {"Name": type(self.engine).__name__, **self.engine.settings()},
        }

    # ---- before the first scenario ----

    def prepare(self, patient, uncertainty, scenarios):
        """Draw the errors of all fractions, choose their dose in the library and calculate the doses that are needed."""
        self.check(uncertainty)
        self._spacing = np.asarray(patient.spacing, dtype=float)
        self._shape = patient.doseImage.shape
        self._cache, self._distance, self._lock = OrderedDict(), {}, threading.Lock()
        self.engine.prepare(patient)
        directions = np.atleast_2d(np.asarray(self.engine.beam_directions, dtype=float))
        self._directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

        self._make_nodes(uncertainty)
        errors = self.fraction_errors(uncertainty, scenarios)
        self._assign(errors, scenarios)
        self._make_boxes(patient)
        self._fill_library(patient)
        self._compare_with_planned_dose(patient)

    def _make_nodes(self, uncertainty):
        """Set the setup and density errors for which the library has a dose. The setup errors are whole voxels."""
        systematic, random = uncertainty.sys_parameters, uncertainty.rand_parameters
        if any(systematic.get(f"mu_{axis}", 0) for axis in "xyz"):
            raise ValueError("ProtonLibrary needs setup errors with a mean of zero.")
        sigma = np.array([np.hypot(systematic[f"sigma_{axis}"], random[f"sigma_{axis}"] if random else 0.0) for axis in "xyz"])
        step = np.maximum(1, np.round(self.setup_reach * sigma / self.setup_order / self._spacing)) * self._spacing
        k = np.arange(-self.setup_order, self.setup_order + 1)
        grid = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1).reshape(-1, 3)
        self.setup_nodes = grid[(grid**2).sum(axis=1) <= self.setup_order**2] * step
        density_sigma = getattr(uncertainty, "density_sigma", None)  # None when there is no density error
        on_each_side = self.number_of_density_errors // 2
        if density_sigma is None or on_each_side == 0:
            self.density_nodes = np.zeros(1)
        else:
            self.density_nodes = np.arange(-on_each_side, on_each_side + 1) / on_each_side * self.density_reach * density_sigma

    def fraction_errors(self, uncertainty, scenarios) -> np.ndarray:
        """
        Setup error of every fraction in mm, of shape (scenarios, fractions, 3).

        ``rand_parameters`` holds the spread around the mean of the fractions, which is random * sqrt(1 - 1 / n). Draws
        with their mean subtracted have exactly that spread.
        """
        shifts = scenarios.columns("x", "y", "z")[:, None, :]
        n = getattr(uncertainty, "n_fractions", None)
        if ("position", "fraction") not in uncertainty.errors or n == 1:
            return shifts
        if n is None:
            raise ValueError("The uncertainty model has random errors but no n_fractions.")
        sigma = np.array([uncertainty.rand_parameters[f"sigma_{axis}"] for axis in "xyz"]) / np.sqrt(1 - 1 / n)
        draws = np.random.default_rng(self.seed).normal(0.0, sigma, (len(scenarios), n, 3))
        return shifts + draws - draws.mean(axis=1, keepdims=True)

    def _assign(self, errors, scenarios):
        """Find the nearest dose of the library for every fraction, and what is left after subtracting its errors."""
        _, node = cKDTree(self.setup_nodes).query(errors)
        leftover = errors - self.setup_nodes[node]
        along = (leftover @ self._directions.T)[..., None] * self._directions  # (scenarios, fractions, beams, 3)
        across = leftover[:, :, None, :] - along if self.use_leftover_setup else np.zeros_like(along)
        voxels = np.round(across / self._spacing).astype(int)
        density = scenarios.columns("density")[:, 0] if "density" in scenarios.names else np.zeros(len(scenarios))
        density_node = np.abs(density[:, None] - self.density_nodes).argmin(axis=1)
        taken = self.density_nodes[density_node]
        # ratio of the sampled and the calculated density, as a whole number of steps from 1
        steps = np.round(((1 + density / 100) / (1 + taken / 100) - 1) / DENSITY_STEP).astype(int) if self.use_leftover_density else np.zeros(len(density), dtype=int)
        self._density_steps = sorted(set(steps.tolist()) - {0})

        # fractions with the same dose and the same whole-voxel movement are read once
        self._plan = {}
        self._needed = set()
        for i in range(len(scenarios)):
            reads = []
            for beam in range(len(self._directions)):
                counted = Counter(zip(node[i].tolist(), map(tuple, voxels[i, :, beam].tolist())))
                reads.append([(k, moved, count / errors.shape[1]) for (k, moved), count in counted.items()])
            self._plan[self._key(scenarios.row(i))] = (int(density_node[i]), int(steps[i]), reads)
            self._needed |= {(k, int(density_node[i])) for k in set(node[i].tolist())}
        self._margin = np.abs(voxels).max(axis=(0, 1, 2)).astype(int)
        logger.info(
            f"Leftover errors after taking the nearest dose: setup up to {np.linalg.norm(leftover, axis=-1).max():.2f} mm, "
            f"density up to {np.abs(density - taken).max():.2f}%."
        )

    @staticmethod
    def _key(scenario):
        return tuple(float(scenario.get(name, 0.0)) for name in ("x", "y", "z", "density"))

    def _make_boxes(self, patient):
        """
        Set which voxels are needed: those of the ROIs with a goal, with a margin for the errors that are left over.

        Outside the grid the nearest edge voxel is used, as for photons.
        """
        rois = {goal.maskName for goal in patient.probabilisticGoalsList}
        inside = np.zeros(self._shape, dtype=bool)
        for roi in rois:
            inside |= patient.maskDict[roi] > 0
        if not inside.any():
            raise ValueError("ProtonLibrary needs at least one probabilistic goal with a structure that is not empty.")
        ranges = [np.flatnonzero(inside.any(axis=tuple({0, 1, 2} - {axis}))) for axis in range(3)]
        self._box = tuple(slice(int(r[0]), int(r[-1]) + 1) for r in ranges)

        # the density step reads the dose farther along the beam: find out how far
        self._depths, reach = None, np.zeros(3)
        if self._density_steps:
            self._depths = self._water_depths()
            for step in {self._density_steps[0], self._density_steps[-1]}:
                for b, direction in enumerate(self._directions):
                    reach = np.maximum(reach, np.abs(self._distance_along_beam(step, b)).max() * np.abs(direction) / self._spacing)
        extra = np.ceil(reach).astype(int) + 1
        self._read_box = [np.arange(s.start - e, s.stop + e) for s, e in zip(self._box, extra)]
        around = [np.arange(r[0] - m, r[-1] + m + 1) for r, m in zip(self._read_box, self._margin)]
        self._stored_box = [np.clip(a, 0, n - 1) for a, n in zip(around, self._shape)]  # outside the grid: the edge

    def _water_depths(self):
        depths = np.asarray(self.engine.water_depth())
        if depths.shape != (len(self._directions), *self._shape):
            raise ValueError(f"The engine gives water depths of shape {depths.shape}, expected {(len(self._directions), *self._shape)}.")
        return depths

    def _distance_along_beam(self, step, beam):
        """How far along a beam the dose must be read for a leftover density error, for the ROI box. It is calculated once."""
        with self._lock:
            entry = self._distance.setdefault((step, beam), {"lock": threading.Lock(), "distance": None})
        with entry["lock"]:
            if entry["distance"] is None:
                box = [np.arange(s.start, s.stop) for s in self._box]
                entry["distance"] = self._distance_in(box, beam, 1 + step * DENSITY_STEP, self._depths[beam])
        return entry["distance"]

    def _distance_in(self, box, beam, scale, depth):
        """Distance along a beam to the scaled depth. It is limited to what a tissue with a fifth of the density of water needs."""
        reach = min(30.0, max(1.0, 5 * abs(scale - 1) * float(depth.max())))
        return distance_to_scaled_depth(depth, self._spacing, self._directions[beam], scale, box, reach)

    def _fill_library(self, patient):
        """Calculate the doses that are needed and not stored yet, one after the other."""
        nominal = (int(np.flatnonzero(~self.setup_nodes.any(axis=1))[0]), len(self.density_nodes) // 2)
        self._nominal = nominal
        self.store.open(patient, self.engine, self._stored_box)
        tests = self._test_doses()  # calculated first, so that a mistake is found before the long calculation
        first = list(dict.fromkeys([nominal, *(key for key, *_ in tests)]))
        needed = [*first, *sorted(self._needed - set(first))]
        total = len(self.setup_nodes) * len(self.density_nodes)
        missing = [key for key in needed if not self.store.has(self.setup_nodes[key[0]], self.density_nodes[key[1]])]
        logger.info(f"Dose library: {total} combinations, {len(needed)} needed, {len(missing)} to calculate.")
        start = time.perf_counter()
        expected = (len(self._directions), *self._shape)
        for number, key in enumerate(needed, start=1):
            shift, density = self.setup_nodes[key[0]], self.density_nodes[key[1]]
            dose = None
            if key in missing:
                dose = np.asarray(self.engine.dose(shift, float(density)))
                if dose.shape != expected:
                    raise ValueError(f"The engine gave a dose of shape {dose.shape}, expected {expected}: one dose per beam on the grid of the patient.")
                highest = dose.sum(axis=0).max()
                if not np.isfinite(highest) or highest > 100:
                    raise ValueError(f"The engine gave a maximum dose of {highest} for shift {shift} mm and density {density}%, but doses must be in Gy and at most 100 Gy.")
                logger.debug(f"Calculated the dose for shift {shift} mm and density {density}%.")
            self.store.add(key, shift, density, dose)
            if number == len(first):
                self._check_directions(tests)
        logger.info(f"Dose library ready after {time.perf_counter() - start:.1f} s.")

    def _test_doses(self):
        """Choose the doses that show if the engine uses the errors as agreed, as (key, beam, kind of error, size in mm or percent)."""
        tests = []
        node, density = self._nominal
        for b, direction in enumerate(self._directions):
            axis = int(np.argmin(np.abs(direction)))  # the axis that lies most across this beam
            steps = np.where(np.arange(3) == axis, self.setup_nodes.max(axis=0), 0.0)
            on_edge = int(np.flatnonzero(np.all(np.isclose(self.setup_nodes, steps), axis=1))[0])
            tests.append(((on_edge, density), b, "setup", steps - (steps @ direction) * direction))
            if len(self.density_nodes) > 1:
                tests.append(((node, density + 1), b, "density", float(self.density_nodes[density + 1])))
        return tests

    def _check_directions(self, tests):
        """
        Stop when the engine clearly uses an error differently, for example with another sign or in cm.

        The dose with the error is compared with the dose without errors that is moved by it. It must not be more than twice
        as far from it as from the dose that is not moved or moved the other way.
        """
        nominal = self.store.get(self._nominal)
        depths = self._water_depths() if any(kind == "density" for _, _, kind, _ in tests) else None
        for key, b, kind, size in tests:
            dose = self.store.get(key)[b]
            if kind == "setup":
                moved, opposite = (shift_dose_image(nominal[b], np.round(sign * size / self._spacing)) for sign in (1, -1))
            else:
                moved, opposite = (self._at_scaled_depth(nominal[b], depths[b], b, 1 + sign * size / 100) for sign in (1, -1))
            right, *wrong = (float(np.sqrt(np.mean((dose - other) ** 2))) for other in (moved, nominal[b], opposite))
            logger.debug(f"Beam {b}, {kind} error {size}: difference {right:.3f} Gy with the dose moved as agreed, {wrong[0]:.3f} Gy not moved, {wrong[1]:.3f} Gy moved the other way.")
            if right > 2 * min(wrong):
                raise ValueError(
                    f"The engine does not seem to use the {kind} error as agreed for beam {b}. Check the sign and the unit (mm and percent), and beam_directions. "
                    f"A dose moved by {size} differs by {right:.2f} Gy from the engine; not moved by {wrong[0]:.2f} Gy and moved the other way by {wrong[1]:.2f} Gy."
                )

    def _at_scaled_depth(self, dose, depth, beam, scale):
        """Move the stored part of a dose along a beam to the place with the scaled water-equivalent depth."""
        distance = self._distance_in(self._stored_box, beam, scale, depth)
        return self._read_along_beam(dose, [np.arange(len(s)) for s in self._stored_box], distance, beam)

    def _read_along_beam(self, dose, position, distance, beam):
        """Read a dose at voxels that are moved along a beam by a distance in mm, with linear interpolation."""
        grid = np.meshgrid(*[p.astype(np.float32) for p in position], indexing="ij", copy=False)
        points = [g + distance * (d / s) for g, d, s in zip(grid, self._directions[beam], self._spacing)]
        return map_coordinates(dose, points, order=1, mode="nearest")

    def _compare_with_planned_dose(self, patient, tolerance=2.0):
        """Warn when the engine without errors does not give the planned dose. Both should describe the same plan."""
        inside = tuple(np.searchsorted(stored, np.arange(s.start, s.stop)) for stored, s in zip(self._stored_box, self._box))
        dose = self.store.get(self._nominal).sum(axis=0)[np.ix_(*inside)]
        planned = patient.doseImage[self._box]
        for roi in sorted({goal.maskName for goal in patient.probabilisticGoalsList}):
            weights = patient.maskDict[roi][self._box]
            means = [float((d * weights).sum() / weights.sum()) for d in (dose, planned)]
            if abs(means[0] - means[1]) > tolerance / 100 * max(means[1], 1.0):
                logger.warning(f"The engine gives a mean dose of {means[0]:.2f} Gy in {roi} without errors, but the planned dose has {means[1]:.2f} Gy.")

    # ---- for every scenario ----

    def dose(self, scenario):
        """Dose of one scenario, with ``x``, ``y`` and ``z`` in mm and ``density`` in percent. Voxels outside the box around the ROIs with a goal are zero."""
        try:
            density_node, step, reads = self._plan[self._key(scenario)]
        except KeyError:
            raise ValueError(f"Scenario {scenario} was not in the scenario table given to prepare.") from None
        total = np.zeros([s.stop - s.start for s in self._box], dtype=np.float32)
        position = [np.arange(s.start, s.stop) - r[0] for s, r in zip(self._box, self._read_box)]
        for beam, beam_reads in enumerate(reads):
            average = np.zeros([len(r) for r in self._read_box], dtype=np.float32)
            for node, moved, weight in beam_reads:
                window = tuple(slice(m - v, m - v + n) for m, v, n in zip(self._margin, moved, average.shape))
                average += np.float32(weight) * self._library_dose(density_node, node)[beam][window]
            if step == 0:
                total += average[np.ix_(*position)]
            else:
                total += self._read_along_beam(average, position, self._distance_along_beam(step, beam), beam)
        dose = np.zeros(self._shape, dtype=np.float32)
        dose[self._box] = total
        return dose

    def _library_dose(self, density_node, node):
        """Dose per beam from the library. It is read once from the folder, by the first thread that needs it."""
        with self._lock:
            group = self._cache.setdefault(density_node, {})
            self._cache.move_to_end(density_node)
            while len(self._cache) > self._cached_densities:
                self._cache.popitem(last=False)
            entry = group.setdefault(node, {"lock": threading.Lock(), "dose": None})
        with entry["lock"]:
            if entry["dose"] is None:
                entry["dose"] = self.store.get((node, density_node))
        return entry["dose"]
