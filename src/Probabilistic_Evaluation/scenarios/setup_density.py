"""The setup scenarios of another sampling method, each combined with a series of density errors."""

import numpy as np

from Probabilistic_Evaluation.logging_utils import logger
from Probabilistic_Evaluation.uncertainty import SetupDensityUncertaintyModel

from .base import AbstractsamplingMethod
from .table import ScenarioTable


class SetupDensitySampling(AbstractsamplingMethod):
    """
    Add a density error to the setup scenarios.

    The setup scenarios and their probabilities come unchanged from the setup sampler. The density errors lie on a regular
    1D grid, and the probability of each one is that of its cell, as for the setup errors. The outer two cells extend to
    infinity. Setup and density errors are independent, so the probability of a combination is the product of the two.

    Attributes
    ----------
    UncertaintyModel : SetupDensityUncertaintyModel
        The setup and density errors.
    setup_sampler : AbstractsamplingMethod
        Makes the setup scenarios, for example VoronoiSampling. It must use the setup model of ``uncertaintyModel`` and
        keep all its scenarios: the probability mass is given here, because it holds for the combinations.
    density_step : float
        Distance between two density errors in percent. By default a third of the standard deviation.
    max_density : float
        Largest density error in percent. By default three standard deviations.
    probabilityMass : float or None
        Probability mass to keep: the most likely combinations are kept, and those that are as likely as the last one.
    """

    def __init__(self, uncertaintyModel: SetupDensityUncertaintyModel, setup_sampler: AbstractsamplingMethod, density_step: float = None, max_density: float = None, probabilityMass: float = None):
        super().__init__(uncertaintyModel)
        if setup_sampler.UncertaintyModel is not uncertaintyModel.setup:
            raise ValueError("The setup sampler must use the setup model of the uncertainty model.")
        if getattr(setup_sampler, "probabilityMass", None) not in (None, 1):
            raise ValueError("Give the probability mass to SetupDensitySampling and not to the setup sampler: it holds for setup and density errors together.")
        if probabilityMass is not None and not 0 < probabilityMass <= 1:
            raise ValueError("The probability mass must be above 0 and at most 1.")
        self.setup_sampler = setup_sampler
        self.requestedSpacing = setup_sampler.requestedSpacing
        self.density_step = float(density_step) if density_step is not None else uncertaintyModel.density_sigma / 3
        self.max_density = float(max_density) if max_density is not None else 3 * uncertaintyModel.density_sigma
        if self.density_step <= 0 or self.max_density < 0:
            raise ValueError("density_step must be above 0 and max_density cannot be negative.")
        self.probabilityMass = probabilityMass

    def set_spacing(self, spacing: np.ndarray):
        """Pass the voxel spacing in mm on to the setup sampler."""
        self.setup_sampler.set_spacing(spacing)

    def density_errors(self) -> tuple:
        """The density errors in percent and the probability of each one. The probabilities sum to 1."""
        n = int(np.round(self.max_density / self.density_step))
        errors = np.arange(-n, n + 1) * self.density_step
        edges = np.concatenate([[-np.inf], errors[:-1] + self.density_step / 2, [np.inf]])
        return errors, self.UncertaintyModel.density_probability(edges[:-1], edges[1:])

    def scenarios(self, spacing: np.ndarray) -> ScenarioTable:
        """
        All combinations with their setup error in mm, density error in percent and probability.

        They are ordered by density error, and by probability for the same density error. A dose model can then finish one
        density error before it starts with the next.
        """
        setup = self.setup_sampler.scenarios(spacing)
        errors, density_probabilities = self.density_errors()
        values = np.column_stack([np.tile(setup.columns("x", "y", "z"), (len(errors), 1)), np.repeat(errors, len(setup))])
        probabilities = np.outer(density_probabilities, setup.probabilities).ravel()
        keep = self._most_likely(probabilities)
        values, probabilities = values[keep], probabilities[keep]
        order = np.lexsort((-probabilities, values[:, 3]))
        logger.info(f"{len(setup)} setup scenarios x {len(errors)} density errors: {len(order)} combinations kept, with a probability mass of {probabilities.sum():.6f}.")
        settings = {**setup.settings, "Method": f"{type(self).__name__} with {setup.settings.get('Method')}", "Requested Probability Mass": self.probabilityMass,
                    "Density Step (%)": self.density_step, "Maximum Density Error (%)": self.max_density}
        return ScenarioTable(("x", "y", "z", "density"), values[order], probabilities[order], settings)

    def _most_likely(self, probabilities):
        """Which combinations are kept to hold the requested probability mass."""
        if self.probabilityMass is None:
            return np.ones(len(probabilities), dtype=bool)
        ordered = np.sort(probabilities)[::-1]
        last = min(np.searchsorted(np.cumsum(ordered), self.probabilityMass - 1e-12), len(ordered) - 1)
        return probabilities >= ordered[last] * (1 - 1e-9)  # combinations that are equally likely by symmetry differ by rounding only

    def MCsampling(self, **kwargs):
        """Draw N_samples (default: 1000) random errors (x, y, z in mm and density in percent), each with probability 1/N_samples."""
        n = kwargs.get("N_samples", 1000)
        return self.UncertaintyModel.sample(n), np.full(n, 1 / n)

    def analyticalSampling(self, **kwargs):
        """Not available without the voxel spacing: use scenarios(spacing)."""
        raise NotImplementedError("Use scenarios(spacing): the setup errors depend on the voxel spacing.")
