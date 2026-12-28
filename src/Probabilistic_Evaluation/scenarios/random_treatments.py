"""Simulated treatments with randomly drawn errors, all equally likely."""

import numpy as np

from Probabilistic_Evaluation.logging_utils import logger
from Probabilistic_Evaluation.uncertainty import SetupDensityUncertaintyModel

from .base import AbstractsamplingMethod
from .table import ScenarioTable


class RandomTreatmentSampling(AbstractsamplingMethod):
    """
    Draw the systematic setup error and the density error of every treatment at random.

    Both errors stay the same in all fractions of a treatment. The random setup error of every fraction is added later, by
    the dose model. All treatments have the same probability and nothing is left out, so the passing rate is an estimate
    and not a lower bound. Near 90% and with 1000 treatments it is uncertain by about 2 points (95% interval).

    Attributes
    ----------
    UncertaintyModel : SetupDensityUncertaintyModel
        The setup and density errors.
    number_of_treatments : int (default: 1000)
        How many treatments are simulated.
    seed : int (default: 0)
        Seed of the draws, so that the same input gives the same treatments.
    requestedSpacing : np.ndarray or None
        Voxel spacing in mm to which the dose and the masks are resampled. By default they keep their spacing.
    """

    def __init__(self, uncertaintyModel: SetupDensityUncertaintyModel, number_of_treatments: int = 1000, seed: int = 0, spacing: np.ndarray = None):
        super().__init__(uncertaintyModel)
        if number_of_treatments < 1 or number_of_treatments != int(number_of_treatments):
            raise ValueError("number_of_treatments must be a whole number of at least 1.")
        self.number_of_treatments = int(number_of_treatments)
        self.seed = seed
        self.requestedSpacing = np.asarray(spacing, dtype=float) if spacing is not None else None

    def scenarios(self, spacing: np.ndarray = None) -> ScenarioTable:
        """
        All treatments with their setup error in mm and density error in percent. The voxel spacing is not used.

        They are ordered by density error, so that the dose model needs few library doses at the same time.
        """
        values, probabilities = self.MCsampling(N_samples=self.number_of_treatments)
        logger.info(f"{len(values)} treatments drawn at random with seed {self.seed}.")
        return ScenarioTable(("x", "y", "z", "density"), values[np.argsort(values[:, 3])], probabilities, self.settings())

    def settings(self) -> dict:
        """Settings to store with the results."""
        return {"Method": type(self).__name__, "Seed": self.seed}

    def MCsampling(self, **kwargs):
        """Draw N_samples treatments (default: number_of_treatments), each with probability 1/N_samples."""
        n = kwargs.get("N_samples", self.number_of_treatments)
        return self.UncertaintyModel.sample(n, np.random.default_rng(self.seed)), np.full(n, 1 / n)

    def analyticalSampling(self, **kwargs):
        """Not available: this method only draws at random."""
        raise NotImplementedError("RandomTreatmentSampling only draws at random: use scenarios() or MCsampling().")
