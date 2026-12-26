"""What every sampling method offers."""

from abc import ABC, abstractmethod

import numpy as np

from Probabilistic_Evaluation.uncertainty import AbstractUncertaintyModel

from .table import ScenarioTable


class AbstractsamplingMethod(ABC):
    """
    Abstract base class for sampling methods.

    Attributes
    ----------
    UncertaintyModel : AbstractUncertaintyModel
        The uncertainty model used for sampling.
    requestedSpacing : np.ndarray or None
        The spacing in mm the user asked for: ProbabilisticEvaluator resamples the dose to it.
        None means that the sampler follows the spacing of the dose.

    Methods
    -------
    MCsampling()
        Abstract method for Monte Carlo sampling.
    analyticalSampling()
        Abstract method for analytical sampling.
    """

    def __init__(self, uncertaintyModel: AbstractUncertaintyModel):
        super().__init__()
        self.UncertaintyModel = uncertaintyModel
        self.requestedSpacing = None

    def set_spacing(self, spacing: np.ndarray):
        """
        Set the grid spacing in mm. Does nothing by default; grid-based sampling methods override it.

        Parameters
        ----------
        spacing : np.ndarray
            The grid spacing in mm, per axis.
        """
        pass

    def scenarios(self, spacing: np.ndarray) -> ScenarioTable:
        """
        All scenarios with their setup error in mm and their probability.

        Parameters
        ----------
        spacing : np.ndarray
            The voxel spacing of the dose in mm: the points of a grid-based method are steps of this size.
        """
        points, probabilities = self.analyticalSampling()
        return ScenarioTable(("x", "y", "z"), points * np.asarray(spacing), probabilities, self.settings())

    def settings(self) -> dict:
        """Settings of this method to store with the results. Lengths are in mm."""
        return {
            "Method": type(self).__name__,
            "Maximum Displacement": getattr(self, "_max_displacements", None),
            "Requested Probability Mass": getattr(self, "probabilityMass", None),
            "Enhanced": getattr(self, "enhanced", None),
        }

    @abstractmethod
    def MCsampling(self,**kwargs):
        """
        Abstract method for Monte Carlo sampling.

        Returns
        -------
        None.
        """
        pass

    @abstractmethod
    def analyticalSampling(self,**kwargs):
        """
        Abstract method for analytical sampling.

        Returns
        -------
        None.
        """
        pass
