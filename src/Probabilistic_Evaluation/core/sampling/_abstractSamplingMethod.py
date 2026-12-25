import numpy as np
from abc import ABC, abstractmethod

from Probabilistic_Evaluation.data.uncertaintyModel._abstractUncertaintyModel import AbstractUncertaintyModel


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

