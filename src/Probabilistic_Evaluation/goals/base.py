"""What every clinical goal offers."""

from abc import ABC, abstractmethod

from Probabilistic_Evaluation.timing import timed


class AbstractClinicalGoal(ABC):
    """
    Abstract base class for clinical goals.

    A goal only knows its own rule. The mask of its ROI is in the case and the values per scenario are in the results.

    Attributes
    ----------
    prescription : float
        The prescribed value for the clinical goal.
    lower_is_better : bool (default=True)
        Indicates if lower values are better for this goal.
    maskName : str
        The name of the ROI (region of interest) of the clinical goal.
    priority : int (default=0)
        Initial rank of the clinical goal, lowest first. It sets the starting order for the cumulative evaluation; the order can be changed in the results viewer.
    probabilistic : bool (default=False)
        Indicates if the goal is evaluated on every scenario to get a passing rate.

    Methods
    -------
    compute_value() -> float
        Abstract method to compute the value of the clinical goal.
    compute_success(value) -> bool
        Method to compute if the clinical goal is achieved based on the value.
    compute(dvh) -> tuple[float, bool]
        Method to compute the clinical goal value and success status based on the provided DVH.
    """

    def __init__(self, prescription: float, maskName: str, lower_is_better: bool = True, priority: int = 0, probabilistic: bool = False, **kwargs):
        if prescription < 0:
            raise ValueError("Clinical goal prescription cannot be negative.")
        self._prescription: float = prescription
        self._lower_is_better: bool = lower_is_better
        self._maskName: str = maskName
        self._probabilistic: bool = probabilistic
        self._priority: int = priority

    @property
    def prescription(self) -> float:
        return self._prescription

    @prescription.setter
    def prescription(self, newPrescription: float):
        self._prescription = newPrescription

    @property
    def lower_is_better(self) -> bool:
        return self._lower_is_better

    @lower_is_better.setter
    def lower_is_better(self, newLowerIsBetter: bool):
        self._lower_is_better = newLowerIsBetter

    @property
    def maskName(self) -> str:
        return self._maskName

    @maskName.setter
    def maskName(self, newMaskName: str):
        self._maskName = newMaskName

    @property
    def priority(self) -> int:
        return self._priority
    @priority.setter
    def priority(self, newPriority: int):
        self._priority = newPriority

    @property
    def probabilistic(self) -> bool:
        return self._probabilistic
    
    @probabilistic.setter
    def probabilistic(self, newProbabilistic: bool):
        self._probabilistic = newProbabilistic

    @abstractmethod
    def __str__(self):
        pass

    def is_reachable(self, structure_volume: float) -> bool:
        """
        Tell if the goal can be calculated for a structure of this volume (in cc). Always True, unless the goal
        asks for the dose to an absolute volume.
        """
        return True

    @abstractmethod
    def compute_value(self, dvh) -> float:
        """
        Compute the value of the clinical goal based on the provided DVH.

        Parameters
        ----------
        dvh

        Returns
        -------
        float
            The computed value of the clinical goal.
        """
        pass


    def compute_success(self,value) -> bool:
        """
        Determine if the clinical goal is achieved based on the computed value.

        Parameters
        ----------
        value : float
            The computed value of the clinical goal.

        Returns
        -------
        bool
            True if the goal is achieved, False otherwise.
        """
        if self._lower_is_better:
            return value <= self._prescription
        else:
            return value >= self._prescription

    @timed
    def compute(self, dvh) -> tuple[float, bool]:
        """
        Compute the value of the clinical goal and whether it is achieved.

        Parameters
        ----------
        dvh : DVH
            The Dose-Volume Histogram of the ROI in one scenario.

        Returns
        -------
        tuple[float, bool]
            The value, and True if the goal is achieved.
        """
        value = self.compute_value(dvh)
        return value, self.compute_success(value)
