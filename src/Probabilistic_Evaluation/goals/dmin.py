"""Goal for the minimum dose."""

from .base import AbstractClinicalGoal


class DMinClinicalGoal(AbstractClinicalGoal):
    """
    A class to represent a DMin Clinical Goal for radiation therapy evaluation.

    Attributes
    ----------
    prescription : float
        The prescribed minimum dose value for the clinical goal.
    lower_is_better : bool (default=False)
        Indicates if lower values are better for this goal.
    maskName : str
        The name of the ROI (region of interest) of the clinical goal.
    priority : int
        Initial rank of the clinical goal, lowest first. It sets the starting order for the cumulative evaluation; the order can be changed in the results viewer.
    """

    def __init__(self, prescription: float, maskName: str, lower_is_better: bool = False, priority: int = 0, probabilistic: bool = False, **kwargs):
        super().__init__(prescription, maskName, lower_is_better, priority, probabilistic)

    def __str__(self):
        if self.lower_is_better:
            comparison = "<="
        else:
            comparison = ">="
        return f"DMIN{comparison}{self.prescription}"

    def compute_value(self, dvh) -> float:
        """
        Compute the DMin value from the DVH.

        Parameters
        ----------
        dvh : DVH
            The dose-volume histogram object used for computation.

        Returns
        -------
        float
            The computed DMin value.
        """
        value  = dvh.DMin
        return value
