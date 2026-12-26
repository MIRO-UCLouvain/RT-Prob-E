"""Goal for the maximum dose."""

from .base import AbstractClinicalGoal


class DMaxClinicalGoal(AbstractClinicalGoal):
    """
    A class to represent a DMax Clinical Goal for radiation therapy evaluation.

    Attributes
    ----------
    prescription : float
        The prescribed maximum dose value for the clinical goal.
    lower_is_better : bool (default=True)
        Indicates if lower values are better for this goal.
    maskName : str
        The name of the ROI (region of interest) of the clinical goal.
    priority : int
        Initial rank of the clinical goal, lowest first. It sets the starting order for the cumulative evaluation; the order can be changed in the results viewer.
    """

    def __init__(self, prescription: float, maskName: str, lower_is_better: bool = True, priority: int = 0, probabilistic: bool = False, **kwargs):
        super().__init__(prescription, maskName, lower_is_better, priority, probabilistic)

    def __str__(self):
        if self.lower_is_better:
            comparison = "<="
        else:
            comparison = ">="
        return f"DMAX{comparison}{self.prescription}"

    def compute_value(self, dvh) -> float:
        """
        Compute the maximum dose from the DVH.

        Parameters
        ----------
        dvh : DVH
            The dose-volume histogram object used for computation.

        Returns
        -------
        float
            The computed maximum dose value.
        """
        value  = dvh.DMax
        return value
