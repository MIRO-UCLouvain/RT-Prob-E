"""Old name, kept so that existing scripts keep working. The code is in goals/base.py."""

import numpy as np

from Probabilistic_Evaluation import goals


class AbstractClinicalGoal(goals.AbstractClinicalGoal):
    """
    A clinical goal that is made with a mask and keeps its mask and its values, as before the restructure.

    New scripts use the goals of Probabilistic_Evaluation.goals: those only need the name of the ROI.
    """

    def __init__(self, prescription, mask, maskName, *args, **kwargs):
        super().__init__(prescription, maskName, *args, **kwargs)
        self.mask = mask
        self.valueList = np.array([])
        self.successList = np.array([])

    def compute(self, dvh, scenario_idx=None):
        """Compute the value and whether the goal is achieved, and store both when a scenario index is given."""
        value, success = super().compute(dvh)
        if scenario_idx is not None:
            self.valueList[scenario_idx] = value
            self.successList[scenario_idx] = success
        return value, success
