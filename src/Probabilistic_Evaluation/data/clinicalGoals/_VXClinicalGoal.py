"""Old name, kept so that existing scripts keep working. The code is in goals/vx.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class VXClinicalGoal(AbstractClinicalGoal, goals.VXClinicalGoal):
    __doc__ = goals.VXClinicalGoal.__doc__
