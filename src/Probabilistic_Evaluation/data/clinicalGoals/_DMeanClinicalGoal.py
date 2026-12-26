"""Old name, kept so that existing scripts keep working. The code is in goals/dmean.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class DMeanClinicalGoal(AbstractClinicalGoal, goals.DMeanClinicalGoal):
    __doc__ = goals.DMeanClinicalGoal.__doc__
