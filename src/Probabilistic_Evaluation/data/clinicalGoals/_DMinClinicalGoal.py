"""Old name, kept so that existing scripts keep working. The code is in goals/dmin.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class DMinClinicalGoal(AbstractClinicalGoal, goals.DMinClinicalGoal):
    __doc__ = goals.DMinClinicalGoal.__doc__
