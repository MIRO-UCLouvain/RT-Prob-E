"""Old name, kept so that existing scripts keep working. The code is in goals/dmax.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class DMaxClinicalGoal(AbstractClinicalGoal, goals.DMaxClinicalGoal):
    __doc__ = goals.DMaxClinicalGoal.__doc__
