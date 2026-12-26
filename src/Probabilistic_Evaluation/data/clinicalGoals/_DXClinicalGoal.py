"""Old name, kept so that existing scripts keep working. The code is in goals/dx.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class DXClinicalGoal(AbstractClinicalGoal, goals.DXClinicalGoal):
    __doc__ = goals.DXClinicalGoal.__doc__
