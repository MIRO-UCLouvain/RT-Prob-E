"""Old name, kept so that existing scripts keep working. The code is in goals/dcc.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class DCCClinicalGoal(AbstractClinicalGoal, goals.DCCClinicalGoal):
    __doc__ = goals.DCCClinicalGoal.__doc__
