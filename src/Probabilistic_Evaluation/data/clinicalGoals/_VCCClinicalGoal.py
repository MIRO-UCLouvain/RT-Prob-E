"""Old name, kept so that existing scripts keep working. The code is in goals/vcc.py."""

from Probabilistic_Evaluation import goals

from ._clinicalGoal import AbstractClinicalGoal


class VCCClinicalGoal(AbstractClinicalGoal, goals.VCCClinicalGoal):
    __doc__ = goals.VCCClinicalGoal.__doc__
