"""Old name, kept so that existing scripts keep working. The code is in evaluate.py, dose/photon.py and results/."""

import numpy as np
import pandas as pd

from Probabilistic_Evaluation.core.scenariosGenerator import ScenariosGenerator
from Probabilistic_Evaluation.dose import PhotonShift
from Probabilistic_Evaluation.evaluate import default_threads, evaluate, make_scenarios, run_settings
from Probabilistic_Evaluation.logging_utils import logger
from Probabilistic_Evaluation.results import save_json


class ProbabilisticEvaluator:
    """
    Evaluate the clinical goals of a photon plan with the new parts, through the old interface.

    Parameters
    ----------
    PatientData : PatientData
        Patient data object containing dose, masks, and clinical goals.
    sampler : AbstractsamplingMethod
        Sampling method used to generate scenarios.
    computeCumulativePassingRate : bool, optional
        Whether the table holds the cumulative passing rates. Default True.
    nThreads : int, optional
        The number of threads. By default one less than the number of processors.

    Attributes
    ----------
    scenarios : list
        The scenarios, with their displacement in voxels.
    prob_list : np.ndarray
        The probability of each scenario.
    nominal_index : int or None
        The index of the scenario without displacement, or None if there is none.
    result : EvaluationResult or None
        The outcome, after evaluate() has run.
    """

    def __init__(self, PatientData, sampler, **kwargs):
        self.patientData = PatientData
        self.sampler = sampler
        self.dose_model = PhotonShift()
        self.scenario_table = make_scenarios(PatientData, sampler)
        self.scenarios = ScenariosGenerator(sampling_method=sampler).scenarios_list
        self.prob_list = self.scenario_table.probabilities
        self.nominal_index = self.scenario_table.nominal_index
        self.computeCumulativePassingRates = kwargs.get("computeCumulativePassingRate", True)
        nThreads = kwargs.get("nThreads", -1)
        self.nThreads = nThreads if nThreads > 0 else default_threads()
        self.result = None
        logger.info(f"ProbabilisticEvaluator initialized with {len(self.scenarios)} scenarios, using {self.nThreads} threads.")

    @property
    def blurred_dose(self) -> np.ndarray | None:
        """The dose blurred by the random errors, or None."""
        return self.dose_model.blurred_dose

    @property
    def half_shifted_dose(self) -> np.ndarray | None:
        """The dose moved by half a voxel for the enhanced grid, or None."""
        return self.dose_model.half_shifted_dose

    def evaluate(self) -> pd.DataFrame:
        """Evaluate all scenarios and return the table with nominal values and passing rates."""
        self.result = evaluate(self.patientData, self.sampler.UncertaintyModel, self.scenario_table, self.dose_model, self.nThreads)
        n = len(self.scenarios)
        for goal, k in zip(self.patientData.clinicalGoalsList, self.result.columns):
            if hasattr(goal, "valueList"):  # goals made with the old import names also hold their values
                goal.valueList = self.result.values[k] if k is not None else np.full(n, np.nan)
                goal.successList = self.result.successes[k] if k is not None else np.zeros(n, dtype=bool)
        return self.result.table(self.computeCumulativePassingRates)

    def computeNominalValues(self):
        """Values of the clinical goals without errors, and whether they are met."""
        return self.result.nominal_values, self.result.nominal_successes

    def passingRates(self) -> list:
        """Passing rate of each probabilistic goal."""
        return self.result.passing_rates()

    def cumulativePassingRates(self) -> list:
        """Cumulative passing rate of each probabilistic goal, in order."""
        return self.result.cumulative_passing_rates()

    def runSettings(self) -> dict:
        """Collect the settings needed to repeat this evaluation."""
        return run_settings(self.patientData, self.sampler.UncertaintyModel, self.scenario_table)

    def saveTableToJSON(self, table: pd.DataFrame, filepath: str = "passing_rate_table.json"):
        """Save the table, the scenarios and the settings as a JSON file for the results viewer."""
        save_json(filepath, table, self.prob_list, self.scenario_table.columns("x", "y", "z"), self.patientData.patientID, self.runSettings())
