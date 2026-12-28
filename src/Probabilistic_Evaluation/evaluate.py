"""
The evaluation loop: check, prepare, run all scenarios and collect the values.

This is the only place where the parts meet. It does not know which dose model or which uncertainties are used.
"""

import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from Probabilistic_Evaluation.goals import DVH
from Probabilistic_Evaluation.logging_utils import group_log_by_thread, logger
from Probabilistic_Evaluation.results import EvaluationResult, code_version


def make_scenarios(patient, sampler):
    """
    Put the patient and the sampling method on the same grid and make the scenarios.

    A spacing given to the sampler sets the grid of the dose and the masks: the patient data is then resampled to it.
    Otherwise the sampler follows the spacing of the dose.

    Parameters
    ----------
    patient : PatientData
        The case.
    sampler : AbstractsamplingMethod
        The sampling method, with its uncertainty model.

    Returns
    -------
    ScenarioTable
        The scenarios, with their errors in mm.
    """
    if sampler.requestedSpacing is not None:
        patient.resample(sampler.requestedSpacing)
    sampler.set_spacing(patient.spacing)
    # doses are assumed to be in Gy and never above 100 Gy (the DVH bins stop at 101 Gy)
    max_dose = np.max(patient.doseImage)
    if max_dose > 100:
        raise ValueError(f"Maximum dose is {max_dose:.1f}, but doses must be in Gy and at most 100 Gy. Is the dose in cGy?")
    return sampler.scenarios(patient.spacing)


def evaluate(patient, uncertainty, scenarios, dose_model, nThreads: int = -1) -> EvaluationResult:
    """
    Calculate all clinical goals of the patient in all scenarios.

    Goals for the dose to a larger volume than the structure has are ignored, with an error message.

    Parameters
    ----------
    patient : PatientData
        The case, with its clinical goals.
    uncertainty : AbstractUncertaintyModel
        The errors that can happen.
    scenarios : ScenarioTable
        The scenarios, as made by make_scenarios.
    dose_model : DoseModel
        Gives the dose of every scenario. The run stops when it cannot handle an error of the uncertainty model.
    nThreads : int
        Number of threads. By default one less than the number of processors.

    Returns
    -------
    EvaluationResult
        The values of all goals, with the passing rates, the table and the JSON file.
    """
    dose_model.check(uncertainty)
    patient.ignoreUnreachableGoals()
    dose_model.prepare(patient, uncertainty, scenarios)

    goals = patient.probabilisticGoalsList  # in the order of the cumulative passing rate
    column = {id(goal): k for k, goal in enumerate(goals)}
    for goal in patient.clinicalGoalsList:
        if goal.probabilistic and id(goal) not in column:
            raise ValueError(
                f"Clinical goal {goal} ({goal.maskName}) is flagged probabilistic but is not part of "
                "patientData.probabilisticGoalsList; assign clinicalGoalsList after setting the flag."
            )

    values, successes = _run_scenarios(patient, goals, scenarios, dose_model, nThreads if nThreads > 0 else default_threads())
    use_scenario = dose_model.planned_dose_without_errors and ("position", "fraction") not in uncertainty.errors
    nominal_values, nominal_successes = _nominal(patient, use_scenario, scenarios, column, values, successes)
    return EvaluationResult(
        rois=[goal.maskName for goal in patient.clinicalGoalsList],
        goals=[str(goal) for goal in patient.clinicalGoalsList],
        columns=[column[id(goal)] if goal.probabilistic else None for goal in patient.clinicalGoalsList],
        nominal_values=nominal_values,
        nominal_successes=nominal_successes,
        values=values,
        successes=successes,
        probabilities=scenarios.probabilities,
        shifts=scenarios.columns("x", "y", "z"),
        patient_id=patient.patientID,
        settings=run_settings(patient, uncertainty, scenarios, dose_model),
        other_errors={name: scenarios.columns(name)[:, 0] for name in scenarios.names if name not in ("x", "y", "z")},
    )


def run_settings(patient, uncertainty, scenarios, dose_model=None) -> dict:
    """Collect the settings needed to repeat the evaluation. Lengths are in mm and doses in Gy."""
    dose_model_settings = dose_model.settings() if dose_model is not None else {}
    return {
        "Code Version": code_version(),
        "Date": datetime.now().isoformat(timespec="seconds"),
        "Uncertainty Model": uncertainty.settings(),
        "Sampling": {**scenarios.settings, "Number Of Scenarios": len(scenarios)},
        "Dose": patient.settings(),
        **({"Dose Model": dose_model_settings} if dose_model_settings else {}),
    }


def default_threads() -> int:
    """One thread less than the number of processors, and at least one."""
    return max(1, multiprocessing.cpu_count() - 1)


def _goal_values(goals, dose, patient) -> list:
    """Value and success of every goal for one dose. The DVH of an ROI is calculated once."""
    dvhs = {}
    for roi in dict.fromkeys(goal.maskName for goal in goals):
        logger.debug(f"Computing the DVH of {roi} for {', '.join(str(goal) for goal in goals if goal.maskName == roi)}.")
        dvhs[roi] = DVH(dosemap=dose, mask=patient.maskDict[roi], spacing=patient.spacing)
    return [goal.compute(dvhs[goal.maskName]) for goal in goals]


def _run_scenarios(patient, goals, scenarios, dose_model, nThreads):
    """
    Calculate the goals in every scenario, in a thread pool.

    Every exception is logged and, once all scenarios have finished, raised again as a RuntimeError that names the failed
    scenarios, so that a failed scenario can never end up in the passing rates.
    """
    n = len(scenarios)
    values = np.full((len(goals), n), np.nan)  # NaN / False until a scenario has been evaluated
    successes = np.zeros((len(goals), n), dtype=bool)

    def run(i):
        # name the pool thread after the scenario so that the grouped log stays readable per scenario
        threading.current_thread().name = f"Scenario-{i + 1}"
        logger.info(f"Starting evaluation of scenario {i + 1}/{n}")
        start = time.perf_counter()
        scenario = scenarios.row(i)
        logger.debug(f"Scenario {i + 1}/{n} has errors {scenario} and probability {scenarios.probabilities[i]}.")
        for k, (value, success) in enumerate(_goal_values(goals, dose_model.dose(scenario), patient)):
            values[k, i], successes[k, i] = value, success
        failed = [f"{goal.maskName} {goal} ({values[k, i]:.4f})" for k, goal in enumerate(goals) if not successes[k, i]]
        logger.debug(
            f"Scenario {i + 1}/{n} evaluated in {time.perf_counter() - start:.2f}s: "
            f"{len(goals) - len(failed)}/{len(goals)} probabilistic goals passed, failed: {'; '.join(failed) or 'none'}."
        )

    logger.debug(f"Evaluating {len(goals)} probabilistic goals over {n} scenarios with {nThreads} threads.")
    start = time.perf_counter()
    failures = []
    with group_log_by_thread(), ThreadPoolExecutor(max_workers=nThreads, thread_name_prefix="Scenario") as executor:
        futures = [executor.submit(run, i) for i in range(n)]
        for i, future in enumerate(futures):
            try:
                future.result()
            except Exception as exc:
                logger.error(f"Scenario {i + 1}/{n} ({scenarios.row(i)}) failed", exc_info=exc)
                failures.append((i, exc))
    if failures:
        failed_ids = ", ".join(str(i + 1) for i, _ in failures)
        raise RuntimeError(f"{len(failures)} of {n} scenarios failed during evaluation (scenario {failed_ids}); see the log for the tracebacks.") from failures[0][1]
    logger.debug(f"Evaluated {n} scenarios in {time.perf_counter() - start:.2f}s.")
    return values, successes


def _nominal(patient, use_scenario, scenarios, column, values, successes):
    """
    Value and success of every goal without any error, on the planned dose.

    With ``use_scenario`` the scenario without any error is the planned dose, so its values are used for the
    probabilistic goals. When that scenario was left out, they are not known (None).
    """
    logger.info("Computing the nominal values of the clinical goals on the planned dose.")
    index = scenarios.nominal_index
    recompute = not use_scenario
    if index is None and not recompute:
        logger.debug("No zero-displacement scenario: the nominal values of the probabilistic goals are reported as N/A.")
    goals = [goal for goal in patient.clinicalGoalsList if recompute or not goal.probabilistic]
    computed = {id(goal): outcome for goal, outcome in zip(goals, _goal_values(goals, patient.doseImage, patient))}
    outcomes = []
    for goal in patient.clinicalGoalsList:
        if id(goal) in computed:
            outcomes.append(computed[id(goal)])
        elif index is not None:
            outcomes.append((values[column[id(goal)], index], successes[column[id(goal)], index]))
        else:
            outcomes.append((None, None))
    return [value for value, _ in outcomes], [success for _, success in outcomes]
