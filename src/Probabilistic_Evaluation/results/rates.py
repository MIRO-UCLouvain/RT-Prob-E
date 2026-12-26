"""Passing rates: the probability that a goal is met. Scenarios that were left out count as failed."""

import numpy as np


def passing_rates(successes, probabilities) -> list:
    """
    Passing rate of every goal on its own.

    Parameters
    ----------
    successes : np.ndarray
        True where a goal is met, of shape (number of goals, number of scenarios).
    probabilities : np.ndarray
        Probability of every scenario.

    Returns
    -------
    list
        One passing rate per goal, between 0 and the kept probability mass.
    """
    return [np.sum(probabilities[success]) for success in successes]


def cumulative_passing_rates(successes, probabilities) -> list:
    """
    Probability that a goal and all goals before it are met together.

    Parameters
    ----------
    successes : np.ndarray
        True where a goal is met, of shape (number of goals, number of scenarios), most important goal first.
    probabilities : np.ndarray
        Probability of every scenario.

    Returns
    -------
    list
        One cumulative passing rate per goal.
    """
    return passing_rates(np.logical_and.accumulate(successes, axis=0), probabilities)
