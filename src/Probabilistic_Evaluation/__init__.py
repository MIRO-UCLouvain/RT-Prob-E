"""Probabilistic evaluation of radiotherapy plans. See the README for the structure of the package."""

__all__ = [
    "case",
    "uncertainty",
    "scenarios",
    "dose",
    "goals",
    "results",
    "io",
    "ui",
    "core",
    "data",
]

# Expose subpackages via relative imports
from . import case
from . import uncertainty
from . import scenarios
from . import dose
from . import goals
from . import results
from . import io
from . import ui

# Old names, kept so that existing scripts keep working
from . import core
from . import data
