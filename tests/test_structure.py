"""The parts of the package only use the parts below them, and the old import names still work."""

import ast
import importlib
from pathlib import Path

import pytest

import Probabilistic_Evaluation

PACKAGE = Path(Probabilistic_Evaluation.__file__).parent
TOOLS = {"logging_utils", "timing"}
DESCRIPTIONS = {"case", "uncertainty"}
OLD_NAMES = {"core", "data", "utils"}
ALLOWED = {
    "case": TOOLS,
    "uncertainty": TOOLS,
    "scenarios": TOOLS | DESCRIPTIONS,
    "dose": TOOLS | DESCRIPTIONS,
    "goals": TOOLS | DESCRIPTIONS,
    "results": TOOLS | DESCRIPTIONS,
}


def _used_parts(path):
    """Parts of the package that a file imports."""
    parts = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level > 1:
            names = [f"Probabilistic_Evaluation.{node.module or node.names[0].name}"]
        else:
            continue
        parts |= {name.split(".")[1] for name in names if name.startswith("Probabilistic_Evaluation.")}
    return parts


@pytest.mark.parametrize("part", ALLOWED)
def test_part_only_uses_the_parts_below_it(part):
    for path in (PACKAGE / part).glob("*.py"):
        assert _used_parts(path) <= ALLOWED[part] | {part}, path.name


def test_new_code_does_not_use_the_old_names():
    new_files = [PACKAGE / "evaluate.py", PACKAGE / "timing.py", *(PACKAGE / "io").glob("*.py"), *(PACKAGE / "ui").glob("*.py")]
    for path in new_files:
        assert not _used_parts(path) & OLD_NAMES, path.name


@pytest.mark.parametrize("module, name", [
    ("core.probabilisticEvaluator", "ProbabilisticEvaluator"),
    ("core.scenariosGenerator", "ScenariosGenerator"),
    ("core.sampling", "ClassicalSampling"),
    ("core.sampling.voronoiSampling", "VoronoiSampling"),
    ("data", "DVH"),
    ("data", "Scenario"),
    ("data._patientData", "PatientData"),
    ("data.clinicalGoals", "DXClinicalGoal"),
    ("data.uncertaintyModel._Gaussian3D", "Gaussian3DUncertaintyModel"),
    ("utils", "Timer"),
    ("utils", "resample_image"),
    ("utils", "resampling_grid"),
])
def test_old_import_names_still_work(module, name):
    assert hasattr(importlib.import_module(f"Probabilistic_Evaluation.{module}"), name)
