# Probabilistic Evaluation for Treatments Plans in Radiation Therapy

This repository is the base module for performing probabilistic evaluation of optimized treatment plans in radiation therapy.
The goal is to provide a clear visualisation and analysis of uncertainties affect the dose distribution and the clinical goals.
This library is not made for optimization purposes, but rather for evaluation of already optimized plans to allow clinicians to make better-informed decisions on
trade-offs between organ-at-risk sparing and target coverage under uncertainty.

**This repository is not intended for clinical use.**

## Installation

```bash
pip install Prob-E
```

### Optional: Streamlit-based UI tools

Two interactive, browser-based tools live in `Probabilistic_Evaluation.ui`
and are available as an optional extra, since they depend on
[Streamlit](https://streamlit.io/) (the results viewer also uses
[streamlit-aggrid](https://pypi.org/project/streamlit-aggrid/) for its
tables):

```bash
pip install Prob-E[ui]
```

**Clinical goals editor** — add, copy, delete and edit the goals in a
clinical goals JSON file:

```python
from Probabilistic_Evaluation.ui import edit_clinical_goals

edit_clinical_goals("clinical_goals.json")  # opens the editor in a browser tab
```

or, from a shell:

```bash
rt-eval-goals clinical_goals.json
```

**Results viewer** — browse a folder of probabilistic evaluation result JSON
files, one browser tab per file, with a draggable, color-coded table of
probabilistic objectives (drag rows to reorder, save/load that order) and a
read-only table of non-probabilistic ones:

```python
from Probabilistic_Evaluation.ui import view_results

view_results("Results")  # opens one tab per *.json file in that folder
```

or, from a shell:

```bash
rt-view-results Results
```

Calling any of these without the `ui` extra installed raises a clear error
telling you to install it, rather than an import traceback.

## Structure

Every part only uses the parts below it. The four working parts do not use each other.

| Layer | Part | What it holds |
|---|---|---|
| Outside world | `io/`, `ui/` | DICOM and goals file; goals editor and results viewer |
| Loop | `evaluate.py` | check, prepare, run all scenarios, collect the values |
| Working parts | `scenarios/` | scenario table, Voronoi grid (photon), random treatments (proton) |
| | `dose/` | dose of a scenario: `PhotonShift` (blur and shift the planned dose), `ProtonLibrary` (nearest pre-calculated dose) |
| | `goals/` | dose-volume histogram and the seven goal types |
| | `results/` | passing rates, table, JSON file, code version |
| Descriptions | `case/` | dose, ROI masks, contours, resampling |
| | `uncertainty/` | setup errors, from the PTV margin or manual input; density error |

`logging_utils.py` and `timing.py` can be used everywhere. Shifts are in mm and doses in Gy; voxels are only used
inside the sampling grid, the resampling and the dose lookup.

```python
import numpy as np
from Probabilistic_Evaluation.case import PatientData
from Probabilistic_Evaluation.dose import PhotonShift
from Probabilistic_Evaluation.evaluate import evaluate, make_scenarios
from Probabilistic_Evaluation.goals import DXClinicalGoal
from Probabilistic_Evaluation.scenarios import VoronoiSampling
from Probabilistic_Evaluation.uncertainty import Gaussian3DUncertaintyModel

# dose (Gy) and masks are 3D arrays (x, y, z) on the same grid
patient = PatientData(dose, {"CTV": ctv}, np.array([1.0, 1.0, 1.0]), prescribedDose=50.4)
patient.clinicalGoalsList = [DXClinicalGoal(47.9, "CTV", lower_is_better=False, probabilistic=True, volume=0.98)]

uncertainty = Gaussian3DUncertaintyModel(marginSize=3, n=28, simulateRandom=True)
sampler = VoronoiSampling(uncertainty, max_displacements=np.array([10.0, 10.0, 10.0]), probabilityMass=0.99)

result = evaluate(patient, uncertainty, make_scenarios(patient, sampler), PhotonShift())
print(result.table())
result.save_json("result.json")
```

## Protons (first draft)

The dose of a proton plan changes shape when the patient moves or the density is wrong, so the planned dose cannot simply be
shifted. `ProtonLibrary` calculates the dose once for a grid of setup errors combined with a series of density errors. Every
fraction of a treatment then takes the nearest of these doses, and only the error that is left over is applied by moving that dose.

There are no Voronoi cells for protons. Every simulated treatment draws one systematic setup error and one density error, and
every fraction draws its own random setup error. All treatments count equally, so the passing rate is an estimate and not a
lower bound.

The only part to write is the dose engine. All arrays are on the grid of the patient, with axes (x, y, z):

```python
from Probabilistic_Evaluation.dose import ProtonDoseEngine, ProtonLibrary, water_equivalent_depth
from Probabilistic_Evaluation.scenarios import RandomTreatmentSampling
from Probabilistic_Evaluation.uncertainty import SetupDensityUncertaintyModel


class MyEngine(ProtonDoseEngine):
    beam_directions = [[0, 1, 0], [1, 1, 0]]  # direction of travel of every beam, on the axes of the dose grid

    def dose(self, shift, density):
        """Dose in Gy of the whole treatment, of shape (beams, nx, ny, nz)."""
        # beams move by +shift mm with respect to the patient, density of the whole CT times 1 + density / 100
        ...

    def water_depth(self):
        """Water-equivalent depth in mm, of shape (beams, nx, ny, nz)."""
        return np.stack([water_equivalent_depth(self.stopping_power, self.spacing, d) for d in self.beam_directions])

    def settings(self):
        return {"Particles": 1e7}  # stored with the results; another value needs another library folder


uncertainty = SetupDensityUncertaintyModel(Gaussian3DUncertaintyModel(marginSize=3, n=28, simulateRandom=True), density_sigma=1.5)
sampler = RandomTreatmentSampling(uncertainty, number_of_treatments=1000, seed=0)
dose_model = ProtonLibrary(MyEngine(), folder="library_of_this_plan")

result = evaluate(patient, uncertainty, make_scenarios(patient, sampler), dose_model)
```

By default the library has 33 setup errors x 7 density errors, up to 3 standard deviations. Set the number of density errors
with `ProtonLibrary(MyEngine(), number_of_density_errors=3)`; it must be odd, because zero is always one of them. Doses in `folder` are used again
in a next run of the same plan, and an interrupted calculation goes on where it stopped.

**To add an uncertainty**, describe it in `uncertainty/`, give it a column in the scenario table, and let a dose model
handle it and name it in `supports`. A run stops when the dose model cannot handle one of the errors.

**To add a dose model**, write a class like `PhotonShift` with `supports`, `prepare` and `dose`.

**Old import names** (`core/`, `data/` and `utils.py`) still work and point to the new parts. New code should not use
them.
