"""Keeps the pre-calculated doses, in memory or in a folder."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from Probabilistic_Evaluation.logging_utils import logger


class DoseStore:
    """
    The doses of the library, one per combination of setup error and density error.

    Without a folder, only the box around the ROIs is kept, in memory. With a folder, every dose is written there on the whole
    grid. It is then used again in a next run, also with other ROIs, goals or standard deviations, and an interrupted run
    goes on where it stopped.

    Attributes
    ----------
    folder : Path or None
        Where the doses are stored.
    """

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder is not None else None
        self._doses = {}
        self._box = None

    def open(self, patient, engine, box: tuple):
        """
        Start with this case and engine. Stops when the folder holds doses of another case, plan or engine setting.

        Parameters
        ----------
        patient : PatientData
            The case.
        engine : ProtonDoseEngine
            The engine that calculates the doses.
        box : tuple of np.ndarray
            Voxel indices along x, y and z that will be asked for.
        """
        self._doses = {}
        self._box = np.ix_(*box)
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        description = json.loads(json.dumps({
            "Grid Size": [int(n) for n in patient.doseImage.shape],
            "Spacing": [round(float(s), 6) for s in patient.spacing],
            "Beam Directions": np.round(np.asarray(engine.beam_directions, dtype=float), 6).tolist(),
            "Planned Dose": hashlib.sha256(np.ascontiguousarray(patient.doseImage, dtype=np.float32).tobytes()).hexdigest(),
            "Engine": engine.settings(),
        }, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)))
        file = self.folder / "library.json"
        if file.exists():
            stored = json.loads(file.read_text(encoding="utf-8"))
            different = [key for key in description if stored.get(key) != description[key]]
            if different:
                raise ValueError(f"The dose library in {self.folder} belongs to another calculation (different: {', '.join(different)}). Use another folder.")
        else:
            file.write_text(json.dumps(description, indent=4), encoding="utf-8")

    def _file(self, shift, density) -> Path:
        x, y, z = (round(float(s), 3) + 0.0 for s in shift)  # + 0.0 turns -0.0 into 0.0
        return self.folder / f"dose_x{x:+.3f}_y{y:+.3f}_z{z:+.3f}_density{round(float(density), 3) + 0.0:+.3f}.npy"

    def has(self, shift, density) -> bool:
        """Tell if this dose is stored in the folder."""
        return self.folder is not None and self._file(shift, density).exists()

    def add(self, key, shift, density, dose=None):
        """
        Keep a new dose, or find the stored one when no dose is given.

        Parameters
        ----------
        key : hashable
            Name under which ``get`` finds the dose again.
        shift, density
            The errors for which it was calculated.
        dose : np.ndarray or None
            Dose per beam on the whole grid.
        """
        if self.folder is None:
            self._doses[key] = np.stack([np.asarray(beam)[self._box] for beam in dose]).astype(np.float32)
            return
        file = self._file(shift, density)
        if dose is not None:
            unfinished = file.with_suffix(".tmp")
            with open(unfinished, "wb") as f:
                np.save(f, np.asarray(dose, dtype=np.float32))
            os.replace(unfinished, file)  # a file with the final name is always complete
        else:
            logger.debug(f"Using the stored dose {file.name}.")
        self._doses[key] = file

    def get(self, key) -> np.ndarray:
        """Dose per beam in the box, of shape (beams, nx, ny, nz)."""
        dose = self._doses[key]
        if isinstance(dose, Path):
            stored = np.load(dose, mmap_mode="r")
            dose = np.stack([beam[self._box] for beam in stored])
        return dose
