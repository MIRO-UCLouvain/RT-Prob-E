"""The patient that is evaluated: dose, ROI masks, spacing and clinical goals."""

import numpy as np

from Probabilistic_Evaluation.case.grid import resample_image, resample_mask, resampling_grid
from Probabilistic_Evaluation.logging_utils import logger


class PatientData:
    """
    A class to store and manage patient data including CT images, dose images, and structure masks.

    Attributes
    ----------
    ctImage : np.ndarray
        A 3D numpy array representing the CT image of the patient.
    doseImage : np.ndarray
        A 3D numpy array representing the dose distribution for the patient.
    maskDict : dict
        A dictionary where keys are structure names (str) and values are 3D numpy arrays representing binary masks for those structures.
    clinicalGoalsList : list
        A list of clinical goal objects associated with the patient.
    spacing : np.ndarray
        A numpy array representing the voxel spacing in each dimension (x, y, z).
    scenarioList : list
        A list of scenario objects associated with the patient.

    Methods
    -------
    getClinicalGoalsForStructure(structureName: str) -> list
        Returns a list of clinical goals associated with the specified structure name.
    ignoreUnreachableGoals()
        Removes the goals that ask for the dose to a larger volume than their structure has.
    getMask(structureName: str) -> np.ndarray
        Returns the mask array for the specified structure name.
    resample(newSpacing: np.ndarray)
        Resamples the dose and the masks to a new spacing.
    """

    def __init__(self, doseImage: np.ndarray, maskDict: dict, spacing: np.ndarray, patientID= None,prescribedDose=None):
        # check matrix dimensions matches
        for structureName, mask in maskDict.items():
            if mask.shape != doseImage.shape:
                raise ValueError(f"Mask for structure '{structureName}' must have the same dimensions as the dose image.")

        self._doseImage = doseImage
        self._maskDict = maskDict
        self._clinicalGoalsList = []
        self._probabilisticGoalsList = []
        self.patientID = patientID
        self._spacing = spacing
        self.scenarioList = []
        self.prescribedDose = prescribedDose
        logger.info(f"PatientData initialized for patientID: {self.patientID} with prescribed dose: {self.prescribedDose} and masks: {list(maskDict.keys())}")
        logger.debug(f"Dose image shape: {doseImage.shape}, Spacing: {spacing}, Number of masks: {len(maskDict)} ")
    @property
    def doseImage(self) -> np.ndarray:
        return self._doseImage

    @doseImage.setter
    def doseImage(self, newDoseImage: np.ndarray):
        if newDoseImage.shape != self._doseImage.shape:
            raise ValueError("New dose image must have the same dimensions as the existing dose image.")
        self._doseImage = newDoseImage

    @property
    def maskDict(self) -> dict:
        return self._maskDict

    @maskDict.setter
    def maskDict(self, newMaskDict: dict):
        for structureName, mask in newMaskDict.items():
            if mask.shape != self._doseImage.shape:
                raise ValueError(f"Mask for structure '{structureName}' must have the same dimensions as the dose image.")
        self._maskDict = newMaskDict

    @property
    def spacing(self) -> np.ndarray:
        return self._spacing

    @spacing.setter
    def spacing(self, newSpacing: np.ndarray):
        for dim in newSpacing:
            if dim <= 0:
                raise ValueError("Spacing values must be positive.")
        self._spacing = newSpacing

    @property
    def clinicalGoalsList(self) -> list:
        return self._clinicalGoalsList

    @clinicalGoalsList.setter
    def clinicalGoalsList(self, newClinicalGoalsList: list):
        self._clinicalGoalsList = newClinicalGoalsList
        self._probabilisticGoalsList = [goal for goal in newClinicalGoalsList if goal.probabilistic]
        logger.debug(f"Clinical goals assigned for patientID {self.patientID}: {len(newClinicalGoalsList)} goals, of which {len(self._probabilisticGoalsList)} probabilistic.")
        missing = list(dict.fromkeys(goal.maskName for goal in newClinicalGoalsList if goal.maskName not in self._maskDict))
        if missing:
            logger.debug(f"Clinical goals refer to ROIs that are not in maskDict, evaluating them will fail: {missing}")

    @property
    def probabilisticGoalsList(self) -> list:
        return self._probabilisticGoalsList

    def ignoreUnreachableGoals(self):
        """
        Remove the goals that ask for the dose to a larger volume than their structure has (e.g. D5cc on 2 cc), with an
        error message for each of them. All other goals are kept.
        """
        unreachable = set()
        for goal in {id(g): g for g in [*self._clinicalGoalsList, *self._probabilisticGoalsList]}.values():
            mask = self._maskDict.get(goal.maskName)
            if mask is None:
                continue
            volume = np.sum(mask) * np.prod(self._spacing) / 1000.0  # convert mm^3 to cc, as in DVH
            if not goal.is_reachable(volume):
                logger.error(f"Clinical goal {goal} for {goal.maskName} is ignored: the structure is only {volume:.4f} cc.")
                unreachable.add(id(goal))
        if unreachable:
            self._clinicalGoalsList = [goal for goal in self._clinicalGoalsList if id(goal) not in unreachable]
            self._probabilisticGoalsList = [goal for goal in self._probabilisticGoalsList if id(goal) not in unreachable]

    def settings(self) -> dict:
        """Settings of the dose to store with the results. Lengths are in mm and doses in Gy."""
        return {
            "Spacing": np.asarray(self._spacing),
            "Grid Size": self._doseImage.shape,
            "Prescribed Dose": self.prescribedDose,
        }

    def getClinicalGoalsForStructure(self, structureName: str) -> list:
        """
        Return a list of clinical goals associated with the specified structure name.

        Parameters
        ----------
        structureName : str
            The name of the structure to retrieve clinical goals for.

        Returns
        -------
        list
            A list of clinical goal objects associated with the specified structure name.
        """
        goals = [goal for goal in self._clinicalGoalsList if goal.maskName == structureName]
        if not goals:
            raise KeyError(f"No clinical goals found for structure '{structureName}'.")
        return goals

    def getMask(self, structureName: str) -> np.ndarray:
        """
        Return the mask array for the specified structure name.

        Parameters
        ----------
        structureName : str
            The name of the structure to retrieve the mask for.

        Returns
        -------
        np.ndarray
            The mask array for the specified structure name.
        """
        mask = self._maskDict.get(structureName, None)
        if mask is None:
            raise KeyError(f"Structure '{structureName}' not found in maskDict.")
        return mask

    def resample(self, newSpacing: np.ndarray):
        """
        Resample the dose and the masks to a new spacing, on one common grid.

        Does nothing when the spacing is already equal (within 0.001 mm). The masks are resampled from voxels,
        which keeps their volume but not detail smaller than the old voxels: import the data at the new spacing
        when the contours are available.

        Parameters
        ----------
        newSpacing : np.ndarray
            The new voxel spacing in mm (x, y, z).
        """
        spacing = np.asarray(self._spacing, dtype=float)
        newSpacing = np.asarray(newSpacing, dtype=float)
        if np.allclose(spacing, newSpacing, rtol=0, atol=1e-3):
            return
        logger.warning(f"Dose and masks are resampled from {spacing} mm to {newSpacing} mm. Masks are more accurate when the data is imported at this spacing.")

        origin = spacing / 2  # voxel centres measured from the grid corner, which stays in place
        newGridSize, newOrigin = resampling_grid(self._doseImage.shape, spacing, origin, newSpacing)
        self._doseImage = resample_image(self._doseImage, spacing, origin, newSpacing, newGridSize, newOrigin)

        # goals normally share their mask array with maskDict: resample every array once and keep it shared
        resampled = {}
        def new_mask(mask):
            if id(mask) not in resampled:
                resampled[id(mask)] = (mask, resample_mask(mask, spacing, newSpacing, newGridSize))
            return resampled[id(mask)][1]
        self._maskDict = {name: new_mask(mask) for name, mask in self._maskDict.items()}
        for goal in {id(g): g for g in [*self._clinicalGoalsList, *self._probabilisticGoalsList]}.values():
            if hasattr(goal, "mask"):  # goals made with the old import names also hold their mask
                goal.mask = new_mask(goal.mask)
        self._spacing = newSpacing
