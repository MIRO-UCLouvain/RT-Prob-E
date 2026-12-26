import subprocess
from importlib import metadata
from pathlib import Path

from Probabilistic_Evaluation.case.grid import resample_image, resample_mask, resampling_grid
from Probabilistic_Evaluation.case.roi_mask import get_partial_volume_mask
from Probabilistic_Evaluation.dose.photon import shift_dose_for_enhanced_sampling, shift_dose_image
from Probabilistic_Evaluation.goals.dvh import linearInterpolator
from Probabilistic_Evaluation.timing import Timer, timed

def code_version() -> dict:
    """
    Version of this package, to store with the results.

    Returns
    -------
    dict
        "Package": the installed version. "Git": the commit, ending in "-dirty" when there are uncommitted
        changes. Each is None when it is not known, for example without git.
    """
    try:
        package = metadata.version("Prob-E")
    except metadata.PackageNotFoundError:
        package = None

    def git(*arguments):
        command = ["git", "--no-optional-locks", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)  # fails when installed inside another repository
        commit = git("describe", "--always", "--dirty")
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"Package": package, "Git": commit}
