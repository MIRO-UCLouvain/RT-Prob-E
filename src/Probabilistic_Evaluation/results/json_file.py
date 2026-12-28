"""Write the results to a JSON file, which the results viewer reads."""

import json

import numpy as np
import pandas as pd


def save_json(filepath, table: pd.DataFrame, probabilities, shifts, patient_id, settings: dict, other_errors: dict = None):
    """
    Save the results as a compact but readable JSON file, with what is needed to repeat the evaluation.

    Parameters
    ----------
    filepath : str
        Where to save the file.
    table : pd.DataFrame
        One row per goal, as made by EvaluationResult.table.
    probabilities : np.ndarray
        Probability of every scenario.
    shifts : np.ndarray
        Setup error of every scenario in mm.
    patient_id : str or None
        Patient ID.
    settings : dict
        Code version, date, uncertainty model, sampling and dose settings.
    other_errors : dict or None
        Other errors of every scenario by name, such as the density error in percent. Only written when there are any.
    """
    exported_table = table.copy()

    # Probability array is shared across goals; keep once at top-level only.
    if "Probability Array" in exported_table.columns:
        exported_table = exported_table.drop(columns=["Probability Array"])

    table_records = []
    for row in exported_table.to_dict(orient="records"):
        cleaned_row = _json_safe(row)
        is_probabilistic = bool(cleaned_row.get("Probabilistic Objective", False))
        if is_probabilistic and "Value Array" in cleaned_row:
            cleaned_row["Value Array"] = [round(v, 5) for v in cleaned_row["Value Array"]]

        # For non-probabilistic objectives, remove probabilistic metrics.
        if not is_probabilistic:
            for key in [
                "Success Array",
                "Value Array",
                "Passing Rate",
                "Cumulative Passing Rate",
            ]:
                cleaned_row.pop(key, None)

        # Drop remaining empty placeholders to keep the JSON compact.
        cleaned_row = {k: v for k, v in cleaned_row.items() if not _is_na(v)}
        table_records.append(cleaned_row)

    payload = {
        "Probability Mass": float(np.sum(probabilities)),
        "Patient ID": patient_id,
        "Settings": _json_safe(settings),
        "Probability Array": _json_safe(np.array(probabilities)),
        "Shift Array (mm)": _json_safe(np.round(shifts, 5)),
        **({"Other Errors": {name: _json_safe(np.round(error, 5)) for name, error in other_errors.items()}} if other_errors else {}),
        "Table": table_records,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Series):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return value


def _is_na(value):
    if value is None:
        return True
    if isinstance(value, str) and value.strip().upper() == "N/A":
        return True
    try:
        return bool(pd.isna(value))
    except Exception:
        return False
