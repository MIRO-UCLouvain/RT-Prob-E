"""Reading of the clinical goals JSON file."""

import json

import numpy as np

import Probabilistic_Evaluation.io.clinicalgoalsIO as clinicalgoalsIO


def test_names_with_accents_are_read_as_the_editor_writes_them(tmp_path, monkeypatch):
    name = "Moelle épinière"
    goal = {"type": "Dmax", "ROI": name, "dose": 45.0, "lower_is_better": True, "priority": 1}
    path = tmp_path / "goals.json"
    path.write_text(json.dumps([goal], ensure_ascii=False), encoding="utf-8")

    def windowsOpen(file, mode="r", encoding=None):  # Windows reads text as cp1252 unless told otherwise
        return open(file, mode, encoding=encoding or "cp1252")

    monkeypatch.setattr(clinicalgoalsIO, "open", windowsOpen, raising=False)
    reader = clinicalgoalsIO.clinicalgoalsreader({name: np.ones((2, 2, 2), dtype=np.float32)})
    reader.resampledMasks = reader.maskDict
    reader.load_JSON_list(str(path))
    assert [g.maskName for g in reader.clinical_goals_list] == [name]
