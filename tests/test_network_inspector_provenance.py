import json
import os
from pathlib import Path

import pytest

QtWidgets = None
for mod in ("PyQt5.QtWidgets", "PySide6.QtWidgets"):
    try:
        QtWidgets = __import__(mod, fromlist=["QApplication"])
        break
    except Exception:
        QtWidgets = None

pytestmark = pytest.mark.skipif(QtWidgets is None, reason="Qt bindings (PyQt5/PySide6) not installed")


def _get_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QApplication = getattr(QtWidgets, "QApplication")
    app = QApplication.instance()
    if app is None:
        app = QApplication(["brain_sim-tests"])
    return app


def test_provenance_map_loads_without_crash(tmp_path: Path):
    _get_qapp()
    from brain_sim.gui.network_3d_view import BrainNetwork3DView

    payload = {
        "schema_version": 1,
        "edges": [
            {
                "pre": "AMY",
                "post": "PFC",
                "synapse_type": "exc",
                "group": "structural",
                "confidence": 0.5,
                "citation_tags": ["doi:10.x/y"],
                "rationale": "toy",
            }
        ],
    }
    (tmp_path / "connectome_provenance.json").write_text(json.dumps(payload), encoding="utf-8")

    view = BrainNetwork3DView(build_ui=False)
    view.set_run_dir(tmp_path)

    assert ("AMY", "PFC") in view._prov_map
    prov = view._format_provenance(view._prov_map[("AMY", "PFC")])
    assert prov["group"] == "structural"
    assert prov["confidence"] == 0.5
