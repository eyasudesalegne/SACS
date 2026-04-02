from brain_sim.gui.state import AppState


def test_state_roundtrip_defaults_stable():
    s = AppState()
    text = s.to_json()
    s2 = AppState.from_json(text)
    assert s2.ui.font_pt == s.ui.font_pt
    assert s2.ui.theme == s.ui.theme
    assert s2.runs_root == s.runs_root
