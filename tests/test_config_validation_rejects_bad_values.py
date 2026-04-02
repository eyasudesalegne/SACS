import pytest

from brain_sim.config import load_config
from brain_sim.validate_config import validate_run_config, DT_MIN_S, DT_MAX_S


def test_validator_rejects_bad_dt_and_negative_taus_and_sigmas():
    cfg = load_config("default")

    # dt too small
    cfg.dt = DT_MIN_S / 10.0
    errors, warnings = validate_run_config(cfg)
    assert any("run.dt" in e for e in errors)

    # dt too large
    cfg = load_config("default")
    cfg.dt = DT_MAX_S * 2.0
    errors, warnings = validate_run_config(cfg)
    assert any("run.dt" in e for e in errors)

    # negative synapse tau
    cfg = load_config("default")
    cfg.synapses.ampa.tau_decay_s = -0.01
    errors, warnings = validate_run_config(cfg)
    assert any("synapses.ampa.tau_decay_s" in e for e in errors)

    # negative OU sigma
    cfg = load_config("default")
    cfg.bg_ou.sigma_E = -0.1
    errors, warnings = validate_run_config(cfg)
    assert any("run.bg_ou.sigma_E" in e for e in errors)
