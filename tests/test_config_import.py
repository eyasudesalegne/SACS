from brain_sim.config import RunConfig, load_config


def test_load_default_config_importable():
    cfg = load_config("default")
    assert isinstance(cfg, RunConfig)
    assert cfg.dt > 0
