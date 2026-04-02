from brain_sim.analytics_config import AnalyticsConfig


def test_analytics_config_to_toml_roundtrip():
    cfg = AnalyticsConfig(
        metrics=["simple_firing_rates", "intermediate_fano_factor"],
        params={"intermediate_fano_factor": {"bin_s": 0.025, "max_points": 1000}},
    )
    toml = cfg.to_toml()
    cfg2 = AnalyticsConfig.from_toml_str(toml)
    assert cfg2.metrics == cfg.metrics
    assert cfg2.params["intermediate_fano_factor"]["bin_s"] == 0.025
    assert cfg2.params["intermediate_fano_factor"]["max_points"] == 1000
