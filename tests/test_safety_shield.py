from sq_drl.safety.shield import BatterySafetyConfig, apply_soc_shield


def test_blocks_charge_above_soc_max():
    cfg = BatterySafetyConfig(charge_efficiency=1.0, discharge_efficiency=1.0)
    result = apply_soc_shield(0, 0.90, cfg)
    assert result.safe_action == 2
    assert result.shield_fired
    assert cfg.soc_min <= result.projected_soc <= cfg.soc_max


def test_blocks_discharge_below_soc_min():
    cfg = BatterySafetyConfig(charge_efficiency=1.0, discharge_efficiency=1.0)
    result = apply_soc_shield(1, 0.10, cfg)
    assert result.safe_action == 2
    assert result.shield_fired
    assert cfg.soc_min <= result.projected_soc <= cfg.soc_max

