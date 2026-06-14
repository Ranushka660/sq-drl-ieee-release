# Reviewer-Readiness Checklist

- Edge API applies the same SoC next-state shield as simulation.
- Evaluation windows are sequential one-week windows, not random states.
- MPC baseline is included for energy-management reviewer expectations.
- Train/validation/test split is explicit and non-overlapping.
- Realistic battery mode is the default: charge efficiency, discharge efficiency,
  and cycle-throughput cost are configurable.
- Terminal SoC deficit is penalized to prevent end-of-episode battery dumping.
- Quantization safety analysis checks FP32/INT8 disagreement near SoC boundaries.
- Cost tables include LKR and USD with logged exchange-rate metadata.
- Representative Residential Demand Profile is explicitly labeled and evaluated under low, nominal, and high demand scenarios.

