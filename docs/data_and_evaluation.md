# Data And Evaluation

The active dataset source is NASA POWER hourly solar and weather data for
Colombo, Sri Lanka, covering 2016-01-01 through 2020-12-31 in Local Solar Time.

The active split is year-disjoint:

- Train: 2016-2018
- Validation: 2019
- Test: 2020

NASA POWER does not provide household demand. The project therefore uses a
Representative Residential Demand Profile with Sri Lanka-oriented morning and
evening peaks. Demand robustness is evaluated with low, nominal, and high
scenarios around that nominal profile.

Useful commands:

```bash
python scripts/process_nasa_power_dataset.py --config configs/default.json
python scripts/evaluate_demand_robustness.py --config configs/default.json
python scripts/evaluate_baselines.py --config configs/default.json --horizon 72h
```

