# Representative Residential Demand Profile

## Rationale

The SQ-DRL dataset uses real NASA POWER solar and meteorological records for
Colombo, Sri Lanka. NASA POWER does not provide household electricity demand.
Foreign household smart-meter datasets were not substituted because residential
demand in Sri Lanka differs materially from UK/US demand. Sri Lanka has a
tropical climate, limited winter-heating demand, different appliance ownership
patterns, different tariff response behavior, and different morning/evening
household routines.

Using a foreign smart-meter dataset could therefore introduce a misleading demand
distribution while giving a false impression of realism. A Sri Lanka-specific
representative profile is more defensible for this study because it preserves the
expected residential shape used throughout the project: low overnight demand,
a morning activity peak, and a stronger evening peak.

## Nominal Profile Generation

The nominal profile is renamed:

**Representative Residential Demand Profile**

It is generated as an hourly residential demand shape with:

- Base household load
- Morning peak during early household activity hours
- Evening peak during high residential activity and lighting/cooling hours
- Non-negative demand at all times
- A configured maximum household demand cap

The profile remains representative rather than measured. This limitation is
explicitly reported in the paper and should not be described as real smart-meter
demand.

## Robustness Scenarios

Three deterministic demand magnitude scenarios are evaluated:

- Low Demand: nominal load multiplied by `0.8`
- Nominal Demand: nominal load multiplied by `1.0`
- High Demand: nominal load multiplied by `1.2`

The scaling preserves the daily shape and the morning/evening peaks while testing
controller robustness to plausible household demand uncertainty. Values are
clipped to the configured household maximum and constrained to be non-negative.

## Contribution To Robustness Claims

The low/nominal/high analysis does not replace measured Sri Lankan demand data.
Instead, it strengthens the experimental methodology by showing whether SQ-DRL
and baselines remain safe and cost-effective under systematic demand variation
around the representative Sri Lankan residential profile. This directly supports
generalization claims without importing demand patterns from climates and
lifestyles that are not comparable to Colombo.

