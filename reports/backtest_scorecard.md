| Check | Result | Threshold | Status |
|---|---:|---:|---|
| Max exact-strategy delta | 0.00 s | ≤ 0.05 s | PASS |
| Dry LODO MAE | 17.22 s | ≤ 2.5 s | FAIL |
| Mixed/SC LODO MAE | 75.42 s | ≤ 5.0 s | FAIL |
| Per-lap clean-pace MAE | 1.296 s/lap | display only | — |
| Incident-clean dry MAE | 8.98 s | 17 drivers; 3 incident exclusions | — |
| Position accuracy (±1) | 26.4% | ≥ 85% | FAIL |
| Incident-adjusted LODO MAE | 51.43 s | display only | — |
| Directional accuracy | 65.2% | 448 pairs | — |

LODO mode: clean pace only. Suite B does not pass rival timing data to the Step 4 traffic engine, so full-traffic MAE is not measured.

## Race results

| Race | Profile | Status | Exact | LODO | Dry MAE | Mixed/SC MAE | Clean pace MAE | Incident-clean dry MAE | Position | Guardrails |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bahrain Grand Prix | dry high-degradation | completed | 20 | 20 | 17.22 s | N/A | 0.364 s/lap | 8.98 s | 45.0% | 3/3 |
| Monaco Grand Prix | street circuit / safety car | completed | 18 | 18 | N/A | 73.19 s | 1.642 s/lap | N/A | 5.6% | 3/3 |
| British Grand Prix | wet / mixed | completed | 15 | 15 | N/A | 78.11 s | 2.556 s/lap | N/A | 26.7% | 3/3 |

## Physical guardrails

- PASS — Bahrain Grand Prix: wet race on dry slicks (observed `518.7787`; required delta > +60.0 seconds)
- PASS — Bahrain Grand Prix: stint extended 12 laps past max_useful_life (observed `{'max_useful_life': 22, 'extended_age': 34, 'cliff_penalty_seconds': 128.3566, 'pace_at_useful_life': 90.9894, 'pace_at_extended_age': 93.8535}`; required non-zero cliff penalty and slower pace at +12 laps)
- PASS — Bahrain Grand Prix: full safety-car pit loss (observed `{'safety_car_pit_loss_seconds': 12.8825, 'green_flag_pit_loss_seconds': 24.774}`; required SC pit loss is lower than adjacent green-flag stop)
- PASS — Monaco Grand Prix: wet race on dry slicks (observed `581.4914`; required delta > +60.0 seconds)
- PASS — Monaco Grand Prix: stint extended 12 laps past max_useful_life (observed `{'max_useful_life': 18, 'extended_age': 30, 'cliff_penalty_seconds': 142.4446, 'pace_at_useful_life': 90.3916, 'pace_at_extended_age': 92.6258}`; required non-zero cliff penalty and slower pace at +12 laps)
- PASS — Monaco Grand Prix: full safety-car pit loss (observed `{'safety_car_pit_loss_seconds': 12.5167, 'green_flag_pit_loss_seconds': 24.0705}`; required SC pit loss is lower than adjacent green-flag stop)
- PASS — British Grand Prix: wet race on dry slicks (observed `516.1934`; required delta > +60.0 seconds)
- PASS — British Grand Prix: stint extended 12 laps past max_useful_life (observed `{'max_useful_life': 24, 'extended_age': 36, 'cliff_penalty_seconds': 121.2793, 'pace_at_useful_life': 91.2269, 'pace_at_extended_age': 94.3207}`; required non-zero cliff penalty and slower pace at +12 laps)
- PASS — British Grand Prix: full safety-car pit loss (observed `{'safety_car_pit_loss_seconds': 14.9937, 'green_flag_pit_loss_seconds': 28.834}`; required SC pit loss is lower than adjacent green-flag stop)

## LODO incident notes

- Bahrain Grand Prix — HUL (#27): Slow Pit Stop: +11.8s (14.3s stationary); raw error -44.05 s, incident-adjusted error -32.25 s.
- Bahrain Grand Prix — GAS (#10): Slow Pit Stop: +5.0s (7.5s stationary); raw error 2.96 s, incident-adjusted error 7.96 s.
- Bahrain Grand Prix — BOT (#77): Slow Pit Stop: +50.2s (52.7s stationary); raw error -51.23 s, incident-adjusted error -1.03 s.
- Bahrain Grand Prix — SAR (#2): Slow Pit Stop: +11.0s (13.5s stationary); raw error -96.51 s, incident-adjusted error -85.51 s.
- Monaco Grand Prix — BEA (#87): Slow Pit Stop: +26.1s (28.6s stationary); raw error -305.87 s, incident-adjusted error -279.77 s.
- Monaco Grand Prix — BOR (#5): Slow Pit Stop: +13.2s (15.7s stationary); raw error -308.62 s, incident-adjusted error -295.42 s.
- British Grand Prix — PIA (#81): Slow Pit Stop: +11.5s (14.0s stationary); raw error -58.48 s, incident-adjusted error -46.98 s.
- British Grand Prix — TSU (#22): Slow Pit Stop: +11.3s (13.8s stationary); raw error 53.22 s, incident-adjusted error 64.52 s.

## Worst-performing drivers

| Race | Driver | Time absolute error | Position error |
|---|---|---:|---:|
| Monaco Grand Prix | BOR (5) | 308.620 s | 12 |
| Monaco Grand Prix | BEA (87) | 305.868 s | 11 |
| British Grand Prix | STR (18) | 252.170 s | 6 |
| British Grand Prix | BEA (87) | 148.544 s | 9 |
| British Grand Prix | LEC (16) | 124.275 s | 10 |

**Overall:** FAIL

