# AnalogCast

## Abstract

Forecasts of electricity demand and traffic often rely on weekly patterns. Can the trajectories that followed similar past events improve these forecasts? Here we introduce AnalogCast, which combines five such trajectories with a weekly profile in one feature for a frozen tabular foundation model. Each historical entry uses only earlier observations. We evaluate 104 series–horizon combinations spanning 4 to 30 days. Averaged equally across nine hourly datasets and three seeds, mean absolute error falls by 6.39\% relative to a lag-augmented TabPFN forecaster. In an exploratory analysis of 36 settings, adding matched trajectories to the weekly profile in future rows reduces error by 2.34\%. On the full panel, simply averaging the feature with the original forecast comes within 0.31\% of AnalogCast. The gains in point accuracy come with poorer interval coverage, which falls from 78.1\% to 67.5\% at a nominal 80\% level.

## Framework

![AnalogCast framework](docs/fig1_method.png)

## Quick start

Run these commands from the repository root with Python 3.10 or newer.
The local TabPFN regressor requires access to its checkpoint. Use your
existing model cache or configure checkpoint access before prediction. For checkpoint access and license details, see [Prior Labs](https://ux.priorlabs.ai/).

```bash
python -m pip install -e .
python -m ra_tabpfn history.csv --time date --target OT --horizon 96 --out forecast.csv
```

Provide a single series with one row per hour through the last known timestamp.
Keep timestamps increasing and equally spaced. Leave missing values blank
and omit future rows. The output path must be new. The point forecast is
`q50`. The output also includes the other deciles from `q10` through `q90`.

| Horizon in hours | Minimum history at the first forecast |
| ---: | ---: |
| 96 | 3,552 |
| 192 | 4,800 |
| 336 | 6,672 |
| 720 | 11,664 |

The model uses 2,304 hours for the forecast table and holds out twelve
horizons between ranker training and evaluation. To make rolling forecasts,
keep `--first-origin` fixed at the initial history row count as you extend
the CSV. In Python, reuse the fitted object on each longer prefix.

```python
import pandas as pd
from ra_tabpfn import HourlyRA

history = pd.read_csv("history.csv", parse_dates=["date"], index_col="date")["OT"]
model = HourlyRA(history, 96)
forecast = model.forecast(history)
print(forecast["q50"])
```

