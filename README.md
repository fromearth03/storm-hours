# storm-hours

![Measured and forecast Dst index during the May 2024 storm](pictures/cover.webp)

How strong will the geomagnetic storm be in the next 1 to 6 hours?

Solar storms disturb power grids, GPS and satellites. Their strength is measured by the Dst index: near 0 nT on a quiet day, below -50 nT in a storm, about -400 nT in the May 2024 storm. This project forecasts Dst from the solar wind measured upstream of Earth, and compares machine learning with a physics formula and with the simplest possible guess.

![Forecasts made 3 hours earlier for two large storms](results/storms.png)

## Result

Trained on 1995-2011, settings chosen on 2012-2014, tested on 2015-2024 (85,178 hours). Average error (RMSE) in nT:

| Method | 1 h ahead | 3 h ahead | 6 h ahead | 3 h ahead, storm hours only |
|---|---|---|---|---|
| Persistence (no change) | 4.08 | 8.34 | 11.69 | 25.93 |
| Physics formula (O'Brien and McPherron, 2000) | 3.56 | 8.17 | 12.56 | 22.65 |
| Boosted trees | 3.23 | 7.07 | 9.82 | 19.55 |
| LSTM | 3.19 | 6.93 | 9.63 | 19.47 |
| **Average of trees and LSTM** | **3.17** | **6.87** | **9.40** | **18.82** |

Storm warnings: it is quiet now, will Dst fall below -50 nT in the next 6 hours? There were 1,660 such hours in the test years. The true skill statistic is the hit rate minus the false alarm rate.

| Method | Skill when the forecast itself must reach -50 nT | Skill with a tuned warning level | Hours caught with the tuned level | False alarms with the tuned level |
|---|---|---|---|---|
| Persistence | 0.000 | 0.603 | 1,209 | 10,193 |
| Physics formula | 0.389 | 0.698 | 1,365 | 10,064 |
| Boosted trees | 0.254 | 0.763 | 1,416 | 7,320 |
| LSTM | 0.247 | 0.763 | 1,499 | 11,363 |
| Average | 0.238 | **0.766** | 1,456 | 9,007 |

What this shows:

- Machine learning has the lowest average error at every lead time, 18% below persistence at 3 hours and 20% at 6 hours.
- A low average error does not make a good alarm. Models trained on average error are cautious, and with the plain -50 nT rule the physics formula gives better warnings than any of them.
- Choosing the warning level on the 2012-2014 data fixes this, and then the learned models are ahead. The price is many false alarms: about 6 of 7 warnings are wrong.
- The start of a sudden storm is still missed. In May 2024 the 3 hour forecast falls about 2 hours late, because the solar wind that caused the storm had not yet reached the upstream satellite.
- The LSTM also gives a range that should hold the truth 80% of the time. It does so 81.9% of the time overall, but only 73.5% in storms, so it is too sure of itself when it matters most.

## Data

NASA [OMNI2](https://omniweb.gsfc.nasa.gov/) hourly data, 1995 to 2024: magnetic field, speed, density and pressure of the solar wind, and the Dst index. Short gaps are filled from the past only, never from later hours.

## Run it

```
pip install -r requirements.txt
pytest
python storm.py
```

It downloads the data, trains on a CPU or GPU and writes `results/`. On a 4 core CPU it takes about 30 minutes.

## Limits

- OMNI is cleaned after the fact, and part of the recent Dst index is provisional. A live forecast would have noisier inputs, so its scores would be lower.
- OMNI shifts the solar wind to the time it reaches Earth. A live system would gain part of that travel time, up to about an hour, which is not counted here.
- Hours in a row are not independent, so the 1,660 warning hours come from far fewer separate storms.
- Storms from 2015 to 2024 include very few extreme ones. The scores say little about a storm larger than May 2024.
