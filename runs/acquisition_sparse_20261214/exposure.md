# Would sampled paths retain the marker?

This is an exact calculation for fresh independent draws under two frozen CPU cold4 selector snapshots. It uses 96 development histories per rendering, three fitted seeds, and no world-model forecasts. The 16-path rows change only the number of hypothetical draws. Training used four paths.

## One sampled path

Percentages with 95% intervals over families. Conditional survival is averaged across example-level ratios. A dash means an admission probability was numerically zero.

| Data | Snapshot | Admitted | Final hit | Final given admission | Hit probability below 10⁻⁶ | Numerical zero |
|---|---|---:|---:|---:|---:|---:|
| v5b | initial | 96.3086 [96.3003, 96.3169] | 2.57676e-05 [1.51381e-05, 3.85355e-05] | 2.67535e-05 [1.57173e-05, 4.0011e-05] | 93.0556 | 0 |
| v5b | final | 97.917 [95.8345, 99.6527] | 92.0082 [88.5373, 95.1381] | 92.0082 [88.5373, 95.1382] | 7.29167 | 0 |
| v5c | initial | 96.2862 [96.2787, 96.2934] | 2.42466e-05 [1.42948e-05, 3.60849e-05] | 2.51822e-05 [1.48436e-05, 3.74788e-05] | 96.5278 | 0 |
| v5c | final | 99.6534 [98.9601, 100] | 95.8028 [92.9372, 98.2846] | 95.8028 [92.9372, 98.2846] | 3.125 | 0 |

## Does a group of paths contain both hits and misses?

For a given example and snapshot let p be its final marker hit probability. The probabilities for no hits, all hits and mixed status are (1−p)ᴷ, pᴷ and their remaining mass. The first two events together give constant status. Compute these probabilities before averaging. The table gives percentages. Brackets show 95% intervals for the mixed event.

| Data | Snapshot | Paths | No hits | All hits | Constant status | Mixed status |
|---|---|---:|---:|---:|---:|---:|
| v5b | initial | 4 | 99.9999 | 2.27623e-23 | 99.9999 | 0.00010307 [6.05524e-05, 0.000154142] |
| v5b | final | 4 | 7.98383 | 91.9893 | 99.9731 | 0.0269012 [0.00200066, 0.0715157] |
| v5b | initial | 16 | 99.9996 | 2.76953e-93 | 99.9996 | 0.000412279 [0.000242209, 0.000616564] |
| v5b | final | 16 | 7.97704 | 91.9228 | 99.8999 | 0.100122 [0.00793738, 0.263882] |
| v5c | initial | 4 | 99.9999 | 1.70739e-23 | 99.9999 | 9.69862e-05 [5.71794e-05, 0.000144339] |
| v5c | final | 4 | 3.91204 | 95.5248 | 99.4368 | 0.563171 [0.0627565, 1.2219] |
| v5c | initial | 16 | 99.9996 | 7.46707e-94 | 99.9996 | 0.000387943 [0.000228717, 0.000577355] |
| v5c | final | 16 | 3.60852 | 95.2915 | 98.9 | 1.09998 [0.190846, 2.24426] |

## Snapshot changes

Final minus initial, in percentage points. The JSON includes paired intervals, seed means, episode-level probabilities and quantiles across the 288 episode and seed combinations.

| Data | Single-path hit | No hits in four | Mixed status in four | Mixed status in sixteen |
|---|---:|---:|---:|---:|
| v5b | 92.0082 [88.5373, 95.1381] | -92.0161 [-95.1426, -88.5439] | 0.0267981 [0.0019193, 0.0714308] | 0.0997096 [0.00761359, 0.263559] |
| v5c | 95.8028 [92.9372, 98.2845] | -96.0879 [-98.3484, -93.3978] | 0.563074 [0.0626689, 1.22182] | 1.09959 [0.190496, 2.24389] |

Admission means at least one of the three consecutive display frames survived its first write. At the last offer, the historical memory must still contain a marked frame if any entered. Final hit requires at least one of those frames at the last prediction. Numerical zeros are finite-precision results.

A batch with no final hit can still produce a gradient. Other retained frames and earlier forecast errors may differ. Mixed marker status does not ensure different useful prediction losses. These probabilities do not measure the draws made by the optimizer, greedy deployment, or whether the reader uses the marker.

Intervals condition on the three fitted policies. Each of 20,000 paired bootstrap draws resamples the 32 families with all three siblings and all seeds grouped. The policy-only calculation enumerates pair states in double precision after fitting. It checks probability mass, direct logits, original greedy traces and marker alignment.

[Predeclared analysis](exposure_plan.md) · [Numerical results](exposure.json)
