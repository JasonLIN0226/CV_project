# PushT delay-nodes

The first 24 training families form a diagnostic panel. Natural and standardized pools are separate. The summary shows the final natural pool. Full histories and saturation rates are in the JSON.

Reader and actor pairs (17, 17), (17, 29), (17, 43). Exploratory paired intervals condition on these seeds and use 20,000 family bootstrap draws. Each family stays intact across methods, variants and objectives. Lower forecast error is better.

## v5b terminal

| Arm or difference | keep | survival | cost_gap | final_gain |
|---|---:|---:|---:|---:|
| B1_natural_30 | 0.66693 [0.66691, 0.66696] | 1.7346e-07 [9.3828e-08, 2.7753e-07] | 2.8592e-08 [1.4497e-08, 4.5946e-08] | 2.8592e-08 [1.4497e-08, 4.5946e-08] |
| delay_increasing_natural_30 | 0.73784 [0.60031, 0.86554] | 1 [1, 1] | 0.0013236 [0.00047743, 0.0022228] | 0.0013236 [0.00047743, 0.0022228] |
| delay_shuffled_natural_30 | 0.71433 [0.59254, 0.8272] | 1 [0.99999, 1] | 0.001266 [0.00043572, 0.0021515] | 0.001266 [0.00043572, 0.0021515] |
| delay_increasing_natural_30 - B1_natural_30 | 0.070909 [-0.066622, 0.19861] | 1 [1, 1] | 0.0013236 [0.0004774, 0.0022228] | 0.0013236 [0.0004774, 0.0022228] |
| delay_increasing_natural_30 - delay_shuffled_natural_30 | 0.023514 [-0.072217, 0.12104] | 2.3342e-06 [9.0511e-08, 5.0899e-06] | 5.7558e-05 [-2.4527e-08, 0.00017269] | 5.7558e-05 [-2.4527e-08, 0.00017269] |

## v5b mixed

| Arm or difference | keep | survival | cost_gap | final_gain |
|---|---:|---:|---:|---:|
| B1_natural_30 | 0 [0, 0] | 0 [0, 0] | -0.0038718 [-0.0044956, -0.0032871] | 3.7099e-05 [9.7606e-06, 7.1675e-05] |
| delay_increasing_natural_30 | 0.69197 [0.5562, 0.81471] | 0.98611 [0.95833, 1] | -0.0020892 [-0.0079309, 0.0028711] | -0.0019629 [-0.0088391, 0.0019258] |
| delay_shuffled_natural_30 | 0 [0, 0] | 0 [0, 0] | -0.0038068 [-0.0043775, -0.003247] | 3.7029e-05 [1.3171e-05, 7.2464e-05] |
| delay_increasing_natural_30 - B1_natural_30 | 0.69197 [0.5562, 0.81471] | 0.98611 [0.95833, 1] | 0.0017826 [-0.0037817, 0.0065712] | -0.002 [-0.0088852, 0.0018911] |
| delay_increasing_natural_30 - delay_shuffled_natural_30 | 0.69197 [0.5562, 0.81471] | 0.98611 [0.95833, 1] | 0.0017176 [-0.0038675, 0.0065244] | -0.0019999 [-0.0088871, 0.0018924] |

## v5c terminal

| Arm or difference | keep | survival | cost_gap | final_gain |
|---|---:|---:|---:|---:|
| B1_natural_30 | 0.49395 [0.44896, 0.5383] | 0.33333 [0.33333, 0.33333] | 0.0021882 [0.0012872, 0.0031535] | 0.0021882 [0.0012872, 0.0031535] |
| delay_increasing_natural_30 | 0.79388 [0.67471, 0.8973] | 0.98994 [0.97471, 1] | 0.005616 [0.0016636, 0.0092247] | 0.005616 [0.0016636, 0.0092247] |
| delay_shuffled_natural_30 | 0.72981 [0.60002, 0.84661] | 0.99992 [0.99977, 1] | 0.0079974 [0.0048352, 0.01167] | 0.0079974 [0.0048352, 0.01167] |
| delay_increasing_natural_30 - B1_natural_30 | 0.29993 [0.20511, 0.38208] | 0.6566 [0.64138, 0.66667] | 0.0034278 [-9.9543e-05, 0.0065191] | 0.0034278 [-9.9543e-05, 0.0065191] |
| delay_increasing_natural_30 - delay_shuffled_natural_30 | 0.064068 [-0.028881, 0.166] | -0.0099863 [-0.025062, 1.2556e-07] | -0.0023814 [-0.0054738, -6.0837e-05] | -0.0023814 [-0.0054738, -6.0837e-05] |

## v5c mixed

| Arm or difference | keep | survival | cost_gap | final_gain |
|---|---:|---:|---:|---:|
| B1_natural_30 | 8.5068e-22 [3.2892e-45, 2.552e-21] | 0 [0, 0] | -0.0017271 [-0.0020099, -0.0014431] | -2.0978e-06 [-6.8317e-06, 2.3449e-06] |
| delay_increasing_natural_30 | 0.65813 [0.54898, 0.76737] | 0.69457 [0.57558, 0.80805] | -0.0096383 [-0.018596, -0.0016283] | -0.011955 [-0.034846, 0.011228] |
| delay_shuffled_natural_30 | 3.6304e-38 [0, 9.2242e-38] | 0 [0, 0] | -0.0016486 [-0.001928, -0.0013697] | 1.0296e-06 [-2.251e-06, 4.5434e-06] |
| delay_increasing_natural_30 - B1_natural_30 | 0.65813 [0.54898, 0.76737] | 0.69457 [0.57558, 0.80805] | -0.0079113 [-0.016957, 0.000192] | -0.011952 [-0.034842, 0.011227] |
| delay_increasing_natural_30 - delay_shuffled_natural_30 | 0.65813 [0.54898, 0.76737] | 0.69457 [0.57558, 0.80805] | -0.0079898 [-0.017022, 0.00010274] | -0.011956 [-0.034848, 0.011226] |

