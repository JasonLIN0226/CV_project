# Direct policy optimization on household replay

These are exploratory results on five previously inspected AI2-THOR development kitchens. The raw RGB reader is frozen. Each command is scored by lookup in 120 existing physical transitions. No new simulator sessions were run for this comparison. [Protocol](protocol.md) · [All paired results](summary.json)

Lower Brier is better. Success, success when a change was necessary, and coverage of the requested site are percentages. Mixed feedback averages the final Brier and mean earlier Brier equally. The direct DP arms optimize a stochastic policy and deploy greedily. Supervised starts incur extra pretraining.

## Cabinets and drawers

| Selector | Early Brier | Final Brier | Mixed | Success | Change needed | Site kept |
|---|---:|---:|---:|---:|---:|---:|
| Site coverage + confidence | 0.2831 | 0.2786 | 0.2809 | 62.0% | 63.1% | 66.7% |
| Original supervised, final | 0.2823 | 0.2833 | 0.2828 | 63.7% | 65.1% | 66.7% |
| Original supervised, mixed | 0.2857 | 0.2873 | 0.2865 | 61.7% | 64.2% | 66.7% |
| One improvement, final | 0.2723 | 0.2760 | 0.2741 | 58.2% | 59.4% | 48.0% |
| One improvement, mixed | 0.2911 | 0.3049 | 0.2980 | 56.1% | 56.9% | 51.3% |
| Direct DP, fresh, final | 0.2844 | 0.2954 | 0.2899 | 59.7% | 57.7% | 63.1% |
| Direct DP, fresh, mixed | 0.2842 | 0.2916 | 0.2879 | 60.3% | 59.8% | 63.7% |
| Direct DP, supervised start, final | 0.2961 | 0.3124 | 0.3042 | 58.8% | 61.3% | 66.7% |
| Direct DP, supervised start, mixed | 0.2976 | 0.3161 | 0.3068 | 58.5% | 59.8% | 66.7% |

| Paired difference | Final Brier [95%] | Success in points [95%] |
|---|---:|---:|
| Direct DP, supervised start, mixed minus Direct DP, fresh, mixed | +0.0244 [+0.0146, +0.0350] | -1.8 [-4.2, +0.8] |
| Direct DP, supervised start, final minus Direct DP, fresh, final | +0.0170 [-0.0088, +0.0429] | -0.9 [-5.0, +3.0] |
| Direct DP, fresh, mixed minus Direct DP, fresh, final | -0.0038 [-0.0231, +0.0188] | +0.6 [-1.8, +2.9] |
| Direct DP, supervised start, mixed minus Direct DP, supervised start, final | +0.0037 [-0.0081, +0.0177] | -0.2 [-2.2, +1.8] |
| Direct DP, supervised start, mixed minus Original supervised, mixed | +0.0287 [+0.0149, +0.0438] | -3.2 [-4.7, -1.8] |
| Direct DP, supervised start, final minus Original supervised, final | +0.0291 [+0.0060, +0.0521] | -4.9 [-6.6, -3.7] |
| Direct DP, fresh, mixed minus One improvement, mixed | -0.0132 [-0.0451, +0.0187] | +4.2 [+0.0, +8.4] |
| Direct DP, fresh, final minus One improvement, final | +0.0195 [-0.0138, +0.0489] | +1.5 [-4.6, +8.0] |
| Direct DP, fresh, mixed minus Site coverage + confidence | +0.0130 [-0.0087, +0.0347] | -1.8 [-2.4, -1.0] |
| Direct DP, fresh, final minus Site coverage + confidence | +0.0168 [-0.0043, +0.0354] | -2.4 [-5.0, +0.1] |
| Direct DP, supervised start, mixed minus Site coverage + confidence | +0.0375 [+0.0095, +0.0652] | -3.5 [-6.1, -0.9] |
| Direct DP, supervised start, final minus Site coverage + confidence | +0.0338 [+0.0122, +0.0544] | -3.3 [-5.0, -1.9] |

## Switches and appliances

| Selector | Early Brier | Final Brier | Mixed | Success | Change needed | Site kept |
|---|---:|---:|---:|---:|---:|---:|
| Site coverage + confidence | 0.2576 | 0.2570 | 0.2573 | 53.7% | 54.2% | 66.7% |
| Original supervised, final | 0.2569 | 0.2527 | 0.2548 | 51.9% | 52.0% | 36.9% |
| Original supervised, mixed | 0.2559 | 0.2473 | 0.2516 | 52.1% | 52.6% | 36.4% |
| One improvement, final | 0.2562 | 0.2515 | 0.2538 | 53.0% | 54.6% | 36.5% |
| One improvement, mixed | 0.2571 | 0.2514 | 0.2543 | 53.0% | 53.1% | 35.2% |
| Direct DP, fresh, final | 0.2550 | 0.2457 | 0.2504 | 52.8% | 53.3% | 35.2% |
| Direct DP, fresh, mixed | 0.2549 | 0.2456 | 0.2502 | 52.8% | 53.3% | 35.2% |
| Direct DP, supervised start, final | 0.2563 | 0.2496 | 0.2529 | 52.8% | 51.9% | 39.6% |
| Direct DP, supervised start, mixed | 0.2557 | 0.2491 | 0.2524 | 52.6% | 52.2% | 42.1% |

| Paired difference | Final Brier [95%] | Success in points [95%] |
|---|---:|---:|
| Direct DP, supervised start, mixed minus Direct DP, fresh, mixed | +0.0035 [-0.0015, +0.0108] | -0.2 [-1.1, +0.6] |
| Direct DP, supervised start, final minus Direct DP, fresh, final | +0.0039 [-0.0020, +0.0126] | +0.0 [-0.6, +0.6] |
| Direct DP, fresh, mixed minus Direct DP, fresh, final | -0.0001 [-0.0011, +0.0009] | +0.0 [+0.0, +0.0] |
| Direct DP, supervised start, mixed minus Direct DP, supervised start, final | -0.0005 [-0.0021, +0.0011] | -0.2 [-0.6, +0.0] |
| Direct DP, supervised start, mixed minus Original supervised, mixed | +0.0018 [-0.0045, +0.0082] | +0.5 [-0.6, +2.1] |
| Direct DP, supervised start, final minus Original supervised, final | -0.0031 [-0.0056, -0.0010] | +0.9 [+0.0, +2.4] |
| Direct DP, fresh, mixed minus One improvement, mixed | -0.0058 [-0.0143, +0.0002] | -0.2 [-1.1, +0.6] |
| Direct DP, fresh, final minus One improvement, final | -0.0058 [-0.0136, +0.0007] | -0.2 [-0.6, +0.0] |
| Direct DP, fresh, mixed minus Site coverage + confidence | -0.0114 [-0.0198, -0.0023] | -0.9 [-3.7, +0.7] |
| Direct DP, fresh, final minus Site coverage + confidence | -0.0113 [-0.0190, -0.0028] | -0.9 [-3.7, +0.7] |
| Direct DP, supervised start, mixed minus Site coverage + confidence | -0.0078 [-0.0136, -0.0011] | -1.1 [-3.3, +0.4] |
| Direct DP, supervised start, final minus Site coverage + confidence | -0.0074 [-0.0128, -0.0017] | -0.9 [-3.3, +0.6] |

Intervals use all 3,125 ordered bootstrap resamples of five rooms, retaining all three seeds and all episodes within each room. Only the fresh-start comparison holds initialization identical across feedback schedules. The supervised-start comparison also changes the prior training objective.
