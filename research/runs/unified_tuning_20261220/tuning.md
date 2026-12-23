# Selection on the training split

Selected **interact** across all four tasks.

Each cell averages greedy loss over the held-out quarter of training groups and both seeds. These groups are held out from selector fitting only. FetchSlide loss is the failure rate.

Divide each cell mean by the corresponding mean for **default**. Average the two PushT ratios, then weight the four tasks equally. Lower is better. Exact ties follow configuration order.

## Greedy loss

| Configuration | Cued turn | Motion | PushT clean | PushT distractors | FetchSlide |
|---|---:|---:|---:|---:|---:|
| default | 0.05498728 | 0.007678546 | 0.34722976 | 0.48215955 | 0.51909722 |
| slow | 0.053841118 | 0.0075783527 | 0.34345418 | 0.48213061 | 0.51302083 |
| explore | 0.054651366 | 0.0077687143 | 0.35485687 | 0.48207229 | 0.51736111 |
| slow_explore | 0.05351918 | 0.0077925449 | 0.35458837 | 0.48207816 | 0.51822917 |
| **interact** | 0.055421822 | 0.0074276569 | 0.34375608 | 0.482197 | 0.50607639 |
| slow_interact | 0.053379261 | 0.0076112232 | 0.34697887 | 0.48202743 | 0.51649306 |
| explore_interact | 0.054856215 | 0.0076587411 | 0.35800842 | 0.48202203 | 0.51128472 |
| slow_explore_interact | 0.054226942 | 0.0076388271 | 0.35397209 | 0.48211829 | 0.52256944 |

## Loss relative to the default

| Configuration | Cued turn | Motion | PushT clean | PushT distractors | FetchSlide | Overall |
|---|---:|---:|---:|---:|---:|---:|
| default | 1 | 1 | 1 | 1 | 1 | 1 |
| slow | 0.97915586 | 0.98695152 | 0.98912658 | 0.99993998 | 0.98829431 | 0.98723374 |
| explore | 0.99389105 | 1.0117429 | 1.0219656 | 0.99981903 | 0.99665552 | 1.0032954 |
| slow_explore | 0.9733011 | 1.0148464 | 1.0211923 | 0.99983121 | 0.99832776 | 0.99924676 |
| **interact** | 1.0079026 | 0.96732595 | 0.98999601 | 1.0000777 | 0.97491639 | 0.98629544 |
| slow_interact | 0.97075652 | 0.99123234 | 0.99927746 | 0.99972599 | 0.99498328 | 0.98911847 |
| explore_interact | 0.99761644 | 0.99742074 | 1.0310419 | 0.99971479 | 0.98494983 | 0.99884133 |
| slow_explore_interact | 0.98617247 | 0.99482728 | 1.0194175 | 0.99991442 | 1.006689 | 0.99933867 |

## Tuning work

Totals over five cells and two seeds per configuration. The last column weights each optimizer step equally. Training time sums elapsed seconds across jobs and excludes refitting.

| Configuration | Requests | After sharing | Training seconds | Nonzero gradients |
|---|---:|---:|---:|---:|
| default | 202,400,640 | 31,392,501 | 10,932.8 | 98.56% |
| slow | 202,400,640 | 48,758,754 | 8,186.2 | 99.42% |
| explore | 202,400,640 | 51,936,100 | 16,772.3 | 99.85% |
| slow_explore | 202,400,640 | 56,727,117 | 10,464.7 | 99.95% |
| interact | 202,400,640 | 33,440,456 | 9,680.1 | 98.44% |
| slow_interact | 202,400,640 | 40,982,827 | 8,488.8 | 99.25% |
| explore_interact | 202,400,640 | 50,943,238 | 13,086.7 | 99.90% |
| slow_explore_interact | 202,400,640 | 55,802,933 | 11,721.0 | 99.95% |

## Selected settings

```json
{
  "name": "interact",
  "lr": 0.001,
  "exploration": 0.0,
  "interaction": true
}
```

Protocol SHA256 `6c7a9d185be7a1d1bd41fbd07271e31bf77752d026be8cf3750778e54c570dcd`

The selection record contains the full configurations, split IDs, seed losses and file digests.
