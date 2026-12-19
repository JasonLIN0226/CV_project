"""Audit paired differences between training targets and gradient estimators."""
import json
import os
from pathlib import Path

import numpy as np

from room_learned_comparison import METRICS, TASKS, OUT, difference


def contrasts(panel, task, competitor):
    table = panel[task]
    values = np.asarray(table['dp']['by_seed_room']) - np.asarray(table[competitor]['by_seed_room'])
    if values.shape != (3, 5, len(METRICS)):
        raise ValueError('Expected three fitted pairs and five rooms')
    paired = values.mean(0)
    for i, key in enumerate(METRICS):
        np.testing.assert_allclose(paired[:, i], table[competitor]['dp_minus'][key]['by_room'], atol=1e-12)
    return values


def format_interval(summary):
    low, high = summary['ci95']
    return f"{100*summary['mean']:+.2f} [{100*low:+.2f}, {100*high:+.2f}]"


def main():
    lines = ['# Does the reader change which training method wins?', '',
             'Exploratory follow-up motivated by the supervised-start cabinet result. '
             'Entries are differences in restoration success in percentage points. '
             'The last column measures the change in the exact DP advantage when both training costs '
             'and evaluation use the reader with extra reference images. It subtracts the RGB difference '
             'within each room before resampling. All selectors receive the same RGB inputs.', '',
             '[Random starts](README.md) · [Supervised starts](warm/README.md) · [Details](reader_effect.json)', '',
             '| Start | Task | Feedback | Exact DP minus | RGB [95%] | Calibrated [95%] | Change [95%] |',
             '|---|---|---|---|---:|---:|---:|']
    output = {'job': os.getenv('SLURM_JOB_ID'), 'comparisons': []}
    for start, path in [('fresh', OUT), ('warm', OUT / 'warm')]:
        study = json.loads((path / 'summary.json').read_text())
        if study['start'] != start or study['seeds'] != [17, 29, 43] or study['rooms'] != list(range(21, 26)):
            raise ValueError('Unmatched fits')
        panels = study['panels']
        for task, title in TASKS.items():
            for clock, timing in [('dense', 'Mixed'), ('terminal', 'Final')]:
                for name, label in [('imitation', 'Imitation'), ('reinforce', 'REINFORCE')]:
                    rgb, cal = [contrasts(panels[f'{r}_{clock}'], task, name) for r in ('rgb', 'calibrated')]
                    stats = {}
                    for key, values in [('rgb', rgb), ('calibrated', cal), ('change', cal-rgb)]:
                        stats[key] = difference(values.mean(0))
                        for i, metric in enumerate(METRICS):
                            stats[key][metric]['by_seed'] = values[:, :, i].mean(1).tolist()
                    output['comparisons'].append(dict(start=start, task=task, feedback=clock, baseline=name, **stats))
                    cells = [start, title, timing, label] + [format_interval(v['success']) for v in stats.values()]
                    lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', 'Percentile intervals retain the same five development kitchens, three fitted seeds and every request. '
                  'Intervals are unadjusted for multiple checks. The change includes the effect of calibration on both '
                  'training and evaluation. It cannot distinguish the two mechanisms.'])
    (OUT / 'reader_effect.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    (OUT / 'reader_effect.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
