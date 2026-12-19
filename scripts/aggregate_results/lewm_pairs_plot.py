"""Paired full-rate PushT contrasts for the frozen two-record diagnostic."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / 'runs/lewm_pairs_20261214'
INK, TEAL, GRAY = '#253950', '#046c81', '#536474'


def draw(axis, title, rows):
    for i, (label, stats, color) in enumerate(rows):
        value, lower, upper = (stats[key] * 1e6 for key in ('mean', 'lo', 'hi'))
        axis.plot([lower, upper], [i, i], color=color, lw=2.4, solid_capstyle='round')
        axis.plot(value, i, 'o', ms=8, color=color, markeredgecolor='white', markeredgewidth=.8)
        axis.text(690, i, f'{value:+.0f}', ha='right', va='center', color=color, weight='bold')
    axis.set_title(title, loc='left', pad=14, fontsize=11.5, color=INK, weight='bold')
    axis.axvline(0, color='#8598a6', lw=1.2, zorder=0)
    axis.set(xlim=(-640, 710), ylim=(len(rows) - .55, -.45))
    axis.set_xticks([-600, -300, 0, 300, 600])
    axis.set_yticks(range(len(rows)), [row[0] for row in rows])
    axis.tick_params(length=0, labelsize=10, pad=5, colors=INK)
    axis.set_axisbelow(True)
    axis.grid(axis='x', alpha=.3, linestyle=':')
    for spine in axis.spines.values():
        spine.set_visible(False)


def main():
    data = json.loads((OUT / 'paired.json').read_text())['paired']
    dest = OUT / 'pairs.png'
    if dest.exists():
        raise FileExistsError(dest)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=166)
    fig.subplots_adjust(top=.68, bottom=.25, left=.165, right=.968, wspace=.55)
    fig.text(.035, .902, 'Two observations can help, but selecting them in hindsight matters',
             color=INK, weight='bold', fontsize=17)
    fig.text(.035, .833, 'PushT v5b    /    frozen LeWM with a fixed full-rate adapter    /    32 development families    /    q to q + 5',
             color=GRAY, fontsize=11)
    rules = [('Uniform pairs', 'uniform', GRAY), ('Fixed from training', 'fixed', GRAY),
             ('Family hindsight', 'family', TEAL), ('Episode hindsight', 'episode', TEAL)]
    draw(axes[0], 'A   Total error relative to masked memory',
         [(label, data['rate_' + key + '_minus_mask']['total'], color) for label, key, color in rules])
    diff = data['rate_family_minus_rate_fixed']
    draw(axes[1], 'B   Family hindsight minus fixed schedule',
         [('Family mean', diff['shared'], TEAL), ('Sibling differences', diff['centered'], TEAL),
          ('Total error', diff['total'], INK)])
    fig.text(.035, .11, 'Projected MSE difference (× 10⁻⁶)    ·    Negative values favor the first rule. Lines show paired 95% family intervals.',
             color=INK, fontsize=10)
    fig.text(.035, .047, 'Both hindsight rules use the observed future. Family hindsight must choose the same two timestamps for all siblings in a setup.',
             color=GRAY, fontsize=9.5)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == '__main__':
    main()
