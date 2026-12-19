"""Plot one matched delivery and the aggregate intervention on old evidence."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/fetch_extension_20261214'
BLUE, RED, GREY, BLACK = '#146d9e', '#cc5334', '#697987', '#152f43'


def choose_example(data, ids):
    for i in range(48):
        for j in range(3):
            ok = data['success'][i, j::3]
            for g in (1, 4, 7, 10, 13):
                if not ok[:, :, g].any(1).all() or ok[:, :, g].all(0).any():
                    continue
                shared = ids['reactive'][i, j, g]
                if ok[:, shared, g].any() and ok[np.arange(3), ids['causal'][i, j::3, g], g].all():
                    return i, j, g
    raise AssertionError('No matched example')


def main():
    d = dict(np.load(ROOT/'build/fetch_extension_20261214/matched.npz'))
    scored = json.loads((OUT/'scores.json').read_text())['matched']['records']
    metrics = json.loads((OUT/'swap.json').read_text())['scores']
    ids = {k:np.array(v['actions']).reshape(48, 9, 15) for k, v in scored.items()}
    i, j, g = choose_example(d, ids)
    print('illustrative case',d['seed'][i], j, g)
    plt.rcParams.update({'font.size':10, 'text.color':BLACK, 'axes.labelcolor':BLACK,
                         'axes.edgecolor':'#becdd6', 'xtick.color':GREY, 'ytick.color':GREY,
                         'axes.spines.top':False, 'axes.spines.right':False, 'axes.axisbelow':True})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    fig.subplots_adjust(top=.78, bottom=.24, wspace=.37, left=.075, right=.96)
    fig.text(.067, .91, 'The robot sees the same tap on three different tracks', fontsize=18, weight='bold')
    left.set_title('One shared command after the tap', loc='left', weight='bold', fontsize=12, pad=12)
    target = 240 + 60*(g//3)
    left.axhspan(target-50, target+50, facecolor='#e6f2eb')
    left.axvspan(0, 7, facecolor='#dae6f1', alpha=.72)
    left.axhline(155, lw=1, ls='--', color=GREY)
    left.text(.5, 169, 'First surface change', fontsize=9)
    left.text(.55, 38, 'Tap', weight='bold', fontsize=9)
    left.set_xlabel('Robot control tick')
    left.set_ylabel('Forward travel (mm)')
    for index, color in enumerate((BLUE, RED, '#7353a3')):
        k = j+3*index
        act = ids['reactive'][i, k, g]
        path = d['trace'][i,k,act,:,3]-d['recent'][i,k,3]
        left.plot(np.arange(27), np.r_[0, 1000*path], lw=2.1, color=color)
        left.scatter([26], [path[-1]*1000], s=28, color=color)
        print(index,act,path[-1], d['success'][i,k,act,g],ids['causal'][i,k,g])
    left.set_xlim(0, 27)
    left.set_xticks([0, 7, 13, 20, 26])
    left.set_ylim(bottom=-8)
    left.text(.98,.09, f'Goal at {target} mm', transform=left.transAxes, ha='right', color='#22714f')
    right.set_title('Success across all 48 reset families', loc='left', weight='bold', fontsize=12, pad=12)
    ys = [0.,1.,2.,3.]
    labels = ['Causal pair', 'Middle speeds', 'All eight', 'Reactive']
    for y, (k, label) in enumerate(zip(('causal','middle','full','reactive'), labels)):
        for suffix, color, offset, name in (('matched',BLUE,-.13,'Correct memory'),('independent',RED,.13,'Random donor')):
            if k=='reactive' and suffix=='independent':
                continue
            if k=='reactive':
                color, offset = GREY, 0.
            row = metrics[k+'_'+suffix]
            lo, hi = np.array(row['ci'])*100
            mean = row['mean']*100
            right.plot([lo,hi],[y+offset]*2, color=color, lw=2)
            right.scatter(mean, y+offset, color=color, s=32, label=name if not y else None)
            right.text(hi+.6, y+offset, f'{mean:.1f}', va='center', color=color, fontsize=9)
    right.set_yticks(ys,labels)
    right.set_ylim(3.47,-.5)
    right.set_xlim(30, 66)
    right.set_xlabel('Delivery success (%)')
    right.grid(True, axis='x', color='#e0e7ec')
    right.legend(loc='lower right', frameon=False, fontsize=9)
    fig.text(.067,.064,'Left  •  One reset with three hidden friction profiles. Green shows the axial target band.     Right  •  Bars show 95% intervals over reset families.', color=GREY, fontsize=9)
    fig.savefig(OUT/'feedback.png', dpi=160)


if __name__ == '__main__':
    main()
