"""Render a paired effect and one fixed action from the measured FetchSlide trajectories."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/physical_fetch_20261213'
BANK = ROOT/'build/fetch_qualification'


def draw():
    data = json.loads((OUT/'transfer_results.json').read_text())['results']
    views = ('in_range','smooth','rough')
    names = ['In range', 'Smoother', 'Rougher']
    palette = ['#27598A', '#148473', '#AB4D32']
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 4.65), gridspec_kw={'width_ratios':[1.12, 1]})
    ink = '#172F40'
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.08,right=.97,bottom=.235,top=.76,wspace=.38)
    fig.text(.035,.91,'The same push on three surfaces',fontsize=19,color=ink,weight='bold')
    fig.text(.035,.83,'FetchSlide with an unmarked middle strip and an off-center load',fontsize=12,color=ink)
    a.axhspan(155,325,color='#E8EEF0')
    a.text(.68,166,'Changed strip',fontsize=9,color='#476771')
    for i, (k, c) in enumerate(zip(views, palette)):
        with np.load(BANK/f'transfer_{k}.npz') as bank:
            p = bank['trace'][0,0,11,:,3]
            origin = bank['recent'][0,0,3]
            d = np.r_[0,1000*(p-origin)]
        a.plot(np.arange(27)*.04,d,label=names[i],color=c,lw=2.3)
        a.plot(26*.04,d[-1],'.',color=c,ms=7)
    a.legend(fontsize=9,frameon=False,ncol=3,loc='upper left',columnspacing=1)
    a.set_xlabel('Time from release command (s)')
    a.set_ylabel('Forward travel (mm)')
    a.margins(x=.03,y=.14)
    a.set_ylim(-5, a.get_ylim()[1]*1.06)
    b.axvline(0,c='#738592',lw=1)
    b.axvline(10,c='#738592',ls='--',lw=1.2)
    b.text(9.7,2.35,'E3 target',ha='right',color='#476771',fontsize=9)
    for i, (k, c) in enumerate(zip(views, palette)):
        r = data[k]['metrics']['over_gru']
        mid, (lo, hi) = 100*r['mean'], 100*np.array(r['ci'])
        b.errorbar(mid, 2-i, xerr=np.array([[mid-lo],[hi-mid]]), fmt='o', capsize=4, lw=2, color=c)
        anchor, align = (lo-.35, 'right') if mid<0 else (hi+.45, 'left')
        b.text(anchor,2-i,f'{mid:+.1f}',va='center',ha=align,fontsize=10,color=c,weight='bold')
    b.set_yticks([2,1,0],names)
    b.set_ylim(-.4,2.7)
    b.set_xlim(-7.5,11.6)
    b.set_xticks([-4,0,4,8,10])
    b.set_xlabel('Causal pair minus two-byte GRU (success points)')
    for ax in [a,b]:
        ax.spines[['right','top']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#BDCAD0')
        ax.tick_params(colors=ink, labelsize=10)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)
        ax.grid(axis='y',ls=':',alpha=.32)
    fig.text(.035,.038,'Left   First fresh reset, first profile, launch 11.      Right   Paired 95% intervals across 48 resets, 9 profiles and 15 goals per reset.',
             fontsize=10,color='#496476')
    fig.savefig(OUT/'surface_transfer.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw()
