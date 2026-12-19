"""Individual launch records and independent replication, with pre-specified controls."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/physical_fetch_20261213'


def draw():
    data = json.loads((OUT/'replicate.json').read_text())['results']
    levels = [5,10,20,40,80]
    fig, (left,right) = plt.subplots(1,2,figsize=(12.8,5.15),gridspec_kw={'width_ratios':[1.19,1]})
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.76,wspace=.26)
    ink = '#122C3E'
    fig.text(.032,.91,'What do extra calibration shots buy?',fontsize=19,color=ink,weight='bold')
    fig.text(.032,.84,'Two-puck FetchSlide variant   /   48 fresh development setups   /   16 joint actions',fontsize=12,color=ink)
    methods = [('ceiling','Best possible action','#86929C'), ('likelihood','Accumulated evidence','#007762'),
               ('causal','Two selected trials','#245387'), ('mean34','Running mean','#B16320')]
    def track(key):
        return np.array([data[str(k)]['metrics'][key]['mean']*100 for k in levels])
    for key,label,c in methods:
        left.plot(np.arange(5),track(key), 'o-' if key!='ceiling' else '--', c=c,lw=2,ms=4.8,label=label)
    left.set_ylim(50,91)
    left.set_xticks(np.arange(5),levels)
    left.set_ylabel('Task success (%)')
    left.set_xlabel('Calibration shots')
    left.legend(loc='lower center',ncol=2,fontsize=9,frameon=False)
    b = dict(data['80']['metrics'])
    b['adjusted'] = json.loads((OUT/'noise.json').read_text())['results']['80']['metrics']['matched']
    keys = ['likelihood','noise','adjusted','causal','fast_pair','mean34']
    names = ['Clean','Noisy','Noise-aware','Two selected','Two fast','Mean']
    for row,(k,c) in enumerate(zip(keys,['#007762','#878989','#007762','#245387','#6291BA','#B16320'])):
        mu = b[k]['mean']*100
        lo,hi = np.array(b[k]['ci'])*100
        right.errorbar(mu,5-row,xerr=[[mu-lo],[hi-mu]],fmt='o',color=c,lw=2,capsize=4)
        right.text(hi+.8,5-row,f'{mu:.1f}',color=c,va='center',fontsize=10,weight='bold')
    right.set_xlim(min(b[k]['ci'][0]*100 for k in keys)-3,max(b[k]['ci'][1]*100 for k in keys)+6)
    right.set_ylim(-.6,5.6)
    right.set_yticks(np.arange(6),names[::-1])
    right.set_xlabel('Success after 80 shots (%)')
    for ax in (left,right):
        ax.grid(axis='y',alpha=.26,ls=':')
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#C6D0D5')
        ax.tick_params(colors=ink,labelsize=10)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)
    fig.text(.032,.042,'Intervals resample whole setups. Noise adds 0.05 mm standard deviation to gripper displacements before rounding to 0.1 mm.',
             color='#435F70',fontsize=10)
    fig.savefig(OUT/'replicate.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    draw()
