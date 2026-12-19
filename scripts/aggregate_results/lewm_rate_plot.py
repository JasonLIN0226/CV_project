"""Plot the paired split of error and same-setup content intervention."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2]/'runs/lewm_rate_20261214'


def estimate(x):
    ids = np.random.default_rng(941).integers(len(x),size=(20000,len(x)))
    limits = np.quantile(x[ids].mean(1),[.025,.975])
    return dict(mean=float(x.mean()),lo=float(limits[0]),hi=float(limits[1]))


def split():
    results = {}
    for key in ('archived','matched'):
        results[key] = {}
        with np.load(OUT/f'{key}.npz',allow_pickle=False) as z:
            for clock in ('terminal','ordinary'):
                estimates = {}
                a = z[f'{clock}_components_rate_full']
                for other in ('rate_mask','empty','native_full','rate_diverse','rate_endpoints','rate_fifo'):
                    b = z[f'{clock}_components_{other}']
                    diff = (a-b).mean(0)
                    whole = estimate(diff.sum(1))
                    terms = dict(common=estimate(diff[:,0]),centered=estimate(diff[:,1]),whole=whole)
                    estimates[other] = terms
                results[key][clock] = estimates
    return results


def draw(ax,rows,limits,xticks):
    for i,(label,v,col) in enumerate(rows):
        x,lo,hi = (1000*v[k] for k in ('mean','lo','hi'))
        ax.plot([lo,hi],[i,i],color=col,lw=2.4,solid_capstyle='round')
        ax.plot(x,i,marker='o',ms=8,color=col,markeredgecolor='white',markeredgewidth=.8)
        val = '≈ 0' if abs(x)<.0005 else f'{x:+.3f}'
        ax.text(limits[1],i,val,ha='right',va='center',color=col,fontsize=10,weight='bold')
    ax.set_xlim(*limits)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.set_xticks(xticks)
    ax.set_yticks(range(len(rows)),labels=[v[0] for v in rows])
    ax.tick_params(axis='both',length=0,labelsize=10,pad=5)
    ax.axvline(0,color='#8996a3',lw=1.1,zorder=0)
    ax.grid(axis='x',alpha=.3,linestyle=':')
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    data = split()
    with (OUT/'decomposition.json').open('w') as file:
        file.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    parts = data['matched']['terminal']['rate_mask']
    sibling = json.loads((OUT/'sibling.json').read_text())['matched']['results']
    blue,red,dark = '#046c81','#ac442a','#253950'
    fig,axes = plt.subplots(1,2,figsize=(12.4,4.9),dpi=165,facecolor='white')
    fig.subplots_adjust(top=.66,bottom=.28,left=.15,right=.975,wspace=.55)
    fig.text(.034,.9,'What changes when LeWM receives the full history?',color=dark,fontsize=18,weight='bold')
    fig.text(.034,.826,'PushT v5b   /   frozen world model   /   same full-rate adapter in every comparison   /   32 development families',
             color='#445465',fontsize=11)
    axes[0].set_title('A   Full archive minus masked archive',loc='left',pad=18,color=dark,fontsize=11.5,weight='bold')
    draw(axes[0],[('Sibling differences',parts['centered'],blue),('Family mean',parts['common'],red),
                  ('Total error',parts['whole'],dark)],(-.4,.87),[-.3,0,.3,.6])
    axes[1].set_title('B   Correct archive minus sibling swap',loc='left',pad=18,color=dark,fontsize=11.5,weight='bold')
    draw(axes[1],[('Early, all setups',sibling['rate_full']['correct_minus_early']['all'],blue),
                  ('Early, 14 restored',sibling['rate_full']['correct_minus_early']['recovered'],blue),
                  ('Late, all setups',sibling['rate_full']['correct_minus_late']['all'],dark)],
         (-.68,.25),[-.6,-.4,-.2,0])
    fig.text(.034,.139,'Difference in projected MSE (× 10⁻³)     ·     Negative values favor the correct archive. Lines show paired 95% family intervals.',
             fontsize=10,color=dark)
    fig.text(.034,.065,'The 14 restored setups had indistinguishable early observations at native stride. Early swaps change only contents older than the three-frame window.',
             fontsize=9,color='#445465')
    fig.savefig(OUT/'signal.png')
    plt.close(fig)


if __name__=='__main__':
    main()
