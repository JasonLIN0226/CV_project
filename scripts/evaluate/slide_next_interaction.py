"""Show success changes under matched and mismatched retention and deployment models."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[2]/'runs/slide_next_20261214'
INK,BLUE,ORANGE,GREY = '#122c43','#006e9e','#ad4616','#526b80'


def main():
    report = json.loads((OUT/'cross.json').read_text())
    plt.rcParams.update({'font.size':10, 'text.color':INK, 'axes.labelcolor':INK,'ytick.color':GREY,
                         'xtick.color':GREY, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#b1c0ca','axes.axisbelow':True})
    fig,axes = plt.subplots(1,2,figsize=(11.5,4.65),sharey=True)
    fig.subplots_adjust(top=.72,bottom=.235,left=.081,right=.96,wspace=.18)
    fig.text(.062,.900,'Which records help depends on the model that uses them',fontsize=17,weight='bold')
    fig.text(.062,.824,'Projected memory keeps two probes. The model that selects them and the model that plans the release can differ.',fontsize=10.5,color=GREY)
    for panel,(key,title) in enumerate([('straight','Straight seam'),('tilted','Tilted seam')]):
        axis = axes[panel]
        axis.grid(axis='y',color='#dce5ea')
        axis.set_title(title,loc='left',pad=8,weight='bold',size=12)
        stats = report[key]['stats']
        for mdl,color in [('joint',BLUE),('split',ORANGE)]:
            values = np.array([stats[f'{writer}_{mdl}']['mean'] for writer in ('split','joint')])*100
            axis.plot([0,1],values,'o-',color=color,markersize=7,lw=2.4)
            change = stats['write_under_'+mdl]
            lo,hi = np.array(change['ci'])*100
            txt = f"{change['mean']*100:+.2f}  [{lo:+.2f}, {hi:+.2f}]"
            y = values[-1] if panel else (65.7 if mdl=='joint' else 61.4)
            if not panel:
                axis.plot([1,1.10],[values[-1],y],color=color,alpha=.75,lw=.8)
            axis.text(1.14,y+.36,mdl.capitalize()+' deployment',va='center',color=color,size=9.8,weight='bold')
            axis.text(1.14,y-.45,txt,va='center',color=color,size=9.3)
        axis.set_xlim(-.17,2.13)
        axis.set_ylim(57.4,67.8)
        axis.set_xticks([0,1],['Split writer','Joint writer'])
        axis.set_yticks([58,60,62,64,66])
    axes[0].set_ylabel('Delivery success (%)')
    fig.text(.062,.098,'Labels give the effect of switching writers in percentage points with paired 95% intervals over the same 32 development fixtures.',size=9.6,color=GREY)
    fig.savefig(OUT/'interaction.png',dpi=145)


if __name__ == '__main__':
    main()
