"""Visualize training-only schedule effects using paired fixture scores."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[2]/'runs/slide_change_20261214'
INK, BLUE, RED, GREY = '#112d44','#06699c','#ac4716','#526b80'


def main():
    data = json.loads((OUT/'pilot.json').read_text())['results']
    plt.rcParams.update({'text.color':INK,'axes.labelcolor':GREY,'xtick.color':GREY,'ytick.color':INK,
                         'axes.spines.left':False, 'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#b1c0ca','axes.axisbelow':True})
    schedules = ['static','single','staggered','both_late']
    labels = ['No changes','One patch after 6','One after 3, other after 6','Both patches after 6']
    fig,axs = plt.subplots(1,3,figsize=(11.8,4.45),sharey=True)
    fig.subplots_adjust(left=.205,right=.965,top=.655,bottom=.277,wspace=.20)
    fig.text(.046,.890,'Accounting for patch replacement helps a simple rule, too',size=16,weight='bold')
    fig.text(.046,.803,'FetchSlide training pilot   /   Delivery success difference in percentage points   /   Two bytes of persistent memory',size=10.5,color=GREY)
    for ax,(key,title,color) in zip(axs,[('joint_effect','Use calendar throughout',BLUE),
                                           ('write_effect','Change writes only',BLUE),
                                           ('lead','Beat best simple policy?',RED)]):
        ax.set_title(title,size=10.8,weight='bold',loc='left',pad=8)
        ax.axvline(0,color='#8ea5b5',lw=1)
        ax.grid(axis='x',color='#e2eaee',lw=.8)
        ax.set_xlim(-3.3,17.7)
        ax.set_ylim(3.5,-.5)
        ax.set_xticks([0,5,10,15])
        ax.set_yticks(range(4),labels)
        ax.tick_params(axis='y',length=0,pad=9)
        for i,setting in enumerate(schedules):
            score = data[setting]['scores'][key]
            lo,hi = np.array(score['ci'])*100
            val = 100*score['mean']
            ax.plot([lo,hi],[i,i],color=color,lw=1.9)
            ax.plot(val,i,'o',color=color,ms=6)
            ax.text(hi+.55,i,f'{val:+.2f}' if val else '0',color=color,va='center',size=9.2,weight='bold')
    fig.text(.046,.119,'Left and center compare using the public calendar with ignoring it. Center holds the final world model fixed.',size=9.3,color=GREY)
    fig.text(.046,.063,'Right compares projection with change-aware coverage or FIFO. Lines show paired 95% intervals over 48 training fixtures.',size=9.3,color=GREY)
    with (OUT/'schedule.png').open('xb') as file:
        fig.savefig(file,format='png',dpi=140)


if __name__=='__main__':
    main()
