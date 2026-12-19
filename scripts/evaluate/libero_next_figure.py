"""Illustrate one recorded setup and aggregate delivery success on the revised menu."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.evaluate import libero_next_collect as src

OUT = src.OUT
INK, DIM, TEAL, RED = '#172f44', '#516474', '#00736b', '#af402a'


def load(path):
    return json.loads((OUT / path).read_text())


def main():
    sample = 'seed_15113.json'
    dry = load('families/'+sample)['episodes'][0]
    wet = load('slide/'+sample)['episodes'][0]
    records = [(dry,13),(wet,13),(wet,1)]
    paths = ['plate24_push13_frame0','plate24_push13_frame21','plate4_push13_frame21','plate4_push1_frame27']
    titles = ['Shared start', 'Lower slip  ·  push A', 'Higher slip  ·  push A', 'Higher slip  ·  push B']
    details = ['Same plate and cargo']
    for row, act in records:
        branch = row['trials'][act]
        details.append(f"{branch['position'][1][1]*1000:.0f} mm    " + ('Delivered' if branch['success'][1] else 'Overshot'))
    fig = plt.figure(figsize=(13.6,8.0),dpi=150)
    fig.text(.04,.923,'A different surface calls for a different push',weight='bold',color=INK,fontsize=21)
    fig.text(.04,.872,'Modified LIBERO-Goal    /    Panda arm    /    requested package position 210 ± 8 mm    /    one matched placement',color=DIM,fontsize=11.5)
    for i,key in enumerate(paths):
        ax = fig.add_axes([.04+i*.233,.465,.218,.371])
        ax.imshow(plt.imread(src.WORK/'side'/(key+'.png')))
        ax.axis('off')
        x = .149+i*.233
        fig.text(x,.430,titles[i],color=INK,weight='bold',fontsize=12,ha='center')
        fig.text(x,.400,details[i],color=[DIM,TEAL,RED,TEAL][i],ha='center',fontsize=11)
    ax = fig.add_axes([.158,.079,.418,.255])
    palette = [TEAL,RED,INK]
    ax.axhspan(202,218,color='#acd6bc',alpha=.4)
    for i,(episode,act) in enumerate(records):
        branch = episode['trials'][act]
        x = np.arange(len(branch['trace'])+1)*.05
        y = [episode['recent'][-1][0][3]]+[r[3] for r in branch['trace']]
        ax.plot(x,y,color=palette[i],lw=2.7,label=titles[i+1])
        ax.scatter(x[-1],y[-1],s=40,color=palette[i],zorder=5)
    ax.set(xlim=(0,1.4),ylim=(70,280),yticks=[90,150,210,270])
    ax.set_xlabel('Seconds after push begins',color=INK)
    ax.set_ylabel('Package y (mm)',color=INK)
    ax.spines[['right','top']].set_visible(False)
    ax.tick_params(colors=DIM)
    ax.legend(loc='upper left',frameon=False,fontsize=9)
    ax.grid(axis='y',linewidth=.6,alpha=.25)
    metrics = load('short_results.json')['results']['success']['metrics']
    bit = load('bit.json')['short']['bit']
    fig.text(.625,.309,'All 192 delivery requests',weight='bold',color=INK,fontsize=14)
    for i,(k,v) in enumerate([('Recent observations',metrics['recent']), ('Full history',metrics['history']),
                              ('One stored bit',bit), ('Privileged pair ceiling',metrics['any_goal'])]):
        y = .25-.047*i
        fig.text(.625,y,k,color=INK,fontsize=11)
        fig.text(.925,y,f"{v['points']:.2f}%",color=TEAL if i==2 else INK,ha='right',weight='bold',fontsize=12)
    fig.text(.625,.042,'16 development placements, 4 material pairs, 3 goals',color=DIM,fontsize=9)
    dest = OUT/'delivery.png'
    if dest.exists():
        raise FileExistsError(dest)
    fig.savefig(dest)
    plt.close(fig)


if __name__=='__main__':
    main()
