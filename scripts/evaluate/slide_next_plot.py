"""Show paired material layouts, observed launch tracks and matched controller scores."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/slide_next_20261214'
BUILD = ROOT/'build/slide_next_20261214'
INK, GREY = '#15324a','#5a7082'
COLORS = ('#046b9b','#ba4a1f')


def draw():
    original = json.loads((OUT/'scores.json').read_text())['scores']
    original['gru'] = json.loads((OUT/'gru.json').read_text())['scores']['gru']
    diagonal = json.loads((OUT/'diagonal_scores.json').read_text())['recalibrated']['scores']
    slope = json.loads((OUT/'diagonal_dev.json').read_text())['slopes'][0]
    bank = np.load(BUILD/'dev.npz')
    current = np.load(BUILD/'diagonal_dev.npz')
    start = bank['history'][0,-1,3:5]
    y = np.linspace(-76,76,200)
    x = np.linspace(-5,540,640)
    coeff = bank['fields'][0,2]
    fig = plt.figure(figsize=(12.4,5.7))
    grid = fig.add_gridspec(2,2,width_ratios=[1.05,1],wspace=.43,hspace=.57,left=.073,right=.968,top=.77,bottom=.185)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'text.color':INK,'xtick.color':GREY,'ytick.color':GREY,'axes.labelcolor':INK,'axes.edgecolor':'#b7c5ce'})
    fig.text(.067,.917,'What can a robot learn about a surface before it commits?',size=19,weight='bold')
    fig.text(.067,.857,'Each launch starts from the same fixture. The requested landing point is revealed only after eight calibration shots.',size=11,color=GREY)
    for k,(traces,title,theta) in enumerate(((bank,'Straight seam',0.),(current,'Tilted seam',slope))):
        axis = fig.add_subplot(grid[k,0])
        axis.set_title(title,loc='left',size=11,weight='bold',pad=7)
        axis.set_ylabel('Sideways (mm)')
        if k==1:
            axis.set_xlabel('Forward travel (mm)')
        surface = np.where(x[None,:]<95,.09,coeff[(y[:,None]>=theta*(x[None,:]-250)).astype(int),(x[None,:]>=290).astype(int)])
        axis.imshow(surface,extent=[x.min(),x.max(),y.min(),y.max()],origin='lower',vmin=.03,vmax=.23,alpha=.68,cmap='Greys',aspect='auto')
        axis.axvline(95,color='#55667a',lw=.8,ls=':')
        axis.axvline(290,color='white',lw=.9,ls=':')
        axis.plot([95,540],(np.asarray([95,540])-250)*theta,color='white',ls='--',lw=1.3)
        paths = (traces['traces'][0,2,:16,:,3:5]-start)*1000
        for idx in [3,4,5,11,12,13]:
            px,py = paths[idx].T
            axis.plot(px,py,color='#e29212',lw=1.6)
            axis.scatter(px[-1],py[-1],s=20,c='#e29212',edgecolor='white',lw=.7,zorder=5)
        axis.scatter([230,300,370,440]*2,[-40]*4+[40]*4,c=INK,marker='+',s=42,lw=1.45)
        axis.set_xlim(x.min(),x.max())
        axis.set_ylim(y.min(),y.max())
    right = fig.add_subplot(grid[:,1])
    methods = ('reactive','fifo','causal','side_middle','gru','belief','full','state')
    labels = ('Geometry only','Latest two','Projected pair','Middle per side','Two-byte GRU','Two-byte belief','All eight','Best action')
    right.set_title('Delivery success over 32 matched fixtures',loc='left',weight='bold',size=11,pad=7)
    for idx,data in enumerate([original,diagonal]):
        means = np.array([data[k]['mean'] for k in methods])*100
        err = np.array([data[k]['ci'] for k in methods]).T*100
        right.errorbar(means,np.arange(len(means))+.12*(2*idx-1),xerr=abs(err-means),color=COLORS[idx],
                       label=['Straight seam','Tilted seam'][idx],fmt='o',lw=1.7,markersize=5.2)
    right.set_yticks(range(len(labels)),labels)
    right.invert_yaxis()
    right.set_xlim(20,93)
    right.set_xlabel('Success (%)')
    right.grid(axis='x',color='#e1e7eb')
    right.legend(frameon=False,loc='upper right',fontsize=9)
    fig.text(.067,.046,'Darker material has higher friction. Orange paths show six real simulator releases. Crosses mark the eight goals. Bars show paired-family 95% intervals.',fontsize=9,color=GREY)
    fig.savefig(OUT/'tracks.png',dpi=160)


if __name__=='__main__':
    draw()
