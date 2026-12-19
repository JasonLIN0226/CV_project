"""Development outcomes for LIBERO plate loading and available information."""
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from scripts.evaluate.libero_extension_check import ROOT, test_input


def main():
    report, data = test_input()
    data = data[len(report['fit'])*4:]
    transfer = json.loads((ROOT/'transfer.json').read_text())['results']['precision']
    y = np.array([[c['position'][1]*1000 for c in cell['choices']] for cell in data])
    success = np.array([[c['success'] for c in cell['choices']] for cell in data])
    labels = ['11.5 g    μ 0.60','11.5 g    μ 0.95','115 g    μ 0.60','115 g    μ 0.95']
    blue, green, dark = '#265084','#00796b','#1f324e'
    fig = plt.figure(figsize=(11.4,7.0),dpi=160,facecolor='white')
    grid = fig.add_gridspec(2,2,height_ratios=[.85,1.1],width_ratios=[1.25,1],
                            hspace=.65,wspace=.6,left=.17,right=.97,top=.84,bottom=.16)
    ax = fig.add_subplot(grid[0,:])
    probability = (success & (abs(y-210)<=9)).reshape(-1,4,16).mean(0)
    ax.imshow(probability,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    for (i,j),p in np.ndenumerate(probability):
        ax.text(j,i,str(round(100*p)) if p else '·',fontsize=9,color='white' if p>.55 else dark,
                ha='center',va='center')
    for x in (3.5,7.5,11.5):
        ax.axvline(x,color='white',lw=3)
    ax.set_yticks(range(4),labels=labels)
    ax.set_xticks(range(16),labels=[str(i) for i in range(16)])
    ax.set_xlabel('Panda motion ID    ·    groups of four share a pressure and duration profile',fontsize=9)
    ax.set_title('A    Success by motion at the center target (%)',loc='left',weight='bold',color=dark,pad=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.045,.94,'Can the robot choose a motion from its calibration pushes?',weight='bold',fontsize=16,color=dark)
    fig.text(.045,.898,'LIBERO-Goal plate task with modified mass and friction   /   16 development resets   /   16 executed options',fontsize=10,color=dark)
    rows = [('physical','Best physical choice'),('common','Shared choice'),
            ('history','Full response'),('pca','40-byte projection'),
            ('causal','Two observations'),('recent','Recent only')]
    x = fig.add_subplot(grid[1,0])
    for pos,(key,_) in enumerate(rows):
        vals = report['results']['precision']['metrics'][key]
        color = '#7d8493' if pos<2 else (green if key=='pca' else blue)
        x.plot([vals['lo'],vals['hi']],[pos,pos],lw=2.0,color=color)
        x.plot(vals['points'],pos,marker='o',ms=7,color=color)
        x.text(92,pos,f"{vals['points']:.1f}",ha='right',va='center',fontsize=9,color=color)
    x.set_yticks(np.arange(len(rows)),labels=[v for _,v in rows])
    x.set_title('B    All three targets',loc='left',weight='bold',color=dark,pad=10)
    x.set_xlim(0,95)
    x.set_xticks([0,20,40,60,80])
    x.invert_yaxis()
    x.set_xlabel('Success (%)')
    z = fig.add_subplot(grid[1,1])
    z.set_title('C    Heavy plate only',loc='left',weight='bold',color=dark,pad=10)
    for i,(key,label) in enumerate([('recent','Recent'),('history','History'),('endpoints','Endpoints')]):
        for j,(condition,tag) in enumerate([('light_heavy','Light fit'),('heavy_heavy','Heavy fit')]):
            vals = transfer['scores'][condition][key]
            t = i+(1-2*j)*.13
            col = [blue,green][j]
            z.plot([vals['lo'],vals['hi']],[t,t],lw=2,color=col)
            z.plot(vals['points'],t,marker='o',ms=6,label=tag if i==0 else None,color=col)
    z.set_yticks([0,1,2],labels=['Recent','History','Endpoints'])
    z.set_xlim(0,85)
    z.set_xticks([0,20,40,60,80])
    z.set_ylim(-.55,2.85)
    z.invert_yaxis()
    z.set_xlabel('Success (%)')
    z.legend(frameon=False,loc='lower left',fontsize=9,ncol=2,borderaxespad=0,handlelength=.7)
    for axis in (x,z):
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(length=0,labelsize=9)
        axis.grid(axis='x',color='#e6ebef')
        axis.set_axisbelow(True)
    fig.text(.045,.065,'Precision requires native success within 9 mm of the requested lateral coordinate. Dots in empty heatmap cells indicate zero successes.',fontsize=8.7,color=dark)
    fig.text(.045,.036,'Intervals resample whole development resets. Both gray references know the reset and all outcomes. Only the first can adapt to hidden parameters.',fontsize=8.7,color=dark)
    fig.savefig(ROOT/'results.png',facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
