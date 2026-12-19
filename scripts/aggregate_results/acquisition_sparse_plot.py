"""Plot observed sampled-path hits and paired error differences on development pushes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.aggregate_results import acquisition_sparse as G


def main():
    traces=G.read(G.OUT/'learning.json')
    gaps=G.read(G.OUT/'interactions.json')['metrics']['loss']
    ink, muted, grid='#11294B','#4E6076','#DCE5EE'
    colors=('#007B75','#B44D19')
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,
                         'xtick.color':muted,'ytick.color':ink,'font.size':11})
    fig=plt.figure(figsize=(13.8,5.6),facecolor='white')
    left,right=fig.add_axes([.071,.25,.353,.465]),fig.add_axes([.626,.25,.339,.465])
    fig.text(.035,.912,'How long does the cue survive?',fontsize=22,fontweight='bold')
    fig.text(.035,.842,'PushT with distractors    /    Two historical slots    /    Frozen world model    /    Three paired fits',
             fontsize=11.8,color=muted)
    for x,title in ((.035,'Training paths that keep the cue until the end'),(.511,'Final forecast MSE, sampled RL minus exact DP')):
        fig.text(x,.752,title,fontsize=12.4,fontweight='bold')
    for ax in (left,right):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    left.grid(axis='y',color=grid,lw=.9)
    left.set(xlim=(.74,10.3),ylim=(-3,104),xticks=[1,2,3,4,5,6,7,8,9,10],yticks=[0,25,50,75,100])
    left.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    for i,(arm,name) in enumerate((('cold4','Mixed feedback'),('final4','Terminal only'))):
        matrix=np.array([[s['final'] for s in traces[f'{arm}_{seed}']['curve']] for seed in G.SEEDS])
        rates=100*matrix.reshape(3,30,45).mean((0,2))/256
        left.plot(np.arange(1,11),rates[:10],lw=2.5,marker='o' if i==0 else 's',ms=5.2,
                  mfc=colors[i] if i==0 else 'white',mew=1.25,color=colors[i],label=name)
    left.set_xlabel('Epoch',labelpad=7)
    left.legend(loc='lower right',frameon=False,fontsize=10.4,borderaxespad=.45,handlelength=2)
    right.grid(axis='x',color=grid,lw=.9)
    right.axvline(0,color=ink,lw=1.2)
    right.set(xlim=(-.044,.032),xticks=[-.04,-.02,0,.02],ylim=(-.92,2.4),yticks=[2,1,0],
              yticklabels=['Original length','+192 static','+192 changing'])
    for i,(start,color) in enumerate((('Random start','#346793'),('Supervised start','#974269'))):
        entries=[gaps[start][k] for k in ('native','static192','dynamic192')]
        x=np.array([m['mean'] for m in entries])
        err=np.abs(np.array([m['ci'] for m in entries]).T-x)
        right.errorbar(x,np.arange(2,-1,-1)+(.14-.28*i),xerr=err,fmt='o' if i==0 else 's',ms=6.5,
                       capsize=3,elinewidth=2,color=color,label=start)
    right.legend(loc='lower center',ncol=2,frameon=True,framealpha=1.,edgecolor='white',facecolor='white',fontsize=10.2,borderaxespad=0.,handletextpad=.1,columnspacing=.7)
    right.set_xlabel('Lower favors sampling',labelpad=7)
    fig.text(.035,.069,'Four sampled paths per history, random start. First ten epochs.',fontsize=10.1,color=muted)
    fig.text(.511,.069,'Sixteen paths, mixed feedback. Paired 95% intervals over 32 families.',fontsize=10.1,color=muted)
    fig.savefig(G.OUT/'summary.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    main()
