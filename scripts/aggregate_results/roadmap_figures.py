"""Render the paired contrasts already estimated in the signed study tables."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RUNS=Path(__file__).resolve().parents[2]/'runs'
ROOT=RUNS/'roadmap_20261212'
BLUE='#126968'
GOLD='#b7591a'
NAVY='#152839'
TEXT='#435465'
GRAY='#e6ecee'
mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':NAVY,'axes.labelcolor':NAVY,
    'axes.titleweight':'bold','axes.titlelocation':'left','xtick.color':TEXT,'ytick.color':NAVY,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.edgecolor':GRAY,
    'pdf.fonttype':42,'svg.fonttype':'none'})


def load(name):
    return json.loads((RUNS/name).read_text())


def frame(head,sub,labels,titles,lim,ticks,key,footer):
    fig=plt.figure(figsize=(11,5.6))
    fig.text(.039,.915,head,weight='bold',size=17)
    fig.text(.04,.858,sub,color=TEXT,size=11)
    for i,(k,c) in enumerate(zip(key,[BLUE,GOLD])):
        x=.045+.21*i
        fig.text(x,.79,'●' if i==0 else '◆',color=c,size=12)
        fig.text(x+.019,.79,k,size=10,weight='bold')
    axes=[]
    for col in range(2):
        ax=fig.add_axes([.236+col*.386,.222,.34,.465])
        ax.set_title(titles[col],fontsize=12,pad=10)
        ax.set(ylim=(len(labels)-.5,-.5),xlim=lim,xticks=ticks,yticks=range(len(labels)),
               yticklabels=labels if col==0 else ['']*len(labels))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:g}'.replace('-','−')))
        ax.tick_params(length=0,pad=8)
        ax.xaxis.grid(color=GRAY,linewidth=.8)
        ax.axvline(0,color='#91a2b0',lw=1.15)
        for i in range(len(labels)-1):
            ax.axhline(i+.5,color=GRAY,lw=.65)
        axes.append(ax)
    fig.text(.04,.088,footer,size=9.2,color=TEXT,linespacing=1.55)
    return fig,axes


def point(ax,i,j,mean,lo,hi):
    assert lo<=mean<=hi
    color=[BLUE,GOLD][j]
    y=i+[-.137,.137][j]
    ax.plot([lo,hi],[y,y],c=color,lw=1.9,solid_capstyle='round',zorder=3)
    ax.scatter([mean],[y],color=color,s=43 if not j else 32,marker='D' if j else 'o',
               edgecolor='white',lw=.7,zorder=4)


def save(fig,name):
    dest=ROOT/'figures'
    dest.mkdir(exist_ok=True)
    for fmt in ('png','pdf'):
        fig.savefig(dest/f'{name}.{fmt}',facecolor='white',dpi=185,metadata={'Creator':'CV project'})
    plt.close(fig)


def training():
    study=load('optimization_crossover_20261212/cross_both_omit.json')
    assert study['omit_rebuilt'] and len(study['families'])==32
    fig,axes=frame('The final-query advantage shrinks when earlier errors count',
        'Continued supervision minus exact DP in forecast MSE. Positive values favor DP.',
        ['Final start  ·  Final loss','Final start  ·  Mixed loss','Mixed start  ·  Final loss','Mixed start  ·  Mixed loss'],
        ['Clean PushT','PushT with distractors'],(-.045,.195),[-.04,0,.04,.08,.12,.16],
        ['Final query','50/50 mixed queries'],
        'Historical frozen world model. Mixed puts half the weight on the last query. Points average paired model and selector seeds.\n95% intervals resample 32 families. The clean comparison uses nine seed pairs and the distractor comparison uses eight.')
    for ax,variant in zip(axes,['v5b','v5c']):
        for i,cell in enumerate(('terminal_terminal','terminal_dense','dense_terminal','dense_dense')):
            row=study['panels'][variant]['cells'][cell]['CE_minus_DP']
            for j,key in enumerate(['final','mixed']):
                point(ax,i,j,row[key]['mean'],*row[key]['ci95'])
    save(fig,'training')


def content():
    study=load('acquisition_transfer_20261212/summary.json')['datasets']
    fig,axes=frame('Two observations improve late forecasts at an earlier cost',
        'Two-slot system minus each reference in standardized feature MSE. Negative values favor the two-slot system.',
        ['Recent observations','Empty memory adapter','Same model, masked','Wrong content, same times'],
        ['Clean PushT','PushT with distractors'],(-.26,.24),[-.2,-.1,0,.1,.2],
        ['Final query','20 frames earlier'],
        'The frozen world model learned with full histories. At deployment the selector keeps two observations and four recent frames.\n95% intervals resample 32 families with three seed pairs fixed. Wrong-content intervals condition on the cross-family donor assignment.')
    for ax,variant in zip(axes,['v5b','v5c']):
        for i,k in enumerate(['A0','A-empty','masked','own_swap']):
            for j,key in enumerate(['terminal','control']):
                d=study[variant][key]['mse']['paired']['own vs '+k]
                point(ax,i,j,d['diff'],d['lo'],d['hi'])
    save(fig,'content')


def deployment():
    study=load('roadmap_20261212/online_results_26431468.json')['comparisons']
    fig,axes=frame('Online gains during the shift can disappear over the full stream',
        'Online minus reference in restoration success, percentage points. Positive values favor online updates.',
        ['Selector','World model','Joint update'],
        ['Against matched offline updates','Against frozen deployment'],(-23,23),[-20,-10,0,10,20],
        ['Shifted kitchen','All visits'],
        'The same five kitchen pairs each contribute 72 visits. Actions use the current model before the observed reward arrives.\n95% intervals resample paired layouts, conditional on three seeds. The joint update in the shifted kitchen was the primary comparison.')
    for col,ax in enumerate(axes):
        for i,arm in enumerate(['selector','model','joint']):
            for j,key in enumerate(['shift','all_visits']):
                d=study[arm+'_vs_'+('frozen' if col else 'offline_'+arm)][key]
                point(ax,i,j,d['mean']*100,*[v*100 for v in d['ci95']])
    save(fig,'deployment')


if __name__=='__main__':
    training()
    content()
    deployment()
