"""Reproduce paired contrasts and one win and loss on the primary pickup request."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = json.loads((HERE/'results.json').read_text())['results']
INK, MUTED, TEAL, AMBER, GRID = '#152f44','#455d70','#007b71','#ae5727','#dce5e9'
plt.rcParams.update({'font.size':10.5,'text.color':INK,'axes.labelcolor':MUTED,
                     'xtick.color':MUTED,'ytick.color':INK,'font.family':'DejaVu Sans',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.axisbelow':True})
fig = plt.figure(figsize=(12,7.15),facecolor='white')
fig.text(.045,.946,'FetchSlide   /   Which two observations should the robot keep?',size=18,weight='bold')
fig.text(.045,.902,'A robot tries 16 pucks individually, retains two readings, then chooses a pair for one stroke.',size=12,color=MUTED)
fig.text(.045,.828,'Success gain from full-horizon planning',size=13,weight='bold')
fig.text(.045,.79,'Percentage points with paired 95% intervals',size=10.5,color=MUTED)
fig.text(.615,.828,'Puck travel at 1.04 seconds',size=13,weight='bold')
fig.text(.615,.79,'Primary order. Each puck has its own target band.',size=10.5,color=MUTED)
names = [('coverage','Coverage rule*'),('peak','Peak rule'),('utility','Average rule'),
         ('one_event','One-step lookahead'),('immediate','Immediate choice')]
for j, (tag, label) in enumerate([('pickup','Primary order'),('offset','Second order')]):
    top = .690-.303*j
    ax = fig.add_axes([.218,top-.206,.33,.206])
    fig.text(.045,top+.028,f"{label}    ·    {RESULTS[tag]['dp']['success'][0]:.2f}% success",weight='bold',color=TEAL)
    ax.set_xlim(-3,31)
    ax.set_ylim(-.58,4.58)
    ax.axvline(0,color=INK,lw=1.25)
    ax.grid(axis='x', color=GRID, lw=.7)
    ax.set_yticks(range(5),[name for _,name in reversed(names)])
    ax.tick_params(length=0,pad=5)
    ax.set_xticks([0,10,20,30])
    for i,(key,_) in enumerate(reversed(names)):
        m,lo,hi = RESULTS[tag][key]['dp_minus']
        color = TEAL if lo>0 else MUTED
        ax.plot([lo,hi],[i,i],color=color,lw=2)
        ax.scatter([m],[i],s=42,color=color,zorder=3)
        ax.text(hi+.68,i,f'{m:+.2f}',color=color,va='center',fontsize=9.6,weight='bold')

with np.load(HERE/'pickup_actions.npz') as data:
    order, left, right, outcomes = (data[k] for k in ('order','dp','coverage','outcomes'))
with np.load(HERE.parents[1]/'build'/HERE.name/'bank.npz') as data:
    start, end = data['history'][:,-1,[3,6]], data['trace'][:,:,:,-1,:]
    end = end[..., [3,6]]
hit = lambda a: outcomes[np.arange(len(a)),a]
for j,mask in enumerate((hit(left)&~hit(right), hit(right)&~hit(left))):
    # First inventory in the recorded order meeting each condition, no image selection.
    idx = int(np.flatnonzero(mask)[0])
    fixture, inventory = divmod(idx,128)
    top = .69-.303*j
    msg = 'Planning alone succeeded' if not j else 'Coverage alone succeeded'
    fig.text(.615,top+.028, f'{msg}    ·    {mask.sum():,} cases',weight='bold')
    ax = fig.add_axes([.697,top-.19,.265,.189])
    for m in (280,170):
        ax.axvspan(m-30,m+30,color='#d7f1e4')
        ax.axvline(m,color='#76998d',lw=.8,ls='--')
    coords = []
    for policy,shift,color in [(left,.125,TEAL),(right,-.125,AMBER)]:
        a,b = divmod(int(policy[idx]),8)
        u,v = order[fixture,inventory,0,a],order[fixture,inventory,1,b]
        xy = (end[fixture,u,v]-start[fixture])*1000
        assert np.all(np.abs(xy-[280,170])<=30) == hit(policy)[idx]
        coords.extend(xy)
        for k,x in enumerate(xy):
            ax.scatter(x,1-k+shift,color=color,s=49)
            ax.text(x+6,1-k+shift,str(round(x)),color=color,fontsize=9.5,va='center')
    ax.set_xlim(min(85,min(coords)-12),max(360,max(coords)+40))
    ax.set_ylim(-.45,1.45)
    ax.set_xticks([110,170,225,280,340])
    ax.set_yticks([0,1],['Far puck','Near puck'])
    ax.tick_params(length=0,pad=5)
    ax.set_xlabel('Travel along launch axis (mm)',labelpad=3,fontsize=9)
fig.text(.615,.748,'● Full planning',color=TEAL,fontsize=10)
fig.text(.76,.748,'● Coverage',color=AMBER,fontsize=10)
fig.text(.045,.079,'* Prespecified comparator. Resampling treats 64 physical setups as independent, with 128 inventories each.',size=10,color=MUTED)
fig.text(.045,.043,'Instrumented MuJoCo task. Dots show the first primary inventory with each outcome. Both policies use the same fitted model.',size=10,color=MUTED)
fig.savefig(HERE/'comparison.png',dpi=155)
